"""Crash/recovery tests using real native solvers and durable JSON generations."""
import copy
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import (CheckpointWriter, create_job, read_latest, generations, decode_checkpoint,
                         validate_checkpoint, job_directory, next_checkpoint_time, set_job_status)
from parser import ECell4Parser
from validation import validate_request
from test_simulation_workflow import payload, execute


class StorageTests(unittest.TestCase):
    def test_job_name_contains_engine_user_and_start_time_and_metadata_survives_resume(self):
        started = datetime(2026, 12, 8, 10, 30, 45, tzinfo=timezone(timedelta(hours=1)))
        with tempfile.TemporaryDirectory() as folder, patch("checkpoints.getpass.getuser", return_value="rmtnez"), patch("checkpoints.datetime") as clock:
            clock.now.return_value = started
            directory = create_job(Path(folder))
            self.assertRegex(directory.name, rf"^rmtnez_{started.astimezone():%Y-%m-%d_%H-%M-%S}_[0-9a-f]{{8}}$")
            self.assertEqual(job_directory(directory.name, Path(folder)), directory)
        with tempfile.TemporaryDirectory() as folder:
            directory = create_job(Path(folder))
            original = json.loads((directory / "job.json").read_text())
            for status in ("cancelled", "running", "completed"):
                set_job_status(directory, status)
                current = json.loads((directory / "job.json").read_text())
                self.assertEqual(current["created_by"], original["created_by"])
                self.assertEqual(current["started_at"], original["started_at"])

    def test_job_names_are_portable_unique_and_legacy_directories_remain_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for user in ("DOMAIN\\José Pérez", "../../outside", "CON", "用户", "x" * 200):
                with patch("checkpoints.getpass.getuser", return_value=user):
                    a, b = create_job(root), create_job(root)
                self.assertNotEqual(a, b)
                self.assertLessEqual(len(a.name), 69)
                self.assertEqual(a.resolve().parent, root.resolve())
                self.assertRegex(a.name, r"^[A-Za-z0-9_-]+$")
                self.assertEqual(job_directory(a.name, root), a)
            with patch("checkpoints.getpass.getuser", side_effect=OSError("No login")):
                self.assertTrue(create_job(root).name.startswith("user_"))
            legacy = "a" * 32
            (root / legacy).mkdir()
            self.assertEqual(job_directory(legacy, root), root / legacy)
            for name in ("../" + a.name, a.name + "/child", a.name + ".", "C:" + a.name, a.name + "\\child"):
                with self.assertRaises(ValueError):
                    job_directory(name, root)

    def test_name_collision_does_not_overwrite_an_existing_job(self):
        started = datetime(2026, 12, 8, 10, 30, 45, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as folder, patch("checkpoints.getpass.getuser", return_value="user"), patch("checkpoints.datetime") as clock, patch("checkpoints.uuid.uuid4") as identifier:
            clock.now.return_value = started
            identifier.return_value.hex = "a" * 32
            directory = create_job(Path(folder))
            before = (directory / "job.json").read_bytes()
            with self.assertRaises(FileExistsError):
                create_job(Path(folder))
            self.assertEqual((directory / "job.json").read_bytes(), before)

    def test_atomic_generations_fallback_checksum_and_failed_write(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = create_job(Path(folder))
            writer = CheckpointWriter(directory)
            data = {"request": {"simulation": {"solver": "ode"}}, "frame": {"source_time": 1}, "run_index": 0, "complete": False}
            for value in (1, 2, 3):
                writer.save({**data, "frame": {"source_time": value}})
            self.assertEqual(len(generations(directory)), 2)
            newest = generations(directory)[0]
            newest.write_text('{"incomplete":', encoding="utf-8")
            (directory / "checkpoint-999999999999.json.tmp").write_text("unfinished")
            document, _, errors = read_latest(directory)
            self.assertEqual(document["payload"]["frame"]["source_time"], 2)
            self.assertTrue(errors)
            bad = copy.deepcopy(document)
            bad["payload"]["frame"]["source_time"] = 100
            with self.assertRaisesRegex(ValueError, "checksum"):
                decode_checkpoint(bad)
            with patch("checkpoints.os.replace", side_effect=OSError("disk write failed")), self.assertRaises(OSError):
                writer.save(data)
            self.assertEqual(read_latest(directory)[0], document)
            writer.status["error"] = "Previous save failed"
            writer.save({**data, "frame": {"source_time": 4}})
            self.assertNotIn("error", writer.status)
            self.assertEqual(len(generations(directory)), 2)
            generations(directory)[0].write_text("damaged again")
            self.assertEqual(read_latest(directory)[0], document)

    def test_interval_validation_and_directory_boundaries(self):
        config = payload("ode")
        config["simulation"].update(checkpoints_enabled=True, checkpoint_interval=60, checkpoint_clock="wall")
        for field, value in (("checkpoint_interval", 0), ("checkpoint_interval", -1),
                             ("checkpoint_interval", float("nan")), ("checkpoint_clock", "invalid"),
                             ("checkpoints_enabled", "yes")):
            bad = copy.deepcopy(config)
            bad["simulation"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_request(bad)
        for name in ("../outside", "a/b", "", "g" * 32):
            with self.assertRaises(ValueError):
                job_directory(name)
        for current in (.3, .6, .7, 10000000.3):
            self.assertGreater(next_checkpoint_time(0, current, .1), current)


@unittest.skipUnless(importlib.util.find_spec("ecell4_base") and importlib.util.find_spec("h5py"), "requires native build and h5py")
class NativeCheckpointTests(unittest.TestCase):
    def test_irregular_snapshot_interval_recovers_with_free_sites(self):
        from test_world_sampling import adsorption_payload
        config = adsorption_payload()
        config['simulation'].update(checkpoints_enabled=True, checkpoint_interval=.025, checkpoint_clock='simulation', save_random_state=True)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            baseline_path = folder / 'baseline-sites.json'
            exec(ECell4Parser(config).generatePython(str(baseline_path), checkpoint_directory=create_job(folder/'baseline')), {})
            baseline = json.loads(baseline_path.read_text())
            saved = self.crash(config, folder, sequence=3)
            target = folder / 'resumed-sites.json'
            exec(ECell4Parser(config).generatePython(str(target), resume_checkpoint=saved, checkpoint_directory=create_job(folder/'resume')), {})
            resumed = json.loads(target.read_text())
            for key in ('timeseries', 'history_times', 'positions_history', 'rng_frames'):
                self.assertEqual(baseline[key], resumed[key])

    def crash(self, config, folder, sequence, resume=None):
        directory = create_job(folder / "checkpoints")
        target = folder / "interrupted-result.json"
        code = ECell4Parser(config).generatePython(str(target), checkpoint_directory=directory, resume_checkpoint=resume)
        # A hard process exit after a committed generation, without Python cleanup.
        code = code.replace("        return self.status\n", f"        if sequence == {sequence}: os._exit(73)\n        return self.status\n", 1)
        script = folder / "interrupted.py"
        script.write_text(code, encoding="utf-8")
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(folder / "mpl"))
        options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        result = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, timeout=180, **options)
        self.assertEqual(result.returncode, 73, result.stderr.decode(errors="replace"))
        self.assertFalse(target.exists())
        return read_latest(directory, validate=True)[0]["payload"]

    def test_crash_recovery_preserves_collected_data_and_remaining_repeats(self):
        for solver in ("ode", "gillespie", "spatiocyte"):
            with self.subTest(solver=solver), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                config = payload(solver)
                config["simulation"].update(checkpoints_enabled=True, checkpoint_interval=.025,
                                             checkpoint_clock="simulation", save_random_state=solver != "ode")
                saved = self.crash(config, folder, 3)
                self.assertEqual(saved["run_index"], 0)
                self.assertAlmostEqual(saved["frame"]["source_time"], .05)
                self.assertFalse(saved["complete"])
                directory = create_job(folder / "checkpoints")
                output = folder / "resumed.json"
                exec(ECell4Parser(config).generatePython(str(output), checkpoint_directory=directory, resume_checkpoint=saved), {})
                result = json.loads(output.read_text())
                self.assertEqual(len(result["timeseries"]), 2)
                old = saved["number_observer"]["data"]
                self.assertEqual(result["timeseries"][0][:len(old)], old)
                for rows in result["timeseries"]:
                    self.assertEqual(len(rows), 1001)
                    self.assertEqual(rows[0][0], 0)
                    self.assertAlmostEqual(rows[-1][0], .1)
                    self.assertTrue(all(b[0] > a[0] for a, b in zip(rows, rows[1:])))
                if solver == "spatiocyte":
                    self.assertEqual(result["positions_history"][:len(saved["positions_history"])], saved["positions_history"])
                complete = read_latest(directory, validate=True)[0]["payload"]
                self.assertTrue(complete["complete"])
                exec(ECell4Parser(config).generatePython(str(output), checkpoint_directory=create_job(folder / "checkpoints"), resume_checkpoint=complete), {})
                recovered = json.loads(output.read_text())
                self.assertEqual(recovered["timeseries"], result["timeseries"])
                self.assertEqual(recovered["positions_history"], result["positions_history"])

    def test_wall_clock_saves_inside_a_long_solver_call_and_resumes_forward(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = payload("spatiocyte")
            config["simulation"].update(duration=1e8, repeat_count=1, checkpoints_enabled=True,
                                         checkpoint_interval=.05, checkpoint_clock="wall")
            saved = self.crash(config, folder, 2)
            self.assertEqual(saved["step_index"], 0)
            self.assertGreater(saved["frame"]["source_time"], 0)
            resumed = self.crash(config, folder, 2, resume=saved)
            self.assertGreater(resumed["frame"]["source_time"], saved["frame"]["source_time"])
            self.assertEqual(resumed["number_observer"]["data"][:len(saved["number_observer"]["data"])], saved["number_observer"]["data"])

    def test_enabling_wall_clock_checkpoints_does_not_change_uninterrupted_results(self):
        config = payload("spatiocyte")
        baseline, _ = execute(config)
        with tempfile.TemporaryDirectory() as folder:
            config["simulation"].update(checkpoints_enabled=True, checkpoint_interval=60, checkpoint_clock="wall")
            output = Path(folder) / "out.json"
            exec(ECell4Parser(config).generatePython(str(output), checkpoint_directory=create_job(Path(folder) / "checkpoints")), {})
            saved = json.loads(output.read_text())
            self.assertEqual(baseline["timeseries"], saved["timeseries"])
            self.assertEqual(baseline["positions_history"], saved["positions_history"])


if __name__ == "__main__":
    unittest.main()
