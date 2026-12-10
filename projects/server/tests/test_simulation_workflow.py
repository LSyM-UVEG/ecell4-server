"""Numerical regression tests; run in a build environment with ecell4 installed."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parser import ECell4Parser
from validation import validate_request, UNITS


def payload(solver="spatiocyte"):
    return {"units": UNITS, "species": [
        {"id": "a", "name": "A", "radius": 0.025, "D": 0.1},
        {"id": "b", "name": "B", "radius": 0.025, "D": 0.1}],
        "reactions": [{"id": "r", "reactants": ["a"], "products": ["b"], "k": 1}],
        "initial_conditions": [{"species_id": "a", "amount": 10}], "structures": [],
        "simulation": {"solver": solver, "duration": 0.1, "edge_lengths": [1, 1, 1],
                       "num_snapshots": 4, "repeat_count": 2, "random_seed": 42}}


def frame(result, index=-1):
    spatial = result["solver"] == "spatiocyte"
    points = result["positions_history"][index] if spatial else None
    saved = result.get("rng_frames")
    saved = saved[0][index] if saved else None
    counts = {s["id"]: len(points[s["name"]]) if spatial else saved["counts"][i] if saved else result["timeseries"][0][index][i+1]
              for i, s in enumerate(result["model"]["species"])}
    return {**result["model"], "counts": counts, "solver": result["solver"],
            "source_time": result["history_times"][index] if spatial else saved["time"] if saved else result["timeseries"][0][index][0],
            "voxel_radius": result["voxel_radius"], "edge_lengths": result["model"]["simulation"]["edge_lengths"],
            "positions": {s["id"]: points[s["name"]] for s in result["model"]["species"]} if spatial else None,
            **({"random_state": saved["state"]} if saved else {})}


def execute(config):
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "out.json"
        progress = Path(folder) / "progress.json"
        context = {}
        exec(ECell4Parser(config).generatePython(str(target), str(progress)), context)
        expected_end = float((config.get("initial_state") or {}).get("source_time", 0)) + config["simulation"]["duration"]
        assert abs(context["world"].t() - expected_end) < 1e-10
        assert abs(context["sim"].t() - expected_end) < 1e-10
        return json.loads(target.read_text()), json.loads(progress.read_text())


class ValidationTests(unittest.TestCase):
    def test_invalid_numbers_are_not_defaulted_or_rounded(self):
        for field, value in (("duration", 0), ("duration", float("nan")), ("repeat_count", 1.2), ("random_seed", -1), ("num_snapshots", 0)):
            config = payload()
            config["simulation"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                validate_request(config)
        for value in (-1, 1.2, "1 mole", float("inf")):
            config = payload()
            config["initial_conditions"][0]["amount"] = value
            with self.subTest(amount=value), self.assertRaises(ValueError):
                validate_request(config)

    def test_units_and_frame_compatibility(self):
        config = payload()
        config["units"] = {**UNITS, "length": "m"}
        with self.assertRaises(ValueError):
            validate_request(config)

    def test_invalid_continuation_times_are_rejected(self):
        config = payload("ode")
        config["initial_state"] = {**config, "solver": "ode", "edge_lengths": [1, 1, 1], "counts": {"a": 10, "b": 0}}
        for value in (None, -1, float("nan"), float("inf"), 1e20):
            config["initial_state"]["source_time"] = value
            with self.subTest(time=value), self.assertRaises(ValueError):
                validate_request(config)
        config["initial_state"]["source_time"] = 10
        config["simulation"]["num_snapshots"] = "4e0"
        validate_request(config)


@unittest.skipUnless(importlib.util.find_spec("ecell4_base"), "requires ecell4 native build")
class WorkflowTests(unittest.TestCase):
    def test_repeats_restart_time_and_initial_amounts(self):
        for solver in ("ode", "gillespie", "spatiocyte"):
            with self.subTest(solver=solver):
                result, progress = execute(payload(solver))
                for run in result["timeseries"]:
                    self.assertEqual(run[0], [0, 10, 0])
                    self.assertAlmostEqual(run[-1][0], .1)
                    self.assertAlmostEqual(sum(run[-1][1:]), 10, places=6)
                self.assertEqual(progress["fraction"], 1)
                self.assertEqual(progress["run"], 2)

    def test_frame_restores_counts_and_spatial_coordinates(self):
        for solver in ("ode", "gillespie", "spatiocyte"):
            with self.subTest(solver=solver):
                config = payload(solver)
                original, _ = execute(config)
                # Imported results can already have an accumulated, nonzero time origin.
                for run in original["timeseries"]:
                    for row in run:
                        row[0] += 12.375
                if original["history_times"]:
                    original["history_times"] = [t + 12.375 for t in original["history_times"]]
                config["initial_state"] = frame(original, 2)
                config["initial_conditions"] = []
                restored, progress = execute(config)
                start = config["initial_state"]["source_time"]
                end = start + config["simulation"]["duration"]
                self.assertEqual(restored["start_time"], start)
                self.assertEqual(restored["end_time"], end)
                for run in restored["timeseries"]:
                    self.assertEqual(run[0][0], start)
                    self.assertGreater(run[1][0], start)
                    self.assertAlmostEqual(run[-1][0], end)
                    self.assertTrue(all(b[0] > a[0] for a, b in zip(run, run[1:])))
                self.assertEqual(progress["fraction"], 1)
                self.assertEqual(progress["current_time"], end)
                self.assertAlmostEqual(progress["simulated_time"], config["simulation"]["duration"])
                expected = list(config["initial_state"]["counts"].values())
                self.assertEqual(restored["timeseries"][0][0][1:], expected)
                if solver == "spatiocyte":
                    self.assertEqual(restored["history_times"][0], start)
                    self.assertGreater(restored["history_times"][1], start)
                    self.assertEqual(restored["history_times"][-1], end)
                    for name in original["species_names"]:
                        self.assertEqual(sorted(restored["positions_history"][0][name]), sorted(original["positions_history"][2][name]))
                config["initial_state"] = frame(restored, -1)
                chained, _ = execute(config)
                self.assertAlmostEqual(chained["start_time"], end)
                self.assertAlmostEqual(chained["end_time"], end + config["simulation"]["duration"])
                config["simulation"]["edge_lengths"] = [2, 2, 2]
                with self.assertRaises(ValueError):
                    validate_request(config)

    def test_zero_rate_and_ode_fraction_are_preserved(self):
        config = payload("ode")
        config["initial_conditions"][0]["amount"] = 1.25
        config["reactions"][0]["k"] = 0
        result, _ = execute(config)
        self.assertEqual(result["timeseries"][0][-1][1:], [1.25, 0])

    def test_spatial_surface_frame_and_placement_only_location(self):
        config = payload()
        config["structures"] = [{"id": "cell", "name": "Cell", "shape": {"type": "Sphere", "params": {"center": [.5, .5, .5], "radius": .3}}}]
        for s in config["species"]:
            s["dimension"] = 2
        config["initial_conditions"][0]["location"] = "Cell"
        config["species"][1]["location"] = "Cell"
        original, _ = execute(config)
        config["initial_state"] = frame(original)
        config["initial_conditions"] = []
        restored, _ = execute(config)
        for name in original["species_names"]:
            self.assertEqual(sorted(restored["positions_history"][0][name]), sorted(original["positions_history"][-1][name]))


if __name__ == "__main__":
    unittest.main()
