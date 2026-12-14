"""Exercise progress, errors and frame restart against the actual packaged server."""
import copy
import getpass
import json
from pathlib import Path
import sys
import tempfile
import os
import re
import time
import urllib.request
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_engine import running_engine, request
from test_simulation_workflow import payload, frame


def stream(url, config, path="/simulate_stream"):
    req = urllib.request.Request(url + path, data=json.dumps(config).encode(), headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=120) as response:
        return [json.loads(line) for line in response if line.strip()]


def verify(url):
    assert "rng-state-v1" in request(url, "/version")["capabilities"]
    for solver in ("ode", "gillespie", "spatiocyte"):
        config = payload(solver)
        config["simulation"]["save_random_state"] = solver != "ode"
        if solver != "ode":
            script = request(url, "/generate_script", config)["code"]
            assert "class RandomStateStore" in script and "rng_store.capture" in script
            compile(script, "exported_sim.py", "exec")
        events = stream(url, config)
        assert events[0]["type"] == "progress", events
        assert events[-1]["type"] == "result", events
        result = events[-1]["result"]
        fractions = [e["fraction"] for e in events if e["type"] == "progress"]
        assert fractions == sorted(fractions)
        assert len(result["timeseries"]) == 2
        assert all(run[0] == [0, 10, 0] for run in result["timeseries"])
        config["initial_state"] = frame(result, 2)
        config["initial_conditions"] = []
        if solver != "ode":
            config["simulation"]["repeat_count"] = 1
            config["simulation"]["random_seed"] = 987654
        continued_events = stream(url, config)
        restarted = continued_events[-1]
        assert restarted["type"] == "result", restarted
        restored = restarted["result"]
        if solver != "ode":
            assert restored["rng_state_restored"] is True
            assert restored["rng_frames"][0][0]["state"] == config["initial_state"]["random_state"]
        start = config["initial_state"]["source_time"]
        end = start + config["simulation"]["duration"]
        assert restored["start_time"] == start and restored["end_time"] == end
        for run in restored["timeseries"]:
            assert run[0][0] == start and run[1][0] > start
            assert abs(run[-1][0] - end) < 1e-10
        progress = [e for e in continued_events if e["type"] == "progress"]
        assert progress[0]["fraction"] == 0 and progress[0]["current_time"] == start
        assert all(e["start_time"] == start and e["end_time"] == end and 0 <= e["fraction"] <= 1 for e in progress)
        assert restored["timeseries"][0][0][1:] == list(config["initial_state"]["counts"].values())
        if solver == "spatiocyte":
            assert restored["history_times"][0] == start and restored["history_times"][-1] == end
            for name in result["species_names"]:
                assert sorted(result["positions_history"][2][name]) == sorted(restored["positions_history"][0][name])
        print(f"HTTP workflow {solver}: progress, independent repeats, frame restore, absolute time {start} -> {end}, RNG save/restore and Python export OK", flush=True)
    for invalid in (0, -1, "invalid"):
        config = payload()
        config["simulation"]["duration"] = invalid
        try:
            stream(url, config)
        except urllib.error.HTTPError as error:
            assert error.code == 422, error
        else:
            raise AssertionError("Invalid duration was accepted")
    # A collision is a runtime error, never a successful partial restoration.
    config = payload()
    original = stream(url, config)[-1]["result"]
    config["initial_state"] = frame(original, 0)
    points = config["initial_state"]["positions"]["a"]
    points[1] = points[0]
    assert stream(url, config)[-1]["type"] == "error"
    print("HTTP validation and runtime-error stream OK", flush=True)


def verify_cancellation(url, temp_root):
    config = payload()
    config["simulation"]["duration"] = 1e8
    req = urllib.request.Request(url + "/simulate_stream", data=json.dumps(config).encode(), headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=30) as response:
        assert json.loads(response.readline())["type"] == "progress"
        assert list(temp_root.glob("tmp*/sim.py")), "Expected an active simulation process directory"
    deadline = time.monotonic() + 15
    while list(temp_root.glob("tmp*/sim.py")) and time.monotonic() < deadline:
        time.sleep(.1)
    assert not list(temp_root.glob("tmp*/sim.py")), "Cancelled simulation process was not cleaned up"
    assert request(url, "/health") == {"status": "ok"}
    print("HTTP disconnect: subprocess stopped and temporary files removed OK", flush=True)


def checkpoint_workflow(url):
    assert "checkpoints-v1" in request(url, "/version")["capabilities"]
    config = payload("ode")
    config["simulation"].update(checkpoints_enabled=True, checkpoint_interval=.025, checkpoint_clock="simulation")
    code = request(url, "/generate_script", config)["code"]
    assert "class CheckpointWriter" in code and "run_checkpointed(" in code
    compile(code, "exported-checkpoints.py", "exec")
    complete = stream(url, config)[-1]["result"]
    job = complete["checkpoint"]["job_id"]
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]{8}", job), job
    metadata = json.loads((Path(os.environ["ECELL_CHECKPOINT_DIR"]) / job / "job.json").read_text(encoding="utf-8"))
    assert metadata["created_by"] == getpass.getuser()
    assert "T" in metadata["started_at"] and metadata["status"] == "completed"
    print(f"Named checkpoint directory: {job}; start={metadata['started_at']}", flush=True)
    document = request(url, f"/checkpoints/{job}")
    imported = request(url, "/checkpoints/import", document)
    assert imported["job_id"] != job
    bad = copy.deepcopy(document)
    bad["sha256"] = "0" * 64
    try:
        request(url, "/checkpoints/import", bad)
    except RuntimeError as error:
        assert "422" in str(error)
    else:
        raise AssertionError("Damaged checkpoint was accepted")
    # A long native call must save periodically before its first progress boundary.
    config = payload()
    config["simulation"].update(duration=1e8, repeat_count=1, checkpoints_enabled=True,
                                 checkpoint_interval=.2, checkpoint_clock="wall")
    req = urllib.request.Request(url + "/simulate_stream", data=json.dumps(config).encode(), headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    interrupted = None
    deadline = time.monotonic() + 120
    with opener.open(req, timeout=120) as response:
        for line in response:
            event = json.loads(line)
            assert event["type"] != "error", event
            checkpoint = event.get("checkpoint", {})
            if checkpoint.get("saved") and checkpoint.get("simulation_time", 0) > 0:
                interrupted = checkpoint["job_id"]
                break
            assert time.monotonic() < deadline, "No periodic checkpoint was committed"
    assert interrupted
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        item = next(row for row in request(url, "/checkpoints")["checkpoints"] if row["job_id"] == interrupted)
        # Listing can briefly see "interrupted" between worker removal and
        # the final cancellation status being written by the response cleanup.
        if item["status"] == "cancelled":
            break
        time.sleep(.1)
    assert item["status"] == "cancelled", item
    saved = request(url, f"/checkpoints/{interrupted}")
    assert saved["payload"]["step_index"] == 0
    assert saved["payload"]["frame"]["source_time"] > 0
    print("HTTP checkpoints: periodic wall/simulation clocks, export/import, checksum rejection and persistence after cancellation OK", flush=True)
    return imported["job_id"], complete, interrupted, saved["payload"]["frame"]["source_time"]


def checkpoint_after_restart(url, completed_id, complete, interrupted_id, saved_time):
    listing = request(url, "/checkpoints")
    assert any(row["job_id"] == interrupted_id for row in listing["checkpoints"])
    restored = stream(url, {"checkpoint_interval": 30, "checkpoint_clock": "wall"}, f"/checkpoints/{completed_id}/resume_stream")[-1]["result"]
    assert restored["timeseries"] == complete["timeseries"]
    assert restored["resumed_from_checkpoint"] == completed_id
    assert restored["checkpoint"]["job_id"] == completed_id
    assert any(row["job_id"] == completed_id and row["complete"] for row in request(url, "/checkpoints")["checkpoints"])
    assert request(url, f"/checkpoints/{completed_id}")["payload"]["sequence"] == 1
    req = urllib.request.Request(url + f"/checkpoints/{interrupted_id}/resume_stream", data=b'{}', headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=120) as response:
        progress = json.loads(response.readline())
        assert progress["type"] == "progress", progress
        assert progress["current_time"] == saved_time and progress["fraction"] > 0, progress
        assert progress["checkpoint"]["job_id"] == interrupted_id
        try:
            request(url, f"/checkpoints/{interrupted_id}/resume_stream", {})
        except RuntimeError as error:
            assert "HTTP 409" in str(error), error
        else:
            raise AssertionError("Two recoveries obtained the same job directory")
    print("HTTP checkpoints: recovered results and continued absolute clock after engine restart OK", flush=True)


def verify_recovery_menu(url, root):
    config = payload("ode")
    config["simulation"].update(checkpoints_enabled=True, checkpoint_interval=.025, checkpoint_clock="simulation")
    result = stream(url, config)[-1]["result"]
    job = result["checkpoint"]["job_id"]
    directory = root / job
    previous, final = sorted(directory.glob("checkpoint-*.json"))
    assert not json.loads(previous.read_bytes())["payload"]["complete"]
    # Simulate the last write being damaged; resume must use the previous valid generation.
    final.write_bytes(b'{"incomplete":')
    folders = set(root.iterdir())
    events = stream(url, {}, f"/checkpoints/{job}/resume_stream")
    assert events[0]["type"] == "checkpoint_warning"
    recovered = events[-1]["result"]
    assert recovered["checkpoint"]["job_id"] == job
    assert recovered["timeseries"] == result["timeseries"]
    assert set(root.iterdir()) == folders
    retained = sorted(directory.glob("checkpoint-*.json"))
    assert len(retained) == 2 and retained[-1].name > final.name
    assert all(json.loads(p.read_bytes())["payload"]["job_id"] == job for p in retained)
    assert any(row["job_id"] == job and row["complete"] for row in request(url, "/checkpoints")["checkpoints"])
    assert request(url, f"/checkpoints/{job}")["payload"]["complete"]
    repeat = stream(url, {}, f"/checkpoints/{job}/resume_stream")[-1]["result"]
    assert repeat["timeseries"] == recovered["timeseries"] and sorted(directory.glob("checkpoint-*.json")) == retained
    print("Completed results remain reusable; original directory, numbering and two valid checkpoints verified", flush=True)
    return job


def verify_legacy_recovery_menu(url, root):
    # Older releases recorded resumes in separate folders. An import is
    # independent, and a still-pending sibling must remain recoverable.
    jobs = {}
    def old_job(label, status, complete=False, parent=None):
        from uuid import uuid4
        job = uuid4().hex
        directory = root / job
        directory.mkdir()
        (directory / "job.json").write_text(json.dumps({"status": status, "parent": parent}))
        (directory / "summary.json").write_text(json.dumps({"job_id": job, "complete": complete}))
        jobs[label] = job
        return job

    original = old_job("original", "cancelled")
    resumed = old_job("resumed", "cancelled", parent=original)
    old_job("finished", "completed", True, resumed)
    old_job("other_branch", "cancelled", parent=original)
    other = old_job("other", "cancelled")
    imported = old_job("imported", "imported", parent=other)
    old_job("finished_import", "completed", True, imported)
    visible = {row["job_id"] for row in request(url, "/checkpoints")["checkpoints"]}
    assert {label for label, job in jobs.items() if job in visible} == {
        "finished", "other_branch", "other", "finished_import"}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ecell-workflow-") as folder:
        temp_root = Path(folder) / ".build/tmp"
        temp_root.mkdir(parents=True)
        os.environ["ECELL_WORKSPACE"] = str(Path(folder).resolve())
        os.environ.update(TEMP=str(temp_root), TMP=str(temp_root), TMPDIR=str(temp_root))
        os.environ["ECELL_CHECKPOINT_DIR"] = str(Path(folder) / "persistent-checkpoints")
        with running_engine(Path(sys.argv[1]).resolve(), ["--port", "0"], Path(folder), "workflow-alternate-port") as url:
            verify(url)
            verify_cancellation(url, temp_root)
            checkpoint_data = checkpoint_workflow(url)
        with running_engine(Path(sys.argv[1]).resolve(), ["--port", "0"], Path(folder), "checkpoint-engine-restart") as url:
            checkpoint_after_restart(url, *checkpoint_data)
            recovered_job = verify_recovery_menu(url, Path(os.environ["ECELL_CHECKPOINT_DIR"]))
        with running_engine(Path(sys.argv[1]).resolve(), ["--port", "0"], Path(folder), "recovery-menu-restart") as url:
            visible = {row["job_id"] for row in request(url, "/checkpoints")["checkpoints"]}
            assert recovered_job in visible and checkpoint_data[0] in visible
            assert checkpoint_data[2] in visible
            verify_legacy_recovery_menu(url, Path(os.environ["ECELL_CHECKPOINT_DIR"]))
    print("PACKAGED WORKFLOW VERIFIED", flush=True)
