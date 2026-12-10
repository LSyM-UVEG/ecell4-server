"""Verify optional live observations through the packaged engine's streaming API."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import urllib.request

from verify_workflow_http import payload, request, running_engine, stream


def observe_and_cancel(url, path, body, after=0):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as response:
        for line in response:
            event = json.loads(line)
            assert event["type"] == "progress", event.get("detail", event["type"])
            sample = event.get("live_sample")
            if sample and sample["frame_time"] > after:
                assert sample["time"] >= sample["frame_time"]
                assert sum(sample["counts"]) == 10
                assert sum(map(len, sample["positions"].values())) == sample["total_particles"] == 10
                print("Live observations before completion", path, sample["time"], flush=True)
                return event
    raise AssertionError("The engine returned a final result without intermediate observations")


def verify(url):
    assert "live-results-v1" in request(url, "/version")["capabilities"]
    for solver in ("ode", "gillespie", "spatiocyte"):
        config = payload(solver)
        regular = stream(url, config)
        assert not any("live_sample" in e for e in regular)
        live = stream(url, config, "/simulate_stream?live_results=true")
        for field in ("timeseries", "positions_history", "history_times"):
            assert regular[-1]["result"][field] == live[-1]["result"][field], (solver, field)
    config = payload()
    config["simulation"].update(duration=4000, num_snapshots=200, repeat_count=1)
    observe_and_cancel(url, "/simulate_stream?live_results=true", config)
    config["simulation"].update(checkpoints_enabled=True, checkpoint_interval=.5, checkpoint_clock="wall")
    event = observe_and_cancel(url, "/simulate_stream?live_results=true", config)
    job = event["checkpoint"]["job_id"]
    for _ in range(120):
        rows = request(url, "/checkpoints")["checkpoints"]
        if any(row["job_id"] == job and row["status"] == "cancelled" for row in rows):
            break
        time.sleep(.25)
    saved = request(url, "/checkpoints/" + job)["payload"]["frame"]["source_time"]
    observe_and_cancel(url, f"/checkpoints/{job}/resume_stream?live_results=true", {}, after=saved)
    print("LIVE RESULTS VERIFIED: optional stream, three solvers, spatial frames, cancellation and resume", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        os.environ["ECELL_CHECKPOINT_DIR"] = str(Path(temp) / "checkpoints")
        with running_engine(Path(sys.argv[1]).resolve(), ["--port", "0"], Path(temp), "live-results") as engine:
            verify(engine)
