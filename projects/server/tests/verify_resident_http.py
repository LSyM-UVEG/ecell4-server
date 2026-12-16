"""Cross-check resident schedulers through the packaged HTTP worker."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from verify_workflow_http import frame as saved_frame, payload, request, running_engine, stream


def fixture():
    body = payload()
    body["species"].append(dict(id="c", name="C", D=0.1, radius=0.025))
    body["initial_conditions"] = [dict(species_id=s, amount=350) for s in ("a", "b")]
    body["reactions"] = [
        dict(id="bind", reactants=["a", "b"], products=["c"], k=0.035),
        dict(id="unbind", reactants=["c"], products=["a", "b"], k=2)]
    body["observers"] = [dict(type="FixedIntervalNumberObserver", interval=0.01)]
    body["simulation"].update(num_snapshots=5, duration=0.125)
    return body


def verify(url):
    gpu = "metal" if sys.platform == "darwin" else "cuda"
    assert request(url, "/version")["spatiocyte_executors"] == ["auto", "cpu", "threads", gpu, "native"]
    body = fixture()
    config = body["simulation"]
    reference = None
    executors = ["cpu", "threads", "auto"]
    if sys.platform == "darwin":
        framework = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        framework.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        if framework.MTLCreateSystemDefaultDevice():
            executors.append("metal")
        else:
            print("NO METAL DEVICE on this runner", flush=True)
    elif os.getenv("ECELL_TEST_CUDA") == "1":
        executors.append("cuda")
    for choice in executors:
        config["spatiocyte_executor"] = choice
        final = stream(url, body, "/simulate_stream?live_results=true")[-1]
        assert final["type"] == "result", final.get("detail")
        result = final["result"]
        runs = result["execution"]["runs"]
        assert [r["seed"] for r in runs] == [42, 43]
        assert all(r["actual"] == ("cpu" if choice == "auto" else choice) for r in runs), runs
        if choice == "metal":
            assert all(r["metal_steps"] > 0 for r in runs), runs
        if choice == "cuda":
            assert all(r["blocks"] > 0 for r in runs), runs
        if choice == "threads":
            assert all(r["threads"] >= 2 for r in runs)
        fields = [result[key] for key in ("timeseries", "positions_history", "history_times")]
        if reference is None:
            reference = fields
            assert len(fields[1]) == len(fields[2]) == 6 and fields[2][-1] == 0.125
            assert fields[0][0] != fields[0][1]
            for rows in fields[0]:
                assert len(rows) == 13 and any(row[-1] > 0 for row in rows)
                assert all(a+c == b+c == 350 for _, a, b, c in rows)
            for t, frame in zip(fields[2], fields[1]):
                counts = [len(frame[k]) for k in "ABC"]
                assert counts[0]+counts[2] == counts[1]+counts[2] == 350
                for row in fields[0][0]:
                    if abs(row[0]-t) < 1e-12:
                        assert row[1:] == counts
        assert fields == reference, choice
        print("PASS", choice, runs[0], flush=True)
    if gpu in executors:
        # A small frame must keep its GPU even though a fresh auto run
        # with this population would choose a single CPU thread.
        point = saved_frame(result, -1)
        point.update(source_executor=gpu, source_time=240.0)
        continued = dict(body, initial_conditions=[], initial_state=point,
                         simulation=dict(config, spatiocyte_executor="auto", repeat_count=1))
        resumed = request(url, "/simulate", continued)
        run, = resumed["execution"]["runs"]
        assert run["actual"] == gpu and run["requested"] == "auto", run
        assert run["metal_steps" if gpu == "metal" else "blocks"] > 0, run
        assert resumed["history_times"][0] == 240 and resumed["history_times"][-1] == 240.125
        assert resumed["positions_history"][0] == result["positions_history"][-1]
        print("PASS auto frame", gpu, run, flush=True)
    config.update(spatiocyte_executor="auto", save_random_state=True)
    saved = request(url, "/simulate", body)
    assert saved["execution"]["runs"][0]["actual"] == "native" and saved["rng_frames"]
    config.update(spatiocyte_executor="threads")
    assert stream(url, body)[-1]["type"] == "error"
    print("RESIDENT VERIFIED", executors, flush=True)
    return executors


def verify_metal_recruitment(url):
    # Eight coupled rules, then an isolated two-product collision in a
    # deliberately crowded membrane. Compare every frame and every count.
    from verify_resident_minde_http import initialize, run
    model = json.loads((Path(__file__).parent / "fixtures/minde_surface.json").read_bytes())
    for mode in ("full", "recruitment"):
        if mode == "recruitment":
            model["reactions"] = [model["reactions"][1]]
            model["reactions"][0]["k"] = 0.8
            initialize(model, {"MinD": 600, "MinDatp": 2200})
        ref, counts = run(url, model, "cpu")
        metal, _ = run(url, model, "metal", ref["sites"]["total"])
        assert metal["run"]["metal_steps"] > 0
        assert ref["trajectory_sha256"] == metal["trajectory_sha256"]
        if mode == "recruitment":
            assert counts[-1]["MinD"] > counts[0]["MinD"]
        print("PASS Metal MinDE", mode, metal["trajectory_sha256"], flush=True)


def verify_metal_calendar(binary, folder):
    # Exercise the actual embedded dylib, without allowing an environment
    # override to substitute a development build or skip the GPU checks.
    env = os.environ.copy()
    for name in ("RESIDENT_NO_GPU", "LSYM_RESIDENT_LIBRARY"):
        env.pop(name, None)
    tests = Path(__file__).resolve().parents[2] / "engine/tests"
    for suite in ("calendar", "volume_validation"):
        env["RESIDENT_OUTPUT"] = str(folder / (suite + ".json"))
        subprocess.run([str(binary), str(tests / f"resident_{suite}_sim.py")],
                       env=env, check=True, timeout=300)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(sys.argv[1]).resolve()
        with running_engine(binary, ["--port", "0"], Path(temp), "resident") as engine:
            executors = verify(engine)
            if "metal" in executors:
                verify_metal_recruitment(engine)
        if "metal" in executors:
            verify_metal_calendar(binary, Path(temp))
