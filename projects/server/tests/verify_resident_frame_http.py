"""Validate a frame restart through the packaged HTTP engine and an optional WT fixture."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

from verify_workflow_http import frame, request, running_engine, stream
from verify_resident_http import fixture


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def restart(url, source, backend, duration):
    body = deepcopy(source)
    body["simulation"].update(spatiocyte_executor=backend, duration=duration)
    start = body["initial_state"]["source_time"]
    events = stream(url, body, "/simulate_stream?live_results=true")
    assert events[-1]["type"] == "result", events[-1].get("detail")
    progress = [e for e in events if e["type"] == "progress"]
    # Progress is polled every 250 ms. Only the result guarantees the last instant.
    assert progress[0]["current_time"] == start
    assert all(e["start_time"] == start and e["end_time"] == start + duration for e in progress)
    assert all(start <= e["live_sample"]["time"] <= start + duration for e in progress if "live_sample" in e)
    assert all(start <= e["current_time"] <= start + duration for e in progress)
    result = events[-1]["result"]
    assert result["start_time"] == start and result["end_time"] == start + duration
    assert not result["rng_state_restored"] and not result["rng_frames"]
    info = result["execution"]["runs"]
    assert len(info) == body["simulation"]["repeat_count"]
    for i, run in enumerate(info):
        assert run["actual"] == backend and run["source_time"] == start
        assert run["continuation"] == "positions" and run["rng_restored"] is False
        assert run["seed"] == (body["simulation"]["random_seed"] + i) % (2**31)
        if backend == "cuda":
            assert run["blocks"] > 0 and run["events"] > 0
    initial = body["initial_state"]
    t = result["history_times"]
    assert t[0] == start and t[-1] == start + duration
    assert len(t) == len(result["positions_history"]) and all(a < b for a, b in zip(t, t[1:]))
    for species in body["species"]:
        points = initial["positions"][species["id"]]
        assert result["positions_history"][0][species["name"]] == points
    for series in result["timeseries"]:
        assert series[0] == [start, *(initial["counts"][sp["id"]] for sp in body["species"])]
        assert all(start <= a[0] < b[0] <= start + duration for a, b in zip(series, series[1:]))
    return result


def trajectory(result):
    return [result[k] for k in ("timeseries", "positions_history", "history_times", "site_occupancy")]


def verify_wt(url, body, original, output):
    # The fixture must have been built by the editor from the original 120 s frame.
    src = json.loads(original.read_bytes())
    assert src["history_times"][-1] == 120 and src["rng_frames"] is None
    assert src["execution"]["runs"][0]["actual"] == "cuda"
    assert body["initial_state"]["source_frame"] == len(src["history_times"]) == 241
    assert body["initial_state"]["source_time"] == 120
    assert body["simulation"]["duration"] == 120 and body["simulation"]["spatiocyte_executor"] == "cuda"
    assert body["simulation"]["random_seed"] == 42
    result = restart(url, body, "cuda", 120)
    assert result["positions_history"][0] == src["positions_history"][-1]
    assert result["timeseries"][0][0] == src["timeseries"][0][-1]
    rows, = result["timeseries"]
    assert len(rows) == 1001 and all(row[0] == 120+i*.12 for i, row in enumerate(rows))
    assert result["history_times"] == [120+i*.5 for i in range(241)]
    names = result["species_names"]
    assert names == ["D_ATP", "D_ADP", "E", "D", "DE", "E_release"]
    def conserved(values):
        atp, adp, e, d, de, release = values
        assert min(values) >= 0 and atp+adp+d+de == 4002 and e+de+release == 1040
    for row in rows:
        conserved(row[1:])
    for index, positions in enumerate(result["positions_history"]):
        counts = [len(positions[n]) for n in names]
        conserved(counts)
        assert len({tuple(p) for particles in positions.values() for p in particles}) == sum(counts)
        if index % 6 == 0:
            assert counts == rows[index//6*25][1:]
    sites, = result["site_occupancy"]
    assert sites["total"] == src["site_occupancy"][0]["total"] == sites["occupied"] + sites["free"]
    assert sites["occupied"] == sum(rows[-1][4:])
    report = dict(source=original.parent.name, source_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                  first=rows[0], last=rows[-1], samples=len(rows), frames=len(result["history_times"]),
                  sites=sites, elapsed_seconds=result["elapsed_seconds"], timeline_sha256=digest(trajectory(result)),
                  execution=result["execution"], initial_positions_sha256=digest(result["positions_history"][0]),
                  prefix={})
    print("WT full", report, flush=True)
    # 3 s is an exact common boundary for 0.12 s counts and 0.5 s frames.
    for backend in ("cpu", "threads"):
        other = restart(url, body, backend, 3.)
        assert other["timeseries"] == [rows[:26]]
        assert other["history_times"] == result["history_times"][:7]
        assert other["positions_history"] == result["positions_history"][:7]
        report["prefix"][backend] = dict(run=other["execution"]["runs"][0], samples=26, frames=7,
                                          sha256=digest(trajectory(other)))
        print("WT prefix", backend, report["prefix"][backend], flush=True)
    assert report["prefix"]["cpu"]["sha256"] == report["prefix"]["threads"]["sha256"]
    if output:
        result.pop("saved_data", None)
        output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    return report


def verify(url, cuda):
    assert "resident-frame-v1" in request(url, "/version")["capabilities"]
    body = fixture()
    config = body["simulation"]
    config.update(spatiocyte_executor="cpu")
    src = request(url, "/simulate", body)
    body.update(initial_state=frame(src, 2), initial_conditions=[])
    body["initial_state"]["source_time"] = 120.25
    reference = None
    checks = {}
    for backend in ["cpu", "threads"] + (["cuda"] if cuda else []):
        result = restart(url, body, backend, .125)
        assert len(result["timeseries"][0]) == 13
        assert result["history_times"] == [120.25 + .125*i/5 for i in range(6)]
        if reference is None:
            reference = result
        assert trajectory(result) == trajectory(reference)
        checks[backend] = digest(trajectory(result))
    # A shift of origin must not change the number or times of physical steps.
    body["initial_state"]["source_time"] = 0.
    zero = restart(url, body, "cpu", .125)
    assert zero["positions_history"] == reference["positions_history"]
    for a, b in zip(zero["timeseries"], reference["timeseries"], strict=True):
        assert [[120.25+r[0], *r[1:]] for r in a] == b
    config["spatiocyte_executor"] = "cuda" if cuda else "threads"
    for flag in ("save_random_state",) if cuda else ("save_random_state", "checkpoints_enabled"):
        config[flag] = True
        assert stream(url, body)[-1]["type"] == "error"
        config[flag] = False
    points = body["initial_state"]["positions"]["a"]
    points[1] = points[0]
    assert stream(url, body)[-1]["type"] == "error"
    print("FRAME VERIFIED", checks, flush=True)
    return checks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--wt-request", type=Path)
    cli.add_argument("--wt-source", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--report", type=Path, required=True)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        with running_engine(args.binary.resolve(), ["--port", "0"], Path(folder), "frame") as url:
            if args.wt_request:
                report = verify_wt(url, json.loads(args.wt_request.read_bytes()), args.wt_source, args.output)
            else:
                report = verify(url, args.cuda)
            args.report.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
