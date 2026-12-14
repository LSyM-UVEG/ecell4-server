"""Verify MinDE against a JSON request exported by buildEcell4Json.

Use the straight or S-shaped control with the original reactions, a single
repeat, a fixed seed, 0.1 s duration and 0.01 s/0.05 s observations. Pass
--cuda on a machine with a CUDA driver. Scratch runs use isolated storage.
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile

from verify_workflow_http import running_engine, request, stream


def inventory(counts):
    d = sum(counts[s] for s in ("MinDatp", "MinDadp", "MinD", "MinDEE"))
    e = sum(counts[s] for s in ("MinEE_C", "MinEE_M", "MinDEE", "MinDEED"))
    return d + 2 * counts["MinDEED"], e


def run(url, raw, executor, capacity=None):
    body = deepcopy(raw)
    body["simulation"]["spatiocyte_executor"] = executor
    last = stream(url, body, "/simulate_stream?live_results=true")[-1]
    assert last["type"] == "result", last.get("detail")
    result = last["result"]
    info, = result["execution"]["runs"]
    assert info["actual"] == ("native" if executor == "auto" else executor), info
    if executor == "cuda":
        assert info["blocks"] > 0 and info["events"] > 0, info
    names = result["species_names"]
    assert len(names) == 7 and "MinDD" not in names
    rows, = result["timeseries"]
    times = result["history_times"]
    assert abs(times[-1] - body["simulation"]["duration"]) < 1e-10
    counts = [dict(zip(names, row[1:], strict=True)) for row in rows]
    assert all(min(c.values()) >= 0 and inventory(c) == inventory(counts[0]) for c in counts)
    for t, frame in zip(times, result["positions_history"], strict=True):
        assert set(frame) == set(names)
        positions = [tuple(xyz) for particles in frame.values() for xyz in particles]
        assert len(set(positions)) == len(positions), "Multiple particles at one site"
        sample = {s: len(frame[s]) for s in names}
        assert inventory(sample) == inventory(counts[0])
        for row, c in zip(rows, counts):
            if abs(row[0] - t) < 1e-10:
                assert sample == c
    sites, = result["site_occupancy"]
    assert sites["occupied"] == sum(sample[s] for s in ("MinD", "MinEE_M", "MinDEE", "MinDEED"))
    assert sites["free"] >= 0 and sites["free"] + sites["occupied"] == sites["total"]
    assert capacity is None or sites["total"] == capacity
    fields = [result[k] for k in ("species_names", "timeseries", "history_times",
                                  "positions_history", "site_occupancy")]
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    summary = dict(run=info, sites=sites, samples=len(rows), frames=len(times),
                   totals=inventory(counts[0]), trajectory_sha256=digest)
    print(executor, info.get("blocks"), digest[:12], sites, flush=True)
    return summary, counts


def initialize(body, amounts):
    body["initial_conditions"] = [dict(species_id=s, amount=n, location="cytoplasm")
                                  for s, n in amounts.items()]


def verify(url, model, cuda, isolated):
    assert [r["id"] for r in model["reactions"]] == [f"R{i}" for i in range(1, 9)]
    results = {}
    results["native"], _ = run(url, model, "native")
    capacity = results["native"]["sites"]["total"]
    for choice in ["cpu", "threads"] + (["cuda"] if cuda else []):
        results[choice], _ = run(url, model, choice, capacity)
        assert results[choice]["trajectory_sha256"] == results["cpu"]["trajectory_sha256"]
    if not isolated:
        return results

    choice = "cuda" if cuda else "cpu"
    results["auto"], _ = run(url, model, "auto", capacity)
    assert results["auto"]["trajectory_sha256"] == results["native"]["trajectory_sha256"]
    for reaction in model["reactions"]:
        # Supply actual reactants. The full model starts with neither MinDatp
        # nor MinD, so simply removing the other rules cannot test R1/R2.
        body = deepcopy(model)
        body["reactions"] = [reaction]
        initialize(body, {s: 2200 if s == "MinDatp" else 600
                          for s in reaction["reactants"] if s != "cytoplasm_surface"})
        summary, rows = run(url, body, choice, capacity)
        delta = Counter(reaction["products"])
        delta.subtract(reaction["reactants"])
        pivot = next(s for s in rows[0] if delta[s])
        extent = 0
        for row in rows:
            previous = extent
            extent = (row[pivot] - rows[0][pivot]) // delta[pivot]
            assert extent >= previous
            assert all(row[s] - rows[0][s] == extent * delta[s] for s in row)
        assert extent > 0, reaction["id"]
        summary["reactions"] = extent
        results[reaction["id"]] = summary
        print(reaction["id"], extent, flush=True)

    for free in (0, 1):
        body = deepcopy(model)
        body["reactions"] = [body["reactions"][1]]
        initialize(body, {"MinD": capacity - free, "MinDatp": 4200})
        # Saturate the remaining site quickly in a contention stress test.
        body["reactions"][0]["k"] = 0.8
        body["simulation"].update(duration=0.01, snapshot_interval=0.01)
        summary, rows = run(url, body, choice, capacity)
        assert rows[-1]["MinD"] == capacity and rows[-1]["MinDatp"] == 4200 - free
        assert summary["sites"]["free"] == 0
        if cuda:
            assert summary["run"]["blocks"] > 1
            scalar, _ = run(url, body, "cpu", capacity)
            assert scalar["trajectory_sha256"] == summary["trajectory_sha256"]
        results[f"vacancies_{free}"] = summary

    invalid = deepcopy(model)
    invalid["reactions"][1]["products"][1] = "MinDEE"
    invalid["simulation"]["spatiocyte_executor"] = choice
    error = stream(url, invalid)[-1]
    assert error["type"] == "error" and "two-product collisions" in error["detail"], error.get("detail")
    if not cuda and os.getenv("ECELL_TEST_NO_CUDA") == "1":
        body = deepcopy(model)
        body["simulation"]["spatiocyte_executor"] = "cuda"
        error = stream(url, body)[-1]
        assert error["type"] == "error" and "cuda" in error["detail"].lower()
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--isolated", action="store_true")
    cli.add_argument("--report", type=Path, required=True)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        with running_engine(args.binary.resolve(), ["--port", "0"], Path(folder), "minde") as url:
            report = dict(version=request(url, "/version"), model=args.model.name,
                          request_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                          cases=verify(url, json.loads(args.model.read_bytes()), args.cuda, args.isolated))
            args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
