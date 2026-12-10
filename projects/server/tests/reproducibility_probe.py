"""Run inside the packaged engine as sim.py, or with the native Python environment.

ECELL_REPRO_PAYLOAD: exported API JSON for the project to compare.
ECELL_REPRO_OUTPUT: output JSON path. Both are required.
ECELL_REPRO_DURATION optionally shortens the run while preserving its original
snapshot/observer intervals. Compare outputs with compare_reproducibility.py.
"""

import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

import ecell4_base
from ecell4_base import spatiocyte
from ecell4_base.core import GSLRandomNumberGenerator, NetworkModel, ReactionRule, Real3, Species

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parser import ECell4Parser


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def registration_order_regression():
    results = []
    for insertion in (("A", "B"), ("B", "A")):
        model = NetworkModel()
        for name in ("A", "B", "C", "D"):
            model.add_species_attribute(Species(name, 0.05, 0.0))
        model.add_reaction_rule(ReactionRule([Species("A")], [Species("C")], 1.0))
        model.add_reaction_rule(ReactionRule([Species("B")], [Species("D")], 2.0))
        world = spatiocyte.World(Real3(1, 1, 1), 0.05)
        world.bind_to(model)
        world.rng().seed(99)
        for name in insertion:
            world.add_molecules(Species(name), {"A": 20, "B": 30}[name])
        # Isolate reaction ordering from the random initial particle placement.
        world.rng().seed(42)
        sim = spatiocyte.Simulator(world, model)
        sim.step()
        results.append({"time": round(world.t(), 12),
                        "counts": [world.num_molecules(Species(n)) for n in ("A", "B", "C", "D")]})
    assert results[0] == results[1], ("Event registration depends on insertion order", results)
    assert results[0]["counts"] == [19, 30, 1, 0], results
    return results


def main():
    revision = getattr(ecell4_base, "__lsym_reproducibility__", None)
    assert revision == "sorted-species-v1", f"Unpatched native library: {revision!r}"
    payload = json.loads(Path(os.environ["ECELL_REPRO_PAYLOAD"]).read_text(encoding="utf-8-sig"))
    parser = ECell4Parser(payload)
    assert parser.simulation["solver"] == "spatiocyte"
    assert parser.simulation["randomSeed"] is not None, "A fixed seed is required"
    setup = "\n".join((parser._genImports(), parser._genModel(), parser._genWorld(),
                       parser._genStructures(), parser._genInitialConditions(),
                       parser._genSimulator(), parser._genObservers()))
    result = {"platform": platform.platform(), "python": platform.python_version(),
              "native_revision": revision, "versions": {n: version(n) for n in ("ecell4", "ecell4_base", "numpy")},
              "payload_sha256": digest(payload), "setup_sha256": digest(setup),
              "registration_order": registration_order_regression()}
    rng = GSLRandomNumberGenerator()
    rng.seed(42)
    result["rng"] = [rng.uniform_int(0, 1000000) for _ in range(128)]
    ctx = {}
    exec(setup, ctx)
    world, sim = ctx["world"], ctx["sim"]
    names = [sp["name"] for sp in parser.species]
    result["species_names"] = names
    snapshots = []

    def capture():
        positions = {}
        for name in names:
            positions[name] = sorted([round(float(v), 12) for v in particle.position()]
                                     for _, particle in world.list_particles(Species(name)))
        snapshots.append({"time": round(world.t(), 12),
                          "counts": [world.num_molecules(Species(n)) for n in names],
                          "positions_sha256": digest(positions)})

    step = parser.simulation["duration"] / parser.simulation["numSnapshots"]
    duration = float(os.environ.get("ECELL_REPRO_DURATION", parser.simulation["duration"]))
    steps = round(duration / step)
    assert abs(steps * step - duration) < 1e-10
    capture()
    for i in range(steps):
        sim.run(step, ctx["observers"])
        capture()
        if (i + 1) % 40 == 0:
            print(f"REPRO_PROGRESS {world.t():g}/{duration:g} s {snapshots[-1]['counts']}", flush=True)
    result["snapshots"] = snapshots
    result["timeseries"] = [[round(float(v), 12) for v in row] for row in ctx["obs_0"].data()]
    Path(os.environ["ECELL_REPRO_OUTPUT"]).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"REPRO_COMPLETE: {len(snapshots)} spatial snapshots, {len(result['timeseries'])} count samples", flush=True)


if __name__ == "__main__":
    main()
