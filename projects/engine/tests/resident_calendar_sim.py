"""Exact event-calendar checks. Run with the packaged engine and RESIDENT_OUTPUT."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from lsym_resident import Model, Species, Rule, Simulator, State, PARTICLE_DTYPE

METAL = sys.platform == "darwin"
GPU = [] if os.getenv("RESIDENT_NO_GPU") else (
    [("metal", 1, 0), ("metal", 4, 0)] if METAL else [("cuda", 1, 1), ("cuda", 1, 8)])


def fixture(species, clocks, edges, rules, target=None, sites=128, alpha=None):
    m = Model()
    m.species, m.rules, m.capacity, m.sites = 32, len(rules), sites, sites
    for i in range(m.species):
        m.sp[i] = Species(0, 3, int(i == 0), 0, clocks.get(i, math.inf), (alpha or {}).get(i, 1.))
    for i, rule in enumerate(rules):
        m.rr[i] = Rule(*rule)
    base = np.full(m.sites, -1, dtype=np.int32)
    if target is not None:
        # A (2) lives in volume 0. B (3) needs an empty site on support 1.
        m.sp[1] = Species(1, 2, 1, 0, math.inf, 1.)
        m.sp[3] = Species(1, 2, 0, 0, math.inf, 1.)
        base[target] = -2
    owner = base.copy()
    particles = np.array([(i, sp, i+1) for i, sp in enumerate(species)], dtype=PARTICLE_DTYPE)
    owner[:len(species)] = np.arange(len(species))
    neighbors = np.repeat(np.arange(m.sites, dtype=np.int32)[:, None], 12, axis=1)
    for site, dest in edges.items():
        neighbors[site] = dest
    prepared = SimpleNamespace(model=m, names=[str(i) for i in range(32)], base=base,
                               source_products=None, contacts=None,
                               neighbors=neighbors, fingerprint=hashlib.sha256(
                                   bytes(m)+base.tobytes()+neighbors.tobytes()).hexdigest())
    return prepared, particles, owner


def snapshot(sim):
    s, p, owner = sim.snapshot()
    assert s.done and not s.error and s.partial == -1
    s.rounds = 0
    return hashlib.sha256(bytes(s)+p[:s.high].tobytes()+owner.tobytes()).hexdigest()


def check(name, data, bounds, seed, validate):
    reference = []
    configs = [("cpu", 1, 0), ("cpu", 4, 0)] + GPU
    for backend, threads, blocks in configs:
        with Simulator(*data, seed, backend, threads) as sim:
            frames = []
            for i, t in enumerate(bounds):
                sim.run_until(t, blocks=blocks, lanes=32 if i % 2 == 0 else 256)
                frames.append(snapshot(sim))
                if not i:
                    cp = sim.checkpoint()
                    validate(*sim.snapshot())
            if not reference:
                reference = frames
            assert frames == reference, (name, seed, backend, blocks)
            if backend == "metal" and name.startswith("volume-"):
                # The blocked control distinguishes the compact path from the
                # old unconditional dispatch. Require real work on all others.
                assert (sim.metal_steps > 0) == (not name.startswith("volume-blocked")), (name, sim.metal_steps)
            sim.restore(cp)
            for i, t in enumerate(bounds[1:], 1):
                sim.run_until(t, blocks=9-blocks if blocks else 0, lanes=128)
                assert snapshot(sim) == reference[i], (name, seed, backend, blocks, "restore")
    records.append(dict(name=name, seed=seed, hashes=reference))


def lowest(s, p, owner):
    # The lowest-index species was deliberately placed in the last slot.
    assert owner[64] == 30 and p[30]["species"] == 1


def activated(s, p, owner):
    assert s.active[4] and s.counts[4] == 1 and owner[2] == 0


def converted(s, p, owner):
    assert s.active[4] and s.active[5] and s.counts[5] == 1


def many(s, p, owner):
    assert s.event > 100 and s.counts[2]+s.counts[3] == 32


def empty(s, p, owner):
    assert not sum(s.counts) and (owner < 0).all()


def pure_volume(s, p, owner):
    # Mobile species have different clocks and compete for empty sites.
    # Every third particle is an immobile obstacle.
    assert np.array_equal(p["species"][:s.high], 2 + np.arange(s.high) % 3)
    obstacles = np.arange(2, s.high, 3)
    assert np.array_equal(p["site"][obstacles], obstacles)
    assert np.array_equal(owner[p["site"][:s.high]], np.arange(s.high))
    assert np.any(p["site"][:s.high] >= s.high)


def vacancy_chain(s, p, owner):
    # 0 wins over 3, 1 and 2 follow 0, and 7 follows 2. A swap cannot
    # move either participant. A later slot cannot free a site for an earlier one.
    assert list(p["site"][:8]) == [8, 0, 1, 3, 4, 5, 6, 2]
    assert owner[7] == -1 and np.array_equal(owner[p["site"][:8]], np.arange(8))


def stationary(s, p, owner):
    assert np.array_equal(owner[:s.high], np.arange(s.high))


records = []
for seed in (42, 1005, 2**64-1):
    check("volume-chain", fixture([2]*8, {2: .125},
          dict(enumerate([8, 0, 1, 8, 3, 6, 5, 2])), []),
          [.125, .1875, .25, .6], seed, vacancy_chain)
    check("volume-blocked", fixture([2]*32, {2: .125}, {i: (i+1)%32 for i in range(32)}, []),
          [.125, .1875, .25, .6], seed, stationary)
    check("volume-blocked-127", fixture([2]*127, {2: .125}, {i: (i+1)%127 for i in range(127)}, []),
          [.125, .1875, .25, .6], seed, stationary)
    # Cross the 8 x 32 direct-register limit in both directions. The first
    # observation is a fractional move. Restart it with a different launch.
    for n in (127, 128, 129, 255, 256, 257, 2049):
        data = fixture([2 + i % 3 for i in range(n)], {2: .03125, 3: .0625},
                       {i: (i+n) % (2*n) for i in range(2*n)}, [], sites=2*n, alpha={3: .625})
        check("volume-%d" % n, data, [.015625, .046875, .125, .1501], seed, pure_volume)
    check("ties", fixture(range(31, 0, -1), {i: .03125 for i in range(1, 32)},
                          {i: 64 for i in range(31)}, []),
          [.03125, .15625, .15627, .901], seed, lowest)
    collide = [(2, 2, 3, 4, -1, 0, 1., 1.)]
    check("activate-earlier", fixture([2, 3], {2: .125, 3: .5, 4: .03125}, {0: 1, 1: 2}, collide),
          [.1875, .2, .5], seed, activated)
    check("zero-to-positive", fixture([2, 3], {2: .125, 3: .5, 4: .03125}, {0: 1},
          collide + [(1, 4, -1, 5, -1, 0, 1000., 0.)]), [.25, .48, 1.], seed, converted)
    # The 64 rates are interleaved by species and span several orders of magnitude.
    # This forces many consecutive reactions between two diffusion steps.
    rates = [(1, 2+i%2, -1, 3-i%2, -1, 0, 5.*10**(-(i//2 % 6)), 0.) for i in range(64)]
    check("64-unary", fixture([2, 3]*16, {2: .25, 3: .25}, {}, rates),
          [.5, .517, .777, 1.], seed, many)
    check("positive-to-zero", fixture([2]*16, {2: .005}, {}, [(1, 2, -1, -1, -1, 0, 500., 0.)]),
          [.1, .151, .37], seed, empty)
    check("inactive", fixture([], {}, {}, []), [.125, .5, 1.], seed, empty)

def blocked(s, p, owner):
    assert s.event > 64 and s.counts[2] == 1 and owner[0] == 0


def relocated(s, p, owner):
    assert s.counts[3] == 1 and owner[64] >= 0 and p[owner[64]]["species"] == 3


def switched(s, p, owner):
    assert s.counts[4] == 1 and s.counts[2] == 0


release = (1, 2, -1, 3, -1, 0, 1.e6, 0.)
switch = (1, 2, -1, 4, -1, 0, 1.e4, 0.)
for seed in (42, 1005, 2**64-1):
    # The first target cannot be reached. A walk can change that, and
    # scheduling must stop at this walk even inside a group of 32 clocks.
    check("blocked", fixture([2], {}, {}, [release], 64),
          [.0002, .000201, .001], seed, blocked)
    check("walk-opens-site", fixture([2], {2: .00025}, {0: 1, 1: 64}, [release], 64),
          [.00035, .001, .002], seed, relocated)
    # Rejection for one A says nothing about another A with free neighbors.
    check("two-reactants", fixture([2, 2], {}, {1: 64}, [release], 64),
          [.0002, .001, .002], seed, relocated)
    for i, rules in enumerate(([release, switch], [switch, release])):
        check("competing-rule-%d" % i, fixture([2], {}, {}, rules, 64),
              [.002, .003, .004], seed, switched)


def counter_limit(data):
    # The next event ID must never wrap into Philox streams already used.
    # Check both sides of the 32-clock batching threshold.
    snapshots = []
    configs = [("cpu", 0)] + ([("metal", 0)] if METAL else [("cuda", 1), ("cuda", 8)])
    for backend, blocks in configs:
        with Simulator(*data, 42, backend, 1) as sim:
            sim.run_until(.0001, blocks=blocks)
            cp = sim.checkpoint()
            for left in (1, 31, 32, 33, 64, 65, 99):
                initial = State.from_buffer_copy(cp["state"])
                initial.event = 0xffffffff-left
                sim.restore(dict(cp, state=bytes(initial)))
                try:
                    sim.run_until(.001, blocks=blocks)
                except RuntimeError as err:
                    assert "Resident state error 4" in str(err), err
                else:
                    raise AssertionError("event ID reused")
                s, p, owner = sim.snapshot()
                assert s.error == 4 and s.event == 0xffffffff and s.done
                s.rounds = 0
                state = hashlib.sha256(bytes(s)+p[:s.high].tobytes()+owner.tobytes()).hexdigest()
                snapshots.append(dict(backend=backend, blocks=blocks, left=left, sha256=state))
    for left in {t["left"] for t in snapshots}:
        assert len({t["sha256"] for t in snapshots if t["left"] == left}) == 1
    return snapshots

if GPU:
    limits = counter_limit(fixture([2], {}, {}, [release], 64))
    # Enough complete walks to exhaust the event ID even with 99 left.
    limits += counter_limit(fixture([2], {2: .000005}, {0: 1, 1: 0}, []))
    print("PASS", len(limits), "event limit checks", flush=True)

Path(os.environ["RESIDENT_OUTPUT"]).write_text(json.dumps(records, indent=2), encoding="utf-8")
print("PASS", len(records), "calendar fixtures, including restore", flush=True)
if METAL and GPU:
    print("PASS Metal volume and restart", len(records), len(limits), flush=True)
