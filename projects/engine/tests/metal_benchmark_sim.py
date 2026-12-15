"""Pair the packaged Metal code with the previous dylib on this same Mac."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lsym_resident as runtime
from resident_model_helpers import volume

assert sys.platform == 'darwin' and getattr(sys, 'frozen', False)
baseline = Path(os.environ['LSYM_METAL_BASELINE']).resolve(strict=True)
os.environ.pop('LSYM_RESIDENT_LIBRARY', None)
os.environ.pop('LSYM_METAL_PROFILE', None)
new = runtime.library()
assert hasattr(new, 'resident_metal_metrics')
runtime._LIB = None
os.environ['LSYM_RESIDENT_LIBRARY'] = str(baseline)
old = runtime.library()
assert not hasattr(old, 'resident_metal_metrics')
del os.environ['LSYM_RESIDENT_LIBRARY']
runtime._LIB = new


def measure(prepared, native, seed, variant, diagnostic=False):
    runtime._LIB = old if variant == 'old' else new
    backend = 'cpu' if variant == 'cpu' else 'metal'
    if diagnostic:
        os.environ['LSYM_METAL_PROFILE'] = '1'
    try:
        with prepared.instantiate(native, seed, backend, 1 if variant == 'cpu' else 4) as sim:
            start = time.perf_counter_ns()
            sim.run_until(0.2)
            elapsed = time.perf_counter_ns() - start
            state, particles, owners = sim.snapshot()
            assert state.done and not state.error and state.partial == -1
            state.rounds = 0
            digest = hashlib.sha256(bytes(state)+particles[:state.high].tobytes()+owners.tobytes()).hexdigest()
            steps = sim.metal_steps
            assert (steps > 0) == (backend == 'metal')
            row = dict(variant=variant, ns=elapsed, sha256=digest, steps=steps)
            if variant == 'new':
                row.update(sim.metal_metrics())
                assert 0 < row['submissions'] <= steps and row['generated'] == steps
            return row
    finally:
        os.environ.pop('LSYM_METAL_PROFILE', None)
        runtime._LIB = new


for case in ('diffusion', 'reaction'):
    pairs = []
    for seed in range(999, 1005):
        model, world, native = volume(case, seed, 8192)
        prepared = runtime.PreparedModel(model, world, native)
        cpu = measure(prepared, native, seed, 'cpu')
        for rep in range(1 if seed == 999 else 3):
            order = ('old', 'new') if (seed + rep) % 2 == 0 else ('new', 'old')
            rows = {k: measure(prepared, native, seed, k) for k in order}
            assert all(r['sha256'] == cpu['sha256'] for r in rows.values()), (case, seed, rep)
            if case == 'diffusion':
                assert rows['new']['submissions'] < rows['new']['steps']
            if seed != 999:
                pairs.append(rows['new']['ns'] / rows['old']['ns'])
                print('METAL_PAIR', json.dumps(dict(case=case, seed=seed, rep=rep, order=order,
                      cpu=cpu, **rows)), flush=True)
        if seed == 1004:
            profile = measure(prepared, native, seed, 'new', True)
            assert profile['sha256'] == cpu['sha256'] and profile['wait_ns'] > 0
            print('METAL_PROFILE', json.dumps(dict(case=case, seed=seed, **profile)), flush=True)
    print('PASS Metal paired', case, len(pairs), statistics.median(pairs), flush=True)
