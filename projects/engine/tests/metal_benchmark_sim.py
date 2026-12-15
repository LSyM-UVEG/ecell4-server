"""Pair the packaged Metal code with the previous dylib on this same Mac."""
import hashlib
import json
import os
import platform
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lsym_resident as runtime
from parser import ECell4Parser
from resident_model_helpers import volume

assert sys.platform == 'darwin' and getattr(sys, 'frozen', False)
baseline = Path(os.environ['LSYM_METAL_BASELINE']).resolve(strict=True)
os.environ.pop('LSYM_RESIDENT_LIBRARY', None)
os.environ.pop('LSYM_METAL_PROFILE', None)
os.environ.pop('LSYM_METAL_DIRECT', None)
intel = platform.machine() == 'x86_64'
new = runtime.library()
assert hasattr(new, 'resident_metal_metrics')
runtime._LIB = None
os.environ['LSYM_RESIDENT_LIBRARY'] = str(baseline)
old = runtime.library()
assert not hasattr(old, 'resident_metal_metrics')
runtime._LIB = None
os.environ['LSYM_RESIDENT_LIBRARY'] = str(Path(os.environ['LSYM_METAL_SURFACE_BASELINE']).resolve(strict=True))
hybrid = runtime.library()
assert hasattr(hybrid, 'resident_metal_metrics') and hybrid._handle != new._handle
del os.environ['LSYM_RESIDENT_LIBRARY']
runtime._LIB = new


def fixture(case, seed):
    if case != 'surface':
        return *volume(case, seed, 8192), {}
    path = Path(__file__).resolve().parents[2] / 'server/tests/fixtures/minde_surface.json'
    request = json.loads(path.read_bytes())
    request['simulation'].update(random_seed=seed, spatiocyte_executor='metal')
    code = ECell4Parser(request).generatePython('unused.json').split('\nprogress_file =', 1)[0]
    scope = {'__file__': __file__, '__name__': 'fixture'}
    exec(code, scope)
    world, sim, _, _ = scope['initialize_run'](0)
    return scope['model'], world, sim, {'fixed_structures': {'cytoplasm', 'cytoplasm_surface'}}


def measure(case, prepared, native, seed, variant, diagnostic=False):
    reference = hybrid if case == 'surface' else old
    runtime._LIB = reference if variant == 'old' else new
    backend = 'cpu' if variant in ('cpu', 'threads') else 'metal'
    if diagnostic:
        os.environ['LSYM_METAL_PROFILE'] = '1'
    if variant == 'direct':
        os.environ['LSYM_METAL_DIRECT'] = '1'
    try:
        with prepared.instantiate(native, seed, backend, 1 if variant == 'cpu' else 4) as sim:
            start = time.perf_counter_ns()
            sim.run_until(0.01 if case == 'surface' else 0.2)
            elapsed = time.perf_counter_ns() - start
            state, particles, owners = sim.snapshot()
            assert state.done and not state.error and state.partial == -1
            state.rounds = 0
            digest = hashlib.sha256(bytes(state)+particles[:state.high].tobytes()+owners.tobytes()).hexdigest()
            steps = sim.metal_steps
            assert (steps > 0) == (backend == 'metal')
            row = dict(variant=variant, ns=elapsed, sha256=digest, steps=steps)
            if variant in ('new', 'direct') or (variant == 'old' and case == 'surface'):
                row.update(sim.metal_metrics())
                assert 0 < row['submissions'] <= steps
                if variant == 'direct' and case == 'diffusion' and intel:
                    assert row['generated'] == 0 and row['submissions'] == steps, row
                elif variant in ('new', 'direct'):
                    assert row['generated'] == steps, row
                    if variant == 'direct':
                        assert row['submissions'] == steps, row
                    else:
                        assert row['submissions'] < steps, row
                        if case != 'diffusion' or intel:
                            assert row['ordered'] > 0, row
            return row
    finally:
        os.environ.pop('LSYM_METAL_PROFILE', None)
        os.environ.pop('LSYM_METAL_DIRECT', None)
        runtime._LIB = new


for case in ('diffusion', 'reaction', 'surface'):
    pairs = []
    for seed in range(999, 1005):
        model, world, native, options = fixture(case, seed)
        prepared = runtime.PreparedModel(model, world, native, **options)
        cpu = measure(case, prepared, native, seed, 'cpu')
        threads = measure(case, prepared, native, seed, 'threads')
        assert threads['sha256'] == cpu['sha256'], (case, seed)
        for rep in range(1 if seed == 999 else 3):
            order = ('old', 'new') if (seed + rep) % 2 == 0 else ('new', 'old')
            if case != 'diffusion' or intel:
                pos = (seed + rep) % 3
                order = (*order[:pos], 'direct', *order[pos:])
            rows = {k: measure(case, prepared, native, seed, k) for k in order}
            assert all(r['sha256'] == cpu['sha256'] for r in rows.values()), (case, seed, rep)
            if case == 'surface':
                assert rows['new']['generated'] > rows['old']['generated']
            if seed != 999:
                pairs.append(rows['new']['ns'] / rows['old']['ns'])
                print('METAL_PAIR', json.dumps(dict(case=case, seed=seed, rep=rep, order=order,
                      cpu=cpu, threads=threads, **rows)), flush=True)
        if seed == 1004:
            profile = measure(case, prepared, native, seed, 'new', True)
            assert profile['sha256'] == cpu['sha256'] and profile['wait_ns'] > 0
            print('METAL_PROFILE', json.dumps(dict(case=case, seed=seed, **profile)), flush=True)
    print('PASS Metal paired', case, len(pairs), statistics.median(pairs), flush=True)
