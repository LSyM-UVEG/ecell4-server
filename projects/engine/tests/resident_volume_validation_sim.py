"""Full periodic HCP fixtures. The packaged executable must use its own library."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

tests = Path(__file__).resolve().parent
sys.path.insert(0, str(tests))
if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(tests.parent / 'backends/cuda/resident'))
from lsym_resident import PreparedModel
from resident_model_helpers import volume

configs = [('cpu', 1), ('cpu', 4)]
if not os.environ.get('RESIDENT_NO_GPU'):
    configs.append(('metal', 4) if sys.platform == 'darwin' else ('cuda', 1))
rows = []
for case in ('diffusion', 'reaction'):
    timings = {f'{b}-{n}': [] for b, n in configs}
    for seed in range(1000, 1005):
        model, world, native = volume(case, seed, 8192)
        prepared = PreparedModel(model, world, native)
        hashes = set()
        offset = (seed-1000) % len(configs)
        for backend, threads in configs[offset:] + configs[:offset]:
            with prepared.instantiate(native, seed, backend, threads) as sim:
                start = time.perf_counter()
                sim.run_until(.2)
                timings[f'{backend}-{threads}'].append(time.perf_counter()-start)
                if backend == 'metal':
                    assert sim.metal_steps > 0, (case, seed)
                state, particles, owners = sim.snapshot()
                assert state.done and not state.error and state.partial == -1
                digest = hashlib.sha256(particles[:state.high].tobytes()+owners.tobytes()).hexdigest()
                state.rounds = 0  # Executor diagnostics are not physical state.
                hashes.add((digest, bytes(state)))
        assert len(hashes) == 1, (case, seed)
        rows.append(dict(case=case, seed=seed, hash=digest))
    print('HCP median seconds', case, {b: statistics.median(t) for b, t in timings.items()}, flush=True)
Path(os.environ['RESIDENT_OUTPUT']).write_text(json.dumps(rows, indent=2))
print('10 full 3D states matched across executors')
if ('metal', 4) in configs:
    print('PASS Metal HCP', len(rows), flush=True)
