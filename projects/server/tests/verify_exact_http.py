"""Compare uninterrupted and hard-exit/restarted runs in the packaged engine.

Every simulation, native snapshot and recovery uses the actual executable.
The host Python only drives HTTP and compares JSON without numeric tolerances.
"""
import copy
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from smoke_engine import running_engine, request
from verify_workflow_http import stream
from test_exact_checkpoints import ExactCheckpointTests, surface_config

FIELDS = ('timeseries', 'positions_history', 'history_times', 'rng_frames', 'species_names')


def equal(actual, expected):
    for field in FIELDS:
        assert actual.get(field) == expected.get(field), f'Exact comparison failed: {field}'


def result(url, config, path='/simulate_stream'):
    events = stream(url, config, path)
    assert events[-1]['type'] == 'result', events[-1]
    return events[-1]['result']


def verify(binary, folder):
    root = folder / 'persistent-checkpoints'
    os.environ['ECELL_CHECKPOINT_DIR'] = str(root)
    fixture = ExactCheckpointTests()
    cases = [(solver, seed, fixture.config(solver, seed))
             for solver in ('ode', 'gillespie', 'spatiocyte') for seed in (7, 42)]
    cases.append(('spatiocyte-surface-intermediates', 42, surface_config()))
    for solver in ('gillespie', 'spatiocyte'):
        config = fixture.config(solver)
        config['simulation']['random_seed'] = None
        cases.append((solver+'-automatic-seed', None, config))
    with running_engine(binary, ['--port', '0'], folder, 'exact-alternate-port') as url:
        version = request(url, '/version')
        assert 'exact-checkpoints-v1' in version['capabilities']
        for label, seed, config in cases:
            automatic_code = None
            if seed is None:
                automatic_code = request(url, '/generate_script', fixture.periodic(config))['code']
                config = next(ast.literal_eval(node.value) for node in ast.parse(automatic_code).body
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'checkpoint_request' for t in node.targets))
                seed = config['simulation']['random_seed']
                assert type(seed) is int
                config['simulation']['checkpoints_enabled'] = False
            baseline = result(url, config)
            periodic_config = fixture.periodic(config)
            periodic = result(url, periodic_config)
            equal(periodic, baseline)
            final = request(url, f'/checkpoints/{periodic["checkpoint"]["job_id"]}')['payload']
            before = set(root.iterdir())
            code = automatic_code or request(url, '/generate_script', periodic_config)['code']
            interrupted_run = 1 if seed == 42 and label != 'spatiocyte-surface-intermediates' else 0
            condition = f'payload["run_index"] == {interrupted_run} and payload["frame"]["source_time"] >= .0175'
            code = code.replace('        return self.status\n',
                f'        if {condition}: os._exit(73)\n        return self.status\n', 1)
            script = folder / 'interrupted_sim.py'
            script.write_text(code, encoding='utf-8')
            options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
            crash = subprocess.run([str(binary), str(script)], capture_output=True, timeout=300, **options)
            assert crash.returncode == 73, crash.stderr.decode(errors='replace')
            created = set(root.iterdir()) - before
            assert len(created) == 1, created
            job = created.pop().name
            saved = request(url, f'/checkpoints/{job}')
            assert saved['format'] == 'ecell4-recovery-checkpoint-v2'
            assert saved['payload']['run_index'] == interrupted_run
            if label == 'spatiocyte-surface-intermediates':
                assert any(p['species'].startswith('__') and p['particles']
                           for space in saved['payload']['native_state']['spaces'] for p in space)
            recovered = result(url, {}, f'/checkpoints/{job}/resume_stream')
            equal(recovered, baseline)
            recovered_final = request(url, f'/checkpoints/{recovered["checkpoint"]["job_id"]}')['payload']
            for field in ('native_state', 'frame', 'number_observer'):
                assert recovered_final[field] == final[field], field
            digest = hashlib.sha256(json.dumps({key: baseline.get(key) for key in FIELDS},
                sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            print(f'EXACT {label} seed={seed} interrupted_run={interrupted_run+1}: '
                  f'continuous == periodic == hard-exit/resumed; final native state equal; SHA256={digest}', flush=True)

        for legacy in (False, True):
            incompatible = copy.deepcopy(saved)
            if legacy:
                incompatible['format'] = 'ecell4-recovery-checkpoint-v1'
                for key in ('native_state', 'environment', 'resume_dirty'):
                    incompatible['payload'].pop(key)
            else:
                incompatible['payload']['environment']['native_sha256'] = '0' * 64
            raw = json.dumps(incompatible['payload'], sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False, allow_nan=False).encode()
            incompatible['sha256'] = hashlib.sha256(raw).hexdigest()
            imported = request(url, '/checkpoints/import', incompatible)
            assert imported['exact'] == (not legacy)
            try:
                request(url, f'/checkpoints/{imported["job_id"]}/resume_stream', {})
            except RuntimeError as error:
                assert 'HTTP 422' in str(error), error
                assert ('legacy' if legacy else 'same engine build') in str(error), error
            else:
                raise AssertionError('Incompatible checkpoint was resumed')
        print('HTTP 422 for incompatible build and legacy snapshots; export/import retained OK', flush=True)
    print('PACKAGED EXACT RECOVERY VERIFIED: 9 cases, 3 solvers, explicit and automatic seeds, both repeat positions, surface intermediates', flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='ecell-exact-http-') as temporary:
        verify(Path(sys.argv[1]).resolve(strict=True), Path(temporary))
