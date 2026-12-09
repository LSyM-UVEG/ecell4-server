"""Exact (no tolerance) comparisons of continuous and crash/restart trajectories."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import create_job, read_latest, require_exact_environment
from parser import ECell4Parser
from test_simulation_workflow import payload, execute, frame


class PausedForComparison(BaseException):
    pass


def surface_config():
    request = payload('spatiocyte')
    request['species'].append({'id': 'c', 'name': 'C', 'radius': .025, 'D': .1})
    for sp in request['species']:
        sp.update(location='Cell', dimension=2 if sp['id'] == 'a' else 3)
    request['structures'] = [{'id': 'cell', 'name': 'Cell', 'dimension': 3,
        'shape': {'type': 'Sphere', 'params': {'center': [.5, .5, .5], 'radius': .4}}}]
    request['initial_conditions'] = [{'species_id': 'a', 'amount': 30, 'location': 'Cell'}]
    request['reactions'] = [{'id': 'desorb', 'reactants': ['a'], 'products': ['b', 'c'], 'k': 25}]
    request['simulation'].update(repeat_count=1, save_random_state=True)
    return request


@unittest.skipUnless(importlib.util.find_spec('ecell4_base'), 'requires the exact native build')
class ExactCheckpointTests(unittest.TestCase):
    def config(self, solver, seed=7):
        request = payload(solver)
        request['simulation'].update(random_seed=seed, save_random_state=solver != 'ode')
        # Birth, death, reversible and second-order reactions exercise event
        # caches, zero/nonzero pools, competing reactions and changing IDs.
        request['reactions'] = [
            {'id': 'ab', 'reactants': ['a'], 'products': ['b'], 'k': 25},
            {'id': 'ba', 'reactants': ['b'], 'products': ['a'], 'k': 8},
            {'id': 'birth', 'reactants': [], 'products': ['a'], 'k': 12},
            {'id': 'death', 'reactants': ['b'], 'products': [], 'k': 2},
            {'id': 'pair', 'reactants': ['a', 'b'], 'products': ['b', 'b'], 'k': .3},
        ]
        return request

    def periodic(self, request):
        request = copy.deepcopy(request)
        request['simulation'].update(checkpoints_enabled=True, checkpoint_interval=.0175, checkpoint_clock='simulation')
        return request

    def run_saved(self, request, folder, resume=None):
        directory = create_job(folder / 'checkpoints')
        output = folder / 'output.json'
        context = {}
        exec(ECell4Parser(request).generatePython(str(output), checkpoint_directory=directory,
                                                 resume_checkpoint=resume), context)
        return json.loads(output.read_text()), read_latest(directory, validate=True)[0]['payload']

    def interrupt(self, request, folder, condition, resume=None, hard=True):
        directory = create_job(folder / 'checkpoints')
        output = folder / 'interrupted-output.json'
        code = ECell4Parser(request).generatePython(str(output), checkpoint_directory=directory, resume_checkpoint=resume)
        action = 'os._exit(73)' if hard else 'raise PausedForComparison()'
        code = code.replace('        return self.status\n',
                            f'        if {condition}: {action}\n        return self.status\n', 1)
        if hard:
            script = folder / 'interrupted.py'
            script.write_text(code, encoding='utf-8')
            env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(folder / 'mpl'))
            options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
            process = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, timeout=240, **options)
            self.assertEqual(process.returncode, 73, process.stderr.decode(errors='replace'))
            context = None
        else:
            code = code.replace('                writer.save({',
                                '                globals()["live_simulation"] = (world, sim, rng_store)\n                writer.save({', 1)
            context = {'PausedForComparison': PausedForComparison}
            with self.assertRaises(PausedForComparison):
                exec(code, context)
        self.assertFalse(output.exists())
        return read_latest(directory, validate=True)[0]['payload'], context

    def assert_results_equal(self, actual, expected):
        for field in ('timeseries', 'positions_history', 'history_times', 'rng_frames', 'species_names'):
            self.assertEqual(actual.get(field), expected.get(field), field)

    def test_exact_results_after_hard_exit_for_every_solver_and_multiple_seeds(self):
        for solver in ('ode', 'gillespie', 'spatiocyte'):
            for seed, run in ((7, 0), (42, 1)):
                with self.subTest(solver=solver, seed=seed, interrupted_run=run + 1), tempfile.TemporaryDirectory() as temporary:
                    folder = Path(temporary)
                    request = self.config(solver, seed)
                    continuous, _ = execute(request)
                    request = self.periodic(request)
                    periodic, final = self.run_saved(request, folder)
                    self.assert_results_equal(periodic, continuous)
                    condition = f'payload["run_index"] == {run} and payload["frame"]["source_time"] >= .0175 and not payload["resume_dirty"]'
                    saved, _ = self.interrupt(request, folder, condition)
                    self.assertEqual(saved['run_index'], run)
                    self.assertFalse(saved['resume_dirty'])  # inside a progress segment
                    recovered, recovered_final = self.run_saved(request, folder, saved)
                    self.assert_results_equal(recovered, continuous)
                    self.assertEqual(recovered_final['native_state'], final['native_state'])
                    self.assertEqual(recovered_final['frame'], final['frame'])

    def test_native_pending_events_and_particle_order_match_event_by_event(self):
        import ecell4_base as native
        for solver in ('ode', 'gillespie', 'spatiocyte'):
            with self.subTest(solver=solver), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                request = self.periodic(self.config(solver))
                saved, original = self.interrupt(request, folder,
                    'payload["frame"]["source_time"] >= .0175 and not payload["resume_dirty"]', hard=False)
                restored, recovered = self.interrupt(request, folder, 'True', resume=saved, hard=False)
                self.assertEqual(restored['native_state'], saved['native_state'])
                a_world, a_sim, a_rng = original['live_simulation']
                b_world, b_sim, b_rng = recovered['live_simulation']
                for event in range(50):
                    if solver == 'ode':
                        target = a_sim.t() + .0001
                        a_sim.step(target); b_sim.step(target)
                    else:
                        a_sim.step(); b_sim.step()
                    self.assertEqual(native.capture_checkpoint(a_sim), native.capture_checkpoint(b_sim), (solver, event))
                    self.assertEqual([a_world.get_value(sp) for sp in a_world.list_species()],
                                     [b_world.get_value(sp) for sp in b_world.list_species()], (solver, event))
                    if a_rng:
                        self.assertEqual(a_rng.capture(a_world.rng()), b_rng.capture(b_world.rng()), (solver, event))
                if a_rng:
                    a_rng.close(); b_rng.close()

    def test_incompatible_runtime_and_legacy_snapshots_are_not_called_exact(self):
        with self.assertRaisesRegex(ValueError, 'legacy'):
            require_exact_environment({'frame': {}})
        with self.assertRaisesRegex(ValueError, 'same engine build'):
            require_exact_environment({'native_state': {'format': 'ecell4-native-exact-v1'}, 'environment': {}})

    def test_nonzero_origin_wall_clock_and_chained_recovery(self):
        for solver in ('ode', 'gillespie', 'spatiocyte'):
            with self.subTest(solver=solver), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                request = self.config(solver)
                first, _ = execute(request)
                request['initial_state'] = frame(first)
                request['initial_conditions'] = []
                request['simulation']['repeat_count'] = 1
                continuous, _ = execute(request)
                request = self.periodic(request)
                request['simulation'].update(checkpoint_clock='wall', checkpoint_interval=.00001)
                origin = request['initial_state']['source_time']
                saved, _ = self.interrupt(request, folder, f'payload["frame"]["source_time"] > {origin}', hard=False)
                saved_again, _ = self.interrupt(request, folder,
                    f'payload["frame"]["source_time"] > {saved["frame"]["source_time"]}', resume=saved, hard=False)
                recovered, _ = self.run_saved(request, folder, saved_again)
                self.assert_results_equal(recovered, continuous)

    def test_surface_diffusion_and_hidden_desorption_intermediates(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            request = surface_config()
            continuous, _ = execute(request)
            request = self.periodic(request)
            periodic, final = self.run_saved(request, folder)
            self.assert_results_equal(periodic, continuous)
            saved, _ = self.interrupt(request, folder, 'payload["frame"]["source_time"] >= .0175')
            hidden = [p for space in saved['native_state']['spaces'] for p in space
                      if p['species'].startswith('__') and p['particles']]
            self.assertTrue(hidden, 'The fixture must exercise occupied hidden intermediate pools')
            self.assertTrue(any(e['type'] == 'diffusion2' for e in saved['native_state']['events']))
            recovered, recovered_final = self.run_saved(request, folder, saved)
            self.assert_results_equal(recovered, continuous)
            self.assertEqual(recovered_final['native_state'], final['native_state'])

    def test_invalid_native_heap_and_particle_coordinates_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            request = self.periodic(self.config('spatiocyte'))
            saved, _ = self.interrupt(request, folder, 'payload["frame"]["source_time"] >= .0175', hard=False)
            bad = copy.deepcopy(saved)
            bad['native_state']['heap'][0] = len(bad['native_state']['heap'])
            with self.assertRaisesRegex(ValueError, 'heap'):
                self.run_saved(request, folder, bad)
            bad = copy.deepcopy(saved)
            pool = next(p for s in bad['native_state']['spaces'] for p in s if p['particles'])
            pool['particles'][0][0] = 2**60
            with self.assertRaisesRegex(ValueError, 'range'):
                self.run_saved(request, folder, bad)

    def test_idle_solvers_and_nonstandard_observation_interval(self):
        for solver in ('ode', 'gillespie', 'spatiocyte'):
            with self.subTest(solver=solver), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                request = payload(solver)
                request['reactions'] = []
                # Upstream ODE cannot integrate a zero-dimensional system.
                if solver != 'ode':
                    request['initial_conditions'] = []
                request['simulation']['repeat_count'] = 1
                request['observers'] = [{'type': 'FixedIntervalNumberObserver', 'interval': .0037}]
                continuous, _ = execute(request)
                request = self.periodic(request)
                saved, _ = self.interrupt(request, folder, 'payload["frame"]["source_time"] >= .0175', hard=False)
                recovered, _ = self.run_saved(request, folder, saved)
                self.assert_results_equal(recovered, continuous)

    def test_automatic_seed_preserves_future_repeats_after_hard_exit(self):
        for solver in ('gillespie', 'spatiocyte'):
            with self.subTest(solver=solver), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                request = self.periodic(self.config(solver))
                request['simulation']['random_seed'] = None
                saved, _ = self.interrupt(request, folder, 'payload["frame"]["source_time"] >= .0175')
                seed = saved['request']['simulation']['random_seed']
                self.assertIs(type(seed), int)
                self.assertIsNone(request['simulation']['random_seed'])
                reference = copy.deepcopy(saved['request'])
                reference['simulation']['checkpoints_enabled'] = False
                continuous, _ = execute(reference)
                recovered, _ = self.run_saved(request, folder, saved)
                self.assert_results_equal(recovered, continuous)
                self.assertEqual(recovered['model']['simulation']['random_seed'], seed)


if __name__ == '__main__':
    unittest.main()
