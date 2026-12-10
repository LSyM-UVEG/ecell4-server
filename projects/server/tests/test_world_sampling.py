import copy
import math
import tempfile
import unittest
from pathlib import Path
from test_simulation_workflow import payload, execute
from parser import ECell4Parser
from checkpoints import snapshot_schedule, sampling_time
from validation import validate_request


def adsorption_payload():
    raw = payload()
    raw['species'] = [dict(id='A', name='A', radius=.025, D=1, location='Cell', dimension=3),
                      dict(id='M', name='M', radius=.025, D=.01, location='Cell', dimension=2)]
    raw['structure_sites'] = [dict(id='free', name='Cell_surface', location='Cell', dimension=2)]
    raw['structures'] = [dict(id='Cell', name='Cell', shape=dict(type='Sphere', params=dict(center=[.5]*3, radius=.4)))]
    raw['reactions'] = [dict(id='adsorb', reactants=['A', 'free'], products=['M'], k=1),
                        dict(id='release', reactants=['M'], products=['A'], k=1)]
    raw['initial_conditions'] = [dict(species_id='A', amount=30, location='Cell')]
    raw['simulation'].update(duration=.13, repeat_count=1, snapshot_interval=.04, center_on_lattice=True)
    raw['observers'] = [dict(type='FixedIntervalNumberObserver', interval=.01)]
    return raw


class WorldSamplingTests(unittest.TestCase):
    def test_irregular_last_interval_and_actual_center(self):
        raw = adsorption_payload()
        result, _ = execute(raw)
        for actual, expected in zip(result['history_times'], [0, .04, .08, .12, .13]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(len(result['history_times']), 5)
        self.assertEqual(result['geometry_center'], [v/2 for v in result['edge_lengths']])
        self.assertNotEqual(result['edge_lengths'], [1, 1, 1])
        self.assertEqual(result['species_names'], ['A', 'M'])
        for frame in result['positions_history']:
            self.assertEqual(set(frame), {'A', 'M'})
            self.assertEqual(len(frame['A']) + len(frame['M']), 30)
        self.assertEqual(len(result['timeseries'][0]), 14)
        self.assertGreater(result['timeseries'][0][-1][2], 0)

    def test_sites_keep_the_same_native_adsorption_and_release(self):
        raw = adsorption_payload()
        # Compare with the former alias representation, at identical geometry and seed.
        with tempfile.TemporaryDirectory() as folder:
            outputs = []
            free_counts = []
            for alias in (False, True):
                path = Path(folder) / f'{alias}.json'
                parser = ECell4Parser(raw)
                code = parser.generatePython(str(path))
                if alias:
                    model = parser._genModel()
                    insertion = 'model.add_species_attribute(Species("Cell_surface", 0.025, 0.0, "Cell_surface", 2))\n'
                    index = model.index('model.add_reaction_rule')
                    code = code.replace(model, model[:index] + insertion + model[index:], 1)
                ns = {}; exec(code, ns)
                import json
                outputs.append(json.loads(path.read_text()))
                free_counts.append(ns['world'].num_molecules(ns['Species']('Cell_surface')))
            self.assertEqual(outputs[0]['timeseries'], outputs[1]['timeseries'])
            self.assertEqual(outputs[0]['positions_history'], outputs[1]['positions_history'])
            self.assertEqual(free_counts[0], free_counts[1])

    def test_sites_cannot_be_initialized_or_used_as_molecules(self):
        raw = adsorption_payload()
        raw['initial_conditions'].append(dict(species_id='free', amount=1))
        with self.assertRaises(ValueError): validate_request(raw)
        raw = adsorption_payload(); raw['structure_sites'][0]['name'] = 'wrong'
        with self.assertRaises(ValueError): validate_request(raw)

    def test_timing_does_not_add_a_duplicate_final_frame(self):
        for duration, interval in ((.3, .1), (.13, .04), (.1, 1)):
            cfg = dict(solver='spatiocyte', duration=duration, snapshot_interval=interval)
            frames, stride, steps = snapshot_schedule(cfg)
            times = [sampling_time(cfg, i * stride) for i in range(frames + 1)]
            self.assertEqual(times[-1], duration)
            self.assertTrue(all(b>a for a,b in zip(times,times[1:])))
            self.assertEqual(steps, frames * stride)
