import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rng_state import RandomStateStore, validate_rng_state
from validation import validate_request
from test_simulation_workflow import payload, execute, frame

FIXTURE = Path(__file__).with_name("fixtures") / "rng_mt19937_v1.json"


class FormatTests(unittest.TestCase):
    def test_bad_state_and_restore_options_are_rejected(self):
        state = json.loads(FIXTURE.read_text())["state"]
        validate_rng_state(state)
        for update in ({"format": "unknown"}, {"data": "a" * 10000}, {"sha256": "0" * 64}, {"data": "!" * 3336}):
            with self.subTest(update=next(iter(update))), self.assertRaises(ValueError):
                validate_rng_state({**state, **update})
        config = payload("gillespie")
        config["initial_state"] = {**config, "solver": "gillespie", "source_time": 10,
                                   "edge_lengths": [1, 1, 1], "counts": {"a": 10, "b": 0}, "random_state": state}
        with self.assertRaisesRegex(ValueError, "one repeat"):
            validate_request(config)
        config["initial_state"]["restore_random_state"] = False
        validate_request(config)
        config["simulation"]["save_random_state"] = "true"
        with self.assertRaises(ValueError):
            validate_request(config)
        config = payload("ode")
        config["simulation"]["save_random_state"] = True
        with self.assertRaisesRegex(ValueError, "ODE"):
            validate_request(config)


@unittest.skipUnless(importlib.util.find_spec("ecell4_base") and importlib.util.find_spec("h5py"), "requires native build and h5py")
class NativeRandomStateTests(unittest.TestCase):
    def test_portable_reference_sequence_and_nonmutating_capture(self):
        from ecell4_base.core import GSLRandomNumberGenerator
        reference = json.loads(FIXTURE.read_text())
        rng = GSLRandomNumberGenerator(reference["seed"])
        for _ in range(reference["draws_before"]):
            rng.uniform(0, 1)
        store = RandomStateStore()
        try:
            state = store.capture(rng)
            self.assertEqual(state, reference["state"])
            values = [rng.uniform(0, 1) for _ in range(1000)]
            self.assertEqual(hashlib.sha256(struct.pack("<1000d", *values)).hexdigest(),
                             reference["next_1000_uniform_sha256"])
            rng.seed(999)
            store.restore(rng, state)
            self.assertEqual(values, [rng.uniform(0, 1) for _ in range(1000)])
        finally:
            store.close()

    def test_optional_capture_does_not_change_results_and_restores_selected_state(self):
        for solver in ("gillespie", "spatiocyte"):
            with self.subTest(solver=solver):
                config = payload(solver)
                config["simulation"]["repeat_count"] = 1
                baseline, _ = execute(config)
                config["simulation"]["save_random_state"] = True
                saved, _ = execute(config)
                self.assertEqual(saved["timeseries"], baseline["timeseries"])
                self.assertEqual(saved["positions_history"], baseline["positions_history"])
                self.assertIsNone(baseline["rng_frames"])
                self.assertEqual(len(saved["rng_frames"][0]), 5 if solver == "spatiocyte" else 101)
                config["initial_state"] = frame(saved, 2)
                config["initial_conditions"] = []
                config["simulation"]["random_seed"] = 987654
                restored, _ = execute(config)
                self.assertTrue(restored["rng_state_restored"])
                self.assertEqual(restored["rng_frames"][0][0]["state"], config["initial_state"]["random_state"])
                self.assertEqual(restored["start_time"], config["initial_state"]["source_time"])
                self.assertEqual(restored["rng_frames"][0][0]["counts"], list(config["initial_state"]["counts"].values()))
                self.assertGreaterEqual(saved["rng_capture_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
