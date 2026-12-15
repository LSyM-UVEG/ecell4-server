import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from parser import ECell4Parser


class RotatedRodTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("ecell4_base"), "requires the native E-Cell geometry")
    def test_oblique_rod_rotates_about_its_own_center(self):
        from ecell4_base import core, spatiocyte

        payload = {
            "structures": [{"id": "rod", "shape": {"type": "Rod", "params": {
                "length": 1.0, "radius": 0.1, "origin": [1, 1, 1],
                "rotation": [[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1]],
            }}}],
            "simulation": {"solver": "spatiocyte"},
        }
        ns = {name: getattr(core, name) for name in ("Rod", "AffineTransformation", "Real3", "Species")}
        parser = ECell4Parser(payload)
        ns["NetworkModel"] = core.NetworkModel
        exec(parser._genModel(), ns)
        ns["world"] = spatiocyte.World(core.Real3(2, 2, 2), 0.025)
        ns["world"].bind_to(ns["model"])
        exec(parser._genStructures(), ns)
        rod = ns["struct_rod"]
        self.assertLess(rod.is_inside(core.Real3(1.24, 1.32, 1)), 0)
        self.assertGreater(rod.is_inside(core.Real3(1.4, 1, 1)), 0)


class JsonOutputTests(unittest.TestCase):
    def test_structures_with_missing_optional_fields(self):
        for solver in ("ode", "gillespie", "spatiocyte"):
            with self.subTest(solver=solver), tempfile.TemporaryDirectory() as folder:
                parser = ECell4Parser({
                    "species": [],
                    "structures": [
                        {"id": "cell", "shape": {"type": "Sphere", "params": {"radius": 0.4}}},
                        {"id": "child", "parent_name": "cell", "shape": {"type": "Sphere"}},
                    ],
                    "simulation": {"solver": solver, "duration": 0.2},
                })
                target = Path(folder) / "out.json"
                # This isolated writer test bypasses generatePython, which
                # normally selects the executor before generating the JSON.
                parser.executor, parser.native_reason = "native", None
                # Execute the generated output code, including its JSON writer.
                # Syntax-only validation misses the undefined JSON name `null`.
                exec(parser._genJsonOutput(str(target)), {
                    "all_results": [], "positions_history": [], "history_times": [],
                })
                result = json.loads(target.read_text(encoding="utf-8"))
                if solver == "spatiocyte":
                    self.assertEqual(result["execution"]["runs"], [{"actual": "native", "reason": None}])
                self.assertEqual(result["structures"], parser.structures)
                self.assertIsNone(result["structures"][0]["parentName"])
                self.assertIsNone(result["structures"][1]["radius"])
                self.assertEqual(result["structures"][1]["parentName"], "cell")

    def test_empty_structures(self):
        parser = ECell4Parser({"species": [], "simulation": {"solver": "ode"}})
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "out.json"
            exec(parser._genJsonOutput(str(target)), {"all_results": []})
            result = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(result["structures"], [])


if __name__ == "__main__":
    unittest.main()
