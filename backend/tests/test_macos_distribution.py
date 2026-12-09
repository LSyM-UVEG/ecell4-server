"""Distribution gates must reject unverified, mismatched and corrupted downloads."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deploy_engines import ARTIFACTS, release_files

spec = importlib.util.spec_from_file_location('import_macos_engine', ROOT / 'scripts/import_macos_engine.py')
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


class DistributionTests(unittest.TestCase):
    def test_release_accepts_optional_mac_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            artifacts = {}
            for key, name in ARTIFACTS.items():
                (folder / name).write_bytes(key.encode())
                artifacts[key] = dict(filename=name, size=len(key), sha256=hashlib.sha256(key.encode()).hexdigest())
            manifest = folder / 'engine-release.json'
            manifest.write_text(json.dumps({'artifacts': artifacts}))
            self.assertEqual(list(release_files(folder))[-1], 'engine-release.json')
            self.assertEqual(len(release_files(folder)), 5)
            artifacts.pop('macos-arm64'); artifacts.pop('macos-x86_64')
            manifest.write_text(json.dumps({'artifacts': artifacts}))
            self.assertEqual(len(release_files(folder)), 3)
            (folder / ARTIFACTS['linux']).write_bytes(b'changed')
            with self.assertRaises(RuntimeError):
                release_files(folder)

    def test_import_requires_matching_sources_and_clean_machine(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            name = ARTIFACTS['macos-arm64']; data = b'test fixture'
            (folder / name).write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            versions = {'ecell4_base': '2.1.2+lsym.2'}
            manifest = {'runtime_source_sha256': {'server.py': 'abc'}, 'versions': versions}
            patch = {'exact_patch.py': 'patch-hash', 'exact_checkpoint.hpp': 'header-hash'}
            manifest['native_patch'] = {'build_inputs_sha256': patch, 'sources': {}}
            report = dict(architecture='arm64', filename=name, sha256=digest, size=len(data),
                          checks=['smoke_engine', 'verify_workflow_http', 'verify_exact_http', 'verify_live_http',
                                  'verify_spatial_http', 'verify_world_sampling_http', 'verify_curved_http'],
                          runtime={'modules': {'server': {'source_sha256': 'abc'}}, 'versions': versions},
                          native={'version': versions['ecell4_base'], 'sources': {}}, native_patch_sha256=patch,
                          built_at='2026-12-09T00:00:00Z',
                          minimum_macos='15.0', signing='ad-hoc', notarized=False)
            clean = dict(status='passed', sha256=digest, architecture='arm64',
                         checks=['smoke_engine', 'verify_workflow_http'])
            (folder / 'report.json').write_text(json.dumps(report))
            clean_path = folder / 'clean-verification.json'
            clean_path.write_text(json.dumps(clean))
            self.assertEqual(importer.validate(folder, manifest)[0], 'macos-arm64')
            wrong = copy.deepcopy(manifest); wrong['runtime_source_sha256']['server.py'] = 'different'
            with self.assertRaisesRegex(ValueError, 'source differs'):
                importer.validate(folder, wrong)
            clean['checks'] = ['smoke_engine']; clean_path.write_text(json.dumps(clean))
            with self.assertRaisesRegex(ValueError, 'Incomplete clean-machine'):
                importer.validate(folder, manifest)
            (folder / name).write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum/size'):
                importer.validate(folder, manifest)


if __name__ == '__main__':
    unittest.main()
