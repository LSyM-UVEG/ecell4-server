"""Distribution gates must reject unverified, mismatched and corrupted downloads."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from deploy_engines import ARTIFACTS, VARIANT_ARTIFACTS, VARIANT_BACKENDS, FILES, release_files

spec = importlib.util.spec_from_file_location('import_macos_engine', ROOT / 'scripts/import_macos_engine.py')
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


class DistributionTests(unittest.TestCase):
    def test_inventory_preserves_native_code_and_pins_the_separate_resident_sources(self):
        reference = {'lsym/threads/README.md': 'old', 'lsym/cuda/README.md': 'old',
                     'lsym/cuda/CudaRuntime.cpp': 'pinned', 'ecell4/core/Space.cpp': 'pinned'}
        expected = importer.native_inventory(reference)
        self.assertEqual(len(expected), len(reference) + 13)
        self.assertEqual(expected['lsym/cuda/CudaRuntime.cpp'], 'pinned')
        self.assertEqual(expected['ecell4/core/Space.cpp'], 'pinned')
        self.assertEqual(expected['lsym/cuda/resident/ResidentEngine.cpp'],
                         importer.sha256(ROOT/'projects/engine/backends/cuda/resident/ResidentEngine.cpp'))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            importer.native_inventory(expected)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            importer.native_inventory({})

    def test_variant_publication_rejects_mislabeled_or_corrupted_files(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            sources = {'server.py': 'same-source'}
            def binary(name):
                data = name.encode()
                (folder / name).write_bytes(data)
                return dict(filename=name, size=len(data), sha256=hashlib.sha256(data).hexdigest())
            release = {'runtime_source_sha256': sources,
                       'artifacts': {key: binary(ARTIFACTS[key]) for key in ('windows', 'linux')},
                       'variants': {variant: {platform: {**binary(names[platform]),
                           'backend': VARIANT_BACKENDS[variant], 'versions': {'ecell4_base': variant},
                           'runtime_source_sha256': sources} for platform in ('windows', 'linux')}
                           for variant, names in VARIANT_ARTIFACTS.items()}}
            path = folder / 'engine-release.json'
            path.write_text(json.dumps(release))
            files = release_files(folder)
            self.assertEqual(len(files), 9)
            self.assertEqual(list(files)[-1], 'engine-release.json')
            self.assertTrue(set(files) <= set(FILES), 'Editor publisher must exclude every engine file')
            for change in ({'filename': '../wrong'}, {'backend': 'canonical'},
                           {'versions': {}}, {'runtime_source_sha256': {}}, {'sha256': 'wrong'}):
                modified = copy.deepcopy(release)
                modified['variants']['cuda']['windows'].update(change)
                path.write_text(json.dumps(modified))
                with self.assertRaises(RuntimeError):
                    release_files(folder)
            modified = copy.deepcopy(release)
            modified['variants']['cuda']['macos-arm64'] = {}
            path.write_text(json.dumps(modified))
            with self.assertRaises(ValueError):
                release_files(folder)
            path.write_text(json.dumps(release))
            (folder / VARIANT_ARTIFACTS['threads']['linux']).write_bytes(b'corrupted')
            with self.assertRaises(RuntimeError):
                release_files(folder)

    def test_release_accepts_optional_mac_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            artifacts = {}
            sources = {'server.py': 'source-hash'}
            versions = {'ecell4_base': '2.1.2+lsym.2'}
            for key, name in ARTIFACTS.items():
                (folder / name).write_bytes(key.encode())
                artifacts[key] = dict(filename=name, size=len(key), sha256=hashlib.sha256(key.encode()).hexdigest())
                if key.startswith('macos-'):
                    artifacts[key].update(runtime_source_sha256=sources, versions=versions)
            manifest = folder / 'engine-release.json'
            release = {'artifacts': artifacts, 'runtime_source_sha256': sources, 'versions': versions}
            manifest.write_text(json.dumps(release))
            self.assertEqual(list(release_files(folder))[-1], 'engine-release.json')
            self.assertEqual(len(release_files(folder)), 5)
            artifacts['macos-arm64']['runtime_source_sha256'] = {'server.py': 'older-release'}
            manifest.write_text(json.dumps(release))
            with self.assertRaisesRegex(RuntimeError, 'runtime sources differ'):
                release_files(folder)
            artifacts['macos-arm64']['runtime_source_sha256'] = sources
            artifacts.pop('macos-arm64'); artifacts.pop('macos-x86_64')
            manifest.write_text(json.dumps(release))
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
            maintained = copy.deepcopy(manifest)
            maintained['native_patch'].update(layout='maintained-source-v1',
                                               source_files_sha256={'ecell4/spatiocyte/a.cpp': 'native-hash'})
            with self.assertRaisesRegex(ValueError, 'maintained native source differs'):
                importer.validate(folder, maintained)
            report['native']['source_files_sha256'] = maintained['native_patch']['source_files_sha256']
            (folder / 'report.json').write_text(json.dumps(report))
            self.assertEqual(importer.validate(folder, maintained)[0], 'macos-arm64')
            clean_path.unlink()
            with self.assertRaises(FileNotFoundError):
                importer.validate(folder, manifest)
            reason = 'User requested publication; GitHub clean-machine jobs blocked before starting by billing'
            pending_args = {'pending_clean_machine_reason': reason}
            pending_artifact = importer.validate(folder, manifest, **pending_args)[2]
            self.assertEqual(pending_artifact['validation']['clean_machine'],
                             {'status': 'pending', 'reason': reason, 'checks': []})
            stale = copy.deepcopy(manifest); stale['runtime_source_sha256']['server.py'] = 'older-release'
            with self.assertRaisesRegex(ValueError, 'source differs'):
                importer.validate(folder, stale, **pending_args)
            failed = {**clean, 'status': 'failed'}
            clean_path.write_text(json.dumps(failed))
            with self.assertRaisesRegex(ValueError, 'successful clean-machine'):
                importer.validate(folder, manifest, **pending_args)
            clean_path.write_text(json.dumps(clean))
            path_release = copy.deepcopy(manifest)
            path_release['capabilities'] = ['filament-path-v1']
            with self.assertRaisesRegex(ValueError, 'Incomplete build checks'):
                importer.validate(folder, path_release)
            report['checks'].append('verify_path_http')
            (folder / 'report.json').write_text(json.dumps(report))
            self.assertEqual(importer.validate(folder, path_release)[0], 'macos-arm64')
            storage_release = copy.deepcopy(path_release)
            storage_release['capabilities'].append('saved-results-v1')
            with self.assertRaisesRegex(ValueError, 'Missing clean-machine saved-result'):
                importer.validate(folder, storage_release)
            clean['checks'].append('verify_saved_results_http')
            clean_path.write_text(json.dumps(clean))
            with self.assertRaisesRegex(ValueError, 'Incomplete build checks'):
                importer.validate(folder, storage_release)
            report['checks'].append('verify_saved_results_http')
            (folder / 'report.json').write_text(json.dumps(report))
            self.assertEqual(importer.validate(folder, storage_release)[0], 'macos-arm64')
            # A CUDA default alias must not make canonical Mac builds
            # impossible to import, or allow a CPU-only check to prove Metal.
            resident = copy.deepcopy(storage_release)
            resident["variants"] = {"canonical": {"windows": {"versions": versions}}}
            resident["versions"] = {"ecell4_base": "2.1.2+lsym.7.cuda1"}
            resident["resident_extension"] = {"automatic_http_integration": True}
            with self.assertRaisesRegex(ValueError, "Resident build"):
                importer.validate(folder, resident)
            report["checks"].append("verify_resident_http")
            clean["checks"].append("verify_resident_http")
            clean_path.write_text(json.dumps(clean))
            root = ROOT / "projects/engine/backends"
            files = [*root.glob("metal/*.hpp"), root / "metal/MetalExecutor.mm", root / "metal/Transactions.metal",
                     root / "resident/resident_web.py", root / "threads/ThreadPool.hpp",
                     *(root / "cuda/resident" / n for n in ("lsym_resident.py", "build.py",
                        "ResidentCore.hpp", "ResidentArrays.hpp", "ResidentFilament.hpp", "ResidentEngine.cpp"))]
            report["resident_sources"] = {p.relative_to(root).as_posix(): importer.sha256(p) for p in files}
            (folder / "report.json").write_text(json.dumps(report))
            log = folder / "clean-verify_resident_http.log"
            log.write_text("NO METAL DEVICE on this runner")
            with self.assertRaisesRegex(ValueError, "Metal device"):
                importer.validate(folder, resident)
            log.write_text("PASS metal {'metal_steps': 32}")
            with self.assertRaisesRegex(ValueError, "volume restart"):
                importer.validate(folder, resident)
            log.write_text("PASS metal {'metal_steps': 32}\nPASS Metal volume and restart 51 28\n")
            with self.assertRaisesRegex(ValueError, "HCP"):
                importer.validate(folder, resident)
            log.write_text(log.read_text() + "PASS Metal HCP 10\n")
            with self.assertRaisesRegex(ValueError, "MinDE"):
                importer.validate(folder, resident)
            log.write_text(log.read_text() + "PASS Metal MinDE full digest\n")
            with self.assertRaisesRegex(ValueError, "MinDE"):
                importer.validate(folder, resident)
            log.write_text(log.read_text() + "PASS Metal MinDE recruitment digest\n")
            self.assertTrue(importer.validate(folder, resident)[2]["validation"]["metal_minde_recruitment"])
            self.assertIn("metal", importer.validate(folder, resident)[2]["spatiocyte_executors"])
            self.assertTrue(importer.validate(folder, resident)[2]["validation"]["metal_volume_restart"])
            self.assertTrue(importer.validate(folder, resident)[2]["validation"]["metal_hcp"])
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
