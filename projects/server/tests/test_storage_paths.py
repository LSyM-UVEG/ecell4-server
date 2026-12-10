import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage_paths import configure_temporary_storage, data_root, workspace_root
from checkpoints import checkpoint_root
from saved_results import results_root


class StoragePathsTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()
        self.env = patch.dict(os.environ, {"ECELL_WORKSPACE": str(self.root)}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        previous = tempfile.tempdir
        self.addCleanup(setattr, tempfile, "tempdir", previous)

    def test_temps_ignore_os_folder_and_stay_under_build(self):
        os.environ.update(TEMP="C:/wrong", TMP="C:/wrong", TMPDIR="/wrong")
        root = configure_temporary_storage()
        with tempfile.TemporaryDirectory() as work:
            self.assertTrue(Path(work).is_relative_to(self.root / ".build"))
        self.assertEqual(root, self.root / ".build/tmp")
        for key in ("TEMP", "TMP", "TMPDIR"):
            self.assertEqual(os.environ[key], str(root))

    def test_persistent_data_are_separate_and_configuration_is_respected(self):
        destination = self.root / "persistent"
        (self.root / "ecell-storage.json").write_text(json.dumps({"data_directory": str(destination)}))
        self.assertEqual(checkpoint_root(), destination / "checkpoints")
        self.assertEqual(results_root(), destination / "results")
        os.environ["ECELL_DATA_DIR"] = str(self.root / "override")
        self.assertEqual(data_root(), self.root / "override")
        os.environ["ECELL_CHECKPOINT_DIR"] = str(self.root / "legacy-checkpoints")
        self.assertEqual(checkpoint_root(), self.root / "legacy-checkpoints")

    def test_relative_workspace_and_invalid_config_fail_without_fallback(self):
        os.environ["ECELL_WORKSPACE"] = "relative"
        with self.assertRaises(ValueError):
            workspace_root()
        os.environ["ECELL_WORKSPACE"] = str(self.root)
        (self.root / "ecell-storage.json").write_text("invalid json")
        with self.assertRaises(ValueError):
            checkpoint_root()

    def test_unwritable_layout_never_falls_back_to_system_temp(self):
        (self.root / ".build").write_text("blocked")
        with self.assertRaises(OSError):
            configure_temporary_storage()


if __name__ == "__main__":
    unittest.main()
