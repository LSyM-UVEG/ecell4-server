import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoints import create_job, lock_job, set_job_status
from saved_results import save_results, delete_results, run_directory, StorageConflict


class SavedResultsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.env = patch.dict(os.environ, {"ECELL_RESULTS_DIR": str(self.root / "results"),
                                          "ECELL_CHECKPOINT_DIR": str(self.root / "checkpoints")})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.result = {"timeseries": [[[0, 3], [1, 2]]], "positions_history": [{"A": [[0, 0, 0]]}]}

    def checkpoint(self):
        folder = create_job()
        (folder / "checkpoint-000000000001.json").write_text('{"exact":true}', encoding="utf-8")
        set_job_status(folder, "completed")
        return folder

    def test_roundtrip_sizes_and_isolated_deletion(self):
        other = save_results({"other": True}, {})
        checkpoint = self.checkpoint()
        saved = save_results(self.result, {"checkpoint_project": {"name": "cell"}}, checkpoint)
        folder = run_directory(saved["run_id"])
        self.assertEqual(json.loads((folder / "results.json").read_text()), self.result)
        self.assertEqual(json.loads((folder / "project.ec4").read_text()), {"name": "cell"})
        total = 0
        for group in saved["groups"]:
            for entry in group["files"]:
                actual = (Path(group["directory"]) / entry["name"]).stat().st_size
                self.assertEqual(actual, entry["size_bytes"])
                total += actual
        self.assertEqual(total, saved["total_bytes"])
        self.assertNotIn(saved["delete_token"], (folder / "manifest.json").read_text())
        self.assertTrue(delete_results(saved["run_id"], saved["delete_token"])["deleted"])
        self.assertFalse(folder.exists())
        self.assertFalse(checkpoint.exists())
        self.assertTrue(run_directory(other["run_id"]).exists())

    def test_invalid_authorization_and_paths_preserve_data(self):
        saved = save_results(self.result, {})
        with self.assertRaises(PermissionError):
            delete_results(saved["run_id"], "wrong")
        for value in ("../checkpoints", "a/b", "", "0" * 33):
            with self.assertRaises(ValueError):
                delete_results(value, saved["delete_token"])
        self.assertTrue(run_directory(saved["run_id"]).is_dir())

    def test_changed_or_busy_checkpoints_are_not_deleted(self):
        checkpoint = self.checkpoint()
        saved = save_results(self.result, {}, checkpoint)
        with lock_job(checkpoint):
            with self.assertRaises(StorageConflict):
                delete_results(saved["run_id"], saved["delete_token"])
        (checkpoint / "checkpoint-000000000001.json").write_text('{"new":true}')
        with self.assertRaises(StorageConflict):
            delete_results(saved["run_id"], saved["delete_token"])
        self.assertTrue(run_directory(saved["run_id"]).exists())
        self.assertTrue((checkpoint / "job.json").exists())

    def test_unexpected_content_and_failed_save(self):
        saved = save_results(self.result, {})
        folder = run_directory(saved["run_id"])
        (folder / "unexpected").mkdir()
        with self.assertRaises(StorageConflict):
            delete_results(saved["run_id"], saved["delete_token"])
        before = set((self.root / "results").iterdir())
        with patch("saved_results.write_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_results(self.result, {})
        self.assertEqual(set((self.root / "results").iterdir()), before)

    def test_new_or_changed_result_files_are_preserved(self):
        saved = save_results(self.result, {})
        folder = run_directory(saved["run_id"])
        extra = folder / "user-notes.txt"
        extra.write_text("keep these notes")
        with self.assertRaises(StorageConflict):
            delete_results(saved["run_id"], saved["delete_token"])
        self.assertEqual(extra.read_text(), "keep these notes")
        extra.unlink()
        (folder / "results.json").write_text('{"edited":true}')
        with self.assertRaises(StorageConflict):
            delete_results(saved["run_id"], saved["delete_token"])
        self.assertTrue((folder / "manifest.json").exists())

    def test_symbolic_link_never_deletes_outside_files(self):
        saved = save_results(self.result, {})
        outside = self.root / "outside.json"
        outside.write_text("keep")
        link = run_directory(saved["run_id"]) / "linked.json"
        try:
            link.symlink_to(outside)
        except OSError:
            self.skipTest("Creating symlinks requires Windows privileges")
        with self.assertRaises(StorageConflict):
            delete_results(saved["run_id"], saved["delete_token"])
        self.assertEqual(outside.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
