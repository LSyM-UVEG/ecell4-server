import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_tools import configure_temporary_storage, extract, manifest
from upstream import apply, merge_trees, resolve, write_review

configure_temporary_storage()


class UpstreamTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="upstream-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("base", "local", "upstream"):
            (self.root / name).mkdir()

    def put(self, tree, name, content):
        path = self.root / tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def merge(self):
        return merge_trees(*(self.root / name for name in ("base", "local", "upstream", "candidate", "scratch")))

    def test_preserves_local_and_upstream_edits_and_file_lifecycle(self):
        before = b"one\ntwo\nthree\nfour\nfive\nsix\nseven\n"
        for tree in ("base", "local", "upstream"):
            self.put(tree, "simulation.cpp", before)
        self.put("local", "simulation.cpp", before.replace(b"one", b"LOCAL"))
        self.put("upstream", "simulation.cpp", before.replace(b"seven", b"UPSTREAM"))
        self.put("local", "lsym.hpp", b"local addition")
        self.put("upstream", "new.hpp", b"upstream addition")
        for tree in ("base", "local"):
            self.put(tree, "deleted.hpp", b"old")
        report = self.merge()
        self.assertEqual(report["conflicts"], [])
        self.assertEqual((self.root / "candidate/simulation.cpp").read_bytes(), before.replace(b"one", b"LOCAL").replace(b"seven", b"UPSTREAM"))
        self.assertFalse((self.root / "candidate/deleted.hpp").exists())
        self.assertEqual((self.root / "candidate/lsym.hpp").read_bytes(), b"local addition")
        self.assertEqual((self.root / "candidate/new.hpp").read_bytes(), b"upstream addition")

    def review(self, report):
        lock = {"old": True}
        (self.root / "lock.json").write_text(json.dumps(lock))
        report.update(schema=1, original_files=manifest(self.root / "local"),
                      previous_lock=lock, next_lock={"new": True}, resolutions=[])
        write_review(self.root, report)

    def test_conflict_blocks_apply_then_explicit_resolution(self):
        for tree, content in (("base", b"old\n"), ("local", b"ours\n"), ("upstream", b"theirs\n")):
            self.put(tree, "a.cpp", content)
        report = self.merge()
        self.assertEqual(report["conflicts"], [{"path": "a.cpp", "kind": "content"}])
        self.review(report)
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            apply(self.root, self.root / "local", self.root / "lock.json")
        self.assertEqual((self.root / "local/a.cpp").read_bytes(), b"ours\n")
        with self.assertRaises(ValueError):
            resolve(self.root, "a.cpp")
        self.put("candidate", "a.cpp", b"reviewed\n")
        resolve(self.root, "a.cpp")
        apply(self.root, self.root / "local", self.root / "lock.json")
        self.assertEqual((self.root / "local/a.cpp").read_bytes(), b"reviewed\n")
        self.assertEqual((self.root / "before-apply/a.cpp").read_bytes(), b"ours\n")

    def test_detects_add_delete_binary_and_concurrent_edit(self):
        self.put("base", "deleted.cpp", b"base")
        self.put("local", "deleted.cpp", b"local")
        for name in ("new.cpp", "binary"):
            self.put("local", name, b"ours\0")
            self.put("upstream", name, b"theirs\0")
        self.put("base", "binary", b"base\0")
        report = self.merge()
        self.assertEqual({c["kind"] for c in report["conflicts"]}, {"modify/delete", "add/add", "binary"})
        report["conflicts"] = []
        self.review(report)
        self.put("local", "concurrent.cpp", b"edited after prepare")
        with self.assertRaisesRegex(ValueError, "changed since"):
            apply(self.root, self.root / "local", self.root / "lock.json")

    def test_rejects_archive_traversal_and_links(self):
        for name, symlink in (("root/../../escape", False), ("root/link", True)):
            archive = self.root / "unsafe.tar.gz"
            with tarfile.open(archive, "w:gz") as target:
                member = tarfile.TarInfo(name)
                if symlink:
                    member.type = tarfile.SYMTYPE
                    member.linkname = "../../outside"
                else:
                    member.size = 1
                target.addfile(member, None if symlink else io.BytesIO(b"x"))
            with self.assertRaises(ValueError):
                extract(archive, self.root / "extract")


if __name__ == "__main__":
    unittest.main()
