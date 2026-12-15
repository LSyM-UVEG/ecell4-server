"""Exercise the local CUDA storage format without a GPU or a user's simulation."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoints as cp
from cuda_history import FORMAT, _pack, _unpack, expand


def payload(n, complete=False):
    frames = [{"A_x": [[float(i), -0., 1.5]], "B": []} for i in range(n)]
    return dict(resident_state={"seed": 7}, request={
        "species": [dict(id="a", name="A-x"), dict(id="b", name="B")],
        "simulation": {"solver": "spatiocyte"}},
        frame=dict(source_time=n - 1, positions={"a": frames[-1]["A_x"], "b": []}),
        run_index=0, complete=complete, completed_results=[],
        history_times=list(range(n)), positions_history=frames,
        number_observer=dict(data=[[i, 1, 0] for i in range(n)]))


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = cp.create_job(Path(temporary.name))
        self.writer = cp.CheckpointWriter(self.directory)

    def test_float_bits_and_all_index_widths(self):
        for size in (0, 1, 1600, 66000):
            with self.subTest(size=size):
                coords = [[float(i), -0. if i % 2 else 0., float(i % 550)] for i in range(size)]
                frames = [{"A": coords, "B": []}]
                raw, expanded = _pack(frames, [3.], [[0, [[3., size, 0]]]])
                restored, times, rows = [], [], [[]]
                _unpack(raw, restored, times, rows, expanded)
                def bits(points):
                    return b"".join(struct.pack("<ddd", *point) for point in points)
                self.assertEqual(bits(restored[0]["A"]), bits(coords))
                self.assertEqual(times, [3.])
                self.assertEqual(rows, [[[3., size, 0]]])
                with self.assertRaises(ValueError):
                    _unpack(raw[:-1], [], [], [[]], expanded)

    def test_only_new_frames_are_encoded_and_json_is_portable(self):
        self.writer.save(payload(2))
        first = next(self.directory.glob("*.z"))
        stamp = first.stat().st_mtime_ns
        with patch("cuda_history._pack", wraps=_pack) as pack:
            self.writer.save(payload(5, True))
        frames, times, rows = pack.call_args.args
        self.assertEqual((len(frames), times, rows), (3, [2, 3, 4], [[0, [[i, 1, 0] for i in range(2, 5)]]]))
        self.assertEqual(stamp, first.stat().st_mtime_ns)
        restored, path, errors = cp.read_latest(self.directory)
        self.assertFalse(errors)
        local = json.loads(path.read_bytes())
        self.assertEqual(local["format"], FORMAT)
        self.assertEqual(local["payload"]["frame"]["positions"], {})
        with self.assertRaises(ValueError):
            cp.decode_checkpoint(local)
        exported = cp.portable_checkpoint(restored)
        self.assertNotIn("cuda_history", exported)
        decoded = cp.decode_checkpoint(json.loads(cp.encoded(exported)))
        for key, value in payload(5, True).items():
            self.assertEqual(value, decoded[key])

    def test_newest_damage_and_shared_block_mirror(self):
        self.writer.save(payload(1))
        first = next(self.directory.glob("*.z"))
        self.writer.save(payload(2, True))
        first.write_bytes(b"bad")
        restored, _, errors = cp.read_latest(self.directory)
        self.assertFalse(errors)
        self.assertEqual(restored["payload"]["history_times"], [0, 1])
        last = next(p for p in self.directory.glob("*.z") if p != first)
        last.write_bytes(b"truncated")
        older, _, errors = cp.read_latest(self.directory)
        self.assertEqual(len(errors), 1)
        self.assertEqual(older["payload"]["history_times"], [0])
        first.with_suffix(".bak").unlink()
        with self.assertRaisesRegex(ValueError, "No valid checkpoint"):
            cp.read_latest(self.directory)

    def test_manifest_commit_failure_does_not_advance_cursor(self):
        self.writer.save(payload(1))
        original = cp.atomic_write
        def fail_manifest(path, data):
            if path.name.startswith("checkpoint-"):
                raise OSError("disk full")
            original(path, data)
        with patch.object(cp, "atomic_write", fail_manifest), self.assertRaises(OSError):
            self.writer.save(payload(3))
        self.assertEqual(self.writer.sequence, 1)
        self.assertEqual(self.writer.history["frames"], 1)
        self.assertEqual(cp.read_latest(self.directory)[0]["payload"]["history_times"], [0])
        self.writer.save(payload(4, True))
        self.assertEqual(len(list(self.directory.glob("*.z"))), 2)
        self.assertEqual(cp.read_latest(self.directory)[0]["payload"]["history_times"], [0, 1, 2, 3])

    def test_paths_expansion_limits_and_checksums(self):
        self.writer.save(payload(2))
        manifest = json.loads(cp.generations(self.directory)[0].read_bytes())["payload"]
        for field, value in (("sha256", "../forbidden"), ("raw", 1), ("expanded", 999999999)):
            broken = copy.deepcopy(manifest)
            broken["cuda_history"]["blocks"][0][field] = value
            with self.assertRaises(ValueError):
                expand(self.directory, broken, cp.MAX_CHECKPOINT_BYTES)
        portable = cp.portable_checkpoint(cp.read_latest(self.directory)[0])
        portable["payload"]["cuda_history"] = manifest["cuda_history"]
        portable["sha256"] = hashlib.sha256(cp.encoded(portable["payload"])).hexdigest()
        with self.assertRaises(ValueError):
            cp.decode_checkpoint(portable)

    def test_count_only_delta_across_repeats(self):
        original = payload(2)
        self.writer.save(original)
        second = dict(original, run_index=1, completed_results=[original["number_observer"]["data"]],
                      number_observer=dict(data=[[0, 2, 0]]),
                      frame=dict(source_time=0, positions={"a": [[2., 0., 0.]], "b": []}))
        self.writer.save(second)
        result = cp.read_latest(self.directory)[0]["payload"]
        for key, value in second.items():
            self.assertEqual(value, result[key])


if __name__ == "__main__":
    unittest.main()
