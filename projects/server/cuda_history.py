"""Local, append-only CUDA history. Only portable JSON crosses the HTTP boundary."""
from array import array
import hashlib
from itertools import chain
import json
import re
import struct
import sys
import zlib

FORMAT = "ecell4-cuda-local-v1"
BLOCK = re.compile(r"cuda-history-[a-f0-9]{64}\.(?:z|bak)")
POINT = struct.Struct("<ddd")


def _little_endian(values):
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


def _axis(bits):
    # Intern the bits, not the floating-point values. In particular -0.0
    # and +0.0 must remain distinguishable. Bound the scratch dictionary.
    table = {}
    for start in range(0, len(bits), 65536):
        table.update(dict.fromkeys(bits[start:start+65536]))
        if len(table) > 65536:
            break
    count = len(table)
    width = 1 if count <= 256 else 2
    if count > 65536 or count * 8 + len(bits) * width >= len(bits) * 8:
        return struct.pack("<I", 0) + _little_endian(array("Q", bits))
    lookup = {value: i for i, value in enumerate(table)}
    indices = array("B" if width == 1 else "H", map(lookup.__getitem__, bits))
    return struct.pack("<I", count) + _little_endian(array("Q", table)) + _little_endian(indices)


def _values(raw, code):
    result = array(code)
    result.frombytes(raw)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def _read_axis(raw, start, n):
    if start + 4 > len(raw):
        raise ValueError("Missing CUDA axis")
    count = struct.unpack_from("<I", raw, start)[0]
    start += 4
    if count > min(n, 65536):
        raise ValueError("Invalid CUDA axis dictionary")
    if not count:
        end = start + n * 8
        if end > len(raw):
            raise ValueError("Truncated CUDA axis")
        return _values(raw[start:end], "d"), end
    offset = start + count * 8
    end = offset + n * (1 if count <= 256 else 2)
    if end > len(raw):
        raise ValueError("Truncated CUDA axis indices")
    table = _values(raw[start:offset], "d").tolist()
    indices = _values(raw[offset:end], "B" if count <= 256 else "H")
    try:
        return list(map(table.__getitem__, indices)), end
    except IndexError as error:
        raise ValueError("CUDA axis index out of bounds") from error


def _pack(frames, times, rows):
    names = sorted(frames[0]) if frames else []
    lengths = [[len(frame[name]) for name in names] for frame in frames]
    header = json.dumps([names, lengths, times, rows], allow_nan=False,
                        separators=(",", ":")).encode()
    coordinates = array("d", chain.from_iterable(
        point for frame in frames for name in names for point in frame[name]))
    bits = memoryview(coordinates).cast("B").cast("Q")
    axes = b"".join(_axis(bits[i::3]) for i in range(3))
    return struct.pack("<I", len(header)) + header + axes, len(header) + len(bits)*8


def _unpack(raw, positions, times, series, expanded):
    if len(raw) < 4:
        raise ValueError("Missing CUDA block header")
    start = 4 + struct.unpack_from("<I", raw)[0]
    if start > len(raw):
        raise ValueError("Invalid CUDA block boundaries")
    names, lengths, clock, rows = json.loads(raw[4:start])
    if (len(clock) != len(lengths) or len(set(names)) != len(names)
            or any(len(group) != len(names) for group in lengths)
            or any(type(k) is not int or k < 0 for group in lengths for k in group)):
        raise ValueError("Invalid CUDA frame lengths")
    n = sum(map(sum, lengths))
    if n * POINT.size + start - 4 != expanded:
        raise ValueError("Inconsistent CUDA point count")
    axes = []
    for _ in range(3):
        values, start = _read_axis(raw, start, n)
        axes.append(values)
    if start != len(raw):
        raise ValueError("Unexpected trailing CUDA coordinates")
    points = zip(*axes)
    for group in lengths:
        positions.append({name: [list(next(points)) for _ in range(k)]
                          for name, k in zip(names, group)})
    times.extend(clock)
    for run, samples in rows:
        if type(run) is not int or not 0 <= run < len(series):
            raise ValueError("Invalid CUDA observer run")
        series[run].extend(samples)


def _paths(directory, block):
    digest = block["sha256"]
    if not isinstance(digest, str) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid CUDA block fingerprint")
    return [directory / f"cuda-history-{digest}.{suffix}" for suffix in ("z", "bak")]


def _read(directory, block, limit):
    # Paths never come from the document. Refuse links, oversized reads and
    # compressed streams that expand beyond the declared length.
    size, length = block["bytes"], block["raw"]
    if not (type(size) is int and type(length) is int and 0 < size <= limit and 0 < length <= limit):
        raise ValueError("Invalid CUDA block size")
    for path in _paths(directory, block):
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                continue
            with path.open("rb") as stream:
                data = stream.read(size + 1)
            if len(data) == size and hashlib.sha256(data).hexdigest() == block["sha256"]:
                return data
        except OSError:
            continue
    raise ValueError("Missing or damaged CUDA history block")


def expand(directory, compact, limit):
    index = compact["cuda_history"]
    positions, times = [], []
    series = [[] for _ in index["rows"]]
    if not series or len(series) != compact["run_index"] + 1:
        raise ValueError("Invalid CUDA repeat index")
    remaining = limit
    for block in index["blocks"]:
        compressed = _read(directory, block, limit)
        length = block["raw"]
        expanded = block["expanded"]
        if type(expanded) is not int or expanded <= 0:
            raise ValueError("Invalid CUDA expanded size")
        remaining -= expanded
        if remaining < 0:
            raise ValueError("CUDA history exceeds the recovery size limit")
        try:
            decoder = zlib.decompressobj()
            raw = decoder.decompress(compressed, length + 1)
        except zlib.error as exc:
            raise ValueError("Damaged CUDA history stream") from exc
        if len(raw) != length or not decoder.eof or decoder.unused_data:
            raise ValueError("Invalid CUDA history stream length")
        _unpack(raw, positions, times, series, expanded)
    if len(positions) != index["frames"] or list(map(len, series)) != index["rows"]:
        raise ValueError("CUDA history cursor mismatch")
    payload = dict(compact)
    del payload["cuda_history"]
    if "position_keys" in index:
        # In the first repeat the observation is already the last history frame.
        if not positions or payload["run_index"] != 0:
            raise ValueError("Invalid CUDA frame reference")
        payload["frame"] = dict(compact["frame"], positions={
            key: positions[-1][name] for key, name in index["position_keys"].items()})
    payload.update(positions_history=positions, history_times=times, completed_results=series[:-1],
                   number_observer=dict(compact["number_observer"], data=series[-1]))
    return payload


def compact(directory, payload, previous, write, limit):
    """Stage deltas before publishing a manifest. Advance the cursor only on commit."""
    frames, times = payload["positions_history"], payload["history_times"]
    series = [*payload["completed_results"], payload["number_observer"]["data"]]
    start = previous["frames"] if previous else 0
    cursors = previous["rows"] if previous else []
    blocks = list(previous["blocks"]) if previous else []
    rows = []
    for run, values in enumerate(series):
        offset = cursors[run] if run < len(cursors) else 0
        if offset > len(values):
            raise ValueError("CUDA count history went backwards")
        if offset < len(values):
            delta = values[offset:]
            rows.append([run, delta.tolist() if hasattr(delta, "tolist") else delta])
    if len(cursors) > len(series) or start > len(frames) or len(frames) != len(times):
        raise ValueError("CUDA history went backwards")
    if len(frames) > start or rows:
        raw, expanded = _pack(frames[start:], times[start:], rows)
        data = zlib.compress(raw, 1)
        if max(len(raw), len(data)) > limit or expanded + sum(
                b["expanded"] for b in blocks) > limit:
            raise ValueError("CUDA history exceeds the recovery size limit")
        block = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), raw=len(raw), expanded=expanded)
        primary, mirror = _paths(directory, block)
        write(primary, data)
        # Shared prefixes must survive corruption of a single file. The last
        # delta of a completed job is private to the newest generation.
        if not payload["complete"]:
            write(mirror, data)
        blocks.append(block)
    index = dict(blocks=blocks, frames=len(frames), rows=list(map(len, series)))
    frame = payload["frame"]
    if not payload["run_index"] and frames:
        keys = {s["id"]: re.sub(r"[^a-zA-Z0-9_]", "_", s.get("name") or s["id"])
                for s in payload["request"]["species"]}
        if {key: frames[-1][name] for key, name in keys.items()} == frame["positions"]:
            index["position_keys"] = keys
            frame = dict(frame, positions={})
    return dict(payload, frame=frame, cuda_history=index, positions_history=[], history_times=[],
                completed_results=[], number_observer=dict(payload["number_observer"], data=[]))


def prune(directory, indices):
    """Remove only unreferenced blocks from this locked job after rotation."""
    keep = {path for index in indices for block in index["blocks"] for path in _paths(directory, block)}
    for path in directory.glob("cuda-history-*"):
        if BLOCK.fullmatch(path.name) and path not in keep and not path.is_symlink():
            path.unlink()
