"""Portable MT19937 state, independent of GSL's native unsigned-long width.

Only validated fixed-size RNG data is accepted from JSON. Imported HDF5 and
pickle files are never loaded. An empty carrier world avoids the native RNG
file's version-tag bug without copying any simulation particles.
"""
import base64
import ctypes
import hashlib
import struct
import tempfile
import time
from pathlib import Path
from storage_paths import temporary_root

RNG_FORMAT = "ecell4-gsl-mt19937-v1"
_PACK = struct.Struct("<624Ii")


class _NativeState(ctypes.Structure):
    _fields_ = [("words", ctypes.c_ulong * 624), ("index", ctypes.c_int)]


def validate_rng_state(state):
    if not isinstance(state, dict) or state.get("format") != RNG_FORMAT:
        raise ValueError("Unsupported saved random-state format")
    data = state.get("data")
    if not isinstance(data, str) or len(data) != 4 * ((_PACK.size + 2) // 3):
        raise ValueError("Invalid saved random-state size")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, TypeError) as error:
        raise ValueError("Invalid saved random-state encoding") from error
    if len(raw) != _PACK.size or hashlib.sha256(raw).hexdigest() != state.get("sha256"):
        raise ValueError("Saved random-state checksum mismatch")
    values = _PACK.unpack(raw)
    if not 0 <= values[-1] <= 624 or not any(values[:-1]):
        raise ValueError("Invalid MT19937 state")
    return values


class RandomStateStore:
    def __init__(self, directory=None):
        self._directory = tempfile.TemporaryDirectory(prefix="ecell-rng-", dir=directory or temporary_root())
        self._path = str(Path(self._directory.name) / "rng.h5")
        self.capture_seconds = 0.0

    def capture(self, rng):
        import h5py
        import numpy as np
        from ecell4_base import core, gillespie

        started = time.perf_counter()
        # This constructor/save does not draw random numbers or copy the real world.
        carrier = gillespie.World(core.Real3(1, 1, 1), rng)
        carrier.save(self._path)
        with h5py.File(self._path, "r") as file:
            dataset = file["rng"]
            if dataset.shape != (ctypes.sizeof(_NativeState),):
                raise RuntimeError("Unsupported native MT19937 layout")
            buffer = np.empty(dataset.shape, dtype="u1")
            datatype = dataset.id.get_type()
            dataset.id.read(h5py.h5s.ALL, h5py.h5s.ALL, buffer, mtype=datatype)
        native = _NativeState.from_buffer_copy(buffer.tobytes())
        if any(value > 0xffffffff for value in native.words):
            raise RuntimeError("Unsupported MT19937 word width")
        raw = _PACK.pack(*native.words, native.index)
        state = {"format": RNG_FORMAT, "data": base64.b64encode(raw).decode("ascii"),
                 "sha256": hashlib.sha256(raw).hexdigest()}
        validate_rng_state(state)
        self.capture_seconds += time.perf_counter() - started
        return state

    def restore(self, rng, state):
        import h5py
        import numpy as np

        values = validate_rng_state(state)
        native = _NativeState()
        native.words[:] = values[:-1]
        native.index = values[-1]
        raw = bytes(native)
        # Build our own bounded dataset; no user-supplied HDF5 is ever parsed.
        with h5py.File(self._path, "w", libver="earliest") as file:
            datatype = h5py.h5t.create(h5py.h5t.OPAQUE, 1)
            datatype.set_tag(b"GSLRandomNumberGenerator state type")
            space = h5py.h5s.create_simple((len(raw),))
            dataset = h5py.h5d.create(file.id, b"rng", datatype, space)
            dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, np.frombuffer(raw, dtype="u1"), mtype=datatype)
        rng.load(self._path)

    def close(self):
        self._directory.cleanup()


def script_source():
    """The same helper is included verbatim in standalone Python exports."""
    return Path(__file__).with_suffix(".py").read_text(encoding="utf-8").replace("from storage_paths import temporary_root\n", "")
