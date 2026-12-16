"""Verify packaged Python modules against the shared source snapshot (Python 3.11)."""

import argparse
import hashlib
import json
import marshal
from pathlib import Path
import sys
import types

from PyInstaller.archive.readers import CArchiveReader


def canonical(value):
    if isinstance(value, types.CodeType):
        # Only the filesystem-dependent co_filename is omitted.
        fields = ("co_name", "co_qualname", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount",
                  "co_nlocals", "co_stacksize", "co_flags", "co_code", "co_consts", "co_names",
                  "co_varnames", "co_freevars", "co_cellvars", "co_firstlineno", "co_linetable",
                  "co_exceptiontable")
        return {name: canonical(getattr(value, name)) for name in fields}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, tuple):
        return {"tuple": [canonical(item) for item in value]}
    if isinstance(value, frozenset):
        return {"frozenset": sorted((canonical(item) for item in value), key=repr)}
    return value


def digest(code):
    return hashlib.sha256(json.dumps(canonical(code), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify(binary, source_dir):
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Run with the same Python minor version as the engines: 3.11")
    archive = CArchiveReader(str(binary))
    pyz = archive.open_embedded_archive("PYZ.pyz")
    modules = {}
    for module in ("server", "parser", "validation", "engine_startup", "rng_state", "checkpoints", "cuda_history", "live_results", "spatial_geometry", "saved_results", "storage_paths"):
        code = marshal.loads(archive.extract(module)) if module == "server" else pyz.extract(module)
        source = (source_dir / (module + ".py")).read_bytes()
        expected = compile(source, module + ".py", "exec", dont_inherit=True, optimize=0)
        actual = digest(code)
        assert actual == digest(expected), f"Packaged {module} differs from the shared source"
        modules[module] = {"source_sha256": hashlib.sha256(source).hexdigest(), "code_sha256": actual}
    assert archive.extract("rng_state.py") == (source_dir / "rng_state.py").read_bytes(), "Standalone RNG helper differs from the shared source"
    assert archive.extract("checkpoints.py") == (source_dir / "checkpoints.py").read_bytes(), "Standalone checkpoint helper differs from the shared source"
    assert archive.extract("live_results.py") == (source_dir / "live_results.py").read_bytes(), "Live display helper differs from the shared source"
    assert archive.extract("storage_paths.py") == (source_dir / "storage_paths.py").read_bytes()
    companion = "_lsym_filament.pyd" if binary.suffix == ".exe" else "_lsym_filament.so"
    if "resident-build.json" in archive.toc:
        descriptor = json.loads(archive.extract("resident-build.json"))
        if "filament_sha256" in descriptor or companion in archive.toc:
            assert archive.toc[companion][-1] == "b", "Filament extension must be a binary"
            assert hashlib.sha256(archive.extract(companion)).hexdigest() == descriptor["filament_sha256"]
            backends = source_dir.parent / "engine/backends"
            for name in ("resident/FilamentBulk.cpp", "resident/build_filament_bulk.py",
                         "cuda/resident/lsym_resident.py", "resident/resident_web.py"):
                source = (backends / name).read_bytes()
                assert hashlib.sha256(source).hexdigest() == descriptor["sources"][name], name
                if name.endswith(".py") and not name.endswith("build_filament_bulk.py"):
                    assert archive.extract(Path(name).name) == source, name
    versions = {}
    for package in ("ecell4", "ecell4_base", "h5py"):
        entry = next(n for n in archive.toc
                     if n.replace("\\", "/").startswith(package + "-") and n.endswith("METADATA"))
        metadata = archive.extract(entry).decode()
        versions[package] = next(line.split(": ", 1)[1] for line in metadata.splitlines()
                                 if line.startswith("Version: "))
    assert versions["ecell4"] == "1.2.5" and versions["h5py"] == "3.15.1", versions
    assert versions["ecell4_base"] in ("2.1.2+lsym.4", "2.1.2+lsym.4.threads", "2.1.2+lsym.5", "2.1.2+lsym.5.threads", "2.1.2+lsym.5.cuda1", "2.1.2+lsym.6", "2.1.2+lsym.6.threads", "2.1.2+lsym.6.cuda1", "2.1.2+lsym.7", "2.1.2+lsym.7.threads", "2.1.2+lsym.7.cuda1",
                    "2.1.2+lsym.8", "2.1.2+lsym.8.threads", "2.1.2+lsym.8.cuda1"), versions
    with binary.open("rb") as stream:
        binary_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"binary": str(binary), "size": binary.stat().st_size, "sha256": binary_hash,
            "modules": modules, "versions": versions}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = verify(args.binary, args.source_dir)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("PACKAGED_RUNTIME_MATCHES_SHARED_SOURCE", result["sha256"])
