"""Source preparation shared by the standalone engine build and upstream review."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import urllib.request

ENGINE = Path(__file__).resolve().parent
SOURCE = ENGINE / "src/ecell4_base"


def workspace_root():
    candidate = ENGINE.parent.parent
    return candidate if (candidate / "projects/engine").resolve() == ENGINE else ENGINE


def configure_temporary_storage():
    root = workspace_root() / ".build"
    for variable, folder in (("TEMP", "tmp"), ("TMP", "tmp"), ("TMPDIR", "tmp"),
                             ("PIP_CACHE_DIR", "pip-cache"), ("XDG_CACHE_HOME", "cache")):
        path = root / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    tempfile.tempdir = str(root / "tmp")
    return root


def load_lock():
    return json.loads((ENGINE / "upstream.lock.json").read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Source links are not supported: {path}")
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = digest(path)
    return result


def download(spec, cache):
    cache.mkdir(parents=True, exist_ok=True)
    expected = spec["sha256"]
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("An exact SHA-256 is required")
    target = cache / (expected + ".tar.gz")
    if not target.exists():
        with urllib.request.urlopen(spec["url"], timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Upstream archive SHA-256 mismatch")
        target.write_bytes(data)
    if digest(target) != expected:
        raise ValueError(f"Cached archive SHA-256 mismatch: {target}")
    return target


def extract(archive, destination):
    """Strip one common root, rejecting traversal, links and ambiguous entries."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    seen = set()
    archive_root = None
    with tarfile.open(archive, "r:gz") as source:
        for item in source.getmembers():
            parts = PurePosixPath(item.name).parts
            if not parts or item.name.startswith("/") or "\\" in item.name or any(
                    p in ("..", ".") or ":" in p for p in parts):
                raise ValueError(f"Unsafe archive member: {item.name}")
            archive_root = archive_root or parts[0]
            if parts[0] != archive_root:
                raise ValueError("Archive must have one root directory")
            if item.isdir():
                continue
            if not item.isfile() or len(parts) < 2:
                raise ValueError(f"Unsupported archive member: {item.name}")
            target = destination.joinpath(*parts[1:])
            if not target.resolve().is_relative_to(root) or str(target).casefold() in seen:
                raise ValueError(f"Ambiguous archive member: {item.name}")
            seen.add(str(target).casefold())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.extractfile(item).read())


def sync_tree(source, destination):
    """Synchronize only a generated tree, preserving unchanged file timestamps."""
    expected = manifest(source)
    for relative in manifest(destination) if destination.exists() else ():
        if relative not in expected:
            (destination / relative).unlink()
    # Upstream can replace a directory by a file; remove empty generated folders.
    for folder in sorted(destination.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    for relative, sha in expected.items():
        target = destination / relative
        if not target.exists() or digest(target) != sha:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target)
    return expected


def prepare_source(destination, cache):
    # Never extract upstream over maintained files or apply patches during builds.
    destination = destination.resolve()
    scratch = (workspace_root() / ".build").resolve()
    if not destination.is_relative_to(scratch):
        raise ValueError("Build source directory must be inside this workspace's .build/")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="engine-source-", dir=scratch / "tmp") as temporary:
        combined = Path(temporary) / "source"
        shutil.copytree(SOURCE, combined)
        shutil.copytree(ENGINE / "profiling", combined / "lsym/profiling")
        shutil.copytree(ENGINE / "backends/threads", combined / "lsym/threads")
        shutil.copytree(ENGINE / "backends/cuda", combined / "lsym/cuda")
        extract(download(load_lock()["greens_functions"], cache), combined / "greens_functions")
        return sync_tree(combined, destination)
