"""Verify a downloaded macOS artifact before exercising it on a fresh runner."""
import hashlib
import json
import os
from pathlib import Path
import platform
import sys


def verify(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    arch = platform.machine()
    assert sys.platform == "darwin" and report["architecture"] == arch, report["architecture"]
    backend = report.get("backend", "canonical")
    assert backend in ("canonical", "threads") and backend == os.environ.get("EXPECTED_BACKEND", backend)
    assert report["native"].get("backend", "canonical") == backend
    variant = "threads-" if backend == "threads" else ""
    assert report["filename"] == f"E-Cell4-Engine-{variant}macos-{arch}"
    assert report["native"]["version"] == report["runtime"]["versions"]["ecell4_base"]
    assert report["native"]["version"].endswith(".threads") == (backend == "threads")
    binary = folder / report["filename"]
    assert binary.stat().st_size == report["size"]
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == report["sha256"]
    source_dir = Path(__file__).resolve().parents[1]
    for name, hashes in report["runtime"]["modules"].items():
        assert hashlib.sha256((source_dir / f"{name}.py").read_bytes()).hexdigest() == hashes["source_sha256"], name
    print("MACOS ARTIFACT HASH AND SOURCE VERIFIED", report["sha256"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
