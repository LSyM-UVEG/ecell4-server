"""Verify a downloaded macOS artifact before exercising it on a fresh runner."""
import hashlib
import json
from pathlib import Path
import platform
import sys


def verify(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    arch = platform.machine()
    assert sys.platform == "darwin" and report["architecture"] == arch, report["architecture"]
    assert report["filename"] == f"E-Cell4-Engine-macos-{arch}"
    binary = folder / report["filename"]
    assert binary.stat().st_size == report["size"]
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == report["sha256"]
    source_dir = Path(__file__).resolve().parents[1]
    for name, hashes in report["runtime"]["modules"].items():
        assert hashlib.sha256((source_dir / f"{name}.py").read_bytes()).hexdigest() == hashes["source_sha256"], name
    print("MACOS ARTIFACT HASH AND SOURCE VERIFIED", report["sha256"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
