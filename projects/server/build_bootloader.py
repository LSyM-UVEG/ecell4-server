"""Build the pinned PyInstaller loader with E-Cell's pre-extraction temp policy."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from storage_paths import configure_temporary_storage, workspace_root

ROOT = workspace_root()
VERSION = "6.22.3"
SHA256 = "05eb2f5615503e72939a7224d68b4aff572c6b0438ee4a17d0a4b481f399362d"


def build(folder):
    configure_temporary_storage(ROOT)
    folder = folder.resolve()
    if not folder.is_relative_to(ROOT / ".build"):
        raise ValueError("Build the bootloader inside the project's .build directory")
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "pyinstaller.tar.gz"
    if not archive.exists():
        import json
        metadata = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/pyinstaller/{VERSION}/json", timeout=60))
        source = next(item for item in metadata["urls"] if item["packagetype"] == "sdist")
        urllib.request.urlretrieve(source["url"], archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("PyInstaller source checksum mismatch")
    with tarfile.open(archive) as source:
        # Also works with the pinned Linux Python 3.11.2, before tarfile filters.
        members = [item for item in source.getmembers() if item.isfile() or item.isdir()]
        for item in members:
            if not (folder / item.name).resolve().is_relative_to(folder):
                raise ValueError(f"Unsafe source archive member: {item.name}")
        source.extractall(folder, members=members)
    source = folder / f"pyinstaller-{VERSION}"
    target = source / "bootloader/src/pyi_main.c"
    text = target.read_text(encoding="utf-8")
    include = '#include "pyi_security.h"'
    call = "if (pyi_create_temporary_application_directory(pyi_ctx) < 0) {"
    if text.count(include) != 1 or text.count(call) != 1:
        raise RuntimeError("Pinned bootloader patch context changed")
    text = text.replace(include, include + '\n#include "storage_tmpdir.h"')
    text = text.replace(call, "if (ecell_storage_tmpdir(pyi_ctx) < 0 || pyi_create_temporary_application_directory(pyi_ctx) < 0) {")
    target.write_text(text, encoding="utf-8")
    shutil.copy2(Path(__file__).resolve().parent / "bootloader/storage_tmpdir.h", target.with_name("storage_tmpdir.h"))
    subprocess.run([sys.executable, "waf", "all", "--jobs=2"],
                   cwd=source / "bootloader", check=True)
    print(f"BOOTLOADER_BUILT {source / 'PyInstaller/bootloader'}", flush=True)
    return source


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build-dir", type=Path, required=True)
    cli.add_argument("--install", action="store_true", help="Install into this build environment's PyInstaller")
    args = cli.parse_args()
    source = build(args.build_dir)
    if args.install:
        import PyInstaller
        shutil.copytree(source / "PyInstaller/bootloader", Path(PyInstaller.__file__).parent / "bootloader", dirs_exist_ok=True)
