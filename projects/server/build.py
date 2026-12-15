"""Package the HTTP host using an explicitly supplied native engine wheel.

Run with Python 3.11 in an isolated build environment and a C++17 compiler.
The native wheel is supplied by the caller. Build the resident extension
from the adjacent engine tree and package it with the HTTP adapter.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from storage_paths import configure_temporary_storage, workspace_root

SERVER = Path(__file__).resolve().parent


def main():
    configure_temporary_storage()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine-wheel", type=Path, required=True)
    cli.add_argument("--filament-library", type=Path, help="Prebuilt LSyM batch extension for this wheel")
    cli.add_argument("--build-dir", type=Path, required=True)
    args = cli.parse_args()
    if sys.version_info[:2] != (3, 11):
        cli.error("Use Python 3.11 in a dedicated build environment")
    folder = args.build_dir.resolve()
    if not folder.is_relative_to(workspace_root() / ".build"):
        cli.error("Build directory must be inside .build/")
    wheel = args.engine_wheel.resolve(strict=True)
    if wheel.suffix != ".whl" or not wheel.name.startswith("ecell4_base-"):
        cli.error("Supply the maintained engine's ecell4_base wheel")
    folder.mkdir(parents=True, exist_ok=True)
    def run(*command):
        subprocess.run([sys.executable, *map(str, command)], check=True, cwd=SERVER)
    run("-m", "pip", "install", wheel, "-r", SERVER / "requirements.txt", "-c", SERVER / "build-constraints.txt")
    run("-c", "import ecell4_base as e; assert e.__lsym_reproducibility__ == 'sorted-species-v1'; assert hasattr(e, '__lsym_checkpoint__')")
    run("-m", "pip", "check")
    run(SERVER / "build_timestamp.py", folder / "engine-built-at.txt")
    backends = SERVER.parent / "engine/backends"
    run(backends / "cuda/resident/build.py", "--out", folder / "resident")
    library = {"darwin": "liblsym_resident.dylib", "win32": "lsym_resident.dll"}.get(sys.platform, "liblsym_resident.so")
    run(SERVER / "build_bootloader.py", "--build-dir", folder / "bootloader", "--install")
    arch = platform.machine().lower()
    name = "E-Cell4-Engine" if os.name == "nt" else f"E-Cell4-Engine-{'macos' if sys.platform == 'darwin' else 'linux'}-{arch}"
    command = ["-m", "PyInstaller", "--name", name, "--onefile", "--clean", "--noconfirm",
               "--distpath", folder / "dist", "--workpath", folder / "work", "--specpath", folder,
               "--collect-all", "ecell4", "--collect-all", "ecell4_base", "--copy-metadata", "h5py"]
    if args.filament_library:
        companion = {"win32": "_lsym_filament.pyd", "linux": "_lsym_filament.so"}.get(sys.platform)
        if args.filament_library.name != companion:
            cli.error("Incorrect filament extension for this platform")
        command.extend(["--add-binary", str(args.filament_library.resolve(strict=True)) + os.pathsep + "."])
    for path in [SERVER / (module + ".py") for module in ("storage_paths", "rng_state", "checkpoints", "live_results")]:
        command.extend(["--add-data", str(path) + os.pathsep + "."])
    command.extend(["--add-binary", str(folder / "resident" / library) + os.pathsep + ".",
                    "--add-data", str(backends / "cuda/resident/lsym_resident.py") + os.pathsep + ".",
                    "--add-data", str(backends / "resident/resident_web.py") + os.pathsep + ".",
                    "--add-data", str(folder / "engine-built-at.txt") + os.pathsep + ".", SERVER / "server.py"])
    run(*command)
    binary = folder / "dist" / (name + (".exe" if os.name == "nt" else ""))
    for test in ("smoke_engine", "verify_workflow_http", "verify_exact_http", "verify_live_http", "verify_saved_results_http", "verify_storage_http", "verify_resident_http"):
        run(SERVER / "tests" / (test + ".py"), binary)
    report = {"engine_wheel": wheel.name, "engine_wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
              "filename": binary.name, "size": binary.stat().st_size, "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "python": sys.version, "platform": platform.platform()}
    (folder / "server-build.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Verified HTTP host: {binary}")


if __name__ == "__main__":
    main()
