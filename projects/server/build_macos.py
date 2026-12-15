"""Build and exercise a native, self-contained macOS console engine."""

import sys
sys.dont_write_bytecode = True
from storage_paths import configure_temporary_storage
configure_temporary_storage()

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ("smoke_engine", "verify_workflow_http", "verify_exact_http", "verify_live_http",
          "verify_spatial_http", "verify_world_sampling_http", "verify_curved_http", "verify_path_http",
          "verify_saved_results_http", "verify_storage_http", "verify_resident_http")


def build(args):
    arch = platform.machine().lower()
    if sys.platform != "darwin" or arch not in ("arm64", "x86_64"):
        raise RuntimeError("Run on macOS with native arm64 or x86_64 Python; cross-compiling is not supported")
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("Use Python 3.11 from projects/server/macos-environment.yml")
    if int(platform.mac_ver()[0].split('.')[0]) < 15:
        raise RuntimeError("This build targets macOS 15 or newer")
    prefix = Path(args.prefix or os.environ.get("CONDA_PREFIX", sys.prefix)).resolve()
    if not (prefix / "include/boost").is_dir():
        raise RuntimeError("Activate projects/server/macos-environment.yml, or set --prefix to the native dependencies")
    backend = args.backend
    folder = Path(args.build_dir or os.environ.get("ECELL_BUILD_DIR", f".build/macos-{arch}-{backend}")).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    python = folder / "venv/bin/python"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONNOUSERSITE="1", PYTHONUTF8="1",
               MACOSX_DEPLOYMENT_TARGET="15.0")

    def run(name, command):
        print(f"START {name}", flush=True)
        with (folder / f"{name}.log").open("wb") as log:
            result = subprocess.run(list(map(str, command)), cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            print((folder / f"{name}.log").read_text(errors="replace"), flush=True)
            raise RuntimeError(f"{name} failed; see {folder / (name + '.log')}")
        print(f"PASS {name}", flush=True)

    run("venv", [sys.executable, "-m", "venv", python.parents[1]])
    backends = ROOT / "projects/engine/backends"
    run("resident", [python, backends / "cuda/resident/build.py", "--out", folder / "resident"])
    run("host-transactions-build", ["clang++", "-std=c++17", "-O2", "-Wno-unknown-attributes",
                                    "-ffp-contract=off", ROOT / "projects/engine/tests/metal_transactions.cpp",
                                    "-o", folder / "test-transactions"])
    run("host-transactions", [folder / "test-transactions"])
    tool = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True)
    if tool.returncode == 0:
        run("shader", ["xcrun", "-sdk", "macosx", "metal", "-c", backends / "metal/Transactions.metal",
                       "-o", folder / "Transactions.air"])
    run("build-tools", [python, "-m", "pip", "install", "pybind11==2.11.1", "delocate==0.13.0", "numpy"])
    # Build first: there may be no upstream ecell4_base wheel for Apple Silicon.
    run("native", [python, "projects/engine/build.py", "--build-dir", folder / "native",
                   "--prefix", prefix, "--backend", backend, "--install"])
    run("dependencies", [python, "-m", "pip", "install", "-r", "projects/server/requirements.txt",
                         "-c", "projects/server/build-constraints.txt"])
    run("pip-check", [python, "-m", "pip", "check"])
    run("pip-freeze", [python, "-m", "pip", "freeze", "--all"])
    run("timestamp", [python, "projects/server/build_timestamp.py", folder / "engine-built-at.txt"])
    variant = "threads-" if backend == "threads" else ""
    name = f"E-Cell4-Engine-{variant}macos-{arch}"
    command = [python, "-m", "PyInstaller", "--name", name, "--onefile", "--clean", "--noconfirm",
               "--target-arch", arch, "--distpath", folder / "dist", "--workpath", folder / "work",
               "--specpath", folder, "--collect-all", "ecell4", "--collect-all", "ecell4_base",
               "--copy-metadata", "h5py"]
    if args.codesign_identity:
        command.extend(["--codesign-identity", args.codesign_identity])
    command.extend(["--add-binary", f"{folder / 'resident/liblsym_resident.dylib'}:.",
                    "--add-data", f"{backends / 'cuda/resident/lsym_resident.py'}:.",
                    "--add-data", f"{backends / 'resident/resident_web.py'}:."])
    for path in [ROOT / f"projects/server/{name}.py" for name in ("rng_state", "checkpoints", "live_results", "storage_paths")]:
        command.extend(["--add-data", f"{path}:."])
    command.extend(["--add-data", f"{folder / 'engine-built-at.txt'}:.", "projects/server/server.py"])
    run("bootloader", [python, "projects/server/build_bootloader.py", "--build-dir", folder / "bootloader", "--install"])
    run("pyinstaller", command)
    binary = folder / "dist" / name
    run("architecture", ["lipo", binary, "-verify_arch", arch])
    run("codesign", ["codesign", "--verify", "--strict", "--verbose=2", binary])
    run("verify_startup_banner", [python, "projects/server/tests/verify_startup_banner.py", binary,
                                  "--mode", "paralelo (CPU)" if backend == "threads" else "canonico",
                                  "--output", folder / "banner.json"])
    for check in CHECKS:
        run(check, [python, "-u", f"projects/server/tests/{check}.py", binary])
    if (env.get("LSYM_METAL_BASELINE") and env.get("LSYM_METAL_SURFACE_BASELINE")
            and "PASS metal " in (folder / "verify_resident_http.log").read_text(errors="replace")):
        run("metal-paired", [binary, ROOT / "projects/engine/tests/metal_benchmark_sim.py"])
    run("runtime", [python, "projects/server/tests/verify_packaged_runtime.py", binary,
                    "--output", folder / "runtime.json"])
    runtime = json.loads((folder / "runtime.json").read_text())
    report = {"platform": "macos", "architecture": arch, "minimum_macos": "15.0",
              "filename": name, "size": binary.stat().st_size,
              "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
              "built_at": (folder / "engine-built-at.txt").read_text().strip(),
              "backend": backend, "startup": json.loads((folder / "banner.json").read_text()),
              "checks": ["verify_startup_banner", *CHECKS], "runtime": runtime,
              "metal_shader_compiled": tool.returncode == 0,
              # Server shutdown logs can outlive the test output. Keep the
              # actual evidence even if it is more than 512 bytes from EOF.
              "resident_check": "\n".join(line for line in
                  (folder / "verify_resident_http.log").read_text(errors="replace").splitlines()
                  if line.startswith(("PASS ", "HCP median seconds ", "NO METAL DEVICE", "RESIDENT VERIFIED"))),
              "resident_sources": {p.relative_to(backends).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [*backends.glob("metal/*.hpp"), backends / "metal/MetalExecutor.mm",
                                             backends / "metal/Transactions.metal", backends / "resident/resident_web.py",
                                             backends / "cuda/resident/ResidentArrays.hpp", backends / "cuda/resident/ResidentFilament.hpp",
                                             backends / "cuda/resident/build.py",
                                             backends / "cuda/resident/lsym_resident.py", backends / "cuda/resident/ResidentEngine.cpp",
                                             backends / "cuda/resident/ResidentCore.hpp", backends / "threads/ThreadPool.hpp"]},
              "native": json.loads((folder / "native/provenance.json").read_text()),
              "native_patch_sha256": {name: hashlib.sha256((ROOT / 'projects/engine' / name).read_bytes()).hexdigest()
                                      for name in ('build.py', 'source_tools.py', 'upstream.lock.json', 'src/ecell4_base/ecell4/python_api/exact_checkpoint.hpp')},
              "build_host": platform.platform(), "python": sys.version,
              "signing": "developer-id" if args.codesign_identity else "ad-hoc",
              "notarized": False}
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # tar preserves the executable bit when downloaded as a GitHub artifact.
    with tarfile.open(folder / f"{name}.tar.gz", "w:gz") as archive:
        archive.add(binary, arcname=name)
        for item in ("report.json", "runtime.json", "pip-freeze.log"):
            archive.add(folder / item, arcname=item)
    (ROOT / "public").mkdir(exist_ok=True)
    shutil.copy2(binary, ROOT / "public" / name)
    print(f"MACOS ENGINE VERIFIED: {name} SHA-256 {report['sha256']}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prefix", default=os.environ.get("ECELL_NATIVE_PREFIX"))
    cli.add_argument("--build-dir")
    cli.add_argument("--backend", choices=("canonical", "threads"), default="canonical")
    cli.add_argument("--codesign-identity", default=os.environ.get("ECELL_CODESIGN_IDENTITY"))
    build(cli.parse_args())
