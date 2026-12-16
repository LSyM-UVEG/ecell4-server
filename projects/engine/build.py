"""Build the maintained E-Cell4 native source, independently of the HTTP server.

Requires a C++ compiler, CMake, Ninja, Boost headers, HDF5 (C/C++/HL), GSL,
pybind11 2.11.1, delvewheel on Windows or delocate on macOS. Build with Python 3.11.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import zipfile

sys.dont_write_bytecode = True
from source_tools import configure_temporary_storage, load_lock, prepare_source
configure_temporary_storage()

BASE_VERSION = "2.1.2+lsym.8"
VERSION = BASE_VERSION
REVISION = "sorted-species-v1"
SOURCES = {name: (spec["url"], spec["sha256"])
           for name, spec in load_lock().items() if isinstance(spec, dict)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wheel(extension, source, output):
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    platform_tag = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    tag = f"{tag}-{tag}-{platform_tag}"
    dist = f"ecell4_base-{VERSION}.dist-info"
    entries = {
        extension.name: extension.read_bytes(),
        f"{dist}/METADATA": (
            f"Metadata-Version: 2.1\nName: ecell4_base\nVersion: {VERSION}\n"
            "Summary: E-Cell4 native library with stable Spatiocyte event registration\n"
            "License: GPL-2.0\nHome-page: https://github.com/ecell/ecell4_base\n\n"
        ).encode(),
        f"{dist}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: ecell-native-build\n"
            f"Root-Is-Purelib: false\nTag: {tag}\n"
        ).encode(),
        f"{dist}/top_level.txt": b"ecell4_base\n",
    }
    for path in (source / "licenses").glob("*"):
        if path.is_file():
            entries[f"{dist}/licenses/{path.name}"] = path.read_bytes()
    for path in source.glob("LICENSE*"):
        if path.is_file():
            entries[f"{dist}/licenses/{path.name}"] = path.read_bytes()
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, content in entries.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        writer.writerow((name, "sha256=" + digest, len(content)))
    writer.writerow((f"{dist}/RECORD", "", ""))
    entries[f"{dist}/RECORD"] = record.getvalue().encode()
    path = output / f"ecell4_base-{VERSION}-{tag}.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return path


def main():
    global VERSION
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build-dir", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--prefix", type=Path, help="Native dependencies prefix (Library/ on conda Windows, CONDA_PREFIX on macOS)")
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--install", action="store_true")
    cli.add_argument("--backend", choices=("canonical", "threads", "cuda"), default="canonical")
    args = cli.parse_args()
    VERSION = BASE_VERSION + {"canonical": "", "threads": ".threads", "cuda": ".cuda1"}[args.backend]
    if args.backend == "cuda":
        if sys.platform == "darwin":
            cli.error("CUDA backend is supported on Windows and Linux only")
        cuda = Path(__file__).resolve().parent / "backends/cuda"
        ptx = json.loads((cuda / "ptx.json").read_text(encoding="utf-8"))
        for filename, key in (("surface.cu", "source_sha256"), ("SurfacePtx.hpp", "header_sha256")):
            if sha256(cuda / filename) != ptx[key]:
                cli.error("Stale CUDA PTX: run backends/cuda/generate_ptx.py")
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(1 | 2 | 0x8000)
    if sys.version_info[:2] != (3, 11):
        cli.error("Use Python 3.11 for all platform builds")
    machine = platform.machine().lower()
    if machine not in ("amd64", "x86_64") and not (sys.platform == "darwin" and machine == "arm64"):
        cli.error("Use x86-64, or a native arm64 Python on macOS")
    build = args.build_dir.resolve()
    cache = (args.cache or build / "cache").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    source = build / "source"
    inputs = prepare_source(source, cache)
    raw = build / "raw-wheel"
    output = build / "wheels"
    raw.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    env = dict(os.environ)
    if args.prefix:
        prefix = args.prefix.resolve()
        env["PATH"] = str(prefix / "bin") + os.pathsep + env["PATH"]
    cmake = shutil.which("cmake", path=env["PATH"])
    import pybind11
    cxx_flags = ("/DWIN32 /D_WINDOWS /W3 /GR /EHsc /fp:strict " if os.name == "nt"
                 else "-ffp-contract=off -fno-fast-math ")
    cxx_flags += '-DVERSION_INFO=\\"' + VERSION + '\\"'
    command = [cmake, "-S", str(source), "-B", str(build / "cmake"), "-G", "Ninja",
               "-DCMAKE_BUILD_TYPE=Release", "-DPYTHON_EXECUTABLE=" + sys.executable,
               "-Dpybind11_DIR=" + pybind11.get_cmake_dir(),
               "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=" + str(build / "extension"),
               "-DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF",
               "-DECELL4_LSYM_RUNTIME=ON",
               "-DECELL4_THREADS=" + ("ON" if args.backend in ("threads", "cuda") else "OFF"),
               "-DECELL4_CUDA=" + ("ON" if args.backend == "cuda" else "OFF"),
               "-DCMAKE_CXX_FLAGS=" + cxx_flags]
    if args.prefix:
        command.extend(["-DCMAKE_PREFIX_PATH=" + str(prefix), "-DBOOST_ROOT=" + str(prefix),
                        "-DGSL_ROOT_DIR=" + str(prefix), "-DHDF5_ROOT=" + str(prefix)])
    if sys.platform == "darwin":
        command.extend(["-DCMAKE_OSX_ARCHITECTURES=" + machine,
                        "-DCMAKE_OSX_DEPLOYMENT_TARGET=" + os.environ.get("MACOSX_DEPLOYMENT_TARGET", "15.0")])
    subprocess.run(command, env=env, check=True)
    if os.name == "nt" and args.prefix:
        # Upstream runs small GSL-linked table generators during the build.
        # Application-local DLLs also avoid selecting an older system MSVC runtime.
        generators = build / "cmake/greens_functions/tablegen"
        generators.mkdir(parents=True, exist_ok=True)
        for pattern in ("gsl*.dll", "lib*blas*.dll", "msvcp140*.dll", "vcruntime140*.dll", "concrt140.dll"):
            for library in (prefix / "bin").glob(pattern):
                shutil.copy2(library, generators / library.name)
    subprocess.run([cmake, "--build", str(build / "cmake"), "--target", "ecell4_base",
                    "--parallel", str(args.jobs)], env=env, check=True)
    extensions = list((build / "extension").glob("ecell4_base*" + sysconfig.get_config_var("EXT_SUFFIX")))
    if len(extensions) != 1:
        raise RuntimeError(f"Expected one native extension, found {extensions}")
    package = wheel(extensions[0], source, raw if os.name == "nt" or sys.platform == "darwin" else output)
    if os.name == "nt":
        if not args.prefix:
            cli.error("Windows needs --prefix so delvewheel can bundle the native DLLs")
        subprocess.run([sys.executable, "-m", "delvewheel", "repair", "--add-path", str(prefix / "bin"),
                        "-w", str(output), str(package)], env=env, check=True)
        package = output / package.name
    elif sys.platform == "darwin":
        # Bundle GSL/HDF5/BLAS and rewrite their install names before PyInstaller.
        # The executable must not depend on the build host's conda/Homebrew tree.
        repair_env = dict(env)
        if args.prefix:
            # Conda libraries use @rpath install names. Give delocate their
            # build-time location, including transitive dependencies.
            repair_env["DYLD_LIBRARY_PATH"] = str(prefix / "lib")
        # Invoke Python directly: a shell entry point can strip DYLD_* on macOS.
        subprocess.run([sys.executable, "-m", "delocate.cmd.delocate_wheel",
                        "--require-archs", machine, "-w", str(output), str(package)],
                       env=repair_env, check=True)
        repaired = list(output.glob(f"ecell4_base-{VERSION}-*.whl"))
        if len(repaired) != 1:
            raise RuntimeError(f"Expected one repaired macOS wheel, found {repaired}")
        package = repaired[0]
    provenance = {"version": VERSION, "backend": args.backend, "revision": REVISION, "sources": SOURCES,
                  "upstream_lock": load_lock(),
                  "source_files_sha256": inputs, "python": sys.version,
                  "platform": platform.platform(), "wheel": package.name,
                  "wheel_sha256": sha256(package)}
    (build / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    if args.install:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--force-reinstall",
                        str(package)], check=True)
        subprocess.run([sys.executable, "-c", "import ecell4_base; "
                        f"assert ecell4_base.__lsym_reproducibility__ == {REVISION!r}"], check=True)
    print(f"NATIVE_BUILD_VERIFIED: {package} SHA-256 {sha256(package)}", flush=True)


if __name__ == "__main__":
    main()
