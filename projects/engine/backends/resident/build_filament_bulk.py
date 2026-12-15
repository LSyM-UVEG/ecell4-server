"""Compile the optional CPython 3.11 companion against the maintained LSyM headers."""
import argparse
from pathlib import Path
import subprocess
import sys
import sysconfig


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("-I", "--include", type=Path, action="append", default=[],
                     help="Include roots for pybind11, Python, Boost, GSL and HDF5")
    args = cli.parse_args()
    if sys.version_info[:2] != (3, 11) or sys.platform not in ("win32", "linux"):
        cli.error("Use CPython 3.11 and the Windows or Linux toolchain of the LSyM wheel")
    source = Path(__file__).resolve().with_name("FilamentBulk.cpp")
    base = source.parents[2] / "src/ecell4_base"
    out = args.out.resolve()
    generated = out / "include/ecell4/core"
    generated.mkdir(parents=True, exist_ok=True)
    config = (base / "ecell4/core/config.h.in").read_text()
    config = config.replace("#cmakedefine WITH_HDF5 1", "#define WITH_HDF5 1")
    config = config.replace("#cmakedefine HAVE_VTK 1", "/* #undef HAVE_VTK */")
    (generated / "config.h").write_text(config)
    includes = [out / "include", base, *(p.resolve() for p in args.include),
                Path(sysconfig.get_path("include"))]
    if sys.platform == "win32":
        cmd = ["cl", "/nologo", "/O2", "/EHsc", "/std:c++17", "/MD", "/fp:strict",
               "/DNDEBUG", "/DNOMINMAX", "/DGSL_DLL", "/DH5_BUILT_AS_DYNAMIC_LIB", "/LD",
               *("/I" + str(p) for p in includes), str(source), "/link",
               "/LIBPATH:" + str(Path(sys.base_prefix) / "libs"), "/OUT:_lsym_filament.pyd"]
    else:
        cmd = ["g++", "-shared", "-fPIC", "-std=c++17", "-DNDEBUG", "-O2",
               "-ffp-contract=off", "-fno-fast-math", "-fvisibility=hidden",
               *("-I" + str(p) for p in includes), str(source), "-o", "_lsym_filament.so"]
    subprocess.run(cmd, check=True, cwd=out)


if __name__ == "__main__":
    main()
