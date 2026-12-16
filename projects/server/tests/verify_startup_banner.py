"""Check the first console line and native identity of a packaged engine."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage_paths import configure_temporary_storage
from smoke_engine import running_engine, request


def verify(binary, mode):
    configure_temporary_storage()
    with tempfile.TemporaryDirectory(prefix="ecell-banner-") as temporary:
        folder = Path(temporary)
        probe = folder / "identity_sim.py"
        probe.write_text(
            "import json, sys, tempfile, ecell4_base\n"
            "from importlib.metadata import version\n"
            "print(json.dumps({'backend':getattr(ecell4_base,'__lsym_backend__','canonical'),"
            "'version':version('ecell4_base'),'extraction':sys._MEIPASS,'temporary':tempfile.gettempdir()}))\n",
            encoding="utf-8",
        )
        result = subprocess.run([str(binary), str(probe)], capture_output=True, text=True,
                                encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}, timeout=120, check=True)
        # Simulation workers must keep their machine-readable output unchanged.
        identity = json.loads(result.stdout)
        scratch = Path(os.environ["ECELL_WORKSPACE"]) / ".build/tmp"
        assert Path(identity["extraction"]).is_relative_to(scratch), identity
        assert Path(identity["temporary"]) == scratch, identity
        backend = identity["backend"]
        expected_mode = "CUDA" if backend.startswith("cuda-") else "paralelo (CPU)" if backend.startswith("std-thread-") else "canonico"
        assert expected_mode == mode, identity
        with running_engine(binary, ["--port", "0"], folder, "banner") as url:
            native = request(url, "/version")
            assert native["ecell4_base"] == identity["version"], native
            gpu = "Metal" if sys.platform == "darwin" else "CUDA"
            assert gpu.lower() in native["spatiocyte_executors"], native
            expected = (f"E-Cell4 {native['ecell4']} | Motor: {native['ecell4_base']} | "
                        f"Version: {native['release']} | Soporte GPU: {gpu} | "
                        f"Compilado: {native['built_at']} | Modo: {mode}")
            first = (folder / "banner.log").read_text(encoding="utf-8").splitlines()[0]
            assert first == expected, (first, expected)
        return {"first_line": first, "identity": identity, "http_version": native,
                "checks": ["first_console_line", "release", "gpu_support", "alternate_port_http_health", "native_identity", "build_date", "worker_output", "bootloader_extraction_in_build"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("--mode", required=True, choices=["canonico", "paralelo (CPU)", "CUDA"])
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    report = verify(args.binary.resolve(strict=True), args.mode)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("STARTUP BANNER VERIFIED", flush=True)
