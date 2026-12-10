"""Install the HTTP server in a workspace-local venv using a maintained wheel."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from storage_paths import configure_temporary_storage, workspace_root


def main():
    configure_temporary_storage()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine-wheel", type=Path, required=True)
    args = cli.parse_args()
    if sys.version_info[:2] != (3, 11):
        cli.error("Use Python 3.11")
    wheel = args.engine_wheel.resolve(strict=True)
    server = Path(__file__).resolve().parent
    environment = workspace_root() / ".build/server-env"
    subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", str(wheel), "-r", str(server / "requirements.txt"),
                    "-c", str(server / "build-constraints.txt")], check=True)
    print(f'Run: "{python}" -B "{server / "server.py"}" --port 62492')


if __name__ == "__main__":
    main()
