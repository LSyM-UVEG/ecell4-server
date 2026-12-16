"""Bind the engine's HTTP listener before starting Uvicorn."""

import argparse
from datetime import datetime, timezone
import errno
from importlib.metadata import version
import os
from pathlib import Path
import socket
import sys

DEFAULT_PORT = 62491
FALLBACK_PORT = 8765
PORT_UNAVAILABLE = {errno.EACCES, errno.EADDRINUSE, 10013, 10048}
ENGINE_RELEASE = "20261216-auto-frame"


def supports_resident_sources():
    """Check the resident ABI without creating a CUDA context."""
    try:
        from lsym_resident import library
        return hasattr(library(optional=True), "resident_create_sources")
    except (ImportError, OSError, RuntimeError, AttributeError):
        return False


def spatiocyte_executors():
    """Report packaged capabilities, independent of the solver chosen for a run."""
    library = {"darwin": "liblsym_resident.dylib", "win32": "lsym_resident.dll"}.get(sys.platform, "liblsym_resident.so")
    if not Path(os.environ.get("LSYM_RESIDENT_LIBRARY", Path(__file__).with_name(library))).is_file():
        return ["native"]
    gpu = "metal" if sys.platform == "darwin" else "cuda"
    return ["auto", "cpu", "threads", gpu, "native"]


def startup_banner():
    """Identify the loaded engine, independently of its executable filename."""
    import ecell4_base

    backend = getattr(ecell4_base, "__lsym_backend__", "canonical")
    if backend == "canonical":
        mode = "canonico"
    elif backend.startswith("std-thread-"):
        mode = "paralelo (CPU)"
    elif backend.startswith("cuda-"):
        mode = "CUDA"
    else:
        mode = backend
    if getattr(sys, "frozen", False):
        stamp = Path(__file__).with_name("engine-built-at.txt").read_text(encoding="ascii").strip()
        date_label = "Compilado"
    else:
        stamp = datetime.fromtimestamp(Path(__file__).stat().st_mtime, timezone.utc).isoformat(timespec="seconds")
        date_label = "Fuentes"
    executors = spatiocyte_executors()
    gpu = "Metal" if "metal" in executors else "CUDA" if "cuda" in executors else None
    support = f" | Soporte GPU: {gpu}" if gpu else ""
    return (f"E-Cell4 {version('ecell4')} | Motor: {version('ecell4_base')} | "
            f"Version: {ENGINE_RELEASE}{support} | {date_label}: {stamp} | Modo: {mode}")


def port_number(value):
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("port must be an integer") from None
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("port must be between 0 and 65535")
    return port


def bind_listener(host, port=None):
    """Keep the chosen socket open so another process cannot claim its port."""
    ports = (DEFAULT_PORT, FALLBACK_PORT, 0) if port is None else (port,)
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    for index, candidate in enumerate(ports):
        try:
            return socket.create_server((host, candidate), family=family)
        except OSError as exc:
            if exc.errno not in PORT_UNAVAILABLE or index == len(ports) - 1:
                raise
            print(
                f"Cannot listen on {host}:{candidate}: {exc}. Trying another port.",
                file=sys.stderr,
                flush=True,
            )


def run_server(app, argv=None):
    print(startup_banner(), flush=True)
    parser = argparse.ArgumentParser(description="Start the E-Cell4 simulation engine.")
    parser.add_argument("--host", default="0.0.0.0", help="Listen address (default: 0.0.0.0)")
    parser.add_argument(
        "--port", type=port_number,
        help="TCP port (default: 62491, with automatic fallback; 0 selects a free port)",
    )
    args = parser.parse_args(argv)
    try:
        listener = bind_listener(args.host, args.port)
    except OSError as exc:
        requested_port = DEFAULT_PORT if args.port is None else args.port
        print(
            f"ERROR: Cannot start the engine on {args.host}:{requested_port}: {exc}\n"
            "Check --host and try another port, for example --port 8765 or --port 0.",
            file=sys.stderr,
            flush=True,
        )
        return 1

    with listener:
        import uvicorn

        port = listener.getsockname()[1]
        display_host = {"0.0.0.0": "localhost", "::": "::1"}.get(args.host, args.host)
        if ":" in display_host:
            display_host = f"[{display_host}]"
        url = f"http://{display_host}:{port}"
        print(f"Starting E-Cell4 simulator on {url}", flush=True)
        print(f"Docs: {url}/docs", flush=True)
        print(f"Set Engine Server URL in the web interface to: {url}", flush=True)
        server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=port))
        server.run(sockets=[listener])
        return 0 if server.started else 1
