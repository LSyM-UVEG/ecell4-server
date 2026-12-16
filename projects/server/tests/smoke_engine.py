"""Exercise the packaged engine, including automatic port fallback."""

import argparse
import ast
import contextlib
import errno
import json
import os
from pathlib import Path
import re
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="backslashreplace")


@contextlib.contextmanager
def unavailable(port):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        # On macOS the previous server can leave 8765 in TIME_WAIT. Match
        # socket.create_server so we actually hold the port in that case.
        # Keep exclusive binding on WSL1, where two reuse listeners can coexist.
        if sys.platform == "darwin":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()
    except OSError as exc:
        listener.close()
        if exc.errno not in (errno.EACCES, errno.EADDRINUSE, 10013, 10048):
            raise
        yield  # Windows or another listener already makes this port unavailable.
    else:
        with listener:
            yield


def request(url, path, payload=None, timeout=120):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url + path, data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{path}: HTTP {exc.code}: {exc.read().decode(errors='replace')}") from exc


@contextlib.contextmanager
def running_engine(binary, args, folder, name):
    log_path = folder / f"{name}.log"
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", ECELL_RESULTS_DIR=str(folder / "saved-results"))
    options = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NO_WINDOW}
    job = None
    with log_path.open("wb") as log:
        process = subprocess.Popen([str(binary), "--host", "127.0.0.1", *args], stdout=log, stderr=subprocess.STDOUT, env=env, **options)
        try:
            if os.name == "nt":
                import win32api
                import win32job

                job = win32job.CreateJobObject(None, "")
                limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
                limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
                handle = win32api.OpenProcess(0x0101, False, process.pid)
                try:
                    win32job.AssignProcessToJobObject(job, handle)
                finally:
                    handle.Close()
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Engine exited with code {process.returncode}")
                text = log_path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"Set Engine Server URL in the web interface to: (http://[^\s]+)", text)
                if match:
                    url = match[1]
                    try:
                        if request(url, "/health", timeout=1) == {"status": "ok"}:
                            break
                    except (OSError, TimeoutError):
                        pass
                time.sleep(0.25)
            else:
                raise TimeoutError("Engine startup timed out")
            print(f"{name}: GET {url}/health OK", flush=True)
            yield url
        finally:
            if job is not None:
                job.Close()
            elif process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=True, capture_output=True)
                else:
                    os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=True, capture_output=True)
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
            if os.name == "nt" and env.get("ECELL_WORKSPACE"):
                # Killing the test job also kills the one-file parent, before
                # it can remove its extraction. Remove only this parent's files.
                temporary_root = (Path(env["ECELL_WORKSPACE"]) / ".build/tmp").resolve()
                for extracted in temporary_root.glob(f"_MEI{process.pid:08x}*"):
                    if extracted.is_symlink() or extracted.resolve().parent != temporary_root:
                        raise RuntimeError("Unexpected engine extraction path")
                    for attempt in range(10):
                        try:
                            shutil.rmtree(extracted)
                            break
                        except OSError:
                            if attempt == 9:
                                raise
                            time.sleep(0.1)
            print(log_path.read_text(encoding="utf-8", errors="replace"), flush=True)


def verify(binary, folder):
    payload = {
        "species": [{"id": "a", "name": "A", "radius": 0.025, "D": 0.01}, {"id": "b", "name": "B", "radius": 0.025, "D": 0.01}],
        "reactions": [{"id": "r", "reactants": ["a"], "products": ["b"], "k": 1.0}],
        "initial_conditions": [{"species_id": "a", "amount": 20}],
        "structures": [],
        "simulation": {"solver": "ode", "duration": 0.2, "edge_lengths": [1.0, 1.0, 1.0], "num_snapshots": 3},
    }
    with unavailable(62491):
        with running_engine(binary, [], folder, "automatic-fallback") as url:
            assert not url.endswith(":62491"), url
            assert request(url, "/openapi.json")["info"]["title"] == "E-Cell4 Simulator"
            native = request(url, "/version")
            from datetime import datetime, timedelta
            stamp = datetime.fromisoformat(native["built_at"].replace("Z", "+00:00"))
            assert stamp.utcoffset() == timedelta(0) and native["release"], native
            print(f"Engine {native['release']} built at {native['built_at']}", flush=True)
            for path in ("/version", "/version?check=1"):
                assert request(url, path) == native
            try:
                request(url, "/version", {})
            except RuntimeError as error:
                assert "HTTP 405:" in str(error), error
            else:
                raise AssertionError("POST /version should return 405")
            assert native["native_revision"] == "sorted-species-v1", native
            assert native["ecell4_base"] in ("2.1.2+lsym.4", "2.1.2+lsym.4.threads", "2.1.2+lsym.5", "2.1.2+lsym.5.threads", "2.1.2+lsym.5.cuda1", "2.1.2+lsym.6", "2.1.2+lsym.6.threads", "2.1.2+lsym.6.cuda1", "2.1.2+lsym.7", "2.1.2+lsym.7.threads", "2.1.2+lsym.7.cuda1",
                    "2.1.2+lsym.8", "2.1.2+lsym.8.threads", "2.1.2+lsym.8.cuda1"), native
            assert native["native_checkpoint"] == "ecell4-native-exact-v1", native
            assert "exact-checkpoints-v1" in native["capabilities"], native
            ast.parse(request(url, "/generate_script", payload)["code"])
            print("OpenAPI and generated Python: OK", flush=True)
            for solver in ("ode", "gillespie", "spatiocyte"):
                payload["simulation"]["solver"] = solver
                result = request(url, "/simulate", payload)
                rows = result["timeseries"][0]
                assert result["solver"] == solver and result["species_names"] == ["A", "B"] and len(rows) > 1, result
                if solver == "ode":
                    assert rows[-1][1] < rows[0][1] and rows[-1][2] > rows[0][2], rows
                if solver == "spatiocyte":
                    assert len(result["positions_history"]) >= 2, result
                print(f"POST /simulate ({solver}): {len(rows)} samples OK", flush=True)
        access_log = (folder / "automatic-fallback.log").read_text(encoding="utf-8", errors="replace")
        assert not re.search(r'"GET /version(?:\?[^ ]*)? HTTP/[^"]+" 200\b', access_log)
        assert '"POST /version HTTP/1.1" 405' in access_log
        assert '"POST /simulate HTTP/1.1" 200' in access_log
        print("VERSION POLL LOGGING VERIFIED", flush=True)
        with unavailable(8765):
            with running_engine(binary, [], folder, "both-ports-unavailable") as url:
                assert int(url.rsplit(":", 1)[1]) not in (0, 62491, 8765), url
    with running_engine(binary, ["--port", "0"], folder, "explicit-free-port") as url:
        assert int(url.rsplit(":", 1)[1]) > 0, url
    print("PACKAGED ENGINE VERIFIED", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="ecell-smoke-") as temp:
        verify(args.binary.resolve(strict=True), Path(temp))
