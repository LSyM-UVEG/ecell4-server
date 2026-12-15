"""
E-Cell4 simulation server.
Usage: python server.py [--host ADDRESS] [--port PORT]
"""

import sys
sys.dont_write_bytecode = True
from storage_paths import configure_temporary_storage
configure_temporary_storage()

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse
import asyncio
import anyio
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Any
import time
import traceback
import json
import tempfile
from saved_results import save_results, delete_results, StorageConflict
import subprocess
import os
import sys
from pathlib import Path
import copy
import errno
import logging
from contextlib import asynccontextmanager
from importlib.metadata import version

# Subprocess entry point for PyInstaller executable
if len(sys.argv) == 2 and sys.argv[1].endswith("sim.py"):
    import ecell4
    import ecell4_base
    import ecell4.prelude
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        code = f.read()
    exec(code, {"__name__": "__main__", "__file__": sys.argv[1]})
    sys.exit(0)

# Explicitly import ecell4 to ensure PyInstaller bundles it
import ecell4
import ecell4_base
import ecell4.prelude

from parser import ECell4Parser
from validation import validate_request, UNITS
from checkpoints import (checkpoint_root, job_directory, create_job, lock_job, set_job_status, read_latest,
                         decode_checkpoint, validate_checkpoint, require_exact_environment, has_exact_state, portable_checkpoint,
                         CheckpointWriter, MAX_CHECKPOINT_BYTES, JOB_PATTERN)

@asynccontextmanager
async def lifespan(app):
    def keep_access_record(record):
        # Uvicorn supplies (client, method, request target, HTTP version, status).
        match record.args:
            case (_, "GET", str(path), _, 200) if record.levelno == logging.INFO:
                return path.partition("?")[0] != "/version"
        return True

    access_log = logging.getLogger("uvicorn.access")
    access_log.addFilter(keep_access_record)
    try:
        yield
    finally:
        access_log.removeFilter(keep_access_record)


# PyInstaller places this resource beside the entry point when unpacked.
build_stamp = Path(__file__).with_name("engine-built-at.txt")
ENGINE_BUILT_AT = build_stamp.read_text(encoding="ascii").strip() if getattr(sys, "frozen", False) else None

app = FastAPI(title="E-Cell4 Simulator", lifespan=lifespan)
active_checkpoint_jobs = set()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SimulationRequest(BaseModel):
    species: list[dict[str, Any]]
    reactions: list[dict[str, Any]]
    initial_conditions: list[dict[str, Any]]
    structures: list[dict[str, Any]] = []
    structure_sites: list[dict[str, Any]] = []
    observers: list[dict[str, Any]] = []
    simulation: dict[str, Any]
    units: dict[str, str] = UNITS
    initial_state: dict[str, Any] | None = None
    checkpoint_project: dict[str, Any] | None = None


class SimulationResponse(BaseModel):
    execution: dict[str, Any] | None = None
    species_names: list[str]
    timeseries: list[list[list[float]]]
    positions_history: list[dict[str, list[list[float]]]] | None = None
    history_times: list[float] | None = None
    solver: str
    duration: float
    start_time: float = 0
    end_time: float
    repeat_count: int
    elapsed_seconds: float
    world_size: float | None = None
    edge_lengths: list[float] | None = None
    geometry_center: list[float] | None = None
    site_occupancy: list[dict[str, Any]] = []
    structures: list[dict[str, Any]] | None = None
    units: dict[str, str] = UNITS
    model: dict[str, Any] = {}
    voxel_radius: float | None = None
    positions_run: int = 1
    rng_frames: list[list[dict[str, Any]]] | None = None
    rng_state_restored: bool = False
    rng_capture_seconds: float = 0
    checkpoint: dict[str, Any] | None = None
    resumed_from_checkpoint: str | None = None
    saved_data: dict[str, Any] | None = None


def validated_parser(request):
    try:
        config = request.model_dump()
        validate_request(config)
        return ECell4Parser(config)
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@asynccontextmanager
async def simulation_directory():
    temporary = tempfile.TemporaryDirectory()
    try:
        yield temporary.name
    finally:
        # Windows can briefly retain handles to files the worker has just closed.
        with anyio.CancelScope(shield=True):
            for attempt in range(5):
                try:
                    await asyncio.to_thread(temporary.cleanup)
                    break
                except OSError as error:
                    if getattr(error, "winerror", None) in (5, 32, 145) and attempt < 4:
                        await asyncio.sleep(0.05 * (attempt + 1))
                        continue
                    logging.getLogger(__name__).warning("Cannot remove temporary simulation directory %s: %s", temporary.name, error)
                    break


async def simulation_events(parser, connection, resume_checkpoint=None, reserved_job=None, live_results=False):
    started = time.monotonic()
    process = None
    checkpoint_directory = None
    new_job_lock = None
    outcome = "interrupted"
    prior_elapsed = resume_checkpoint["elapsed_seconds"] if resume_checkpoint else 0
    initial_fraction = 0.0
    if resume_checkpoint:
        initial_fraction = (resume_checkpoint["run_index"] + (resume_checkpoint["frame"]["source_time"] - parser.simulation["startTime"]) / parser.simulation["duration"]) / parser.simulation["repeatCount"]
    try:
        if parser.simulation["checkpointsEnabled"]:
            if reserved_job:
                checkpoint_directory, writer_lock = reserved_job
                set_job_status(checkpoint_directory, "running")
            else:
                checkpoint_directory = create_job()
                new_job_lock = writer_lock = lock_job(checkpoint_directory)
            active_checkpoint_jobs.add(checkpoint_directory.name)
        async with simulation_directory() as tmpdir:
            output = os.path.join(tmpdir, "out.json")
            progress = os.path.join(tmpdir, "progress.json")
            live_file = Path(tmpdir) / "live.json" if live_results else None
            last_live_write = None
            script = os.path.join(tmpdir, "sim.py")
            code = await asyncio.to_thread(parser.generatePython, json_output_file=output, progress_file=progress,
                                           checkpoint_directory=checkpoint_directory, resume_checkpoint=resume_checkpoint, live_file=live_file)
            with open(script, "w", encoding="utf-8") as file:
                file.write(code)
            # Files prevent pipe deadlocks and let the HTTP event loop serve health/cancellation.
            with open(os.path.join(tmpdir, "stdout.log"), "w+b") as stdout, open(os.path.join(tmpdir, "stderr.log"), "w+b") as stderr:
                options = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
                if checkpoint_directory and os.name != "nt":
                    options["pass_fds"] = (writer_lock.fileno(),)
                process = subprocess.Popen([sys.executable, script], cwd=tmpdir, stdout=stdout, stderr=stderr, **options)
                job = None
                if os.name == "nt":
                    import win32job
                    job = win32job.CreateJobObject(None, "")
                    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
                    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
                    win32job.AssignProcessToJobObject(job, int(process._handle))
                state = {"fraction": 0, "stage": "initializing", "run": 1,
                         "repeat_count": parser.simulation["repeatCount"], "simulated_time": 0,
                         "duration": parser.simulation["duration"],
                         "start_time": parser.simulation["startTime"],
                         "current_time": parser.simulation["startTime"],
                         "end_time": parser.simulation["startTime"] + parser.simulation["duration"]}
                if checkpoint_directory:
                    state["checkpoint"] = {"job_id": checkpoint_directory.name, "directory": str(checkpoint_directory), "saved": False}
                if resume_checkpoint:
                    current = resume_checkpoint["frame"]["source_time"]
                    state["checkpoint"].update(saved=True, sequence=resume_checkpoint["sequence"],
                                               simulation_time=current, run=resume_checkpoint["run_index"] + 1)
                    state.update(fraction=initial_fraction, run=resume_checkpoint["run_index"] + 1,
                                 current_time=current, simulated_time=current - parser.simulation["startTime"])
                try:
                    while process.poll() is None:
                        if await connection.is_disconnected():
                            outcome = "cancelled"
                            return
                        try:
                            with open(progress, encoding="utf-8") as file:
                                state = json.load(file)
                        except (OSError, ValueError):
                            pass
                        elapsed = time.monotonic() - started
                        fraction = state["fraction"]
                        event = {"type": "progress", **state, "elapsed_seconds": prior_elapsed + elapsed,
                                 "remaining_seconds": elapsed * (1 - fraction) / (fraction - initial_fraction) if initial_fraction < fraction < 1 else None}
                        if live_file is not None:
                            try:
                                modified = live_file.stat().st_mtime_ns
                                if modified != last_live_write:
                                    sample = json.loads(live_file.read_bytes())
                                    if sample["run"] == state["run"]:
                                        event["live_sample"] = sample
                                        last_live_write = modified
                            except (OSError, ValueError):
                                pass
                        yield event
                        await asyncio.sleep(0.25)
                    if process.returncode:
                        stderr.seek(max(0, stderr.seek(0, 2) - 8000))
                        stdout.seek(max(0, stdout.seek(0, 2) - 2000))
                        raise RuntimeError("Simulation failed: " + stderr.read().decode("utf-8", errors="replace") + stdout.read().decode("utf-8", errors="replace"))
                    with open(output, encoding="utf-8") as file:
                        result = json.load(file)
                    result["elapsed_seconds"] = round(prior_elapsed + time.monotonic() - started, 3)
                    outcome = "completed"
                finally:
                    # Disconnect cancels the response task; cleanup must finish outside that scope.
                    with anyio.CancelScope(shield=True):
                        if job is not None:
                            job.Close()  # Kill the complete owned Windows process tree.
                        if process.poll() is None:
                            if os.name != "nt":
                                process.terminate()
                            try:
                                await asyncio.to_thread(process.wait, 5)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                await asyncio.to_thread(process.wait)
    except asyncio.CancelledError:
        outcome = "cancelled"
        raise
    except Exception as error:
        outcome = "failed"
        traceback.print_exc()
        yield {"type": "error", "detail": str(error), "checkpoint_id": checkpoint_directory.name if checkpoint_directory else None}
    finally:
        if checkpoint_directory:
            active_checkpoint_jobs.discard(checkpoint_directory.name)
            try:
                set_job_status(checkpoint_directory, outcome)
            except OSError:
                traceback.print_exc()  # Never remove valid snapshots when status cannot be updated.
            finally:
                if new_job_lock:
                    new_job_lock.close()

    if outcome == "completed":
        try:
            # Resume's dependency owns its lock until the response ends; release
            # it after the worker finishes, before taking the storage snapshot.
            if reserved_job:
                reserved_job[1].close()
            result["saved_data"] = await asyncio.to_thread(save_results, result, parser.raw, checkpoint_directory)
        except (OSError, ValueError) as error:
            result["saved_data"] = {"error": f"The simulation completed, but its files could not be saved: {error}"}
        yield {"type": "result", "result": result}


@app.delete("/saved_results/{run_id}")
async def remove_saved_results(run_id: str, connection: Request):
    try:
        return await asyncio.to_thread(delete_results, run_id, connection.headers.get("X-Ecell-Storage-Token"))
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PermissionError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error
    except StorageConflict as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=500, detail=f"Could not remove all saved files: {error}") from error


@app.post("/simulate", response_model=SimulationResponse)
async def simulate(request: SimulationRequest, connection: Request):
    parser = validated_parser(request)
    async for event in simulation_events(parser, connection):
        if event["type"] == "result":
            return event["result"]
        if event["type"] == "error":
            raise HTTPException(status_code=500, detail=event["detail"])
    raise HTTPException(status_code=499, detail="Simulation cancelled")


@app.post("/simulate_stream")
async def simulate_stream(request: SimulationRequest, connection: Request, live_results: bool = False):
    parser = validated_parser(request)
    async def stream():
        async for event in simulation_events(parser, connection, live_results=live_results):
            yield json.dumps(event, allow_nan=False) + "\n"
    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def engine_version():
    gpu = "metal" if sys.platform == "darwin" else "cuda"
    library = {"darwin": "liblsym_resident.dylib", "win32": "lsym_resident.dll"}.get(sys.platform, "liblsym_resident.so")
    available = Path(os.environ.get("LSYM_RESIDENT_LIBRARY", Path(__file__).with_name(library))).is_file()
    return {
        "release": "20261214-cuda-diffusion",
        "spatiocyte_executors": ["auto", "cpu", "threads", gpu, "native"] if available else ["native"],
        "built_at": ENGINE_BUILT_AT,
        "capabilities": ["progress-stream", "initial-frame", "units-v1", "frame-time-continuation", "resident-frame-v1", "rng-state-v1", "checkpoints-v1", "exact-checkpoints-v1", "cuda-checkpoints-v1", "live-results-v1", "spatial-regions-v1", "world-sampling-v1", "structure-sites-v1", "curved-filament-v1", "filament-path-v1", "saved-results-v1"],
        "ecell4": version("ecell4"),
        "ecell4_base": version("ecell4_base"),
        "h5py": version("h5py"),
        "native_revision": getattr(ecell4_base, "__lsym_reproducibility__", None),
        "native_checkpoint": getattr(ecell4_base, "__lsym_checkpoint__", None),
    }


@app.get("/checkpoints")
def list_checkpoints():
    root = checkpoint_root()
    rows = []
    resumed_from = {}
    for directory in root.iterdir() if root.exists() else []:
        if not directory.is_dir() or directory.is_symlink() or not JOB_PATTERN.fullmatch(directory.name):
            continue
        try:
            try:
                summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
                if summary.get("job_id") != directory.name:
                    raise ValueError("Invalid summary")
            except (OSError, ValueError):
                document, path, _ = read_latest(directory)
                payload = document["payload"]
                summary = {"job_id": directory.name, "saved": True, "saved_at": payload["created_at"],
                           "sequence": int(path.stem.split("-")[1]), "simulation_time": payload["frame"]["source_time"], "run": payload["run_index"] + 1,
                           "complete": payload["complete"], "solver": payload["request"]["simulation"]["solver"],
                           "size_bytes": path.stat().st_size + sum(
                               b["bytes"] for b in document.get("cuda_history", {}).get("blocks", [])),
                           "exact": has_exact_state(payload)}
            try:
                metadata = json.loads((directory / "job.json").read_text(encoding="utf-8"))
                status = metadata.get("status", "interrupted")
                if status != "imported" and isinstance(metadata.get("parent"), str):
                    resumed_from[directory.name] = metadata["parent"]
            except (OSError, ValueError):
                status = "interrupted"
            if directory.name in active_checkpoint_jobs:
                status = "running"
            elif status == "running":
                status = "interrupted"
            rows.append({**summary, "status": status})
        except (OSError, ValueError, TypeError, KeyError) as error:
            rows.append({"job_id": directory.name, "status": "unavailable", "error": str(error)})
    # Older engines created a child job on each resume. Only a successful
    # continuation supersedes the pending entries along that particular branch.
    finished_ancestors = set()
    for row in rows:
        if row.get("complete") and row["status"] == "completed":
            parent = resumed_from.get(row["job_id"])
            while parent and parent not in finished_ancestors:
                finished_ancestors.add(parent)
                parent = resumed_from.get(parent)
    rows = [row for row in rows if row["job_id"] not in finished_ancestors or row.get("complete")
            or row["status"] not in ("cancelled", "interrupted", "failed", "imported")]
    rows.sort(key=lambda row: row.get("saved_at", ""), reverse=True)
    return {"directory": str(root), "checkpoints": rows}


def load_checkpoint(job_id):
    try:
        directory = job_directory(job_id)
        if not directory.is_dir():
            raise HTTPException(status_code=404, detail="Checkpoint not found on this engine")
        document, path, errors = read_latest(directory, validate=True)
        return document, path, errors
    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/checkpoints/{job_id}")
def download_checkpoint(job_id: str):
    document, _, _ = load_checkpoint(job_id)
    try:
        document = portable_checkpoint(document)
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    return JSONResponse(document, headers={"Content-Disposition": f'attachment; filename="ecell4-checkpoint-{job_id}.json"'})


@app.post("/checkpoints/import")
async def import_checkpoint(connection: Request):
    contents = bytearray()
    async for chunk in connection.stream():
        contents.extend(chunk)
        if len(contents) > MAX_CHECKPOINT_BYTES:
            raise HTTPException(status_code=413, detail="Checkpoint exceeds the 256 MiB limit")
    try:
        payload = decode_checkpoint(json.loads(contents))
        await asyncio.to_thread(validate_checkpoint, payload)
        directory = create_job()
        with lock_job(directory):
            status = await asyncio.to_thread(CheckpointWriter(directory).save, payload)
            set_job_status(directory, "imported", imported_from=payload.get("job_id"))
        return status
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


class ResumeOptions(BaseModel):
    checkpoint_interval: float | None = None
    checkpoint_clock: str | None = None


async def reserve_checkpoint(job_id: str):
    try:
        directory = job_directory(job_id)
        handle = lock_job(directory)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail="Checkpoint not found on this engine") from error
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            raise HTTPException(status_code=409, detail="Stop the running simulation before resuming its checkpoint") from error
        raise
    with handle:
        yield directory, handle


@app.post("/checkpoints/{job_id}/resume_stream")
async def resume_checkpoint(job_id: str, options: ResumeOptions, connection: Request,
                            reserved_job=Depends(reserve_checkpoint), live_results: bool = False):
    document, path, errors = await asyncio.to_thread(load_checkpoint, job_id)
    payload = {**document["payload"], "job_id": job_id, "sequence": int(path.stem.split("-")[1])}
    try:
        await asyncio.to_thread(require_exact_environment, payload)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    config = copy.deepcopy(payload["request"])
    if config["simulation"].get("solver") == "spatiocyte":
        config["simulation"]["voxel_radius"] = payload["frame"]["voxel_radius"]
    config["simulation"].update(options.model_dump(exclude_none=True))
    parser = validated_parser(SimulationRequest(**config))
    parser.checkpoint_digest = document["sha256"]
    async def stream():
        if errors:
            yield json.dumps({"type": "checkpoint_warning", "detail": "The latest file was invalid; using the previous valid checkpoint."}) + "\n"
        async for event in simulation_events(parser, connection, resume_checkpoint=payload, reserved_job=reserved_job, live_results=live_results):
            yield json.dumps(event, allow_nan=False) + "\n"
    return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

class ScriptResponse(BaseModel):
    code: str

@app.post("/generate_script", response_model=ScriptResponse)
def generate_script(request: SimulationRequest):
    try:
        parser = validated_parser(request)
        code = parser.generatePython()
        return {"code": code}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    from engine_startup import run_server
    sys.exit(run_server(app))
