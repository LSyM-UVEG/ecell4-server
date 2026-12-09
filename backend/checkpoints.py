"""Durable exact continuation snapshots. No pickle or imported native files.

Version 2 preserves native pending events, storage order and continuation phase.
Only completed atomic writes are considered recoverable; two generations survive.
The runtime portion is also embedded in exported standalone Python scripts.
"""
import copy
import getpass
from functools import lru_cache
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import uuid
import unicodedata

CHECKPOINT_FORMAT = "ecell4-recovery-checkpoint-v2"
LEGACY_CHECKPOINT_FORMAT = "ecell4-recovery-checkpoint-v1"
MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024
JOB_PATTERN = re.compile(
    r"^(?:[0-9a-f]{32}|[A-Za-z0-9][A-Za-z0-9_-]{0,39}_"
    r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_[0-9a-f]{8})$")
FILE_PATTERN = re.compile(r"^checkpoint-(\d{12})\.json$")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


@lru_cache(maxsize=1)
def native_environment():
    """Fingerprint once per process; an exact snapshot requires this runtime."""
    import ecell4_base
    import importlib.metadata
    import platform
    import sys
    def digest(path):
        with Path(path).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    return {"native_format": getattr(ecell4_base, "__lsym_checkpoint__", None),
            "native_version": importlib.metadata.version("ecell4_base"),
            "native_sha256": digest(ecell4_base.__file__),
            "engine_sha256": digest(sys.executable) if getattr(sys, "frozen", False) else None,
            "platform": sys.platform, "machine": platform.machine().lower(),
            "python": platform.python_version()}


def require_exact_environment(payload):
    if not payload.get("native_state"):
        raise ValueError("This legacy checkpoint does not contain native events and cannot be resumed exactly. Export it or recover it with the previous engine.")
    if payload.get("environment") != native_environment():
        raise ValueError("Exact recovery requires the same engine build, native library, Python version and platform that saved this checkpoint.")


def checkpoint_root():
    override = os.environ.get("ECELL_CHECKPOINT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) if os.name == "nt" else Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    return base / "ECell4" / "checkpoints"


def job_directory(job_id, root=None):
    if not isinstance(job_id, str) or not JOB_PATTERN.fullmatch(job_id):
        raise ValueError("Invalid checkpoint identifier")
    root = Path(root) if root is not None else checkpoint_root()
    target = root / job_id
    if target.is_symlink() or target.resolve().parent != root.resolve():
        raise ValueError("Invalid checkpoint directory")
    return target


def atomic_write(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name != "nt":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def create_job(root=None, parent=None):
    # Use the engine account and its local wall clock, not the model's time.
    started = datetime.now().astimezone()
    try:
        user = getpass.getuser()
    except (OSError, KeyError, ImportError):
        user = "user"
    ascii_user = unicodedata.normalize("NFKD", user).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_user).strip("_-")[:40].rstrip("_-") or "user"
    prefix = f"{slug}_{started:%Y-%m-%d_%H-%M-%S}"
    for _ in range(10):
        directory = job_directory(f"{prefix}_{uuid.uuid4().hex[:8]}", root)
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        set_job_status(directory, "running", parent=parent,
                       created_by=user, started_at=started.isoformat(timespec="seconds"))
        return directory
    raise FileExistsError("Could not allocate a unique checkpoint directory")


def lock_job(directory):
    """Keep this handle open while reading the resume point and writing its successors."""
    handle = (Path(directory) / "writer.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        handle.close()
        raise
    return handle


def set_job_status(directory, status, **details):
    path = Path(directory) / "job.json"
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            previous = {}
    except (OSError, ValueError):
        previous = {}
    for key in ("created_by", "started_at"):
        if key in previous:
            details.setdefault(key, previous[key])
    if "parent" not in details:
        if previous.get("status") == "imported" or "imported_from" in previous:
            details.setdefault("imported_from", previous.get("imported_from") or previous.get("parent"))
        else:
            details["parent"] = previous.get("parent")
    atomic_write(path, encoded({"status": status,
        "updated_at": datetime.now(timezone.utc).isoformat(), **details}))


def generations(directory):
    return sorted((p for p in Path(directory).glob("checkpoint-*.json")
                   if FILE_PATTERN.fullmatch(p.name) and not p.is_symlink()), reverse=True)


def decode_checkpoint(document):
    if not isinstance(document, dict) or document.get("format") not in (CHECKPOINT_FORMAT, LEGACY_CHECKPOINT_FORMAT):
        raise ValueError("Unsupported checkpoint format")
    payload = document.get("payload")
    raw = encoded(payload)
    if len(raw) > MAX_CHECKPOINT_BYTES or hashlib.sha256(raw).hexdigest() != document.get("sha256"):
        raise ValueError("Checkpoint is incomplete or its checksum does not match")
    return payload


def read_latest(directory, validate=False):
    errors = []
    for path in generations(directory):
        try:
            if path.stat().st_size > MAX_CHECKPOINT_BYTES:
                raise ValueError("Checkpoint exceeds the 256 MiB limit")
            document = json.loads(path.read_text(encoding="utf-8"))
            payload = decode_checkpoint(document)
            if validate:
                validate_checkpoint(payload)
            return document, path, errors
        except (OSError, ValueError, TypeError, KeyError) as error:
            errors.append(f"{path.name}: {error}")
    raise ValueError("No valid checkpoint is available" + (": " + "; ".join(errors) if errors else ""))


class CheckpointWriter:
    def __init__(self, directory):
        self.directory = Path(directory)
        previous = generations(directory)
        self.sequence = int(FILE_PATTERN.fullmatch(previous[0].name)[1]) if previous else 0
        self.status = {"job_id": self.directory.name, "directory": str(self.directory), "saved": False}

    def save(self, payload):
        sequence = self.sequence + 1
        payload = {**payload, "job_id": self.directory.name, "sequence": sequence,
                   "created_at": datetime.now(timezone.utc).isoformat()}
        raw = encoded(payload)
        format_name = CHECKPOINT_FORMAT if payload.get("native_state") else LEGACY_CHECKPOINT_FORMAT
        document = encoded({"format": format_name, "sha256": hashlib.sha256(raw).hexdigest(), "payload": payload})
        if len(document) > MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint exceeds the 256 MiB limit; previous checkpoints are retained")
        path = self.directory / f"checkpoint-{sequence:012d}.json"
        atomic_write(path, document)
        self.sequence = sequence
        self.set_saved_status(payload, len(document))
        try:
            atomic_write(self.directory / "summary.json", encoded(self.status))
        except OSError:
            pass  # The committed checkpoint can still be found without its cache.
        # Retain the previous checksum-valid generation, even if a newer old file
        # was damaged. A failed cleanup never invalidates the new commit.
        previous_valid = None
        old_files = [old for old in generations(self.directory) if old != path]
        for old in old_files:
            try:
                if old.stat().st_size <= MAX_CHECKPOINT_BYTES:
                    decode_checkpoint(json.loads(old.read_text(encoding="utf-8")))
                    previous_valid = old
                    break
            except (OSError, ValueError, TypeError, KeyError):
                pass
        for old in old_files:
            if old == previous_valid:
                continue
            try:
                old.unlink()
            except OSError:
                pass
        return self.status

    def set_saved_status(self, payload, size):
        config = payload["request"]["simulation"]
        self.status.pop("error", None)
        self.status.update(saved=True, sequence=payload["sequence"], saved_at=payload["created_at"],
                           simulation_time=payload["frame"]["source_time"], run=payload["run_index"] + 1,
                           complete=payload["complete"], size_bytes=size, exact=bool(payload.get("native_state")),
                           solver=config["solver"], repeat_count=int(float(config.get("repeat_count", config.get("repeatCount", 1)))))


def _integer(value, label, maximum):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"Invalid checkpoint {label}")
    return value


def _finite(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError(f"Invalid checkpoint {label}")
    return value


def same_time(a, b):
    return math.isclose(a, b, rel_tol=1e-14, abs_tol=0.0)


def next_checkpoint_time(origin, current, interval):
    index = math.floor((current - origin) / interval) + 1
    target = origin + index * interval
    if target <= current:
        target = origin + (index + 1) * interval
    if target <= current:
        raise ValueError("Checkpoint interval is below the available time precision")
    return target


def snapshot_schedule(cfg):
    """Frame count, progress stride and progress steps; no time-grid allocation."""
    duration = float(cfg.get("duration", 10))
    interval = cfg.get("snapshot_interval")
    if interval is None:
        frames = int(float(cfg.get("num_snapshots", cfg.get("numSnapshots", 20))))
    else:
        ratio = duration / float(interval)
        nearest = round(ratio)
        frames = max(1, nearest if math.isclose(ratio, nearest, rel_tol=1e-12) else math.ceil(ratio))
    spatial = cfg.get("solver") == "spatiocyte"
    stride = max(1, math.ceil(100 / frames)) if spatial else 1
    return frames, stride, frames * stride if spatial else 100


def sampling_time(cfg, step, origin=0.0):
    """Exact requested frame intervals, with a possibly shorter final interval."""
    frames, stride, steps = snapshot_schedule(cfg)
    duration = float(cfg.get("duration", 10))
    if cfg.get("snapshot_interval") is None or cfg.get("solver") != "spatiocyte":
        return origin + duration * step / steps
    if step >= steps:
        return origin + duration
    interval = float(cfg["snapshot_interval"])
    frame, offset = divmod(step, stride)
    start = min(frame * interval, duration)
    end = min((frame + 1) * interval, duration)
    return origin + start + (end - start) * offset / stride


def sampling_source():
    import inspect
    return "import math\n" + inspect.getsource(snapshot_schedule) + "\n" + inspect.getsource(sampling_time)


def validate_checkpoint(payload):
    """Validate imported JSON before constructing any native state."""
    from validation import validate_request
    request = payload["request"]
    validate_request(request)
    cfg = request["simulation"]
    if not cfg.get("checkpoints_enabled"):
        raise ValueError("Checkpoint configuration is missing")
    repeats = int(float(cfg.get("repeat_count", cfg.get("repeatCount", 1))))
    snapshots, stride, steps = snapshot_schedule(cfg)
    spatial = cfg["solver"] == "spatiocyte"
    run = _integer(payload["run_index"], "run", repeats - 1)
    step = _integer(payload["step_index"], "step", steps)
    if payload["steps"] != steps or type(payload["complete"]) is not bool or payload["complete"] != (run == repeats - 1 and step == steps):
        raise ValueError("Inconsistent checkpoint progress")
    source = float((request.get("initial_state") or {}).get("source_time", 0))
    duration = float(cfg["duration"])
    frame = payload["frame"]
    current = _finite(frame["source_time"], "time")
    native = payload.get("native_state")
    if native is not None:
        if (not isinstance(native, dict) or native.get("format") != "ecell4-native-exact-v1"
                or native.get("solver") != cfg["solver"] or native.get("time") != current
                or type(payload.get("resume_dirty")) is not bool):
            raise ValueError("Invalid native continuation state")
        environment = payload.get("environment")
        if not isinstance(environment, dict) or environment.get("native_format") != native["format"]:
            raise ValueError("Missing exact checkpoint runtime fingerprint")
        for key in ("native_sha256", "engine_sha256"):
            value = environment.get(key)
            if key == "engine_sha256" and value is None:
                continue
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError("Invalid exact checkpoint runtime fingerprint")
    lower, upper = sampling_time(cfg, step, source), sampling_time(cfg, min(step + 1, steps), source)
    if current < lower and not same_time(current, lower) or current > upper and not same_time(current, upper):
        raise ValueError("Checkpoint time does not match its saved progress")
    restored_request = copy.deepcopy(request)
    restored_request["simulation"]["repeat_count"] = 1
    restored_request["initial_state"] = frame
    validate_request(restored_request)
    if cfg["solver"] != "ode" and (not frame.get("random_state") or frame.get("restore_random_state") is not True):
        raise ValueError("A stochastic checkpoint must contain the random state")
    names = [re.sub(r"[^a-zA-Z0-9_]", "_", s.get("name") or s["id"]) for s in request["species"]]
    def rows(data):
        if not isinstance(data, list):
            raise ValueError("Invalid checkpoint observations")
        previous = -math.inf
        for row in data:
            if not isinstance(row, list) or len(row) != len(names) + 1:
                raise ValueError("Invalid checkpoint observation columns")
            for value in row:
                _finite(value, "observation")
            if row[0] < previous or not source <= row[0] <= source + duration:
                raise ValueError("Invalid checkpoint observation time")
            previous = row[0]
    completed = payload["completed_results"]
    if not isinstance(completed, list) or len(completed) != run:
        raise ValueError("Checkpoint is missing completed repeats")
    for data in completed:
        rows(data)
    observer = payload["number_observer"]
    rows(observer["data"])
    if observer["data"] and observer["data"][-1][0] > current:
        raise ValueError("Checkpoint observations extend past the saved world")
    expected_dt = float((request.get("observers") or [{"interval": duration / 1000}])[0]["interval"])
    if observer["dt"] != expected_dt or observer["origin"] != source:
        # A not-yet-fired observer still has its native zero origin.
        if observer["dt"] != expected_dt or observer["count"] != 0 or observer["origin"] != 0:
            raise ValueError("Checkpoint observer interval/origin has changed")
    _integer(observer["count"], "observer count", 2**63 - 1)
    _integer(observer["num_steps"], "observer steps", 2**63 - 1)
    if observer["num_steps"] != len(observer["data"]) or observer["count"] > math.ceil(duration / expected_dt) + 2:
        raise ValueError("Invalid checkpoint observer cursor")
    next_observation = observer["origin"] + observer["count"] * expected_dt
    if observer["count"] and next_observation < current and not same_time(next_observation, current):
        raise ValueError("Checkpoint observer would replay past samples")
    _finite(payload["elapsed_seconds"], "elapsed time")
    history, times = payload["positions_history"], payload["history_times"]
    if not isinstance(history, list) or not isinstance(times, list) or len(history) != len(times):
        raise ValueError("Invalid checkpoint spatial history")
    expected_frames = (step // stride + 1) if run == 0 else snapshots + 1
    if spatial and len(history) != expected_frames or not spatial and history:
        raise ValueError("Checkpoint spatial history does not match its progress")
    for i, points in enumerate(history):
        if set(points) != set(names) or not same_time(times[i], sampling_time(cfg, i * stride, source)):
            raise ValueError("Invalid checkpoint spatial sample")
        for values in points.values():
            if not isinstance(values, list):
                raise ValueError("Invalid checkpoint positions")
            for point in values:
                if not isinstance(point, list) or len(point) != 3:
                    raise ValueError("Invalid checkpoint position")
                for value in point:
                    _finite(value, "position")
    rng_frames = payload["rng_frames"]
    if not isinstance(rng_frames, list):
        raise ValueError("Invalid checkpoint random-state history")
    if cfg.get("save_random_state"):
        from rng_state import validate_rng_state
        expected_runs = 1 if spatial else run + 1
        if len(rng_frames) != expected_runs:
            raise ValueError("Checkpoint random history has missing repeats")
        for j, frames in enumerate(rng_frames):
            expected = expected_frames if spatial else (steps + 1 if j < run else step + 1)
            if not isinstance(frames, list) or len(frames) != expected:
                raise ValueError("Checkpoint random history has missing frames")
            for i, saved in enumerate(frames):
                expected_time = sampling_time(cfg, i * stride if spatial else i, source)
                if not same_time(saved["time"], expected_time) or len(saved["counts"]) != len(names):
                    raise ValueError("Invalid checkpoint random sample")
                for count in saved["counts"]:
                    _integer(count, "molecule count", 2**31 - 1)
                validate_rng_state(saved["state"])
    elif rng_frames:
        raise ValueError("Unexpected checkpoint random history")
    return payload


def capture_number_observer(observer):
    return {"data": observer.data(), "dt": observer.dt(), "origin": observer.t0(),
            "count": observer.count(), "num_steps": observer.num_steps()}


def restore_number_observer(state, names):
    from ecell4_base.core import NumberLogger, FixedIntervalNumberObserver, Species
    # Construct only these two known native types from validated primitive fields.
    # No pickle stream, class name or executable expression is deserialized.
    logger = NumberLogger.__new__(NumberLogger)
    logger.__setstate__(([Species(name) for name in names], state["data"], False))
    observer = FixedIntervalNumberObserver.__new__(FixedIntervalNumberObserver)
    observer.__setstate__((logger, state["num_steps"], state["dt"], state["origin"], state["count"]))
    return observer


def run_checkpointed(request, initialize_run, restore_run, rng_store, directory, resume, progress_file, live_view=None):
    import ecell4_base as native
    from ecell4_base.core import Species
    import numpy as np
    cfg = request["simulation"]
    environment = native_environment()
    if environment["native_format"] != "ecell4-native-exact-v1":
        raise ValueError("Update the native engine to use exact checkpoints")
    if resume:
        require_exact_environment(resume)
    spatial = cfg["solver"] == "spatiocyte"
    stochastic = cfg["solver"] != "ode"
    save_rng = cfg.get("save_random_state", False)
    duration = float(cfg["duration"])
    origin = float((request.get("initial_state") or {}).get("source_time", 0))
    repeats = int(float(cfg.get("repeat_count", cfg.get("repeatCount", 1))))
    snapshots, stride, steps = snapshot_schedule(cfg)
    interval = float(cfg["checkpoint_interval"])
    clock = cfg.get("checkpoint_clock", "wall")
    names = [re.sub(r"[^a-zA-Z0-9_]", "_", s.get("name") or s["id"]) for s in request["species"]]
    if directory is None:  # Standalone exported script, with no HTTP server to own its lock.
        directory = create_job()
        with lock_job(directory):
            return run_checkpointed(request, initialize_run, restore_run, rng_store, directory, resume, progress_file, live_view)
    directory = Path(directory)
    writer = CheckpointWriter(directory)
    continuing_in_place = resume is not None and resume.get("job_id") == directory.name and writer.sequence > 0
    if continuing_in_place:
        checkpoint_path = directory / f"checkpoint-{resume['sequence']:012d}.json"
        writer.set_saved_status(resume, checkpoint_path.stat().st_size)
    print(f"Recovery checkpoints: {directory}", flush=True)
    started = time.monotonic()
    previous_elapsed = resume["elapsed_seconds"] if resume else 0.0
    completed = [np.array(rows) for rows in resume["completed_results"]] if resume else []
    positions = copy.deepcopy(resume["positions_history"]) if resume else []
    history_times = list(resume["history_times"]) if resume else []
    rng_frames = copy.deepcopy(resume["rng_frames"]) if resume else []
    checkpoint_seconds = 0.0
    next_wall = time.monotonic() + interval
    next_simulated = origin + interval

    def report(run, current, stage="simulating"):
        if not progress_file:
            return
        fraction = min(1.0, (run + (current - origin) / duration) / repeats)
        status = {"fraction": fraction, "run": run + 1, "repeat_count": repeats,
                  "simulated_time": current - origin, "duration": duration, "stage": stage,
                  "start_time": origin, "end_time": origin + duration, "current_time": current,
                  "checkpoint": writer.status}
        try:
            atomic_write(progress_file, encoded(status))
        except PermissionError:
            pass

    for run_i in range(resume["run_index"] if resume else 0, repeats):
        continuing = resume is not None and run_i == resume["run_index"]
        report(run_i, resume["frame"]["source_time"] if continuing else origin, "initializing")
        if continuing:
            world, sim, observers, number_observer = restore_run(run_i)
            if spatial:
                native.restore_checkpoint(sim, resume["native_state"], names)
            else:
                native.restore_checkpoint(sim, resume["native_state"])
            if stochastic:
                # Constructors rebuild native references. Restore RNG last so
                # their temporary draws cannot affect the continued trajectory.
                rng_store.restore(world.rng(), resume["frame"]["random_state"])
            replacement = restore_number_observer(resume["number_observer"], names)
            observers[observers.index(number_observer)] = replacement
            number_observer = replacement
            first_step = resume["step_index"]
        else:
            world, sim, observers, number_observer = initialize_run(run_i)
            first_step = 0

        def capture_positions():
            return {name: [list(p[1].position()) for p in world.list_particles(Species(name))] for name in names}

        def capture_rng_frame():
            return {"time": float(sim.t()), "counts": [world.num_molecules(Species(name)) for name in names],
                    "state": rng_store.capture(world.rng())}

        if not continuing:
            if spatial and run_i == 0:
                positions.append(capture_positions())
                history_times.append(float(sim.t()))
            if save_rng and (not spatial or run_i == 0):
                rng_frames.append([capture_rng_frame()])
        if live_view:
            live_view.publish(run_i, sim.t(), world, positions, history_times)
        next_simulated = next_checkpoint_time(origin, float(sim.t()), interval) if clock == "simulation" else math.inf

        def save(step_index, force=False, resume_dirty=True):
            nonlocal next_wall, next_simulated, checkpoint_seconds
            due = time.monotonic() >= next_wall if clock == "wall" else float(sim.t()) >= next_simulated
            if not force and not due:
                return
            before = time.monotonic()
            try:
                source_ic = (request.get("initial_state") or {}).get("initial_conditions", request.get("initial_conditions", []))
                frame = {"units": request.get("units", {"length": "um", "time": "s", "substance": "molecule"}),
                         "solver": cfg["solver"], "species": request["species"], "structures": request.get("structures", []),
                         "structure_sites": request.get("structure_sites", []),
                         "initial_conditions": source_ic,
                         "edge_lengths": cfg.get("edge_lengths", cfg.get("edgeLengths", [float(cfg.get("volume", 1))**(1/3)] * 3)),
                         "center_on_lattice": cfg.get("center_on_lattice", False),
                         "source_time": float(sim.t()), "source_run": run_i + 1,
                         "counts": {s["id"]: world.get_value(Species(name)) if not stochastic else world.num_molecules(Species(name))
                                    for s, name in zip(request["species"], names)}}
                if spatial:
                    points = capture_positions()
                    frame.update(positions={s["id"]: points[name] for s, name in zip(request["species"], names)},
                                 voxel_radius=float(world.voxel_radius()))
                if stochastic:
                    frame.update(random_state=rng_store.capture(world.rng()), restore_random_state=True)
                writer.save({"request": request, "frame": frame, "run_index": run_i, "step_index": step_index,
                             "native_state": native.capture_checkpoint(sim), "environment": environment,
                             "resume_dirty": resume_dirty,
                             "steps": steps, "complete": run_i == repeats - 1 and step_index == steps,
                             "completed_results": [rows.tolist() for rows in completed],
                             "number_observer": capture_number_observer(number_observer),
                             "positions_history": positions, "history_times": history_times, "rng_frames": rng_frames,
                             "elapsed_seconds": previous_elapsed + time.monotonic() - started})
            except (OSError, ValueError, RuntimeError) as error:
                writer.status = {**writer.status, "error": f"Checkpoint could not be saved: {error}"}
            checkpoint_seconds += time.monotonic() - before
            next_wall = time.monotonic() + interval
            next_simulated = next_checkpoint_time(origin, float(sim.t()), interval) if clock == "simulation" else math.inf

        first_dirty = resume["resume_dirty"] if continuing else True
        if not (continuing and continuing_in_place):
            save(first_step, force=True, resume_dirty=first_dirty)
        for step_i in range(first_step, steps):
            target = sampling_time(cfg, step_i + 1, origin)
            dirty = first_dirty if step_i == first_step else True
            while float(sim.t()) < target:
                before = float(sim.t())
                samples_before, steps_before = number_observer.num_steps(), sim.num_steps()
                limit = max(0.001, next_wall - time.monotonic()) if clock == "wall" else next_simulated
                deadline = native.CheckpointDeadlineObserver(limit, target, clock == "wall")
                # Checkpoint deadlines stop after an existing native step. Never
                # introduce an extra step(upto) boundary to reach a save time.
                sim.run(max(0.0, target - before), observers + [deadline], dirty)
                dirty = False  # A wall-clock pause must not reinitialize native events.
                if float(sim.t()) < target:
                    save(step_i, resume_dirty=False)
                    if live_view:
                        live_view.publish(run_i, sim.t(), world, positions, history_times)
                    report(run_i, float(sim.t()))
                if (float(sim.t()) <= before and target > before
                        and number_observer.num_steps() <= samples_before and sim.num_steps() <= steps_before):
                    raise RuntimeError("The simulator made no progress; the last checkpoint has been retained")
            if spatial and run_i == 0 and (step_i + 1) % stride == 0:
                positions.append(capture_positions())
                history_times.append(float(sim.t()))
            if save_rng and (not spatial or run_i == 0 and (step_i + 1) % stride == 0):
                rng_frames[-1].append(capture_rng_frame())
            save(step_i + 1, force=step_i + 1 == steps)
            if live_view:
                live_view.publish(run_i, sim.t(), world, positions, history_times)
            report(run_i, float(sim.t()))
        completed.append(np.array(number_observer.data()))
    report(repeats - 1, origin + duration, "finalizing")
    try:
        set_job_status(directory, "completed")
    except OSError:
        pass
    return world, sim, completed, positions, history_times, rng_frames, {**writer.status, "saving_seconds": checkpoint_seconds}


def script_source():
    return Path(__file__).with_suffix(".py").read_text(encoding="utf-8")
