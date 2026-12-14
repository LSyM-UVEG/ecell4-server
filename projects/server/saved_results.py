"""Per-run result files and explicitly authorized removal of their checkpoints."""
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import unicodedata

from checkpoints import checkpoint_root, job_directory, lock_job


class StorageConflict(ValueError):
    pass


def results_root():
    override = os.environ.get("ECELL_RESULTS_DIR")
    return Path(override).expanduser().resolve() if override else checkpoint_root().parent / "results"


def is_link(path):
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def run_directory(run_id):
    # Keep previously saved UUID directories accessible with their original tokens.
    if not isinstance(run_id, str) or not (
            re.fullmatch(r"[0-9a-f]{32}", run_id) or
            re.fullmatch(r"[\w-]{1,64}-[0-9]{4}(?:-[0-9]{2}){5}(?:-[0-9]{1,5})?", run_id)):
        raise ValueError("Invalid saved simulation identifier")
    root = results_root().resolve()
    path = root / run_id
    if path.exists() and is_link(path) or path.resolve().parent != root:
        raise ValueError("Invalid saved simulation directory")
    return path


def model_name(request):
    project = request.get("checkpoint_project")
    name = project.get("modelFileName") if isinstance(project, dict) else None
    if not isinstance(name, str) or not name.strip():
        return "ecell4_project"
    # A model may have come from either platform. Never accept path components.
    name = re.split(r"[/\\]", name)[-1]
    name = re.sub(r"\.(?:ec4|json)$", "", name, flags=re.IGNORECASE)
    name = unicodedata.normalize("NFC", name)
    name = re.sub(r"[^\w-]+", "-", name).strip("-_")[:64].rstrip("-_")
    return name or "ecell4_project"


def create_run_directory(request, created_at):
    base = f"{model_name(request)}-{created_at:%Y-%m-%d-%H-%M-%S}"
    results_root().mkdir(parents=True, exist_ok=True)
    for number in range(1, 10001):
        run_id = base if number == 1 else f"{base}-{number}"
        directory = run_directory(run_id)
        try:
            # Exclusive allocation also prevents collisions between concurrent runs.
            directory.mkdir()
        except FileExistsError:
            continue
        return run_id, directory
    raise FileExistsError("Too many saved simulations with the same model and timestamp")


def files_in(directory):
    entries = {}
    for path in sorted(directory.iterdir()):
        if is_link(path) or not path.is_file():
            raise StorageConflict("The saved directory contains an unexpected folder or link; no files were deleted.")
        if path.name != "writer.lock":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            entries[path.name] = {"name": path.name, "size_bytes": path.stat().st_size, "sha256": digest}
    return entries


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save_results(result, request, checkpoint_directory=None):
    created_at = datetime.now().astimezone()
    run_id, directory = create_run_directory(request, created_at)
    token = secrets.token_urlsafe(32)
    checkpoint = None
    warning = None
    try:
        write_json(directory / "results.json", result)
        write_json(directory / "request.json", request)
        if request.get("checkpoint_project"):
            write_json(directory / "project.ec4", request["checkpoint_project"])
        if checkpoint_directory:
            checkpoint_directory = job_directory(checkpoint_directory.name)
            try:
                with lock_job(checkpoint_directory):
                    status = json.loads((checkpoint_directory / "job.json").read_text(encoding="utf-8"))
                    if status.get("status") != "completed":
                        raise StorageConflict("Checkpoints are already being used by another execution.")
                    checkpoint = {"job_id": checkpoint_directory.name, "directory": str(checkpoint_directory),
                                  "files": files_in(checkpoint_directory)}
            except (OSError, ValueError) as error:
                warning = f"Results were saved, but checkpoints cannot be managed from this window: {error}"
        result_files = files_in(directory)
        manifest = {"run_id": run_id, "created_at": created_at.astimezone(timezone.utc).isoformat(),
                    "created_at_local": created_at.isoformat(),
                    "token_sha256": hashlib.sha256(token.encode()).hexdigest(), "checkpoint": checkpoint,
                    "files": result_files}
        write_json(directory / "manifest.json", manifest)
        groups = [{"directory": str(directory), "kind": "results", "files": list(files_in(directory).values())}]
        if checkpoint:
            groups.append({"directory": checkpoint["directory"], "kind": "checkpoints", "files": list(checkpoint["files"].values())})
        return {"run_id": run_id, "delete_token": token, "groups": groups,
                "total_bytes": sum(file["size_bytes"] for group in groups for file in group["files"]),
                "warning": warning}
    except BaseException:
        # This freshly allocated directory has not yet been exposed to clients.
        shutil.rmtree(directory)
        raise


def delete_results(run_id, token):
    directory = run_directory(run_id)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file() or is_link(manifest_path):
        raise FileNotFoundError("Saved simulation not found")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not token or not hmac.compare_digest(hashlib.sha256(token.encode()).hexdigest(), manifest["token_sha256"]):
        raise PermissionError("Invalid authorization for this saved simulation")
    local_files = files_in(directory)
    expected_files = manifest["files"]
    if any(name != "manifest.json" and (name not in expected_files or info != expected_files[name])
           for name, info in local_files.items()):
        raise StorageConflict("The saved result files changed after this simulation. No files were deleted.")
    checkpoint = manifest.get("checkpoint")
    if checkpoint:
        target = job_directory(checkpoint["job_id"])
        if target.exists():
            try:
                handle = lock_job(target)
            except OSError as error:
                raise StorageConflict("These checkpoints are in use. Stop that execution before deleting them.") from error
            try:
                current = files_in(target)
                expected = checkpoint["files"]
                if any(name not in expected or info != expected[name] for name, info in current.items()):
                    raise StorageConflict("These checkpoints changed after this simulation. No files were deleted.")
                for name in current:
                    (target / name).unlink()
            finally:
                handle.close()
            (target / "writer.lock").unlink(missing_ok=True)
            target.rmdir()
    for name in local_files:
        (directory / name).unlink()
    directory.rmdir()
    return {"deleted": True, "run_id": run_id}
