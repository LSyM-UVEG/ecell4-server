"""Application storage, independent of the current directory and OS temp folder."""
import json
import os
from pathlib import Path
import sys
import tempfile


def workspace_root():
    configured = os.environ.get("ECELL_WORKSPACE")
    if configured:
        root = Path(configured).expanduser()
        if not root.is_absolute():
            raise ValueError("ECELL_WORKSPACE must be an absolute directory")
        return root.resolve()
    anchor = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    for candidate in (anchor, *anchor.parents):
        if (candidate / "ecell-storage.json").is_file() or (
                (candidate / "package.json").is_file() and (
                    (candidate / "projects/server").is_dir() or (candidate / "backend").is_dir())):
            return candidate
    return anchor


def data_root():
    root = workspace_root()
    value = os.environ.get("ECELL_DATA_DIR")
    config = root / "ecell-storage.json"
    if not value and config.exists():
        value = json.loads(config.read_text(encoding="utf-8"))["data_directory"]
    path = Path(value).expanduser() if value else root / "data"
    return (path if path.is_absolute() else root / path).resolve()


def temporary_root():
    path = workspace_root() / ".build" / "tmp"
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_temporary_storage(root=None):
    """Set process-local paths, including child tools; never change global TEMP."""
    if root is not None:
        os.environ["ECELL_WORKSPACE"] = str(Path(root).resolve())
    base = workspace_root() / ".build"
    temporary = temporary_root()
    for name in ("TEMP", "TMP", "TMPDIR"):
        os.environ[name] = str(temporary)
    for name, folder in (("PIP_CACHE_DIR", "pip-cache"), ("MPLCONFIGDIR", "matplotlib"),
                         ("PYINSTALLER_CONFIG_DIR", "pyinstaller-cache"), ("XDG_CACHE_HOME", "cache"),
                         ("npm_config_cache", "npm-cache")):
        path = base / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    tempfile.tempdir = str(temporary)
    return temporary


def storage_script_source():
    source = Path(__file__).with_suffix(".py").read_text(encoding="utf-8")
    return source.split("\ndef storage_script_source():", 1)[0] + "\nconfigure_temporary_storage()\n"
