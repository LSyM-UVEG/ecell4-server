"""Check real bootloader extraction, configured data, and packaged simulations."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_engine import running_engine, request
from test_simulation_workflow import payload


def verify(binary):
    with tempfile.TemporaryDirectory(prefix="ecell-storage-") as folder:
        root = Path(folder).resolve()
        workspace, unrelated = root / "workspace", root / "unrelated"
        workspace.mkdir(); unrelated.mkdir()
        data = workspace / "persistent"
        (workspace / "ecell-storage.json").write_text(json.dumps({"data_directory": str(data)}))
        probe = root / "probe.sim.py"
        probe.write_text('import sys,json,tempfile\nfrom checkpoints import checkpoint_root\nfrom saved_results import results_root\nprint(json.dumps({"extraction":sys._MEIPASS,"temporary":tempfile.gettempdir(),"checkpoints":str(checkpoint_root()),"results":str(results_root())}))\n')
        env = dict(os.environ, ECELL_WORKSPACE=str(workspace), TEMP=str(unrelated),
                   TMP=str(unrelated), TMPDIR=str(unrelated))
        for key in ("ECELL_DATA_DIR", "ECELL_RESULTS_DIR", "ECELL_CHECKPOINT_DIR"):
            env.pop(key, None)
        completed = subprocess.run([str(binary), str(probe)], cwd=unrelated, env=env,
                                   capture_output=True, text=True, timeout=120)
        assert completed.returncode == 0, completed.stderr
        paths = json.loads(completed.stdout.strip().splitlines()[-1])
        assert Path(paths["extraction"]).is_relative_to(workspace / ".build/tmp"), paths
        assert Path(paths["temporary"]) == workspace / ".build/tmp", paths
        assert Path(paths["checkpoints"]) == data / "checkpoints", paths
        assert Path(paths["results"]) == data / "results", paths
        assert not list(unrelated.iterdir()), "The engine used the caller's temp directory"
        invalid = subprocess.run([str(binary), str(probe)], cwd=unrelated,
                                 env={**env, "ECELL_WORKSPACE": "relative"}, capture_output=True, timeout=120)
        assert invalid.returncode != 0 and b"absolute directory" in invalid.stderr
        with patch.dict(os.environ, env, clear=True):
            with running_engine(binary, ["--port", "0"], root, "storage") as url:
                version = request(url, "/version")
                assert version["release"] == "20261216-auto-frame"
                assert "auto-frame-v1" in version["capabilities"]
                assert "resident-sources-v1" in version["capabilities"]
                assert Path(request(url, "/checkpoints")["directory"]) == data / "checkpoints"
                model = payload("spatiocyte")
                model["simulation"].update(checkpoints_enabled=True, checkpoint_interval=0.1,
                                            checkpoint_clock="simulation")
                result = request(url, "/simulate", model, timeout=180)
                assert result["positions_history"] and not result["saved_data"].get("error"), result
                groups = result["saved_data"]["groups"]
                assert len(groups) == 2, groups
                assert Path(groups[1]["directory"]).is_relative_to(data / "checkpoints"), groups
                for group in groups:
                    assert all((Path(group["directory"]) / item["name"]).stat().st_size == item["size_bytes"]
                               for item in group["files"])
        print("STORAGE VERIFIED: extraction and simulation scratch in .build; configured results/checkpoints; alternate HTTP port", flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True))
