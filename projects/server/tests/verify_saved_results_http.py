"""Verify actual saved files and deletion against a packaged Windows/Linux engine."""
import json
import os
import re
from pathlib import Path
import sys
import tempfile
import urllib.request
import urllib.error
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_engine import running_engine, request
from test_simulation_workflow import payload


def remove(url, saved, token=None):
    req = urllib.request.Request(url + "/saved_results/" + saved["run_id"], method="DELETE",
                                 headers={"X-Ecell-Storage-Token": token or saved["delete_token"]})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=30) as response:
        return json.load(response)


def verify(binary):
    with tempfile.TemporaryDirectory(prefix="ecell-saved-results-") as temp:
        folder = Path(temp)
        with patch.dict(os.environ, {"ECELL_CHECKPOINT_DIR": str(folder / "checkpoints")}):
            with running_engine(binary, ["--port", "0"], folder, "saved-results") as url:
                assert "saved-results-v1" in request(url, "/version")["capabilities"]
                kept = None
                for checkpoints in (False, True):
                    config = payload("gillespie")
                    config["simulation"].update(checkpoints_enabled=checkpoints, checkpoint_interval=0.01, checkpoint_clock="simulation")
                    config["checkpoint_project"] = {"modelFileName": "test.ec4"}
                    result = request(url, "/simulate", config, timeout=120)
                    saved = result["saved_data"]
                    assert not saved.get("error") and not saved.get("warning"), saved
                    assert len(saved["groups"]) == (2 if checkpoints else 1)
                    result_folder = Path(saved["groups"][0]["directory"])
                    assert re.fullmatch(r"test-[0-9]{4}(?:-[0-9]{2}){5}(?:-[0-9]{1,5})?", result_folder.name), saved
                    assert saved["run_id"] == result_folder.name, saved
                    stored = json.loads((result_folder / "results.json").read_text())
                    assert stored["timeseries"] == result["timeseries"]
                    assert "saved_data" not in stored
                    total = sum((Path(g["directory"]) / f["name"]).stat().st_size for g in saved["groups"] for f in g["files"])
                    assert total == saved["total_bytes"]
                    try:
                        remove(url, saved, "incorrect")
                        raise AssertionError("Invalid token accepted")
                    except urllib.error.HTTPError as error:
                        assert error.code == 403
                    if not checkpoints:
                        kept = saved
                        continue
                    assert remove(url, saved)["deleted"]
                    assert all(not Path(g["directory"]).exists() for g in saved["groups"])
                    assert Path(kept["groups"][0]["directory"]).exists()
                assert remove(url, kept)["deleted"]
                print("SAVED RESULTS: model/date/time directory, full JSON, sizes, checkpoints, keep, authorization and isolated deletion VERIFIED", flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve(strict=True))
