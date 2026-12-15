"""Run the downloaded engine without conda, then package the verification evidence."""
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile

from verify_macos_artifact import verify


def main(folder):
    verify(folder)
    report = json.loads((folder / "report.json").read_text())
    binary = folder / report["filename"]
    subprocess.run(["codesign", "--verify", "--strict", "--verbose=2", str(binary)], check=True)
    checks = ["smoke_engine", "verify_workflow_http", "verify_saved_results_http", "verify_resident_http"]
    for check in checks:
        log_path = folder / f"clean-{check}.log"
        with log_path.open("wb") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name(check + '.py')), str(binary)],
                                    stdout=log, stderr=subprocess.STDOUT)
        print(log_path.read_text(errors="replace"), flush=True)
        result.check_returncode()
    resident_log = (folder / "clean-verify_resident_http.log").read_text(errors="replace")
    record = {"sha256": report["sha256"], "architecture": platform.machine(),
              "backend": report.get("backend", "canonical"), "macos_version": platform.mac_ver()[0],
              "metal_device_tested": "PASS metal " in resident_log,
              "metal_volume_restart": "PASS Metal volume and restart " in resident_log,
              "metal_hcp": "PASS Metal HCP " in resident_log,
              "platform": platform.platform(), "checks": checks, "status": "passed"}
    (folder / "clean-verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    with tarfile.open(folder / (report["filename"] + '.tar.gz'), 'w:gz') as archive:
        for path in [binary, folder / 'report.json', folder / 'clean-verification.json', folder / 'pip-freeze.log',
                     *(folder.glob('clean-*.log'))]:
            archive.add(path, arcname=path.name)
    print("CLEAN MACOS MACHINE VERIFIED", report["sha256"])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
