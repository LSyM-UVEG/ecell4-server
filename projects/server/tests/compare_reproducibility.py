"""Fail if two native/packaged reproducibility probe results disagree."""

import argparse
import json
from pathlib import Path


def compare(left, right):
    for key in ("native_revision", "versions", "payload_sha256", "setup_sha256",
                "registration_order", "rng", "species_names", "timeseries", "snapshots"):
        if left[key] != right[key]:
            if isinstance(left[key], list):
                for index, (a, b) in enumerate(zip(left[key], right[key])):
                    if a != b:
                        raise AssertionError(f"{key}[{index}] differs: {a!r} != {b!r}")
            raise AssertionError(f"{key} differs")
    return {"snapshots": len(left["snapshots"]), "samples": len(left["timeseries"]),
            "duration": left["snapshots"][-1]["time"], "revision": left["native_revision"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("left", type=Path)
    cli.add_argument("right", type=Path)
    args = cli.parse_args()
    summary = compare(json.loads(args.left.read_text()), json.loads(args.right.read_text()))
    print("CROSS_PLATFORM_REPRODUCIBILITY_VERIFIED", json.dumps(summary))
