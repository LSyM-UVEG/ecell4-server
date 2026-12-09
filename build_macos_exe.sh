#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ "$(uname -s)" != Darwin ]]; then
    echo "Build on macOS (Intel or Apple Silicon), or use the macOS Engines CI workflow." >&2
    exit 1
fi
exec "${ECELL_BUILD_PYTHON:-python3}" backend/build_macos.py "$@"
