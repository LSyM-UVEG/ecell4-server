#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export ECELL_WORKSPACE="$PWD"
export TMPDIR="$PWD/.build/tmp" TEMP="$PWD/.build/tmp" TMP="$PWD/.build/tmp"
export PIP_CACHE_DIR="$PWD/.build/pip-cache" PYINSTALLER_CONFIG_DIR="$PWD/.build/pyinstaller-cache"
export MPLCONFIGDIR="$PWD/.build/matplotlib" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
if [[ "$(uname -s)" != Darwin ]]; then
    echo "Build on macOS (Intel or Apple Silicon), or use the macOS Engines CI workflow." >&2
    exit 1
fi
exec "${ECELL_BUILD_PYTHON:-python3}" projects/server/build_macos.py "$@"
