#!/usr/bin/env bash
# Compatibility entry point; Python 3.11 and a compatible local wheel are required.
set -euo pipefail
exec "${ECELL_BUILD_PYTHON:-python3}" -B "$(dirname -- "${BASH_SOURCE[0]}")/install.py" "$@"
