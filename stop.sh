#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ -x .venv/bin/python ]] || { echo 'Project venv missing.' >&2; exit 1; }
exec .venv/bin/python voice_runtime.py stop
