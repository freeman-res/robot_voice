#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ "$EUID" != 0 ]] || { echo 'Do not run as root.' >&2; exit 1; }
[[ -x .venv/bin/python ]] || { echo 'Project venv missing. Prepare offline environment first.' >&2; exit 1; }
exec .venv/bin/python -u voice_runtime.py run
