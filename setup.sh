#!/usr/bin/env bash
# On PC2 only. Offline installation from a reviewed, hashed wheelhouse lock.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $(uname -m) != aarch64 ]] || ! grep -a -qi 'Orin NX' /proc/device-tree/model; then
    echo 'Refusing: setup is intended for PC2 Jetson Orin NX.' >&2; exit 1
fi
[[ "$EUID" != 0 ]] || { echo 'Do not run as root.' >&2; exit 1; }
PYTHON_BIN=${VOICE_ENGINE_PYTHON:-python3}
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 8), sys.version'
[[ -d wheelhouse && -s requirements.lock ]] || {
    echo 'Missing wheelhouse/ or reviewed requirements.lock. See README_EDU_PLUS.md. No installation performed.' >&2; exit 1;
}
if [[ ! -d .venv ]]; then "$PYTHON_BIN" -m venv .venv; fi
# Never use the system pip, apt, sudo, or a network index.
# A universal pip wheel can bootstrap manylinux_2_28 support in the project only.
if grep -i '^pip==' requirements.lock > .venv/pip-bootstrap.lock; then
    .venv/bin/python -m pip install --no-index --find-links "$PWD/wheelhouse" --only-binary=:all: --require-hashes -r .venv/pip-bootstrap.lock
fi
.venv/bin/python -m pip install --no-index --find-links "$PWD/wheelhouse" --only-binary=:all: --require-hashes -r requirements.lock
.venv/bin/python -m pip check
.venv/bin/python validate_runtime.py
