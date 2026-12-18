#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
uv venv --python 3.12 "$DIR/.venv"
uv pip install --python "$DIR/.venv/bin/python" qiskit numpy
if [ ! -d "$DIR/src_upstream" ]; then
  git clone --depth 1 https://github.com/anbangw/AutoComm.git "$DIR/src_upstream"
fi
echo "AutoComm isolated environment ready at $DIR/.venv"
