#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
uv venv --python 3.12 "$DIR/.venv"
uv pip install --python "$DIR/.venv/bin/python" "git+https://github.com/felix-burt/disqco.git"
echo "DISQCO isolated environment ready at $DIR/.venv"
