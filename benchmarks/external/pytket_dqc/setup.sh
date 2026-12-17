#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
uv venv --python 3.12 "$DIR/.venv"
# On macOS with Homebrew Graphviz, expose cgraph.h for pygraphviz builds.
if [ -d "/opt/homebrew/include/graphviz" ]; then
  export C_INCLUDE_PATH="/opt/homebrew/include:${C_INCLUDE_PATH:-}"
  export LIBRARY_PATH="/opt/homebrew/lib:${LIBRARY_PATH:-}"
fi
uv pip install --python "$DIR/.venv/bin/python" kahypar==1.3.7 "git+https://github.com/Quantinuum/pytket-dqc.git"
echo "pytket-dqc isolated environment ready at $DIR/.venv"
