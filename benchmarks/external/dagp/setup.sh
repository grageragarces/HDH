#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
uv venv --python 3.12 "$DIR/.venv"
uv pip install --python "$DIR/.venv/bin/python" scons
if [ ! -d "$DIR/src_upstream" ]; then
  git clone --depth 1 https://github.com/GT-TDAlab/dagP.git "$DIR/src_upstream"
fi
cat > "$DIR/src_upstream/config.py" <<'EOF'
metis = 0
scotch = 0
CC = 'clang'
CXX = 'clang++'
LINK = 'clang++'
EOF
(cd "$DIR/src_upstream" && "$DIR/.venv/bin/scons" -j4)
echo "dagP rMLGP binary ready at $DIR/src_upstream/exe/rMLGP"
