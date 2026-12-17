#!/usr/bin/env bash
set -euo pipefail
# Builds mlDHGP (DanielSeemaier/kahypar, DHGP branch, GPLv3) as a standalone
# external CLI binary. Kept strictly outside the MIT-licensed `hdh` package.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
uv venv --python 3.12 "$DIR/.venv"
uv pip install --python "$DIR/.venv/bin/python" cmake ninja

if [ ! -d "$DIR/src_upstream" ]; then
  git clone --depth 1 --branch DHGP --recursive https://github.com/DanielSeemaier/kahypar.git "$DIR/src_upstream"
fi

# Guard x86-only intrinsic headers on non-x86 hosts (e.g. Apple Silicon arm64).
python3 - "$DIR/src_upstream" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1])
math_h = root / "kahypar/utils/math.h"
txt = math_h.read_text()
if "#elif defined(__x86_64__)" not in txt:
    math_h.write_text(
        txt.replace(
            "#else\n#include <x86intrin.h>",
            "#elif defined(__x86_64__) || defined(__i386__)\n#include <x86intrin.h>",
        )
    )
meta_h = root / "external_tools/WHFC/util/meta.h"
mtxt = meta_h.read_text()
if "#if defined(__x86_64__)" not in mtxt:
    meta_h.write_text(
        mtxt.replace(
            "#include <emmintrin.h>",
            "#if defined(__x86_64__) || defined(__i386__)\n#include <emmintrin.h>\n#endif",
        )
    )
PY

mkdir -p "$DIR/src_upstream/build"
export PATH="$DIR/.venv/bin:$PATH"
(
  cd "$DIR/src_upstream/build"
  cmake .. -G Ninja \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DKAHYPAR_ENABLE_DHGP=ON \
    -DKAHYPAR_USE_MINIMAL_BOOST=ON \
    -DKAHYPAR_RUN_TESTS_ON_BUILD=OFF \
    -DKAHYPAR_DISABLE_ASSERTIONS=ON \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DCMAKE_CXX_FLAGS="-D_LIBCPP_ENABLE_CXX17_REMOVED_UNARY_BINARY_FUNCTION"
  ninja KaHyPar
)
echo "mlDHGP KaHyPar binary ready at $DIR/src_upstream/build/kahypar/application/KaHyPar"
