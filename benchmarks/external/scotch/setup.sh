#!/usr/bin/env bash
# Provision SCOTCH (gmap/gpart, CeCILL-C) as an isolated external CLI binary
# for topology- and capacity-aware graph mapping of HDH qubit interaction graphs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src_upstream"
BUILD_DIR="${SRC_DIR}/build"

if ! command -v cmake >/dev/null 2>&1; then
  # Reuse cmake from mldhgp's helper venv if available.
  ALT_CMAKE="${SCRIPT_DIR}/../mldhgp/.venv/bin/cmake"
  if [[ -x "${ALT_CMAKE}" ]]; then
    export PATH="$(dirname "${ALT_CMAKE}"):${PATH}"
  else
    echo "ERROR: cmake is required to build SCOTCH (install via brew install cmake or uv pip install cmake)." >&2
    exit 1
  fi
fi

if [[ ! -d "${SRC_DIR}/.git" ]]; then
  echo "[scotch] Cloning SCOTCH from gitlab.inria.fr/scotch/scotch..."
  git clone --depth 1 https://gitlab.inria.fr/scotch/scotch.git "${SRC_DIR}"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# Use Unix Makefiles (Ninja trips on SCOTCH's generated scotch.h <-> dummysizes rule).
cmake -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PTSCOTCH=OFF \
  -DBUILD_LIBESMUMPS=OFF \
  -DBUILD_FORTRAN=OFF \
  -DBUILD_SHARED_LIBS=OFF \
  -DENABLE_TESTS=OFF \
  -DUSE_BZ2=OFF \
  -DUSE_LZMA=OFF \
  -DUSE_ZLIB=OFF \
  -DTHREADS=OFF \
  "${SRC_DIR}"

make -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc || echo 4)" gmap gpart

echo "[scotch] Built $( "${BUILD_DIR}/bin/gmap" -V 2>&1 | head -n 1 )"
echo "[scotch] Binary ready at ${BUILD_DIR}/bin/gmap"
