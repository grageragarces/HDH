#!/usr/bin/env bash
# Provision FREIGHT (KaHIP/FREIGHT, MIT, SEA 2023) as an isolated external CLI
# for fast streaming hypergraph partitioning of HDH workloads.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src_upstream"
BUILD_DIR="${SRC_DIR}/build"
SHIM_DIR="${BUILD_DIR}/omp_shim"

if ! command -v cmake >/dev/null 2>&1; then
  ALT_CMAKE="${SCRIPT_DIR}/../mldhgp/.venv/bin/cmake"
  if [[ -x "${ALT_CMAKE}" ]]; then
    export PATH="$(dirname "${ALT_CMAKE}"):${PATH}"
  else
    echo "ERROR: cmake is required to build FREIGHT." >&2
    exit 1
  fi
fi

if [[ ! -d "${SRC_DIR}/.git" ]]; then
  echo "[freight] Cloning KaHIP/FREIGHT..."
  git clone --depth 1 https://github.com/KaHIP/FREIGHT.git "${SRC_DIR}"
fi

mkdir -p "${SHIM_DIR}"

# AppleClang does not ship <omp.h>; provide a minimal single-thread shim when needed.
EXTRA_CXX_FLAGS=""
EXTRA_CMAKE_ARGS=""
if ! printf '#include <omp.h>\nint main(){return 0;}\n' | c++ -x c++ -fsyntax-only - >/dev/null 2>&1; then
  cat > "${SHIM_DIR}/omp.h" << 'EOF'
#pragma once
typedef enum omp_sched_t {
  omp_sched_static = 1,
  omp_sched_dynamic = 2,
  omp_sched_guided = 3,
  omp_sched_auto = 4
} omp_sched_t;
static inline void omp_set_schedule(omp_sched_t, int) {}
static inline void omp_set_num_threads(int) {}
static inline int omp_get_thread_num(void) { return 0; }
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_num_threads(void) { return 1; }
EOF
  EXTRA_CXX_FLAGS="-include ${SHIM_DIR}/omp.h"
  EXTRA_CMAKE_ARGS="-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE"
fi

# Clang needs a higher constexpr step limit for FREIGHT's compile-time CRC32 table.
if c++ --version 2>&1 | grep -qi clang; then
  EXTRA_CXX_FLAGS="${EXTRA_CXX_FLAGS} -fconstexpr-steps=100000000"
fi

rm -rf "${BUILD_DIR}/CMakeCache.txt" "${BUILD_DIR}/CMakeFiles"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DNONATIVEOPTIMIZATIONS=ON \
  ${EXTRA_CMAKE_ARGS} \
  -DCMAKE_CXX_FLAGS="${EXTRA_CXX_FLAGS}"

cmake --build "${BUILD_DIR}" --target freight_con freight_cut hmetis_to_freight -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc || echo 4)"

echo "[freight] Binaries ready at ${BUILD_DIR}/freight_con and ${BUILD_DIR}/hmetis_to_freight"
