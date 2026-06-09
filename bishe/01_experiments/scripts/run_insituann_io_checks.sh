#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/insituann/io_checks"
mkdir -p "$OUT_DIR"

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"
source "${REPO_ROOT}/bishe/01_experiments/scripts/configure_insituann_build.sh"

cd "$REPO_ROOT"

BUILD_DIR="${REPO_ROOT}/build"
configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

echo "========================================"
echo "[InSituANN IO] build three dataset targets once"
echo "========================================"
cmake --build "$BUILD_DIR" \
  --target test_ivfflat_search_sift test_ivfflat_search_deep test_ivfflat_search_text \
  -j"$(nproc)"

run_one() {
  local target="$1"
  local size="$2"
  local bin="${BUILD_DIR}/tests/benchmark/ivfflat_search/test_ivfflat_search_${target}"
  local log="${OUT_DIR}/${target}_${size}_$(date +%Y%m%d_%H%M%S).log"

  echo "========================================" | tee "$log"
  echo "[InSituANN IO] target=${target} size=${size}" | tee -a "$log"
  echo "repo=${REPO_ROOT}" | tee -a "$log"
  echo "log=${log}" | tee -a "$log"
  echo "========================================" | tee -a "$log"

  "$bin" --io-only "$size" 2>&1 | tee -a "$log"
}

run_one sift 100M
run_one deep 100M
run_one text 100M
