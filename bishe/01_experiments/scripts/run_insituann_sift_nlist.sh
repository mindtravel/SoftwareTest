#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/insituann/sift_nlist"
FIG_DIR="${REPO_ROOT}/bishe/01_experiments/figures/100m_e2e/sift_nlist"
mkdir -p "$OUT_DIR" "$FIG_DIR"

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"
source "${REPO_ROOT}/bishe/01_experiments/scripts/configure_insituann_build.sh"

cd "$REPO_ROOT"
BUILD_DIR="${REPO_ROOT}/build"
TARGET="test_ivf_sift_nlist"
BIN="${BUILD_DIR}/tests/experiment/ivf_search/${TARGET}"

configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

echo "========================================"
echo "[InSituANN SIFT nlist] build target: ${TARGET}"
echo "========================================"
if ! cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"; then
  echo "[InSituANN SIFT nlist] incremental build failed, reconfiguring once..."
  rm -rf "$BUILD_DIR"
  configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"
  cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${OUT_DIR}/SIFT_100M_nlist_sweep_${STAMP}.log"
echo "========================================" | tee "$LOG"
echo "[InSituANN SIFT nlist] dataset=SIFT100M batch_size=10000 topk=10" | tee -a "$LOG"
echo "[InSituANN SIFT nlist] sweep nlist=512..262144 nprobe={16,32,64,128,256,512}" | tee -a "$LOG"
echo "repo=${REPO_ROOT}" | tee -a "$LOG"
echo "log=${LOG}" | tee -a "$LOG"
echo "========================================" | tee -a "$LOG"

"$BIN" 2>&1 | tee -a "$LOG"

CSV_SRC="ivfflat_search_sift_nlist_100M_metrics.csv"
if [[ -f "$CSV_SRC" ]]; then
  CSV_DST="${OUT_DIR}/SIFT_100M_nlist_sweep_${STAMP}.csv"
  cp "$CSV_SRC" "$CSV_DST"
  cp "$CSV_SRC" "${OUT_DIR}/SIFT_100M_nlist_sweep_latest.csv"
  echo "[InSituANN SIFT nlist] csv=${CSV_DST}" | tee -a "$LOG"
fi
