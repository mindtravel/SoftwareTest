#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/insituann/sift_thread_ablation"
mkdir -p "$OUT_DIR"

PROFILE="${1:-all}"  # all | t16_close_cores | ...

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"
source "${REPO_ROOT}/bishe/01_experiments/scripts/configure_insituann_build.sh"

cd "$REPO_ROOT"
BUILD_DIR="${REPO_ROOT}/build"
TARGET="test_ivf_sift_thread_ablation"
BIN="${BUILD_DIR}/tests/experiment/ivf_search/${TARGET}"

configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

echo "========================================"
echo "[InSituANN SIFT thread ablation] build target: ${TARGET}"
echo "========================================"
if ! cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"; then
  echo "[InSituANN SIFT thread ablation] incremental build failed, reconfiguring once..."
  rm -rf "$BUILD_DIR"
  configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"
  cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${OUT_DIR}/SIFT_100M_thread_ablation_${PROFILE}_${STAMP}.log"
echo "========================================" | tee "$LOG"
echo "[InSituANN SIFT thread ablation] profile=${PROFILE}" | tee -a "$LOG"
echo "[InSituANN SIFT thread ablation] fixed params: combo=fp32_avx_cluster_dynamic_numa batch_size=256 nprobe={16,32,64,128,256,512} nlist=131072 topk=10" | tee -a "$LOG"
echo "repo=${REPO_ROOT}" | tee -a "$LOG"
echo "log=${LOG}" | tee -a "$LOG"
echo "========================================" | tee -a "$LOG"

"$BIN" "$PROFILE" 2>&1 | tee -a "$LOG"

CSV_SRC="ivfflat_search_sift_thread_ablation_100M_metrics.csv"
if [[ -f "$CSV_SRC" ]]; then
  CSV_DST="${OUT_DIR}/SIFT_100M_thread_ablation_${PROFILE}_${STAMP}.csv"
  cp "$CSV_SRC" "$CSV_DST"
  cp "$CSV_SRC" "${OUT_DIR}/SIFT_100M_thread_ablation_${PROFILE}_latest.csv"
  echo "[InSituANN SIFT thread ablation] csv=${CSV_DST}" | tee -a "$LOG"
fi
