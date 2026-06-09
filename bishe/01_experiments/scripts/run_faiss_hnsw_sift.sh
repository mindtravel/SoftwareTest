#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/faiss_hnsw_sift"
mkdir -p "$OUT_DIR"

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"
cd "$REPO_ROOT"

log="${OUT_DIR}/faiss_hnsw_sift_$(date +%Y%m%d_%H%M%S).log"
echo "========================================" | tee "$log"
echo "[Faiss-HNSW] SIFT benchmark" | tee -a "$log"
echo "repo=${REPO_ROOT}" | tee -a "$log"
echo "out_dir=${OUT_DIR}" | tee -a "$log"
echo "log=${log}" | tee -a "$log"
echo "========================================" | tee -a "$log"

python "${REPO_ROOT}/tests/benchmark/faiss_hnsw_sift/run_faiss_hnsw_sift.py" --out-dir "$OUT_DIR" "$@" 2>&1 | tee -a "$log"
