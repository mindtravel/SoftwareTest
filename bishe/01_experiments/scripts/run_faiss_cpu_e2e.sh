#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/faiss_cpu/e2e"
mkdir -p "$OUT_DIR"

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"

cd "$REPO_ROOT"

log="${OUT_DIR}/faiss_cpu_e2e_$(date +%Y%m%d_%H%M%S).log"
echo "========================================" | tee "$log"
echo "[Faiss-CPU E2E] matrix-driven IVF-Flat benchmark" | tee -a "$log"
echo "repo=${REPO_ROOT}" | tee -a "$log"
echo "out_dir=${OUT_DIR}" | tee -a "$log"
echo "log=${log}" | tee -a "$log"
echo "========================================" | tee -a "$log"

python "${REPO_ROOT}/tests/benchmark/faiss_cpu/run_faiss_cpu_e2e.py" --out-dir "$OUT_DIR" "$@" 2>&1 | tee -a "$log"
