#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$ROOT"

GPU_ID=${GPU_ID:-1}
PYTHON_BIN=${PYTHON_BIN:-/home/lzx/workspace/conda-envs/insituann/bin/python}
BIN=build/tests/benchmark/select_k/test_tiered_recall
SRC=tests/benchmark/select_k/test_tiered_recall.cu

if [[ ! -x "$BIN" ]]; then
  echo "[ERROR] benchmark binary not found: $BIN" >&2
  exit 1
fi

if [[ "$SRC" -nt "$BIN" ]]; then
  echo "[ERROR] $BIN is older than source file: $SRC" >&2
  echo "[ERROR] rebuild test_tiered_recall before running this experiment" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN"   software_testing/experiments/tiered_recall/run_topk_performance_sweep.py   --skip-build   --rows 256,1024,2048   --sources 2048   --global-ks 32,64,128,256   --local-k-from-global-k   --thread-topk-by-global-k 32:20,64:28,128:54,256:96   --backend-mode compare   --case-csv tests/results/tiered_recall/perf/topk_backend_large_cases.csv   --out-csv tests/results/tiered_recall/perf/topk_backend_large_raw.csv   --log tests/results/tiered_recall/perf/topk_backend_large_run.log
