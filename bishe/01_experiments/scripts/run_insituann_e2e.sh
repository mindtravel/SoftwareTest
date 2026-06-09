#!/usr/bin/env bash
set -euo pipefail

# scripts/ -> 01_experiments -> bishe -> InSituANN 仓库根
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/insituann/e2e"
mkdir -p "$OUT_DIR"

RPQ_LOCAL_K="${INSITUANN_RPQ_LOCAL_K:-32}"
RPQ_GLOBAL_K="${INSITUANN_RPQ_GLOBAL_K:-${INSITUANN_RPQ_RERANK_N:-128}}"
CPU_FINE_THREADS="${INSITUANN_CPU_FINE_THREADS:-32}"
export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPU_FINE_THREADS}"
export OMP_DYNAMIC="${OMP_DYNAMIC:-FALSE}"

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"
source "${REPO_ROOT}/bishe/01_experiments/scripts/configure_insituann_build.sh"

cd "$REPO_ROOT"
BUILD_DIR="${REPO_ROOT}/build"

usage() {
  echo "Usage: $0 [main|pq|all|sift|deep|text] [100M|1B]"
}

dataset_arg="${1:-all}"
dataset_arg="$(echo "$dataset_arg" | tr '[:upper:]' '[:lower:]')"
size_arg="${2:-100M}"
size_arg="$(echo "$size_arg" | tr '[:lower:]' '[:upper:]')"
case "$size_arg" in
  100M|1B) ;;
  *)
    usage >&2
    exit 2
    ;;
esac

case "$dataset_arg" in
  main)
    build_targets=(
      test_ivfflat_search_sift
      test_ivfflat_search_deep
      test_ivfflat_search_text
      test_ivfpq_sift
      test_ivfpq_deep
      test_ivfpq_text
    )
    datasets=("SIFT:sift" "DEEP:deep" "TEXT:text")
    pq_datasets=("SIFT:sift" "DEEP:deep" "TEXT:text")
    run_pq=1
    ;;
  pq)
    build_targets=(test_ivfpq_sift test_ivfpq_deep test_ivfpq_text)
    datasets=()
    pq_datasets=("SIFT:sift" "DEEP:deep" "TEXT:text")
    run_pq=1
    ;;
  all)
    build_targets=(test_ivfflat_search_sift test_ivfflat_search_deep test_ivfflat_search_text)
    datasets=("SIFT:sift" "DEEP:deep" "TEXT:text")
    pq_datasets=()
    run_pq=0
    ;;
  sift)
    build_targets=(test_ivfflat_search_sift)
    datasets=("SIFT:sift")
    pq_datasets=()
    run_pq=0
    ;;
  deep)
    build_targets=(test_ivfflat_search_deep)
    datasets=("DEEP:deep")
    pq_datasets=()
    run_pq=0
    ;;
  text)
    build_targets=(test_ivfflat_search_text)
    datasets=("TEXT:text")
    pq_datasets=()
    run_pq=0
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

echo "========================================"
echo "[InSituANN E2E] build target(s): ${build_targets[*]}"
echo "========================================"
cmake --build "$BUILD_DIR" \
  --target "${build_targets[@]}" \
  -j"$(nproc)"

run_dataset() {
  local dataset="$1"
  local target="$2"
  local bin="${BUILD_DIR}/tests/benchmark/ivfflat_search/test_ivfflat_search_${target}"

  local log="${OUT_DIR}/${dataset}_${size_arg}_all_nprobe_$(date +%Y%m%d_%H%M%S).log"
  echo "========================================" | tee "$log"
  echo "[InSituANN E2E] dataset=${dataset}${size_arg} topk=10 nlist=131072 nprobe sweep is inside the unit test" | tee -a "$log"
  echo "repo=${REPO_ROOT}" | tee -a "$log"
  echo "log=${log}" | tee -a "$log"
  echo "========================================" | tee -a "$log"

  "$bin" "$size_arg" 131072 10 2>&1 | tee -a "$log"

  local csv_src="ivfflat_search_${target}_${size_arg}_metrics.csv"
  if [[ -f "$csv_src" ]]; then
    local csv_dst="${OUT_DIR}/${dataset}_${size_arg}_all_nprobe_$(date +%Y%m%d_%H%M%S).csv"
    cp "$csv_src" "$csv_dst"
    echo "[InSituANN E2E] csv=${csv_dst}" | tee -a "$log"
  fi
}

for entry in "${datasets[@]}"; do
  IFS=: read -r dataset target <<< "$entry"
  run_dataset "$dataset" "$target"
done

run_pq_dataset() {
  local dataset="$1"
  local target="$2"
  local pq_bin="${BUILD_DIR}/tests/benchmark/ivfpq_search/test_ivfpq_${target}"
  local pq_log="${OUT_DIR}/${dataset}_${size_arg}_ivfpq_$(date +%Y%m%d_%H%M%S).log"

  echo "========================================" | tee "$pq_log"
  echo "[InSituANN E2E] dataset=${dataset}${size_arg} pq=ivfpq topk=10 nlist=131072 nprobe sweep is inside the unit test" | tee -a "$pq_log"
  echo "[InSituANN E2E] pq_strategy=default rpq_local_k=${RPQ_LOCAL_K} rpq_global_k=${RPQ_GLOBAL_K}" | tee -a "$pq_log"
  echo "[InSituANN E2E] cpu_fine_threads=${INSITUANN_CPU_FINE_THREADS} omp_num_threads=${OMP_NUM_THREADS} omp_dynamic=${OMP_DYNAMIC}" | tee -a "$pq_log"
  echo "repo=${REPO_ROOT}" | tee -a "$pq_log"
  echo "log=${pq_log}" | tee -a "$pq_log"
  echo "========================================" | tee -a "$pq_log"

  INSITUANN_RPQ_LOCAL_K="$RPQ_LOCAL_K" \
  INSITUANN_RPQ_GLOBAL_K="$RPQ_GLOBAL_K" \
    "$pq_bin" "$size_arg" 131072 10 10000 2>&1 | tee -a "$pq_log"

  local pq_csv_src="ivfflat_search_${target}_pq_${size_arg}_metrics.csv"
  if [[ -f "$pq_csv_src" ]]; then
    local pq_csv_dst="${OUT_DIR}/${dataset}_${size_arg}_ivfpq_$(date +%Y%m%d_%H%M%S).csv"
    cp "$pq_csv_src" "$pq_csv_dst"
    echo "[InSituANN E2E] pq_csv=${pq_csv_dst}" | tee -a "$pq_log"
  fi
}

if [[ "${run_pq:-0}" == "1" ]]; then
  for entry in "${pq_datasets[@]}"; do
    IFS=: read -r dataset target <<< "$entry"
    run_pq_dataset "$dataset" "$target"
  done
fi
