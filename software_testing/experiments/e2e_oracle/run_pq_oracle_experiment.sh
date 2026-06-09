#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/env/activate_insituann_conda.sh"

BIN="${BIN:-./build/tests/benchmark/ivfpq_search/test_ivfpq_search}"
RAW_DIR="${RAW_DIR:-software_testing/results/pq_oracle/raw_csv_exact_gt_threshold}"
OUT_DIR="${OUT_DIR:-software_testing/results/pq_oracle_exact_gt_threshold}"
DATASETS="${DATASETS:-sift deep spacev}"
METHODS="${METHODS:-idx_intersection adc_threshold threshold exact_recompute}"
SIZE="${SIZE:-100M}"
NLIST="${NLIST:-131072}"
TOPK="${TOPK:-10}"
NQUERY="${NQUERY:-10000}"
TRAIN_STRATEGY="${TRAIN_STRATEGY:-full}"
KMEANS_ITERS="${KMEANS_ITERS:-10}"
CLUSTER_MODE="${CLUSTER_MODE:-0}"
BATCHES="${BATCHES:-256}"
NPROBES="${NPROBES:-1,2,4,8,16,32}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
SKIP_RUN="${SKIP_RUN:-0}"

export CUDA_VISIBLE_DEVICES
export INSITUANN_BATCH_SIZE_LIST="$BATCHES"
export INSITUANN_NPROBE_LIST="$NPROBES"
export INSITUANN_SKIP_CPU_BASELINE="${INSITUANN_SKIP_CPU_BASELINE:-1}"

mkdir -p "$RAW_DIR" "$OUT_DIR"

pq_m_for_dataset() {
  case "$1" in
    sift|deep) printf "32" ;;
    spacev) printf "50" ;;
    text) printf "25" ;;
    *) echo "unsupported dataset: $1" >&2; return 1 ;;
  esac
}

label_for_dataset() {
  case "$1" in
    sift) printf "sift100m" ;;
    deep) printf "deep100m" ;;
    spacev) printf "spacev100m" ;;
    text) printf "text100m" ;;
    *) echo "unsupported dataset: $1" >&2; return 1 ;;
  esac
}

PLOT_DATASETS=()
for dataset in $DATASETS; do
  PLOT_DATASETS+=("$(label_for_dataset "$dataset")")
done

if [[ "$SKIP_RUN" != "1" ]]; then
  if [[ ! -x "$BIN" ]]; then
    echo "missing executable: $BIN" >&2
    exit 1
  fi

  for dataset in $DATASETS; do
    pq_m="$(pq_m_for_dataset "$dataset")"
    label="$(label_for_dataset "$dataset")"
    for method in $METHODS; do
      raw="$RAW_DIR/${label}_${method}.csv"
      log="$RAW_DIR/${label}_${method}.log"
      echo "[RUN] dataset=$label method=$method raw=$raw"
      env \
        INSITUANN_RECALL_METHOD="$method" \
        INSITUANN_IVFPQ_METRICS_CSV="$raw" \
        INSITUANN_RESIDUAL_PQ_GPU=1 \
        INSITUANN_IVFPQ_PQ_M="$pq_m" \
        "$BIN" "$dataset" "$SIZE" "$NLIST" "$TOPK" "$NQUERY" \
        "$TRAIN_STRATEGY" 0 0 "$KMEANS_ITERS" "$CLUSTER_MODE" \
        > "$log" 2>&1
      tail -n 12 "$log"
    done
  done
fi

python3 software_testing/experiments/e2e_oracle/pq_oracle_experiment.py \
  --raw-dir "$RAW_DIR" \
  --out-dir "$OUT_DIR" \
  --datasets "${PLOT_DATASETS[@]}"
