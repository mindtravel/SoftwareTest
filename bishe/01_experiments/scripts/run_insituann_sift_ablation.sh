#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_DIR="${REPO_ROOT}/bishe/01_experiments/raw_results/insituann/sift_ablation"
mkdir -p "$OUT_DIR"

COMBO="${1:-residual_compare}"  # residual_compare | pq | all | fp32_avx_cluster_dynamic | fp32_avx_cluster_dynamic_numa | fp32_scalar_cluster_dynamic | fp32_aosoa_cluster_dynamic | fp32_aosoa_v1_cluster_dynamic | u8_cluster_dynamic | u8_cluster_dynamic_numa
RUN_IVFPQ="${RUN_IVFPQ:-1}"
SIFT_SIZE="${SIFT_SIZE:-100M}"
N_CLUSTERS="${N_CLUSTERS:-131072}"
TOPK="${TOPK:-10}"
N_QUERY="${N_QUERY:-10000}"
BATCH_SIZE="${BATCH_SIZE:-256}"
RPQ_LOCAL_K="${INSITUANN_RPQ_LOCAL_K:-32}"
RPQ_GLOBAL_K="${INSITUANN_RPQ_GLOBAL_K:-${INSITUANN_RPQ_RERANK_N:-128}}"
RPQ_COMBO_LIST="${INSITUANN_RPQ_COMBO_LIST:-auto}"
CPU_FINE_THREADS="${INSITUANN_CPU_FINE_THREADS:-32}"
export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPU_FINE_THREADS}"
export OMP_DYNAMIC="${OMP_DYNAMIC:-FALSE}"
case "$COMBO" in
  residual_compare|pq|all|fp32_avx_cluster_dynamic|fp32_avx_cluster_dynamic_numa|fp32_scalar_cluster_dynamic|fp32_aosoa_cluster_dynamic|fp32_aosoa_v1_cluster_dynamic|u8_cluster_dynamic|u8_cluster_dynamic_numa) ;;
  *)
    echo "invalid fine combo: ${COMBO}"
    echo "usage: $0 [residual_compare|pq|all|fp32_avx_cluster_dynamic|fp32_avx_cluster_dynamic_numa|fp32_scalar_cluster_dynamic|fp32_aosoa_cluster_dynamic|fp32_aosoa_v1_cluster_dynamic|u8_cluster_dynamic|u8_cluster_dynamic_numa]"
    echo "optional env: PERF_STAT=1  → perf stat 包一层 \$BIN（见 PERF_EVENTS）"
    echo "optional env: PERF_STAT_CPU_FINE_ONLY=1（默认）→ 与 IVF stage3 的 PerfControlScope 联动，只统计 CPU fine 段"
    echo "optional env: PERF_STAT_CPU_FINE_ONLY=0  → 统计整进程（含 K-means / 重排等）"
    echo "optional env: PERF_EVENTS='cycles,instructions,...'"
    exit 1
    ;;
esac

source "${REPO_ROOT}/bishe/01_experiments/scripts/activate_insituann_conda.sh"
source "${REPO_ROOT}/bishe/01_experiments/scripts/configure_insituann_build.sh"

cd "$REPO_ROOT"
BUILD_DIR="${REPO_ROOT}/build"
TARGET="test_ivf_sift_ablation"
BIN="${BUILD_DIR}/tests/experiment/ivf_search/${TARGET}"
PQ_TARGET="test_ivfpq_sift"
PQ_BIN="${BUILD_DIR}/tests/benchmark/ivfpq_search/${PQ_TARGET}"
RUN_IVF_FLAT=1
FLAT_COMBO="$COMBO"
PQ_COMBO_LIST_RUN="$RPQ_COMBO_LIST"
RUN_PLOT="${RUN_PLOT:-1}"
if [[ "$COMBO" == "residual_compare" ]]; then
  RUN_IVF_FLAT=1
  RUN_IVFPQ=1
  FLAT_COMBO="u8_cluster_dynamic_numa"
  PQ_COMBO_LIST_RUN="auto"
fi
if [[ "$COMBO" == "pq" ]]; then
  RUN_IVF_FLAT=0
  RUN_IVFPQ=1
fi

configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"

if [[ "$RUN_IVF_FLAT" == "1" ]]; then
  echo "========================================"
  echo "[InSituANN SIFT ablation] build target: ${TARGET}"
  echo "========================================"
  if ! cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"; then
    echo "[InSituANN SIFT ablation] incremental build failed, reconfiguring once..."
    rm -rf "$BUILD_DIR"
    configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"
    cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"
  fi
fi
if [[ "$RUN_IVFPQ" == "1" ]]; then
  echo "========================================"
  echo "[InSituANN SIFT ablation] build target: ${PQ_TARGET}"
  echo "========================================"
  if ! cmake --build "$BUILD_DIR" --target "$PQ_TARGET" -j"$(nproc)"; then
    echo "[InSituANN SIFT ablation] IVFPQ incremental build failed, reconfiguring once..."
    rm -rf "$BUILD_DIR"
    configure_insituann_build "$REPO_ROOT" "$BUILD_DIR"
    if [[ "$RUN_IVF_FLAT" == "1" ]]; then
      cmake --build "$BUILD_DIR" --target "$TARGET" -j"$(nproc)"
    fi
    cmake --build "$BUILD_DIR" --target "$PQ_TARGET" -j"$(nproc)"
  fi
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${OUT_DIR}/SIFT_100M_ablation_${COMBO}_${STAMP}.log"
CSV_DST=""
if [[ "$RUN_IVF_FLAT" == "1" ]]; then
  echo "========================================" | tee "$LOG"
  echo "[InSituANN SIFT ablation] fine_combo=${FLAT_COMBO}" | tee -a "$LOG"
  echo "[InSituANN SIFT ablation] cpu_fine_threads=${INSITUANN_CPU_FINE_THREADS} omp_num_threads=${OMP_NUM_THREADS} omp_dynamic=${OMP_DYNAMIC}" | tee -a "$LOG"
  echo "[InSituANN SIFT ablation] fixed params: batch_size=256 nprobe={16,32,64,128,256,512} nlist=131072 topk=10" | tee -a "$LOG"
  echo "repo=${REPO_ROOT}" | tee -a "$LOG"
  echo "log=${LOG}" | tee -a "$LOG"
  echo "========================================" | tee -a "$LOG"

  if [[ "${PERF_STAT:-0}" == "1" ]]; then
  DEFAULT_PERF_EVENTS="cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,LLC-loads,LLC-load-misses,cache-references,cache-misses"
  PERF_EVENTS="${PERF_EVENTS:-$DEFAULT_PERF_EVENTS}"
  PERF_STAT_CPU_FINE_ONLY="${PERF_STAT_CPU_FINE_ONLY:-1}"
  echo "PERF_STAT=1 PERF_STAT_CPU_FINE_ONLY=${PERF_STAT_CPU_FINE_ONLY} PERF_EVENTS=${PERF_EVENTS}" | tee -a "$LOG"
  echo "========================================" | tee -a "$LOG"
  if [[ "${PERF_STAT_CPU_FINE_ONLY}" == "1" ]]; then
    CTL_FIFO="${OUT_DIR}/perf_ctl_cpu_fine_${STAMP}.fifo"
    rm -f "$CTL_FIFO"
    mkfifo "$CTL_FIFO"
    export INSITUANN_PERF_CTL="$CTL_FIFO"
    set +e
    perf stat -e "$PERF_EVENTS" --control=fifo:"$CTL_FIFO" -- "$BIN" "$FLAT_COMBO" 2>&1 | tee -a "$LOG"
    PERF_EXIT="${PIPESTATUS[0]}"
    set -e
    unset INSITUANN_PERF_CTL
    rm -f "$CTL_FIFO"
    if [[ "${PERF_EXIT}" -ne 0 ]]; then
      echo "[InSituANN SIFT ablation] perf stat exited ${PERF_EXIT}" | tee -a "$LOG"
      exit "${PERF_EXIT}"
    fi
  else
    perf stat -e "$PERF_EVENTS" -- "$BIN" "$FLAT_COMBO" 2>&1 | tee -a "$LOG"
  fi
  else
    "$BIN" "$FLAT_COMBO" 2>&1 | tee -a "$LOG"
  fi

  CSV_SRC="ivfflat_search_sift_ablation_100M_metrics.csv"
  if [[ -f "$CSV_SRC" ]]; then
    CSV_DST="${OUT_DIR}/SIFT_100M_ablation_${COMBO}_${STAMP}.csv"
    cp "$CSV_SRC" "$CSV_DST"
    cp "$CSV_SRC" "${OUT_DIR}/SIFT_100M_ablation_${COMBO}_latest.csv"
    if [[ "$COMBO" == "residual_compare" ]]; then
      cp "$CSV_SRC" "${OUT_DIR}/SIFT_100M_ablation_${FLAT_COMBO}_latest.csv"
    fi
    echo "[InSituANN SIFT ablation] csv=${CSV_DST}" | tee -a "$LOG"
  fi
fi

if [[ "$RUN_IVFPQ" == "1" ]]; then
  PQ_CSV_DST_LIST=()
  PQ_VARIANT_TAG="gpu_rowmajor_auto"
  PQ_LOG="${OUT_DIR}/SIFT_${SIFT_SIZE}_ivfpq_residual_pq_${PQ_VARIANT_TAG}_${STAMP}.log"
  echo "========================================" | tee "$PQ_LOG"
  echo "[InSituANN SIFT ablation] IVFPQ companion run" | tee -a "$PQ_LOG"
  echo "[InSituANN SIFT ablation] pq_strategy=residual_pq_gpu rpq_local_k=${RPQ_LOCAL_K} rpq_global_k=${RPQ_GLOBAL_K} rpq_impls=${PQ_COMBO_LIST_RUN}" | tee -a "$PQ_LOG"
  echo "[InSituANN SIFT ablation] cpu_fine_threads=${INSITUANN_CPU_FINE_THREADS} omp_num_threads=${OMP_NUM_THREADS} omp_dynamic=${OMP_DYNAMIC}" | tee -a "$PQ_LOG"
  echo "[InSituANN SIFT ablation] fixed params: size=${SIFT_SIZE} batch_size=${BATCH_SIZE} nprobe={16,32,64,128,256,512} nlist=${N_CLUSTERS} topk=${TOPK} n_query=${N_QUERY}" | tee -a "$PQ_LOG"
  echo "repo=${REPO_ROOT}" | tee -a "$PQ_LOG"
  echo "log=${PQ_LOG}" | tee -a "$PQ_LOG"
  echo "========================================" | tee -a "$PQ_LOG"

  INSITUANN_RESIDUAL_PQ_GPU=1 \
  INSITUANN_RPQ_SWEEP=1 \
  INSITUANN_IVFPQ_GPU_LUT=0 \
  INSITUANN_RPQ_LOCAL_K="$RPQ_LOCAL_K" \
  INSITUANN_RPQ_GLOBAL_K="$RPQ_GLOBAL_K" \
  INSITUANN_RPQ_COMBO_LIST="$PQ_COMBO_LIST_RUN" \
    "$PQ_BIN" "$SIFT_SIZE" "$N_CLUSTERS" "$TOPK" "$N_QUERY" "$BATCH_SIZE" 2>&1 | tee -a "$PQ_LOG"

  PQ_CSV_SRC="ivfflat_search_sift_pq_${SIFT_SIZE}_metrics.csv"
  if [[ -f "$PQ_CSV_SRC" ]]; then
    PQ_CSV_DST="${OUT_DIR}/SIFT_${SIFT_SIZE}_ivfpq_residual_pq_${PQ_VARIANT_TAG}_lk${RPQ_LOCAL_K}_gk${RPQ_GLOBAL_K}_${STAMP}.csv"
    cp "$PQ_CSV_SRC" "$PQ_CSV_DST"
    cp "$PQ_CSV_SRC" "${OUT_DIR}/SIFT_${SIFT_SIZE}_ivfpq_residual_pq_${PQ_VARIANT_TAG}_latest.csv"
    cp "$PQ_CSV_SRC" "${OUT_DIR}/SIFT_${SIFT_SIZE}_ivfpq_latest.csv"
    PQ_CSV_DST_LIST+=("$PQ_CSV_DST")
    if [[ "$RUN_IVF_FLAT" == "1" ]]; then
      echo "[InSituANN SIFT ablation] ivfpq_csv=${PQ_CSV_DST}" | tee -a "$LOG" | tee -a "$PQ_LOG" >/dev/null
    else
      echo "[InSituANN SIFT ablation] ivfpq_csv=${PQ_CSV_DST}" | tee -a "$PQ_LOG"
    fi
  fi

  SUMMARY="${OUT_DIR}/SIFT_100M_ablation_with_ivfpq_${COMBO}_${STAMP}.txt"
  {
    echo "SIFT ablation + IVFPQ run"
    echo "timestamp=${STAMP}"
    echo "repo=${REPO_ROOT}"
    echo "ivf_flat_log=${LOG}"
    echo "ivf_flat_csv=${CSV_DST:-}"
    echo "ivfpq_csvs=${PQ_CSV_DST_LIST[*]:-}"
    echo "pq_strategy=residual_pq_gpu"
    echo "rpq_local_k=${RPQ_LOCAL_K}"
    echo "rpq_global_k=${RPQ_GLOBAL_K}"
    echo "rpq_impls=${PQ_COMBO_LIST_RUN}"
    echo "params=size=${SIFT_SIZE},nlist=${N_CLUSTERS},topk=${TOPK},n_query=${N_QUERY},batch_size=${BATCH_SIZE}"
  } > "$SUMMARY"
  cp "$SUMMARY" "${OUT_DIR}/SIFT_100M_ablation_with_ivfpq_${COMBO}_latest.txt"
  if [[ "$RUN_IVF_FLAT" == "1" ]]; then
    echo "[InSituANN SIFT ablation] summary=${SUMMARY}" | tee -a "$LOG" | tee -a "$PQ_LOG" >/dev/null
  else
    echo "[InSituANN SIFT ablation] summary=${SUMMARY}" | tee -a "$PQ_LOG"
  fi
fi

if [[ "$RUN_PLOT" == "1" && "$SIFT_SIZE" == "100M" ]]; then
  if [[ -n "${CSV_DST:-}" && -f "$CSV_DST" ]]; then
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-insituann}" \
      python "${REPO_ROOT}/bishe/01_experiments/scripts/plot_insituann_sift_ablation.py" --csv "$CSV_DST"
  elif [[ "$RUN_IVFPQ" == "1" ]]; then
    MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-insituann}" \
      python "${REPO_ROOT}/bishe/01_experiments/scripts/plot_insituann_sift_ablation.py"
  fi
fi
