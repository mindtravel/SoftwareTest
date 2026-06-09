#!/usr/bin/env bash
# Run perf record/report on IVF-Flat SIFT ablation test for a selected cpu-fine combo.
#
# Usage:
#   sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_sift_ablation.sh
#   sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_sift_ablation.sh --combo fp32_avx_cluster_dynamic --stat
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILING_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

DEFAULT_BIN="${REPO_ROOT}/build/tests/experiment/ivf_search/test_ivf_sift_ablation"
FREQ=99
EVENT="cycles:u"
BINARY=""
OUT_DIR=""
COMBO="fp32_aosoa_cluster_dynamic"
DO_STAT=0
CONDA_ENV="insituann"
CPU_FINE_THREADS=""

usage() {
  cat <<'EOF'
Usage:
  sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_sift_ablation.sh [options]

Options:
  -b, --binary PATH    default: build/tests/experiment/ivf_search/test_ivf_sift_ablation
  -o, --out DIR        output directory (default: profiling/artifacts/perf_sift_ablation_<combo>_<timestamp>)
  -F, --freq HZ        perf sample frequency (default: 99)
  -e, --event EVENT    perf event (default: cycles:u)
  -c, --combo NAME     cpu fine combo to run (default: fp32_aosoa_cluster_dynamic)
      --threads N      export INSITUANN_CPU_FINE_THREADS=N
      --conda-env ENV  conda env to activate (default: insituann)
      --stat           also run perf stat (CPU-fine window only: INSITUANN_PERF_CTL + --control fifo)
  -h, --help

Examples:
  sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_sift_ablation.sh
  sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_sift_ablation.sh --combo fp32_avx_cluster_dynamic --threads 32 --stat
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -b|--binary)
      BINARY="$2"
      shift 2
      ;;
    -o|--out)
      OUT_DIR="$2"
      shift 2
      ;;
    -F|--freq)
      FREQ="$2"
      shift 2
      ;;
    -e|--event)
      EVENT="$2"
      shift 2
      ;;
    -c|--combo)
      COMBO="$2"
      shift 2
      ;;
    --threads)
      CPU_FINE_THREADS="$2"
      shift 2
      ;;
    --conda-env)
      CONDA_ENV="$2"
      shift 2
      ;;
    --stat)
      DO_STAT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

BINARY="${BINARY:-$DEFAULT_BIN}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-${PROFILING_ROOT}/artifacts/perf_sift_ablation_${COMBO}_${STAMP}}"

if [[ ! -x "$BINARY" ]]; then
  echo "error: binary missing or not executable: $BINARY" >&2
  echo "hint: cmake --build build --target test_ivf_sift_ablation -j" >&2
  exit 1
fi

if [[ "$(id -u)" -ne 0 ]]; then
  echo "error: run as root for perf record." >&2
  echo "       sudo $0 $*" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
CTL_FIFO="${OUT_DIR}/perf_ctl.fifo"
rm -f "$CTL_FIFO"
mkfifo "$CTL_FIFO"

if [[ -f "/home/diy/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck disable=SC1091
  source "/home/diy/miniconda3/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
else
  echo "warning: /home/diy/miniconda3/etc/profile.d/conda.sh not found; using current environment" >&2
fi

cd "$REPO_ROOT"

if [[ -n "$CPU_FINE_THREADS" ]]; then
  export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
fi
export INSITUANN_PERF_CTL="$CTL_FIFO"

PARANOID="$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo unknown)"
echo "[perf] output_dir=$OUT_DIR"
echo "[perf] binary=$BINARY"
echo "[perf] combo=$COMBO"
echo "[perf] event=$EVENT freq=$FREQ"
echo "[perf] cwd=$(pwd)"
echo "[perf] conda_env=${CONDA_DEFAULT_ENV:-<none>}"
echo "[perf] INSITUANN_CPU_FINE_THREADS=${INSITUANN_CPU_FINE_THREADS:-<auto>}"
echo "[perf] INSITUANN_PERF_CTL=$INSITUANN_PERF_CTL"
echo "[perf] kernel.perf_event_paranoid=$PARANOID"

RECORD_CMD=(
  perf
  record
  -e "${EVENT}"
  -F "${FREQ}"
  -D -1
  -g
  --call-graph
  dwarf
  --control=fifo:"${CTL_FIFO}"
  -o "${OUT_DIR}/perf.data"
  --
  "${BINARY}"
  "${COMBO}"
)

echo "[perf] running: ${RECORD_CMD[*]}"
RECORD_RC=0
"${RECORD_CMD[@]}" > "${OUT_DIR}/target.stdout.log" 2>&1 || RECORD_RC=$?

if [[ ! -s "${OUT_DIR}/perf.data" ]]; then
  echo "error: ${OUT_DIR}/perf.data missing or empty; skip perf report" >&2
  exit "${RECORD_RC}"
fi

echo "[perf] writing symbol report..."
perf report -i "${OUT_DIR}/perf.data" --no-children --sort symbol --stdio \
  > "${OUT_DIR}/perf.report.top_symbols.txt"

echo "[perf] writing caller-oriented call graph (text)..."
perf report -i "${OUT_DIR}/perf.data" -g graph,0.5,caller,function --stdio \
  > "${OUT_DIR}/perf.report.callgraph.txt"

if [[ "$DO_STAT" -eq 1 ]]; then
  echo "[perf] perf stat (second full binary run; counters only while stage3 enables via INSITUANN_PERF_CTL)..."
  STAT_FIFO="${OUT_DIR}/perf_ctl.stat.fifo"
  rm -f "$STAT_FIFO"
  mkfifo "$STAT_FIFO"
  export INSITUANN_PERF_CTL="$STAT_FIFO"
  set +e
  perf stat \
    -e cycles,instructions,L1-dcache-load-misses,cache-misses,LLC-load-misses,branch-misses \
    --control=fifo:"$STAT_FIFO" \
    -o "${OUT_DIR}/perf.stat.txt" -- \
    "${BINARY}" "${COMBO}"
  STAT_EC=$?
  set -e
  unset INSITUANN_PERF_CTL
  rm -f "$STAT_FIFO"
  if [[ "$STAT_EC" -ne 0 ]]; then
    echo "warning: perf stat exited ${STAT_EC} (see ${OUT_DIR}/target.stdout if needed)" >&2
  fi
fi

echo "[perf] done."
echo "  ${OUT_DIR}/perf.data"
echo "  ${OUT_DIR}/perf.report.top_symbols.txt"
echo "  ${OUT_DIR}/perf.report.callgraph.txt"
echo "  ${OUT_DIR}/target.stdout.log"
if [[ "$DO_STAT" -eq 1 ]]; then
  echo "  ${OUT_DIR}/perf.stat.txt"
fi

exit "${RECORD_RC}"
