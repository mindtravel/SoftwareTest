#!/usr/bin/env bash
# Run perf record/report on IVF-Flat TEXT unit test (CPU fine path via full pipeline).
#
# Usage:
#   sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_text.sh
#   sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_text.sh --stat -- -o /path/to/text/data 100M 64 131072 10
#
# Options before '--' apply to this script; everything after '--' is passed to the test binary.
#
# Outputs under bishe/01_experiments/profiling/artifacts/perf_<timestamp>/ :
#   perf.data
#   perf.report.top_symbols.txt
#   perf.report.callgraph.txt
#   perf.stat.txt          (only if --stat)
#   target.stdout.log
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROFILING_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# profiling -> 01_experiments -> bishe -> repo root (InSituANN)
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

DEFAULT_BIN="${REPO_ROOT}/build/tests/benchmark/ivfflat_search/test_ivfflat_search_text"
FREQ=997
BINARY=""
OUT_DIR=""
DO_STAT=0
CONDA_ENV="insituann"
TEST_ARGS=()

usage() {
  cat <<'EOF'
Usage:
  sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_text.sh [options] [-- <test_binary_args>...]

Options:
  -b, --binary PATH   default: build/tests/benchmark/ivfflat_search/test_ivfflat_search_text
  -o, --out DIR       output directory (default: profiling/artifacts/perf_<timestamp>)
  -F, --freq HZ       perf sample frequency (default: 997)
      --conda-env ENV conda env to activate before running target (default: insituann)
      --stat          also run perf stat (PMC may require paranoid<=1)
  -h, --help

Examples:
  sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_text.sh
  sudo bishe/01_experiments/profiling/scripts/run_perf_ivfflat_text.sh --stat -- 100M 64 131072 10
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
    --)
      shift
      TEST_ARGS+=("$@")
      break
      ;;
    *)
      TEST_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#TEST_ARGS[@]} -eq 0 ]]; then
  TEST_ARGS=(100M)
fi

BINARY="${BINARY:-$DEFAULT_BIN}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-${PROFILING_ROOT}/artifacts/perf_${STAMP}}"

if [[ ! -x "$BINARY" ]]; then
  echo "error: binary missing or not executable: $BINARY" >&2
  echo "hint: cmake --build build --target test_ivfflat_search_text -j" >&2
  exit 1
fi

if [[ "$(id -u)" -ne 0 ]]; then
  echo "error: run as root (this script uses sudo internally only if not root)." >&2
  echo "       sudo $0 $*" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

if [[ -f "/home/diy/miniconda3/etc/profile.d/conda.sh" ]]; then
  # sudo clears most user environment variables, so make the profiling runtime
  # match the normal E2E script explicitly.
  # shellcheck disable=SC1091
  source "/home/diy/miniconda3/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
else
  echo "warning: /home/diy/miniconda3/etc/profile.d/conda.sh not found; using current environment" >&2
fi
cd "$REPO_ROOT"

PARANOID="$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo unknown)"
echo "[perf] output_dir=$OUT_DIR"
echo "[perf] binary=$BINARY"
echo "[perf] test_args=${TEST_ARGS[*]}"
echo "[perf] cwd=$(pwd)"
echo "[perf] conda_env=${CONDA_DEFAULT_ENV:-<none>}"
echo "[perf] kernel.perf_event_paranoid=$PARANOID (<=1 recommended for PMC; record -g often works at 2)"

RECORD_CMD=(
  perf
  record
  -F "${FREQ}"
  -g
  --call-graph
  dwarf
  -o "${OUT_DIR}/perf.data"
  --
  "${BINARY}"
  "${TEST_ARGS[@]}"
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
  echo "[perf] perf stat (single run, separate from sampling overhead)..."
  perf stat -e cycles,instructions,cache-misses,LLC-load-misses,branch-misses \
    -o "${OUT_DIR}/perf.stat.txt" -- \
    "${BINARY}" "${TEST_ARGS[@]}" || true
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
