#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
OUT_ROOT="${REPO_ROOT}/bishe/01_experiments/profiling/artifacts"
BIN="${REPO_ROOT}/build/tests/benchmark/ivfflat_search/test_ivfflat_search_text"
FREQ="${FREQ:-99}"
EVENT="${EVENT:-cycles:u}"
CPU_FINE_THREADS="${CPU_FINE_THREADS:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-${OUT_ROOT}/perf_text_simple_${STAMP}}"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "please run with sudo:" >&2
  echo "  sudo $0" >&2
  exit 1
fi

if [[ -f "/home/diy/miniconda3/etc/profile.d/conda.sh" ]]; then
  # sudo clears the user's shell environment; restore the same runtime used by E2E scripts.
  # shellcheck disable=SC1091
  source "/home/diy/miniconda3/etc/profile.d/conda.sh"
  conda activate insituann
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"
CTL_FIFO="${OUT_DIR}/perf_ctl.fifo"
rm -f "$CTL_FIFO"
mkfifo "$CTL_FIFO"

if [[ -n "$CPU_FINE_THREADS" ]]; then
  export INSITUANN_CPU_FINE_THREADS="$CPU_FINE_THREADS"
fi
export INSITUANN_PERF_CTL="$CTL_FIFO"

echo "[perf] out=${OUT_DIR}"
echo "[perf] event=${EVENT} freq=${FREQ}"
echo "[perf] bin=${BIN}"
echo "[perf] INSITUANN_CPU_FINE_THREADS=${INSITUANN_CPU_FINE_THREADS:-<auto>}"
echo "[perf] INSITUANN_PERF_CTL=${INSITUANN_PERF_CTL}"

perf record \
  -e "$EVENT" \
  -F "$FREQ" \
  -D -1 \
  -g \
  --call-graph dwarf \
  --control=fifo:"$CTL_FIFO" \
  -o "${OUT_DIR}/perf.data" \
  -- "$BIN" \
  > "${OUT_DIR}/target.stdout.log" 2>&1

perf report -i "${OUT_DIR}/perf.data" --no-children --sort symbol --stdio \
  > "${OUT_DIR}/perf.report.top_symbols.txt"

perf report -i "${OUT_DIR}/perf.data" -g graph,0.5,caller,function --stdio \
  > "${OUT_DIR}/perf.report.callgraph.txt"

echo "[perf] done"
echo "  ${OUT_DIR}/perf.data"
echo "  ${OUT_DIR}/perf.report.top_symbols.txt"
echo "  ${OUT_DIR}/perf.report.callgraph.txt"
echo "  ${OUT_DIR}/target.stdout.log"
