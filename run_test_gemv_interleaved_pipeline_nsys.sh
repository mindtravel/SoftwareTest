#!/usr/bin/env bash
# 使用 Nsight Systems (nsys) 采集 test_gemv_interleaved_pipeline，时间线含 NVTX + CUDA API + OS 线程
# 依赖：CUDA 工具链中的 nsys；可执行文件需带 NVTX（默认 INSITUANN_USE_NVTX=ON）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
EXE="${BUILD_DIR}/unit_tests/test_gemv_interleaved/test_gemv_interleaved_pipeline"
# 报告文件名带时间戳，避免覆盖；NSYS_REPORT_OUT 为路径前缀（不含扩展名）
TS="$(date +%Y%m%d_%H%M%S)"
if [[ -n "${NSYS_REPORT_OUT:-}" ]]; then
    OUT="${NSYS_REPORT_OUT}_${TS}"
else
    OUT="${SCRIPT_DIR}/nsight_reports/gemv_interleaved_pipeline_${TS}"
fi

if [[ ! -x "$EXE" ]]; then
    echo "未找到可执行文件: $EXE"
    echo "请先编译: cd \"$SCRIPT_DIR\" && ./make_all.sh --test   # 或仅 make test_gemv_interleaved_pipeline"
    exit 1
fi
if ! command -v nsys &>/dev/null; then
    echo "未找到 nsys，请将 CUDA Nsight Systems 加入 PATH（通常在 \${CUDA_HOME}/NsightSystems/bin 或 /usr/local/cuda/NsightSystems/bin）"
    exit 1
fi

mkdir -p "$(dirname "$OUT")"
echo "输出前缀: $OUT（将生成 .nsys-rep，可用 nsys-ui 打开）"
echo "trace: cuda,nvtx,osrt（可用环境变量 NSYS_TRACE 覆盖）"
TRACE="${NSYS_TRACE:-cuda,nvtx,osrt}"

exec nsys profile \
    --trace="$TRACE" \
    --output "$OUT" \
    --force-overwrite true \
    "$EXE" "$@"
