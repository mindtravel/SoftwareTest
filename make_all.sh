#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
cd "$SCRIPT_DIR"

INSITUANN_CUDA_ROOT="${INSITUANN_CUDA_ROOT:-/usr/local/cuda-12.6}"

# 想跑哪个就取消注释；想临时覆盖就直接传参数：./make_all.sh sift pq
TESTS=(
    sift
    # pq
)

RECONFIGURE=false
CLEAN=false
CLI_TESTS=()
RUN_ARGS=()
PASS_TO_BIN=false
for arg in "$@"; do
    if $PASS_TO_BIN; then
        RUN_ARGS+=("$arg")
        continue
    fi

    case "$arg" in
        --test) ;;
        --reconfigure) RECONFIGURE=true ;;
        --clean) CLEAN=true ;;
        --) PASS_TO_BIN=true ;;
        --help|-h)
            echo "用法: $0 [--reconfigure] [--clean] [sift|deep|text|pq|cmake_target ...] [-- binary_args...]"
            exit 0
            ;;
        --*) PASS_TO_BIN=true; RUN_ARGS+=("$arg") ;;
        *) CLI_TESTS+=("$arg") ;;
    esac
done

if [ ${#CLI_TESTS[@]} -gt 0 ]; then
    TESTS=("${CLI_TESTS[@]}")
fi

if $CLEAN; then
    rm -rf "$BUILD_DIR"
fi

if [ ! -f "$BUILD_DIR/CMakeCache.txt" ] || $RECONFIGURE; then
    cmake -S "$SCRIPT_DIR" -B "$BUILD_DIR" \
        -DCMAKE_C_COMPILER="${CMAKE_C_COMPILER:-/usr/bin/gcc-10}" \
        -DCMAKE_CXX_COMPILER="${CMAKE_CXX_COMPILER:-/usr/bin/g++-10}" \
        -DCMAKE_CUDA_HOST_COMPILER="${CMAKE_CUDA_HOST_COMPILER:-/usr/bin/g++-10}" \
        -DINSITUANN_CUDA_ROOT="${INSITUANN_CUDA_ROOT}" \
        -DCMAKE_CUDA_COMPILER="${CMAKE_CUDA_COMPILER:-${INSITUANN_CUDA_ROOT}/bin/nvcc}" \
        -DCUDAToolkit_ROOT="${INSITUANN_CUDA_ROOT}" \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
fi

target_of() {
    case "$1" in
        sift) echo "test_ivfflat_search_sift" ;;
        deep) echo "test_ivfflat_search_deep" ;;
        text) echo "test_ivfflat_search_text" ;;
        pq|sift_pq) echo "test_ivfpq_sift" ;;
        *) echo "$1" ;;
    esac
}

bin_of() {
    case "$1" in
        sift) echo "$BUILD_DIR/unit_tests/test_ivfflat_search/test_ivfflat_search_sift" ;;
        deep) echo "$BUILD_DIR/unit_tests/test_ivfflat_search/test_ivfflat_search_deep" ;;
        text) echo "$BUILD_DIR/unit_tests/test_ivfflat_search/test_ivfflat_search_text" ;;
        pq|sift_pq) echo "$BUILD_DIR/tests/benchmark/ivfpq_search/test_ivfpq_sift" ;;
        *) echo "$BUILD_DIR/unit_tests/test_ivfflat_search/$(target_of "$1")" ;;
    esac
}

for test_name in "${TESTS[@]}"; do
    target="$(target_of "$test_name")"
    bin="$(bin_of "$test_name")"
    echo "========================================"
    echo "[TEST] $test_name -> $target"
    echo "========================================"
    cmake --build "$BUILD_DIR" --target "$target" -j"$(nproc)"
    "$bin" "${RUN_ARGS[@]}"
done
