#!/usr/bin/env bash
set -euo pipefail

# Compile Rummy `overall_billion` in official recommended Docker image.
# Notes:
# - Official image `goldensea/faiss-gpu:v2` may not include nvcc itself.
# - We mount host CUDA toolkit into container and compile with CUDA arch.

RUMMY_ROOT="${RUMMY_ROOT:-/home/diy/lzx/Rummy}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/home/diy/lzx}"
DATA_ROOT="${DATA_ROOT:-/data}"
DOCKER_IMAGE="${DOCKER_IMAGE:-goldensea/faiss-gpu:v2}"
CUDA_MOUNT="${CUDA_MOUNT:-/usr/local/cuda-12.6}"
CUDA_ARCH="${CUDA_ARCH:-86}" # RTX A6000
BUILD_DIR_NAME="${BUILD_DIR_NAME:-build_docker_official}"

if [[ ! -d "$RUMMY_ROOT" ]]; then
  echo "[compile_rummy_official_docker] RUMMY_ROOT not found: $RUMMY_ROOT" >&2
  exit 2
fi

if [[ ! -d "$CUDA_MOUNT" ]]; then
  echo "[compile_rummy_official_docker] CUDA_MOUNT not found: $CUDA_MOUNT" >&2
  exit 2
fi

echo "========================================"
echo "[compile_rummy_official_docker] image=$DOCKER_IMAGE"
echo "[compile_rummy_official_docker] rummy=$RUMMY_ROOT"
echo "[compile_rummy_official_docker] cuda_mount=$CUDA_MOUNT"
echo "[compile_rummy_official_docker] cuda_arch=$CUDA_ARCH"
echo "========================================"

docker run --rm --gpus all --network=host --ipc=host \
  -u "$(id -u):$(id -g)" \
  -v "$WORKSPACE_ROOT:/workspace" \
  -v "$DATA_ROOT:/data" \
  -v "$CUDA_MOUNT:/usr/local/cuda" \
  "$DOCKER_IMAGE" bash -lc "
    set -euo pipefail
    export PATH=/usr/local/cuda/bin:\$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}
    cd /workspace/Rummy
    cmake -B ${BUILD_DIR_NAME} . \
      -DBLA_VENDOR=Intel10_64_dyn \
      -DFAISS_ENABLE_GPU=ON \
      -DFAISS_ENABLE_PYTHON=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
      -DCUDAToolkit_ROOT=/usr/local/cuda
    make -C ${BUILD_DIR_NAME} -j overall_billion
    ls -la /workspace/Rummy/${BUILD_DIR_NAME}/eval/overall_billion
  "

echo "[compile_rummy_official_docker] done"
