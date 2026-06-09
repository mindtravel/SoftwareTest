#!/bin/bash
# 编译并运行指定单测（默认 sift，可传 pq）
cd "$(dirname "$0")"

# 使用 CUDA 12.6
export PATH=/usr/local/cuda-12.6/bin:$PATH
export CUDA_HOME=/usr/local/cuda-12.6

TARGET="${1:-sift}"
shift || true
exec ./make_all.sh "$TARGET" --reconfigure "$@"
