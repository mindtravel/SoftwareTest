#!/bin/bash
cd /home/diy/lzx/InSituANN

# 1. 编译
./make_all.sh --tool

# 2. 运行 TEXT 10M 实验
./build/tools/ivf_stats/ivf_stats --dataset text --size 10M --n-clusters 1024

# 3. 基础统计画图
python3 unit_tests/test_stats/plot_residuals.py \
    ./experiments/results/text_n10000000_k1024_l2_i10_nocache/residuals.csv \
    ./experiments/results/text_n10000000_k1024_l2_i10_nocache/stats.csv

# 4. 方向显著性分析（批量 PCA + 可视化）
python3 unit_tests/test_stats/analyze_cluster_directions.py \
    ./experiments/results/text_n10000000_k1024_l2_i10_nocache/residuals_vec.bin
