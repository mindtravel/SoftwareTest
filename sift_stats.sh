cd /home/diy/lzx/InSituANN
./make_all.sh --tool

# 2. 运行（注意路径）
./build/tools/ivf_stats/ivf_stats --size 10M --n-clusters 1024

# 3. 画图（根据实际输出目录调整）
python3 unit_tests/test_stats/plot_residuals.py \
    ./experiments/results/sift1m_n10000000_k1024_l2_i10_nocache/residuals.csv \
    ./experiments/results/sift1m_n10000000_k1024_l2_i10_nocache/stats.csv
