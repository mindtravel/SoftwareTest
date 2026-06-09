# SoftwareTest
```text
面向向量数据库系统的检索召回与 GPU 规约算子测试
```
组员：刘宗熹 戴思颖 郑允一

- GitHub: <https://github.com/mindtravel/SoftwareTest>
- 报告草稿: `software_testing/report&ppt/report_draft.md`
- 图表目录: `software_testing/report&ppt/figures/`

## 1. 环境准备

```bash
cd /workspace/lzx/SoftwareTest
bash scripts/env/install_deps.sh
bash scripts/env/setup_conda_env.sh
source scripts/env/activate_insituann_conda.sh
source scripts/env/configure_insituann_build.sh
configure_insituann_build "$PWD" "$PWD/build"
cmake --build build --target test_tiered_recall test_ivfpq_search generate_groundtruth -j 4
```

## 2. 数据集下载

本作业实际使用 `sift100m`、`deep100m`、`spacev100m`。下面的命令直接把文件放到当前代码默认读取的位置。

### 2.1 SIFT100M

```bash
mkdir -p /workspace/sift1b
wget -nc https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/query.public.10K.u8bin   -O /workspace/sift1b/query.bin
wget -nc https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/GT_100M/bigann-100M   -O /workspace/sift1b/groundtruth_100m.bin
wget --header="Range: bytes=0-12800000007"   https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin   -O /workspace/sift1b/base_100m.bin
python3 -c "import struct; f=open('/workspace/sift1b/base_100m.bin','r+b'); f.write(struct.pack('I', 100000000)); f.close()"
```

### 2.2 DEEP100M

```bash
mkdir -p /workspace/data/deep1b
wget --header="Range: bytes=0-38400000007"   https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin   -O /workspace/data/deep1b/base_100m.fbin
python3 -c "import struct; f=open('/workspace/data/deep1b/base_100m.fbin','r+b'); f.write(struct.pack('I', 100000000)); f.close()"
wget -nc https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/query.public.10K.fbin   -O /workspace/data/deep1b/query.fbin
./build/generate_groundtruth deep 100M 10000
```

说明：Yandex 公开提供的是 `1B` 全量 ground truth。这里课程实验使用 `100M` 子集，因此按本仓库工具本地重算 `100M` ground truth。

### 2.3 SPACEV100M

```bash
mkdir -p /workspace/data/spacev
wget -nc https://comp21storage.blob.core.windows.net/publiccontainer/comp21/spacev1b/query.i8bin   -O /workspace/data/spacev/query.bin
wget -nc https://comp21storage.blob.core.windows.net/publiccontainer/comp21/spacev1b/public_query_gt100.bin   -O /workspace/data/spacev/groundtruth_spacev100m.bin
wget -nc https://comp21storage.blob.core.windows.net/publiccontainer/comp21/spacev1b/spacev100m_base.i8bin   -O /workspace/data/spacev/base_100m.bin
```

## 3. 实验命令

### 3.1 ANNS recall 精确重算

确定型 oracle 实验：

```bash
software_testing/experiments/deterministic_oracle/run_deterministic_oracle_experiment.sh
```

端到端 PQ oracle 实验：

```bash
CUDA_VISIBLE_DEVICES=1 software_testing/experiments/e2e_oracle/run_pq_oracle_experiment.sh
```

### 3.2 tiered reduce 正确性实验

基础扫描：

```bash
python3 software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py
```

扩展参数扫描：

```bash
python3 software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py   --backend-mode tiered   --scale expanded   --threads 1 2 4 8 16 32 64
```

`k=20` 概率型变体实验：

```bash
python3 software_testing/experiments/tiered_recall/run_prob_k20_trials.py --skip-build
```

### 3.3 tiered reduce 性能参数扫描

```bash
CUDA_VISIBLE_DEVICES=1 /home/lzx/workspace/conda-envs/insituann/bin/python   software_testing/experiments/tiered_recall/run_topk_performance_sweep.py   --skip-build   --rows 64,256,1024,2048   --sources 64,256,1024   --local-ks 16,24,32,64,96,128,192,256   --global-ks 32,64,128,256   --thread-topks 4,6,8,12,14,16,20,24,28,32,40,48,54,64,80,96,112,128   --backend-mode tiered   --case-csv tests/results/tiered_recall/perf/topk_perf_cases_expanded.csv   --out-csv tests/results/tiered_recall/perf/topk_perf_raw_expanded.csv   --log tests/results/tiered_recall/perf/topk_perf_run_expanded.log
```

### 3.4 三类规约后端对比实验

```bash
GPU_ID=1 software_testing/experiments/tiered_recall/run_topk_backend_large_compare.sh
```

日志输出：

```text
tests/results/tiered_recall/perf/topk_backend_large_run.log
```

## 4. 画图命令

```bash
/home/lzx/workspace/conda-envs/insituann/bin/python   software_testing/experiments/tiered_recall/plot_tiered_thread_recall_throughput.py

/home/lzx/workspace/conda-envs/insituann/bin/python   software_testing/experiments/tiered_recall/plot_prob_k20_recall_by_variant.py

/home/lzx/workspace/conda-envs/insituann/bin/python   software_testing/experiments/tiered_recall/plot_topk_backend_large_compare.py
```

图默认输出到：

```text
software_testing/report&ppt/figures/
```
