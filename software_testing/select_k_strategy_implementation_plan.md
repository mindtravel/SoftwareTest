# Select-K Strategy Implementation and Testing Plan

## 目标

本阶段目标是把 `origin/xym/new-branch-20260420` 中的分层候选保留策略引入当前 `select_k_strategy` 测试框架，并把它作为一种可测试的近似/概率 Top-K 策略。

目标策略形态：

```text
thread keep m
  -> block keep b
  -> global keep g
  -> final top-k
```

该策略可能在 thread 或 block 阶段提前丢掉真正的 Top-K 候选，因此不能按 exact Top-K 直接用 pass/fail 判断。需要同时记录正确性损失和性能收益。

## 当前状态

已完成：

- `test_select_k_strategy` 单测框架。
- `warpsort_native_k64_128_256` 具体策略接入。
- `cuvs_select_k_direct` exact baseline 接入。
- benchmark CSV 输出。
- benchmark 自动运行和出图脚本。

现有 exact baseline：

```text
cuvs_select_k_direct
```

现有小 k exact/near-exact candidate：

```text
warpsort_native_k64_128_256
```

注意：warpsort 的 capacity 不是最大 k，安全调度规则为：

```text
k <= 32  -> capacity 64
k <= 64  -> capacity 128
k <= 128 -> capacity 256
```

## 分支引入策略

远端分支：

```text
origin/xym/new-branch-20260420
```

该分支和当前主线结构差异较大，不建议直接 merge。建议只抽取最小可复现 kernel/host wrapper。

已发现相关位置：

```text
cuda/fine_screen_top_n/fine_screen_top_n.cu
cuda/fine_screen_top_n/fine_screen_top_n.cuh
cuda/fine_screen_top_n/fine_screen_top_n_stream.cu
cuda/search/ivf_search_no_lookup.cu
cuda/search/ivf_search_pipeline.cu
cuda/search/ivf_search_stages.cu
results/**/optcoarse_gpu_local256_global512_*.cu
```

下一步需要确认具体要抽取的策略实现文件。优先目标是能暴露如下接口：

```cpp
cudaError_t probabilistic_select_k(
    const float* input,
    int batch_size,
    int len,
    int k,
    float* output_vals,
    int* output_idx,
    int thread_keep,
    int block_keep,
    int global_keep,
    uint64_t seed,
    cudaStream_t stream);
```

接入位置：

```text
tests/benchmark/select_k/test_tiered_recall.cu
```

## 正确性评价指标

概率/近似策略不再只看 `pass`，需要新增以下指标：

```text
recall_at_k = selected ∩ exact_topk / k
exact_match = recall_at_k == 1.0
missing_count = k - matched_count
worst_missing_rank = exact Top-K 中被漏掉的最差 rank
max_abs_error = 输出 value 和 exact oracle 的差异
seed = 随机种子
```

CSV 建议扩展字段：

```text
strategy,batch_size,len,k,distribution,status,pass,
gpu_ms,max_abs_error,items_per_ms,
thread_keep,block_keep,global_keep,seed,
recall_at_k,exact_match,missing_count,worst_missing_rank
```

## 必须构造的数据分布

只用 uniform random 不够，因为它很难系统性暴露分层丢候选风险。需要构造以下分布。

### 1. uniform_random

普通随机输入，作为性能和随机正确性基线。

风险覆盖：

```text
一般情况吞吐
普通 recall
随机种子稳定性
```

### 2. concentrated_winners

真 Top-K 全部集中在同一个 thread/lane 负责的数据位置。

目的：

```text
测试 thread_keep 不足时是否丢候选。
```

### 3. block_hotspot

真 Top-K 全部集中在同一个 block 负责的数据范围内。

目的：

```text
测试 block_keep 不足时是否丢候选。
```

### 4. cross_block_competition

每个 block 都保留若干接近 Top-K 的候选，最终 Top-K 需要跨 block 竞争。

目的：

```text
测试 global_keep 是否不足。
```

### 5. boundary_rank

把真 winner 放在局部边界外，例如：

```text
thread_keep + 1
block_keep + 1
global_keep + 1
```

目的：

```text
直接攻击保留阈值边界。
```

### 6. descending_by_thread

按照 thread/lane 访问顺序构造递减或递增数据。

目的：

```text
测试访问模式是否导致 lane 偏置。
```

### 7. duplicates_and_ties

大量重复值和 tie。

目的：

```text
测试 Top-K value-set、index tie-break 和重复值情况下的 recall。
```

### 8. near_tie_band

Top-K 边界附近大量数值非常接近。

目的：

```text
测试边界扰动下的稳定性。
```

### 9. heavy_tail_zipf

少量极优值 + 大量普通值。

目的：

```text
模拟 ANN 距离分布中少量好候选的情况。
```

### 10. tail_length

`len` 不是 thread/block tile 的整数倍。

目的：

```text
测试尾部数据是否被漏扫。
```

## 实验维度

基础范围：

```text
batch_size: 8, 16, 32, 64, 128, 256, 512, 1024
len: 512, 2048, 8192, 32768, 65536, 131072, 262144
k: 8, 16, 32, 64, 128, 256, 512, 1024
```

保留参数：

```text
thread_keep: 1, 2, 4, 8, 16
block_keep: k, 2k, 4k, 8k
global_keep: k, 2k, 4k
```

随机性：

```text
seed: 至少 5 个 seed
```

## 图表

现有图：

```text
latency vs case
throughput vs case
```

概率策略引入后需要新增：

```text
recall-latency Pareto
recall heatmap by keep ratio
missing_count by distribution
worst_missing_rank by distribution
```

## 推荐相关论文

### Correctness / Testing

1. NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers  
   ASPLOS 2023  
   https://dblp.org/rec/conf/asplos/LiuLRTLPZ23  
   用途：operator specification + valid input generation + differential testing。

2. Predoo: Precision Testing of Deep Learning Operators  
   ISSTA 2021  
   用途：operator-level precision/correctness testing。

### GPU Top-K / Selection

3. Efficient Top-K Query Processing on Massively Parallel Hardware  
   SIGMOD 2018  
   https://dblp.org/rec/conf/sigmod/ShanbhagPM18  
   PDF: https://www.doc.ic.ac.uk/~hlgr/pdfs/MassivelyParallelTopK.pdf  
   用途：GPU Top-K 算法和性能基线。

4. Split-bucket partition: a novel execution model for top-K and selection algorithms on GPUs  
   Journal of Supercomputing 2024  
   https://link.springer.com/article/10.1007/s11227-024-06031-x  
   用途：tile/block partition + local filtering + merge 的 GPU Top-K 模型。

5. RadiK: Scalable and Optimized GPU-Parallel Radix Top-K Selection  
   arXiv 2025  
   https://arxiv.org/abs/2501.14336  
   用途：大 k GPU Top-K 选择参考。

### Approximate / Multi-stage Top-K

6. Faster Approx. Top-K: Harnessing the Full Power of Two Stages  
   arXiv 2025  
   https://arxiv.org/abs/2506.04165  
   用途：两阶段 approximate Top-K 的 recall/性能分析。

7. Approximate Top-k for Increased Parallelism  
   arXiv 2024  
   https://arxiv.org/abs/2412.04358  
   用途：bucketed approximate Top-K 和 recall/performance trade-off。

### Performance Search / GPU Hierarchy

8. Mirage: A Multi-Level Superoptimizer for Tensor Programs  
   OSDI 2025  
   https://www.usenix.org/conference/osdi25/presentation/wu-mengdi  
   用途：kernel / thread block / thread 多级 GPU 表示，和本文 thread-block-global 测试思想最贴近。

9. Ansor: Generating High-Performance Tensor Programs for Deep Learning  
   OSDI 2020  
   https://www.usenix.org/conference/osdi20/presentation/zheng  
   用途：性能搜索和 cost model 基线。

10. ROLLER: Fast and Efficient Tensor Compilation for Deep Learning  
    OSDI 2022  
    PDF: https://www.asafcidon.com/uploads/5/9/7/0/59701649/osdi22-zhu.pdf  
    用途：硬件层级感知的 tensor operator 生成。

## 写作定位

本文可以定位为：

```text
面向 GPU 分层概率 Select-K 的结构化测试与性能-召回权衡评估。
```

核心差异：

- 相比 exact GPU Top-K：本文关注可丢候选的近似分层策略。
- 相比通用 operator testing：本文引入 thread/block/global 结构化 adversarial distribution。
- 相比性能搜索工作：本文不是只找最快，而是评估 latency-recall Pareto 和丢候选边界。
