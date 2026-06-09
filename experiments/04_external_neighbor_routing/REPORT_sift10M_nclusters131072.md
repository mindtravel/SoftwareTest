# External Neighbor Routing Pre-Experiment Report

## 1. 实验背景

本实验用于判断 routed IVF 是否有足够的数据结构基础。

核心问题有两个：

1. 对每个 database vector `x`，最近的跨 IVF cluster 近邻 `y_ext(x)` 是否足够近？
2. 对每个 IVF cluster，它内部点的 `next_cluster = c(y_ext)` 会分散到多少个其他 cluster？

如果跨簇近邻普遍很远，或者 next cluster 分布几乎和 bucket 内点数一样分散，那么后续 routed search 的 segment / routing table 设计收益会比较弱。

如果跨簇近邻很近，并且每个 bucket 的 next cluster 数量远小于 bucket size，说明可以考虑为每个 bucket 建立有限数量的 routing segment。

## 2. 实验实现

实验入口：

```bash
experiments/bin/exp_external_neighbor_routing
```

源码位置：

```text
experiments/04_external_neighbor_routing/main.cu
```

绘图脚本：

```text
experiments/04_external_neighbor_routing/plot.py
```

实验复用 insituann 内部 IVF 实现，而不是 Faiss：

- `ClusterDataset::init_with_kmeans(...)` 构建 IVF 聚类。
- `dataset.reordered_data` 作为 compact row-major base vectors。
- `ivfflat_prepare(&ctx)` 只执行一次。
- 每个 batch 复用同一个 `IVFSearchCtx`，只重复执行 Stage1 / Stage2 / Stage3。
- 每个 batch 的查询向量直接指向 `dataset.reordered_data + batch_start * dim`，没有把 base 整体复制成 query。

当前实现已经避免了早期版本的问题：

- 不再每个 batch 调一次 public `ivfflat_search(...)`。
- 不再每个 batch 重复 prepare。
- 不再每个 batch 重复上传 cluster centers。
- 不再每个 batch 重复分配 Stage scratch。
- SearchBenchmark 改为显式 `benchmark_mode` 控制，预实验使用 time-only 模式，不计算 recall、不写 results JSON。

## 3. 本次运行配置

实际运行命令：

```bash
LD_LIBRARY_PATH=/home/diy/miniconda3/envs/insituann/lib:$LD_LIBRARY_PATH \
../experiments/bin/exp_external_neighbor_routing 10M 131072 1024 10 10000 10 1
```

参数含义：

| 参数 | 值 | 含义 |
|---|---:|---|
| `size` | `10M` | 使用 SIFT base 前 1000 万个向量 |
| `n_clusters` | `131072` | IVF cluster 数，也就是 `nlist` |
| `nprobe` | `1024` | 每个 query 粗筛搜索 1024 个 cluster |
| `max_external_k` | `10` | 在返回近邻列表中最多检查 top-10 来找第一个跨簇近邻 |
| `batch_size` | `10000` | 每批用 10000 个 base vector 做 self-query |
| `kmeans_iters` | `10` | KMeans 迭代次数 |

输出目录：

```text
experiments/outputs/04_external_neighbor_routing/sift_10M_nclusters131072/
```

绘图目录：

```text
experiments/plots/04_external_neighbor_routing/
```

生成的图：

```text
sift_10M_nclusters131072_rho_cdf.png
sift_10M_nclusters131072_found_by_k.png
sift_10M_nclusters131072_topL_coverage.png
sift_10M_nclusters131072_next_count_cdf.png
sift_10M_nclusters131072_next_count_vs_bucket_size.png
```

## 4. 核心结果

### 4.1 运行耗时

`summary.csv` 记录：

```text
scan_ms = 1.11628e+06 ms
```

约等于：

```text
1116.28 s = 18.60 min
```

这里的 scan time 包括对 1000 万个 base vector 做 self-query、找最近跨簇近邻、统计 next cluster 分布等。

### 4.2 external found rate

本次 `max_external_k = 10`，搜索返回 `search_k = max_external_k + 1 = 11`，主要是为了容纳 self hit。

结果：

| K | found | found rate |
|---:|---:|---:|
| 8 | 9,881,931 | 98.8193% |
| 16 | 9,933,939 | 99.3394% |
| 32 | 9,933,939 | 99.3394% |
| 64 | 9,933,939 | 99.3394% |
| 128 | 9,933,939 | 99.3394% |

需要注意：由于本次 `max_external_k = 10`，`K=16/32/64/128` 这几行并不是更深搜索的真实结果，而是当前脚本固定输出阈值导致的饱和值。它们应理解为 `found@<=11` 的结果，而不是实际 `found@128`。

更准确地说：

```text
本次实验有效搜索深度约为 top-11，其中 99.34% 的点找到了跨簇近邻。
```

这个信号很强。说明在 `M=131072, nprobe=1024` 下，绝大多数点的近邻列表中很快就出现其他 cluster 的点。

### 4.3 最近跨簇近邻 rank

`external_rank` 分布：

| metric | value |
|---|---:|
| mean | 2.477 |
| p50 | 2 |
| p90 | 3 |
| p95 | 4 |
| p99 | 7 |
| max | 11 |

解释：

- 中位数为 2，说明典型点的第 2 个有效近邻就已经跨 cluster。
- p90 为 3，说明 90% 的 found 点在前 3 个近邻内找到跨簇近邻。
- p95 为 4，说明 95% 的 found 点在前 4 个近邻内找到跨簇近邻。
- p99 为 7，说明绝大多数点不需要很深的 KNN 列表。

这说明跨簇近邻不是稀有现象，而是非常靠前的局部结构。

### 4.4 最近跨簇近邻半径比例

定义：

```text
rho = r_ext / r1
```

结果：

| metric | value |
|---|---:|
| p50 | 1.000 |
| p90 | 1.086 |
| p95 | 1.164 |
| p99 | 1.851 |
| mean | 6.33e9 |
| max | 3.00e14 |

这里的 mean 和 max 不能直接解释，因为有 `r1 ≈ 0` 的重复点或近重复点，导致 ratio 被极端放大。

更可靠的是看 percentile：

- p50 = 1.0：至少一半点的最近跨簇近邻和最近邻几乎一样近。
- p90 = 1.086：90% 的 found 点中，最近跨簇近邻只比最近邻远 8.6% 以内。
- p95 = 1.164：95% 的 found 点中，只远 16.4% 以内。
- p99 = 1.851：99% 内仍然小于 2 倍。

结论：跨簇近邻在距离上很有价值，不是远处噪声点。

当前 `rho_cdf.png` 被极端 outlier 拉坏，x 轴扩展到 `1e14` 量级，导致主体区间挤在最左侧。后续应该增加 capped/log 图，例如：

```text
rho <= 5
rho <= 10
log10(rho)
```

### 4.5 每个 IVF bucket 的 next cluster 数

`next_cluster_count` 统计：

| metric | value |
|---|---:|
| mean | 53.30 |
| p50 | 54 |
| p90 | 68 |
| p95 | 72 |
| p99 | 79 |
| max | 107 |

bucket size 统计：

| metric | value |
|---|---:|
| mean | 76.29 |
| p50 | 70 |
| p90 | 113 |
| p95 | 135 |
| p99 | 200 |
| max | 553 |

解释：

- 平均每个 bucket 有约 76 个点。
- 每个 bucket 的最近跨簇 next cluster 平均落到约 53 个不同 cluster。
- p95 next cluster count 为 72。
- max 为 107。

这说明 next cluster 分布不是高度集中到少数几个方向，但也没有完全退化到“每个点一个不同 cluster”。

如果后续建立 routing segment，单 bucket 需要的候选 next cluster 数大概在几十量级，而不是一两个。

### 4.6 Top-L next cluster 覆盖率

Top-L coverage 定义：对每个 source cluster，统计其点的 `next_cluster` 计数，按频率排序后，看 Top-L next clusters 能覆盖多少点。

结果：

| Top-L | unweighted mean | weighted mean |
|---:|---:|---:|
| 1 | 7.11% | 7.82% |
| 4 | 20.04% | 21.82% |
| 8 | 31.29% | 33.62% |
| 16 | 47.03% | 49.26% |
| 32 | 71.25% | 71.43% |
| 64 | 98.92% | 98.63% |

读法：

- Top-1 覆盖不到 8%，说明不存在单一主路由方向。
- Top-16 只覆盖约一半，说明如果每个 bucket 只存 16 个 next clusters，会漏掉大量跨簇邻接结构。
- Top-32 覆盖约 71%，已经有一定可用性，但仍有明显尾部。
- Top-64 覆盖约 98.6%，几乎覆盖完整 next cluster 分布。

结论：如果基于这个实验设计 routing segment，合理起点不是 Top-1 / Top-4，而是 Top-32 或 Top-64。

### 4.7 边界点统计

边界点定义：

```text
rho = r_ext / r1 <= alpha
```

结果：

| alpha | boundary points | boundary rate | next count mean | next count p95 | Top-32 weighted cover | Top-64 weighted cover |
|---:|---:|---:|---:|---:|---:|---:|
| 1.05 | 8,442,218 | 84.42% | 48.77 | 66 | 73.14% | 99.42% |
| 1.10 | 9,074,219 | 90.74% | 50.99 | 69 | 71.93% | 99.06% |
| 1.20 | 9,539,307 | 95.39% | 52.28 | 71 | 71.59% | 98.81% |
| 1.50 | 9,758,963 | 97.59% | 52.76 | 71 | 71.61% | 98.73% |

解释：

- `rho <= 1.05` 的点已经占 84.4%，说明绝大部分点的最近跨簇近邻和最近邻几乎等距。
- 边界点过滤会略微降低 next cluster count，例如 mean 从 53.3 降到 48.8。
- 但是边界点的 Top-L 覆盖率没有发生质变：Top-32 仍然约 72%，Top-64 仍然约 99%。

结论：边界点过滤可以减少一些尾部噪声，但不会把 next cluster 分布变成“少数几个主方向”。

## 5. 图像解读

### 5.1 `found_by_k.png`

图上 found rate 在很小的 K 上就接近 1。

结合 CSV：

```text
found@8 = 98.82%
found@~11 = 99.34%
```

说明最近跨簇近邻非常靠前，跨簇邻接不是长尾现象。

### 5.2 `rho_cdf.png`

当前图不适合直接读，因为 x 轴被极端 ratio 拉到 `1e14`。这来自 `r1≈0` 的重复点或近重复点。

应该改图：

```text
1. 增加 rho capped CDF，例如 rho <= 5 或 rho <= 10
2. 增加 log10(rho) CDF
3. 单独统计 r1 == 0 或 r1 < eps 的点数
```

虽然图不好看，但 percentile 数值说明主体分布很好：p95 只有 1.164。

### 5.3 `next_count_cdf.png`

CDF 显示大多数 bucket 的 unique next cluster count 落在 40 到 75 之间。

这和 summary 一致：

```text
p50 = 54
p95 = 72
p99 = 79
```

说明 segment 数量需求比较稳定，不是少数 bucket 极端大导致平均值虚高。

### 5.4 `next_count_vs_bucket_size.png`

散点图显示：

- 小 bucket 的 next cluster count 随 bucket size 增长较快。
- bucket size 到 100 左右时，next cluster count 多数落在 40 到 90。
- 超大 bucket 反而不一定有更多 unique next clusters，很多大 bucket 落在 20 到 60。

这说明 next cluster count 并不是简单线性等于 bucket size。

一个可能解释是：大 bucket 内部更“厚”，内部点更多，最近跨簇近邻反而集中在有限边界方向；小到中等 bucket 则更容易被多个邻接 cluster 穿插。

### 5.5 `topL_coverage.png`

这是最关键的 routing table 设计图。

规律很清楚：

```text
Top-1  不够
Top-4  不够
Top-8  不够
Top-16 只覆盖约一半
Top-32 覆盖约 71%
Top-64 覆盖约 99%
```

因此，如果下一步做 routed IVF，不应该先尝试“每 cluster 只连一个最近 cluster”。更合理的设计是：

```text
每个 IVF bucket 存 Top-32 或 Top-64 个 next clusters，按 count 或距离统计排序。
```

## 6. 初步结论

本次实验给 routed IVF 一个强正信号：

1. 最近跨簇近邻非常常见。99.34% 点在很浅的 KNN 列表里找到跨簇近邻。
2. 最近跨簇近邻距离很近。`rho` 的 p90 为 1.086，p95 为 1.164。
3. next cluster 数量是几十量级。p95 为 72，p99 为 79。
4. next cluster 分布不是单主方向。Top-16 只覆盖约 49%。
5. Top-64 基本覆盖完整 next cluster 分布。weighted coverage 为 98.63%。

因此，当前数据支持 routed IVF 的结构假设，但路由粒度应是 multi-next-cluster，而不是 single pointer。

推荐的初始 routed design：

```text
per source IVF cluster:
  store Top-32 or Top-64 next clusters
  optionally store count / probability / representative radius
```

更激进的设计可以先从 Top-32 做，因为它覆盖约 71%，空间更小；追求高覆盖则用 Top-64。

## 7. 当前实验的限制

### 7.1 max_external_k 设置太小

本次 `max_external_k=10`，但输出固定包含 K=16/32/64/128，导致后几项不是严格意义上的 found@K。

需要修正：

```text
found_by_k 只输出 K <= max_external_k 的项
```

或者重新跑：

```bash
../experiments/bin/exp_external_neighbor_routing 10M 131072 1024 128 10000 10 1
```

### 7.2 rho CDF 需要处理重复点

当前 ratio 使用：

```text
rho = r_ext / max(r1, 1e-12)
```

如果 `r1` 接近 0，ratio 会异常大。

后续应该增加：

```text
r1_zero_count
r1_lt_1e-6_count
rho_capped_cdf.csv
rho_log_cdf.csv
```

### 7.3 还没有跨 M 对比

这次只跑了：

```text
M = 131072
```

但实验设计里真正需要比较：

```text
M = 4096, 16384, 65536, 131072
```

不同 M 会影响 bucket size、next cluster count、Top-L coverage 和 rho 分布。

### 7.4 当前是 database self-query

本实验回答的是 database 内部结构是否支持 routing。

如果最终 workload 是独立 query set，还需要再做 query-to-base 版本：

```text
q assigned to IVF cluster c(q)
find first base neighbor y with c(y) != c(q)
record r_ext(q), rank_ext(q), next(q)
```

## 8. 下一步建议

优先级从高到低：

1. 修 `found_by_k`，避免输出超过实际 search depth 的 K。
2. 修 `rho_cdf` 图，增加 capped/log 版本。
3. 重新跑 `max_external_k=128`，得到真实 found@128 和 rank tail。
4. 跑 M 对比：4096、16384、65536、131072。
5. 生成跨 M 汇总表：found@64、rho p50/p90/p95/p99、next count p95、Top-32/Top-64 coverage。
6. 基于 Top-32/Top-64 next cluster 设计第一版 routing segment。

## 9. 一句话结论

SIFT10M 在 `M=131072` 下的最近跨簇近邻结构非常强：跨簇近邻几乎总能在很浅 rank 找到，距离也非常接近真实最近邻；但 next cluster 分布不是单一主方向，实际 routing table 更适合每个 IVF bucket 保留几十个 next clusters，Top-32 是压缩版起点，Top-64 接近完整覆盖。
