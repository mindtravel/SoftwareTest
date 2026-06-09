# 原论文实验与毕设实验对应关系

本文毕业设计实验以 InSituANN 原论文第 6 章为主线。原则是保留实验类型和主要参数维度，将数据规模缩小到 100M。

## 6.1 Experiment Setup

毕设保留：

- 硬件与软件环境表。
- 数据集表：SIFT100M、DEEP100M、TEXT100M。
- Baseline：InSituANN、Rummy、Faiss-CPU。

调整：

- 原论文包含 billion-scale 与 100M-scale 数据集；毕设主要使用 100M。
- 原论文中的 SPACEV/TEXT 类文本向量工作负载，在毕设中使用 TEXT100M 表示。

## 6.2 End-to-End Performance

毕设完整保留端到端实验矩阵，只缩小数据规模：

- 数据集：SIFT100M、DEEP100M、TEXT100M。
- batch size：8、256、1024。
- 指标：Recall@10、QPS、平均 batch latency。
- 曲线：Recall@10 - QPS。
- 系统：InSituANN、Rummy、Faiss-CPU。

输出图对应：

- 主输出为 9 张 `Recall@10 - QPS` 图：固定一个数据集和一个 batch size。
- 命名约定：`figure_e2e_<dataset>100m_bs<batch_size>.pdf`。
- 每张图先画 InSituANN 的 nprobe trade-off 曲线，随后叠加 Rummy 与 Faiss-CPU baseline。
- 正文可按数据集组织为 3 组，每组包含 bs=8、256、1024 三张图；附录保留完整 9 图。

## 6.3 Bottleneck Analysis

毕设保留阶段耗时分析：

- GPU coarse search。
- H2D/D2H transfer。
- CPU exact fine search 或 PQ rerank。
- runtime overhead。

缩小方式：

- 优先在 SIFT100M 和 DEEP100M 上做。
- batch size 固定为 2048；如时间允许再补 8。
- nprobe 选择低、中、高 recall 三类点。

## 6.4 Ablations

毕设保留两类消融：

1. CPU fine search 优化消融：O3 baseline、SIMD、SIMD + query tiling。
2. 后端消融：Exact-CPU、PQ-CPU、PQ-GPU。

缩小方式：

- 优先在 SIFT100M 上完成。
- batch size 使用 8 和 2048。
- 固定 Recall@10 接近 0.95 的参数点。

## 6.5 Latency Distribution and Hyperparameter Sensitivity

毕设保留：

- Latency CDF：记录 batch-level latency，统计 P50/P90/P99。
- IVF list 数敏感性：比较不同 nlist 下的 QPS-Recall。

缩小方式：

- Latency CDF 优先使用 SIFT100M。
- nlist 敏感性优先比较 32768、65536、131072。

## 写作重点

实验章节不能只陈述结果，还要回扣系统设计：

1. InSituANN 避免查询时搬移大量候选向量。
2. GPU 适合执行 dense coarse search。
3. CPU 适合在主机内存侧执行 memory-bound fine search。
4. PQ-GPU pruning 在高 recall 或小 batch 场景下减少 CPU fine search 压力。
