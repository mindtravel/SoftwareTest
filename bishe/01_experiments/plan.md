# 毕设实验总计划

本文实验基于 InSituANN 原论文第 6 章组织。毕业设计版本尽量保留主要实验类型，但将数据规模控制在 100M，以适配可用计算资源和毕设周期。

## 实验目标

1. 在 100M 规模上复刻原论文端到端性能主线。
2. 对比 InSituANN、Rummy 和 Faiss-CPU。
3. 通过阶段耗时、消融和参数敏感性实验解释系统设计有效性。
4. 生成可直接写入毕业论文的图表和结论。

## 数据集

| 数据集 | 规模 | 维度 | 类型 | 备注 |
| --- | --- | --- | --- | --- |
| SIFT100M | 100M | 128 | uint8 | 图像局部特征类数据 |
| DEEP100M | 100M | 96 | float32 | 深度向量类数据 |
| TEXT100M | 100M | 100 或仓库实际维度 | float32/int8 | 文本向量类数据 |

## Baseline

| 系统 | 定位 | 说明 |
| --- | --- | --- |
| InSituANN | 本文系统 | CPU-GPU stage-aware placement，避免 query-time bulk vector transfer |
| Rummy | 异构 CPU-GPU IVF baseline | 代表已有 CPU-GPU pipeline 式大规模向量检索系统 |
| Faiss-CPU | CPU IVF baseline | 代表传统 CPU-only IVF 检索实现 |

## 实验分组

1. E1 端到端性能：对应原论文 6.2，在 100M 规模上扫描 `batch_size = 8, 256, 1024` 与各数据集的 nprobe 数据点。
2. E2 阶段耗时与瓶颈分析：对应原论文 6.3，统计 InSituANN 各阶段耗时。
3. E3 系统组件消融：对应原论文 6.4，聚焦 CPU exact fine search 优化项（不涉及 PQ/量化路径）。
4. E4 延迟分布：对应原论文 6.5，统计 batch-level latency 的 P50、P90、P99。
5. E5 参数敏感性：对应原论文 6.5，比较不同 `nlist` 下的 QPS-Recall trade-off。

## 结果文件约定

统一整理为 CSV，至少包含：

```text
experiment,system,dataset,scale,batch_size,nlist,nprobe,topk,recall_at_10,qps,latency_ms,notes
```

原始日志、单次运行 CSV、`latest.csv` 和临时 `.npz` 结果保留在本地 `raw_results/` 中，并由 Git 忽略；清洗后可直接用于画图或写论文的统一结果放在 `processed/` 中，论文可用图放在 `figures/` 中并纳入版本管理。

端到端 InSituANN 单测中，`latency_ms`/`gpu_ms` 采用 pipeline 内部 `SearchBenchmark` 返回的平均 batch 延迟；`recall_at_10` 采用 ann-benchmarks 风格的 threshold recall。

## 目录整理计划（暂不执行）

当前阶段仍有实验在跑，为避免影响进行中的任务，目录整理先记录方案，不立即迁移。后续统一按“顶层四类 + 实验名子目录”重构。

### 目标结构

```text
01_experiments/
  scripts/
    e2e_100m/
    sift_nlist/
    cpu_fine_kernel_ablation/
    cpu_fine_threading_ablation/
    cpu_fine_repr_ablation/
  raw_results/
    e2e_100m/
      insituann/
      rummy/
      faiss_cpu/
    sift_nlist/
    cpu_fine_kernel_ablation/
    cpu_fine_threading_ablation/
    cpu_fine_repr_ablation/
  processed/
    e2e_100m/
    sift_nlist/
    cpu_fine_kernel_ablation/
    cpu_fine_threading_ablation/
    cpu_fine_repr_ablation/
  figures/
    e2e_100m/
    sift_nlist/
    cpu_fine_kernel_ablation/
    cpu_fine_threading_ablation/
    cpu_fine_repr_ablation/
  configs/
    e2e_100m.csv
    sift_nlist.csv
    cpu_fine_kernel_ablation.csv
    cpu_fine_threading_ablation.csv
    cpu_fine_repr_ablation.csv
  profiling/
```

### 约束规则

1. 新实验只在对应实验名子目录读写，不再复用 `e2e` 子目录。
2. `latest.csv` 仅允许存在于对应实验目录内，禁止跨实验共享。
3. 每个实验保持 `scripts/raw_results/processed/figures` 四类产物齐全，便于复现实验流水线。
4. 运行脚本默认输出写到同名实验目录，避免“脚本在 A，结果落在 B”。

### 迁移时机与顺序

1. 等当前在跑实验结束后再迁移，避免中断。
2. 先迁 `sift_nlist`，再迁 `e2e` 与消融实验目录。
3. 迁移初期保留旧路径兼容脚本（wrapper），确认稳定后再移除旧入口。
