# InSituANN 毕设材料

本目录用于整理基于 InSituANN 论文工作的毕业设计材料。定位不是复现他人论文，而是在本人作为论文共同第一作者并参与原创设计、实现和实验的基础上，将工作系统化整理为毕业设计论文、实验脚本、实验结果和图表。

## 目录结构

```text
bishe/
  00_paper/          # Markdown 论文初稿、提纲、个人贡献说明
  01_experiments/    # 实验计划、运行脚本、清洗结果和论文图
  02_notes/          # 论文实验拆解、实验日志、问题记录
  03_assets/         # 参考文献、论文原图等辅助材料
```

## 工作原则

1. 实验类型尽量覆盖原论文第 6 章的主线，数据规模按毕业设计资源缩小。
2. 端到端性能实验保留完整参数矩阵，只将数据规模缩小到 100M。
3. 论文写作突出本人对 InSituANN 的创造性贡献，包括系统设计、核心实现、实验分析和工程优化。
4. 端到端 baseline 包含 InSituANN、Rummy 和 Faiss-CPU。
5. 原始日志、临时 CSV 和中间结果保留在本地 `raw_results/`，默认不进 Git；清洗后的 CSV 和论文图分别放入 `processed/` 与 `figures/`。

## 实验产物策略

| 类型 | 路径 | 说明 |
|------|------|------|
| 原始 CSV、日志、临时输出 | `01_experiments/raw_results/`、`*.log`、`*.npz` | 中间结果，默认忽略 |
| 清洗后的实验数据 | `01_experiments/processed/` | 论文图表输入，可追踪 |
| PNG/PDF 图 | `01_experiments/figures/` | 论文/答辩可用产物，可追踪 |
| 运行和绘图脚本 | `01_experiments/scripts/` | 应能从清洗数据复现图表 |

## 当前计划

- `00_paper/outline.md`：毕业论文初稿结构。
- `00_paper/contribution.md`：个人创造性贡献说明。
- `01_experiments/plan.md`：论文实验缩小复刻总计划。
- `02_notes/paper_experiment_map.md`：原论文实验与毕设实验的对应关系。
