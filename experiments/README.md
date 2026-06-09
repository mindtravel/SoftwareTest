# Experiments

本目录用于探索 InSituANN 主线之外的新 idea。这里的代码可以复用核心库和 `tests/common/` 工具，但默认不代表稳定接口、论文主实验或回归测试。

## 定位

| 路径 | 职责 |
|------|------|
| `experiments/01_*` 到 `06_*` | 探索性实验源码和局部说明 |
| `experiments/common/` | 探索实验共用 helper |
| `experiments/bin/` | 本地编译产物，忽略 |
| `experiments/outputs/` | 本地中间输出，忽略 |
| `experiments/results/` | 本地分析结果，忽略 |
| `experiments/plots/` | 本地图，默认忽略；需要沉淀到论文时搬到 `bishe/01_experiments/figures/` |

`bishe/` 是毕业设计/论文实验材料；`tests/` 是测试实现；`experiments/` 是探索区。不要把这里的结论直接写成当前系统事实，除非已经迁移到核心代码、单测和正式实验文档。

## 当前实验

| 编号 | 目标 | 入口 |
|------|------|------|
| `01_gt_cluster_rank` | 分析 ground truth neighbor 所属 cluster rank | `exp_gt_cluster_rank` |
| `02_neighbor_dispersion` | 分析 GT neighbor 分散情况 | `exp_neighbor_dispersion` |
| `03_cluster_edge_vectors` | 分析 cluster 边界/edge vector 结构 | `exp_cluster_edge_vectors` |
| `04_external_neighbor_routing` | 预计算跨 cluster external-neighbor route 信号 | `exp_external_neighbor_routing` |
| `05_routed_bucket_coverage` | 验证 routed bucket selection 覆盖 GT bucket 的能力 | `exp_routed_bucket_coverage` |
| `06_correct_route_features` | 分析包含正确 one-hop route 的 seed vector 特征 | `exp_correct_route_features` |

## 构建

先按根 README 配置环境和 build：

```bash
source scripts/env/activate_insituann_conda.sh
source scripts/env/configure_insituann_build.sh
configure_insituann_build "$PWD" "$PWD/build"
```

构建单个实验：

```bash
cmake --build build --target exp_external_neighbor_routing -j 4
cmake --build build --target exp_routed_bucket_coverage -j 4
cmake --build build --target exp_correct_route_features -j 4
```

可执行文件输出到 `experiments/bin/`。

## 运行约定

建议在仓库根目录运行，并显式设置仓库根：

```bash
export INSITUANN_REPO_ROOT="$PWD"
./experiments/bin/exp_external_neighbor_routing 10M 131072 64 128 10000 10 1
```

04/05/06 有依赖关系：

```text
04_external_neighbor_routing
  -> point_next_cluster_i32.bin / point_external_rank_i32.bin
  -> 05_routed_bucket_coverage
  -> 06_correct_route_features
```

## 结果策略

- `bin/`、`outputs/`、`results/`、`plots/` 默认忽略，不作为稳定产物。
- 如果某个探索结果要进入论文/毕设，先把结论写成 README/REPORT，再把最终图表或清洗数据搬到 `bishe/01_experiments/figures/` 或 `processed/`。
- 大型中间文件不要提交；报告中记录命令、commit、数据规模、关键指标和原始输出路径。

## 新增实验规范

1. 新实验目录使用编号前缀：`07_short_name/`。
2. 每个实验至少包含 `README.md`，写清楚目的、输入依赖、运行命令、输出文件。
3. CMake target 使用 `exp_<short_name>` 命名。
4. 输出写到 `experiments/outputs/<experiment_name>/...`。
5. 如果实验逻辑变成稳定功能，需要迁移到核心代码并补 `tests/`，不要长期只留在 `experiments/`。
