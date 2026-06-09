# Tiered / Tiered Fusion CUDA 测试与性能分析

本文档记录 Python 预实验迁移到现有 CUDA 后端后的测试口径。目标不是把 recall 和性能混成一个指标，而是分别回答两个问题：

1. `tiered` 是否会因为分层候选保留丢失真实 Top-K。
2. 在相同输入规模下，`tiered` / `tiered_fusion` 是否比 exact 或通用后端更快。

其中 `tiered_fusion` 被视为 `tiered` 的无损优化版本，不单独定义新的近似策略。正确性测试只在 CPU 端复现 `tiered` 的分层保留策略，然后同时检查 CUDA `tiered` 和 CUDA `tiered_fusion` 是否与该策略一致。

## 现有入口

当前工程已有 candidate Top-K 后端：

| 后端 | 位置 |
|------|------|
| `tiered` | `cuda/search/coarse/topk_reducer.cu` |
| `tiered_fusion` | `cuda/search/coarse/topk_reducer.cu` |
| backend enum | `cuda/search/coarse/topk_reducer.cuh` |
| recall 测试入口 | `tests/benchmark/select_k/test_tiered_recall.cu` |
| recall CSV 输出 | `tests/results/tiered_recall/recall.csv` |
| 性能测试入口 | `tests/benchmark/select_k/test_generalized_reduce.cu` |
| 性能 CSV 输出 | `tests/results/generalized_reduce/*.csv` |

`test_generalized_reduce` 已支持 `correctness` 和 `benchmark` 两种模式，适合继续复用性能测试。

## 正确性测试

正确性测试只关心元素是否丢失，不关心速度。

当前 recall 测试使用以下结构化 candidate 输入：

| 分布 | 目标 |
|------|------|
| `uniform_random` | 普通基线 |
| `concentrated_winners` | 攻击 thread/local keep |
| `block_hotspot` | 攻击 block/tier keep |
| `clustered_by_source` | 模拟 IVF cluster 热点 |
| `adversarial_keep_plus_one` | 测试 keep 边界 |

判定流程：

1. CPU exact oracle 对完整 candidate matrix 排序，得到 true Top-K。
2. CPU policy oracle 复现 `tiered` 的四 warp 分层保留策略，参数为 `thread_topk`。
3. CUDA `tiered` 和 `tiered_fusion` 输出 Top-K。
4. 分别计算 exact recall、严格 id recall、源数据一致性和 policy mismatch。

输出 CSV：

```text
distribution,rows,sources,local_k,global_k,thread_topk,backend,recall_at_k,idx_recall_at_k,missing_count,source_mismatch,policy_mismatch_count,policy_match,pass
```

指标含义：

- `recall_at_k`：tie-aware exact recall。只要输出 id 对应的真实距离不超过 exact Top-K 第 k 个距离阈值，就算命中。
- `idx_recall_at_k`：严格 id 交集，只作为参考；存在距离相同候选时可能低估。
- `source_mismatch`：输出 id 与输出 distance 无法在输入候选中对上，表示实现错误。
- `policy_mismatch_count`：CUDA 输出与 CPU tiered policy 不一致，表示实现错误或 CPU 复现的存储层次仍需修正。
- `recall_at_k < 1` 且 `source_mismatch=0`、`policy_mismatch_count=0`：表示策略本身因为 `thread_topk` 截断造成的概率型质量损失。

当前测试只把 `source_mismatch=0` 且 `policy_mismatch_count=0` 作为 pass。`recall_at_k` 用于量化概率型策略质量损失，不作为实现正确性的失败条件。

运行方式：

```bash
cmake --build build --target test_tiered_recall -j 4
./build/tests/benchmark/select_k/test_tiered_recall 8
```

为验证极端截断，可以分别运行 `thread_topk=1,2,4,8`。如果 `thread_topk=1` 下 `policy_mismatch_count` 仍为 0，说明 CPU 复现和 CUDA 存储层次基本对齐；此时 `missing_count` 就可以解释为策略质量损失。如果 `tiered_fusion` 出现 policy mismatch，则说明 fusion 不再是当前输入布局和参数下的无损优化，或 CPU tiered policy 的复现仍有细节未对齐。

## 性能测试

性能测试只关心运行时间，不判断元素丢失是否可接受。

建议复用 `test_generalized_reduce benchmark`，对后端分别计时：

```text
warpsort
cub_block
tiered
tiered_fusion
```

输出 CSV 建议保留现有字段：

```text
batchsize,n,k,backend,status,pass,ms
```

可以额外离线计算：

```text
speedup_vs_cub = cub_ms / backend_ms
speedup_vs_warpsort = warpsort_ms / backend_ms
```

## 分析口径

recall 和性能互不干扰：

- 正确性表回答：哪些输入分布和 keep 参数会丢真实 Top-K。
- 性能表回答：哪些规模下 `tiered` / `tiered_fusion` 更快。
- 最终报告中再做 trade-off 讨论：若某配置 recall 低，即使速度快，也只能作为近似策略；若 recall 接近 1 且速度更快，才是推荐配置。

## 最小实现顺序

1. 已新增 `test_tiered_recall.cu`，单独导出 recall CSV。
2. 已支持 `thread_topk` 命令行参数，默认值为 8。
3. 保持现有 `benchmark` 模式不变，单独导出性能 CSV。
4. 用 Python 脚本合并两个 CSV，生成 recall-latency 对照表。

课程报告阶段可以只完成 recall CSV、现有 benchmark 复用和离线分析；不需要实现新的 CUDA kernel。
