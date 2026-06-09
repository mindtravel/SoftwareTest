# 测试用例设计

本文记录课程作业可展示的测试用例。旧版环境、CPU fine、CSV schema 等通用工程测试不再作为主线；当前用例围绕四部分展开：

```text
ANN recall 计算
确定型规约算子正确性
概率型规约算子正确性
概率型规约算子性能
```

## 覆盖矩阵

| 风险 | 覆盖方法 | 代表用例 |
|------|----------|----------|
| ANN 检索结果质量不可解释 | recall@k oracle 对比 | ST-ANN-001 到 ST-ANN-003 |
| 确定型 Top-K 策略输出错误 | 差分测试、边界值 | ST-DET-001 到 ST-DET-006 |
| 概率型规约中间层丢候选 | 结构化输入、白盒风险建模 | ST-PROB-C-001 到 ST-PROB-C-008 |
| 概率型策略只有性能无正确性保证 | recall-latency 联合评价 | ST-PROB-P-001 到 ST-PROB-P-005 |
| 多策略选择缺少依据 | Pareto frontier、performance regret | ST-PROB-P-006 到 ST-PROB-P-007 |

## 1. 近似最近邻检索召回率计算

| ID | 层级 | 测试对象 | 输入/条件 | 预期结果 | 课程方法 | 自动化入口 |
|----|------|----------|-----------|----------|----------|------------|
| ST-ANN-001 | Integration | recall@k 计算 | ANN 输出与 ground truth top-k | `recall@k = intersection / k`，无越界和重复计数 | 测试预言 | 待接入系统级 recall 测试 |
| ST-ANN-002 | Integration | exact oracle 对比 | 小规模数据，暴力 exact search 可运行 | ANN 输出 recall 与 exact oracle 一致 | 差分测试 | 待接入小规模 E2E |
| ST-ANN-003 | Benchmark | recall-latency 趋势 | 固定数据集，扫描 nprobe 或候选数 | recall 提升与 latency 增长趋势可解释 | 性能测试、关系预言 | 复用已有 benchmark CSV |
| ST-ANN-004 | Integration | 精确重算 recall oracle | ANN 输出 idx、原始 query/base vector、exact top-k 距离边界 | 对每个输出 idx 重算真实距离；允许 tie boundary 内等价候选；拒绝距离低估和 idx/dist 脱配 | 测试预言、差分测试 | 待接入系统级 recall 测试 |

## 2. 确定型规约算子的正确性测试

| ID | 层级 | 测试对象 | 输入/条件 | 预期结果 | 课程方法 | 自动化入口 |
|----|------|----------|-----------|----------|----------|------------|
| ST-DET-001 | Unit | cuVS exact baseline | uniform random，多个 batch/len/k | 输出可作为 exact oracle | 差分测试基础 | `test_select_k_strategy` |
| ST-DET-002 | Unit | warpsort native | `k <= 32/64/128` 的合法容量范围 | 与 oracle exact match | 差分测试 | `test_select_k_strategy` |
| ST-DET-003 | Unit | Top-K 边界值 | `k=8,16,32,64,128` | 无容量越界，无 `inf` 误差 | 边界值分析 | `test_select_k_strategy` |
| ST-DET-004 | Unit | 重复值和 ties | `duplicates_and_ties` 分布 | value-set 等价，tie-break 规则明确 | 等价类、测试预言 | 待扩展 distribution |
| ST-DET-005 | Unit | near-tie 输入 | Top-K 边界附近数值接近 | 不因浮点比较导致错误排序 | 边界值、数值测试 | 待扩展 distribution |
| ST-DET-006 | Unit | tail length | `len` 非 tile/block 整数倍 | 尾部元素不会漏扫 | 边界值、白盒测试 | 待扩展 distribution |
| ST-DET-007 | Unit | cuVS / Faiss 风格 tie 容差 | 同距离候选、near-tie、最后一档 tie group | 距离序列在容差内一致，非边界 tie group 的 id 集合一致，最后一档 tie 只要求合法 top-k | 测试预言、差分测试 | `faiss规约算子测试.md`、`cuvs规约算子测试.md` |
| ST-DET-008 | Unit | key/value 配对一致性 | 构造 cutoff rank 写回时 `dist` 与 `idx` 脱配的负例 | Faiss/cuVS 式宽松比较可能通过，但 source-consistency check 必须失败 | 变异测试、错误注入 | `software_testing/experiments/reference_demos/faiss_reduce_evaluator_demo.py` |

## 3. 概率型规约算子的正确性测试

| ID | 层级 | 测试对象 | 输入/条件 | 预期结果 | 课程方法 | 自动化入口 |
|----|------|----------|-----------|----------|----------|------------|
| ST-PROB-C-001 | Unit | tiered CPU/GPU policy 对齐 | expanded scale, `thread_topk={1,2,4,8,16,32,64}` | `source_mismatch=0` 且 `policy_mismatch_count=0` | 差分测试、reference implementation | `software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py` |
| ST-PROB-C-002 | Unit | 概率型规约随机基线 | `uniform_random` | 记录 recall_at_k、missing_count；若 policy/source 均匹配则不因 recall<1 fail | 差分测试 | `test_tiered_recall.cu` |
| ST-PROB-C-003 | Unit | thread_topk 风险 | `concentrated_winners` | 当多个真 winner 落在同一 warp 扫描流时暴露策略性丢失 | 白盒测试、对抗输入 | `test_tiered_recall.cu` |
| ST-PROB-C-004 | Unit | hotspot 风险 | `block_hotspot` | 当热点候选超过 `thread_topk` 时 recall 下降但 policy 仍匹配 | 白盒测试、边界值 | `test_tiered_recall.cu` |
| ST-PROB-C-005 | Unit | source/cluster 热点 | `clustered_by_source` | 模拟 IVF source 候选质量偏斜，记录最差 recall | 白盒测试、结构化输入 | `test_tiered_recall.cu` |
| ST-PROB-C-006 | Unit | keep 阈值边界 | `adversarial_keep_plus_one` | winner 位于保留边界外一位时暴露边界丢失 | 边界值分析 | `test_tiered_recall.cu` |
| ST-PROB-C-007 | Unit | ties 风险 | `duplicates_and_ties` | `idx_recall_at_k` 可低于 1，但 tie-aware `recall_at_k` 和 policy check 合理 | 等价类 | `test_tiered_recall.cu` |
| ST-PROB-C-008 | Regression | 扩大规模回归 | rows/sources/local_k/global_k 扫描 | 210 个 tiered case 全部 pass；输出 expanded CSV | 随机测试、回归测试 | `recall_tiered_expanded_all_thread_topk.csv` |

## 4. 概率型规约算子的性能测试

| ID | 层级 | 测试对象 | 输入/条件 | 预期结果 | 课程方法 | 自动化入口 |
|----|------|----------|-----------|----------|----------|------------|
| ST-PROB-P-001 | Benchmark | latency | 扫描 batch/len/k | 输出 `gpu_ms`，无异常失败 | 性能测试 | `run_select_k_strategy_benchmark.sh` |
| ST-PROB-P-002 | Benchmark | throughput | 扫描 batch/len/k | 输出 `items_per_ms`，随规模变化趋势可解释 | 性能测试 | `run_select_k_strategy_benchmark.sh` |
| ST-PROB-P-003 | Benchmark | speedup vs exact | exact 与概率型策略同参数对比 | 计算 `speedup_vs_exact` | 对比测试 | 待扩展 CSV 分析 |
| ST-PROB-P-004 | Benchmark | recall-latency trade-off | 同时记录 recall 和 latency | 生成 recall-latency Pareto frontier | 性能测试、质量测试 | 待扩展 plot |
| ST-PROB-P-005 | Benchmark | keep 参数扫描 | 扫描 `thread_keep/block_keep/global_keep` | 找到 recall 和 latency 的拐点 | 组合测试 | 待扩展参数化策略 |
| ST-PROB-P-006 | Benchmark | strategy selector | 多策略同输入比较 | 选择 latency 最低且 recall 达标的策略 | 决策表、性能回归 | 待实现 selector 评估 |
| ST-PROB-P-007 | Regression | performance regret | 与 exhaustive best 对比 | 输出 `selected_latency / oracle_best_latency - 1` | 回归测试 | 待扩展分析脚本 |

## 当前已接通用例

当前 `tests/benchmark/select_k/test_tiered_recall.cu` 已支持：

- `ST-PROB-C-001`：tiered CPU/GPU policy 对齐，扩大规模 210 个配置全部 pass。
- `ST-PROB-C-002` 到 `ST-PROB-C-007`：结构化输入分布已接入 CUDA recall 测试。
- `ST-PROB-C-008`：expanded CSV 已输出到 `tests/results/tiered_recall/recall_tiered_expanded_all_thread_topk.csv`。

## 优先实现顺序

1. 将 expanded CSV 结果写入报告第三部分，区分实现正确性和算法质量损失。
2. 增加 recall-latency Pareto 和 recall heatmap 画图。
3. 复用现有 benchmark 入口补充 `tiered` 性能 CSV。
4. 把 ANN recall 计算接入系统级小规模 E2E，用于报告第一部分。
