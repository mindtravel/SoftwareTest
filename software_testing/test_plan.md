# InSituANN 向量检索与规约算子测试计划

## 目标

本测试计划服务《软件测试导论》课程作业。测试对象不是完整系统的所有工程细节，而是从 InSituANN 向量数据库系统中抽取一条高价值测试链路：

```text
ANN 检索召回率
  -> 确定型 Top-K / Select-K 规约正确性
  -> 概率型分层规约正确性
  -> 概率型分层规约性能测试
```

核心问题是：在有限测试预算下，判断一个 GPU Top-K / Select-K 策略在什么维度范围、什么数据分布和什么分层保留参数下是正确、稳定且性能优秀的。

## 被测系统抽象

InSituANN 的向量检索链路可抽象为：

```text
query vectors
  -> approximate candidate generation
  -> distance / score computation
  -> Top-K / Select-K reduction
  -> recall and latency output
```

本作业重点关注最后两层：召回率评价与 Top-K 规约算子。规约策略分为两类：

| 类型 | 代表策略 | 测试判定 |
|------|----------|----------|
| 确定型规约 | cuVS exact select-k、warpsort native strategy | 必须与 oracle 严格一致 |
| 概率型规约 | thread keep -> block keep -> global keep | 允许丢候选，但必须量化 recall 损失和性能收益 |

## 测试范围

### 1. 近似最近邻检索的召回率计算

目标：验证系统级检索质量指标是否计算正确，并为后续算子测试提供应用背景。

测试内容：

- 使用 ground truth 或 exact search 作为 oracle。
- 计算 recall@k、intersection ratio 和 rank-sensitive 指标。
- 覆盖不同 batch size、top-k、查询分布和数据集规模。
- 检查 recall 与 latency / throughput 的关系。
- 对比 Faiss、cuVS 和 ann-benchmarks 的召回判定口径，说明单纯 idx 交集和单纯距离阈值的偏差来源。
- 使用精确重算 oracle：对 ANN 输出的每个候选 id，重新用原始 query/base vector 计算真实距离，再判断其是否落在合法 top-k 或 tie boundary 内。

现有库的召回判定口径对比：

| 来源 | 口径 | 风险 | 本文处理 |
|------|------|------|----------|
| Faiss | idx 交集 | 低估 | 精确重算 |
| cuVS | idx 或距离 | 高估 | 精确重算 |
| ann-benchmarks | 距离阈值 | 高估 | 精确重算 |
| 本文 | 重算距离 | 成本更高 | 接受 |

Faiss 的 `eval_intersection` / `R@k` 主要比较返回 idx 与 ground truth idx 的交集，代表位置包括 `../faiss/tests/test_index_accuracy.py` 和 `../faiss/contrib/evaluation.py`。cuVS 的 Python 测试使用 idx 交集，C++ `eval_neighbours` 允许 `idx 相等 || dist 近似相等`，代表位置包括 `../cuvs/python/cuvs/cuvs/tests/ann_utils.py` 和 `../cuvs/cpp/tests/neighbors/ann_utils.cuh`。ann-benchmarks 在 `../ann-benchmarks/ann_benchmarks/plotting/metrics.py` 中用返回距离和第 k 个真实近邻距离做阈值比较，`epsilon` 指标用 `(1 + epsilon)` 放宽。

核心指标：

```text
recall@k = |ANN_topk ∩ oracle_topk| / k
recomputed_recall@k
distance_boundary
latency_ms
throughput_qps
```

### 2. 确定型规约算子的正确性测试

目标：验证 exact Top-K / Select-K 策略是否与 oracle 等价。

测试内容：

- 使用 cuVS exact select-k 或 CPU sort/top-k 作为 oracle。
- 测试 warpsort native 等确定型策略。
- 覆盖 batch size、reduction length、k 和 value distribution。
- 重点覆盖重复值、near-tie、极值、尾部长度、非整 tile 边界。
- 参考 cuVS / Faiss 对 Top-K 结果的工程判定口径：距离序列允许小浮点误差，tie group 内允许 idx 顺序或同距离候选不同。
- 在 cuVS / Faiss 风格容差之外增加 source-consistency check，逐项回查 `out_dist == input_dist[row][out_idx]`，防止规约中 key/value 通道脱配。

核心指标：

```text
exact_match
max_abs_error
mismatch_count
index_set_match
source_consistency
duplicate_index_count
```

判定标准：确定型策略默认要求 `exact_match = true`。若存在 tie，需要明确 value-set 等价或 index tie-break 规则。对于不承诺稳定 tie-break 的接口，允许采用 Faiss 的 tie group 放宽或 cuVS 的 `idx 相等 || dist 近似相等` 思路，但不能只检查距离序列或 recall；每个输出 `(idx, dist)` 必须在原始输入距离表中自洽，同一 query 内不能重复输出 idx。`software_testing/faiss规约算子测试.md`、`software_testing/cuvs规约算子测试.md` 和 `software_testing/experiments/reference_demos/faiss_reduce_evaluator_demo.py` 作为该部分测试预言设计依据。

### 3. 概率型规约算子的正确性测试

目标：研究分层候选保留策略何时丢掉真实 Top-K，并区分 CUDA 实现错误和策略本身损失。

参考 Kimi Agent 调研中的 NNSmith / Predoo / 概率 Top-K 思路，本部分采用两层 oracle：

| 层次 | Oracle | 判定对象 | 失败含义 |
|------|--------|----------|----------|
| 实现正确性 | CPU tiered policy | GPU tiered 是否忠实实现该策略 | CUDA 实现错误或 CPU 复现未对齐 |
| 算法质量 | exact top-k oracle | tiered 相对精确 Top-K 的召回质量 | 概率型截断策略本身损失 |

当前落地策略形态：

```text
4 warp per row
  -> each warp keeps thread_topk candidates
  -> warp 0 merges 4 * thread_topk candidates
  -> final global_k
```

测试内容：

- 将 GPU tiered 与 CPU tiered policy 做 differential testing。
- 将 tiered 输出与 exact oracle 做 recall / missing count 质量评估。
- 构造 thread/block/global 结构化 adversarial distributions。
- 统计候选丢失发生的输入区域和参数边界。
- 扫描不同 `thread_topk` 的正确性和质量损失。

核心指标：

```text
recall_at_k
idx_recall_at_k
missing_count
source_mismatch
policy_mismatch_count
policy_match
```

实现正确性 pass 条件：

```text
source_mismatch == 0
policy_mismatch_count == 0
```

若 `recall_at_k < 1` 但上述两个指标均为 0，则判定为概率型截断策略本身的质量损失，而不是 CUDA 实现错误。

推荐数据分布：

| 分布 | 目的 |
|------|------|
| `uniform_random` | 普通随机基线 |
| `concentrated_winners` | 真 Top-K 集中在少数 thread/lane，攻击 `thread_keep` |
| `block_hotspot` | 真 Top-K 集中在单个 block，攻击 `block_keep` |
| `clustered_by_source` | 模拟 IVF source/cluster 热点 |
| `adversarial_keep_plus_one` | winner 位于 keep 阈值外一位，测试边界丢失 |
| `duplicates_and_ties` | 测试重复值和 tie-break |

当前自动化入口：

```bash
python software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py
```

默认输出：

```text
tests/results/tiered_recall/recall_tiered_expanded_all_thread_topk.csv
```

当前扩大规模实验覆盖 210 个 `tiered` 配置，所有配置均满足 `source_mismatch=0` 且 `policy_mismatch_count=0`，说明 CPU tiered policy 与 CUDA tiered 在该测试空间内完全一致。

### 4. 概率型规约算子的性能测试

目标：判断概率型策略是否真的带来性能收益，并形成策略选择依据。

测试内容：

- 比较 exact 策略与概率型策略的 latency、throughput 和 speedup。
- 扫描 batch size、reduction length、k 和 keep 参数。
- 生成 recall-latency Pareto frontier。
- 找出概率型策略优于 exact 策略的适用区域，以及不值得使用的区域。

核心指标：

```text
gpu_ms
items_per_ms
speedup_vs_exact
recall_at_k
performance_regret
pareto_frontier
```

## 实验维度

基础范围：

```text
batch_size: 8, 16, 32, 64, 128, 256, 512, 1024
len: 512, 2048, 8192, 32768, 65536, 131072, 262144
k: 8, 16, 32, 64, 128, 256, 512, 1024
```

概率型规约保留参数：

```text
thread_topk: 1, 2, 4, 8, 16, 32, 64
rows: 1, 7, 64, 128, 257, 1024
sources: 33, 127, 256, 511, 1024, 2048
local_k: 7, 8, 16, 32, 64
global_k: 4, 8, 16, 32, 64
```

课程作业实际执行时可以先选取代表性子集，避免实验规模失控。

## 自动化入口

Tiered recall / policy 一致性实验：

```bash
python software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py
```

小规模 sanity check：

```bash
python software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py --scale basic --threads 1 2 4 8
```

手动运行单个配置：

```bash
./build/tests/benchmark/select_k/test_tiered_recall 8 tiered expanded
```

## 与课程方法的映射

| 课程方法 | 本作业落点 |
|----------|------------|
| 等价类划分 | batch、len、k、数据分布、策略类型 |
| 边界值分析 | `k=1`、`k=keep+1`、非整 tile、near-tie |
| 差分测试 | GPU 策略输出与 exact oracle 对比 |
| 变形测试 | 输入平移/缩放后 Top-K index 集合应保持不变 |
| 白盒测试 | thread/block/global 分层规约风险建模 |
| 性能测试 | latency、throughput、speedup、Pareto frontier |
| 回归测试 | 固定参数复跑，比较 recall 和性能漂移 |

## 学术对比定位

正确性测试参考：

- NNSmith, ASPLOS 2023：valid test generation + differential testing。
- Predoo, ISSTA 2021：operator-level precision testing，可作为次要参考。

性能与策略选择参考：

- Ansor, OSDI 2020：tensor program search 和 cost model。
- ROLLER, OSDI 2022：硬件层级感知 tensor operator 生成。
- Mirage, OSDI 2025：kernel / block / thread 多层级优化空间。

本文差异：

- NNSmith 等工作主要关注 DL compiler/operator API 层，不建模 Top-K 规约的 thread-block-global 候选丢失。
- Ansor/ROLLER/Mirage 主要关注生成或搜索高性能实现，不直接给出概率型 Top-K 的正确性损失边界。
- 本作业把正确性、召回损失和性能收益放到同一个测试框架中评估。

## 结果记录

结果记录放入 `software_testing/results/`，至少包含：

```markdown
# YYYY-MM-DD select-k test run

- Commit:
- Machine:
- CUDA:
- Command:
- Strategy:
- Dataset/distribution:
- Parameter range:
- Correctness metrics:
- Performance metrics:
- Figures:
- Notes:
```
