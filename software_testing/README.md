# Software Testing Coursework

本目录用于整理《软件测试导论》课程作业材料。当前作业主线已经调整为：

```text
面向向量数据库系统的检索召回与 GPU 规约算子测试
```

核心对象是 InSituANN 中的向量检索链路，以及检索链路末端使用的 Top-K / Select-K 规约算子

## 目录结构

```text
software_testing/
  README.md                              # 本说明
  report_draft.md                        # 课程报告新大纲
  test_plan.md                           # 四部分测试计划
  test_cases.md                          # 四部分测试用例设计
  gpu_operator_related_work.md           # GPU 算子测试和性能搜索相关工作
  select_k_strategy_implementation_plan.md # Select-K 策略实现和测试计划
  experiments/                           # 可复现实验入口
  results/                               # 测试运行记录和结果摘要
```

## 作业主线

本文从向量数据库系统出发，深入测试四类问题：

| 部分 | 测试对象 | 核心问题 |
|------|----------|----------|
| 1 | 近似最近邻检索 | ANN 检索结果的 recall@k 如何计算，如何作为系统级质量指标 |
| 2 | 确定型规约算子 | exact Top-K / Select-K 是否与 oracle 严格一致 |
| 3 | 概率型规约算子 | thread-block-global 分层候选保留何时丢失真实 Top-K |
| 4 | 概率型规约算子性能 | 近似策略的性能收益是否值得召回损失 |

## 工程落点

| 路径 | 职责 |
|------|------|
| `tests/benchmark/select_k/` | Select-K / tiered recall CUDA benchmark 入口 |
| `software_testing/test_plan.md` | 记录课程作业测试范围、指标和执行入口 |
| `software_testing/test_cases.md` | 记录可展示的测试用例设计 |
| `software_testing/gpu_operator_related_work.md` | 记录 NNSmith、Ansor、ROLLER、Mirage 等对比工作 |
| `software_testing/results/` | 摘录实验命令、CSV 结果、图表和结论 |

## 推荐执行入口
代码仓库链接

Tiered recall smoke：

```bash
cmake --build build --target test_tiered_recall -j 4
./build/tests/benchmark/select_k/test_tiered_recall 8 tiered basic
```

Tiered recall 扫描和汇总：

```bash
python software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py
```

自定义输出：

```bash
python software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py \
  --backend-mode all \
  --scale expanded \
  --threads 1 2 4 8 16 32 64
```

## 报告定位：

- 从向量数据库系统抽取 `ANN recall -> exact reduction -> probabilistic reduction -> performance trade-off` 的测试链路。
- 把 NNSmith 类 valid input generation 和 differential testing 思想迁移到 GPU Top-K 算子。
- 针对概率型分层规约提出 thread/block/global 结构化输入分布，测试候选截断导致的丢失风险。
- 同时输出正确性指标和性能指标，构造 recall-latency Pareto frontier，为策略选择提供依据。

## 分工
- 刘宗熹：确定题目，提出各部分创新点，搭建测试环境，完成第三部分和第四部分
- 戴思颖：查询ann-banchmarks/cuvs/faiss的recall记录方法，提出使用精确重算的方法并使用代码验证，构建了反例对比其它方法相对于我们方法的不足，并完成对应部分的报告撰写和PPT制作
- 郑允一：查询ann-banchmarks/cuvs/faiss的规约算子测试，提出使用精确重算的方法并使用代码验证，构建了反例对比其它方法相对于我们方法的不足，并完成对应部分的报告撰写和PPT制作
