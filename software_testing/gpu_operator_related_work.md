# GPU 算子测试、性能评估与算子选择相关顶会工作记录

本文档记录 2020 年以后与 GPU 算子测试、性能调优、tensor program 优化、算子组合选择相关的顶会或强会论文，供课程作业报告使用。重点关注可与 InSituANN `select_k` 算子测试和版本选择策略对比的工作。

## 1. 测试方法与有效输入生成

| 工作 | 会议 | 年份 | 核心思想 | 与本作业的关系 |
|------|------|------|----------|----------------|
| NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers | ASPLOS | 2023 | 使用轻量 operator specification 生成合法 DNN 计算图，并对深度学习编译器/运行时做差分测试。 | 可作为本作业的主要测试方法对比对象。它关注 operator/API 级合法输入生成，但不建模 GPU `select_k` 的 thread-block-global 层级规约结构。 |
| NeuRI: Diversifying DNN Generation via Inductive Rule Inference | ESEC/FSE | 2023 | 自动推断 DNN operator 的合法约束，生成更多有效测试用例。 | 可作为软件工程顶会测试工作对比。它解决输入合法性和多样性问题，但不处理 GPU kernel 内部层级规约 oracle，也不研究版本选择。 |

参考链接：

- NNSmith: https://dblp.org/rec/conf/asplos/LiuLRTLPZ23
- NNSmith PDF: https://lingming.cs.illinois.edu/publications/asplos2023.pdf
- NeuRI PDF: https://lingming.cs.illinois.edu/publications/fse2023c.pdf

## 2. 性能搜索、自动调优与最优算子/调度选择

| 工作 | 会议 | 年份 | 核心思想 | 与 `select_k` 版本选择的关系 |
|------|------|------|----------|------------------------------|
| Ansor: Generating High-Performance Tensor Programs for Deep Learning | OSDI | 2020 | 使用层次化搜索空间、evolutionary search 和 learned cost model 自动生成高性能 tensor programs。 | 可作为“搜索最优实现”的经典基线。它面向通用 tensor operator scheduling，而本作业可聚焦手写 GPU `select_k` 多版本选择。 |
| Rammer: Enabling Holistic Deep Learning Compiler Optimizations with rTasks | OSDI | 2020 | 同时利用 inter-operator 和 intra-operator parallelism，整体提升 DNN workload 在 GPU/加速器上的执行效率。 | 可作为“算子间和算子内并行协同优化”的背景。`select_k` 侧重单算子内部层级规约和版本 dispatch。 |
| ROLLER: Fast and Efficient Tensor Compilation for Deep Learning | OSDI | 2022 | 将 DNN operator 视为数据处理流水线，根据硬件 memory hierarchy 快速生成高性能实现。 | 和本作业的 GPU 层级结构高度相关。可对比其自动编译目标与本作业的有限测试驱动 selector。 |
| DietCode: Automatic Optimization for Dynamic Tensor Programs | MLSys | 2022 | 针对 dynamic shape，减少 auto-scheduling 搜索成本，并在动态形状下取得较好性能。 | 可作为动态输入范围优化的对比。`select_k` 的 `len/k/batch` 也可看作动态参数空间。 |
| TensorIR: An Abstraction for Automatic Tensorized Program Optimization | ASPLOS | 2023 | 提供 tensorized program IR，支持面向硬件 tensor primitives 的自动优化。 | 可作为“表达和搜索张量算子优化空间”的对比。本作业不发明 IR，而是对已有 CUDA 版本进行测试和选择。 |
| Heron: Automatically Constrained High-Performance Library Generation for Deep Learning Accelerators | ASPLOS | 2023 | 自动生成带约束的高性能 DLA/tensor library，实现受约束搜索空间剪枝。 | 和本作业的“有效参数空间约束”类似。`select_k` 可用 GPU 边界约束缩小测试空间。 |
| Welder: Scheduling Deep Learning Memory Access via Tile-graph | OSDI | 2023 | 通过 tile-level fusion 和 memory access scheduling 优化 DNN 算子内存访问。 | 可作为 memory hierarchy 与 tile 组合优化的对比。`select_k` 可重点测试 block/global merge 的 memory traffic 和性能拐点。 |
| MonoNN: Enabling a New Monolithic Optimization Space for Neural Network Inference Tasks on Modern GPU-Centric Architectures | OSDI | 2024 | 将常见静态 NN inference task 放入单个 GPU kernel，探索 monolithic optimization space，并做 group tuning。 | 可作为“跨算子组合/融合优化”的最新顶会对比。本作业聚焦单个 `select_k` 算子的多版本选择。 |
| Ladder: Enabling Efficient Low-Precision Deep Learning Computing through Hardware-aware Tensor Transformation | OSDI | 2024 | 通过硬件感知 tensor transformation 和 scheduling primitives 优化低精度算子。 | 可作为 dtype/layout 相关优化对比。本作业可测试 fp32/fp16 或不同 layout 下 selector 是否稳定。 |
| Mirage: A Multi-Level Superoptimizer for Tensor Programs | OSDI | 2025 | 使用 `kernel / thread block / thread` 多层级 `muGraphs` 搜索 tensor program 优化，并用概率等价验证保证语义一致。 | 与本作业最贴近 GPU 层级结构。可对比 Mirage 的多层级 superoptimization，本作业则提出面向 `select_k` 的层级规约测试和有限测试驱动版本选择。 |

参考链接：

- Ansor OSDI 2020: https://www.usenix.org/conference/osdi20/presentation/zheng
- Ansor DBLP: https://dblp.org/rec/conf/osdi/ZhengJSWYHWYZSG20.html
- ROLLER OSDI 2022 PDF: https://www.asafcidon.com/uploads/5/9/7/0/59701649/osdi22-zhu.pdf
- DietCode MLSys 2022: https://mlsys.org/virtual/2022/oral/2175
- TensorIR ASPLOS 2023: https://dblp.dagstuhl.de/rec/conf/asplos/FengHJLSLYZY0C23.html
- Heron ASPLOS 2023: https://www.sigplan.org/OpenTOC/asplos23-3.html
- Welder OSDI 2023 PDF: https://www.usenix.org/system/files/osdi23-shi.pdf
- MonoNN OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/zhuang
- Ladder OSDI 2024: https://www.usenix.org/conference/osdi24/presentation/wang-lei
- Mirage OSDI 2025: https://www.usenix.org/conference/osdi25/presentation/wu-mengdi

## 3. 对本作业的启发

这些工作大多解决以下问题之一：

- 如何生成合法、多样的算子或计算图测试输入。
- 如何搜索高性能 tensor program 或调度。
- 如何在大搜索空间中剪枝并选择高性能实现。
- 如何利用 GPU memory hierarchy、thread block、tensor primitive 等硬件结构。

但它们通常没有直接回答本作业关注的问题：

```text
给定多个手写 GPU select_k 实现版本，
如何用有限测试判断每个版本在哪些 len/k/batch 范围内正确且高效，
并生成一个可靠的版本选择策略？
```

因此，本作业可以定位为：

```text
面向 GPU Select-K 算子的有限测试驱动版本选择方法。
```

与上述顶会工作的差异：

- 相比 NNSmith/NeuRI：本文不是只在 operator API 层做最终输出差分测试，而是针对 `select_k` 的 thread-block-global 层级规约建立分层 oracle。
- 相比 Ansor/Roller/TensorIR/Welder：本文不是自动生成 tensor program，而是对已有 CUDA 算子版本做 correctness + performance 联合测试，并输出适用范围。
- 相比 MonoNN/Ladder/Mirage：本文不追求通用 tensor superoptimization，而是在课程作业规模内聚焦一个高风险算子 `select_k`，用有限测试建立 capability map 和 dispatch rule。

## 4. 可写入报告的研究问题

```text
RQ1: 结构化有限测试集能否比随机测试更有效覆盖 GPU Select-K 的错误边界？
RQ2: thread-block-global 分层 oracle 能否发现最终输出差分测试难以定位的规约错误？
RQ3: 有限测试驱动生成的 selector 与 exhaustive oracle 相比，performance regret 有多大？
RQ4: selector 在未参与调优的 holdout len/k/batch 参数上是否仍然有效？
```

## 5. 建议对比基线

```text
B1 Random Sampling:
随机抽取 len/k/batch 参数组合。

B2 Boundary-only Sampling:
只测试 32/64/128/256/512 等 GPU 结构边界附近参数。

B3 Exhaustive Grid:
密集扫描全部参数组合，作为 oracle，但测试成本最高。

B4 Existing Static Selector:
项目当前默认版本或固定版本。

Ours:
真实工作负载点 + GPU 结构边界点 + 分层随机点 + crossover verification。
```

## 6. 建议评价指标

```text
test_cost = 执行的参数组合数量
failure_detection_rate = 发现错误配置的比例
selector_accuracy = 是否选择 exhaustive oracle 中的最优版本
performance_regret = selected_latency / oracle_best_latency - 1
speedup_vs_static = static_latency / selected_latency
valid_range_coverage = 能明确声明 work 的参数范围比例
topk_overlap = GPU 与 CPU oracle 的 Top-K 集合重合率
```
