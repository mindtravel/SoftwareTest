# 毕业论文初稿提纲

## 题目暂定

面向大规模向量检索的异构 CPU-GPU 原位搜索系统设计与实现

## 摘要

概述大规模近似最近邻搜索在向量数据库和检索增强生成中的需求，说明 GPU 显存容量与 PCIe 数据搬移带来的系统瓶颈。介绍 InSituANN 的核心思想：将 IVF 检索流程按硬件特征拆分，将计算密集的 coarse search 放在 GPU 上，将内存带宽受限的 fine search 留在主机内存侧原位执行，并结合 PQ pruning 等机制减少跨设备数据搬移。最后总结本文在 100M 规模数据集上的实验验证。

## 1 引言

介绍向量检索应用背景、billion-scale / 100M-scale 检索挑战、现有 GPU-centric 或 CPU-GPU pipeline 方案的问题，以及本文工作的目标。

## 2 背景与相关工作

包括 ANN 基本概念、IVF 索引、Product Quantization、CPU-GPU 异构检索系统、Rummy 等相关系统。

## 3 系统设计

介绍 InSituANN 的整体架构、stage-aware placement、GPU coarse search、CPU exact fine search、PQ-GPU pruning、跨 PCIe 数据流设计。

## 4 本人工作与创造性贡献

说明本人作为论文共同第一作者，在问题分析、系统设计、关键模块实现、实验设计与性能分析中的贡献。

## 5 实验设计

说明硬件环境、数据集、对比系统、指标、参数矩阵和缩小规模原则。端到端实验保留原论文参数点，仅将数据规模降低到 100M。

## 6 实验结果与分析

对应原论文第 6 章结构：

1. 实验环境与数据集。
2. 端到端 Recall-Throughput 性能。
3. 阶段耗时与瓶颈分析。
4. 系统组件消融。
5. 延迟分布与参数敏感性。

端到端性能图按 `dataset × batch size` 展开。正文优先使用 9 张固定条件的 Recall@10-Throughput 图：3 个数据集（SIFT100M、DEEP100M、TEXT100M）乘以 3 个 batch size（8、256、1024）。每张图固定一个数据集和一个 batch size，通过 nprobe 扫描形成曲线；后续在同一张图中叠加 InSituANN、Rummy 和 Faiss-CPU，用于比较相同 recall operating point 下不同系统的吞吐差异。

## 7 总结与展望

总结 InSituANN 的设计价值、毕业设计实验结论，以及后续在更大规模、更多 baseline、动态更新场景上的扩展方向。

## 参考文献

后续从原论文参考文献和毕业设计相关文献中整理。
