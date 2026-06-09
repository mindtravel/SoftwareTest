# 面向大规模向量检索的异构 CPU-GPU 原位搜索系统设计与实现

## 摘要

近似最近邻搜索（Approximate Nearest Neighbor Search, ANNS）是向量数据库、推荐系统、语义检索、多模态检索以及检索增强生成（Retrieval-Augmented Generation, RAG）中的核心算子。随着向量规模从百万级扩展到亿级乃至十亿级，单卡 GPU 显存已经难以容纳完整的原始向量、索引结构和运行时缓存。现实系统通常将大规模向量常驻于主机内存，再利用 GPU 加速部分查询计算。然而，现有 GPU 中心化的异构检索系统在处理 IVF（Inverted File）索引时容易遇到结构性瓶颈：粗筛阶段的查询-中心点距离计算适合 GPU 执行，但精筛阶段需要在大量候选向量上进行低算术强度的距离计算；若将这部分候选向量搬运到 GPU，PCIe 传输开销会成为端到端性能的主要限制。

本文围绕 InSituANN 展开，研究一种面向大规模 IVF 检索的硬件感知阶段放置方法。InSituANN 将计算密集、规则性强的 coarse search 放置在 GPU 上，以批量 GEMM 充分利用加速器计算能力；将主机内存中候选向量的 fine search 保留在 CPU 侧原位执行，利用多核并行、SIMD 向量化和连续内存布局完成内存带宽主导的精确距离评估。通过这种设计，InSituANN 在查询路径上避免批量搬运 base vector payload，使 PCIe 主要承载查询向量、簇编号和探测元数据等轻量数据。

本文作为本科毕业设计正文，在 InSituANN 论文工作的基础上，对问题背景、相关技术、系统结构、关键优化和个人工作进行系统化整理。实验章节暂保留为待填充内容，后续将基于 100M 规模数据集补充端到端性能、阶段耗时、组件消融和参数敏感性分析。

**关键词**：近似最近邻搜索；向量数据库；IVF；CPU-GPU 异构计算；PCIe 瓶颈；原位搜索

---

## 1 引言

向量搜索已经成为现代数据系统中的基础能力。无论是大语言模型中的检索增强生成，还是推荐系统、语义搜索和多模态检索，其共同形式都是先将对象表示为高维向量，再根据查询向量从大规模向量集合中寻找最相似的若干条记录。由于精确 K 近邻搜索需要将查询与全量向量逐一比较，当数据规模达到亿级或十亿级时，直接线性扫描通常无法满足在线服务的吞吐和延迟需求。因此，实际系统普遍采用近似最近邻搜索，通过构建索引牺牲少量召回率，以换取显著的查询加速。

现有 ANNS 方案中，图索引与倒排文件索引是两类重要路线。以 HNSW、NSG、DiskANN 等为代表的图索引在高召回、低延迟查询中表现突出，但其构建过程通常包含大量不规则内存访问、边结构维护和图遍历，十亿级索引构建或重建可能持续数小时乃至数天。这一代价与动态 RAG 或向量数据库中的数据新鲜度需求存在矛盾。相比之下，IVF 索引使用聚类将向量空间划分为若干倒排列表，结构规则、构建流程简单，并天然适合批量查询与硬件加速，因此在需要频繁重建或大规模批处理的场景中仍具有重要价值。

IVF 查询过程可以拆分为两个阶段。第一阶段是 coarse search，即将查询向量与所有簇中心比较，选择最接近的若干个簇；第二阶段是 fine search，即在被选中的倒排列表内扫描候选向量，得到最终 top-k 结果。这两个阶段的硬件特征并不相同：coarse search 本质上是批量查询矩阵与中心点矩阵之间的稠密距离计算，可以转化为 GEMM，具有较高算术强度和并行度，适合 GPU；fine search 则需要顺序读取大量候选向量并执行简单距离计算，数据复用较少，常常受主机内存带宽或 PCIe 带宽限制。

在超出 GPU 显存容量的大规模场景中，许多系统将 base vectors 保存在主机内存，同时使用 GPU 加速查询路径。如果系统试图把 fine search 也放到 GPU 上，就必须在查询过程中把大量候选向量从主机内存经 PCIe 传输到 GPU。由于 PCIe 带宽通常只有几十 GB/s，而 GPU 计算能力可达数十 TFLOPS，候选向量搬运会让系统从计算受限转变为数据搬运受限。更重要的是，IVF fine search 的访问局部性并不强，不同查询命中的列表分布较分散，简单缓存热点向量难以根本减少跨设备传输量。

InSituANN 的核心思想是重新审视 IVF 查询流水线中的阶段边界，并根据每个阶段的主要瓶颈进行硬件感知放置：将 dense、batched、compute-intensive 的 coarse search 放在 GPU；将 memory-bandwidth-bound 的 fine search 留在持有原始向量的 CPU 主机内存侧原位执行。这样，查询路径中的 PCIe 流量不再随被探测列表中的原始向量数量线性增长，而主要与查询 batch、被探测簇编号和候选标识等元数据规模相关。

本文围绕上述设计展开。第 2 章介绍近似最近邻搜索、IVF 与 CPU-GPU 异构检索背景。第 3 章阐述 InSituANN 的系统总体设计与查询流程。第 4 章描述 GPU coarse search 优化和 CPU exact fine search 优化。第 5 章说明本人在毕业设计与论文相关工作中的贡献。第 6 章为实验章节，当前先保留空白，等待 100M 规模实验结果回填。第 7 章给出总结与展望。

---

## 2 背景与相关工作

### 2.1 近似最近邻搜索

设数据集 \(X\) 包含 \(N\) 个 \(d\) 维向量，查询向量为 \(q \in \mathbb{R}^d\)，距离函数为 \(\mathrm{dist}(q,x)\)，例如欧氏距离或内积距离。精确 K 近邻搜索需要找到集合 \(G_q \subset X\)，使其包含距离 \(q\) 最近的 \(K\) 个向量。该问题在朴素实现中需要比较查询与所有数据向量，计算量随数据规模线性增长。

近似最近邻搜索通过构建索引将查询范围缩小到较小候选集合 \(A_q\)，以可接受的召回损失换取吞吐和延迟收益。常用评价指标包括 Recall@K、QPS 和延迟分位数。Recall@K 表示近似结果中命中真实 K 近邻的比例；QPS 衡量系统单位时间内处理查询的能力；延迟则反映单次或单批查询的响应时间，在在线系统中还需要关注 P95、P99 等尾延迟。

ANNS 系统设计不能只追求单一指标。对于 RAG、推荐召回等生产场景，系统不仅需要较高召回和吞吐，还需要考虑索引构建时间、索引内存占用、更新成本、硬件成本和运行稳定性。图索引通常在单查询高召回方面具有优势，但其构建与维护成本较高；IVF 索引结构规则、易于批处理与重建，因此在大规模批量检索和需要数据新鲜度的场景下仍然重要。

### 2.2 IVF 索引

IVF（Inverted File）索引的基本思想是先用聚类算法将向量空间划分为 \(N_C\) 个簇，每个簇对应一个中心点和一个倒排列表。构建索引时，系统将每个 base vector 分配给最近的中心点，并按簇编号重排存储，使同一个倒排列表中的向量在内存中连续排列。查询时，系统先将查询与全部中心点比较，选出最近的 \(P\) 个簇，其中 \(P\) 通常称为 nprobe；随后只在这些被探测簇对应的倒排列表中扫描候选向量并产生最终 top-k。

IVF 的优势来自两个方面。首先，它将全量扫描缩小为部分列表扫描，减少了候选数量。其次，它具有规则的数据布局和明确的两阶段结构，容易映射到现代硬件。coarse search 可以将一批查询与中心点矩阵相乘，形成密集矩阵计算；fine search 则可以顺序扫描连续内存区域，便于 CPU cache、预取和 SIMD 优化。

IVF 的主要参数包括 \(nlist\) 与 \(nprobe\)。\(nlist\) 决定簇数量和平均列表长度。较小的 \(nlist\) 会降低 coarse search 代价，但每个列表更长，fine search 扫描候选更多；较大的 \(nlist\) 会增加中心点比较与 top-k 簇选择开销，但可以缩短倒排列表，从而减轻 fine search。\(nprobe\) 决定查询时探测的簇数，通常随召回目标提高而增加。因此，IVF 系统性能本质上是 coarse search、fine search 和数据搬运之间的折中。

### 2.3 本文范围说明

本文毕业设计聚焦 IVF-Flat 的精确检索路径，不展开量化编码或量化剪枝相关内容。实验与实现部分仅讨论原始向量上的精确距离计算、阶段放置与并行优化，以保证实验口径与实现口径一致。

### 2.4 CPU-GPU 异构检索与 PCIe 瓶颈

GPU 在大规模向量检索中有天然优势，尤其适合批量矩阵计算、并行 top-k 选择和规则的距离评估。当数据集完全放入显存时，GPU 检索系统可以避免频繁跨设备搬运，获得很高吞吐。但十亿级向量常常远超单卡显存。例如，仅 SIFT1B 的 float32 原始向量就需要数百 GB 存储，若考虑向量 ID、索引元数据、倒排列表和运行时 buffer，显存压力会进一步增加。

因此，实际系统往往采用 CPU-GPU 异构结构：主机内存保存完整数据集，GPU 执行部分计算。Rummy 等系统通过流水线方式协调主机内存、GPU 计算和 PCIe 传输，试图重叠候选搬运与距离计算。这类系统已经认识到异构执行的重要性，但如果 fine search 仍依赖把候选向量块搬到 GPU，系统性能就可能受 PCIe 带宽限制。

InSituANN 的差异在于，它并不把候选向量批量搬到 GPU 计算精筛，而是把精筛阶段放回数据所在的位置执行。CPU 虽然峰值算力低于 GPU，但其访问本地 DRAM 的带宽与容量更适合承载大规模、低算术强度的顺序扫描。对于 fine search 这类每个向量计算很少、数据复用很弱的任务，减少跨设备数据移动往往比追求更高算力更关键。

### 2.5 相关工作

大规模向量检索长期受到算法与系统两条路线共同推动。图索引方面，HNSW、NSG、DiskANN 等方法通过构建近邻图并在查询时执行图遍历，获得较强的 recall-latency trade-off。它们适合高召回、低延迟服务，但索引构建、内存占用和动态更新成本较高。

IVF 是另一类经典基础结构。Faiss 等系统提供了成熟的 CPU/GPU IVF 与批量检索算子，在向量检索研究和工程中被广泛使用。对于完全放入显存的场景，GPU IVF 可以非常高效；但当原始向量必须保留在主机内存且最终需要精确重排时，GPU-centric 设计面临 PCIe 搬运问题。

近年来，也有工作关注超出加速器内存的数据集检索。SPANN 将分区结构与 SSD 驻留列表结合；Rummy 等系统则利用 CPU 内存、GPU 计算和主机-设备传输协同加速。InSituANN 与这些系统共享硬件专门化思想，但在 IVF 阶段粒度上做出更明确的放置选择：GPU 负责稠密 coarse search，CPU 负责主机侧原位 fine search。

---

## 3 InSituANN 系统设计

### 3.1 设计目标

InSituANN 的设计目标是在大规模 IVF 检索中打破 PCIe 候选向量搬运瓶颈。系统并不试图把整个向量集合放入 GPU，也不把完整 fine search 强行映射到 GPU，而是基于 IVF 两阶段的硬件特征进行放置。coarse search 的数据对象是中心点矩阵，规模相对可控，计算形式规则，适合 GPU；fine search 的数据对象是主机内存中的大量 base vectors，访问模式以连续扫描为主，适合 CPU 原位执行。

这一目标可以概括为三点。第一，查询时避免大规模 base vector payload 经过 PCIe，尽量让 PCIe 流量与 nprobe 下候选总向量数解耦。第二，充分利用 GPU 对 dense batched computation 的优势，使 coarse search 保持高并行度。第三，优化 CPU 侧内存访问、SIMD 距离计算和多线程调度，使原位 fine search 成为可持续的高带宽扫描过程。

### 3.2 总体架构

InSituANN 是一个由离线索引构建器和在线查询执行器组成的异构 ANNS 引擎。离线索引构建器负责训练 IVF 中心点、将 base vectors 分配到最近中心点，并将向量按簇编号重排为 cluster-major layout。每个倒排列表在内存中对应一个连续 payload 区域，同时系统保存列表 offset、length、vector identifiers 等元数据。

在线查询执行器由 GPU coarse-search engine 和 CPU fine-search engine 协同完成。GPU 常驻中心点矩阵，对每个查询 batch 计算查询与所有中心点的距离，并直接在设备侧选择 top-\(P\) 个簇。CPU 根据 GPU 返回的簇编号查询倒排列表元数据，将其映射为主机内存中的连续扫描范围，再执行 exact scan 与精确重排。

系统支持多种 CPU exact fine-search 组合。核心路径均在 CPU 上扫描原始向量并计算精确距离，差异主要体现在数据表示（FP32/U8）与并行调度策略（NUMA 感知或非 NUMA）。当前实现以 preset/combo 命名与派发。不同组合共享同一输出语义，最终排序均以原始向量上的精确距离为准。

### 3.3 查询处理流程

给定一批查询，InSituANN 首先进行 query batching。批处理一方面摊销 host-device transfer 和 kernel launch 开销，另一方面为 GPU coarse search 暴露足够并行度。批量查询被复制到 GPU 后，与 GPU 常驻的中心点矩阵进行距离计算。对欧氏距离而言，系统可先计算查询矩阵 \(Q\) 与中心点矩阵 \(C\) 的内积 \(S=QC^\top\)，再结合预计算的中心点范数与查询范数恢复平方 L2 距离。

距离矩阵计算完成后，GPU 在设备侧执行 top-\(P\) probe selection，为每个查询选择最近的 \(P\) 个 IVF clusters。这样做避免将完整 query-centroid distance matrix 回传到 CPU，只返回选中簇编号和必要分数等 compact metadata。随后 CPU 根据簇编号查找 offset 和 length，将每个查询的 fine-search 工作转化为若干连续内存区间。

在 CPU exact 后端中，CPU worker threads 扫描这些连续区间，使用 SIMD 距离核计算候选向量与查询的精确距离。每个线程维护局部 top-k，最后再归并得到全局 top-k。

整个流程的关键在于 base vectors 的位置不变。它们始终驻留在主机内存中，只有在 CPU 精确重排时被读取。GPU 主要访问中心点矩阵，PCIe 传输集中在查询向量、probe metadata、candidate IDs 等轻量对象上。

### 3.4 索引布局

InSituANN 使用 IVF-based storage layout。中心点矩阵保存在 GPU 显存中，以便每个查询 batch 都能直接参与 GEMM-style coarse search。base vectors 则按所属 IVF cluster 重排为 cluster-major order，并保存在 host DRAM。每个倒排列表由连续 payload 区域和紧凑元数据描述，系统只需通过 offset 和 length 即可定位某个簇的向量范围。

这种布局有两个直接好处。其一，GPU 返回簇编号后，CPU 可以将 fine search 转化为连续扫描，避免随机访问分散候选。其二，同一个列表中的原始向量与 vector ID 共享相同顺序布局，便于后续精确重排与最终 ID 输出。

对于 exact path，索引只需要保存重排后的原始向量、vector IDs 和列表元数据。

### 3.5 硬件感知阶段放置

InSituANN 的核心设计可以理解为在 IVF 的算法阶段和硬件层次之间建立一一匹配关系。coarse search 的输入是查询 batch 和中心点集合，输出是每个查询的 probe 列表。该阶段计算密集、规则性强，并且中心点规模相对固定，适合放在 GPU 显存中反复复用。fine search 的输入是被选倒排列表中的大量候选向量，输出是最终 top-k。该阶段每访问一个向量只执行少量距离计算，数据复用很低，瓶颈主要来自内存带宽，适合靠近主机内存执行。

这种阶段放置方式与 GPU-centric 思路不同。GPU-centric 系统通常倾向于将更多查询阶段转移到加速器上，以最大化 GPU 使用率。但当 fine search 的数据源在主机内存时，GPU 使用率并不等价于系统效率。若 GPU 需要等待 PCIe 不断提供候选向量，计算单元就可能被数据传输饿死。InSituANN 选择让 CPU 承担 fine search，本质上是用较低峰值算力换取更少跨设备搬运和更直接的数据访问路径。

---

## 4 关键优化

### 4.1 候选扫描负载控制

Exact-CPU 后端在高召回目标下可能需要扫描大量候选向量。随着 nprobe 增加，被访问的倒排列表数量和候选总数上升，CPU 对原始向量的精确距离计算和内存读取成本也随之增加。因此，系统的关键不在于改变结果表示，而在于通过参数与并行策略控制候选扫描负载。

本文采用两类手段降低单位查询负担：其一，通过 `nlist` 与 `nprobe` 的协同配置，在召回与候选规模之间取得平衡；其二，通过更高效的 CPU 距离核和线程调度降低单位候选的处理开销。两类优化都不改变最终排序语义，最终 top-k 均由原始向量上的精确距离产生。

### 4.2 GPU coarse search 优化

coarse search 的任务是计算一个 batch 的查询与所有 IVF centroids 之间的距离，并为每个查询选择最近的 \(P\) 个簇。InSituANN 将中心点矩阵常驻 GPU，把该阶段实现为批量矩阵计算。对 L2 距离而言，若 \(Q \in \mathbb{R}^{B \times d}\) 表示 batch size 为 \(B\) 的查询矩阵，\(C \in \mathbb{R}^{N_C \times d}\) 表示中心点矩阵，则 GPU 先计算 \(S=QC^\top\)，再用查询范数与预计算中心点范数恢复距离。

这种 formulation 将 coarse search 转化为高度规则的 dense batched operation，可充分利用 GPU Tensor Core/CUDA Core 和高带宽显存。相比逐查询逐中心点循环，GEMM-based coarse search 更容易获得高吞吐，也更容易与 batch serving 模式结合。

计算距离后，InSituANN 直接在 GPU 侧执行 probe selection。若将完整距离矩阵返回 CPU 再排序，会产生大量不必要的 PCIe 流量和同步开销。设备侧 top-\(P\) selection 只返回每个查询的少量 cluster IDs 与分数，减少了 host-device 交互。

InSituANN 还采用更细的 IVF partitioning。增加 \(nlist\) 会加重 coarse search，因为每个查询需要与更多中心点比较；但这些额外工作非常适合 GPU 的密集计算。与此同时，更细的划分会缩短每个倒排列表，降低 CPU fine search 需要顺序扫描的候选数量。对于 InSituANN 这种 GPU coarse + CPU in-situ fine 的结构，将一部分负载从内存带宽受限的 fine search 转移到 GPU 友好的 coarse search，能够改善整体 recall-throughput trade-off。

### 4.3 CPU exact fine search 优化

Exact fine search 是 InSituANN 的原位精确检索路径，也是系统设计区别于 GPU-centric 方案的关键。该阶段的瓶颈主要是主机内存带宽与访问局部性，而不是纯算术吞吐。因此，CPU 侧优化围绕数据布局、SIMD 距离核和并行调度展开。

首先，cluster-major memory layout 保证每个被探测 IVF list 在主机内存中连续存放。GPU 返回簇编号后，CPU 只需读取元数据即可得到连续范围并顺序扫描。这种访问方式便于硬件预取和 cache line 利用，也避免了图索引或随机候选集合常见的不规则访存。

其次，CPU fine-search engine 使用 SIMD-vectorized distance kernels 计算精确 L2 或内积距离。每个 worker 在扫描列表时一次处理多个向量元素，减少逐元素循环开销。由于最终排序依赖原始向量上的精确距离，SIMD 距离核的效率直接影响 Exact-CPU 后端吞吐。

再次，系统将 fine-search 工作拆分给多个 CPU worker threads。每个 worker 扫描一部分倒排列表范围或 query tiles，维护局部 top-k；所有 worker 完成后再归并局部结果形成最终 top-k。这样可以提高多核利用率，同时把同步开销集中在最终 merge 阶段。

### 4.4 查询执行与实现结构

InSituANN 的实现由离线 builder 与在线 executor 两部分构成。builder 负责训练中心点、分配向量、重写数据布局并生成元数据。executor 在启动时加载中心点、重排向量、ID 和列表元数据，并按照配置选择对应的 CPU exact 查询路径。

在线执行时，query batch 首先进入 GPU coarse stage。GPU 计算 top-\(P\) clusters 后，CPU executor 将 cluster IDs 映射为列表范围，并调度 fine-search tasks。CPU exact path 直接扫描原始向量并完成精确排序，最终输出来自 host-resident vectors 上的精确距离。

从工程角度看，InSituANN 并不是一个完整向量数据库，而是一个独立原型系统。其意义在于验证阶段感知放置这一执行策略。该策略可以与现有向量数据库或检索库中的成熟索引构建、批处理调度和结果管理模块结合，作为大规模 IVF 查询路径的硬件映射方案。

---

## 5 本人工作与创造性贡献

本人作为 InSituANN 论文工作的共同第一作者之一，参与了从问题分析、系统方案到实验整理的完整流程。本文毕业设计在原论文工作的基础上，进一步将相关内容整理为可复现、可交付的本科毕业设计文档与实验目录。

在问题分析方面，本人参与讨论了超出 GPU 显存的大规模 IVF 检索为何会受 PCIe 数据搬运限制。传统观点容易把 GPU 算力视为主要加速来源，但在 fine search 这种低算术强度阶段，候选向量从主机内存到 GPU 的搬运成本可能超过计算收益。本人参与将 IVF 查询拆解为 coarse search 与 fine search 两个硬件特征不同的阶段，并围绕「计算密集阶段放到 GPU、内存带宽主导阶段原位留在 CPU」这一原则整理系统设计逻辑。

在系统设计方面，本人参与 InSituANN 的异构流水线设计与后端划分，包括 GPU coarse search 与 CPU in-situ exact fine search 的功能边界。相关工作不仅涉及单个算子的实现，还涉及跨设备数据流的约束：查询过程中哪些数据必须跨 PCIe 传输，哪些数据应留在 host memory，哪些中间结果应保持为紧凑 metadata。

在实现与调试方面，本人参与检索模块、测试脚本和结果采集流程的整理。毕业设计阶段，本人进一步围绕 100M 规模实验建立 `bishe/` 目录结构，整理论文初稿、实验计划、端到端参数矩阵、ground truth 生成脚本和原始日志存放路径。该部分工作的目标是让论文叙事、代码实现和实验复查之间保持一致。

在论文写作方面，本人负责将 InSituANN 的核心思想转化为毕业设计正文：首先从向量检索应用需求和索引路线差异引入问题，再说明 GPU-centric 异构 IVF 的 PCIe 瓶颈，最后展开硬件感知阶段放置与 CPU/GPU 优化细节。后续实验数据补全后，将在本文第 6 章中对系统设计命题进行验证。

---

## 6 实验设计与结果分析

本章在 100M 规模数据集上评估 InSituANN 的端到端检索性能。实验重点关注在相同 IVF 配置和相同召回计算口径下，InSituANN 相对 Faiss-CPU 的 Recall@10-QPS 权衡关系。当前结果主要覆盖 Exact IVF-Flat 路径，后续可继续补充 Rummy 对比和更细粒度的阶段耗时分析。

### 6.1 实验环境

待补充。

### 6.2 数据集与对比系统

实验使用 SIFT100M、DEEP100M 和 TEXT100M 三个数据集。三者分别代表不同维度、不同分布特征和不同距离计算压力下的大规模向量检索负载。每个数据集均固定使用 10K 查询，并使用离线生成的精确 ground truth 计算 Recall@10。召回率采用 threshold recall 口径：对于每个查询，以真实第 \(K\) 近邻距离作为阈值，统计近似结果中距离不超过该阈值的结果比例。该定义与 ann-benchmarks 常用评价方式一致，也避免了在等距或近似等距样本上仅依赖 ID 集合匹配带来的偏差。

对比系统选择 Faiss-CPU 的 IVF-Flat 实现。为使比较聚焦于查询执行路径，Faiss-CPU 复用 InSituANN 训练得到的 IVF 中心点和向量到簇的 assignment 结果，从而保证两套系统在 \(nlist\)、\(nprobe\)、聚类划分和候选集合选择上尽可能一致。两套系统均使用 \(nlist=131072\)，\(nprobe\) 在 \(\{16,32,64,128,256,512\}\) 上扫描，query batch size 在 \(\{8,256,1024\}\) 上扫描。

### 6.3 端到端性能

图 `bishe/01_experiments/figures/100m_e2e/recall_throughput/` 展示了三个数据集在不同 batch size 下的 Recall@10-QPS 曲线。基于最新主实验结果，在相同数据集、相同 batch size 和相同 \(nprobe\) 配置下，InSituANN 的吞吐几何平均达到 Faiss-CPU 的 3.50 倍，算术平均为 4.57 倍，最高达到 17.67 倍。最高加速出现在 SIFT100M、batch size 为 1024、\(nprobe=512\) 的配置上，此时 InSituANN 约为 4318 QPS，而 Faiss-CPU 约为 244 QPS。

从数据集维度看，SIFT100M 上的收益最明显。InSituANN 相对 Faiss-CPU 的吞吐几何平均为 6.85 倍，算术平均为 8.42 倍，最高为 17.67 倍。TEXT100M 上的提升同样稳定，几何平均为 2.68 倍，算术平均为 2.79 倍，最高为 5.67 倍。DEEP100M 上的收益相对温和，几何平均为 2.33 倍，算术平均为 2.50 倍，最高为 6.25 倍。这说明不同数据分布和维度会影响 CPU fine search 的实际扫描效率，但 InSituANN 在三个 100M 数据集上均能获得正向的端到端吞吐收益。

从 batch size 维度看，InSituANN 的优势随 batch size 增大而更明显。当 batch size 为 8 时，整体几何平均加速为 2.22 倍；当 batch size 增加到 256 时，几何平均加速提升到 3.67 倍；当 batch size 为 1024 时，几何平均加速进一步达到 5.26 倍。该现象符合系统设计预期：更大的 batch 能够更充分地摊销 GPU kernel launch、host-device 同步和 coarse search 调度开销，同时为 GPU 上的 dense batched computation 提供更高并行度。最新结果中 54 个对齐点均表现为 InSituANN 吞吐高于 Faiss-CPU，说明该系统在当前实验配置下具有稳定的端到端吞吐优势。

召回率方面，InSituANN 与 Faiss-CPU 的结果高度对齐。所有 54 个配对实验点中，Recall@10 的平均绝对差异约为 \(1.11\times10^{-6}\)，最大绝对差异约为 \(1.0\times10^{-5}\)，均可视为数值误差量级。由于两套系统复用相同聚类中心和 assignment，并采用统一 threshold recall 计算，实验中的吞吐差异主要反映执行路径和硬件放置策略差异，而不是由召回口径或候选集合不一致造成。

上述结果验证了本文的核心判断：在原始向量常驻主机内存的大规模 IVF 检索中，简单依赖 CPU 或将 fine search 搬运到加速器并不一定最优。InSituANN 将规则且计算密集的 coarse search 放在 GPU 上，将访问原始向量的 fine search 留在 CPU 侧原位执行，使跨设备通信不再随候选向量 payload 线性增长。因此，在保持几乎相同 Recall@10 的前提下，系统能够在 100M 规模上获得显著的端到端吞吐提升。

### 6.4 阶段耗时与瓶颈分析

为进一步解释端到端性能来源，本文将 InSituANN 的查询路径拆分为 query preprocess、coarse search、probe metadata 和 CPU fine search 四个阶段。其中 query preprocess 包括查询向量拷贝和范数计算，coarse search 包括查询与 IVF 中心点的距离计算和 top-\(nprobe\) 簇选择，probe metadata 包括探测簇元数据整理与回传，CPU fine search 则是在主机内存侧对候选列表执行原位精确扫描。图 `bishe/01_experiments/figures/100m_e2e/stage_breakdown/` 给出了三个数据集、三个 batch size 下随 \(nprobe\) 变化的阶段耗时分解。

从整体占比看，CPU fine search 是当前 Exact IVF-Flat 路径中的绝对主导阶段。在 54 个 100M 配置点上，按总时延加权统计，CPU fine search 占总 batch latency 约 94.0%，coarse search 约 5.5%，query preprocess 与 probe metadata 合计约 0.2%。这说明在当前实验配置下，GPU coarse search 的开销已经被压缩到较低比例，查询预处理和元数据回传也不是主要瓶颈；系统性能主要受主机侧候选扫描影响。

这一趋势随 batch size 增大更加明显。以 SIFT100M 为例，batch size 为 8 时，CPU fine search 占约 62.0%、coarse search 占约 35.7%；当 batch size 增加到 256 和 1024 时，CPU fine search 占比分别提升到约 84.8% 和 87.2%，coarse search 占比下降到约 14.0% 和 12.0%。DEEP100M 与 TEXT100M 上也呈现同样规律：batch size 为 1024 时，CPU fine search 占比分别约 95.1% 与 96.1%。这表明更大的 batch 能够更充分摊销 GPU coarse search 的固定调度成本，使查询路径的主要剩余瓶颈集中到 CPU 侧原位精筛。

从 \(nprobe\) 变化看，阶段耗时的增长主要来自 CPU fine search。按三种 batch size 取平均后，TEXT100M 在 \(nprobe\) 从 16 增加到 512 时，CPU fine search 从约 44.6 ms 增加到约 428.9 ms，而 coarse search 仅从约 3.8 ms 增加到约 23.6 ms；DEEP100M 上 CPU fine search 从约 27.8 ms 增加到约 247.0 ms；SIFT100M 上从约 9.6 ms 增加到约 94.3 ms。由于 \(nprobe\) 直接决定被扫描倒排列表数量，候选集合规模随 \(nprobe\) 增大而增长，因此主机侧 fine search 成为高召回配置下的主要耗时来源。

上述阶段分解进一步支持本文的硬件放置设计。InSituANN 将适合批量矩阵计算的 coarse search 放到 GPU 后，其耗时在大多数配置中只占总延迟的一小部分；同时，系统避免把大量候选原始向量搬运到 GPU，使 PCIe 不再承载 base vector payload。剩余瓶颈集中在 CPU fine search，说明后续优化应优先围绕主机侧候选扫描展开，例如改进 SIMD 距离核、优化线程划分、减少高 \(nprobe\) 下的候选访问量。

### 6.4.1 显存峰值估算与 Rummy 对比

为补充硬件资源侧证据，本文进一步估算 InSituANN 在查询阶段的 GPU 显存峰值。由于 InSituANN 的 fine search 在 CPU 侧原位执行，主机端候选向量不会被批量搬运到 GPU，因此显存占用主要来自 coarse search：`d_cluster_centers`、`d_cluster_centers_norm`，以及双槽流水线中的粗筛中间缓冲（特别是 `d_pool_inner_product[2]`）。在 FP32 粗筛路径下，可用如下近似上界表示：

\[
M_{\text{GPU}} \approx 4N_{\text{list}}d + 4N_{\text{list}} + 2 \cdot 4BN_{\text{tile}} + O(B\cdot nprobe) + O(N_{\text{list}})
\]

其中 \(B\) 为 coarse 子批大小，\(N_{\text{tile}}\) 为 coarse cluster tile 大小；当不触发 cluster tiling 时，\(N_{\text{tile}}=N_{\text{list}}\)。以本文 100M 实验的典型配置 \(N_{\text{list}}=131072\)、\(B=10000\) 估算，双槽 `inner_product` 主项约为 9.77 GiB；再叠加中心点、top-\(nprobe\) 与元数据缓冲后，总体处于约 10 GiB 量级（具体值会随 CUDA/cuBLAS 工作区与运行时环境有一定波动）。

这一量级与 Rummy 报告的约 30 GB GPU 内存需求形成对比。需要指出，两者口径并不完全相同：Rummy 的高显存占用来自将更多候选数据工作集放在 GPU 侧流水执行，而 InSituANN 将候选向量保留在主机内存，仅在 GPU 上保留 coarse 计算所需张量。因此，InSituANN 在保持端到端召回与吞吐优势的同时，显存峰值更低，更适合显存受限场景下的大规模检索部署。

### 6.5 组件消融

为验证 CPU 精筛路径中的关键优化有效性，本文设计三组消融实验。三组实验均以 SIFT100M 为主，统一采用 threshold recall 口径，并记录 `qps`、`cpu_fine_ms`、`coarse_search_ms`、`probe_metadata_ms` 以及候选规模相关统计字段。

#### 6.5.1 内核结构消融

该组实验比较不同 CPU fine-search 内核实现在同一 IVF 配置下的性能差异。

- 固定参数：`dataset=SIFT100M`，`batch_size=10000`，`topk=10`，`nlist=131072`，`nprobe={16,32,64,128,256,512}`。
- 变量：`cpu_fine_combo`，候选实现使用 preset/combo 名称（如 `fp32_avx_cluster_dynamic_numa`、`u8_cluster_dynamic_numa`）
- 分析重点：
  1. 在相同 Recall@10 下比较 QPS（Recall-QPS 曲线同召回点对齐）；
  2. 比较 `cpu_fine_ms` 的绝对值与相对降幅；
  3. 检查 `coarse_search_ms` 与 `probe_metadata_ms` 是否被挤占，评估是否存在阶段副作用。

#### 6.5.2 线程与并行策略消融

该组实验用于量化线程数与 OpenMP 绑定策略对 CPU 精筛吞吐的影响，并寻找稳定的默认并行配置。

- 固定参数：`dataset=SIFT100M`，`batch_size=256`，`topk=10`，`nlist=131072`，`nprobe={16,32,64,128,256,512}`，内核固定为 `fp32_avx_cluster_dynamic_numa`。
- 变量：
  - `INSITUANN_CPU_FINE_THREADS={4,8,16,24,32}`；
  - `OMP_PROC_BIND={close,spread}`；
  - `OMP_PLACES={cores,sockets}`。

实验结果表明，线程数存在明显“先增后稳”的收益曲线：按全点平均，QPS 从 4 线程的约 7.49 万提升到 24 线程的约 23.73 万（约 3.17 倍），继续增加到 32 线程后收益趋于饱和（约 23.18 万）。分 `nprobe` 看，`nprobe<=128` 时最优配置多数落在 24 线程；`nprobe>=256` 时 32 线程开始占优（例如 `nprobe=512` 最优为 `t32_spread_sockets`，QPS 约 4.44 万）。

关于“线程数是否与 NUMA 强相关”，本组数据结论是：**存在影响，但并非强一阶因素**。在本机配置下，`OMP_PLACES=sockets` 相对 `cores` 的平均 QPS 比值约为 1.001，整体差异很小；真正决定性能的主因仍是线程数本身（以及在高 `nprobe` 下的 `spread` 绑定）。因此工程上可优先将线程数作为主调参轴，再按具体机器做 `cores/sockets` 的微调。

#### 6.5.3 数据表示消融

该组实验用于验证 CPU 精筛中的访存瓶颈来源，并比较不同数据表示路径在高召回区间的稳定性。

- 固定参数：使用同一组 `(nlist, nprobe, batch)` 组合进行横向比较，优先采用 `nlist=131072`、`batch_size=10000`、`nprobe={16,32,64,128,256,512}`。
- 变量：
  - FP32 exact（`fp32_avx_cluster_dynamic_numa`）；
  - U8 exact（`u8_cluster_dynamic_numa`）。
- 分析重点：
  1. 在候选规模可比条件下比较谁更快；
  2. 比较单位候选开销：`cpu_fine_ms / cpu_fine_candidate_vectors`；
  3. 重点观察高召回区（`nprobe>=128`）下各路径的吞吐与时延稳定性。

### 6.6 延迟分布与参数敏感性

为补充 IVF 超参数影响分析，本文在 SIFT100M 上执行独立的 `nlist` 敏感性实验。实验固定 `batch_size=10000`、`topk=10`，扫描 \(nprobe\in\{1,2,4,8,16,32,64,128,256,512\}\)，`nlist` 取 \(\{2048,4096,8192,16384,32768,65536,131072,262144\}\)。图 `bishe/01_experiments/figures/100m_e2e/sift_nlist/figure_sift100m_nlist_recall_cost.png` 给出全量真实点，图 `figure_sift100m_nlist_recall_cost_recall_gt_0.9.png` 给出高召回区（Recall>0.9）局部。

从 Recall-QPS 权衡看，不同召回区间的最优 `nlist` 并不相同。在中高召回区，`nlist=131072` 与 `nlist=65536` 构成主要 Pareto 前沿：当 Recall\(\ge 0.90\) 时最优点为 `nlist=131072, nprobe=64`（Recall=0.91155，QPS=9721）；当 Recall\(\ge 0.95\) 时最优点为 `nlist=131072, nprobe=128`（QPS=9334）；当 Recall\(\ge 0.99\) 与 Recall\(\ge 0.995\) 时，最优点转移到 `nlist=65536`（分别为 QPS=4611 与 QPS=2421）。这表明在极高召回目标下，适度回退 `nlist` 有助于降低 coarse 侧额外开销并提升总体吞吐。

从固定 \(nprobe\) 的横向比较看，`nlist=131072` 与 `nlist=262144` 在主要工作区间内整体性能接近，二者都位于前沿。该现象说明 `nlist` 与 `nprobe` 存在耦合：增大 `nlist` 能缩短倒排列表并降低 CPU 精筛候选规模，但同时会抬高 coarse 阶段代价，因此在本实验范围内继续从 131072 提升到 262144 的边际收益有限。

阶段耗时分解进一步验证了上述机制。随着 `nlist` 增大，CPU fine search 耗时显著下降，而 coarse search 耗时单调上升：按各 `nlist` 的 \(nprobe\) 扫描均值统计，`cpu_fine_ms` 从 `nlist=2048` 的约 67191 ms 降至 `nlist=262144` 的约 635 ms；`coarse_search_ms` 则从约 18.5 ms 升至约 170.3 ms。整体上仍以 CPU fine 为主导，但在大 `nlist` 区间 coarse 占比明显上升，因此系统存在一个“fine 降低收益”与“coarse 增长代价”之间的折中带。结合 Recall-QPS 曲线，本文默认配置采用 `nlist=131072`；`nlist=262144` 可作为同量级备选。

---

## 7 总结与展望

本文围绕大规模向量检索中的 CPU-GPU 异构执行问题，分析了 GPU-centric IVF 检索在超出显存容量场景下的 PCIe 瓶颈，并基于 InSituANN 总结了一种硬件感知阶段放置方法。该方法不把 IVF 查询流水线整体搬到 GPU，而是根据阶段特征拆分执行：GPU 负责 coarse search 这类密集批量计算；CPU 在主机内存侧原位执行 fine search。通过减少查询路径上的 base vector payload 搬运，系统将跨设备通信限制在查询、probe metadata 和 candidate IDs 等轻量数据上。

从系统角度看，InSituANN 的价值在于重新强调「数据在哪里，低算术强度计算就应尽量在哪里发生」。在大规模 ANNS 中，峰值算力并不是唯一决定因素；内存层次、数据移动路径和阶段级硬件匹配同样重要。IVF 索引因结构规则、构建相对简单、易于批处理，仍然可以在合适的 CPU-GPU 分工下获得可扩展性能。

本文当前完成了背景、方法和系统设计正文，实验章节将在 100M 规模数据集上继续补全。后续工作包括：完成 SIFT100M、DEEP100M 与 TEXT100M 上的端到端对比；进一步比较 InSituANN、Rummy 和 Faiss-CPU 的 Recall-QPS 曲线；补充阶段耗时与消融实验；在更多硬件配置和动态更新场景中验证该设计的适用性。

---

## 参考文献

1. Johnson J., Douze M., Jégou H. Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 2021.
2. Zhang Z. et al. Fast vector query processing for large datasets beyond GPU memory with reordered pipelining. *NSDI*, 2024.
3. Malkov Y. A., Yashunin D. A. Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE TPAMI*, 2020.
4. Jayaram Subramanya S. et al. DiskANN: Fast accurate billion-point nearest neighbor search on a single node. *NeurIPS*, 2019.
5. Jégou H., Douze M., Schmid C. Product Quantization for nearest neighbor search. *IEEE TPAMI*, 2011.
6. InSituANN 论文稿：*InSituANN: Breaking the PCIe Bottleneck for Billion-Scale Vector Search via Hardware-Aware Stage Placement*，本地副本见 `bishe/03_assets/paper/InSituANN_paper.pdf`。
7. 本项目毕业设计材料与实验计划见 `bishe/01_experiments/`、`bishe/02_notes/`。
