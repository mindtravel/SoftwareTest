# 第1页
## 标题
InSituANN 向量检索系统的软件测试设计与实践

## 内容
本文以 InSituANN 为被测系统，围绕向量检索 recall、GPU Top-K/Select-K 规约正确性和概率型 tiered 规约质量损失设计测试方案。

核心问题不是“程序是否运行成功”，而是：
- ANN 返回结果相对 exact oracle 是否有足够 recall
- GPU Top-K 输出的 `(idx, dist)` 是否自洽
- 概率型规约的 recall 下降来自实现错误还是策略截断
- 在给定质量阈值下，哪些配置可以接受

# 第2页
## 标题
系统流程与测试对象

## 内容
InSituANN 查询链路可抽象为：

```text
query vectors
  -> approximate candidate generation
  -> distance / score computation
  -> Top-K / Select-K reduction
  -> recall and latency output
```

本文重点测试两类对象：
- 系统级 ANN recall：近似检索结果相对 exact oracle 的质量
- 算子级 Top-K 规约：GPU 输出是否忠实实现策略，以及策略本身是否丢候选

# 第3页
## 标题
ANN Recall Oracle

## 内容
Faiss、cuVS 和 ann-benchmarks 的 recall 口径并不完全一致：

| 来源 | 口径 | 风险 |
|------|------|------|
| Faiss | idx 交集 | ties 下低估 |
| cuVS | idx 或距离近似 | 可能高估 |
| ann-benchmarks | 距离阈值 | 可能高估 |
| 本文 | 重算距离 | 成本较高 |

本文采用精确重算方案：对返回 id 用原始 query/base vector 重算真实距离，再与 exact top-k 边界比较。这样既允许等距候选，又不信任被测系统输出距离。

# 第4页
## 标题
确定型规约 Oracle

## 内容
对于 exact Top-K / Select-K，测试目标是输出与 oracle 等价。

核心检查包括：
- 距离序列在容差内一致
- tie group 内允许合法等价候选
- 输出 `(idx, dist)` 必须能回查到原始输入
- 同一 query 内不能重复输出同一 idx

其中 source-consistency check 用来捕获只看距离或只看 idx 可能漏掉的 key/value 脱配错误。

# 第5页
## 标题
工业向量数据库 Hack 结果

## 内容
第二部分的重要实验是：对 Faiss 和 cuVS 风格的规约测试口径构造 hack 负例。

负例设计：
- 故意让 `idx` 和 `dist` 来自不同候选
- 模拟规约写回阶段 key/value 通道脱配

结果：
| 对象 | 原测试口径 | 本文测试 |
|------|------------|----------|
| Faiss | 可能通过 | 检出 |
| cuVS | 可能通过 | 检出 |

结论：本文的确定型规约 oracle 不只是复刻已有库测试，而是补上了 source-consistency 检查，能发现已有测试口径可能漏掉的实现错误。

# 第6页
## 标题
概率型 Tiered 规约

## 内容
`tiered` 是 InSituANN 的概率型 candidate Top-K 规约：

三级规约，产生三个超参
- `local_k`：每个 source / cluster 提供的候选数
- `thread_topk`：每个 warp 局部保留的候选数
- `global_k`：最终输出的 Top-K 大小

```text
每行输入: sources * local_k 个候选
  -> 4 个 warp 分片扫描
  -> 每个 warp 只保留 thread_topk 个候选
  -> 合并 4 * thread_topk 个候选
  -> 输出 global_k
```

如果某个 warp 中真实 Top-K 元素超过 `thread_topk`，多余候选会在局部阶段被丢弃，后续 merge 无法恢复。

# 第7页
## 标题
实验对象定义

## 内容
参考 Theobald、Weikum 和 Schenkel 的《Top-k Query Evaluation with Probabilistic Guarantees》，本文不把概率型规约的 recall 下降直接等同于实现 bug。

实验数据：
- 每个候选距离独立采样自连续 `Uniform(0,1)`
- 使用固定 seed，实验可复现
- 距离与 4 个 warp 的位置独立
- 概率实验固定单一 case：`rows=1024, sources=1024, local_k=32, global_k=20`

变体定义：
- 正例：`none`、`reverse_order`、`permute_ties`、`replace_equal_distance`
- 错误注入：`drop_best`、`perturb_distance`、`replace_with_loser`、`swap_idx_dist_pair`
- oracle：exact top-k recall + `(idx, dist)` source consistency

# 第8页
## 标题
概率模型

## 内容
参考《Top-k Query Evaluation with Probabilistic Guarantees》，本文不把概率型 Top-K 的质量下降直接视为 bug，而是先给出可解释的 recall 预期。

在 i.i.d. 连续距离下，全局 Top-K 在 4 个 warp 中的落点满足：

```text
(X1,X2,X3,X4) ~ Multinomial(K; 1/4,1/4,1/4,1/4)
recall = sum_i min(Xi, thread_topk) / K
```

固定 `K=20` 后，理论期望 recall 只由 `thread_topk` 决定：

```text
E[recall] = E[(min(X1,t)+min(X2,t)+min(X3,t)+min(X4,t))/20]
```

其中 `t = thread_topk`。本文实验对应四个理论值：
- `t=1: E[recall]=0.1997`
- `t=2: E[recall]=0.3942`
- `t=4: E[recall]=0.7331`
- `t=8: E[recall]=0.9880`

# 第9页
## 标题
概率模型实验结果

## 内容
![Probabilistic tiered recall](../tests/results/tiered_recall/figures/prob_k20_recall_by_variant.png)

固定 `K=20`，改变 `thread_topk`。绿色是合法输出变体，蓝色是错误注入变体，虚线是对应 `thread_topk` 下的理论 `E[recall]`。

观察：
- `thread_topk` 越小，算法截断越强，理论线和实测 recall 一起下降
- 合法变体整体贴近各自理论线，说明模型能解释策略本身的质量损失
- 错误注入变体系统性低于理论线，说明该方法能区分“正常概率损失”和“异常实现损失”

# 第10页
## 标题
实现错误与算法损失的区分

## 内容
本文最终形成的判定规则：

| 现象 | 解释 |
|------|------|
| `source_mismatch > 0` | id/dist 脱配或非法输出，是实现错误 |
| `recall_at_k` 低于概率模型预期 | 策略质量异常或错误注入影响 |
| `recall_at_k < 1` 但接近理论预期 | tiered 截断带来的算法质量损失 |

# 第11页
## 标题
结论

## 内容
本文针对 InSituANN 的向量检索和 GPU Top-K 规约，设计了从系统 recall 到算子 oracle 的分层测试方案。

主要结论：
- Faiss/cuVS 风格规约测试 hack 负例可被本文 source-consistency 检出
- 概率模型可直接从 `K` 和 `thread_topk` 推出 tiered 的期望 recall
- 在固定 `K=20` 时，合法变体贴近理论线；减小 `thread_topk` 时理论与实测同步下降
- 错误注入变体的 recall 明显低于理论线，说明 source consistency + recall oracle 能发现实现错误影响
