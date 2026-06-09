# cuVS 规约算子测试与容差逻辑

本文只整理 cuVS 在 KNN / ANN / Top-K 结果测试中的判定方式，不讨论具体 kernel 或算法实现。目标是和 `faiss规约算子测试.md` 对照，提炼 InSituANN 规约测试应采用的结果判定口径。

## 主要测试入口

cuVS 的相关测试逻辑主要分布在：

- `/workspace/lzx/cuvs/cpp/tests/neighbors/ann_utils.cuh`
- `/workspace/lzx/cuvs/cpp/tests/neighbors/knn_utils.cuh`
- `/workspace/lzx/cuvs/cpp/tests/test_utils.h`
- `/workspace/lzx/cuvs/python/cuvs/cuvs/tests/ann_utils.py`

典型调用：

- ANN / IVF / CAGRA 等近似索引用 `eval_neighbours(...)` 检查 recall。
- Brute force 精确搜索用 `devArrMatchKnnPair(...)` 对比 reference 和 output。
- Python 测试多用 `calc_recall(...)`，只比较每行 id 集合交集比例。

## 距离容差

cuVS 的通用近似比较器是 `CompareApprox<T>(eps)`。

逻辑等价于：

```text
diff = abs(a - b)
m = max(abs(a), abs(b))
ratio = diff > eps ? diff / m : diff
pass = ratio <= eps
```

特点：

- 小误差 `diff <= eps` 时按绝对误差接受。
- 大误差时按相对误差接受。
- 常见 eps 取值在测试里包括 `0.001f`、`1e-4` 等，具体由测试目标决定。

这和 Faiss 常见的 `rtol=1e-5` / `decimal=5` 不完全相同。cuVS 的 `CompareApprox` 是“绝对误差和相对误差混合”的工程比较器。

## idx/dist pair 判定

cuVS 在 `ann_utils.cuh` 中定义了：

```text
idx_dist_pair::operator==
```

语义是：

```text
if idx 相等 -> match
else if dist 近似相等 -> match
else -> mismatch
```

也就是说，cuVS 对 KNN pair 的比较是“id 相等或距离近似相等”。这和 Faiss 的 tie group 思路类似：当 id 不一致但距离相同或近似相同时，认为这是 tie 下的合法差异。

`devArrMatchKnnPair(...)` 会逐行构造 `(dist, idx)` pair，必要时先排序，然后对每个 rank 使用上述 `idx_dist_pair` 比较。

## recall 判定

cuVS 的 ANN 测试大量使用 recall 口径。

C++ `calc_recall(expected_idx, actual_idx, rows, cols)`：

- 对每个 query 的每个 actual id，在同 query 的 expected top-k id 中查找。
- 找到则计为 match。
- recall = `match_count / (rows * cols)`。

Python `calc_recall(ann_idx, true_nn_idx)`：

```python
for each row:
    n += intersect1d(ann_idx[row], true_nn_idx[row]).size
recall = n / ann_idx.size
```

因此 Python 侧是纯集合交集 recall，不看距离，也不看 rank 顺序。

## 带距离的 recall

C++ 还有带距离版本：

```text
calc_recall(expected_idx, actual_idx, expected_dist, actual_dist, rows, cols, eps)
```

对于每个 actual `(idx, dist)`，它会扫描 expected top-k，若满足：

```text
actual_idx == expected_idx || actual_dist ~= expected_dist
```

则计为 match。

这意味着：

- id 命中一定算正确。
- id 不同但距离近似相等也算正确，用于处理 tie 或等价近邻。
- 但它不回查 `actual_dist` 是否真的等于 `input_dist[actual_idx]`。

## 唯一性检查

`eval_recall(...)` 和 `eval_neighbours(...)` 默认会调用 `check_unique_indices(...)`。

该检查确保：

- 同一 query 的结果中不应有重复 id。
- `numeric_limits<T>::max()` 被视作特殊 sentinel，不作为普通 duplicate 处理。
- 可通过 `max_duplicates` 放宽重复数量。

这点比单纯 recall 更强，因为纯 recall 可能无法显式暴露重复输出。

## 与 Faiss 口径的差异

Faiss 风格：

- 先比较距离序列。
- 对 tie group 比较 id 集合。
- 最后一档 tie group 通常放宽。

cuVS 风格：

- ANN 主要看 recall。
- 精确 KNN pair 比较中，`idx 相等或 dist 近似相等` 即通过。
- 默认检查输出 id 唯一性。
- 没有像 Faiss 那样显式构造 tie group 并跳过最后一组，而是用 pair 的“idx or dist”相等关系隐式处理 tie。

## 不完美之处

cuVS 的测试口径也不是完美 oracle。

主要风险：

- 带距离 recall 和 `devArrMatchKnnPair` 都可能接受 `idx` 不同但 `dist` 近似相等的结果，这对 tie 是合理的，但不能证明 `(idx, dist)` 配对真实有效。
- 如果规约出现 key/value 脱配，输出 `dist` 可能等于某个 reference 距离，但 `idx` 实际对应另一个距离；只看 `idx or dist` 的 pair 比较可能漏掉这类错误。
- Python `calc_recall` 完全不看距离，不能发现距离错误或 key/value 脱配。
- ANN recall 阈值是系统级正确性口径，不适合证明底层 top-k reducer 的精确正确性。

## 对 InSituANN 的启发

InSituANN 的 reducer correctness 不应只照搬 cuVS 的 recall 或 `idx or dist` pair 逻辑。推荐组合使用：

1. 距离序列与 CPU reference 在容差内一致。
2. 输出 id 合法且同一行内无重复。
3. 对每个输出 pair，回查 `out_dist == input_dist[row][out_idx]`，同时允许同距离下选择不同 idx。
4. 对非边界 tie group，比较 id 集合。
5. 对最后一档 tie group，可放宽 id 集合，但不能放宽 pair 回查。
6. ANN/E2E 测试可以使用 recall，但 reducer 单测必须使用更强 oracle。

简言之：cuVS 的测试逻辑适合系统级 ANN recall 和精确 KNN 的工程容差比较，但对底层规约算子，仍必须额外加入 key/value 配对有效性检查。

## Key/Value 脱配负例

与 Faiss 文档中的 demo 相同，`software_testing/experiments/reference_demos/faiss_reduce_evaluator_demo.py` 也可以解释 cuVS 风格测试的盲点。

cuVS 的 KNN pair 判断是：

```text
idx 相等 || dist 近似相等
```

因此当规约在 cutoff rank 发生 key/value 通道脱配时，可能出现：

```text
reference idx=[0, 1, 2, 3] dist=[1.0, 2.0, 3.0, 4.0]
buggy     idx=[0, 1, 2, 5] dist=[1.0, 2.0, 3.0, 4.0]
cuvs_devArrMatchKnnPair=PASS
source_consistency_check=FAIL
```

这不是要求 `buggy idx` 必须等于 `reference idx`。真正的问题是 `idx=5` 的源距离是 `5.0`，但输出距离写成了 `4.0`。同距离下选择不同 id 是允许的，id 与输出距离不匹配是不允许的。

因此 InSituANN 的 reducer 单测应使用 source-consistency check：输出 id 可以不同于 reference id，但每个 `(out_idx, out_dist)` 必须能在输入距离表中自洽。
