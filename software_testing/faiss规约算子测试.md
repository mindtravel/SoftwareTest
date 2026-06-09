# Faiss 规约算子测试与容差逻辑

本文只整理 Faiss 在 Top-K / KNN 结果测试中的判定方式，不讨论 WarpSelect、BlockSelect、Heap 等具体实现细节。目标是为 InSituANN 的 generalized reduce / select-k / IVF 精筛结果测试提供统一参考。

## 核心原则

Faiss 的测试逻辑是：距离优先，idx 在 tie 时放宽。

Top-K 结果不应简单用 `(distance, idx)` 逐元素强相等判断正确性。并行规约、heap 更新、warp/block merge 的处理顺序不同，都会导致相同距离候选的 id 顺序不稳定。只要距离正确、id 合法、tie group 内候选集合合理，就应判定为通过。

## 距离比较

距离矩阵先整体比较，常见容差为 `1e-5` 量级。

Faiss 中常见写法：

```python
np.testing.assert_allclose(Dref, Dnew, rtol=1e-5)
np.testing.assert_array_almost_equal(Dref, Dnew, decimal=5)
```

含义：

- `Dref` 和 `Dnew` 的排序距离序列必须基本一致。
- 浮点计算顺序不同导致的微小误差允许存在。
- 不能因为 idx tie 放宽而放宽距离错误。

## idx 比较

idx 比较分两种情况：

- 若某一行 `Iref[i]` 与 `Inew[i]` 完全一致，直接通过。
- 若 idx 不一致，不立即判错，而是按距离划分 tie group。

对每个非边界 tie group：

```text
set(Iref[group]) == set(Inew[group])
```

也就是说，同一距离组内只比较 id 集合，不比较 id 顺序。

## tie group 的浮点容差

距离分组不能只依赖 `distance == distance`。Faiss 的 `check_ref_knn_with_draws` 会用距离容差聚类，例如使用：

```text
threshold = rtol * max(Dref[row])
```

这样可以把浮点误差范围内的距离视为同一组，避免因为计算顺序不同导致本应属于 tie 的候选被错误拆开。

## 最后一档 tie 的处理

Top-K cutoff 可能落在一组相同距离候选中间，因此最后一个 tie group 不能严格比较 id 集合。

例子：`k=10`，第 10 名距离为 `1.0`，但还有多个候选距离也是 `1.0`。不同实现可能返回这些同距离候选中的不同子集，这些结果都合法。

因此最后一档 tie group 只检查：

- 输出 id 合法。
- 输出 id 对应的真实距离正确。
- 输出距离序列满足容差。

不要求最后一档 tie group 的 id 集合和 reference 完全一致。

## 单个输出合法性

即使 tie 放宽，每个输出项仍必须满足基本合法性：

- `idx` 在输入范围内。
- 同一行内不应出现重复 `idx`。
- `out_dist` 必须等于 `input_dist[row][idx]`，允许 `1e-5` 量级误差。
- 输出距离序列应与 CPU reference 的 top-k 距离序列一致。

典型现象：

```text
got 1888 1.3272 ref 455 1.3272 absdiff 0
```

这不应判为失败。两个 id 不同，但距离完全相同，属于 tie 下的合法不稳定选择。

## 推荐判定流程

对 InSituANN 的 generalized reduce / select-k 测试，推荐按以下顺序判断：

1. 检查输出数量为 `k`。
2. 检查每个输出 `idx` 合法。
3. 检查同一行内没有重复 `idx`。
4. 检查 `out_dist` 与 `input_dist[row][idx]` 一致。
5. 检查输出距离序列与 CPU reference 距离序列在 `1e-5` 量级内一致。
6. 按距离容差划分 tie group。
7. 对非最后一档 tie group，比较 reference 和实现输出的 id 集合。
8. 对最后一档 tie group，只检查距离和 id 合法性，不强制 id 集合相同。

## 对测试实现的要求

建议在测试代码中封装公共 helper，例如：

```text
compare_topk_with_ties(reference_dist, reference_idx, output_dist, output_idx, input_dist, rows, n, k)
```

所有 reducer backend 共用这一套判定逻辑，避免不同 backend 的正确性标准不一致。

该 helper 不应依赖某个 backend 的实现细节，只描述结果语义：返回的是否是合法 top-k。

## 适用范围

适用于：

- generalized reduce correctness。
- row-wise select-k correctness。
- candidate-list reduce correctness。
- IVF coarse / fine top-k 合并结果测试。
- GPU 与 CPU reference 对比测试。

不适用于：

- 要求稳定排序的 API 测试。
- 明确规定 tie-break by id 的算法测试。
- 性能 benchmark 本身。

如果某个接口承诺稳定 tie-break，则应在该接口内部先做 canonicalize，例如对同距离段按 id 排序，然后再使用更严格的比较。

## Faiss 风格判定的不完美之处

Faiss 风格 evaluator 适合作为 Top-K / KNN 测试的参考，但它不是完美 oracle。它解决的是“同距离候选顺序不稳定”问题，而不是证明所有规约实现都完全正确。

主要局限：

- 如果只比较输出距离序列，可能漏掉 `idx` 和 `distance` 配对错误。例如输出距离仍是 reference 的 `1.0`，但对应 `idx` 在原始输入中的真实距离其实是 `1.5`，朴素距离比较会通过。
- tie group 内比较 id 集合可以避免顺序误报，但最后一档 tie group 通常会放宽，因此边界处的候选集合无法完全验证。
- 使用 `rtol * max_distance` 做距离聚类是工程折中。距离尺度很大或很小时，分组阈值可能过宽或过窄。
- 如果输入数据本身存在大量相同距离，reference 的 id 顺序不具备唯一性，测试只能验证“合法 top-k”，不能验证“唯一 top-k”。
- 如果某个 API 明确承诺稳定 tie-break，例如同距离按 id 升序，则 Faiss 风格放宽不适用，必须增加稳定排序检查。

因此在 InSituANN 中使用这类 evaluator 时，应至少额外检查：

1. 输出 `idx` 在合法范围内。
2. 同一行内没有重复 `idx`。
3. `out_dist` 必须等于 `input_dist[row][out_idx]`，允许小浮点误差。
4. 输出距离序列与 reference top-k 距离序列一致。
5. 非最后一档 tie group 的 id 集合一致。

可以构造一个独立的说明性负例：

```text
input distance: id0=1.0, id1=1.0, id2=1.0, id3=2.0, id4=1.5
reference:      (id0,1.0), (id1,1.0), (id2,1.0), (id3,2.0)
buggy output:   (id0,1.0), (id4,1.0), (id2,1.0), (id3,2.0)
```

这个 buggy output 的距离序列和 reference 完全一致，但 `(id4,1.0)` 是无效配对，因为 `id4` 的真实距离是 `1.5`。所以正式 evaluator 必须检查 `idx -> actual distance`，但不要求输出 idx 与 reference idx 完全一致，不能只检查排序后的距离。

结论：Faiss 风格逻辑应该作为“避免 tie 误报”的测试口径，而不是降低正确性要求。它需要和 id 合法性、去重、真实距离回查一起使用。

## Key/Value 脱配负例

独立 demo：`software_testing/experiments/reference_demos/faiss_reduce_evaluator_demo.py`。

该 demo 模拟一个两阶段 Top-K 规约：先分块生成 local sorted candidates，再做全局 merge。故意引入的 bug 不是事后改写最终结果，而是在 cutoff rank 的 writeback 阶段让 key/dist 通道和 value/id 通道脱配：输出距离来自正确 top-k 候选，但输出 id 来自 merge 队列后面的另一个候选。

示例输出：

```text
reference idx=[0, 1, 2, 3] dist=[1.0, 2.0, 3.0, 4.0]
buggy     idx=[0, 1, 2, 5] dist=[1.0, 2.0, 3.0, 4.0]
faiss_style_check=PASS
source_consistency_check=FAIL
```

这说明 Faiss 风格 evaluator 在最后一档 tie group 上可能被 key/value 脱配错误骗过。正式测试不能只复刻 Faiss 的距离序列和 tie group 集合比较，还必须使用 source-consistency check：允许同距离下选择不同 idx，但必须回查 `out_dist == input_dist[row][out_idx]`。
