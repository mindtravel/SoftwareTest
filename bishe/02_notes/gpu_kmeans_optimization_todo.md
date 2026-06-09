# GPU KMeans 优化待办

本文记录当前 GPU KMeans 实现中后续可逐项推进的优化项。原则是先处理会破坏 GPU 流水和产生数量级开销的问题，再处理 kernel 局部优化。

## 1. 去掉每个 batch 的 host 同步

优先级：最高

当前问题：

`gpu_kmeans_lloyd_with_workspace` 在每个 batch 内为了得到 `h_num_runs`，执行了 `cudaMemcpyAsync(d_num_runs -> h_num_runs)` 后立刻 `cudaStreamSynchronize(stream[cur_buf])`。100M 数据下 `B=32768`，每轮约 3052 个 batch，20 轮会产生约 6 万次 host 同步，双缓冲和异步流水会被频繁打断。

当前链路：

```cpp
CUB RunLengthEncode -> d_num_runs
cudaMemcpyAsync(d_num_runs -> h_num_runs)
cudaStreamSynchronize(stream[cur_buf])
int h_num_runs = *h_num_runs
kernel_segmented_accum_v2<<<h_num_runs, ...>>>
```

目标做法：

把 `num_runs` 保留在 device 侧，host 不再读取它。`kernel_segmented_accum_v2` 改为接收 `const int* d_num_runs`，host 侧用上界 `min(curB, k)` 启动 grid，kernel 内部读取真实 active cluster 数并提前 return。

拟实现步骤：

1. 修改 `kernel_segmented_accum_v2` 的签名，增加 `const int* d_num_runs` 和 `int curB` 参数。
2. kernel 内部执行：

```cpp
int num_active = *d_num_runs;
int idx = blockIdx.x;
if (idx >= num_active) return;

int seg_start = cluster_offsets[idx];
int seg_end = (idx + 1 < num_active) ? cluster_offsets[idx + 1] : curB;
```

3. host 侧删除 `cudaMemcpyAsync(cur_env.h_num_runs, ...)`。
4. host 侧删除 `cudaStreamSynchronize(stream[cur_buf])`。
5. host 侧删除 `cudaMemcpyAsync(cur_env.d_run_offsets + h_num_runs, &curB, ...)`。
6. host 侧改为：

```cpp
int max_active = std::min(curB, k);
kernel_segmented_accum_v2<<<max_active, block_threads, 0, stream[cur_buf]>>>(
    reinterpret_cast<const float4*>(d_data_cur),
    cur_env.d_sorted_vals,
    cur_env.d_run_offsets,
    cur_env.d_unique_ids,
    cur_env.d_num_runs,
    curB,
    d_accum,
    d_counts,
    dim_v4);
```

验证点：

- 编译 `test_ivfflat_search_deep`、`test_ivfflat_search_text`、`test_ivfflat_search_sift`。
- 小规模 smoke test 对比修改前后的 recall 和 cluster counts。
- 观察日志中每轮耗时是否下降。
- 用 `nvidia-smi dmon` 或 Nsight 观察 GPU 利用率是否更连续。

风险：

- kernel 启动 block 数会使用上界 `min(curB, k)`，可能有少量空 block。
- `kernel_segmented_accum_v2` 当前要求 `dim % 4 == 0`，SIFT/DEEP/TEXT 当前维度满足，但后续通用化要补 remainder。

## 2. 评估 sort-by-cluster 累加是否优于 atomic 累加

优先级：高

当前问题：

当前每个 batch 通过 `SortPairs + RunLengthEncode + ExclusiveSum + segmented_accum` 降低 atomic 竞争；`main` 分支则是直接 `kernel_accum_from_assign` 原子累加。对于 `k=131072, B=32768`，平均每个 cluster 在 batch 内样本数较少，atomic 竞争可能并不严重，CUB 排序反而可能成为主要开销。

拟实现方向：

1. 保留当前 segmented accumulate 路径。
2. 增加可切换的 atomic accumulate 路径，用于 benchmark。
3. 根据 `curB / k`、`k`、`dim` 做策略选择：

```text
如果 k 很大且 batch 内平均每簇样本数低，倾向 atomic。
如果 k 较小或簇冲突明显，倾向 segmented accumulate。
```

验证点：

- 同一数据集、同一 `nlist`、同一 `B/Ktile`，比较单轮 KMeans 时间。
- 记录 `SIFT100M`、`DEEP100M`、`TEXT100M` 三个数据集。
- 确认 objective 和 recall 不发生异常变化。

## 3. 调整 `B` 和 `Ktile`

优先级：高

当前配置：

```cpp
const int B = 1 << 15;     // 32768
const int Ktile = 4096;
```

当前问题：

100M 数据每轮约 3052 个 batch；`k=131072` 时每 batch 有 32 个 Ktile。每轮约 9.7 万次 GEMM，20 轮接近 200 万次 GEMM launch。

拟实现方向：

1. 在显存允许时增大 `B`，减少 batch 数。
2. 在显存允许时增大 `Ktile`，减少每 batch 的 GEMM 次数。
3. 每组配置记录显存占用、单轮耗时、是否 OOM。

建议测试矩阵：

```text
B:      32768, 65536, 131072
Ktile:  4096, 8192
```

注意：

`d_dot` 显存约为 `B * Ktile * sizeof(float)`，双流下需要乘 2。`B=65536, Ktile=8192` 时单个 `d_dot` 约 2GB，双流约 4GB。

## 4. 减少 `cublasSetStream` 调用

优先级：中高

当前问题：

`cublasSetStream(handle, stream[cur_buf])` 位于 Ktile 内层循环。100M/131072/20iter 下，这是百万级 host API 调用。

拟实现方向：

1. 为两个 CUDA stream 各创建一个 cuBLAS handle。
2. workspace 初始化时固定每个 handle 对应的 stream。
3. Ktile 循环内只选择对应 handle，不再反复 `cublasSetStream`。

验证点：

- 确认两个 handle 的 math mode 都设置为 `CUBLAS_TF32_TENSOR_OP_MATH`。
- 比较 CPU launch overhead 和单轮耗时。

## 5. 优化 in-place reorder

优先级：中

当前问题：

`ivf_kmeans_inplace` 虽然避免了额外的全量数据副本，但仍有 `h_assign(n)`、`h_assign_backup(n)`、`reordered_indices(n)`。此外 `cpu_cluster_reorder_vectors_inplace` 是 swap-based American Flag，100M 向量会产生大量随机内存交换，cache locality 差。

拟实现方向：

1. 如果内存允许，保留 out-of-place reorder 快路径用于实验。
2. 如果必须 in-place，考虑 chunk-based 半外排，减少随机 swap。
3. 将 cluster id 保持为 `int32`，避免不必要的 `idx_t` 大小扩张。

验证点：

- 单独记录 KMeans training 时间和 reorder 时间。
- 比较 in-place 与 out-of-place 的耗时和峰值内存。

## 6. 优化 centroid 初始化

优先级：中

当前问题：

`init_centroids_by_sampling` 的 random fallback 仍会构造 `std::vector<int> indices(n)`，100M 时约 400MB，并且需要初始化 `[0..n)`。

拟实现方向：

1. 用 Floyd sampling 或 reservoir sampling 选 `k` 个不重复样本。
2. 或使用确定性 stride/hash 采样。
3. 避免构造长度为 `n` 的索引数组。

验证点：

- 初始化时间。
- 初始 objective。
- 最终 recall 和 search latency 是否稳定。

## 7. 评估 warp-reduce best update

优先级：中

当前实际调用的是 `kernel_update_best_from_dotT`，每个线程处理一个数据点并串行扫描 `curK` 个 centroid。代码中已有 `kernel_update_best_from_dotT_warp_reduce`，但当前路径没有使用。

拟实现方向：

1. 增加可切换路径，比较普通版本和 warp-reduce 版本。
2. 当 `curK` 较大时用 warp-reduce，当 `curK` 较小时保留当前版本。

验证点：

- 单 batch kernel 时间。
- 全轮 KMeans 时间。
- best assignment 是否一致。

## 8. 预计算 base vector norm

优先级：中低

当前问题：

每轮每 batch 都会重新计算 `xnorm2`，数据本身不变。20 轮会重复 20 次全量 norm pass。

拟实现方向：

1. 如果内存允许，预计算 `n` 个 base vector norm。
2. 每个 batch 直接从预计算数组切片读取。

代价：

100M 个 float norm 约 400MB。

验证点：

- 单轮耗时变化。
- 显存或主存压力是否可接受。

## 9. 给 debug 检查加编译期开关

优先级：低

当前问题：

热路径中有大量 `cudaGetLastError()` 和日志检查。虽然通常不强制同步，但百万级 kernel launch 下仍有 CPU overhead。

拟实现方向：

1. 增加 `KMEANS_DEBUG_CHECKS` 宏。
2. debug build 打开详细检查。
3. 正式实验关闭热路径检查，仅保留关键边界错误检查。

验证点：

- 编译 debug/release 两种模式。
- 正式实验日志不再刷屏。

