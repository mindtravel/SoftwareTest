# External Neighbor Routing Pre-Experiment

This experiment scans database vectors with insituann IVF-Flat and measures the
nearest cross-cluster neighbor structure for routed IVF design.

## Build

```bash
cmake --build build --target exp_external_neighbor_routing -j 8
```

## Run

```bash
./experiments/bin/exp_external_neighbor_routing <size> <n_clusters> <nprobe> <max_external_k> <batch_size> <kmeans_iters>
```

Example:

```bash
./experiments/bin/exp_external_neighbor_routing 10M 4096 64 128 10000 10
./experiments/bin/exp_external_neighbor_routing 10M 16384 64 128 10000 10
./experiments/bin/exp_external_neighbor_routing 10M 65536 64 128 10000 10
```

Outputs are written to:

```text
experiments/outputs/04_external_neighbor_routing/sift_<size>_nclusters<n_clusters>/
```

## Outputs

- `summary.csv`: radius, ratio, rank, bucket size, and next-cluster count percentiles.
- `found_by_k.csv`: external-neighbor found rate for K values not exceeding `max_external_k`.
- `cluster_stats.csv`: per-cluster bucket size, external found count, next-cluster count, and Top-L coverage.
- `topL_coverage.csv`: unweighted and point-weighted Top-L next-cluster coverage.
- `boundary_summary.csv`: boundary-point statistics for rho <= 1.05, 1.10, 1.20, 1.50.
- `rho_cdf.csv`: CDF data for r_ext / r1.
- `rho_capped_cdf.csv`: CDF data for min(r_ext / r1, 10).
- `rho_log_cdf.csv`: CDF data for log10(r_ext / r1).
- `point_next_cluster_i32.bin`: compact-order per-point nearest external cluster id, consumed by Step1 coverage experiments.
- `point_external_rank_i32.bin`: compact-order per-point external rank.

## Plot

```bash
python3 experiments/04_external_neighbor_routing/plot.py \
  experiments/outputs/04_external_neighbor_routing/sift_10M_nclusters4096
```

