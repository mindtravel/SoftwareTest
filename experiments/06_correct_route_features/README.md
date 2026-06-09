# Correct Route Features

Experiment 06 studies the seed vectors that contain a correct one-hop route.

A correct route edge is counted when:

```text
GT bucket is not in the seed centroid buckets
and a scanned seed vector has point_next == GT bucket
```

## Usage

```bash
./experiments/bin/exp_correct_route_features \
  <size> <n_clusters> <max_centroid_k> <n_query> <coarse_batch_size> <kmeans_iters> [seed_list]
```

Example:

```bash
./experiments/bin/exp_correct_route_features 10M 131072 128 10000 10000 10 32,64,96
```

## Inputs

This experiment requires Experiment 04 outputs for the same `size` and `n_clusters`:

```text
point_next_cluster_i32.bin
point_external_rank_i32.bin
```

## Outputs

Results are written to:

```text
experiments/outputs/06_correct_route_features/sift_<size>_nclusters<n_clusters>/
```

Files:

- `summary.csv`: seed hit/miss counts and how often seed misses still contain a correct one-hop edge.
- `correct_edge_hist.csv`: per-correct-edge feature histograms, including seed rank, query-distance rank among correct edges, query-distance rank among all route edges, rank among low-external-rank edges, same-next-cluster rank, and distance ratio to the nearest route edge.
- `query_level_hist.csv`: per-query histograms such as GT bucket vote count and vote rank.
