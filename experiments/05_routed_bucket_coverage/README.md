# Routed Bucket Coverage

Step 1 validation for segment-routed IVF. It compares whether dynamic routed bucket selection reaches the ground-truth nearest-neighbor bucket more often than centroid-only probing at the same bucket budgets.

## Usage

```bash
./experiments/bin/exp_routed_bucket_coverage \
  <size> <n_clusters> <max_centroid_k> <p> <unused_R> <n_query> <coarse_batch_size> <kmeans_iters> <topT_list> [seed_list]
```

Example:

```bash
./experiments/bin/exp_routed_bucket_coverage 10M 131072 128 4 2 10000 10000 10 16,32,64
```

Arguments:

- `size`: SIFT subset size, for example `1M`, `10M`, `100M`, `1B`.
- `n_clusters`: IVF cluster count. Must match the output of experiment 04.
- `max_centroid_k`: number of nearest centroids fetched per query for centroid baseline and routed seed buckets.
- `p`: number of initial centroid buckets for routed search.
- `unused_R`: kept only for command-line compatibility with earlier results.
- `n_query`: number of SIFT query vectors to evaluate.
- `coarse_batch_size`: query batch size used by GPU coarse stage. Lower it if Stage1 OOMs.
- `kmeans_iters`: kmeans iterations.
- `topT_list`: comma-separated counts of current nearest scanned candidates used for routing, for example `16,32,64`.
- `seed_list`: optional comma-separated centroid seed budgets. Defaults to `p,32,64,96`.

## Input Dependency

This experiment requires:

```text
experiments/outputs/04_external_neighbor_routing/sift_<size>_nclusters<n_clusters>/point_next_cluster_i32.bin
```

Generate it first with `exp_external_neighbor_routing` using the same `size` and `n_clusters`.

For each scanned database vector, `point_next_cluster_i32.bin` provides the precomputed external-neighbor target cluster used as a possible next route.

## Output

The result is written to:

```text
experiments/outputs/05_routed_bucket_coverage/sift_<size>_nclusters<n_clusters>/coverage.csv
```

Columns:

- `method`: `centroid`, `dynamic_routed`, `top_candidate_vote`, `rank_filtered_top_candidate_vote`, `vote_routed`, or `oracle_1hop`.
- `visited_buckets`: nominal bucket budget.
- `covered`: number of valid queries whose ground-truth bucket was visited.
- `coverage`: `covered / valid_queries`.
- `avg_visited_buckets`: actual unique buckets visited on average.
- `avg_scanned_vectors`: average number of vectors scanned by the routed simulation.
- `config`: method configuration label.

`dynamic_routed` first visits `seed` centroid buckets, then scans visited buckets, updates the query-local nearest-candidate heap, and chooses later buckets from the `point_next` targets of the current top-T scanned candidates. The emitted variants are controlled by `seed_list` and `topT_list`.

`oracle_1hop` is an upper-bound check for the single-link signal: after scanning the seed centroid buckets, it counts a hit if any scanned vector's `point_next` points directly to the ground-truth bucket and there is remaining bucket budget to take that route.

`vote_routed` scans the seed centroid buckets, counts votes for each `point_next`
target cluster, and fills the remaining bucket budget with the most frequently
voted clusters before falling back to centroid order.

`top_candidate_vote` is query-aware: it scans the seed centroid buckets, keeps
only the current top-T nearest scanned vectors for the query, votes with their
`point_next` target clusters, then fills the remaining bucket budget by vote
rank before falling back to centroid order.

`rank_filtered_top_candidate_vote` additionally filters routing edges by
`point_external_rank_i32.bin`, keeping only edges whose external neighbor rank is
at most `4`, `8`, `16`, or `32`.
