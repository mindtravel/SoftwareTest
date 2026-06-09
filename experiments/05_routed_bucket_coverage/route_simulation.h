#pragma once

#include <vector>

#include "cuda/dataset/dataset.cuh"

namespace insituann::experiments::routed_bucket_coverage {

struct RoutedResult {
    bool hit = false;
    int visited_buckets = 0;
    int scanned_vectors = 0;
};

struct AggregateResult {
    long long hit = 0;
    long long visited_sum = 0;
    long long scanned_sum = 0;
};

struct ClusterScoreTailDiagnostic {
    bool seed_hit = false;
    bool centroid_tail_hit = false;
    bool routed_tail_hit = false;
    bool candidate_has_gt = false;
    int gt_candidate_rank = 0;
};

std::vector<RoutedResult> simulate_dynamic_routed_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    int route_top_t,
    const std::vector<int>& budgets);

std::vector<RoutedResult> simulate_oracle_1hop_query(
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    const std::vector<int>& budgets);

std::vector<RoutedResult> simulate_vote_routed_query(
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    const std::vector<int>& budgets);

std::vector<RoutedResult> simulate_top_candidate_vote_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    int route_top_t,
    const std::vector<int>& budgets);

std::vector<RoutedResult> simulate_rank_filtered_top_candidate_vote_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int centroid_seed_budget,
    int route_top_t,
    int max_external_rank,
    const std::vector<int>& budgets);

std::vector<RoutedResult> simulate_cluster_score_routed_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int centroid_seed_budget,
    const std::vector<int>& budgets);

std::vector<RoutedResult> simulate_iterative_cluster_score_routed_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int centroid_seed_budget,
    int route_round_size,
    const std::vector<int>& budgets);

ClusterScoreTailDiagnostic diagnose_cluster_score_tail_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int centroid_seed_budget,
    int budget);

}  // namespace insituann::experiments::routed_bucket_coverage
