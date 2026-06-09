#include "experiments/05_routed_bucket_coverage/route_simulation.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace insituann::experiments::routed_bucket_coverage {

struct VectorCandidate {
    float dist;
    int next_cluster;
    bool operator<(const VectorCandidate& other) const {
        return dist < other.dist;  // priority_queue keeps the worst candidate on top.
    }
};

struct ClusterScoreFeatures {
    int cluster_id = -1;
    int edge_count = 0;
    int rank2_count = 0;
    int rank4_count = 0;
    int best_ext_rank = 1 << 30;
    int best_seed_rank = 1 << 30;
    int seed_mask_words[4] = {0, 0, 0, 0};
    float min_dist = 0.0f;
    float top4_dist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int top4_size = 0;
};

struct ClusterScoreRoutePlan {
    std::unordered_set<int> seed_visited;
    std::vector<int> routed_clusters;
    int scanned_vectors = 0;
    int gt_candidate_rank = 0;
};

static inline float l2_sq(const float* q, const float* x, int dim) {
    float s = 0.0f;
    for (int d = 0; d < dim; ++d) {
        float diff = q[d] - x[d];
        s += diff * diff;
    }
    return s;
}

static void push_vector_candidate(
    std::priority_queue<VectorCandidate>& heap,
    int capacity,
    float dist,
    int next_cluster)
{
    if (next_cluster < 0 || capacity <= 0) return;
    if ((int)heap.size() < capacity) {
        heap.push(VectorCandidate{dist, next_cluster});
    } else if (dist < heap.top().dist) {
        heap.pop();
        heap.push(VectorCandidate{dist, next_cluster});
    }
}

static void insert_top4(ClusterScoreFeatures& f, float dist) {
    int pos = f.top4_size;
    if (pos < 4) {
        f.top4_dist[pos] = dist;
        f.top4_size++;
    } else if (dist >= f.top4_dist[3]) {
        return;
    } else {
        pos = 3;
        f.top4_dist[pos] = dist;
    }
    while (pos > 0 && f.top4_dist[pos] < f.top4_dist[pos - 1]) {
        std::swap(f.top4_dist[pos], f.top4_dist[pos - 1]);
        pos--;
    }
}

static int popcount32(int x) {
    return __builtin_popcount((unsigned int)x);
}

static int seed_diversity(const ClusterScoreFeatures& f) {
    return popcount32(f.seed_mask_words[0]) + popcount32(f.seed_mask_words[1]) +
           popcount32(f.seed_mask_words[2]) + popcount32(f.seed_mask_words[3]);
}

static std::vector<RoutedResult> evaluate_visit_order(
    const std::vector<int>& visit_order,
    int gt_bucket,
    int scanned_vectors,
    const std::vector<int>& budgets)
{
    std::vector<RoutedResult> results(budgets.size());
    std::unordered_set<int> prefix_seen;
    size_t next_result = 0;
    bool hit = false;
    for (int cid : visit_order) {
        if (!prefix_seen.insert(cid).second) continue;
        if (cid == gt_bucket) hit = true;
        while (next_result < budgets.size() &&
               (int)prefix_seen.size() >= budgets[next_result]) {
            results[next_result].hit = hit;
            results[next_result].visited_buckets = (int)prefix_seen.size();
            results[next_result].scanned_vectors = scanned_vectors;
            next_result++;
        }
    }
    while (next_result < budgets.size()) {
        results[next_result].hit = hit;
        results[next_result].visited_buckets = (int)prefix_seen.size();
        results[next_result].scanned_vectors = scanned_vectors;
        next_result++;
    }
    return results;
}

static std::vector<int> build_visit_order(
    const idx_t* centroid_ids,
    const std::vector<int>& routed_clusters,
    const std::unordered_set<int>& initial_visited,
    int seed_budget,
    int max_budget,
    int n_clusters)
{
    std::unordered_set<int> visited = initial_visited;
    std::vector<int> visit_order;
    visit_order.reserve((size_t)max_budget);
    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid >= 0 && cid < n_clusters) visit_order.push_back(cid);
    }
    for (int cid : routed_clusters) {
        if ((int)visit_order.size() >= max_budget) break;
        if (cid >= 0 && cid < n_clusters && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }
    int centroid_pos = seed_budget;
    while ((int)visit_order.size() < max_budget && centroid_pos < max_budget) {
        int cid = (int)centroid_ids[centroid_pos++];
        if (cid >= 0 && cid < n_clusters && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }
    return visit_order;
}

static ClusterScoreRoutePlan build_cluster_score_route_plan(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int seed_budget)
{
    ClusterScoreRoutePlan plan;
    std::unordered_map<int, ClusterScoreFeatures> features;
    float best_global_route_dist = 0.0f;
    bool have_route_edge = false;

    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid < 0 || cid >= dataset.cluster_info.k) continue;
        if (!plan.seed_visited.insert(cid).second) continue;

        const int off = (int)dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        plan.scanned_vectors += cnt;
        for (int j = 0; j < cnt; ++j) {
            const int compact = off + j;
            const int next = point_next[(size_t)compact];
            if (next < 0 || next >= dataset.cluster_info.k || plan.seed_visited.count(next)) continue;

            const float* x = dataset.reordered_data + (size_t)compact * dim;
            const float dist = l2_sq(query, x, dim);
            if (!have_route_edge || dist < best_global_route_dist) {
                best_global_route_dist = dist;
                have_route_edge = true;
            }

            ClusterScoreFeatures& f = features[next];
            if (f.edge_count == 0) {
                f.cluster_id = next;
                f.min_dist = dist;
            } else {
                f.min_dist = std::min(f.min_dist, dist);
            }
            f.edge_count++;

            const int ext_rank = point_external_rank[(size_t)compact];
            if (ext_rank > 0) {
                if (ext_rank <= 2) f.rank2_count++;
                if (ext_rank <= 4) f.rank4_count++;
                f.best_ext_rank = std::min(f.best_ext_rank, ext_rank);
            }
            f.best_seed_rank = std::min(f.best_seed_rank, i + 1);
            const int word = i / 32;
            const int bit = i % 32;
            if (word >= 0 && word < 4) f.seed_mask_words[word] |= (1 << bit);
            insert_top4(f, dist);
        }
    }

    std::vector<std::pair<double, int>> scored;
    scored.reserve(features.size());
    const double best_dist = have_route_edge ? std::max((double)best_global_route_dist, 1e-12) : 1.0;
    for (const auto& kv : features) {
        const ClusterScoreFeatures& f = kv.second;
        const int ext = f.best_ext_rank < (1 << 30) ? f.best_ext_rank : 129;
        double top4_sum = 0.0;
        for (int i = 0; i < f.top4_size; ++i) top4_sum += f.top4_dist[i];
        const double top4_avg = f.top4_size > 0 ? top4_sum / (double)f.top4_size : (double)f.min_dist;
        const double score =
            3.0 * std::log1p((double)f.rank2_count) +
            2.0 * std::log1p((double)f.rank4_count) +
            1.0 * std::log1p((double)f.edge_count) +
            1.5 * std::log1p((double)seed_diversity(f)) -
            0.5 * std::log1p((double)f.best_seed_rank) -
            0.8 * std::log1p((double)ext) -
            1.0 * std::log(std::max((double)f.min_dist, 1e-12) / best_dist) -
            0.3 * std::log(std::max(top4_avg, 1e-12) / best_dist);
        scored.push_back({score, f.cluster_id});
    }

    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    plan.routed_clusters.reserve(scored.size());
    for (size_t i = 0; i < scored.size(); ++i) {
        if (scored[i].second == gt_bucket) plan.gt_candidate_rank = (int)i + 1;
        plan.routed_clusters.push_back(scored[i].second);
    }
    return plan;
}

static double score_cluster_features(const ClusterScoreFeatures& f, double best_dist) {
    const int ext = f.best_ext_rank < (1 << 30) ? f.best_ext_rank : 129;
    double top4_sum = 0.0;
    for (int i = 0; i < f.top4_size; ++i) top4_sum += f.top4_dist[i];
    const double top4_avg = f.top4_size > 0 ? top4_sum / (double)f.top4_size : (double)f.min_dist;
    return
        3.0 * std::log1p((double)f.rank2_count) +
        2.0 * std::log1p((double)f.rank4_count) +
        1.0 * std::log1p((double)f.edge_count) +
        1.5 * std::log1p((double)seed_diversity(f)) -
        0.5 * std::log1p((double)f.best_seed_rank) -
        0.8 * std::log1p((double)ext) -
        1.0 * std::log(std::max((double)f.min_dist, 1e-12) / best_dist) -
        0.3 * std::log(std::max(top4_avg, 1e-12) / best_dist);
}

static void add_cluster_edges_to_features(
    const float* query,
    int dim,
    int cid,
    int source_rank,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    const std::unordered_set<int>& visited,
    std::unordered_map<int, ClusterScoreFeatures>& features,
    float& best_global_route_dist,
    bool& have_route_edge,
    int& scanned_vectors)
{
    if (cid < 0 || cid >= dataset.cluster_info.k) return;
    const int off = (int)dataset.cluster_info.offsets[cid];
    const int cnt = dataset.cluster_info.counts[cid];
    scanned_vectors += cnt;
    for (int j = 0; j < cnt; ++j) {
        const int compact = off + j;
        const int next = point_next[(size_t)compact];
        if (next < 0 || next >= dataset.cluster_info.k || visited.count(next)) continue;

        const float* x = dataset.reordered_data + (size_t)compact * dim;
        const float dist = l2_sq(query, x, dim);
        if (!have_route_edge || dist < best_global_route_dist) {
            best_global_route_dist = dist;
            have_route_edge = true;
        }

        ClusterScoreFeatures& f = features[next];
        if (f.edge_count == 0) {
            f.cluster_id = next;
            f.min_dist = dist;
        } else {
            f.min_dist = std::min(f.min_dist, dist);
        }
        f.edge_count++;

        const int ext_rank = point_external_rank[(size_t)compact];
        if (ext_rank > 0) {
            if (ext_rank <= 2) f.rank2_count++;
            if (ext_rank <= 4) f.rank4_count++;
            f.best_ext_rank = std::min(f.best_ext_rank, ext_rank);
        }
        f.best_seed_rank = std::min(f.best_seed_rank, source_rank);
        const int word = (source_rank - 1) / 32;
        const int bit = (source_rank - 1) % 32;
        if (word >= 0 && word < 4) f.seed_mask_words[word] |= (1 << bit);
        insert_top4(f, dist);
    }
}

std::vector<RoutedResult> simulate_dynamic_routed_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    int route_top_t,
    const std::vector<int>& budgets)
{
    std::vector<RoutedResult> results(budgets.size());
    std::vector<uint8_t> recorded(budgets.size(), 0);
    const int max_budget = budgets.empty() ? 0 : budgets.back();
    if (max_budget <= 0) return results;

    std::unordered_set<int> visited;
    std::unordered_set<int> scheduled;
    std::vector<int> pending;
    pending.reserve((size_t)max_budget + (size_t)route_top_t);

    auto add_pending = [&](int cid) {
        if (cid < 0 || cid >= dataset.cluster_info.k) return false;
        if (visited.count(cid) || scheduled.count(cid)) return false;
        scheduled.insert(cid);
        pending.push_back(cid);
        return true;
    };

    int next_centroid_pos = 0;
    const int seed_budget = std::min(centroid_seed_budget, max_budget);
    for (; next_centroid_pos < seed_budget; ++next_centroid_pos) {
        add_pending((int)centroid_ids[next_centroid_pos]);
    }

    std::priority_queue<VectorCandidate> nearest_heap;
    int scanned_vectors = 0;
    bool hit = false;
    size_t pending_pos = 0;

    auto record_ready_budgets = [&]() {
        const int visited_count = (int)visited.size();
        for (size_t bi = 0; bi < budgets.size(); ++bi) {
            if (!recorded[bi] && visited_count >= budgets[bi]) {
                results[bi].hit = hit;
                results[bi].visited_buckets = visited_count;
                results[bi].scanned_vectors = scanned_vectors;
                recorded[bi] = 1;
            }
        }
    };

    auto append_from_current_nearest = [&]() {
        std::vector<VectorCandidate> candidates;
        candidates.reserve(nearest_heap.size());
        auto copy = nearest_heap;
        while (!copy.empty()) {
            candidates.push_back(copy.top());
            copy.pop();
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.dist < b.dist;
        });

        size_t before = pending.size();
        const int n = std::min(route_top_t, (int)candidates.size());
        for (int i = 0; i < n; ++i) {
            add_pending(candidates[(size_t)i].next_cluster);
        }
        auto appended_begin = pending.begin() + static_cast<std::ptrdiff_t>(before);
        std::sort(appended_begin, pending.end());
        pending.erase(std::unique(appended_begin, pending.end()), pending.end());
        return pending.size() > before;
    };

    auto append_centroid_fallback = [&]() {
        while (next_centroid_pos < max_budget) {
            if (add_pending((int)centroid_ids[next_centroid_pos++])) return true;
        }
        return false;
    };

    while ((int)visited.size() < max_budget) {
        if (pending_pos >= pending.size()) {
            if (!append_from_current_nearest() && !append_centroid_fallback()) break;
            continue;
        }

        int cid = pending[pending_pos++];
        if (cid < 0 || cid >= dataset.cluster_info.k) continue;
        if (!visited.insert(cid).second) continue;
        scheduled.erase(cid);

        const int off = (int)dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        scanned_vectors += cnt;
        for (int i = 0; i < cnt; ++i) {
            const int compact = off + i;
            const float* x = dataset.reordered_data + (size_t)compact * dim;
            push_vector_candidate(
                nearest_heap,
                route_top_t,
                l2_sq(query, x, dim),
                point_next[(size_t)compact]);
        }

        if (visited.count(gt_bucket)) hit = true;
        record_ready_budgets();
    }

    for (size_t bi = 0; bi < budgets.size(); ++bi) {
        if (!recorded[bi]) {
            results[bi].hit = hit;
            results[bi].visited_buckets = (int)visited.size();
            results[bi].scanned_vectors = scanned_vectors;
        }
    }
    return results;
}

std::vector<RoutedResult> simulate_oracle_1hop_query(
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    const std::vector<int>& budgets)
{
    std::vector<RoutedResult> results(budgets.size());
    if (budgets.empty()) return results;

    for (size_t bi = 0; bi < budgets.size(); ++bi) {
        const int B = budgets[bi];
        const int seed_budget = std::min(centroid_seed_budget, B);
        std::unordered_set<int> seed_visited;
        bool centroid_hit = false;
        bool routed_hit = false;
        int scanned_vectors = 0;

        for (int i = 0; i < B; ++i) {
            if ((int)centroid_ids[i] == gt_bucket) {
                centroid_hit = true;
                break;
            }
        }

        for (int i = 0; i < seed_budget; ++i) {
            int cid = (int)centroid_ids[i];
            if (cid < 0 || cid >= dataset.cluster_info.k) continue;
            if (!seed_visited.insert(cid).second) continue;

            const int off = (int)dataset.cluster_info.offsets[cid];
            const int cnt = dataset.cluster_info.counts[cid];
            scanned_vectors += cnt;
            for (int j = 0; j < cnt; ++j) {
                if (point_next[(size_t)off + j] == gt_bucket) {
                    routed_hit = true;
                }
            }
        }

        const bool can_take_route = B > (int)seed_visited.size();
        results[bi].hit = centroid_hit || (can_take_route && routed_hit);
        results[bi].visited_buckets = results[bi].hit && !centroid_hit && routed_hit
            ? (int)seed_visited.size() + 1
            : std::min(B, (int)seed_visited.size());
        results[bi].scanned_vectors = scanned_vectors;
    }
    return results;
}

std::vector<RoutedResult> simulate_vote_routed_query(
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    const std::vector<int>& budgets)
{
    std::vector<RoutedResult> results(budgets.size());
    if (budgets.empty()) return results;

    const int max_budget = budgets.back();
    const int seed_budget = std::min(centroid_seed_budget, max_budget);
    std::unordered_set<int> visited;
    std::unordered_map<int, int> votes;
    int scanned_vectors = 0;

    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid < 0 || cid >= dataset.cluster_info.k) continue;
        if (!visited.insert(cid).second) continue;

        const int off = (int)dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        scanned_vectors += cnt;
        for (int j = 0; j < cnt; ++j) {
            int next = point_next[(size_t)off + j];
            if (next >= 0 && next < dataset.cluster_info.k && !visited.count(next)) {
                votes[next]++;
            }
        }
    }

    std::vector<std::pair<int, int>> ranked_routes;
    ranked_routes.reserve(votes.size());
    for (const auto& kv : votes) {
        ranked_routes.push_back({kv.second, kv.first});
    }
    std::sort(ranked_routes.begin(), ranked_routes.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<int> visit_order;
    visit_order.reserve((size_t)max_budget);
    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid >= 0 && cid < dataset.cluster_info.k) {
            visit_order.push_back(cid);
        }
    }
    for (const auto& route : ranked_routes) {
        if ((int)visit_order.size() >= max_budget) break;
        int cid = route.second;
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }
    int centroid_pos = seed_budget;
    while ((int)visit_order.size() < max_budget && centroid_pos < max_budget) {
        int cid = (int)centroid_ids[centroid_pos++];
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }

    std::unordered_set<int> prefix_seen;
    size_t next_result = 0;
    bool hit = false;
    for (int cid : visit_order) {
        if (!prefix_seen.insert(cid).second) continue;
        if (cid == gt_bucket) hit = true;
        while (next_result < budgets.size() &&
               (int)prefix_seen.size() >= budgets[next_result]) {
            results[next_result].hit = hit;
            results[next_result].visited_buckets = (int)prefix_seen.size();
            results[next_result].scanned_vectors = scanned_vectors;
            next_result++;
        }
    }

    while (next_result < budgets.size()) {
        results[next_result].hit = hit;
        results[next_result].visited_buckets = (int)prefix_seen.size();
        results[next_result].scanned_vectors = scanned_vectors;
        next_result++;
    }
    return results;
}

std::vector<RoutedResult> simulate_top_candidate_vote_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    int centroid_seed_budget,
    int route_top_t,
    const std::vector<int>& budgets)
{
    std::vector<RoutedResult> results(budgets.size());
    if (budgets.empty()) return results;

    const int max_budget = budgets.back();
    const int seed_budget = std::min(centroid_seed_budget, max_budget);
    std::unordered_set<int> visited;
    std::priority_queue<VectorCandidate> nearest_heap;
    int scanned_vectors = 0;

    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid < 0 || cid >= dataset.cluster_info.k) continue;
        if (!visited.insert(cid).second) continue;

        const int off = (int)dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        scanned_vectors += cnt;
        for (int j = 0; j < cnt; ++j) {
            const int compact = off + j;
            const int next = point_next[(size_t)compact];
            if (next < 0 || next >= dataset.cluster_info.k || visited.count(next)) continue;
            const float* x = dataset.reordered_data + (size_t)compact * dim;
            push_vector_candidate(
                nearest_heap,
                route_top_t,
                l2_sq(query, x, dim),
                next);
        }
    }

    std::unordered_map<int, int> votes;
    auto heap_copy = nearest_heap;
    while (!heap_copy.empty()) {
        int next = heap_copy.top().next_cluster;
        heap_copy.pop();
        if (next >= 0 && next < dataset.cluster_info.k && !visited.count(next)) {
            votes[next]++;
        }
    }

    std::vector<std::pair<int, int>> ranked_routes;
    ranked_routes.reserve(votes.size());
    for (const auto& kv : votes) {
        ranked_routes.push_back({kv.second, kv.first});
    }
    std::sort(ranked_routes.begin(), ranked_routes.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<int> visit_order;
    visit_order.reserve((size_t)max_budget);
    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid >= 0 && cid < dataset.cluster_info.k) {
            visit_order.push_back(cid);
        }
    }
    for (const auto& route : ranked_routes) {
        if ((int)visit_order.size() >= max_budget) break;
        int cid = route.second;
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }
    int centroid_pos = seed_budget;
    while ((int)visit_order.size() < max_budget && centroid_pos < max_budget) {
        int cid = (int)centroid_ids[centroid_pos++];
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }

    std::unordered_set<int> prefix_seen;
    size_t next_result = 0;
    bool hit = false;
    for (int cid : visit_order) {
        if (!prefix_seen.insert(cid).second) continue;
        if (cid == gt_bucket) hit = true;
        while (next_result < budgets.size() &&
               (int)prefix_seen.size() >= budgets[next_result]) {
            results[next_result].hit = hit;
            results[next_result].visited_buckets = (int)prefix_seen.size();
            results[next_result].scanned_vectors = scanned_vectors;
            next_result++;
        }
    }

    while (next_result < budgets.size()) {
        results[next_result].hit = hit;
        results[next_result].visited_buckets = (int)prefix_seen.size();
        results[next_result].scanned_vectors = scanned_vectors;
        next_result++;
    }
    return results;
}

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
    const std::vector<int>& budgets)
{
    std::vector<RoutedResult> results(budgets.size());
    if (budgets.empty()) return results;

    const int max_budget = budgets.back();
    const int seed_budget = std::min(centroid_seed_budget, max_budget);
    std::unordered_set<int> visited;
    std::priority_queue<VectorCandidate> nearest_heap;
    int scanned_vectors = 0;

    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid < 0 || cid >= dataset.cluster_info.k) continue;
        if (!visited.insert(cid).second) continue;

        const int off = (int)dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        scanned_vectors += cnt;
        for (int j = 0; j < cnt; ++j) {
            const int compact = off + j;
            const int ext_rank = point_external_rank[(size_t)compact];
            if (ext_rank <= 0 || ext_rank > max_external_rank) continue;

            const int next = point_next[(size_t)compact];
            if (next < 0 || next >= dataset.cluster_info.k || visited.count(next)) continue;
            const float* x = dataset.reordered_data + (size_t)compact * dim;
            push_vector_candidate(
                nearest_heap,
                route_top_t,
                l2_sq(query, x, dim),
                next);
        }
    }

    std::unordered_map<int, int> votes;
    auto heap_copy = nearest_heap;
    while (!heap_copy.empty()) {
        int next = heap_copy.top().next_cluster;
        heap_copy.pop();
        if (next >= 0 && next < dataset.cluster_info.k && !visited.count(next)) {
            votes[next]++;
        }
    }

    std::vector<std::pair<int, int>> ranked_routes;
    ranked_routes.reserve(votes.size());
    for (const auto& kv : votes) {
        ranked_routes.push_back({kv.second, kv.first});
    }
    std::sort(ranked_routes.begin(), ranked_routes.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    std::vector<int> visit_order;
    visit_order.reserve((size_t)max_budget);
    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid >= 0 && cid < dataset.cluster_info.k) {
            visit_order.push_back(cid);
        }
    }
    for (const auto& route : ranked_routes) {
        if ((int)visit_order.size() >= max_budget) break;
        int cid = route.second;
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }
    int centroid_pos = seed_budget;
    while ((int)visit_order.size() < max_budget && centroid_pos < max_budget) {
        int cid = (int)centroid_ids[centroid_pos++];
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            visit_order.push_back(cid);
        }
    }

    std::unordered_set<int> prefix_seen;
    size_t next_result = 0;
    bool hit = false;
    for (int cid : visit_order) {
        if (!prefix_seen.insert(cid).second) continue;
        if (cid == gt_bucket) hit = true;
        while (next_result < budgets.size() &&
               (int)prefix_seen.size() >= budgets[next_result]) {
            results[next_result].hit = hit;
            results[next_result].visited_buckets = (int)prefix_seen.size();
            results[next_result].scanned_vectors = scanned_vectors;
            next_result++;
        }
    }

    while (next_result < budgets.size()) {
        results[next_result].hit = hit;
        results[next_result].visited_buckets = (int)prefix_seen.size();
        results[next_result].scanned_vectors = scanned_vectors;
        next_result++;
    }
    return results;
}

std::vector<RoutedResult> simulate_cluster_score_routed_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int centroid_seed_budget,
    const std::vector<int>& budgets)
{
    if (budgets.empty()) return {};

    const int max_budget = budgets.back();
    const int seed_budget = std::min(centroid_seed_budget, max_budget);
    ClusterScoreRoutePlan plan = build_cluster_score_route_plan(
        query, dim, centroid_ids, gt_bucket, dataset, point_next, point_external_rank, seed_budget);
    std::vector<int> visit_order = build_visit_order(
        centroid_ids, plan.routed_clusters, plan.seed_visited, seed_budget, max_budget, dataset.cluster_info.k);
    return evaluate_visit_order(visit_order, gt_bucket, plan.scanned_vectors, budgets);
}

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
    const std::vector<int>& budgets)
{
    if (budgets.empty()) return {};

    const int max_budget = budgets.back();
    const int seed_budget = std::min(centroid_seed_budget, max_budget);
    std::unordered_set<int> visited;
    std::unordered_map<int, ClusterScoreFeatures> features;
    std::vector<int> visit_order;
    std::vector<int> scan_frontier;
    visit_order.reserve((size_t)max_budget);
    scan_frontier.reserve((size_t)route_round_size);

    for (int i = 0; i < seed_budget; ++i) {
        int cid = (int)centroid_ids[i];
        if (cid < 0 || cid >= dataset.cluster_info.k) continue;
        if (!visited.insert(cid).second) continue;
        visit_order.push_back(cid);
        scan_frontier.push_back(cid);
    }

    int scanned_vectors = 0;
    float best_global_route_dist = 0.0f;
    bool have_route_edge = false;

    while ((int)visit_order.size() < max_budget && !scan_frontier.empty()) {
        for (int cid : scan_frontier) {
            add_cluster_edges_to_features(
                query, dim, cid, (int)visit_order.size(), dataset,
                point_next, point_external_rank, visited, features,
                best_global_route_dist, have_route_edge, scanned_vectors);
        }

        std::vector<std::pair<double, int>> scored;
        scored.reserve(features.size());
        const double best_dist = have_route_edge ? std::max((double)best_global_route_dist, 1e-12) : 1.0;
        for (const auto& kv : features) {
            const int cid = kv.first;
            if (visited.count(cid)) continue;
            scored.push_back({score_cluster_features(kv.second, best_dist), cid});
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });

        scan_frontier.clear();
        const int remaining = max_budget - (int)visit_order.size();
        const int take = std::min(route_round_size, remaining);
        for (const auto& item : scored) {
            if ((int)scan_frontier.size() >= take) break;
            const int cid = item.second;
            if (cid >= 0 && cid < dataset.cluster_info.k && visited.insert(cid).second) {
                visit_order.push_back(cid);
                scan_frontier.push_back(cid);
            }
        }
    }

    int centroid_pos = 0;
    while ((int)visit_order.size() < max_budget && centroid_pos < max_budget) {
        int cid = (int)centroid_ids[centroid_pos++];
        if (cid >= 0 && cid < dataset.cluster_info.k && visited.insert(cid).second) {
            visit_order.push_back(cid);
        }
    }

    return evaluate_visit_order(visit_order, gt_bucket, scanned_vectors, budgets);
}

ClusterScoreTailDiagnostic diagnose_cluster_score_tail_query(
    const float* query,
    int dim,
    const idx_t* centroid_ids,
    int gt_bucket,
    const ::ClusterDataset& dataset,
    const std::vector<int>& point_next,
    const std::vector<int>& point_external_rank,
    int centroid_seed_budget,
    int budget)
{
    ClusterScoreTailDiagnostic diag;
    const int seed_budget = std::min(centroid_seed_budget, budget);
    for (int i = 0; i < seed_budget; ++i) {
        if ((int)centroid_ids[i] == gt_bucket) diag.seed_hit = true;
    }
    for (int i = seed_budget; i < budget; ++i) {
        if ((int)centroid_ids[i] == gt_bucket) diag.centroid_tail_hit = true;
    }

    ClusterScoreRoutePlan plan = build_cluster_score_route_plan(
        query, dim, centroid_ids, gt_bucket, dataset, point_next, point_external_rank, seed_budget);
    diag.gt_candidate_rank = plan.gt_candidate_rank;
    diag.candidate_has_gt = plan.gt_candidate_rank > 0;

    std::unordered_set<int> visited = plan.seed_visited;
    int added = 0;
    const int routed_tail_budget = std::max(0, budget - seed_budget);
    for (int cid : plan.routed_clusters) {
        if (added >= routed_tail_budget) break;
        if (cid >= 0 && cid < dataset.cluster_info.k && !visited.count(cid)) {
            visited.insert(cid);
            added++;
            if (cid == gt_bucket) diag.routed_tail_hit = true;
        }
    }
    return diag;
}

}  // namespace insituann::experiments::routed_bucket_coverage
