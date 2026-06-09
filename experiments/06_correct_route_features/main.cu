#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "experiments/common/experiment_args.h"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/l2norm/l2norm.cuh"
#include "cuda/search/ivfflat/stage/ivfflat_stages.cuh"
#include "cuda/utils/check_cuda_error.cuh"

using namespace insituann;
using namespace insituann::dataset;

struct Config {
    std::string size = "10M";
    size_t n_vectors = 0;
    int n_clusters = 131072;
    int max_centroid_k = 128;
    int n_query = 10000;
    int coarse_batch_size = 512;
    int kmeans_iters = 10;
    std::vector<int> seed_values = {32, 64, 96};
    std::string data_root = "/data/raw_dataset/sift1b";
};

struct SeedStats {
    long long valid_queries = 0;
    long long seed_hit = 0;
    long long seed_miss = 0;
    long long seed_miss_with_correct_edge = 0;
    long long correct_edges = 0;
};

struct Candidate {
    float dist;
    int compact;
    int source_seed_rank;
    int external_rank;
    int next_cluster;
};

struct RouteEdge {
    float dist;
    int compact;
    int source_seed_rank;
    int external_rank;
    int next_cluster;
};

static std::string get_base_path(const std::string& data_root) {
    return data_root + "/bigann_base.bvecs";
}

static std::string get_query_path(const std::string& data_root) {
    return data_root + "/bigann_query.bvecs";
}

static std::string get_gt_path(const std::string& data_root, const std::string& size) {
    return data_root + "/gnd/idx_" + size + ".ivecs";
}

static std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> values;
    size_t start = 0;
    while (start < s.size()) {
        size_t end = s.find(',', start);
        std::string token = s.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (!token.empty()) values.push_back(std::stoi(token));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    if (values.empty()) throw std::invalid_argument("empty seed list");
    return values;
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    if (argc > 1) cfg.size = argv[1];
    cfg.n_vectors = parse_size_str(cfg.size);
    if (argc > 2) cfg.n_clusters = std::stoi(argv[2]);
    if (argc > 3) cfg.max_centroid_k = std::stoi(argv[3]);
    if (argc > 4) cfg.n_query = std::stoi(argv[4]);
    if (argc > 5) cfg.coarse_batch_size = std::stoi(argv[5]);
    if (argc > 6) cfg.kmeans_iters = std::stoi(argv[6]);
    if (argc > 7) cfg.seed_values = parse_int_list(argv[7]);
    if (cfg.n_clusters <= 0 || cfg.max_centroid_k <= 0 || cfg.n_query <= 0 ||
        cfg.coarse_batch_size <= 0) {
        throw std::invalid_argument("invalid arguments");
    }
    cfg.max_centroid_k = std::min(cfg.max_centroid_k, cfg.n_clusters);
    for (int& seed : cfg.seed_values) {
        if (seed <= 0) throw std::invalid_argument("seed values must be positive");
        seed = std::min(seed, cfg.max_centroid_k);
    }
    std::sort(cfg.seed_values.begin(), cfg.seed_values.end());
    cfg.seed_values.erase(std::unique(cfg.seed_values.begin(), cfg.seed_values.end()), cfg.seed_values.end());
    return cfg;
}

static void mkdir_p(const std::string& path) {
    std::string cmd = "mkdir -p " + path;
    int rc = std::system(cmd.c_str());
    if (rc != 0) throw std::runtime_error("mkdir failed: " + path);
}

static std::vector<int> load_i32_file(const std::string& path, int n_total) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("missing i32 file: " + path);
    std::vector<int> out((size_t)n_total);
    in.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(int));
    if (!in) throw std::runtime_error("failed to read full i32 file: " + path);
    return out;
}

static inline float l2_sq(const float* q, const float* x, int dim) {
    float s = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float diff = q[d] - x[d];
        s += diff * diff;
    }
    return s;
}

static std::string bin_le(int value, const std::vector<int>& cuts) {
    for (int c : cuts) {
        if (value <= c) return "<=" + std::to_string(c);
    }
    return ">" + std::to_string(cuts.back());
}

static std::string bin_percent(double pct) {
    if (pct <= 0.01) return "<=1%";
    if (pct <= 0.05) return "<=5%";
    if (pct <= 0.10) return "<=10%";
    if (pct <= 0.25) return "<=25%";
    if (pct <= 0.50) return "<=50%";
    return ">50%";
}

static std::string bin_ratio(double ratio) {
    if (ratio <= 1.01) return "<=1.01";
    if (ratio <= 1.05) return "<=1.05";
    if (ratio <= 1.10) return "<=1.10";
    if (ratio <= 1.20) return "<=1.20";
    if (ratio <= 1.50) return "<=1.50";
    if (ratio <= 2.00) return "<=2.00";
    return ">2.00";
}

static void add_hist(
    std::unordered_map<std::string, long long>& hist,
    int seed,
    const std::string& feature,
    const std::string& bin)
{
    hist[std::to_string(seed) + "," + feature + "," + bin]++;
}

int main(int argc, char** argv) {
    cudaSetDevice(0);
    Config cfg = parse_args(argc, argv);

    std::cout << "========================================\n";
    std::cout << "Correct Route Feature Experiment\n";
    std::cout << "Dataset=SIFT" << cfg.size
              << " n_clusters=" << cfg.n_clusters
              << " coarse_k=" << cfg.max_centroid_k
              << " n_query=" << cfg.n_query
              << " coarse_batch=" << cfg.coarse_batch_size << "\n";
    std::cout << "========================================\n";

    float* h_base = nullptr;
    auto base_info = SIFTDataset::load_bvecs_pinned(get_base_path(cfg.data_root), &h_base, cfg.n_vectors);
    const int n_total = (int)base_info.n;
    const int dim = (int)base_info.dim;

    ClusterDataset dataset;
    float kmeans_objective = 0.0f;
    dataset.init_with_kmeans(
        n_total, dim, cfg.n_clusters, &kmeans_objective,
        h_base, cfg.kmeans_iters, false, L2_DISTANCE, 1234, (1 << 20), 0,
        insituann::ownership::BufferOwner::Borrowed);

    std::vector<int> orig_to_cluster((size_t)n_total, -1);
    for (int cid = 0; cid < cfg.n_clusters; ++cid) {
        const int off = (int)dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        for (int i = 0; i < cnt; ++i) {
            const int compact = off + i;
            const int orig = (int)dataset.reordered_indices[compact];
            if (orig >= 0 && orig < n_total) orig_to_cluster[(size_t)orig] = cid;
        }
    }

    const std::string route_dir = build_output_dir(
        "04_external_neighbor_routing", "sift", cfg.size, cfg.n_clusters);
    std::vector<int> point_next = load_i32_file(route_dir + "/point_next_cluster_i32.bin", n_total);
    std::vector<int> point_external_rank = load_i32_file(route_dir + "/point_external_rank_i32.bin", n_total);

    float* h_query = nullptr;
    auto query_info = SIFTDataset::load_bvecs_pinned(get_query_path(cfg.data_root), &h_query, cfg.n_query);
    int actual_n_query = (int)std::min((size_t)cfg.n_query, query_info.n);

    int* h_gt = nullptr;
    auto gt_info = SIFTDataset::load_ivecs_pinned(get_gt_path(cfg.data_root, cfg.size), &h_gt, 0);
    actual_n_query = std::min(actual_n_query, (int)gt_info.n);
    const int gt_k = gt_info.dim;

    std::vector<idx_t> coarse_ids((size_t)actual_n_query * cfg.max_centroid_k);
    {
        const int coarse_batch = std::min(cfg.coarse_batch_size, actual_n_query);
        IVFSearchCtx ctx = {};
        ivf_search_ctx_zero(&ctx);
        ctx.arg.n_query = coarse_batch;
        ctx.arg.query_batch_size = coarse_batch;
        ctx.arg.n_dim = dim;
        ctx.arg.n_total_clusters = cfg.n_clusters;
        ctx.arg.n_total_vectors = n_total;
        ctx.arg.n_probes = cfg.max_centroid_k;
        ctx.arg.k = 1;
        ctx.arg.distance_mode = (int)L2_DISTANCE;
        ctx.arg.max_probe_slots = 0;
        ctx.arg.fp16_coarse = false;
        ctx.arg.benchmark_mode = IVF_SEARCH_BENCHMARK_DISABLED;

        CUDA_CHECK(cudaStreamCreate(&ctx.flat_coarse.stream_0));
        CUDA_CHECK(cudaStreamCreate(&ctx.flat_coarse.stream_1));
        for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreate(&ctx.flat_coarse.ev_coarse_done[i]));
        CUDA_CHECK(cudaEventCreate(&ctx.flat_coarse.ev_fine_done));

        ctx.flat_coarse.h_cluster_sizes = dataset.cluster_info.counts;
        ctx.flat_coarse.h_cluster_centers = dataset.centroids;
        ctx.flat_coarse.h_queries = h_query;
        ctx.flat_coarse.current_n_querys = coarse_batch;
        ctx.flat_coarse.coarse_sub_batch_size = coarse_batch;

        ctx.flat_fine.h_cluster_vectors = dataset.reordered_data;
        ctx.flat_fine.h_cluster_sizes = dataset.cluster_info.counts;
        ctx.flat_fine.h_cluster_centers = dataset.centroids;
        ctx.flat_fine.h_reordered_indices = dataset.reordered_indices;
        ctx.flat_fine.h_cluster_norm = dataset.vector_l2_norm;
        ctx.flat_fine.h_queries = h_query;
        ivfflat_prepare(&ctx);

        cudaStream_t stream = ctx.flat_coarse.stream_0 ? ctx.flat_coarse.stream_0 : 0;
        for (int start = 0; start < actual_n_query; start += coarse_batch) {
            const int batch = std::min(coarse_batch, actual_n_query - start);
            ctx.flat_coarse.h_queries = h_query + (size_t)start * dim;
            ctx.flat_coarse.current_n_querys = batch;
            ctx.flat_fine.h_queries = h_query + (size_t)start * dim;

            CUDA_CHECK(cudaMemcpyAsync(ctx.flat_coarse.d_pool_query_batch[0],
                                       ctx.flat_coarse.h_queries,
                                       (size_t)batch * dim * sizeof(float),
                                       cudaMemcpyHostToDevice,
                                       stream));
            compute_l2_norm_gpu(ctx.flat_coarse.d_pool_query_batch[0], ctx.flat_coarse.d_pool_query_norm[0],
                                batch, dim, L2NORM_AUTO, stream);
            ivfflat_coarse(&ctx, 0);
            CHECK_CUDA_ERRORS;
            CUDA_CHECK(cudaMemcpy(coarse_ids.data() + (size_t)start * cfg.max_centroid_k,
                                  ctx.flat_coarse.d_top_nprobe_index[0],
                                  (size_t)batch * cfg.max_centroid_k * sizeof(idx_t),
                                  cudaMemcpyDeviceToHost));
        }
        ivf_search_ctx_free_all(&ctx);
    }

    std::vector<SeedStats> stats(cfg.seed_values.size());
    std::unordered_map<std::string, long long> edge_hist;
    std::unordered_map<std::string, long long> query_hist;
    const std::vector<int> rank_bins = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
    const std::vector<int> seed_rank_bins = {1, 2, 4, 8, 16, 32, 64, 96, 128};
    const std::vector<int> ext_rank_bins = {1, 2, 4, 8, 16, 32, 64, 128};
    const std::vector<int> vote_bins = {1, 2, 4, 8, 16, 32, 64, 128};

    const auto t0 = std::chrono::steady_clock::now();
    for (int q = 0; q < actual_n_query; ++q) {
        const int gt = h_gt[(size_t)q * gt_k + 0];
        if (gt < 0 || gt >= n_total) continue;
        const int gt_bucket = orig_to_cluster[(size_t)gt];
        if (gt_bucket < 0) continue;

        const idx_t* q_coarse = coarse_ids.data() + (size_t)q * cfg.max_centroid_k;
        const float* query = h_query + (size_t)q * dim;

        for (size_t si = 0; si < cfg.seed_values.size(); ++si) {
            const int seed = cfg.seed_values[si];
            SeedStats& st = stats[si];
            st.valid_queries++;

            std::unordered_set<int> seed_clusters;
            std::unordered_map<int, int> first_seed_rank;
            bool seed_hit = false;
            for (int i = 0; i < seed; ++i) {
                const int cid = (int)q_coarse[i];
                if (cid < 0 || cid >= cfg.n_clusters) continue;
                seed_clusters.insert(cid);
                if (!first_seed_rank.count(cid)) first_seed_rank[cid] = i + 1;
                if (cid == gt_bucket) seed_hit = true;
            }
            if (seed_hit) {
                st.seed_hit++;
                continue;
            }
            st.seed_miss++;

            std::vector<Candidate> candidates;
            std::vector<RouteEdge> route_edges;
            std::unordered_map<int, int> votes;
            for (int i = 0; i < seed; ++i) {
                const int cid = (int)q_coarse[i];
                if (cid < 0 || cid >= cfg.n_clusters) continue;
                const int off = (int)dataset.cluster_info.offsets[cid];
                const int cnt = dataset.cluster_info.counts[cid];
                const int source_seed_rank = first_seed_rank[cid];
                for (int j = 0; j < cnt; ++j) {
                    const int compact = off + j;
                    const int next = point_next[(size_t)compact];
                    if (next >= 0 && next < cfg.n_clusters && !seed_clusters.count(next)) {
                        const float* x = dataset.reordered_data + (size_t)compact * dim;
                        route_edges.push_back(RouteEdge{
                            l2_sq(query, x, dim),
                            compact,
                            source_seed_rank,
                            point_external_rank[(size_t)compact],
                            next});
                    }
                    if (next >= 0 && next < cfg.n_clusters && !seed_clusters.count(next)) {
                        votes[next]++;
                    }
                    if (next != gt_bucket) continue;
                    const float* x = dataset.reordered_data + (size_t)compact * dim;
                    candidates.push_back(Candidate{
                        l2_sq(query, x, dim),
                        compact,
                        source_seed_rank,
                        point_external_rank[(size_t)compact],
                        next});
                }
            }

            std::sort(route_edges.begin(), route_edges.end(), [](const RouteEdge& a, const RouteEdge& b) {
                return a.dist < b.dist;
            });
            std::unordered_map<int, int> route_abs_rank;
            std::unordered_map<int, int> route_rank_ext_le2;
            std::unordered_map<int, int> route_rank_ext_le4;
            std::unordered_map<int, int> route_rank_same_next;
            for (int i = 0; i < (int)route_edges.size(); ++i) {
                route_abs_rank[route_edges[(size_t)i].compact] = i + 1;
            }
            int rank_le2 = 0;
            int rank_le4 = 0;
            std::unordered_map<int, int> per_next_rank;
            for (const RouteEdge& e : route_edges) {
                per_next_rank[e.next_cluster]++;
                route_rank_same_next[e.compact] = per_next_rank[e.next_cluster];
                if (e.external_rank > 0 && e.external_rank <= 2) {
                    route_rank_ext_le2[e.compact] = ++rank_le2;
                }
                if (e.external_rank > 0 && e.external_rank <= 4) {
                    route_rank_ext_le4[e.compact] = ++rank_le4;
                }
            }
            const float best_route_dist = route_edges.empty() ? 0.0f : route_edges.front().dist;

            if (candidates.empty()) {
                add_hist(query_hist, seed, "seed_miss", "no_correct_edge");
                continue;
            }
            st.seed_miss_with_correct_edge++;
            st.correct_edges += (long long)candidates.size();
            add_hist(query_hist, seed, "seed_miss", "has_correct_edge");

            std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
                return a.dist < b.dist;
            });

            std::vector<std::pair<int, int>> vote_items;
            vote_items.reserve(votes.size());
            for (const auto& kv : votes) vote_items.push_back({kv.second, kv.first});
            std::sort(vote_items.begin(), vote_items.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
            int gt_vote_count = 0;
            int gt_vote_rank = (int)vote_items.size() + 1;
            for (int i = 0; i < (int)vote_items.size(); ++i) {
                if (vote_items[(size_t)i].second == gt_bucket) {
                    gt_vote_count = vote_items[(size_t)i].first;
                    gt_vote_rank = i + 1;
                    break;
                }
            }
            add_hist(query_hist, seed, "gt_vote_count", bin_le(gt_vote_count, vote_bins));
            add_hist(query_hist, seed, "gt_vote_rank", bin_le(gt_vote_rank, rank_bins));

            for (int i = 0; i < (int)candidates.size(); ++i) {
                const Candidate& c = candidates[(size_t)i];
                const int query_rank = i + 1;
                const double pct = (double)query_rank / (double)std::max((int)candidates.size(), 1);
                const int abs_rank = route_abs_rank.count(c.compact) ? route_abs_rank[c.compact] : (int)route_edges.size() + 1;
                const double abs_pct = (double)abs_rank / (double)std::max((int)route_edges.size(), 1);
                const int same_next_rank = route_rank_same_next.count(c.compact) ? route_rank_same_next[c.compact] : 0;
                const int ext_le2_rank = route_rank_ext_le2.count(c.compact) ? route_rank_ext_le2[c.compact] : 0;
                const int ext_le4_rank = route_rank_ext_le4.count(c.compact) ? route_rank_ext_le4[c.compact] : 0;
                const double best_ratio = best_route_dist > 0.0f ? (double)c.dist / (double)best_route_dist : 1.0;
                add_hist(edge_hist, seed, "source_seed_rank", bin_le(c.source_seed_rank, seed_rank_bins));
                add_hist(edge_hist, seed, "query_dist_rank_among_correct_edges", bin_le(query_rank, rank_bins));
                add_hist(edge_hist, seed, "query_dist_percentile_among_correct_edges", bin_percent(pct));
                add_hist(edge_hist, seed, "query_dist_rank_among_all_route_edges", bin_le(abs_rank, rank_bins));
                add_hist(edge_hist, seed, "query_dist_percentile_among_all_route_edges", bin_percent(abs_pct));
                add_hist(edge_hist, seed, "query_dist_ratio_to_best_route_edge", bin_ratio(best_ratio));
                add_hist(edge_hist, seed, "rank_among_same_next_cluster", bin_le(same_next_rank, rank_bins));
                add_hist(edge_hist, seed, "rank_among_ext_rank_le2_edges", ext_le2_rank > 0 ? bin_le(ext_le2_rank, rank_bins) : "not_in_subset");
                add_hist(edge_hist, seed, "rank_among_ext_rank_le4_edges", ext_le4_rank > 0 ? bin_le(ext_le4_rank, rank_bins) : "not_in_subset");
                add_hist(edge_hist, seed, "external_rank", c.external_rank > 0 ? bin_le(c.external_rank, ext_rank_bins) : "not_found");
                add_hist(edge_hist, seed, "gt_vote_count", bin_le(gt_vote_count, vote_bins));
                add_hist(edge_hist, seed, "gt_vote_rank", bin_le(gt_vote_rank, rank_bins));
            }
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const std::string out_dir = build_output_dir(
        "06_correct_route_features", "sift", cfg.size, cfg.n_clusters);
    mkdir_p(out_dir);

    {
        std::ofstream out(out_dir + "/summary.csv");
        out << "seed,valid_queries,seed_hit,seed_miss,seed_miss_with_correct_edge,"
            << "correct_edge_query_rate,correct_edges,avg_correct_edges_per_hit_query\n";
        for (size_t si = 0; si < cfg.seed_values.size(); ++si) {
            const SeedStats& st = stats[si];
            out << cfg.seed_values[si] << ","
                << st.valid_queries << ","
                << st.seed_hit << ","
                << st.seed_miss << ","
                << st.seed_miss_with_correct_edge << ","
                << (double)st.seed_miss_with_correct_edge / (double)std::max(st.seed_miss, 1LL) << ","
                << st.correct_edges << ","
                << (double)st.correct_edges / (double)std::max(st.seed_miss_with_correct_edge, 1LL)
                << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/correct_edge_hist.csv");
        out << "seed,feature,bin,count\n";
        for (const auto& kv : edge_hist) out << kv.first << "," << kv.second << "\n";
    }

    {
        std::ofstream out(out_dir + "/query_level_hist.csv");
        out << "seed,feature,bin,count\n";
        for (const auto& kv : query_hist) out << kv.first << "," << kv.second << "\n";
    }

    std::cout << "[Done] valid_queries=" << actual_n_query << " feature_ms=" << ms
              << " output=" << out_dir << "\n";

    SIFTDataset::free_pinned(h_query);
    SIFTDataset::free_pinned(h_gt);
    dataset.release();
    return 0;
}
