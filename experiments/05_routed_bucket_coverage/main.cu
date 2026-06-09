#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "experiments/common/experiment_args.h"
#include "experiments/05_routed_bucket_coverage/route_simulation.h"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/l2norm/l2norm.cuh"
#include "cuda/search/ivfflat/stage/ivfflat_stages.cuh"
#include "cuda/utils/check_cuda_error.cuh"

using namespace insituann;
using namespace insituann::dataset;
using namespace insituann::experiments::routed_bucket_coverage;

struct Config {
    std::string size = "10M";
    size_t n_vectors = 0;
    int dim = 128;
    int n_clusters = 131072;
    int max_centroid_k = 128;
    int p = 4;
    int unused_R = 2;
    int n_query = 10000;
    int coarse_batch_size = 512;
    int kmeans_iters = 10;
    std::vector<int> route_top_t_values = {16, 32, 64};
    std::vector<int> centroid_seed_values;
    std::string data_root = "/data/raw_dataset/sift1b";
};

struct TailDiagnosticAgg {
    long long seed_hit = 0;
    long long centroid_tail_hit = 0;
    long long routed_tail_hit = 0;
    long long both_tail_hit = 0;
    long long centroid_only_tail_hit = 0;
    long long routed_only_tail_hit = 0;
    long long candidate_has_gt = 0;
    long long candidate_miss_gt = 0;
    long long candidate_rank_sum = 0;
    long long candidate_rank_count = 0;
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
    if (values.empty()) throw std::invalid_argument("empty topT list");
    return values;
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    if (argc > 1) cfg.size = argv[1];
    cfg.n_vectors = parse_size_str(cfg.size);
    if (argc > 2) cfg.n_clusters = std::stoi(argv[2]);
    if (argc > 3) cfg.max_centroid_k = std::stoi(argv[3]);
    if (argc > 4) cfg.p = std::stoi(argv[4]);
    if (argc > 5) cfg.unused_R = std::stoi(argv[5]);
    if (argc > 6) cfg.n_query = std::stoi(argv[6]);
    if (argc > 7) cfg.coarse_batch_size = std::stoi(argv[7]);
    if (argc > 8) cfg.kmeans_iters = std::stoi(argv[8]);
    if (argc > 9) cfg.route_top_t_values = parse_int_list(argv[9]);
    if (argc > 10) cfg.centroid_seed_values = parse_int_list(argv[10]);
    if (cfg.n_clusters <= 0 || cfg.max_centroid_k <= 0 || cfg.p <= 0 ||
        cfg.unused_R < 0 || cfg.coarse_batch_size <= 0) {
        throw std::invalid_argument("invalid arguments");
    }
    for (int T : cfg.route_top_t_values) {
        if (T <= 0) throw std::invalid_argument("topT values must be positive");
    }
    std::sort(cfg.route_top_t_values.begin(), cfg.route_top_t_values.end());
    cfg.route_top_t_values.erase(
        std::unique(cfg.route_top_t_values.begin(), cfg.route_top_t_values.end()),
        cfg.route_top_t_values.end());
    cfg.max_centroid_k = std::min(cfg.max_centroid_k, cfg.n_clusters);
    cfg.p = std::min(cfg.p, cfg.max_centroid_k);
    if (cfg.centroid_seed_values.empty()) {
        cfg.centroid_seed_values = {32};
    }
    for (int& seed : cfg.centroid_seed_values) {
        if (seed <= 0) throw std::invalid_argument("seed values must be positive");
        seed = std::min(seed, cfg.max_centroid_k);
    }
    std::sort(cfg.centroid_seed_values.begin(), cfg.centroid_seed_values.end());
    cfg.centroid_seed_values.erase(
        std::unique(cfg.centroid_seed_values.begin(), cfg.centroid_seed_values.end()),
        cfg.centroid_seed_values.end());
    return cfg;
}

static void mkdir_p(const std::string& path) {
    std::string cmd = "mkdir -p " + path;
    int rc = std::system(cmd.c_str());
    if (rc != 0) throw std::runtime_error("mkdir failed: " + path);
}

static std::vector<int> load_point_next(const std::string& path, int n_total) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(
            "missing point_next file: " + path +
            " ; run exp_external_neighbor_routing first with the same size/n_clusters");
    }
    std::vector<int> out((size_t)n_total);
    in.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(int));
    if (!in) throw std::runtime_error("failed to read full point_next file: " + path);
    return out;
}

int main(int argc, char** argv) {
    cudaSetDevice(0);
    Config cfg = parse_args(argc, argv);
    std::vector<int> budgets;
    for (int b : {1, 2, 4, 8, 16, 32, 64, 128}) {
        budgets.push_back(std::min(b, cfg.max_centroid_k));
    }
    budgets.erase(std::unique(budgets.begin(), budgets.end()), budgets.end());
    const std::vector<int> external_rank_filters = {4, 8, 16, 32};

    std::cout << "========================================\n";
    std::cout << "Routed Bucket Coverage Experiment\n";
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
        int off = (int)dataset.cluster_info.offsets[cid];
        int cnt = dataset.cluster_info.counts[cid];
        for (int i = 0; i < cnt; ++i) {
            int compact = off + i;
            int orig = (int)dataset.reordered_indices[compact];
            if (orig >= 0 && orig < n_total) orig_to_cluster[(size_t)orig] = cid;
        }
    }

    const std::string route_dir = build_output_dir(
        "04_external_neighbor_routing", "sift", cfg.size, cfg.n_clusters);
    std::vector<int> point_next = load_point_next(route_dir + "/point_next_cluster_i32.bin", n_total);
    std::vector<int> point_external_rank =
        load_point_next(route_dir + "/point_external_rank_i32.bin", n_total);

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

    std::vector<long long> centroid_hit(budgets.size(), 0);
    std::vector<std::vector<AggregateResult>> iterative_cluster_score_routed(
        cfg.centroid_seed_values.size(), std::vector<AggregateResult>(budgets.size()));
#if 0
    std::vector<std::vector<TailDiagnosticAgg>> tail_diag(
        cfg.centroid_seed_values.size(), std::vector<TailDiagnosticAgg>(budgets.size()));
#endif
#if 0
    std::vector<std::vector<std::vector<AggregateResult>>> dynamic_routed(
        cfg.centroid_seed_values.size(),
        std::vector<std::vector<AggregateResult>>(
            cfg.route_top_t_values.size(), std::vector<AggregateResult>(budgets.size())));
    std::vector<std::vector<AggregateResult>> oracle_1hop(
        cfg.centroid_seed_values.size(), std::vector<AggregateResult>(budgets.size()));
    std::vector<std::vector<AggregateResult>> vote_routed(
        cfg.centroid_seed_values.size(), std::vector<AggregateResult>(budgets.size()));
    std::vector<std::vector<std::vector<AggregateResult>>> top_candidate_vote(
        cfg.centroid_seed_values.size(),
        std::vector<std::vector<AggregateResult>>(
            cfg.route_top_t_values.size(), std::vector<AggregateResult>(budgets.size())));
    std::vector<std::vector<std::vector<std::vector<AggregateResult>>>> rank_filtered_top_candidate_vote(
        cfg.centroid_seed_values.size(),
        std::vector<std::vector<std::vector<AggregateResult>>>(
            cfg.route_top_t_values.size(),
            std::vector<std::vector<AggregateResult>>(
                external_rank_filters.size(), std::vector<AggregateResult>(budgets.size()))));
#endif
    long long valid_queries = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int q = 0; q < actual_n_query; ++q) {
        int gt = h_gt[(size_t)q * gt_k + 0];
        if (gt < 0 || gt >= n_total) continue;
        int gt_bucket = orig_to_cluster[(size_t)gt];
        if (gt_bucket < 0) continue;
        valid_queries++;

        const idx_t* q_coarse = coarse_ids.data() + (size_t)q * cfg.max_centroid_k;
        for (size_t bi = 0; bi < budgets.size(); ++bi) {
            int B = std::min(budgets[bi], cfg.max_centroid_k);
            for (int i = 0; i < B; ++i) {
                if ((int)q_coarse[i] == gt_bucket) {
                    centroid_hit[bi]++;
                    break;
                }
            }
        }

        for (size_t si = 0; si < cfg.centroid_seed_values.size(); ++si) {
            std::vector<RoutedResult> scored = simulate_iterative_cluster_score_routed_query(
                h_query + (size_t)q * dim, dim, q_coarse, gt_bucket,
                dataset, point_next, point_external_rank,
                cfg.centroid_seed_values[si], 32, budgets);
            for (size_t bi = 0; bi < budgets.size(); ++bi) {
                iterative_cluster_score_routed[si][bi].hit += scored[bi].hit ? 1 : 0;
                iterative_cluster_score_routed[si][bi].visited_sum += scored[bi].visited_buckets;
                iterative_cluster_score_routed[si][bi].scanned_sum += scored[bi].scanned_vectors;

#if 0
                if (budgets[bi] == budgets.back()) {
                    const int B = std::min(budgets[bi], cfg.max_centroid_k);
                    ClusterScoreTailDiagnostic diag = diagnose_cluster_score_tail_query(
                        h_query + (size_t)q * dim, dim, q_coarse, gt_bucket,
                        dataset, point_next, point_external_rank,
                        cfg.centroid_seed_values[si], B);
                    TailDiagnosticAgg& agg = tail_diag[si][bi];
                    agg.seed_hit += diag.seed_hit ? 1 : 0;
                    agg.centroid_tail_hit += diag.centroid_tail_hit ? 1 : 0;
                    agg.routed_tail_hit += diag.routed_tail_hit ? 1 : 0;
                    agg.both_tail_hit += (diag.centroid_tail_hit && diag.routed_tail_hit) ? 1 : 0;
                    agg.centroid_only_tail_hit += (diag.centroid_tail_hit && !diag.routed_tail_hit) ? 1 : 0;
                    agg.routed_only_tail_hit += (!diag.centroid_tail_hit && diag.routed_tail_hit) ? 1 : 0;
                    agg.candidate_has_gt += diag.candidate_has_gt ? 1 : 0;
                    agg.candidate_miss_gt += diag.candidate_has_gt ? 0 : 1;
                    if (diag.gt_candidate_rank > 0) {
                        agg.candidate_rank_sum += diag.gt_candidate_rank;
                        agg.candidate_rank_count++;
                    }
                }
#endif
            }

#if 0
            std::vector<RoutedResult> oracle = simulate_oracle_1hop_query(
                q_coarse, gt_bucket, dataset, point_next,
                cfg.centroid_seed_values[si], budgets);
            for (size_t bi = 0; bi < budgets.size(); ++bi) {
                oracle_1hop[si][bi].hit += oracle[bi].hit ? 1 : 0;
                oracle_1hop[si][bi].visited_sum += oracle[bi].visited_buckets;
                oracle_1hop[si][bi].scanned_sum += oracle[bi].scanned_vectors;
            }

            std::vector<RoutedResult> voted = simulate_vote_routed_query(
                q_coarse, gt_bucket, dataset, point_next,
                cfg.centroid_seed_values[si], budgets);
            for (size_t bi = 0; bi < budgets.size(); ++bi) {
                vote_routed[si][bi].hit += voted[bi].hit ? 1 : 0;
                vote_routed[si][bi].visited_sum += voted[bi].visited_buckets;
                vote_routed[si][bi].scanned_sum += voted[bi].scanned_vectors;
            }

            for (size_t li = 0; li < cfg.route_top_t_values.size(); ++li) {
                std::vector<RoutedResult> top_voted = simulate_top_candidate_vote_query(
                    h_query + (size_t)q * dim, dim, q_coarse, gt_bucket,
                    dataset, point_next, cfg.centroid_seed_values[si],
                    cfg.route_top_t_values[li], budgets);
                for (size_t bi = 0; bi < budgets.size(); ++bi) {
                    top_candidate_vote[si][li][bi].hit += top_voted[bi].hit ? 1 : 0;
                    top_candidate_vote[si][li][bi].visited_sum += top_voted[bi].visited_buckets;
                    top_candidate_vote[si][li][bi].scanned_sum += top_voted[bi].scanned_vectors;
                }

                for (size_t ri = 0; ri < external_rank_filters.size(); ++ri) {
                    std::vector<RoutedResult> filtered = simulate_rank_filtered_top_candidate_vote_query(
                        h_query + (size_t)q * dim, dim, q_coarse, gt_bucket,
                        dataset, point_next, point_external_rank,
                        cfg.centroid_seed_values[si], cfg.route_top_t_values[li],
                        external_rank_filters[ri], budgets);
                    for (size_t bi = 0; bi < budgets.size(); ++bi) {
                        rank_filtered_top_candidate_vote[si][li][ri][bi].hit += filtered[bi].hit ? 1 : 0;
                        rank_filtered_top_candidate_vote[si][li][ri][bi].visited_sum += filtered[bi].visited_buckets;
                        rank_filtered_top_candidate_vote[si][li][ri][bi].scanned_sum += filtered[bi].scanned_vectors;
                    }
                }

                std::vector<RoutedResult> routed = simulate_dynamic_routed_query(
                    h_query + (size_t)q * dim, dim, q_coarse, gt_bucket,
                    dataset, point_next, cfg.centroid_seed_values[si],
                    cfg.route_top_t_values[li], budgets);
                for (size_t bi = 0; bi < budgets.size(); ++bi) {
                    dynamic_routed[si][li][bi].hit += routed[bi].hit ? 1 : 0;
                    dynamic_routed[si][li][bi].visited_sum += routed[bi].visited_buckets;
                    dynamic_routed[si][li][bi].scanned_sum += routed[bi].scanned_vectors;
                }
            }
#endif
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const std::string out_dir = build_output_dir(
        "05_routed_bucket_coverage", "sift", cfg.size, cfg.n_clusters);
    mkdir_p(out_dir);
    std::ofstream out(out_dir + "/coverage.csv");
    out << "method,visited_buckets,covered,coverage,avg_visited_buckets,avg_scanned_vectors,config\n";
    for (size_t bi = 0; bi < budgets.size(); ++bi) {
        int B = std::min(budgets[bi], cfg.max_centroid_k);
        out << "centroid," << B << "," << centroid_hit[bi] << ","
            << (double)centroid_hit[bi] / (double)std::max(valid_queries, 1LL)
            << "," << B << ",,"
            << "top_centroid_" << B << "\n";
    }
    for (size_t si = 0; si < cfg.centroid_seed_values.size(); ++si) {
        const int seed = cfg.centroid_seed_values[si];
        for (size_t bi = 0; bi < budgets.size(); ++bi) {
            const int B = std::min(budgets[bi], cfg.max_centroid_k);
            const AggregateResult& agg = iterative_cluster_score_routed[si][bi];
            out << "iterative_cluster_score_routed," << B << "," << agg.hit << ","
                << (double)agg.hit / (double)std::max(valid_queries, 1LL)
                << "," << (double)agg.visited_sum / (double)std::max(valid_queries, 1LL)
                << "," << (double)agg.scanned_sum / (double)std::max(valid_queries, 1LL)
                << ",seed" << seed << "_round32_B" << B << "\n";
        }

#if 0
        for (size_t bi = 0; bi < budgets.size(); ++bi) {
            const int B = std::min(budgets[bi], cfg.max_centroid_k);
            const AggregateResult& agg = oracle_1hop[si][bi];
            out << "oracle_1hop," << B << "," << agg.hit << ","
                << (double)agg.hit / (double)std::max(valid_queries, 1LL)
                << "," << (double)agg.visited_sum / (double)std::max(valid_queries, 1LL)
                << "," << (double)agg.scanned_sum / (double)std::max(valid_queries, 1LL)
                << ",seed" << seed << "_B" << B << "\n";
        }

        for (size_t bi = 0; bi < budgets.size(); ++bi) {
            const int B = std::min(budgets[bi], cfg.max_centroid_k);
            const AggregateResult& agg = vote_routed[si][bi];
            out << "vote_routed," << B << "," << agg.hit << ","
                << (double)agg.hit / (double)std::max(valid_queries, 1LL)
                << "," << (double)agg.visited_sum / (double)std::max(valid_queries, 1LL)
                << "," << (double)agg.scanned_sum / (double)std::max(valid_queries, 1LL)
                << ",seed" << seed << "_B" << B << "\n";
        }

        for (size_t li = 0; li < cfg.route_top_t_values.size(); ++li) {
            const int T = cfg.route_top_t_values[li];
            for (size_t bi = 0; bi < budgets.size(); ++bi) {
                const int B = std::min(budgets[bi], cfg.max_centroid_k);
                const AggregateResult& agg = top_candidate_vote[si][li][bi];
                out << "top_candidate_vote," << B << "," << agg.hit << ","
                    << (double)agg.hit / (double)std::max(valid_queries, 1LL)
                    << "," << (double)agg.visited_sum / (double)std::max(valid_queries, 1LL)
                    << "," << (double)agg.scanned_sum / (double)std::max(valid_queries, 1LL)
                    << ",seed" << seed << "_topT" << T << "_B" << B << "\n";
            }

            for (size_t ri = 0; ri < external_rank_filters.size(); ++ri) {
                const int rank_filter = external_rank_filters[ri];
                for (size_t bi = 0; bi < budgets.size(); ++bi) {
                    const int B = std::min(budgets[bi], cfg.max_centroid_k);
                    const AggregateResult& agg = rank_filtered_top_candidate_vote[si][li][ri][bi];
                    out << "rank_filtered_top_candidate_vote," << B << "," << agg.hit << ","
                        << (double)agg.hit / (double)std::max(valid_queries, 1LL)
                        << "," << (double)agg.visited_sum / (double)std::max(valid_queries, 1LL)
                        << "," << (double)agg.scanned_sum / (double)std::max(valid_queries, 1LL)
                        << ",seed" << seed << "_topT" << T
                        << "_rank" << rank_filter << "_B" << B << "\n";
                }
            }

            for (size_t bi = 0; bi < budgets.size(); ++bi) {
                const int B = std::min(budgets[bi], cfg.max_centroid_k);
                const AggregateResult& agg = dynamic_routed[si][li][bi];
                out << "dynamic_routed," << B << "," << agg.hit << ","
                    << (double)agg.hit / (double)std::max(valid_queries, 1LL)
                    << "," << (double)agg.visited_sum / (double)std::max(valid_queries, 1LL)
                    << "," << (double)agg.scanned_sum / (double)std::max(valid_queries, 1LL)
                    << ",seed" << seed << "_topT" << T << "_B" << B << "\n";
            }
        }
#endif
    }
    out.close();

#if 0
    std::ofstream diag_out(out_dir + "/route_tail_diagnostic.csv");
    diag_out << "seed,budget,valid_queries,seed_hit,centroid_tail_hit,routed_tail_hit,"
             << "both_tail_hit,centroid_only_tail_hit,routed_only_tail_hit,"
             << "candidate_has_gt,candidate_miss_gt,avg_gt_candidate_rank\n";
    for (size_t si = 0; si < cfg.centroid_seed_values.size(); ++si) {
        const int seed = cfg.centroid_seed_values[si];
        for (size_t bi = 0; bi < budgets.size(); ++bi) {
            if (budgets[bi] != budgets.back()) continue;
            const int B = std::min(budgets[bi], cfg.max_centroid_k);
            const TailDiagnosticAgg& agg = tail_diag[si][bi];
            const double avg_rank = agg.candidate_rank_count > 0
                ? (double)agg.candidate_rank_sum / (double)agg.candidate_rank_count
                : 0.0;
            diag_out << seed << "," << B << "," << valid_queries
                     << "," << agg.seed_hit
                     << "," << agg.centroid_tail_hit
                     << "," << agg.routed_tail_hit
                     << "," << agg.both_tail_hit
                     << "," << agg.centroid_only_tail_hit
                     << "," << agg.routed_only_tail_hit
                     << "," << agg.candidate_has_gt
                     << "," << agg.candidate_miss_gt
                     << "," << avg_rank << "\n";
        }
    }
    diag_out.close();
#endif

    std::cout << "[Done] valid_queries=" << valid_queries << " sim_ms=" << ms
              << " output=" << out_dir << "/coverage.csv\n";

    SIFTDataset::free_pinned(h_query);
    SIFTDataset::free_pinned(h_gt);
    dataset.release();
    return 0;
}
