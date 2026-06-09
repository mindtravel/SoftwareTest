// ============================================================================
// GT Top-k Cluster Rank Distribution
// ============================================================================

#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <iomanip>

#include "experiments/common/experiment_args.h"
#include "experiments/common/dataset_loader.h"
#include "cuda/clustering/kmeans/kmeans.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/dataset/dataset.cuh"

using idx_t = int64_t;

struct Config {
    int n_clusters = 131072;
    int topk = 10;
    int kmeans_iters = 10;
};

int main(int argc, char* argv[]) {
    auto cfg = parse_experiment_args(argc, argv);
    Config exp_cfg;
    if (argc > 2) exp_cfg.n_clusters = std::stoi(argv[2]);

    std::cout << "========================================" << std::endl;
    std::cout << "GT Cluster Rank Statistics" << std::endl;
    std::cout << "Dataset: SIFT" << cfg.size << ", Clusters: " << exp_cfg.n_clusters << std::endl;
    std::cout << "========================================" << std::endl;

    auto data = load_experiment_dataset(cfg);
    int n_total = data.n_base;
    int dim = data.dim;
    int n_query = data.n_query;
    int gt_k = data.gt_k;
    int actual_n_query = std::min(n_query, data.gt_n_query);

    std::cout << "Base: " << n_total << ", Query: " << n_query << ", GT-k: " << gt_k << std::endl;

    // K-means
    std::cout << "\n[Step 1] K-means clustering..." << std::endl;
    ClusterDataset dataset;
    float kmeans_objective = 0.0f;
    dataset.init_with_kmeans(n_total, dim, exp_cfg.n_clusters, &kmeans_objective,
        data.h_base, exp_cfg.kmeans_iters, false, L2_DISTANCE, 1234, (1 << 20), 0,
        insituann::ownership::BufferOwner::Borrowed);
    std::cout << "K-means done, objective=" << kmeans_objective << std::endl;

    // orig_idx -> cluster_id
    std::vector<int> orig_to_cluster((size_t)n_total, -1);
    for (int cid = 0; cid < dataset.cluster_info.k; ++cid) {
        long long off = dataset.cluster_info.offsets[cid];
        int cnt = dataset.cluster_info.counts[cid];
        for (int i = 0; i < cnt; ++i) {
            orig_to_cluster[dataset.reordered_indices[off + i]] = cid;
        }
    }

    // Multi-thread coarse ranking
    std::cout << "\n[Step 2] Computing coarse rankings..." << std::endl;
    unsigned int n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;

    std::vector<std::vector<std::vector<int>>> local_stats(n_threads,
        std::vector<std::vector<int>>(exp_cfg.topk));
    for (auto& t : local_stats) for (auto& s : t) s.resize(exp_cfg.n_clusters + 1, 0);

    std::atomic<int> processed{0};
    std::mutex print_mutex;
    auto t_start = std::chrono::steady_clock::now();

    std::vector<std::thread> threads;
    int chunk = (actual_n_query + (int)n_threads - 1) / (int)n_threads;
    for (unsigned int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&, t]() {
            int start_q = (int)t * chunk;
            if (start_q >= actual_n_query) return;
            int end_q = std::min(start_q + chunk, actual_n_query);
            std::vector<std::pair<float, int>> dist_cid;
            dist_cid.reserve(exp_cfg.n_clusters);
            std::vector<int> cluster_to_rank(exp_cfg.n_clusters);

            for (int q = start_q; q < end_q; ++q) {
                const float* query = data.h_query + (size_t)q * dim;
                dist_cid.clear();
                for (int cid = 0; cid < exp_cfg.n_clusters; ++cid) {
                    const float* center = dataset.centroids + (size_t)cid * dim;
                    float dist = 0.0f;
                    for (int d = 0; d < dim; ++d) {
                        float diff = query[d] - center[d];
                        dist += diff * diff;
                    }
                    dist_cid.push_back({dist, cid});
                }
                std::sort(dist_cid.begin(), dist_cid.end(),
                    [](const auto& a, const auto& b) { return a.first < b.first; });
                for (int r = 0; r < exp_cfg.n_clusters; ++r) {
                    cluster_to_rank[dist_cid[r].second] = r + 1;
                }
                for (int i = 0; i < exp_cfg.topk && i < gt_k; ++i) {
                    int gt_idx = data.h_gt_int[q * gt_k + i];
                    if (gt_idx < 0 || gt_idx >= n_total) continue;
                    int gt_cluster = orig_to_cluster[gt_idx];
                    if (gt_cluster < 0) continue;
                    int rank = cluster_to_rank[gt_cluster];
                    if (rank >= 1 && rank <= exp_cfg.n_clusters) {
                        local_stats[t][i][rank]++;
                    }
                }
                int cnt = ++processed;
                if (cnt % 1000 == 0) {
                    std::lock_guard<std::mutex> lock(print_mutex);
                    std::cout << "  Processed " << cnt << "/" << actual_n_query << std::endl;
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_start).count();
    std::cout << "  Done in " << elapsed << " ms" << std::endl;

    // Merge stats
    std::vector<std::vector<int>> stats(exp_cfg.topk);
    for (int i = 0; i < exp_cfg.topk; ++i) {
        stats[i].resize(exp_cfg.n_clusters + 1, 0);
        for (auto& ls : local_stats) {
            for (int r = 1; r <= exp_cfg.n_clusters; ++r) stats[i][r] += ls[i][r];
        }
    }

    // Export CSV
    std::string out_dir = build_output_dir("01_gt_cluster_rank", cfg.dataset, cfg.size, exp_cfg.n_clusters);
    system(("mkdir -p " + out_dir).c_str());
    std::string csv_path = out_dir + "/stats.csv";
    std::ofstream csv(csv_path);
    csv << "rank";
    for (int i = 0; i < exp_cfg.topk; ++i) csv << ",top" << (i + 1) << "_count,top" << (i + 1) << "_pct";
    csv << "\n";
    for (int r = 1; r <= exp_cfg.n_clusters; ++r) {
        csv << r;
        for (int i = 0; i < exp_cfg.topk; ++i) {
            int count = stats[i][r];
            csv << "," << count << "," << (100.0 * count / actual_n_query);
        }
        csv << "\n";
    }
    csv.close();
    std::cout << "\n[Done] Exported to " << csv_path << std::endl;

    // Print percentiles
    std::cout << "\nPercentiles:" << std::endl;
    std::cout << "GT Top-k | Median | P80 | P90 | P95 | P99 | Max" << std::endl;
    for (int i = 0; i < exp_cfg.topk; ++i) {
        std::vector<int> cdf(exp_cfg.n_clusters + 1, 0);
        for (int r = 1; r <= exp_cfg.n_clusters; ++r) cdf[r] = cdf[r - 1] + stats[i][r];
        auto find_pct = [&](double p) {
            int target = (int)(p * actual_n_query / 100.0);
            for (int r = 1; r <= exp_cfg.n_clusters; ++r) if (cdf[r] >= target) return r;
            return exp_cfg.n_clusters;
        };
        int max_rank = 0;
        for (int r = exp_cfg.n_clusters; r >= 1; --r) if (stats[i][r] > 0) { max_rank = r; break; }
        std::cout << "  Top-" << std::setw(2) << (i + 1)
                  << "   | " << std::setw(6) << find_pct(50.0)
                  << " | " << std::setw(3) << find_pct(80.0)
                  << " | " << std::setw(3) << find_pct(90.0)
                  << " | " << std::setw(3) << find_pct(95.0)
                  << " | " << std::setw(3) << find_pct(99.0)
                  << " | " << std::setw(3) << max_rank << std::endl;
    }

    free_experiment_dataset(data);
    return 0;
}
