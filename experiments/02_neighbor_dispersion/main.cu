// ============================================================================
// GT Top-k Neighbor Dispersion Analysis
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
#include <numeric>

#include "experiments/common/experiment_args.h"
#include "experiments/common/dataset_loader.h"
#include "cuda/dataset/sift/sift_dataset.h"

struct DispersionStats {
    double max_pw_dist = 0.0;
    double mean_pw_dist = 0.0;
    double median_pw_dist = 0.0;
    double std_pw_dist = 0.0;
    double cv_pw_dist = 0.0;
    double furthest_dist = 0.0;
    double closest_dist = 0.0;
    double radius_ratio = 0.0;
    double centroid_dist = 0.0;
    int anomaly_count = 0;
    double anomaly_ratio = 0.0;
    std::vector<double> neighbor_dists;
};

static float compute_l2(const float* a, const float* b, int dim) {
    float dist = 0.0f;
    for (int d = 0; d < dim; ++d) {
        float diff = a[d] - b[d];
        dist += diff * diff;
    }
    return std::sqrt(dist);
}

static DispersionStats compute_dispersion(
    const float* query,
    const std::vector<const float*>& neighbors,
    int dim,
    double anomaly_alpha)
{
    DispersionStats s;
    int k = (int)neighbors.size();
    if (k < 2) return s;

    s.neighbor_dists.resize(k);
    for (int i = 0; i < k; ++i) {
        s.neighbor_dists[i] = compute_l2(query, neighbors[i], dim);
    }

    s.closest_dist = *std::min_element(s.neighbor_dists.begin(), s.neighbor_dists.end());
    s.furthest_dist = *std::max_element(s.neighbor_dists.begin(), s.neighbor_dists.end());
    s.radius_ratio = s.closest_dist > 1e-6 ? s.furthest_dist / s.closest_dist : 0.0;

    std::vector<double> pw_dists;
    pw_dists.reserve(k * (k - 1) / 2);
    for (int i = 0; i < k; ++i) {
        for (int j = i + 1; j < k; ++j) {
            pw_dists.push_back(compute_l2(neighbors[i], neighbors[j], dim));
        }
    }
    if (pw_dists.empty()) return s;

    s.max_pw_dist = *std::max_element(pw_dists.begin(), pw_dists.end());
    double sum = std::accumulate(pw_dists.begin(), pw_dists.end(), 0.0);
    s.mean_pw_dist = sum / pw_dists.size();
    std::sort(pw_dists.begin(), pw_dists.end());
    s.median_pw_dist = pw_dists[pw_dists.size() / 2];

    double sq_sum = 0.0;
    for (double d : pw_dists) {
        double diff = d - s.mean_pw_dist;
        sq_sum += diff * diff;
    }
    s.std_pw_dist = std::sqrt(sq_sum / pw_dists.size());
    s.cv_pw_dist = s.mean_pw_dist > 1e-6 ? s.std_pw_dist / s.mean_pw_dist : 0.0;

    std::vector<double> centroid(dim, 0.0);
    for (int d = 0; d < dim; ++d) {
        for (int i = 0; i < k; ++i) centroid[d] += neighbors[i][d];
        centroid[d] /= k;
    }
    double sq = 0.0;
    for (int d = 0; d < dim; ++d) {
        double diff = query[d] - centroid[d];
        sq += diff * diff;
    }
    s.centroid_dist = std::sqrt(sq);

    double threshold = anomaly_alpha * s.mean_pw_dist;
    for (int i = 0; i < k - 1; ++i) {
        if (compute_l2(neighbors[i], neighbors[i + 1], dim) > threshold) s.anomaly_count++;
    }
    s.anomaly_ratio = (double)s.anomaly_count / (k - 1);

    return s;
}

int main(int argc, char* argv[]) {
    auto cfg = parse_experiment_args(argc, argv);
    double anomaly_alpha = 1.5;
    if (argc > 2) anomaly_alpha = std::stod(argv[2]);
    int topk = 10;

    std::cout << "========================================" << std::endl;
    std::cout << "GT Neighbor Dispersion Analysis" << std::endl;
    std::cout << "Dataset: SIFT" << cfg.size << std::endl;
    std::cout << "========================================" << std::endl;

    auto data = load_experiment_dataset(cfg);
    int n_total = data.n_base;
    int dim = data.dim;
    int actual_n_query = std::min(data.n_query, data.gt_n_query);
    int actual_topk = std::min(topk, data.gt_k);

    std::cout << "Base: " << n_total << ", Query: " << actual_n_query << ", Top-k: " << actual_topk << std::endl;

    std::cout << "\n[Step 1] Computing dispersion statistics..." << std::endl;
    unsigned int n_threads = std::thread::hardware_concurrency();
    if (n_threads == 0) n_threads = 4;

    std::vector<DispersionStats> all_stats(actual_n_query);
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
            for (int q = start_q; q < end_q; ++q) {
                const float* query = data.h_query + (size_t)q * dim;
                std::vector<const float*> neighbors;
                neighbors.reserve(actual_topk);
                for (int i = 0; i < actual_topk; ++i) {
                    int idx = data.h_gt_int[q * data.gt_k + i];
                    if (idx >= 0 && idx < n_total) neighbors.push_back(data.h_base + (size_t)idx * dim);
                }
                if (neighbors.size() >= 2) {
                    all_stats[q] = compute_dispersion(query, neighbors, dim, anomaly_alpha);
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

    // Export per-query CSV
    std::string out_dir = build_output_dir("02_neighbor_dispersion", cfg.dataset, cfg.size);
    system(("mkdir -p " + out_dir).c_str());
    std::string csv_path = out_dir + "/stats.csv";
    std::ofstream csv(csv_path);
    csv << "query_id,max_pw_dist,mean_pw_dist,median_pw_dist,pw_dist_std,pw_dist_cv,"
        << "furthest_dist,closest_dist,radius_ratio,centroid_dist,anomaly_count,anomaly_ratio";
    for (int i = 0; i < actual_topk; ++i) csv << ",neighbor_" << (i + 1) << "_dist";
    csv << "\n";
    for (int q = 0; q < actual_n_query; ++q) {
        const auto& s = all_stats[q];
        csv << q << "," << s.max_pw_dist << "," << s.mean_pw_dist << "," << s.median_pw_dist << ","
            << s.std_pw_dist << "," << s.cv_pw_dist << "," << s.furthest_dist << ","
            << s.closest_dist << "," << s.radius_ratio << "," << s.centroid_dist << ","
            << s.anomaly_count << "," << s.anomaly_ratio;
        for (int i = 0; i < actual_topk && i < (int)s.neighbor_dists.size(); ++i) csv << "," << s.neighbor_dists[i];
        for (int i = (int)s.neighbor_dists.size(); i < actual_topk; ++i) csv << ",0";
        csv << "\n";
    }
    csv.close();
    std::cout << "\n[Done] Exported to " << csv_path << std::endl;

    // Global stats
    std::cout << "\nGlobal Statistics:" << std::endl;
    auto compute_global = [&](const std::vector<double>& vals) {
        if (vals.empty()) return std::vector<double>(6, 0.0);
        auto sorted = vals;
        std::sort(sorted.begin(), sorted.end());
        size_t n = sorted.size();
        return std::vector<double>{
            sorted[n / 2], sorted[(size_t)(n * 0.9)], sorted[(size_t)(n * 0.95)],
            sorted[(size_t)(n * 0.99)], sorted.back(),
            std::accumulate(sorted.begin(), sorted.end(), 0.0) / n
        };
    };

    std::vector<double> max_pw, mean_pw, cv, radius, anomaly;
    for (const auto& s : all_stats) {
        if (s.max_pw_dist > 0) {
            max_pw.push_back(s.max_pw_dist);
            mean_pw.push_back(s.mean_pw_dist);
            cv.push_back(s.cv_pw_dist);
            radius.push_back(s.radius_ratio);
            anomaly.push_back(s.anomaly_ratio);
        }
    }
    auto p = compute_global(max_pw);
    std::cout << "max_pw_dist    | P50=" << p[0] << " P90=" << p[1] << " P95=" << p[2] << " P99=" << p[3] << " Max=" << p[4] << " Mean=" << p[5] << std::endl;
    p = compute_global(mean_pw);
    std::cout << "mean_pw_dist   | P50=" << p[0] << " P90=" << p[1] << " P95=" << p[2] << " P99=" << p[3] << " Max=" << p[4] << " Mean=" << p[5] << std::endl;
    p = compute_global(cv);
    std::cout << "pw_dist_cv     | P50=" << p[0] << " P90=" << p[1] << " P95=" << p[2] << " P99=" << p[3] << " Max=" << p[4] << " Mean=" << p[5] << std::endl;
    p = compute_global(radius);
    std::cout << "radius_ratio   | P50=" << p[0] << " P90=" << p[1] << " P95=" << p[2] << " P99=" << p[3] << " Max=" << p[4] << " Mean=" << p[5] << std::endl;
    p = compute_global(anomaly);
    std::cout << "anomaly_ratio  | P50=" << p[0] << " P90=" << p[1] << " P95=" << p[2] << " P99=" << p[3] << " Max=" << p[4] << " Mean=" << p[5] << std::endl;

    free_experiment_dataset(data);
    return 0;
}
