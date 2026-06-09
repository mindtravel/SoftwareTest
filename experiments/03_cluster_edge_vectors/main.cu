// ============================================================================
// Cluster Edge Vector Analysis (GPU Accelerated)
// ============================================================================

#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <string>
#include <chrono>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "experiments/common/experiment_args.h"
#include "experiments/common/dataset_loader.h"
#include "cuda/clustering/kmeans/kmeans.cuh"
#include "cuda/search/kernels/coarse/fusion/fusion_dist_topk_launcher.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/dataset/dataset.cuh"

using idx_t = int64_t;

struct EdgeInfo {
    idx_t nearest_cluster = -1;
    idx_t second_nearest_cluster = -1;
    float d1 = 0.0f;
    float d2 = 0.0f;
    float edge_ratio = 0.0f;
    bool is_edge = false;
};

struct Config {
    int n_clusters = 131072;
    float edge_threshold = 0.2f;
    int kmeans_iters = 20;
    int batch_size = 10000;
};

static void compute_edge_info_gpu(
    const float* h_vectors,
    const float* h_centroids,
    int n_vectors,
    int dim,
    int n_clusters,
    float edge_threshold,
    int batch_size,
    std::vector<EdgeInfo>& edge_info)
{
    std::vector<float> h_centroid_norms(n_clusters);
    for (int i = 0; i < n_clusters; ++i) {
        float sum = 0.0f;
        for (int d = 0; d < dim; ++d) sum += h_centroids[i * dim + d] * h_centroids[i * dim + d];
        h_centroid_norms[i] = std::sqrt(sum);
    }

    cublasHandle_t handle;
    cublasCreate(&handle);

    float *d_vectors = nullptr, *d_centroids = nullptr, *d_inner_products = nullptr;
    float *d_vector_norms = nullptr, *d_centroid_norms = nullptr;
    float *d_topk_dist = nullptr;
    idx_t *d_topk_idx = nullptr;

    cudaMalloc(&d_vectors, (size_t)batch_size * dim * sizeof(float));
    cudaMalloc(&d_centroids, (size_t)n_clusters * dim * sizeof(float));
    cudaMalloc(&d_inner_products, (size_t)batch_size * n_clusters * sizeof(float));
    cudaMalloc(&d_vector_norms, batch_size * sizeof(float));
    cudaMalloc(&d_centroid_norms, n_clusters * sizeof(float));
    cudaMalloc(&d_topk_dist, (size_t)batch_size * 2 * sizeof(float));
    cudaMalloc(&d_topk_idx, (size_t)batch_size * 2 * sizeof(idx_t));

    cudaMemcpy(d_centroids, h_centroids, (size_t)n_clusters * dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_centroid_norms, h_centroid_norms.data(), n_clusters * sizeof(float), cudaMemcpyHostToDevice);

    int n_batches = (n_vectors + batch_size - 1) / batch_size;
    for (int b = 0; b < n_batches; ++b) {
        int start_vec = b * batch_size;
        int current_batch = std::min(batch_size, n_vectors - start_vec);

        cudaMemcpy(d_vectors, h_vectors + (size_t)start_vec * dim,
                   (size_t)current_batch * dim * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<float> h_vector_norms(current_batch);
        for (int i = 0; i < current_batch; ++i) {
            float sum = 0.0f;
            for (int d = 0; d < dim; ++d) {
                float v = h_vectors[(start_vec + i) * dim + d];
                sum += v * v;
            }
            h_vector_norms[i] = std::sqrt(sum);
        }
        cudaMemcpy(d_vector_norms, h_vector_norms.data(), current_batch * sizeof(float), cudaMemcpyHostToDevice);

        float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_clusters, current_batch, dim,
                    &alpha, d_centroids, dim, d_vectors, dim,
                    &beta, d_inner_products, n_clusters);

        cudaError_t err = insituann::fusion_dist_topk_warpsort::fusion_l2_topk_warpsort<float, idx_t>(
            d_vector_norms, d_centroid_norms, d_inner_products,
            current_batch, n_clusters, 2,
            d_topk_dist, d_topk_idx, true, 0, nullptr);

        if (err != cudaSuccess) {
            std::cerr << "fusion_l2_topk_warpsort failed: " << cudaGetErrorString(err) << std::endl;
            break;
        }

        std::vector<float> h_topk_dist((size_t)current_batch * 2);
        std::vector<idx_t> h_topk_idx((size_t)current_batch * 2);
        cudaMemcpy(h_topk_dist.data(), d_topk_dist, (size_t)current_batch * 2 * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_topk_idx.data(), d_topk_idx, (size_t)current_batch * 2 * sizeof(idx_t), cudaMemcpyDeviceToHost);

        for (int i = 0; i < current_batch; ++i) {
            EdgeInfo& info = edge_info[start_vec + i];
            info.d1 = std::sqrt(h_topk_dist[i * 2 + 0]);
            info.d2 = std::sqrt(h_topk_dist[i * 2 + 1]);
            info.nearest_cluster = h_topk_idx[i * 2 + 0];
            info.second_nearest_cluster = h_topk_idx[i * 2 + 1];
            if (info.d1 > 1e-6f) {
                info.edge_ratio = (info.d2 - info.d1) / info.d1;
                info.is_edge = info.edge_ratio < edge_threshold;
            }
        }

        if ((b + 1) % 10 == 0 || b == n_batches - 1) {
            std::cout << "  Batch " << (b + 1) << "/" << n_batches
                      << " (" << start_vec + current_batch << "/" << n_vectors << ")" << std::endl;
        }
    }

    cudaFree(d_vectors); cudaFree(d_centroids); cudaFree(d_inner_products);
    cudaFree(d_vector_norms); cudaFree(d_centroid_norms);
    cudaFree(d_topk_dist); cudaFree(d_topk_idx);
    cublasDestroy(handle);
}

int main(int argc, char* argv[]) {
    auto cfg = parse_experiment_args(argc, argv);
    Config exp_cfg;
    if (argc > 2) exp_cfg.edge_threshold = std::stof(argv[2]);
    if (argc > 3) exp_cfg.n_clusters = std::stoi(argv[3]);
    if (argc > 4) exp_cfg.batch_size = std::stoi(argv[4]);

    std::cout << "========================================" << std::endl;
    std::cout << "Cluster Edge Vector Analysis (GPU)" << std::endl;
    std::cout << "Dataset: SIFT" << cfg.size << ", Clusters: " << exp_cfg.n_clusters << std::endl;
    std::cout << "Threshold: " << exp_cfg.edge_threshold << std::endl;
    std::cout << "========================================" << std::endl;

    auto data = load_experiment_dataset(cfg);
    int n_total = data.n_base;
    int dim = data.dim;
    int actual_n_query = std::min(data.n_query, data.gt_n_query);

    std::cout << "Base: " << n_total << ", Query: " << actual_n_query << std::endl;

    // K-means
    std::cout << "\n[Step 1] K-means clustering..." << std::endl;
    ClusterDataset dataset;
    float kmeans_objective = 0.0f;
    dataset.init_with_kmeans(n_total, dim, exp_cfg.n_clusters, &kmeans_objective,
        data.h_base, exp_cfg.kmeans_iters, false, L2_DISTANCE, 1234, (1 << 20), 0,
        insituann::ownership::BufferOwner::Borrowed);
    std::cout << "K-means done, objective=" << kmeans_objective << std::endl;

    // GPU compute edge info
    std::cout << "\n[Step 2] Computing edge vectors on GPU..." << std::endl;
    std::vector<EdgeInfo> all_edge_info((size_t)n_total);
    auto t_start = std::chrono::steady_clock::now();

    compute_edge_info_gpu(data.h_base, dataset.centroids, n_total, dim,
        exp_cfg.n_clusters, exp_cfg.edge_threshold, exp_cfg.batch_size, all_edge_info);

    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_start).count();
    std::cout << "  GPU done in " << elapsed << " ms (" << elapsed / 1000.0 << " s)" << std::endl;

    // Statistics
    std::cout << "\n[Step 3] Statistics:" << std::endl;
    long long edge_count = 0;
    std::vector<float> edge_ratios;
    edge_ratios.reserve(n_total);
    for (int v = 0; v < n_total; ++v) {
        if (all_edge_info[v].is_edge) edge_count++;
        edge_ratios.push_back(all_edge_info[v].edge_ratio);
    }
    std::sort(edge_ratios.begin(), edge_ratios.end());
    auto pct = [&](double p) -> float {
        size_t idx = (size_t)(p * edge_ratios.size());
        if (idx >= edge_ratios.size()) idx = edge_ratios.size() - 1;
        return edge_ratios[idx];
    };

    std::cout << "Global edge ratio: " << (100.0 * edge_count / n_total) << "% ("
              << edge_count << "/" << n_total << ")" << std::endl;
    std::cout << "Edge ratio distribution:" << std::endl;
    std::cout << "  P50: " << pct(0.5) << std::endl;
    std::cout << "  P90: " << pct(0.9) << std::endl;
    std::cout << "  P95: " << pct(0.95) << std::endl;
    std::cout << "  P99: " << pct(0.99) << std::endl;
    std::cout << "  Max: " << edge_ratios.back() << std::endl;

    // GT neighbors edge analysis
    std::cout << "\n[Step 4] GT neighbors edge analysis:" << std::endl;
    int high_edge_queries = 0;
    for (int q = 0; q < actual_n_query; ++q) {
        int edge_neighbors = 0;
        for (int k = 0; k < data.gt_k; ++k) {
            int idx = data.h_gt_int[q * data.gt_k + k];
            if (idx >= 0 && idx < n_total && all_edge_info[idx].is_edge) edge_neighbors++;
        }
        if (edge_neighbors > data.gt_k / 2) high_edge_queries++;
    }
    std::cout << "Queries with >50% edge neighbors: " << high_edge_queries
              << " (" << (100.0 * high_edge_queries / actual_n_query) << "%)" << std::endl;

    // Export CSV
    std::string out_dir = build_output_dir("03_cluster_edge_vectors", cfg.dataset, cfg.size, exp_cfg.n_clusters);
    system(("mkdir -p " + out_dir).c_str());
    std::string csv_path = out_dir + "/stats.csv";
    std::ofstream csv(csv_path);
    csv << "metric,value\n";
    csv << "total_vectors," << n_total << "\n";
    csv << "n_clusters," << exp_cfg.n_clusters << "\n";
    csv << "edge_threshold," << exp_cfg.edge_threshold << "\n";
    csv << "edge_vectors," << edge_count << "\n";
    csv << "edge_ratio_p50," << pct(0.5) << "\n";
    csv << "edge_ratio_p90," << pct(0.9) << "\n";
    csv << "edge_ratio_p95," << pct(0.95) << "\n";
    csv << "edge_ratio_p99," << pct(0.99) << "\n";
    csv << "gt_edge_queries," << high_edge_queries << "\n";
    csv.close();
    std::cout << "\n[Done] Exported to " << csv_path << std::endl;

    free_experiment_dataset(data);
    return 0;
}
