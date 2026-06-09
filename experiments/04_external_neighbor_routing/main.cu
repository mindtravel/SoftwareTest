#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "experiments/common/experiment_args.h"
#include "cuda/dataset/dataset.cuh"
#include "cuda/dataset/sift/sift_dataset.h"
#include "cuda/l2norm/l2norm.cuh"
#include "cuda/search/ivfflat/stage/ivfflat_stages.cuh"
#include "cuda/search/ivfflat/pipeline/ivf_cpu_compact_metadata.h"
#include "cuda/utils/check_cuda_error.cuh"

using namespace insituann;
using namespace insituann::dataset;

struct Config {
    std::string size = "10M";
    size_t n_vectors = 0;
    int dim = 128;
    int n_clusters = 4096;
    int n_probes = 64;
    int max_external_k = 128;
    int query_batch_size = 10000;
    int kmeans_iters = 10;
    std::string data_root = "/data/raw_dataset/sift1b";
};

struct PointExternal {
    int source_cluster = -1;
    int next_cluster = -1;
    int external_rank = -1;
    float r1 = std::numeric_limits<float>::infinity();
    float r_ext = std::numeric_limits<float>::infinity();
    float rho = std::numeric_limits<float>::infinity();
};

struct Percentiles {
    double mean = 0.0;
    double p50 = 0.0;
    double p90 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double max = 0.0;
};

static std::string get_base_path(const std::string& data_root) {
    return data_root + "/bigann_base.bvecs";
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    if (argc > 1) cfg.size = argv[1];
    cfg.n_vectors = parse_size_str(cfg.size);
    if (argc > 2) cfg.n_clusters = std::stoi(argv[2]);
    if (argc > 3) cfg.n_probes = std::stoi(argv[3]);
    if (argc > 4) cfg.max_external_k = std::stoi(argv[4]);
    if (argc > 5) cfg.query_batch_size = std::stoi(argv[5]);
    if (argc > 6) cfg.kmeans_iters = std::stoi(argv[6]);
    if (cfg.n_clusters <= 0 || cfg.n_probes <= 0 || cfg.max_external_k <= 0 || cfg.query_batch_size <= 0) {
        throw std::invalid_argument("invalid arguments");
    }
    cfg.n_probes = std::min(cfg.n_probes, cfg.n_clusters);
    return cfg;
}

static void mkdir_p(const std::string& path) {
    std::string cmd = "mkdir -p " + path;
    int rc = std::system(cmd.c_str());
    if (rc != 0) throw std::runtime_error("mkdir failed: " + path);
}

template <typename T>
static Percentiles compute_percentiles(std::vector<T> vals) {
    Percentiles p;
    if (vals.empty()) return p;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    auto at = [&](double q) -> double {
        size_t idx = (size_t)std::floor(q * (double)(n - 1));
        return (double)vals[idx];
    };
    long double sum = 0.0;
    for (const auto& v : vals) sum += (long double)v;
    p.mean = (double)(sum / (long double)n);
    p.p50 = at(0.50);
    p.p90 = at(0.90);
    p.p95 = at(0.95);
    p.p99 = at(0.99);
    p.max = (double)vals.back();
    return p;
}

static double top_l_cover(const std::unordered_map<int, int>& counts, int L) {
    if (counts.empty()) return 0.0;
    std::vector<int> vals;
    vals.reserve(counts.size());
    int total = 0;
    for (const auto& kv : counts) {
        vals.push_back(kv.second);
        total += kv.second;
    }
    std::sort(vals.begin(), vals.end(), std::greater<int>());
    int acc = 0;
    const int upto = std::min(L, (int)vals.size());
    for (int i = 0; i < upto; ++i) acc += vals[i];
    return total > 0 ? (double)acc / (double)total : 0.0;
}

static void write_metric_row(std::ofstream& out, const std::string& name, const Percentiles& p) {
    out << name << "," << p.mean << "," << p.p50 << "," << p.p90 << ","
        << p.p95 << "," << p.p99 << "," << p.max << "\n";
}

static int compute_coarse_sub_batch_size(
    int requested_batch_size,
    int n_total_clusters,
    int n_probes,
    int dim)
{
    constexpr long long kGiB = 1024LL * 1024 * 1024;
    constexpr long long kMaxGemmElems = 1900000000LL;
    constexpr int kAlign = 32;

    size_t gpu_free = 0, gpu_total = 0;
    if (cudaMemGetInfo(&gpu_free, &gpu_total) != cudaSuccess) {
        return requested_batch_size;
    }

    const long long gemm_elems = (long long)requested_batch_size * n_total_clusters;
    const long long headroom = std::max(4LL * kGiB, (long long)gpu_total / 8);
    long long usable = (long long)gpu_free - headroom;
    if (usable < (long long)gpu_free / 5) usable = (long long)gpu_free / 5;
    usable = usable * 9 / 10;

    const long long bytes_per_q = 2LL * n_total_clusters * sizeof(float)
                                + (long long)n_probes * (sizeof(float) + sizeof(int))
                                + (long long)dim * sizeof(float) + 4096;
    int max_sub_mem = (int)std::min((long long)requested_batch_size, usable / std::max(bytes_per_q, 1LL));
    int max_sub_int = (int)(kMaxGemmElems / std::max(n_total_clusters, 1));
    int max_sub_raw = std::min(max_sub_mem, max_sub_int);
    if (max_sub_raw < 1) max_sub_raw = 1;

    if (gemm_elems > kMaxGemmElems || requested_batch_size > max_sub_raw) {
        int max_sub = max_sub_raw;
        if (max_sub >= kAlign) max_sub = (max_sub / kAlign) * kAlign;
        if (max_sub < 1) max_sub = 1;
        std::fprintf(stderr,
                     "[WARNING] coarse OOM guard triggered: coarse_batch_size=%d "
                     "(query_batch_size=%d, nlist=%d, nprobe=%d)\n",
                     max_sub, requested_batch_size, n_total_clusters, n_probes);
        return max_sub;
    }
    return requested_batch_size;
}

int main(int argc, char** argv) {
    cudaSetDevice(0);
    Config cfg = parse_args(argc, argv);
    const int search_k = cfg.max_external_k + 1;  // allow self to appear in the returned list
    std::vector<int> k_thresholds;
    for (int k : {8, 16, 32, 64, 128}) {
        if (k <= cfg.max_external_k) k_thresholds.push_back(k);
    }
    if (k_thresholds.empty() || k_thresholds.back() != cfg.max_external_k) {
        k_thresholds.push_back(cfg.max_external_k);
    }
    const std::vector<int> top_l_values = {1, 4, 8, 16, 32, 64};
    const std::vector<double> alpha_values = {1.05, 1.10, 1.20, 1.50};

    std::cout << "========================================\n";
    std::cout << "External Neighbor Routing Pre-Experiment\n";
    std::cout << "Dataset=SIFT" << cfg.size
              << " n_clusters=" << cfg.n_clusters
              << " nprobe=" << cfg.n_probes
              << " max_external_k=" << cfg.max_external_k
              << " batch=" << cfg.query_batch_size << "\n";
    std::cout << "========================================\n";

    std::cout << "[1] Loading base vectors...\n";
    float* h_base = nullptr;
    auto base_info = SIFTDataset::load_bvecs_pinned(get_base_path(cfg.data_root), &h_base, cfg.n_vectors);
    const int n_total = (int)base_info.n;
    const int dim = (int)base_info.dim;
    std::cout << "  base=" << n_total << " dim=" << dim << "\n";

    std::cout << "[2] Building IVF clusters...\n";
    ClusterDataset dataset;
    float kmeans_objective = 0.0f;
    dataset.init_with_kmeans(
        n_total, dim, cfg.n_clusters, &kmeans_objective,
        h_base, cfg.kmeans_iters, false, L2_DISTANCE, 1234, (1 << 20), 0,
        insituann::ownership::BufferOwner::Borrowed);
    std::cout << "  kmeans_objective=" << kmeans_objective << "\n";

    std::vector<int> compact_to_cluster((size_t)n_total, -1);
    std::vector<int> orig_to_cluster((size_t)n_total, -1);
    for (int cid = 0; cid < cfg.n_clusters; ++cid) {
        const int off = dataset.cluster_info.offsets[cid];
        const int cnt = dataset.cluster_info.counts[cid];
        for (int i = 0; i < cnt; ++i) {
            const int compact = off + i;
            const int orig = (int)dataset.reordered_indices[compact];
            compact_to_cluster[compact] = cid;
            if (orig >= 0 && orig < n_total) orig_to_cluster[orig] = cid;
        }
    }

    std::cout << "[3] Running insituann IVF self-query scan...\n";
    std::vector<PointExternal> points((size_t)n_total);
    std::vector<std::unordered_map<int, int>> next_counts((size_t)cfg.n_clusters);
    std::vector<std::vector<std::unordered_map<int, int>>> boundary_counts(
        alpha_values.size(), std::vector<std::unordered_map<int, int>>((size_t)cfg.n_clusters));
    std::vector<long long> found_at_k(k_thresholds.size(), 0);
    std::vector<long long> boundary_points(alpha_values.size(), 0);

    idx_t* h_topk_idx = (idx_t*)std::aligned_alloc(64, (size_t)cfg.query_batch_size * search_k * sizeof(idx_t));
    float* h_topk_dist = (float*)std::aligned_alloc(64, (size_t)cfg.query_batch_size * search_k * sizeof(float));
    if (!h_topk_idx || !h_topk_dist) throw std::bad_alloc();

    IVFSearchArg search_arg = {};
    search_arg.n_query = cfg.query_batch_size;
    search_arg.query_batch_size = cfg.query_batch_size;
    search_arg.n_dim = dim;
    search_arg.n_total_clusters = cfg.n_clusters;
    search_arg.n_total_vectors = n_total;
    search_arg.n_probes = cfg.n_probes;
    search_arg.k = search_k;
    search_arg.distance_mode = (int)L2_DISTANCE;
    search_arg.max_probe_slots = 0;
    search_arg.fp16_coarse = false;
    search_arg.benchmark_mode = IVF_SEARCH_BENCHMARK_TIME_ONLY;
    std::snprintf(search_arg.dataset_name, DATASET_NAME_MAX_LEN, "sift%s", cfg.size.c_str());

    IVFSearchCtx search_ctx = {};
    ivf_search_ctx_zero(&search_ctx);
    CUDA_CHECK(cudaStreamCreate(&search_ctx.flat_coarse.stream_0));
    CUDA_CHECK(cudaStreamCreate(&search_ctx.flat_coarse.stream_1));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreate(&search_ctx.flat_coarse.ev_coarse_done[i]));
    }
    CUDA_CHECK(cudaEventCreate(&search_ctx.flat_coarse.ev_fine_done));

    search_ctx.flat_fine.h_cluster_vectors = dataset.reordered_data;
    search_ctx.flat_fine.h_cluster_sizes = dataset.cluster_info.counts;
    search_ctx.flat_fine.h_cluster_centers = dataset.centroids;
    search_ctx.flat_fine.h_reordered_indices = dataset.reordered_indices;
    search_ctx.flat_fine.h_cluster_norm = dataset.vector_l2_norm;
    search_ctx.flat_fine.h_topk_dist_out = h_topk_dist;
    search_ctx.flat_fine.h_topk_index_out = h_topk_idx;
    search_ctx.flat_coarse.h_cluster_sizes = dataset.cluster_info.counts;
    search_ctx.flat_coarse.h_cluster_centers = dataset.centroids;
    search_ctx.flat_coarse.h_topk_dist_out = h_topk_dist;
    search_ctx.flat_coarse.h_topk_index_out = h_topk_idx;
    search_ctx.flat_coarse.coarse_sub_batch_size = compute_coarse_sub_batch_size(
        cfg.query_batch_size, cfg.n_clusters, cfg.n_probes, dim);

    search_ctx.arg = search_arg;
    ivfflat_prepare(&search_ctx);

    const auto t0 = std::chrono::steady_clock::now();
    for (int batch_start = 0; batch_start < n_total; batch_start += cfg.query_batch_size) {
        const int batch = std::min(cfg.query_batch_size, n_total - batch_start);
        const float* query_ptr = dataset.reordered_data + (size_t)batch_start * dim;
        search_ctx.flat_coarse.h_queries = query_ptr;
        search_ctx.flat_coarse.h_topk_dist_out = h_topk_dist;
        search_ctx.flat_coarse.h_topk_index_out = h_topk_idx;
        search_ctx.flat_fine.h_queries = query_ptr;
        search_ctx.flat_fine.h_topk_dist_out = h_topk_dist;
        search_ctx.flat_fine.h_topk_index_out = h_topk_idx;

        cudaStream_t stream = search_ctx.flat_coarse.stream_0 ? search_ctx.flat_coarse.stream_0 : 0;
        const int sid = 0;
        const int coarse_sub_batch_size = (search_ctx.flat_coarse.coarse_sub_batch_size > 0)
                                          ? std::min(search_ctx.flat_coarse.coarse_sub_batch_size, batch)
                                          : batch;

        for (int coarse_off = 0; coarse_off < batch; coarse_off += coarse_sub_batch_size) {
            const int n_this = std::min(coarse_sub_batch_size, batch - coarse_off);
            const float* sub_query = query_ptr + (size_t)coarse_off * dim;
            search_ctx.flat_coarse.current_n_querys = n_this;

            CUDA_CHECK(cudaMemcpyAsync(search_ctx.flat_coarse.d_pool_query_batch[sid],
                                       sub_query,
                                       (size_t)n_this * dim * sizeof(float),
                                       cudaMemcpyHostToDevice,
                                       stream));
            compute_l2_norm_gpu(
                search_ctx.flat_coarse.d_pool_query_batch[sid],
                search_ctx.flat_coarse.d_pool_query_norm[sid],
                n_this,
                dim,
                L2NORM_AUTO,
                stream);

            ivfflat_coarse(&search_ctx, sid);
            CHECK_CUDA_ERRORS;

            CUDA_CHECK(cudaMemcpyAsync(search_ctx.flat_fine.h_top_nprobe_batch + (size_t)coarse_off * cfg.n_probes,
                                       search_ctx.flat_coarse.d_top_nprobe_index[sid],
                                       (size_t)n_this * cfg.n_probes * sizeof(idx_t),
                                       cudaMemcpyDeviceToHost,
                                       stream));
        }

        search_ctx.flat_coarse.current_n_querys = batch;
        search_ctx.flat_fine.h_active_cluster_count_batch = 0;
        if (coarse_sub_batch_size >= batch) {
            ivfflat_metadata(&search_ctx, sid);
            CHECK_CUDA_ERRORS;

            CUDA_CHECK(cudaMemcpyAsync(search_ctx.flat_fine.h_cluster_query_offset_batch,
                                       search_ctx.flat_coarse.d_pool_cluster_offset[sid],
                                       (size_t)(cfg.n_clusters + 1) * sizeof(int),
                                       cudaMemcpyDeviceToHost,
                                       stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK_CUDA_ERRORS;

            const int total_qp = search_ctx.flat_fine.h_cluster_query_offset_batch[cfg.n_clusters];
            if (total_qp >= 0 && total_qp <= batch * cfg.n_probes) {
                CUDA_CHECK(cudaMemcpyAsync(search_ctx.flat_fine.h_cluster_query_data_batch,
                                           search_ctx.flat_coarse.d_cluster_query_data[sid],
                                           (size_t)total_qp * sizeof(int),
                                           cudaMemcpyDeviceToHost,
                                           stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CHECK_CUDA_ERRORS;
                ivf_cpu_fill_active_clusters_from_full_offsets(
                    search_ctx.flat_fine.h_cluster_query_offset_batch,
                    cfg.n_clusters,
                    search_ctx.flat_fine.h_active_cluster_ids_batch,
                    &search_ctx.flat_fine.h_active_cluster_count_batch);
            }
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }

        insituann::cpu_fine::CpuFineBatchView fine_view{};
        fine_view.n_query = batch;
        fine_view.h_queries = query_ptr;
        fine_view.h_queries_u8 = nullptr;
        fine_view.h_topk_dist_out = h_topk_dist;
        fine_view.h_topk_index_out = h_topk_idx;
        fine_view.h_top_nprobe_batch = search_ctx.flat_fine.h_top_nprobe_batch;
        fine_view.h_cluster_query_offset_batch = search_ctx.flat_fine.h_cluster_query_offset_batch;
        fine_view.h_cluster_query_data_batch = search_ctx.flat_fine.h_cluster_query_data_batch;
        fine_view.h_active_cluster_ids_batch = search_ctx.flat_fine.h_active_cluster_ids_batch;
        fine_view.active_cluster_count = search_ctx.flat_fine.h_active_cluster_count_batch;
        fine_view.h_topk_local_idx_batch = search_ctx.flat_fine.h_topk_local_idx_batch;
        fine_view.h_query_u8_tmp = search_ctx.flat_fine.h_query_u8_tmp;
        fine_view.h_thread_dists = search_ctx.flat_fine.h_thread_dists;
        fine_view.h_thread_idxs = search_ctx.flat_fine.h_thread_idxs;
        fine_view.h_thread_sizes = search_ctx.flat_fine.h_thread_sizes;
        fine_view.h_thread_touched = search_ctx.flat_fine.h_thread_touched;
        fine_view.h_thread_topk_capacity = search_ctx.flat_fine.h_thread_topk_capacity;
        fine_view.h_thread_query_capacity = search_ctx.flat_fine.h_thread_query_capacity;
        ivfflat_fine_cpu(&search_ctx, fine_view);

        for (int qi = 0; qi < batch; ++qi) {
            const int compact_x = batch_start + qi;
            const int source_orig = (int)dataset.reordered_indices[compact_x];
            const int source_cluster = compact_to_cluster[compact_x];
            PointExternal& rec = points[(size_t)compact_x];
            rec.source_cluster = source_cluster;

            for (int rank = 0; rank < search_k; ++rank) {
                const idx_t y = h_topk_idx[(size_t)qi * search_k + rank];
                if (y < 0 || y >= n_total || y == source_orig) continue;
                rec.r1 = std::sqrt(std::max(0.0f, h_topk_dist[(size_t)qi * search_k + rank]));
                break;
            }

            for (int rank = 0; rank < search_k; ++rank) {
                const idx_t y = h_topk_idx[(size_t)qi * search_k + rank];
                if (y < 0 || y >= n_total || y == source_orig) continue;
                const int yc = orig_to_cluster[(size_t)y];
                if (yc >= 0 && yc != source_cluster) {
                    rec.next_cluster = yc;
                    rec.external_rank = rank + 1;
                    rec.r_ext = std::sqrt(std::max(0.0f, h_topk_dist[(size_t)qi * search_k + rank]));
                    const float denom = std::max(rec.r1, 1e-12f);
                    rec.rho = rec.r_ext / denom;
                    next_counts[(size_t)source_cluster][yc]++;
                    for (size_t ki = 0; ki < k_thresholds.size(); ++ki) {
                        if (rec.external_rank <= k_thresholds[ki]) found_at_k[ki]++;
                    }
                    for (size_t ai = 0; ai < alpha_values.size(); ++ai) {
                        if (rec.rho <= alpha_values[ai]) {
                            boundary_points[ai]++;
                            boundary_counts[ai][(size_t)source_cluster][yc]++;
                        }
                    }
                    break;
                }
            }
        }

        if ((batch_start / cfg.query_batch_size + 1) % 10 == 0 || batch_start + batch == n_total) {
            std::cout << "  processed " << (batch_start + batch) << "/" << n_total << "\n";
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double scan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "  scan_ms=" << scan_ms << "\n";

    std::vector<double> r_ext_vals;
    std::vector<double> rho_vals;
    std::vector<double> rho_capped_vals;
    std::vector<double> rho_log_vals;
    std::vector<int> rank_vals;
    r_ext_vals.reserve(n_total);
    rho_vals.reserve(n_total);
    rho_capped_vals.reserve(n_total);
    rho_log_vals.reserve(n_total);
    rank_vals.reserve(n_total);
    long long found = 0;
    long long r1_zero_count = 0;
    long long r1_lt_1e_6_count = 0;
    long long r1_lt_1e_3_count = 0;
    for (const auto& rec : points) {
        if (rec.next_cluster >= 0) {
            found++;
            r_ext_vals.push_back(rec.r_ext);
            rho_vals.push_back(rec.rho);
            rho_capped_vals.push_back(std::min((double)rec.rho, 10.0));
            rho_log_vals.push_back(std::log10(std::max((double)rec.rho, 1e-12)));
            rank_vals.push_back(rec.external_rank);
            if (rec.r1 == 0.0f) r1_zero_count++;
            if (rec.r1 < 1e-6f) r1_lt_1e_6_count++;
            if (rec.r1 < 1e-3f) r1_lt_1e_3_count++;
        }
    }

    std::vector<int> next_cluster_counts;
    std::vector<int> bucket_sizes;
    next_cluster_counts.reserve(cfg.n_clusters);
    bucket_sizes.reserve(cfg.n_clusters);
    for (int cid = 0; cid < cfg.n_clusters; ++cid) {
        next_cluster_counts.push_back((int)next_counts[(size_t)cid].size());
        bucket_sizes.push_back(dataset.cluster_info.counts[cid]);
    }

    const std::string out_dir = build_output_dir(
        "04_external_neighbor_routing", "sift", cfg.size, cfg.n_clusters);
    mkdir_p(out_dir);

    {
        std::ofstream out(out_dir + "/summary.csv");
        out << "metric,mean,p50,p90,p95,p99,max\n";
        write_metric_row(out, "r_ext", compute_percentiles(r_ext_vals));
        write_metric_row(out, "rho_r_ext_over_r1", compute_percentiles(rho_vals));
        write_metric_row(out, "external_rank", compute_percentiles(rank_vals));
        write_metric_row(out, "next_cluster_count", compute_percentiles(next_cluster_counts));
        write_metric_row(out, "bucket_size", compute_percentiles(bucket_sizes));
        out << "total_points," << n_total << ",,,,,\n";
        out << "found_points," << found << ",,,,,\n";
        out << "found_rate," << ((double)found / (double)n_total) << ",,,,,\n";
        out << "r1_zero_count," << r1_zero_count << ",,,,,\n";
        out << "r1_zero_rate," << ((double)r1_zero_count / (double)std::max(found, 1LL)) << ",,,,,\n";
        out << "r1_lt_1e-6_count," << r1_lt_1e_6_count << ",,,,,\n";
        out << "r1_lt_1e-6_rate," << ((double)r1_lt_1e_6_count / (double)std::max(found, 1LL)) << ",,,,,\n";
        out << "r1_lt_1e-3_count," << r1_lt_1e_3_count << ",,,,,\n";
        out << "r1_lt_1e-3_rate," << ((double)r1_lt_1e_3_count / (double)std::max(found, 1LL)) << ",,,,,\n";
        out << "scan_ms," << scan_ms << ",,,,,\n";
    }

    {
        std::ofstream out(out_dir + "/found_by_k.csv");
        out << "K,found,found_rate\n";
        for (size_t i = 0; i < k_thresholds.size(); ++i) {
            out << k_thresholds[i] << "," << found_at_k[i] << ","
                << (double)found_at_k[i] / (double)n_total << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/topL_coverage.csv");
        out << "L,unweighted_mean,weighted_mean\n";
        for (int L : top_l_values) {
            double unweighted = 0.0;
            double weighted_num = 0.0;
            long long weighted_den = 0;
            int cluster_den = 0;
            for (const auto& cnt : next_counts) {
                if (cnt.empty()) continue;
                int total = 0;
                for (const auto& kv : cnt) total += kv.second;
                const double cover = top_l_cover(cnt, L);
                unweighted += cover;
                weighted_num += cover * (double)total;
                weighted_den += total;
                cluster_den++;
            }
            out << L << ","
                << (cluster_den > 0 ? unweighted / (double)cluster_den : 0.0) << ","
                << (weighted_den > 0 ? weighted_num / (double)weighted_den : 0.0) << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/cluster_stats.csv");
        out << "cluster_id,bucket_size,external_found,next_cluster_count";
        for (int L : top_l_values) out << ",cover_top" << L;
        out << "\n";
        for (int cid = 0; cid < cfg.n_clusters; ++cid) {
            int found_in_cluster = 0;
            for (const auto& kv : next_counts[(size_t)cid]) found_in_cluster += kv.second;
            out << cid << "," << dataset.cluster_info.counts[cid] << ","
                << found_in_cluster << "," << next_counts[(size_t)cid].size();
            for (int L : top_l_values) out << "," << top_l_cover(next_counts[(size_t)cid], L);
            out << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/boundary_summary.csv");
        out << "alpha,boundary_points,boundary_rate,next_cluster_count_mean,next_cluster_count_p50,"
            << "next_cluster_count_p90,next_cluster_count_p95,next_cluster_count_p99,next_cluster_count_max";
        for (int L : top_l_values) out << ",cover_top" << L << "_weighted";
        out << "\n";
        for (size_t ai = 0; ai < alpha_values.size(); ++ai) {
            std::vector<int> counts;
            counts.reserve(cfg.n_clusters);
            for (int cid = 0; cid < cfg.n_clusters; ++cid) {
                counts.push_back((int)boundary_counts[ai][(size_t)cid].size());
            }
            Percentiles p = compute_percentiles(counts);
            out << alpha_values[ai] << "," << boundary_points[ai] << ","
                << (double)boundary_points[ai] / (double)n_total << ","
                << p.mean << "," << p.p50 << "," << p.p90 << ","
                << p.p95 << "," << p.p99 << "," << p.max;
            for (int L : top_l_values) {
                double weighted_num = 0.0;
                long long weighted_den = 0;
                for (const auto& cnt : boundary_counts[ai]) {
                    int total = 0;
                    for (const auto& kv : cnt) total += kv.second;
                    if (total == 0) continue;
                    weighted_num += top_l_cover(cnt, L) * (double)total;
                    weighted_den += total;
                }
                out << "," << (weighted_den > 0 ? weighted_num / (double)weighted_den : 0.0);
            }
            out << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/rho_cdf.csv");
        out << "rho,cdf\n";
        std::sort(rho_vals.begin(), rho_vals.end());
        for (size_t i = 0; i < rho_vals.size(); ++i) {
            out << rho_vals[i] << "," << (double)(i + 1) / (double)rho_vals.size() << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/rho_capped_cdf.csv");
        out << "rho_capped_10,cdf\n";
        std::sort(rho_capped_vals.begin(), rho_capped_vals.end());
        for (size_t i = 0; i < rho_capped_vals.size(); ++i) {
            out << rho_capped_vals[i] << "," << (double)(i + 1) / (double)rho_capped_vals.size() << "\n";
        }
    }

    {
        std::ofstream out(out_dir + "/rho_log_cdf.csv");
        out << "log10_rho,cdf\n";
        std::sort(rho_log_vals.begin(), rho_log_vals.end());
        for (size_t i = 0; i < rho_log_vals.size(); ++i) {
            out << rho_log_vals[i] << "," << (double)(i + 1) / (double)rho_log_vals.size() << "\n";
        }
    }

    {
        std::vector<int> point_next_cluster((size_t)n_total, -1);
        std::vector<int> point_external_rank((size_t)n_total, -1);
        for (int i = 0; i < n_total; ++i) {
            point_next_cluster[(size_t)i] = points[(size_t)i].next_cluster;
            point_external_rank[(size_t)i] = points[(size_t)i].external_rank;
        }
        std::ofstream next_out(out_dir + "/point_next_cluster_i32.bin", std::ios::binary);
        next_out.write(reinterpret_cast<const char*>(point_next_cluster.data()),
                       (std::streamsize)point_next_cluster.size() * sizeof(int));
        std::ofstream rank_out(out_dir + "/point_external_rank_i32.bin", std::ios::binary);
        rank_out.write(reinterpret_cast<const char*>(point_external_rank.data()),
                       (std::streamsize)point_external_rank.size() * sizeof(int));
    }

    std::cout << "[Done] outputs: " << out_dir << "\n";
    ivf_search_ctx_free_all(&search_ctx);
    std::free(h_topk_idx);
    std::free(h_topk_dist);
    dataset.release();
    return 0;
}
