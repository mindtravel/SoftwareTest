#ifndef INSITUANN_TESTS_BENCHMARK_IVFPQ_UPDATE_WORKLOAD_OVERLAY_CUH
#define INSITUANN_TESTS_BENCHMARK_IVFPQ_UPDATE_WORKLOAD_OVERLAY_CUH

#include "ivfpq_update_workload_io.cuh"

#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace insituann::bench::ivfpq::update_workload {

struct RecallSummary {
    double recall1 = -1.0;
    double recall5 = -1.0;
    double recall10 = -1.0;
};

struct RunTiming {
    double wall_ms = 0.0;
    double main_ms = 0.0;
    double delta_ms = 0.0;
    double merge_ms = 0.0;
};

inline double elapsed_ms(std::chrono::high_resolution_clock::time_point start) {
    const auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline double l2_distance(const float* a, const float* b, int dim) {
    double sum = 0.0;
    for (int d = 0; d < dim; ++d) {
        const double diff = (double)a[d] - (double)b[d];
        sum += diff * diff;
    }
    return sum;
}

inline void insert_candidate(
    std::vector<std::pair<float, idx_t>>& heap,
    int limit,
    float dist,
    idx_t id)
{
    if (limit <= 0) return;
    if ((int)heap.size() < limit) {
        heap.emplace_back(dist, id);
        if ((int)heap.size() == limit) {
            std::make_heap(heap.begin(), heap.end());
        }
        return;
    }
    if (dist < heap.front().first) {
        std::pop_heap(heap.begin(), heap.end());
        heap.back() = {dist, id};
        std::push_heap(heap.begin(), heap.end());
    }
}

inline void scan_delta_exact(
    const detail::PqBenchmarkConfig& cfg,
    const WorkloadManifest& manifest,
    const InsertVectors& inserts,
    int actual_n_query,
    int active_insert_n,
    int merge_k,
    const float* queries,
    std::vector<idx_t>& delta_idx,
    std::vector<float>& delta_dist)
{
    const int scan_n = std::min(active_insert_n, inserts.n);
    delta_idx.assign((size_t)actual_n_query * merge_k, (idx_t)-1);
    delta_dist.assign((size_t)actual_n_query * merge_k, std::numeric_limits<float>::max());
    if (scan_n <= 0) return;

    for (int q = 0; q < actual_n_query; ++q) {
        std::vector<std::pair<float, idx_t>> best;
        best.reserve(merge_k);
        const float* query = queries + (size_t)q * cfg.dim;
        for (int row = 0; row < scan_n; ++row) {
            const float* vec = inserts.fp32.data() + (size_t)row * cfg.dim;
            const float dist = (float)l2_distance(query, vec, cfg.dim);
            insert_candidate(best, merge_k, dist, (idx_t)(manifest.base_n + (size_t)row));
        }
        std::sort(best.begin(), best.end());
        for (int k = 0; k < (int)best.size(); ++k) {
            delta_dist[(size_t)q * merge_k + k] = best[k].first;
            delta_idx[(size_t)q * merge_k + k] = best[k].second;
        }
    }
}

inline void merge_static_delta(
    const std::vector<idx_t>& static_idx,
    const std::vector<float>& static_dist,
    const std::vector<idx_t>& delta_idx,
    const std::vector<float>& delta_dist,
    const std::unordered_set<idx_t>& tombstones,
    int n_query,
    int static_k,
    int delta_k,
    int topk,
    std::vector<idx_t>& merged_idx)
{
    merged_idx.assign((size_t)n_query * topk, (idx_t)-1);
    for (int q = 0; q < n_query; ++q) {
        std::vector<std::pair<float, idx_t>> candidates;
        candidates.reserve(static_k + delta_k);
        for (int k = 0; k < static_k; ++k) {
            const idx_t id = static_idx[(size_t)q * static_k + k];
            if (id < 0 || tombstones.count(id)) continue;
            candidates.emplace_back(static_dist[(size_t)q * static_k + k], id);
        }
        for (int k = 0; k < delta_k; ++k) {
            const idx_t id = delta_idx[(size_t)q * delta_k + k];
            if (id < 0) continue;
            candidates.emplace_back(delta_dist[(size_t)q * delta_k + k], id);
        }
        const int keep = std::min(topk, (int)candidates.size());
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end());
        for (int k = 0; k < keep; ++k) {
            merged_idx[(size_t)q * topk + k] = candidates[k].second;
        }
    }
}

inline double recall_at_k(
    const std::vector<idx_t>& result,
    const std::vector<idx_t>& gt,
    int n_query,
    int result_k,
    int gt_k,
    int k_eval)
{
    if (k_eval > result_k || k_eval > gt_k) return -1.0;
    long long hits = 0;
    for (int q = 0; q < n_query; ++q) {
        std::unordered_set<idx_t> truth;
        for (int k = 0; k < k_eval; ++k) truth.insert(gt[(size_t)q * gt_k + k]);
        for (int k = 0; k < k_eval; ++k) {
            if (truth.count(result[(size_t)q * result_k + k])) ++hits;
        }
    }
    return (double)hits / (double)((long long)n_query * k_eval);
}

inline RecallSummary compute_recall(
    const std::vector<idx_t>& result,
    const std::vector<idx_t>& gt,
    int n_query,
    int topk)
{
    RecallSummary out;
    out.recall1 = recall_at_k(result, gt, n_query, topk, topk, 1);
    out.recall5 = recall_at_k(result, gt, n_query, topk, topk, 5);
    out.recall10 = recall_at_k(result, gt, n_query, topk, topk, 10);
    return out;
}

inline double search_ms_from_result(const IVFSearchBenchmarkResult& benchmark) {
    double search_ms = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "ivfpq_avg_batch_ms");
    if (search_ms <= 0.0) {
        search_ms = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
            benchmark, "ivfpq_batch_total_ms");
    }
    if (search_ms <= 0.0) search_ms = benchmark.avg_batch_time_ms;
    return search_ms;
}

inline void append_csv_row(
    const std::string& path,
    const detail::PqBenchmarkConfig& cfg,
    const WorkloadManifest& manifest,
    const TimepointSpec& tp,
    const IVFSearchBenchmarkResult& benchmark,
    const RecallSummary& recall,
    const RunTiming& timing,
    const std::string& search_impl,
    size_t n_total_vectors,
    int actual_n_query,
    int static_k,
    int repeat)
{
    const std::vector<std::string> columns = {
        "system", "search_impl", "rpq_combo_name", "dataset", "workload_manifest", "n_vectors", "dim",
        "n_clusters", "n_query", "batch_size", "n_probes", "topk", "static_overfetch_k",
        "timepoint_index", "timepoint", "active_insert_n", "active_delete_n", "repeat",
        "wall_ms", "main_ms", "delta_ms", "merge_ms", "avg_batch_ms", "qps",
        "recall_at_1", "recall_at_5", "recall_at_10", "query_preprocess_ms",
        "coarse_search_ms", "probe_metadata_ms", "pq_fine_ms", "rpq_gpu_search_ms",
        "rpq_adc_scan_ms", "rpq_cpu_rerank_ms",
    };

    std::unordered_map<std::string, std::string> string_row;
    string_row["system"] = "ivfpq_update_workload";
    string_row["search_impl"] = search_impl;
    auto combo_it = benchmark.string_fields.find("rpq_combo_name");
    string_row["rpq_combo_name"] =
        (combo_it != benchmark.string_fields.end()) ? combo_it->second : "none";
    string_row["dataset"] = cfg.dataset_lower + cfg.size_label;
    string_row["workload_manifest"] = manifest.path;

    const double avg_batch_ms = search_ms_from_result(benchmark);
    const double qps = timing.wall_ms > 0.0 ? (1000.0 * (double)actual_n_query / timing.wall_ms) : 0.0;

    std::unordered_map<std::string, double> row;
    row["n_vectors"] = (double)n_total_vectors;
    row["dim"] = (double)cfg.dim;
    row["n_clusters"] = (double)cfg.n_clusters;
    row["n_query"] = (double)actual_n_query;
    row["batch_size"] = (double)cfg.query_batch_size;
    row["n_probes"] = (double)cfg.n_probes;
    row["topk"] = (double)cfg.topk;
    row["static_overfetch_k"] = (double)static_k;
    row["timepoint_index"] = (double)tp.index;
    row["timepoint"] = (double)tp.timepoint;
    row["active_insert_n"] = (double)tp.active_insert_n;
    row["active_delete_n"] = (double)tp.active_delete_n;
    row["repeat"] = (double)repeat;
    row["wall_ms"] = timing.wall_ms;
    row["main_ms"] = timing.main_ms;
    row["delta_ms"] = timing.delta_ms;
    row["merge_ms"] = timing.merge_ms;
    row["avg_batch_ms"] = avg_batch_ms;
    row["qps"] = qps;
    row["recall_at_1"] = recall.recall1;
    row["recall_at_5"] = recall.recall5;
    row["recall_at_10"] = recall.recall10;
    row["query_preprocess_ms"] = benchmark.query_preprocess_ms;
    row["coarse_search_ms"] = benchmark.coarse_search_ms;
    row["probe_metadata_ms"] = benchmark.probe_metadata_ms;
    row["pq_fine_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "ivfpq_pq_fine_total_ms");
    row["rpq_gpu_search_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "rpq_gpu_search_ms");
    row["rpq_adc_scan_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "rpq_adc_scan_ms");
    row["rpq_cpu_rerank_ms"] = insituann::tests::ivfpq_benchmark::numeric_field_or_zero(
        benchmark, "rpq_cpu_rerank_ms");

    SearchBenchmark::appendCsvRow(path, columns, row, string_row);
}

}  // namespace insituann::bench::ivfpq::update_workload

#endif  // INSITUANN_TESTS_BENCHMARK_IVFPQ_UPDATE_WORKLOAD_OVERLAY_CUH
