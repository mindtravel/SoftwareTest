#pragma once
#include "experiment_args.h"
#include "cuda/dataset/sift/sift_dataset.h"
#include <vector>
#include <string>

struct LoadedDataset {
    float* h_base = nullptr;
    float* h_query = nullptr;
    int* h_gt_int = nullptr;
    float* h_gt_dist = nullptr;
    int n_base = 0;
    int n_query = 0;
    int dim = 0;
    int gt_k = 0;
    int gt_n_query = 0;
};

inline LoadedDataset load_experiment_dataset(const ExperimentConfig& cfg) {
    using namespace insituann::dataset;
    LoadedDataset data;

    auto base_info = SIFTDataset::load_bvecs_pinned(cfg.data_path, &data.h_base, cfg.n_vectors);
    data.n_base = (int)base_info.n;
    data.dim = base_info.dim;

    auto query_info = SIFTDataset::load_bvecs_pinned(cfg.query_path, &data.h_query, 0);
    data.n_query = (int)query_info.n;

    std::string dataset_name = cfg.dataset + cfg.size + "-" + std::to_string(data.dim) + "-euclidean";
    SIFTDataset::load_ground_truth(dataset_name, &data.h_gt_int, &data.h_gt_dist,
                                   data.gt_n_query, data.gt_k, cfg.gnd_dir);

    return data;
}

inline void free_experiment_dataset(LoadedDataset& data) {
    using namespace insituann::dataset;
    SIFTDataset::free_pinned(data.h_base);
    SIFTDataset::free_pinned(data.h_query);
    delete[] data.h_gt_int;
    delete[] data.h_gt_dist;
    data.h_base = nullptr;
    data.h_query = nullptr;
    data.h_gt_int = nullptr;
    data.h_gt_dist = nullptr;
}
