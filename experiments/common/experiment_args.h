#pragma once
#include <string>
#include <cstdlib>
#include <cstdio>
#include <filesystem>

struct ExperimentConfig {
    std::string dataset = "sift";
    std::string size = "10M";
    size_t n_vectors = 0;
    int dim = 0;
    std::string data_path;
    std::string query_path;
    std::string gnd_dir;
    std::string output_dir;
    int kmeans_iters = 10;
};

inline size_t parse_size_str(const std::string& s) {
    if (s == "1M") return 1000000;
    if (s == "10M") return 10000000;
    if (s == "100M") return 100000000;
    if (s == "1B") return 1000000000;
    std::fprintf(stderr, "[ERROR] Invalid size '%s'. Must be one of: 1M, 10M, 100M, 1B\n", s.c_str());
    std::exit(1);
}

inline ExperimentConfig parse_experiment_args(int argc, char** argv) {
    ExperimentConfig cfg;

    if (argc > 1) cfg.size = argv[1];
    cfg.n_vectors = parse_size_str(cfg.size);

    if (cfg.dataset == "sift") {
        cfg.data_path = "/data/raw_dataset/sift1b/bigann_base.bvecs";
        cfg.query_path = "/data/raw_dataset/sift1b/bigann_query.bvecs";
        cfg.gnd_dir = "/data/raw_dataset/sift1b/gnd";
        cfg.dim = 128;
    }

    return cfg;
}

inline std::string build_output_dir(const std::string& experiment_name,
                                     const std::string& dataset,
                                     const std::string& size,
                                     int n_clusters = 0) {
    const char* env_root = std::getenv("INSITUANN_REPO_ROOT");
    std::filesystem::path repo_root = env_root && env_root[0] != '\0'
        ? std::filesystem::path(env_root)
        : std::filesystem::current_path();
    std::filesystem::path base_path = repo_root / "experiments" / "outputs" / experiment_name;
    const std::string base = base_path.string();
    if (n_clusters > 0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s/%s_%s_nclusters%d",
                      base.c_str(), dataset.c_str(), size.c_str(), n_clusters);
        return std::string(buf);
    }
    return base;
}
