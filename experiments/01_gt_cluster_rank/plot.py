#!/usr/bin/env python3
"""
Plot GT top-k cluster rank distribution.

Reads CSV files like:
  gt_cluster_rank_stats_1M_nclusters1024.csv

Each CSV has columns:
  rank, top1_count, top1_pct, top2_count, top2_pct, ..., top10_count, top10_pct

Generates 10 subplots (one per top-k), showing the CDF of cluster ranks.
"""

import sys
import os
import glob
import numpy as np
import matplotlib.pyplot as plt


def plot_single_dataset(csv_path, out_dir=None):
    """Plot GT cluster rank distribution for a single CSV file."""
    if out_dir is None:
        # 默认输出到 experiments/plots 目录
        default_out = "experiments/plots"
        os.makedirs(default_out, exist_ok=True)
        out_dir = default_out

    basename = os.path.basename(csv_path).replace(".csv", "")
    # Parse dataset info from filename
    # e.g., gt_cluster_rank_stats_1M_nclusters1024
    parts = basename.split("_")
    dataset_size = "unknown"
    n_clusters = "unknown"
    for p in parts:
        if p.startswith("nclusters"):
            n_clusters = p.replace("nclusters", "")
        elif p in ["1M", "10M", "100M", "1B"]:
            dataset_size = p

    # Load data
    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    ranks = data[:, 0].astype(int)
    n_queries = int(data[:, 1].sum())  # total count for top1

    # Create figure with 10 subplots (2 rows x 5 cols)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(f"GT Top-k Cluster Rank Distribution\n"
                 f"Dataset: SIFT{dataset_size}, Clusters: {n_clusters}, Queries: {n_queries}",
                 fontsize=14, fontweight="bold")

    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for i in range(10):
        ax = axes[i // 5, i % 5]
        col_idx = 1 + i * 2  # count column index
        counts = data[:, col_idx].astype(int)

        # Compute CDF: P(rank <= r)
        cdf = np.cumsum(counts) / n_queries * 100.0

        # Plot CDF
        ax.plot(ranks, cdf, color=colors[i], linewidth=1.5)
        ax.fill_between(ranks, cdf, alpha=0.3, color=colors[i])

        # Mark key percentiles
        for pct in [50, 80, 90, 95, 99]:
            idx = np.searchsorted(cdf, pct, side="left")
            if idx < len(ranks):
                ax.axhline(y=pct, color="gray", linestyle="--", alpha=0.3, linewidth=0.5)
                ax.axvline(x=ranks[idx], color="gray", linestyle="--", alpha=0.3, linewidth=0.5)
                if pct == 90:
                    ax.text(ranks[idx] + 1, pct + 2, f"{pct}%@r={ranks[idx]}",
                            fontsize=7, color="darkred")

        ax.set_xlabel("Coarse Rank", fontsize=9)
        ax.set_ylabel("CDF (%)", fontsize=9)
        ax.set_title(f"GT Top-{i+1}", fontsize=10, fontweight="bold")
        ax.set_xlim(0, min(n_clusters, 200))  # Limit x-axis for readability
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(out_dir, f"{basename}_cdf.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved CDF plot to {out_path}")
    plt.close()

    # Also create a summary plot: median rank vs top-k
    fig, ax = plt.subplots(figsize=(10, 6))
    median_ranks = []
    p80_ranks = []
    p90_ranks = []
    p95_ranks = []
    p99_ranks = []

    for i in range(10):
        col_idx = 1 + i * 2
        counts = data[:, col_idx].astype(int)
        cdf = np.cumsum(counts) / n_queries

        median_ranks.append(ranks[np.searchsorted(cdf, 0.5, side="left")])
        p80_ranks.append(ranks[np.searchsorted(cdf, 0.8, side="left")])
        p90_ranks.append(ranks[np.searchsorted(cdf, 0.9, side="left")])
        p95_ranks.append(ranks[np.searchsorted(cdf, 0.95, side="left")])
        p99_ranks.append(ranks[np.searchsorted(cdf, 0.99, side="left")])

    x = np.arange(1, 11)
    ax.plot(x, median_ranks, "o-", label="Median (50%)", linewidth=2)
    ax.plot(x, p80_ranks, "s-", label="80%", linewidth=1.5, alpha=0.8)
    ax.plot(x, p90_ranks, "^-", label="90%", linewidth=1.5, alpha=0.8)
    ax.plot(x, p95_ranks, "v-", label="95%", linewidth=1.5, alpha=0.8)
    ax.plot(x, p99_ranks, "d-", label="99%", linewidth=1.5, alpha=0.8)

    ax.set_xlabel("GT Top-k", fontsize=12)
    ax.set_ylabel("Coarse Rank", fontsize=12)
    ax.set_title(f"GT Top-k Cluster Rank Percentiles\nSIFT{dataset_size}, {n_clusters} clusters", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    out_path2 = os.path.join(out_dir, f"{basename}_percentiles.png")
    plt.savefig(out_path2, dpi=150, bbox_inches="tight")
    print(f"[Plot] Saved percentiles plot to {out_path2}")
    plt.close()


def main():
    if len(sys.argv) > 1:
        csv_paths = sys.argv[1:]
    else:
        csv_paths = glob.glob("gt_cluster_rank_stats_*.csv")
        if not csv_paths:
            print("Usage: python plot_gt_cluster_rank.py <csv_file> [csv_file2 ...]")
            print("   Or: run in directory with gt_cluster_rank_stats_*.csv files")
            sys.exit(1)

    for csv_path in csv_paths:
        if not os.path.exists(csv_path):
            print(f"[WARN] File not found: {csv_path}")
            continue
        print(f"[Plot] Processing {csv_path}...")
        plot_single_dataset(csv_path)


if __name__ == "__main__":
    main()
