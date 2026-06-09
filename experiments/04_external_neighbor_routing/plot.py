#!/usr/bin/env python3
import os
import sys

import matplotlib.pyplot as plt
import numpy as np


def load_csv(path, names=True):
    return np.genfromtxt(path, delimiter=",", names=names, dtype=None, encoding="utf-8")


def plot_rho_cdf(out_dir, plot_dir):
    path = os.path.join(out_dir, "rho_cdf.csv")
    if not os.path.exists(path):
        return
    data = load_csv(path)
    plt.figure(figsize=(8, 5))
    plt.plot(data["rho"], data["cdf"], linewidth=1.5)
    plt.xlabel("r_ext / r1")
    plt.ylabel("CDF")
    plt.title("CDF of nearest external-neighbor radius ratio")
    plt.grid(True, alpha=0.3)
    plt.xlim(left=0)
    plt.ylim(0, 1.02)
    name = os.path.basename(out_dir.rstrip("/"))
    plt.savefig(os.path.join(plot_dir, f"{name}_rho_cdf.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_rho_capped_cdf(out_dir, plot_dir):
    path = os.path.join(out_dir, "rho_capped_cdf.csv")
    if not os.path.exists(path):
        return
    data = load_csv(path)
    plt.figure(figsize=(8, 5))
    plt.plot(data["rho_capped_10"], data["cdf"], linewidth=1.5)
    plt.xlabel("min(r_ext / r1, 10)")
    plt.ylabel("CDF")
    plt.title("CDF of capped external-neighbor radius ratio")
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 10)
    plt.ylim(0, 1.02)
    name = os.path.basename(out_dir.rstrip("/"))
    plt.savefig(os.path.join(plot_dir, f"{name}_rho_capped10_cdf.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_rho_log_cdf(out_dir, plot_dir):
    path = os.path.join(out_dir, "rho_log_cdf.csv")
    if not os.path.exists(path):
        return
    data = load_csv(path)
    plt.figure(figsize=(8, 5))
    plt.plot(data["log10_rho"], data["cdf"], linewidth=1.5)
    plt.xlabel("log10(r_ext / r1)")
    plt.ylabel("CDF")
    plt.title("CDF of log radius ratio")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.02)
    name = os.path.basename(out_dir.rstrip("/"))
    plt.savefig(os.path.join(plot_dir, f"{name}_rho_log_cdf.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_found_by_k(out_dir, plot_dir):
    path = os.path.join(out_dir, "found_by_k.csv")
    if not os.path.exists(path):
        return
    data = load_csv(path)
    plt.figure(figsize=(7, 5))
    plt.plot(data["K"], data["found_rate"], "o-", linewidth=2)
    plt.xlabel("K")
    plt.ylabel("External found rate")
    plt.title("External-neighbor found rate vs K")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.02)
    name = os.path.basename(out_dir.rstrip("/"))
    plt.savefig(os.path.join(plot_dir, f"{name}_found_by_k.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_topl(out_dir, plot_dir):
    path = os.path.join(out_dir, "topL_coverage.csv")
    if not os.path.exists(path):
        return
    data = load_csv(path)
    plt.figure(figsize=(7, 5))
    plt.plot(data["L"], data["unweighted_mean"], "o-", label="unweighted")
    plt.plot(data["L"], data["weighted_mean"], "s-", label="weighted")
    plt.xlabel("Top-L next clusters")
    plt.ylabel("Coverage")
    plt.title("Top-L next-cluster coverage")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.02)
    plt.legend()
    name = os.path.basename(out_dir.rstrip("/"))
    plt.savefig(os.path.join(plot_dir, f"{name}_topL_coverage.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_next_count_cdf(out_dir, plot_dir):
    path = os.path.join(out_dir, "cluster_stats.csv")
    if not os.path.exists(path):
        return
    data = load_csv(path)
    vals = np.sort(data["next_cluster_count"])
    if vals.size == 0:
        return
    cdf = np.arange(1, vals.size + 1) / vals.size
    plt.figure(figsize=(8, 5))
    plt.plot(vals, cdf, linewidth=1.5)
    plt.xlabel("Unique next clusters per IVF bucket")
    plt.ylabel("CDF")
    plt.title("CDF of next-cluster count per bucket")
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.02)
    name = os.path.basename(out_dir.rstrip("/"))
    plt.savefig(os.path.join(plot_dir, f"{name}_next_count_cdf.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(data["bucket_size"], data["next_cluster_count"], s=5, alpha=0.35)
    plt.xlabel("Bucket size")
    plt.ylabel("Unique next clusters")
    plt.title("Next-cluster count vs bucket size")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(plot_dir, f"{name}_next_count_vs_bucket_size.png"), dpi=150, bbox_inches="tight")
    plt.close()


def main():
    if len(sys.argv) < 2:
        print("Usage: plot.py <experiment_output_dir> [output_plot_dir]")
        sys.exit(1)
    out_dir = sys.argv[1]
    plot_dir = sys.argv[2] if len(sys.argv) > 2 else "experiments/plots/04_external_neighbor_routing"
    os.makedirs(plot_dir, exist_ok=True)
    plot_rho_cdf(out_dir, plot_dir)
    plot_rho_capped_cdf(out_dir, plot_dir)
    plot_rho_log_cdf(out_dir, plot_dir)
    plot_found_by_k(out_dir, plot_dir)
    plot_topl(out_dir, plot_dir)
    plot_next_count_cdf(out_dir, plot_dir)
    print(f"[plot] saved figures to {plot_dir}")


if __name__ == "__main__":
    main()
