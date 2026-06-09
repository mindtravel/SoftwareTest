#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

METHODS = [
    ("idx_intersection", "id交集"),
    ("adc_threshold", "ADC距离阈值"),
    ("exact_recompute", "精确重算"),
]
DEFAULT_DATASETS = ["sift100m", "deep100m", "spacev100m"]
COLORS = {
    "idx_intersection": "#2f5f8f",
    "adc_threshold": "#c44e52",
    "threshold": "#c77c02",
    "exact_recompute": "#1b7f4c",
}


def read_rows(path: Path, dataset: str, method: str):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                recall = row.get("recall_at_10") or row.get("recall")
                rows.append({
                    "dataset": dataset,
                    "method": method,
                    "n_probes": int(float(row["n_probes"])),
                    "recall_at_10": float(recall),
                    "gpu_ms": float(row.get("gpu_ms", 0) or 0),
                    "qps": float(row.get("qps", 0) or 0),
                })
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["recall_at_10"] >= 0:
            grouped[(row["dataset"], row["method"], row["n_probes"])].append(row)

    summary = []
    for (dataset, method, nprobe), vals in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        summary.append({
            "dataset": dataset,
            "method": method,
            "n_probes": nprobe,
            "recall_at_10": sum(v["recall_at_10"] for v in vals) / len(vals),
            "gpu_ms": sum(v["gpu_ms"] for v in vals) / len(vals),
            "qps": sum(v["qps"] for v in vals) / len(vals),
            "runs": len(vals),
        })
    return summary


def write_summary(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        fields = ["dataset", "method", "n_probes", "recall_at_10", "gpu_ms", "qps", "runs"]
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rows_by_method(summary):
    by_method = defaultdict(list)
    for row in summary:
        by_method[row["method"]].append(row)
    for vals in by_method.values():
        vals.sort(key=lambda r: r["n_probes"])
    return by_method


def dataset_title(dataset: str) -> str:
    names = {
        "sift100m": "SIFT100M",
        "deep100m": "DEEP100M",
        "spacev100m": "SPACEV100M",
    }
    return names.get(dataset, dataset.upper())


def configure_plot_style():
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(font_path).exists():
        font_manager.fontManager.addfont(font_path)
        font_name = font_manager.FontProperties(fname=font_path).get_name()
        plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


def plot_combined_recall(summary, datasets, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = dict(METHODS)
    configure_plot_style()
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, len(datasets), figsize=(13.8, 4.3), dpi=170, sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    handles = []
    legend_methods = []
    for ax, dataset in zip(axes, datasets):
        rows = [r for r in summary if r["dataset"] == dataset]
        by_method = rows_by_method(rows)
        for method, _ in METHODS:
            vals = by_method.get(method, [])
            if not vals:
                continue
            line, = ax.plot(
                [v["n_probes"] for v in vals],
                [v["recall_at_10"] for v in vals],
                marker="o",
                linewidth=2.0,
                markersize=4.5,
                label=labels[method],
                color=COLORS[method],
            )
            if method not in legend_methods:
                handles.append(line)
                legend_methods.append(method)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["n_probes"] for r in rows}))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_title(dataset_title(dataset))
        ax.set_xlabel("nprobe")
        ax.grid(True, axis="both", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Recall@10")
    fig.legend(
        handles,
        [labels[m] for m in legend_methods],
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "pq_oracle_recall_at10_combined.png")
    fig.savefig(out_dir / "pq_oracle_recall_at10_combined.pdf")
    plt.close(fig)


def plot_combined_delta(summary, datasets, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = dict(METHODS)
    delta_methods = ["idx_intersection", "adc_threshold", "exact_recompute"]
    configure_plot_style()
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, len(datasets), figsize=(13.8, 4.1), dpi=170, sharey=False)
    if len(datasets) == 1:
        axes = [axes]

    handles = []
    legend_methods = []
    for ax, dataset in zip(axes, datasets):
        rows = [r for r in summary if r["dataset"] == dataset]
        by_method = rows_by_method(rows)
        exact = {r["n_probes"]: r for r in by_method.get("exact_recompute", [])}
        for method in delta_methods:
            vals = []
            for row in by_method.get(method, []):
                base = exact.get(row["n_probes"])
                if base:
                    vals.append({
                        "n_probes": row["n_probes"],
                        "delta_pp": (row["recall_at_10"] - base["recall_at_10"]) * 100.0,
                    })
            vals.sort(key=lambda r: r["n_probes"])
            if not vals:
                continue
            line, = ax.plot(
                [v["n_probes"] for v in vals],
                [v["delta_pp"] for v in vals],
                marker="o",
                linewidth=2.0,
                markersize=4.5,
                label=("精确重算" if method == "exact_recompute" else f"{labels[method]} - 相对精确重算"),
                color=COLORS[method],
            )
            if method not in legend_methods:
                handles.append(line)
                legend_methods.append(method)
        ax.axhline(0, color="#333333", linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["n_probes"] for r in rows}))
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.set_title(dataset_title(dataset))
        ax.set_xlabel("nprobe")
        ax.grid(True, axis="both", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Recall@10差值（百分点）")
    fig.legend(
        handles,
        [("精确重算" if m == "exact_recompute" else f"{labels[m]} - 相对精确重算") for m in legend_methods],
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "pq_oracle_recall_delta_combined.png")
    fig.savefig(out_dir / "pq_oracle_recall_delta_combined.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Summarize and plot IVFPQ recall oracle experiments.")
    parser.add_argument("--raw-dir", default="software_testing/results/pq_oracle/raw_csv")
    parser.add_argument("--out-dir", default="software_testing/results/pq_oracle")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    rows = []
    for dataset in args.datasets:
        for method, _ in METHODS:
            path = raw_dir / f"{dataset}_{method}.csv"
            if not path.exists():
                raise SystemExit(f"missing raw csv: {path}")
            rows.extend(read_rows(path, dataset, method))

    summary = summarize(rows)
    out_dir = Path(args.out_dir)
    write_summary(out_dir / "pq_oracle_summary.csv", summary)
    plot_combined_recall(summary, args.datasets, out_dir / "figures")
    plot_combined_delta(summary, args.datasets, out_dir / "figures")
    print(f"[WROTE] {out_dir / 'pq_oracle_summary.csv'}")
    print(f"[WROTE] {out_dir / 'figures'}")


if __name__ == "__main__":
    main()
