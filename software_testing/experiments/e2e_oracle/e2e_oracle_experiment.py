#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

METHODS = [
    ("idx_intersection", "id intersection"),
    ("adc_threshold", "ADC threshold"),
    ("threshold", "exact threshold"),
    ("exact_recompute", "exact recompute"),
]


def read_rows(path: Path, method: str):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "method": method,
                    "n_probes": int(float(row["n_probes"])),
                    "recall_at_10": float(row.get("recall", row.get("recall_at_10", -1)) or -1),
                    "gpu_ms": float(row.get("gpu_ms", 0) or 0),
                })
            except (KeyError, ValueError):
                continue
    return rows


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row["recall_at_10"] < 0:
            continue
        grouped[(row["method"], row["n_probes"])].append(row)
    out = []
    for (method, nprobe), vals in sorted(grouped.items(), key=lambda x: (x[0][0], x[0][1])):
        # The benchmark may emit repeated rows for the same nprobe. Average recall; use median-like last stable qps.
        out.append({
            "method": method,
            "n_probes": nprobe,
            "recall_at_10": sum(v["recall_at_10"] for v in vals) / len(vals),
            "gpu_ms": sum(v["gpu_ms"] for v in vals) / len(vals),
            "runs": len(vals),
        })
    return out


def write_summary(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        cols = ["method", "n_probes", "recall_at_10", "gpu_ms", "runs"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def plot(summary, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    label = dict(METHODS)
    colors = {
        "idx_intersection": "#2f5f8f",
        "adc_threshold": "#c44e52",
        "threshold": "#d18f00",
        "exact_recompute": "#1b7f4c",
    }
    by_method = defaultdict(list)
    for row in summary:
        by_method[row["method"]].append(row)
    for vals in by_method.values():
        vals.sort(key=lambda r: r["n_probes"])

    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
    for method, _ in METHODS:
        vals = by_method.get(method, [])
        if not vals:
            continue
        ax.plot(
            [v["n_probes"] for v in vals],
            [v["recall_at_10"] for v in vals],
            marker="o",
            linewidth=2.2,
            markersize=5,
            label=label[method],
            color=colors[method],
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({r["n_probes"] for r in summary}))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("nprobe")
    ax.set_ylabel("recall@10")
    ax.set_title("End-to-end IVFFlat recall under three oracle definitions")
    ax.grid(True, axis="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "e2e_oracle_recall_at10.png")
    fig.savefig(out_dir / "e2e_oracle_recall_at10.pdf")
    plt.close(fig)

    exact = {r["n_probes"]: r for r in by_method.get("exact_recompute", [])}
    diff_rows = []
    for method in ["idx_intersection", "adc_threshold", "threshold"]:
        for row in by_method.get(method, []):
            base = exact.get(row["n_probes"])
            if base:
                diff_rows.append({
                    "method": method,
                    "n_probes": row["n_probes"],
                    "delta": row["recall_at_10"] - base["recall_at_10"],
                })
    fig, ax = plt.subplots(figsize=(8.4, 3.8), dpi=160)
    for method in ["idx_intersection", "adc_threshold", "threshold"]:
        vals = [r for r in diff_rows if r["method"] == method]
        vals.sort(key=lambda r: r["n_probes"])
        if not vals:
            continue
        ax.plot(
            [v["n_probes"] for v in vals],
            [v["delta"] * 100.0 for v in vals],
            marker="o",
            linewidth=2.2,
            markersize=5,
            label=f"{label[method]} - exact recompute",
            color=colors[method],
        )
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted({r["n_probes"] for r in summary}))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("nprobe")
    ax.set_ylabel("recall@10 delta (percentage points)")
    ax.set_title("Oracle-induced recall difference, zoomed")
    ax.grid(True, axis="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "e2e_oracle_recall_delta.png")
    fig.savefig(out_dir / "e2e_oracle_recall_delta.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="software_testing/results/e2e_oracle/raw_csv")
    ap.add_argument("--out-dir", default="software_testing/results/e2e_oracle")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    rows = []
    for method, _ in METHODS:
        path = raw_dir / f"sift100m_{method}.csv"
        if not path.exists():
            raise SystemExit(f"missing raw csv: {path}")
        rows.extend(read_rows(path, method))
    summary = summarize(rows)
    out_dir = Path(args.out_dir)
    write_summary(out_dir / "e2e_oracle_summary.csv", summary)
    plot(summary, out_dir / "figures")
    print(f"[WROTE] {out_dir / 'e2e_oracle_summary.csv'}")
    print(f"[WROTE] {out_dir / 'figures' / 'e2e_oracle_recall_at10.png'}")
    print(f"[WROTE] {out_dir / 'figures' / 'e2e_oracle_recall_delta.png'}")


if __name__ == "__main__":
    main()
