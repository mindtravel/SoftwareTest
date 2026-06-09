#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

COLORS = {
    "warpsort": "#0072B2",
    "tiered": "#009E73",
    "cub_block": "#D55E00",
}
LABELS = {
    "warpsort": "warp reduce",
    "tiered": "tiered reduce",
    "cub_block": "cub_block reduce",
}
MARKERS = {
    "warpsort": "o",
    "tiered": "s",
    "cub_block": "^",
}


def parse_args():
    p = argparse.ArgumentParser(description="Plot large backend strategy comparison.")
    p.add_argument("--csv", default="tests/results/tiered_recall/perf/topk_backend_large_raw.csv")
    p.add_argument("--out", default="software_testing/report&ppt/figures/topk_backend_large_latency.png")
    return p.parse_args()


def read_rows(path):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            parsed = dict(row)
            for key in ["rows", "sources", "local_k", "global_k", "thread_topk"]:
                parsed[key] = int(float(row[key]))
            for key in ["latency_ms", "recall_at_k"]:
                parsed[key] = float(row[key])
            parsed["width"] = parsed["sources"] * parsed["local_k"]
            parsed["items_per_ms"] = (parsed["rows"] * parsed["width"] / parsed["latency_ms"]
                                      if parsed["latency_ms"] > 0 else 0.0)
            rows.append(parsed)
    if not rows:
        raise SystemExit(f"empty csv: {path}")
    return rows


def plot(rows, out):
    by_batch = defaultdict(list)
    for row in rows:
        by_batch[row["rows"]].append(row)

    batches = sorted(by_batch)
    fig, axes = plt.subplots(1, len(batches), figsize=(13.2, 4.2), sharey=True)
    if len(batches) == 1:
        axes = [axes]

    for ax, batch in zip(axes, batches):
        vals = by_batch[batch]
        for backend in ["warpsort", "tiered", "cub_block"]:
            points = sorted([v for v in vals if v["backend"] == backend], key=lambda v: v["global_k"])
            if not points:
                continue
            ax.plot(
                [p["global_k"] for p in points],
                [p["latency_ms"] for p in points],
                marker=MARKERS[backend],
                linewidth=2.0,
                markersize=5.8,
                color=COLORS[backend],
                label=LABELS[backend],
            )
            for p in points:
                ax.annotate(
                    f"{p['latency_ms']:.2f}",
                    (p["global_k"], p["latency_ms"]),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=7,
                    color=COLORS[backend],
                )
        ax.set_title(f"batch_size={batch}", fontsize=11, pad=7)
        ax.set_xlabel("k")
        ax.set_xticks([32, 64, 128, 256])
        ax.set_yscale("log")
        ax.grid(True, axis="both", linestyle="--", alpha=0.28)

    axes[0].set_ylabel("latency (ms, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    seen = {}
    for h, l in zip(handles, labels):
        seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Large-scale Top-K reducer latency by backend", y=1.10, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def summarize(rows):
    by_shape = defaultdict(dict)
    for row in rows:
        by_shape[(row["rows"], row["global_k"])][row["backend"]] = row
    print("shape,best_backend,best_latency_ms,tiered_vs_cub_speedup")
    for shape in sorted(by_shape):
        vals = by_shape[shape]
        best = min(vals.values(), key=lambda r: r["latency_ms"])
        tiered = vals.get("tiered")
        cub = vals.get("cub_block")
        speedup = cub["latency_ms"] / tiered["latency_ms"] if tiered and cub else 0.0
        print(f"{shape},{best['backend']},{best['latency_ms']:.6f},{speedup:.3f}")


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    rows = read_rows(root / args.csv)
    out = root / args.out
    plot(rows, out)
    print(f"figure={out}")
    summarize(rows)


if __name__ == "__main__":
    main()
