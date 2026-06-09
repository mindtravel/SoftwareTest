#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


GLOBAL_K_COLORS = {
    8: "#4c78a8",
    20: "#59a14f",
    64: "#f28e2b",
    128: "#e15759",
    256: "#76b7b2",
    512: "#b07aa1",
}

ROW_COLORS = {
    64: "#0072B2",
    256: "#E69F00",
    1024: "#009E73",
    2048: "#D55E00",
    4096: "#CC79A7",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot tiered reduce recall/throughput as thread_k changes.")
    parser.add_argument(
        "--csv",
        default="tests/results/tiered_recall/perf/topk_perf_raw_expanded.csv")
    parser.add_argument(
        "--out",
        default="software_testing/report&ppt/figures/tiered_threadk_recall_throughput.png")
    parser.add_argument(
        "--out-dir",
        default="software_testing/report&ppt/figures/tiered_threadk_by_rows")
    parser.add_argument("--rows", default="")
    parser.add_argument("--local-k", type=int, default=0,
                        help="Deprecated single local_k filter. Use --local-ks for sweeps.")
    parser.add_argument("--local-ks", default="",
                        help="Comma-separated local_k values. Empty means all local_k values in the CSV.")
    parser.add_argument("--global-ks", default="32,64,128,256")
    return parser.parse_args()


def parse_int_set(value: str) -> set[int]:
    return {int(x) for x in value.replace(",", " ").split() if x}


def read_rows(path: Path, selected_rows: set[int], local_ks: set[int], global_ks: set[int]):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["backend"] != "tiered":
                continue
            rows_v = int(float(row["rows"]))
            local_k_v = int(float(row["local_k"]))
            if selected_rows and rows_v not in selected_rows:
                continue
            if local_ks and local_k_v not in local_ks:
                continue
            global_k = int(float(row["global_k"]))
            if global_k not in global_ks:
                continue
            sources = int(float(row["sources"]))
            latency = float(row["latency_ms"])
            width = sources * local_k_v
            items = rows_v * width
            rows.append({
                "rows": rows_v,
                "sources": sources,
                "local_k": local_k_v,
                "global_k": global_k,
                "thread_k": int(float(row["thread_topk"])),
                "recall": float(row["recall_at_k"]),
                "items_per_ms": items / latency if latency > 0 else 0.0,
            })
    if not rows:
        raise SystemExit(f"no matching tiered rows in {path}")
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["global_k"], row["rows"], row["local_k"], row["thread_k"])].append(row)

    by_global = defaultdict(list)
    for (global_k, rows_v, local_k, thread_k), vals in groups.items():
        by_global[global_k].append({
            "rows": rows_v,
            "local_k": local_k,
            "thread_k": thread_k,
            "recall": sum(v["recall"] for v in vals) / len(vals),
            "items_per_ms": sum(v["items_per_ms"] for v in vals) / len(vals),
            "n": len(vals),
        })
    return {global_k: sorted(vals, key=lambda r: (r["rows"], r["local_k"], r["thread_k"]))
            for global_k, vals in sorted(by_global.items())}


LOCAL_K_STYLES = {
    8: "o",
    16: "s",
    24: "v",
    32: "^",
    64: "D",
    96: "<",
    128: "P",
    192: ">",
    256: "X",
    512: "*",
}


def pareto_front(points):
    ordered = sorted(points, key=lambda r: (-r["recall"], -r["items_per_ms"]))
    front = []
    best_throughput = -1.0
    for row in ordered:
        if row["items_per_ms"] > best_throughput:
            front.append(row)
            best_throughput = row["items_per_ms"]
    return sorted(front, key=lambda r: max(1e-4, 1.0 - r["recall"]), reverse=True)


def plot_panel(ax, points, global_k: int):
    loss_floor = 1e-4
    by_rows = defaultdict(list)
    for point in points:
        by_rows[point["rows"]].append(point)

    for rows_v, vals in sorted(by_rows.items()):
        color = ROW_COLORS.get(rows_v, "#333333")
        front = pareto_front(vals)
        front_ids = {(v["local_k"], v["thread_k"]) for v in front}

        non_front = [v for v in vals if (v["local_k"], v["thread_k"]) not in front_ids]
        if non_front:
            ax.scatter(
                [max(loss_floor, 1.0 - v["recall"]) for v in non_front],
                [v["items_per_ms"] / 1e6 for v in non_front],
                s=18, color=color, alpha=0.32, linewidths=0)

        x = [max(loss_floor, 1.0 - v["recall"]) for v in front]
        y = [v["items_per_ms"] / 1e6 for v in front]
        ax.plot(x, y, color=color, linewidth=1.9, marker="o", markersize=4.8,
                label=f"rows={rows_v}")
        for px, py, val in zip(x, y, front):
            ax.annotate(
                f"l{val['local_k']}/t{val['thread_k']}",
                (px, py),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=6.7,
                color=color)

    ax.set_title(f"global_k={global_k}", fontsize=12, pad=6)
    ax.set_xscale("log")
    ax.set_xlim(1.0, loss_floor)
    ax.set_xticks([1.0, 1e-1, 1e-2, 1e-3, 1e-4])
    ax.set_xticklabels(["1", "0.1", "0.01", "0.001", "<=0.0001"])
    ax.grid(True, axis="both", linestyle="--", alpha=0.32)


def legend_handles(summary_by_global):
    rows_values = sorted({point["rows"] for points in summary_by_global.values() for point in points})
    return [
        plt.Line2D([0], [0], color=ROW_COLORS.get(rows_v, "#333333"),
                   marker="o", linestyle="-", label=f"rows={rows_v}")
        for rows_v in rows_values
    ]


def plot_combined(summary_by_global, out: Path):
    plt.rcParams.update({"font.size": 10})
    global_items = list(summary_by_global.items())
    n_panels = len(global_items)
    ncols = 2
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.8, 7.9), squeeze=False)

    for ax, (global_k, points) in zip(axes.flat, global_items):
        plot_panel(ax, points, global_k)
    for ax in axes.flat[n_panels:]:
        ax.axis("off")

    for ax in axes[-1, :]:
        if ax.has_data():
            ax.set_xlabel("average recall loss 1 - recall@k (log scale)")
    for ax in axes[:, 0]:
        if ax.has_data():
            ax.set_ylabel("average throughput (million items/ms)")

    handles = legend_handles(summary_by_global)
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=min(4, max(1, len(handles))),
        frameon=False)
    fig.suptitle(
        "tiered reduce Pareto front by global_k",
        y=0.982,
        fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=2.1, w_pad=2.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    local_ks = parse_int_set(args.local_ks)
    if args.local_k > 0:
        local_ks = {args.local_k}
    rows = read_rows(
        root / args.csv,
        parse_int_set(args.rows),
        local_ks,
        parse_int_set(args.global_ks))
    summary_by_global = summarize(rows)
    out = root / args.out
    plot_combined(summary_by_global, out)
    print(f"figure={out}")
    for global_k, points in summary_by_global.items():
        front_count = 0
        for rows_v in sorted({p["rows"] for p in points}):
            front = pareto_front([p for p in points if p["rows"] == rows_v])
            front_count += len(front)
            details = ", ".join(
                f"l={p['local_k']},t={p['thread_k']}:recall={p['recall']:.4f},items/ms={p['items_per_ms']:.1f}"
                for p in front)
            print(f"global_k={global_k} rows={rows_v} pareto {details}")
        print(f"global_k={global_k} pareto_points={front_count}")


if __name__ == "__main__":
    main()
