#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

BACKEND_COLORS = {
    "warpsort": "#4c78a8",
    "tiered": "#59a14f",
    "cub_block": "#e15759",
    "tiered_fusion": "#b07aa1",
}
THREAD_COLORS = {
    1: "#9ecae1",
    2: "#6baed6",
    4: "#4292c6",
    8: "#2171b5",
    16: "#08519c",
    32: "#08306b",
    64: "#041f4a",
}


def parse_args():
    p = argparse.ArgumentParser(description="Analyze and plot candidate Top-K performance sweep results.")
    p.add_argument("--csv", default="tests/results/tiered_recall/perf/topk_perf_raw.csv")
    p.add_argument("--out-dir", default="tests/results/tiered_recall/perf/figures")
    return p.parse_args()


def fnum(row, key):
    return float(row[key])


def read_rows(path):
    rows = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            parsed = dict(row)
            for key in ["trial", "rows", "sources", "local_k", "global_k", "thread_topk"]:
                parsed[key] = int(float(row[key]))
            for key in ["latency_ms", "qps", "recall_at_k", "idx_recall_at_k"]:
                parsed[key] = float(row[key])
            parsed["width"] = parsed["sources"] * parsed["local_k"]
            parsed["items"] = parsed["rows"] * parsed["width"]
            parsed["items_per_ms"] = parsed["items"] / parsed["latency_ms"] if parsed["latency_ms"] > 0 else 0.0
            rows.append(parsed)
    if not rows:
        raise SystemExit(f"empty csv: {path}")
    return rows


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def best_tiered(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["backend"] != "tiered":
            continue
        key = (row["rows"], row["sources"], row["local_k"], row["global_k"])
        groups[key].append(row)
    out = []
    for key, vals in groups.items():
        best = max(vals, key=lambda r: (r["items_per_ms"], r["recall_at_k"]))
        exact = max(vals, key=lambda r: r["recall_at_k"])
        out.append({
            "rows": best["rows"],
            "sources": best["sources"],
            "local_k": best["local_k"],
            "global_k": best["global_k"],
            "width": best["width"],
            "best_thread_topk": best["thread_topk"],
            "best_latency_ms": f"{best['latency_ms']:.6f}",
            "best_items_per_ms": f"{best['items_per_ms']:.3f}",
            "best_recall_at_k": f"{best['recall_at_k']:.6f}",
            "max_recall_at_k": f"{exact['recall_at_k']:.6f}",
        })
    return sorted(out, key=lambda r: (r["rows"], r["width"], r["global_k"]))


def backend_winners(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["backend"] not in {"warpsort", "tiered", "cub_block"}:
            continue
        key = (row["rows"], row["sources"], row["local_k"], row["global_k"], row["backend"])
        groups[key].append(row)

    best_backend_per_shape = defaultdict(dict)
    for key, vals in groups.items():
        rows_v, sources, local_k, global_k, backend = key
        best = max(vals, key=lambda r: (r["items_per_ms"], r["recall_at_k"]))
        best_backend_per_shape[(rows_v, sources, local_k, global_k)][backend] = best

    out = []
    for shape, by_backend in best_backend_per_shape.items():
        if not by_backend:
            continue
        winner = max(by_backend.values(), key=lambda r: r["items_per_ms"])
        warpsort = by_backend.get("warpsort")
        speedup_vs_warpsort = winner["items_per_ms"] / warpsort["items_per_ms"] if warpsort and warpsort["items_per_ms"] > 0 else 0.0
        out.append({
            "rows": winner["rows"],
            "sources": winner["sources"],
            "local_k": winner["local_k"],
            "global_k": winner["global_k"],
            "width": winner["width"],
            "winner_backend": winner["backend"],
            "winner_thread_topk": winner["thread_topk"],
            "winner_latency_ms": f"{winner['latency_ms']:.6f}",
            "winner_items_per_ms": f"{winner['items_per_ms']:.3f}",
            "winner_recall_at_k": f"{winner['recall_at_k']:.6f}",
            "speedup_vs_warpsort": f"{speedup_vs_warpsort:.3f}",
        })
    return sorted(out, key=lambda r: (r["rows"], r["width"], r["global_k"]))


def plot_tiered_thread(rows, out_dir):
    tiered = [r for r in rows if r["backend"] == "tiered"]
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for tk in sorted({r["thread_topk"] for r in tiered}):
        vals = [r for r in tiered if r["thread_topk"] == tk]
        ax.scatter(
            [r["latency_ms"] for r in vals],
            [r["recall_at_k"] for r in vals],
            s=[18 + 5 * math.log2(max(2, r["width"])) for r in vals],
            alpha=0.55,
            color=THREAD_COLORS.get(tk),
            label=f"thread_topk={tk}",
            edgecolors="none",
        )
    ax.set_xscale("log")
    ax.set_xlabel("latency_ms (log)")
    ax.set_ylabel("recall@k")
    ax.set_title("Tiered recall-latency trade-off")
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    path = out_dir / "tiered_recall_latency_tradeoff.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_best_thread(best_rows, out_dir):
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for row in best_rows:
        tk = int(row["best_thread_topk"])
        ax.scatter(
            int(row["width"]),
            int(row["global_k"]),
            s=35 + 25 * math.log2(max(2, int(row["rows"]))),
            color=THREAD_COLORS.get(tk, "#333333"),
            alpha=0.75,
            edgecolors="#222222",
            linewidths=0.35,
        )
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="", color=color, label=f"thread_topk={tk}")
        for tk, color in THREAD_COLORS.items()
        if any(int(r["best_thread_topk"]) == tk for r in best_rows)
    ]
    ax.set_xscale("log")
    ax.set_xlabel("candidate width = sources * local_k (log)")
    ax.set_ylabel("global_k")
    ax.set_title("Best tiered thread_topk by shape")
    ax.grid(alpha=0.25)
    ax.legend(handles=handles, ncol=3, fontsize=8)
    fig.tight_layout()
    path = out_dir / "tiered_best_thread_topk_by_shape.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_backend_winners(winners, out_dir):
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for backend in ["warpsort", "tiered", "cub_block"]:
        vals = [r for r in winners if r["winner_backend"] == backend]
        if not vals:
            continue
        ax.scatter(
            [int(r["width"]) for r in vals],
            [int(r["global_k"]) for r in vals],
            s=[40 + 25 * math.log2(max(2, int(r["rows"]))) for r in vals],
            color=BACKEND_COLORS[backend],
            alpha=0.72,
            label=backend,
            edgecolors="#222222",
            linewidths=0.35,
        )
    ax.set_xscale("log")
    ax.set_xlabel("candidate width = sources * local_k (log)")
    ax.set_ylabel("global_k")
    ax.set_title("Fastest backend by shape")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "backend_winner_by_shape.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_backend_qps(rows, out_dir):
    best = defaultdict(list)
    for row in rows:
        if row["backend"] not in {"warpsort", "tiered", "cub_block"}:
            continue
        key = (row["backend"], row["width"])
        best[key].append(row["items_per_ms"])
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for backend in ["warpsort", "tiered", "cub_block"]:
        points = []
        for (b, width), vals in best.items():
            if b != backend:
                continue
            vals = sorted(vals)
            points.append((width, vals[len(vals) // 2]))
        points.sort()
        if points:
            ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", color=BACKEND_COLORS[backend], label=backend)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("candidate width = sources * local_k (log)")
    ax.set_ylabel("median items/ms (log)")
    ax.set_title("Backend throughput trend")
    ax.grid(alpha=0.25, which="both")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "backend_throughput_by_width.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    rows = read_rows(root / args.csv)
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    best_rows = best_tiered(rows)
    winners = backend_winners(rows)
    write_csv(out_dir.parent / "tiered_best_thread_topk.csv", list(best_rows[0].keys()), best_rows)
    write_csv(out_dir.parent / "backend_winners.csv", list(winners[0].keys()), winners)

    paths = [
        plot_tiered_thread(rows, out_dir),
        plot_best_thread(best_rows, out_dir),
        plot_backend_winners(winners, out_dir),
        plot_backend_qps(rows, out_dir),
    ]
    print(f"tiered_best_csv={out_dir.parent / 'tiered_best_thread_topk.csv'}")
    print(f"backend_winners_csv={out_dir.parent / 'backend_winners.csv'}")
    for path in paths:
        print(f"figure={path}")

    counts = defaultdict(int)
    for row in winners:
        counts[row["winner_backend"]] += 1
    print("backend_winner_counts=" + ",".join(f"{k}:{counts[k]}" for k in sorted(counts)))


if __name__ == "__main__":
    main()
