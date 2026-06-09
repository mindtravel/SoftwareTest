#!/usr/bin/env python3
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


K = 20
WARPS = 4
ORDER = [
    "none",
    "reverse_order",
    "permute_ties",
    "replace_equal_distance",
    "swap_idx_dist_pair",
    "drop_best",
    "perturb_distance",
    "replace_with_loser",
]
LABELS = {
    "none": "none",
    "reverse_order": "reverse",
    "permute_ties": "tie permute",
    "replace_equal_distance": "equal dist",
    "swap_idx_dist_pair": "swap id/dist",
    "drop_best": "drop best",
    "perturb_distance": "bad dist",
    "replace_with_loser": "replace",
}


def theoretical_recall(thread_topk):
    values = defaultdict(float)

    def rec(remaining, group, denom, kept):
        if group == WARPS - 1:
            x = remaining
            prob = math.factorial(K) / denom / math.factorial(x) * (1.0 / WARPS) ** K
            values[(kept + min(x, thread_topk)) / K] += prob
            return
        for x in range(remaining + 1):
            rec(remaining - x, group + 1, denom * math.factorial(x), kept + min(x, thread_topk))

    rec(K, 0, 1, 0)
    return sum(recall * prob for recall, prob in values.items()), values[1.0]


def parse_args():
    p = argparse.ArgumentParser(description="Plot prob_k20 recall by fault variant for multiple thread_topk values.")
    p.add_argument("--csv", default="tests/results/tiered_recall/recall_tiered_prob_k20_suite_all_thread_topk.csv")
    p.add_argument("--out", default="tests/results/tiered_recall/figures/prob_k20_recall_by_variant.png")
    p.add_argument("--distribution", default="uniform_random")
    p.add_argument("--trials", type=int, default=10, help="Use trials [0, trials) for plotting")
    p.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="thread_topk values to show")
    return p.parse_args()


def read_rows(path, distribution, trials, threads):
    rows = []
    thread_set = set(threads)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["distribution"] != distribution:
                continue
            if int(row["global_k"]) != K or int(row["thread_topk"]) not in thread_set:
                continue
            if row["backend"] != "tiered":
                continue
            trial = int(row.get("trial", 0))
            if trial >= trials:
                continue
            parsed = dict(row)
            parsed["rows"] = int(row["rows"])
            parsed["sources"] = int(row["sources"])
            parsed["local_k"] = int(row["local_k"])
            parsed["global_k"] = int(row["global_k"])
            parsed["thread_topk"] = int(row["thread_topk"])
            parsed["trial"] = trial
            parsed["recall_at_k"] = float(row["recall_at_k"])
            rows.append(parsed)
    return rows


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    rows = read_rows(root / args.csv, args.distribution, args.trials, args.threads)
    if not rows:
        raise SystemExit("no matching rows")

    thread_groups = defaultdict(list)
    for row in rows:
        thread_groups[row["thread_topk"]].append(row)
    threads = [t for t in args.threads if t in thread_groups]
    if not threads:
        raise SystemExit("no requested thread_topk values found in csv")

    ncols = 1 if len(threads) == 1 else 2
    nrows = (len(threads) + ncols - 1) // ncols
    width = 7.6 if ncols == 1 else 11.2
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 3.2 * nrows), sharey=False)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    global_min = min(r["recall_at_k"] for r in rows)
    global_max = max(r["recall_at_k"] for r in rows)
    y_low = max(0.0, global_min - 0.02)
    y_high = min(1.005, global_max + 0.01)

    theory_lines = []
    for ax, thread_topk in zip(axes, threads):
        group = thread_groups[thread_topk]
        variant_groups = defaultdict(list)
        for row in group:
            variant_groups[row["variant"]].append(row["recall_at_k"])
        variants = [v for v in ORDER if v in variant_groups]
        means = [sum(variant_groups[v]) / len(variant_groups[v]) for v in variants]
        mins = [min(variant_groups[v]) for v in variants]
        maxs = [max(variant_groups[v]) for v in variants]
        yerr = [[m - lo for m, lo in zip(means, mins)], [hi - m for m, hi in zip(means, maxs)]]
        colors = ["#6f9d55" if v in {"none", "reverse_order", "permute_ties", "replace_equal_distance"} else "#2f6f9f" for v in variants]

        x = range(len(variants))
        ax.bar(x, means, yerr=yerr, capsize=3, color=colors, edgecolor="#333333", linewidth=0.5)
        theory, exact_prob = theoretical_recall(thread_topk)
        ax.axhline(theory, color="#b24a3b", linestyle="--", linewidth=1.6)
        theory_lines.append((thread_topk, theory, exact_prob))
        ax.set_ylim(y_low, y_high)
        ax.set_xticks(list(x))
        ax.set_xticklabels([LABELS[v] for v in variants], rotation=20, ha="right", fontsize=8)
        ax.set_title(f"thread_topk={thread_topk}", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        for i, val in enumerate(means):
            text_y = max(y_low + 0.004, val - 0.015)
            ax.text(i, text_y, f"{val:.3f}", ha="center", va="bottom", fontsize=7, color="white")

    for ax in axes[len(threads):]:
        ax.axis("off")

    axes[0].set_ylabel("recall@20")
    if len(axes) > 2:
        axes[2].set_ylabel("recall@20")
    handles = [
        plt.Line2D([0], [0], color="#b24a3b", linestyle="--", linewidth=1.6, label="theory E[recall]"),
        plt.Rectangle((0, 0), 1, 1, color="#6f9d55", label="legal"),
        plt.Rectangle((0, 0), 1, 1, color="#2f6f9f", label="fault injected"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Probabilistic tiered recall by thread_topk", fontsize=15, y=0.975)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"figure={out}")
    for thread_topk, theory, exact_prob in theory_lines:
        print(
            f"thread_topk={thread_topk} "
            f"theory_expected_recall={theory:.8f} "
            f"theory_exact_probability={exact_prob:.8f}"
        )
    print(f"trials_used={args.trials}")


if __name__ == "__main__":
    main()
