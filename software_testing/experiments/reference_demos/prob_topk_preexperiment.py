#!/usr/bin/env python3
"""Pre-experiment for hierarchical probabilistic Top-K reduction.

This script is intentionally small and CPU-only. It simulates a
thread -> block -> global candidate-retention pipeline and records where
true Top-K candidates are lost.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

import numpy as np


@dataclass(frozen=True)
class Config:
    batch: int
    n: int
    k: int
    blocks: int
    threads_per_block: int
    thread_keep: int
    block_keep: int
    global_keep: int


def top_indices(scores: np.ndarray, keep: int) -> np.ndarray:
    if keep <= 0:
        return np.empty(0, dtype=np.int64)
    keep = min(keep, scores.size)
    part = np.argpartition(-scores, keep - 1)[:keep]
    return part[np.argsort(-scores[part], kind="stable")]


def true_topk(scores: np.ndarray, k: int) -> list[set[int]]:
    return [set(map(int, top_indices(row, k))) for row in scores]


def make_scores(distribution: str, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    scores = rng.random((cfg.batch, cfg.n), dtype=np.float64)

    if distribution == "uniform_random":
        return scores

    if distribution == "near_boundary_gap":
        scores = rng.normal(loc=0.0, scale=1e-4, size=(cfg.batch, cfg.n))
        scores += 1.0
        winners = np.arange(cfg.k)
        for row in range(cfg.batch):
            scores[row, winners] = 1.0 + np.linspace(2e-4, 1e-4, cfg.k)
        return scores

    block_size = cfg.n // cfg.blocks
    if block_size <= 0:
        raise ValueError("n must be at least blocks")

    if distribution == "concentrated_winners":
        # Put all true winners into one thread lane. If thread_keep < k,
        # this layer must lose candidates.
        lane = np.arange(0, block_size, cfg.threads_per_block)[: cfg.k]
        if lane.size < cfg.k:
            raise ValueError("not enough elements in one thread lane; reduce k or threads")
        for row in range(cfg.batch):
            scores[row, :] *= 0.1
            scores[row, lane] = 10.0 - np.arange(cfg.k)
        return scores

    if distribution == "block_hotspot":
        # Put all true winners into one block but spread them across lanes.
        # If block_keep < k, the block layer must lose candidates.
        hotspot = np.arange(cfg.k)
        if hotspot[-1] >= block_size:
            raise ValueError("block_size must be at least k for block_hotspot")
        for row in range(cfg.batch):
            scores[row, :] *= 0.1
            scores[row, hotspot] = 10.0 - np.arange(cfg.k)
        return scores

    if distribution == "duplicates_and_ties":
        scores[:] = rng.integers(0, 16, size=(cfg.batch, cfg.n))
        return scores

    if distribution == "zipf_scores":
        ranks = np.arange(1, cfg.n + 1, dtype=np.float64)
        base = 1.0 / np.power(ranks, 1.1)
        base /= base.max()
        for row in range(cfg.batch):
            perm = rng.permutation(cfg.n)
            noise = rng.normal(loc=0.0, scale=1e-4, size=cfg.n)
            scores[row, perm] = base + noise
        return scores

    if distribution == "clustered_by_block":
        # Blocks have different score means. This simulates coarse clusters whose
        # candidates are not equally likely to contain global winners.
        block_means = np.linspace(1.0, 0.2, cfg.blocks)
        for block in range(cfg.blocks):
            block_start = block * block_size
            block_end = cfg.n if block == cfg.blocks - 1 else (block + 1) * block_size
            scores[:, block_start:block_end] = rng.normal(
                loc=block_means[block],
                scale=0.05,
                size=(cfg.batch, block_end - block_start),
            )
        return scores

    if distribution == "adversarial_keep_plus_one":
        # Put one true winner just beyond the local keep boundary in every layer.
        # This highlights off-by-one-style truncation risks.
        scores *= 0.01
        lane = np.arange(0, block_size, cfg.threads_per_block)
        target_count = min(cfg.thread_keep + 1, lane.size)
        target = lane[:target_count]
        for row in range(cfg.batch):
            scores[row, target] = 10.0 - np.arange(target.size)
            extra = np.arange(1, cfg.k)
            scores[row, block_size + extra] = 9.0 - np.arange(extra.size) * 0.01
        return scores

    raise ValueError(f"unknown distribution: {distribution}")


def simulate_row(row: np.ndarray, cfg: Config) -> tuple[set[int], set[int], set[int], set[int]]:
    block_size = cfg.n // cfg.blocks
    thread_candidates: list[int] = []
    block_candidates: list[int] = []

    for block in range(cfg.blocks):
        block_start = block * block_size
        block_end = cfg.n if block == cfg.blocks - 1 else (block + 1) * block_size
        local_thread_candidates: list[int] = []

        for thread in range(cfg.threads_per_block):
            idx = np.arange(block_start + thread, block_end, cfg.threads_per_block)
            if idx.size == 0:
                continue
            local = idx[top_indices(row[idx], cfg.thread_keep)]
            local_thread_candidates.extend(map(int, local))

        thread_candidates.extend(local_thread_candidates)
        local_arr = np.array(local_thread_candidates, dtype=np.int64)
        kept = local_arr[top_indices(row[local_arr], cfg.block_keep)] if local_arr.size else local_arr
        block_candidates.extend(map(int, kept))

    block_arr = np.array(block_candidates, dtype=np.int64)
    global_candidates = (
        block_arr[top_indices(row[block_arr], cfg.global_keep)] if block_arr.size else block_arr
    )
    final = global_candidates[top_indices(row[global_candidates], cfg.k)] if global_candidates.size else global_candidates

    return (
        set(thread_candidates),
        set(block_candidates),
        set(map(int, global_candidates)),
        set(map(int, final)),
    )


def evaluate(distribution: str, cfg: Config, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    scores = make_scores(distribution, cfg, rng)
    exact = true_topk(scores, cfg.k)

    thread_hits = 0
    block_hits = 0
    global_hits = 0
    final_hits = 0
    total = cfg.batch * cfg.k

    for row_id in range(cfg.batch):
        thread_set, block_set, global_set, final_set = simulate_row(scores[row_id], cfg)
        truth = exact[row_id]
        thread_hits += len(truth & thread_set)
        block_hits += len(truth & block_set)
        global_hits += len(truth & global_set)
        final_hits += len(truth & final_set)

    return {
        "distribution": distribution,
        "seed": seed,
        "batch": cfg.batch,
        "n": cfg.n,
        "k": cfg.k,
        "blocks": cfg.blocks,
        "threads_per_block": cfg.threads_per_block,
        "thread_keep": cfg.thread_keep,
        "block_keep": cfg.block_keep,
        "global_keep": cfg.global_keep,
        "thread_survival": thread_hits / total,
        "block_survival": block_hits / total,
        "global_survival": global_hits / total,
        "recall_at_k": final_hits / total,
        "missing_at_k": total - final_hits,
    }


def parse_csv_ints(value: str) -> list[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def write_summary(rows: list[dict[str, object]], out: Path) -> None:
    keys = [
        "distribution",
        "batch",
        "n",
        "k",
        "blocks",
        "threads_per_block",
        "thread_keep",
        "block_keep",
        "global_keep",
    ]
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)

    summary_rows: list[dict[str, object]] = []
    for group_key, group_rows in groups.items():
        item = dict(zip(keys, group_key))
        for metric in ["thread_survival", "block_survival", "global_survival", "recall_at_k"]:
            values = [float(row[metric]) for row in group_rows]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_std"] = pstdev(values)
            item[f"{metric}_min"] = min(values)
        item["seeds"] = len(group_rows)
        summary_rows.append(item)

    summary_rows.sort(
        key=lambda row: (
            str(row["distribution"]),
            int(row["n"]),
            int(row["k"]),
            int(row["thread_keep"]),
            int(row["block_keep"]),
            int(row["global_keep"]),
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("software_testing/results/prob_topk_preexperiment.csv"))
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("software_testing/results/prob_topk_preexperiment_summary.csv"),
    )
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--threads-per-block", type=int, default=16)
    parser.add_argument("--thread-keeps", default="1,2,4,8")
    parser.add_argument("--block-keeps", default="2,4,8,16")
    parser.add_argument("--global-keeps", default="8,16")
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument(
        "--distributions",
        default=(
            "uniform_random,zipf_scores,clustered_by_block,concentrated_winners,"
            "block_hotspot,adversarial_keep_plus_one,near_boundary_gap,duplicates_and_ties"
        ),
    )
    args = parser.parse_args()

    if args.n % args.blocks != 0:
        raise ValueError("this pre-experiment expects n to be divisible by blocks")

    rows: list[dict[str, object]] = []
    for distribution in [x.strip() for x in args.distributions.split(",") if x.strip()]:
        for seed in parse_csv_ints(args.seeds):
            for thread_keep in parse_csv_ints(args.thread_keeps):
                for block_keep in parse_csv_ints(args.block_keeps):
                    for global_keep in parse_csv_ints(args.global_keeps):
                        cfg = Config(
                            batch=args.batch,
                            n=args.n,
                            k=args.k,
                            blocks=args.blocks,
                            threads_per_block=args.threads_per_block,
                            thread_keep=thread_keep,
                            block_keep=block_keep,
                            global_keep=global_keep,
                        )
                        rows.append(evaluate(distribution, cfg, seed))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_summary(rows, args.summary_out)

    print(f"wrote {len(rows)} rows to {args.out}")
    print(f"wrote summary to {args.summary_out}")
    print("worst recall by distribution:")
    for distribution in sorted({str(row["distribution"]) for row in rows}):
        subset = [row for row in rows if row["distribution"] == distribution]
        worst = min(subset, key=lambda row: float(row["recall_at_k"]))
        print(
            f"{distribution}: recall={float(worst['recall_at_k']):.3f}, "
            f"thread_survival={float(worst['thread_survival']):.3f}, "
            f"block_survival={float(worst['block_survival']):.3f}, "
            f"tk={worst['thread_keep']}, bk={worst['block_keep']}, gk={worst['global_keep']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
