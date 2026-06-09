#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


@dataclass(frozen=True)
class TopKResult:
    idx: list[int]
    dist: list[float]


@dataclass(frozen=True)
class ExperimentCase:
    name: str
    label: str
    category: str
    source_dist: list[float]
    reference: TopKResult
    candidate: TopKResult
    expected_valid: bool


def cluster_tables_with_tolerance(tab1: list[float], tab2: list[float], threshold: float):
    merged = sorted(tab1 + tab2)
    unique_vals: list[float] = []
    prev = None
    for x in merged:
        if prev is None or x - prev > threshold:
            unique_vals.append(x)
        prev = x

    def search_right(vals: list[float], x: float) -> int:
        lo, hi = 0, len(vals)
        while lo < hi:
            mid = (lo + hi) // 2
            if vals[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return (
        [search_right(unique_vals, x) - 1 for x in tab1],
        [search_right(unique_vals, x) - 1 for x in tab2],
    )


def faiss_style_check(ref: TopKResult, got: TopKResult, rtol: float = 1e-5) -> bool:
    for a, b in zip(ref.dist, got.dist):
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=0.0):
            return False

    if ref.idx == got.idx:
        return True

    radius = rtol * max(ref.dist) if ref.dist else rtol
    ref_group, _ = cluster_tables_with_tolerance(ref.dist, got.dist, radius)
    last_group = ref_group[-1]
    for group in sorted(set(ref_group)):
        if group == last_group:
            continue
        ref_set = {idx for idx, g in zip(ref.idx, ref_group) if g == group}
        got_set = {idx for idx, g in zip(got.idx, ref_group) if g == group}
        if ref_set != got_set:
            return False
    return True


def cuvs_style_check(ref: TopKResult, got: TopKResult, rtol: float = 1e-5, atol: float = 1e-6) -> bool:
    same_ids = ref.idx == got.idx
    same_dist = all(
        math.isclose(a, b, rel_tol=rtol, abs_tol=atol)
        for a, b in zip(ref.dist, got.dist)
    )
    return same_ids or same_dist


def source_consistency_check(source_dist: list[float], got: TopKResult, rtol: float = 1e-5, atol: float = 1e-6) -> bool:
    seen: set[int] = set()
    for idx, d in zip(got.idx, got.dist):
        if idx < 0 or idx >= len(source_dist):
            return False
        if idx in seen:
            return False
        seen.add(idx)
        actual = source_dist[idx]
        if not math.isclose(actual, d, rel_tol=rtol, abs_tol=atol):
            return False
    return True


def make_cases() -> list[ExperimentCase]:
    return [
        ExperimentCase(
            name="exact_match",
            label="Valid: exact match",
            category="valid",
            source_dist=[1.0, 2.0, 3.0, 4.0, 5.0],
            reference=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 2.0, 3.0, 4.0]),
            candidate=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 2.0, 3.0, 4.0]),
            expected_valid=True,
        ),
        ExperimentCase(
            name="cutoff_tie_alternative",
            label="Valid: cutoff tie",
            category="valid",
            source_dist=[1.0, 2.0, 3.0, 4.0, 4.0],
            reference=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 2.0, 3.0, 4.0]),
            candidate=TopKResult(idx=[0, 1, 2, 4], dist=[1.0, 2.0, 3.0, 4.0]),
            expected_valid=True,
        ),
        ExperimentCase(
            name="tie_permutation",
            label="Valid: tie reorder",
            category="valid",
            source_dist=[1.0, 1.0, 2.0, 3.0, 6.0],
            reference=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 1.0, 2.0, 3.0]),
            candidate=TopKResult(idx=[1, 0, 2, 3], dist=[1.0, 1.0, 2.0, 3.0]),
            expected_valid=True,
        ),
        ExperimentCase(
            name="kv_mismatch_same_distance",
            label="Bug: idx/dist mismatch",
            category="invalid",
            source_dist=[1.0, 2.0, 3.0, 4.0, 4.0, 5.0],
            reference=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 2.0, 3.0, 4.0]),
            candidate=TopKResult(idx=[0, 1, 2, 5], dist=[1.0, 2.0, 3.0, 4.0]),
            expected_valid=False,
        ),
        ExperimentCase(
            name="duplicate_idx",
            label="Bug: duplicate idx",
            category="invalid",
            source_dist=[1.0, 2.0, 3.0, 4.0, 5.0],
            reference=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 2.0, 3.0, 4.0]),
            candidate=TopKResult(idx=[0, 1, 1, 3], dist=[1.0, 2.0, 2.0, 4.0]),
            expected_valid=False,
        ),
        ExperimentCase(
            name="wrong_id_near_distance",
            label="Bug: distance-only false pass",
            category="invalid",
            source_dist=[1.0, 2.0, 3.0, 4.0, 4.01],
            reference=TopKResult(idx=[0, 1, 2, 3], dist=[1.0, 2.0, 3.0, 4.0]),
            candidate=TopKResult(idx=[0, 1, 2, 4], dist=[1.0, 2.0, 3.0, 4.0]),
            expected_valid=False,
        ),
    ]


def evaluate_cases(cases: list[ExperimentCase]):
    rows = []
    for case in cases:
        faiss_ok = faiss_style_check(case.reference, case.candidate)
        cuvs_ok = cuvs_style_check(case.reference, case.candidate)
        source_ok = source_consistency_check(case.source_dist, case.candidate)
        rows.append(
            {
                "case": case.name,
                "label": case.label,
                "category": case.category,
                "expected_valid": int(case.expected_valid),
                "faiss_style_pass": int(faiss_ok),
                "cuvs_style_pass": int(cuvs_ok),
                "source_consistency_pass": int(source_ok),
                "faiss_detected": int(faiss_ok != case.expected_valid),
                "cuvs_detected": int(cuvs_ok != case.expected_valid),
                "source_detected": int(source_ok != case.expected_valid),
            }
        )
    return rows


def write_csv(rows: list[dict[str, int | str]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "case",
                "label",
                "category",
                "expected_valid",
                "faiss_style_pass",
                "cuvs_style_pass",
                "source_consistency_pass",
                "faiss_detected",
                "cuvs_detected",
                "source_detected",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_results(rows: list[dict[str, int | str]], out_png: Path) -> None:
    valid_rows = [r for r in rows if r["category"] == "valid"]
    invalid_rows = [r for r in rows if r["category"] == "invalid"]
    cmap = LinearSegmentedColormap.from_list("soft_green", ["#f3f7f4", "#8fc9a4"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    panels = [
        ("Valid outputs should pass", valid_rows),
        ("Injected bugs should be detected", invalid_rows),
    ]
    checker_keys = [
        ("faiss_style_pass", "Faiss-style"),
        ("cuvs_style_pass", "cuVS-style"),
        ("source_consistency_pass", "Source-consistency"),
    ]

    for ax, (title, panel_rows) in zip(axes, panels):
        matrix = np.array(
            [[int(row[key]) for row in panel_rows] for key, _ in checker_keys],
            dtype=float,
        )
        expected = 1.0 if panel_rows and panel_rows[0]["category"] == "valid" else 0.0
        display = matrix if expected == 1.0 else 1.0 - matrix
        image = ax.imshow(display, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_title(title, fontsize=12)
        ax.set_xticks(range(len(panel_rows)))
        ax.set_xticklabels([str(row["label"]) for row in panel_rows], rotation=25, ha="right")
        ax.set_yticks(range(len(checker_keys)))
        ax.set_yticklabels([label for _, label in checker_keys])
        for i in range(display.shape[0]):
            for j in range(display.shape[1]):
                if expected == 1.0:
                    text = "PASS" if matrix[i, j] == 1.0 else "FAIL"
                else:
                    text = "DETECT" if matrix[i, j] == 0.0 else "MISS"
                ax.text(j, i, text, ha="center", va="center", color="black", fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(panel_rows), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(checker_keys), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", bottom=False, left=False)

    fig.suptitle("Deterministic Top-K Oracle Comparison", fontsize=14)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(rows: list[dict[str, int | str]], out_txt: Path) -> None:
    total_valid = sum(1 for r in rows if r["category"] == "valid")
    total_invalid = sum(1 for r in rows if r["category"] == "invalid")

    def count_valid_pass(key: str) -> int:
        return sum(int(r[key]) for r in rows if r["category"] == "valid")

    def count_invalid_detect(key: str) -> int:
        return sum(1 - int(r[key]) for r in rows if r["category"] == "invalid")

    lines = [
        f"valid_cases={total_valid}",
        f"invalid_cases={total_invalid}",
        f"faiss_valid_pass={count_valid_pass('faiss_style_pass')}/{total_valid}",
        f"cuvs_valid_pass={count_valid_pass('cuvs_style_pass')}/{total_valid}",
        f"source_valid_pass={count_valid_pass('source_consistency_pass')}/{total_valid}",
        f"faiss_invalid_detect={count_invalid_detect('faiss_style_pass')}/{total_invalid}",
        f"cuvs_invalid_detect={count_invalid_detect('cuvs_style_pass')}/{total_invalid}",
        f"source_invalid_detect={count_invalid_detect('source_consistency_pass')}/{total_invalid}",
    ]
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    out_dir = root / "results" / "deterministic_oracle"
    rows = evaluate_cases(make_cases())
    write_csv(rows, out_dir / "deterministic_oracle_cases.csv")
    plot_results(rows, out_dir / "figures" / "deterministic_oracle_matrix.png")
    write_summary(rows, out_dir / "summary.txt")
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
