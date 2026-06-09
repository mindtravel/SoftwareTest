#!/usr/bin/env python3
"""Demonstrate a reducer bug that can pass Faiss-style tie-aware checks.

This is an explanatory standalone program, not part of the production test suite.
It intentionally implements a buggy top-k reducer variant and compares two
validators:

1. Faiss-style evaluator: distance sequence + tie-group id set, skipping the
   last tie group.
2. Source-consistency checker: every output idx must be valid and its dist must match the source distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TopKResult:
    idx: list[int]
    dist: list[float]


def reference_reduce(dist: list[float], k: int) -> TopKResult:
    pairs = sorted((d, i) for i, d in enumerate(dist))[:k]
    return TopKResult(idx=[i for _, i in pairs], dist=[d for d, _ in pairs])


def buggy_last_tie_reduce(dist: list[float], k: int, block_size: int = 3) -> TopKResult:
    """A reducer variant with a deliberate key/value channel bug.

    This is not a post-hoc result overwrite. It simulates a two-stage reducer:

    1. Each block emits local sorted candidates.
    2. The global reducer merges local candidates by distance.

    The bug is in the global merge writeback. At the cutoff rank, when the
    selected distance has a tie alternative from another block, the reducer
    keeps the selected key/dist but takes the value/id from the next global
    candidate. This mimics a real GPU bug class where key and value lanes are
    permuted independently during a boundary/tie merge.
    """
    local_runs: list[list[tuple[float, int]]] = []
    for begin in range(0, len(dist), block_size):
        block = [(d, i) for i, d in enumerate(dist[begin:begin + block_size], start=begin)]
        local_runs.append(sorted(block)[:k])

    merged = sorted(item for run in local_runs for item in run)
    selected = merged[:k]
    out_dist = [d for d, _ in selected]
    out_idx = [i for _, i in selected]

    cutoff_dist = out_dist[-1]
    replacement_idx = None
    for d, i in merged[k:]:
        if math.isclose(d, cutoff_dist, rel_tol=1e-5, abs_tol=1e-6):
            continue
        replacement_idx = i
        break
    if replacement_idx is None:
        raise RuntimeError('demo input must contain a post-cutoff candidate with a different distance')

    # Boundary writeback bug: key/dist lane is selected[k-1], value/id lane is
    # taken from another candidate. The reducer produces the output directly in
    # this inconsistent state; no final-result patching is performed.
    out_idx[-1] = replacement_idx
    return TopKResult(idx=out_idx, dist=out_dist)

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
    for rank, (a, b) in enumerate(zip(ref.dist, got.dist)):
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=0.0):
            print(f'faiss_check distance mismatch rank={rank} ref={a} got={b}')
            return False

    if ref.idx == got.idx:
        return True

    radius = rtol * max(ref.dist)
    ref_group, _got_group = cluster_tables_with_tolerance(ref.dist, got.dist, radius)
    last_group = ref_group[-1]
    for group in sorted(set(ref_group)):
        if group == last_group:
            continue
        ref_set = {idx for idx, g in zip(ref.idx, ref_group) if g == group}
        got_set = {idx for idx, g in zip(got.idx, ref_group) if g == group}
        if ref_set != got_set:
            print(f'faiss_check tie set mismatch group={group} ref={ref_set} got={got_set}')
            return False
    return True


def source_consistency_check(source_dist: list[float], got: TopKResult, rtol: float = 1e-5, atol: float = 1e-6) -> bool:
    seen = set()
    for rank, (idx, d) in enumerate(zip(got.idx, got.dist)):
        if idx < 0 or idx >= len(source_dist):
            print(f'source_check invalid idx rank={rank} idx={idx}')
            return False
        if idx in seen:
            print(f'source_check duplicate idx rank={rank} idx={idx}')
            return False
        seen.add(idx)
        actual = source_dist[idx]
        if not math.isclose(actual, d, rel_tol=rtol, abs_tol=atol):
            print(f'source_check mismatch rank={rank} idx={idx} got_dist={d} actual_dist={actual}')
            return False
    return True


def main() -> int:
    # The kth distance is 4.0. There are valid cutoff-tie ids 3 and 4, but the
    # buggy reducer emits id 5 while preserving distance 4.0.
    source_dist = [1.0, 2.0, 3.0, 4.0, 4.0, 5.0]
    k = 4
    ref = reference_reduce(source_dist, k)
    got = buggy_last_tie_reduce(source_dist, k)

    faiss_ok = faiss_style_check(ref, got)
    source_ok = source_consistency_check(source_dist, got)

    print(f'source_dist={source_dist}')
    print(f'reference idx={ref.idx} dist={ref.dist}')
    print(f'buggy     idx={got.idx} dist={got.dist}')
    print(f'faiss_style_check={"PASS" if faiss_ok else "FAIL"}')
    print(f'source_consistency_check={"PASS" if source_ok else "FAIL"}')
    print(f'bug_fools_faiss={faiss_ok and not source_ok}')

    return 0 if faiss_ok and not source_ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
