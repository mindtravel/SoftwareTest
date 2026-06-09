#!/usr/bin/env python3
"""Run Rummy E2E baseline with InSituANN matrix."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HARDCODED_RUMMY_ROOT = Path("/home/diy/lzx/Rummy")
HARDCODED_RUMMY_BINARY = Path("/home/diy/lzx/Rummy/build_docker_official/eval/overall_billion")
HARDCODED_RUMMY_DATA_ROOT = Path("/home/diy/lzx/rummy_data")


@dataclass(frozen=True)
class MatrixCase:
    dataset: str
    scale: str
    batch_size: int
    topk: int
    nlist: int
    nprobes: tuple[int, ...]


DATASET_TO_RUMMY = {
    "SIFT": "sift",
    "DEEP": "deep",
    "TEXT": "text",
}

RUMMY_NCENTROIDS = {
    "SIFT": 256,
    "DEEP": 384,
    "TEXT": 192,
}

LAT_RE = re.compile(r"Ave Latency\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*ms")
ACC_RE = re.compile(r"Ave accuracy\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%")
RESULT_RE = re.compile(
    r"\[rummy_result\]\s+bs=(\d+)\s+nprobe=(\d+)\s+latency_ms=([0-9]+(?:\.[0-9]+)?)\s+recall=([0-9]+(?:\.[0-9]+)?)"
)


def parse_matrix(path: Path) -> list[MatrixCase]:
    cases: list[MatrixCase] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if "Rummy" not in row["systems"].split(";"):
                continue
            cases.append(
                MatrixCase(
                    dataset=row["dataset"],
                    scale=row["scale"],
                    batch_size=int(row["batch_size"]),
                    topk=int(row["topk"]),
                    nlist=int(row["nlist"]),
                    nprobes=tuple(int(x) for x in row["nprobe_list"].split(";") if x),
                )
            )
    return cases


def parse_metrics(stdout: str) -> tuple[float, float]:
    m_lat = LAT_RE.search(stdout)
    m_acc = ACC_RE.search(stdout)
    if m_lat is None or m_acc is None:
        raise RuntimeError("failed to parse latency/accuracy from Rummy output")
    latency_ms = float(m_lat.group(1))
    recall = float(m_acc.group(1)) / 100.0
    return latency_ms, recall


def parse_batch_metrics(stdout: str) -> dict[tuple[int, int], tuple[float, float]]:
    out: dict[tuple[int, int], tuple[float, float]] = {}
    for m in RESULT_RE.finditer(stdout):
        bs = int(m.group(1))
        nprobe = int(m.group(2))
        latency_ms = float(m.group(3))
        recall = float(m.group(4))
        out[(bs, nprobe)] = (latency_ms, recall)
    return out


def run_cmd(cmd: list[str], cwd: Path, env: dict[str, str] | None = None) -> tuple[int, str]:
    p = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return p.returncode, p.stdout


def resolve_rummy_binary_or_raise(requested: Path, rummy_root: Path) -> Path:
    """Resolve executable path for overall_billion across local/docker build layouts."""
    if requested.exists():
        return requested

    basename = requested.name
    candidates = [
        requested.parent / "eval" / basename,
        rummy_root / "build" / basename,
        rummy_root / "build" / "eval" / basename,
        rummy_root / "build_docker_official" / basename,
        rummy_root / "build_docker_official" / "eval" / basename,
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Rummy binary not found: {requested}")


def check_required_files(data_root: Path, datasets: list[str]) -> list[Path]:
    req_by_ds = {
        "SIFT": [
            "billion-data/data2/sift1B.fbin",
            "billion-data/data2/sift1Bgti.ivecs",
            "billion-data/data2/sift1Bgtd.fvecs",
            "workspace/data4/sift/sift10M/sift10M.fvecs",
            "workspace/data4/sift/sift10M/query.fvecs",
        ],
        "DEEP": [
            "billion-data/data1/deep1B.fbin",
            "billion-data/data1/deep1Bgti.ivecs",
            "billion-data/data1/deep1Bgtd.fvecs",
            "workspace/data4/deep/deep10M.fvecs",
            "workspace/data4/deep/query.fvecs",
        ],
        "TEXT": [
            "billion-data/data3/text1B.fbin",
            "billion-data/data3/text1Bgti.ivecs",
            "billion-data/data3/text1Bgtd.fvecs",
            "workspace/data4/text/text10M.fvecs",
            "workspace/data4/text/query.fvecs",
        ],
    }
    missing: list[Path] = []
    for ds in datasets:
        for rel in req_by_ds[ds]:
            p = data_root / rel
            if not p.exists():
                missing.append(p)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[3]
    parser.add_argument("--matrix", type=Path, default=repo_root / "bishe/01_experiments/configs/e2e_matrix.csv")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "bishe/01_experiments/raw_results/rummy/e2e",
    )
    parser.add_argument("--datasets", nargs="+", choices=["SIFT", "DEEP", "TEXT"], default=["SIFT", "DEEP", "TEXT"])
    parser.add_argument("--rummy-root", type=Path, default=HARDCODED_RUMMY_ROOT)
    parser.add_argument("--binary", type=Path, default=HARDCODED_RUMMY_BINARY)
    parser.add_argument("--rummy-data-root", type=Path, default=HARDCODED_RUMMY_DATA_ROOT)
    parser.add_argument(
        "--build-cmd",
        default="make -C /home/diy/lzx/Rummy/build -j overall_billion",
        help="compile command before running",
    )
    parser.add_argument(
        "--prepare-script",
        type=Path,
        default=repo_root / "bishe/01_experiments/scripts/prepare_rummy_data_format.py",
    )
    parser.add_argument("--prepare-data", action="store_true", help="prepare data in Rummy format before run")
    parser.add_argument("--prepare-scale", default="100M")
    parser.add_argument("--prepare-train-size", type=int, default=10_000_000)
    parser.add_argument("--prepare-query-size", type=int, default=10_000)
    parser.add_argument("--prepare-symlink-sift-gt", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-data-check", action="store_true")
    parser.add_argument(
        "--nprobe-mode",
        choices=["abs", "ratio"],
        default="abs",
        help="pass nprobe directly or as nprobe/ncentroids ratio",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    # 强制使用本机固定路径，避免外层脚本注入错误目录。
    args.rummy_root = HARDCODED_RUMMY_ROOT
    args.rummy_data_root = HARDCODED_RUMMY_DATA_ROOT

    args.binary = resolve_rummy_binary_or_raise(Path(args.binary), args.rummy_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.rummy_data_root = args.rummy_data_root.resolve()
    cases = parse_matrix(args.matrix)
    run_id = time.strftime("%Y%m%d_%H%M%S")

    if args.prepare_data:
        prepare_cmd = [
            "python",
            str(args.prepare_script),
            "--out-root",
            str(args.rummy_data_root),
            "--scale",
            args.prepare_scale,
            "--train-size",
            str(args.prepare_train_size),
            "--query-size",
            str(args.prepare_query_size),
        ]
        if args.prepare_symlink_sift_gt:
            prepare_cmd.append("--symlink-sift-gt")
        print(f"[rummy] preparing dataset format: {' '.join(prepare_cmd)}")
        code, out = run_cmd(prepare_cmd, cwd=repo_root)
        if code != 0:
            raise RuntimeError(f"Rummy data prepare failed\n{out}")
        print(out.rstrip())

    if not args.skip_data_check:
        missing = check_required_files(args.rummy_data_root, args.datasets)
        if missing:
            missing_text = "\n".join(str(p) for p in missing[:20])
            more = "" if len(missing) <= 20 else f"\n... and {len(missing) - 20} more"
            raise RuntimeError(
                "Rummy data files missing under --rummy-data-root.\n"
                f"root={args.rummy_data_root}\n"
                f"{missing_text}{more}\n"
                "Tip: run with --prepare-data, or point --rummy-data-root to prepared data."
            )

    if not args.skip_build:
        code, out = run_cmd(shlex.split(args.build_cmd), cwd=args.rummy_root)
        if code != 0:
            raise RuntimeError(f"Rummy build failed\n{out}")

    run_env = os.environ.copy()
    run_env["RUMMY_DATA_ROOT"] = str(args.rummy_data_root)
    print(f"[rummy] use RUMMY_DATA_ROOT={args.rummy_data_root}")

    rows: list[dict[str, object]] = []
    grouped: dict[tuple[str, str, int], list[MatrixCase]] = defaultdict(list)
    for case in cases:
        if case.dataset in args.datasets:
            grouped[(case.dataset, case.scale, case.topk)].append(case)

    for (dataset, scale, topk), group_cases in grouped.items():
        ds_cli = DATASET_TO_RUMMY[dataset]
        ncentroids = RUMMY_NCENTROIDS[dataset]

        bs_values = sorted({c.batch_size for c in group_cases})
        probe_values: set[int] = set()
        for case in group_cases:
            for nprobe in case.nprobes:
                if args.nprobe_mode == "abs" and nprobe > ncentroids:
                    print(
                        f"[rummy] skip dataset={case.dataset} bs={case.batch_size} nprobe={nprobe} > ncentroids={ncentroids}"
                    )
                    continue
                probe_values.add(nprobe)
        probe_values_sorted = sorted(probe_values)
        if not probe_values_sorted:
            continue

        if args.nprobe_mode != "abs":
            raise ValueError("batch mode currently only supports --nprobe-mode abs")

        bs_arg = ",".join(str(x) for x in bs_values)
        probe_arg = ",".join(str(x) for x in probe_values_sorted)
        cmd = [
            str(args.binary),
            ds_cli,
            bs_arg,
            str(topk),
            probe_arg,
        ]
        code, out = run_cmd(cmd, cwd=args.rummy_root, env=run_env)
        log_path = args.out_dir / f"{dataset}_{scale}_batch_{run_id}.log"
        log_path.write_text("$ " + " ".join(cmd) + "\n\n" + out)

        if code != 0:
            msg = f"[rummy] command failed ({code}): {' '.join(cmd)}"
            if args.continue_on_error:
                print(msg)
                continue
            raise RuntimeError(msg + "\n" + out)

        batch_metrics = parse_batch_metrics(out)
        if not batch_metrics:
            # backward compatibility if binary is old
            try:
                latency_ms, recall = parse_metrics(out)
            except RuntimeError:
                if args.continue_on_error:
                    print(f"[rummy] parse failed: {' '.join(cmd)}")
                    continue
                raise
            if len(bs_values) == 1 and len(probe_values_sorted) == 1:
                batch_metrics[(bs_values[0], probe_values_sorted[0])] = (latency_ms, recall)

        for case in group_cases:
            for nprobe in case.nprobes:
                key = (case.batch_size, nprobe)
                if key not in batch_metrics:
                    if args.continue_on_error:
                        print(
                            f"[rummy] result missing dataset={case.dataset} bs={case.batch_size} nprobe={nprobe}"
                        )
                        continue
                    raise RuntimeError(f"missing result for {case.dataset} bs={case.batch_size} nprobe={nprobe}")
                latency_ms, recall = batch_metrics[key]
                qps = case.batch_size * 1000.0 / latency_ms if latency_ms > 0 else 0.0
                row = {
                    "dataset": case.dataset,
                    "scale": case.scale,
                    "system": "Rummy",
                    "n_vectors": "",
                    "n_queries": 10000,
                    "dim": "",
                    "nlist": case.nlist,
                    "nprobe": nprobe,
                    "batch_size": case.batch_size,
                    "topk": case.topk,
                    "search_seconds": latency_ms / 1000.0 * (10000.0 / case.batch_size),
                    "qps": qps,
                    "recall_at_k": recall,
                    "source_log": str(log_path),
                }
                rows.append(row)
                print(
                    f"[rummy] dataset={case.dataset} bs={case.batch_size} nprobe={nprobe} "
                    f"lat={latency_ms:.3f}ms qps={qps:.1f} recall={recall:.5f}"
                )

    csv_path = args.out_dir / f"rummy_e2e_{run_id}.csv"
    latest_path = args.out_dir / "rummy_e2e_latest.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with latest_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"[rummy] rows={len(rows)} csv={csv_path}")


if __name__ == "__main__":
    main()

