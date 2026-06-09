#!/usr/bin/env python3
import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_THREADS = [1, 2, 4, 8, 16, 32, 64]


def default_ld_library_path():
    candidates = []
    for env_name in ("INSITUANN_CONDA_PREFIX", "CONDA_PREFIX"):
        prefix = os.environ.get(env_name)
        if prefix:
            candidates.append(Path(prefix) / "lib")
    candidates.append(Path("/home/lzx/workspace/conda-envs/insituann/lib"))
    for lib_dir in candidates:
        if (lib_dir / "libcuvs.so").exists():
            return str(lib_dir)
    return str(candidates[0]) if candidates and candidates[0].exists() else ""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build and run tiered/tiered_fusion recall experiments.")
    parser.add_argument(
        "--build-dir",
        default="build",
        help="CMake build directory")
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=DEFAULT_THREADS,
        help="thread_topk values to run")
    parser.add_argument(
        "--ld-library-path",
        default=default_ld_library_path(),
        help="Extra LD_LIBRARY_PATH prefix for libcuvs.so")
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Run existing binary without rebuilding")
    parser.add_argument(
        "--backend-mode",
        choices=["tiered", "all"],
        default="tiered",
        help="Backends to run; default only checks tiered CPU/GPU agreement")
    parser.add_argument(
        "--scale",
        choices=["basic", "expanded", "prob_k20"],
        default="expanded",
        help="Case scale to run")
    parser.add_argument(
        "--fault-mode",
        choices=["none", "suite"],
        default="none",
        help="Fault injection variants to run")
    parser.add_argument(
        "--trials",
        type=int,
        default=1,
        help="Number of random trials to run inside one test_tiered_recall process")
    parser.add_argument(
        "--seed",
        type=int,
        default=0x715517,
        help="Base seed for random trial generation")
    return parser.parse_args()


def run(cmd, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def run_experiment(cmd, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    result = subprocess.run(cmd, check=False, env=env)
    if result.returncode not in (0, 1):
        raise subprocess.CalledProcessError(result.returncode, cmd)
    if result.returncode == 1:
        print("  note: experiment returned 1 because at least one case did not pass policy/source checks")


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    print()
    print("summary:")
    print("thread_topk,backend,cases,min_recall,total_missing,source_mismatch,policy_mismatch,pass_cases")
    groups = {}
    for row in rows:
        key = (row["thread_topk"], row["backend"])
        groups.setdefault(key, []).append(row)
    for key in sorted(groups, key=lambda x: (int(x[0]), x[1])):
        group = groups[key]
        min_recall = min(float(r["recall_at_k"]) for r in group)
        total_missing = sum(int(r["missing_count"]) for r in group)
        source_mismatch = sum(int(r["source_mismatch"]) for r in group)
        policy_mismatch = sum(int(r.get("policy_mismatch_count", 0)) for r in group)
        pass_cases = sum(int(r["pass"]) for r in group)
        print(
            f"{key[0]},{key[1]},{len(group)},{min_recall:.6f},"
            f"{total_missing},{source_mismatch},{policy_mismatch},{pass_cases}"
        )

    print()
    print("nonzero_missing_or_mismatch:")
    for row in rows:
        missing = int(row["missing_count"])
        source_mismatch = int(row["source_mismatch"])
        policy_mismatch = int(row.get("policy_mismatch_count", 0))
        if missing or source_mismatch or policy_mismatch:
            print(
                f"thread_topk={row['thread_topk']} backend={row['backend']} "
                f"distribution={row['distribution']} recall={row['recall_at_k']} "
                f"missing={missing} source_mismatch={source_mismatch} "
                f"policy_mismatch={policy_mismatch} pass={row['pass']}"
            )


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    build_dir = root / args.build_dir
    binary = build_dir / "tests/benchmark/select_k/test_tiered_recall"
    result_dir = root / "tests/results/tiered_recall"
    latest_csv = result_dir / "recall.csv"
    fault_suffix = "" if args.fault_mode == "none" else f"_{args.fault_mode}"
    combined_csv = result_dir / f"recall_{args.backend_mode}_{args.scale}{fault_suffix}_all_thread_topk.csv"

    if not args.skip_build:
        run(["cmake", "--build", str(build_dir), "--target", "test_tiered_recall", "-j", "4"])

    if not binary.exists():
        raise SystemExit(f"binary not found: {binary}")

    env = os.environ.copy()
    if args.ld_library_path:
        old = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + old if old else "")

    all_rows = []
    fieldnames = None
    for thread_topk in args.threads:
        run_experiment([
            str(binary),
            str(thread_topk),
            args.backend_mode,
            args.scale,
            args.fault_mode,
            str(args.trials),
            str(args.seed),
        ], env=env)
        if not latest_csv.exists():
            raise SystemExit(f"expected CSV not found: {latest_csv}")
        archived = result_dir / f"recall_{args.backend_mode}_{args.scale}{fault_suffix}_thread_topk_{thread_topk}.csv"
        shutil.copyfile(latest_csv, archived)
        rows = read_rows(archived)
        if fieldnames is None:
            fieldnames = list(rows[0].keys()) if rows else []
        all_rows.extend(rows)

    if fieldnames:
        write_rows(combined_csv, fieldnames, all_rows)
    summarize(all_rows)
    print()
    print(f"combined_csv={combined_csv}")


if __name__ == "__main__":
    main()
