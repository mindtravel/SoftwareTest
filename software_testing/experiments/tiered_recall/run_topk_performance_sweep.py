#!/usr/bin/env python3
import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path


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


def parse_int_list(value):
    if isinstance(value, list):
        return value
    return [int(x) for x in value.replace(",", " ").split() if x]


def parse_int_map(value):
    mapping = {}
    if not value:
        return mapping
    for item in value.replace(",", " ").split():
        key, sep, val = item.partition(":")
        if not sep:
            raise ValueError(f"bad map entry: {item}")
        mapping[int(key)] = int(val)
    return mapping


def parse_args():
    p = argparse.ArgumentParser(
        description="Run candidate Top-K performance sweeps for warpsort/tiered/cub_block.")
    p.add_argument("--build-dir", default="build")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--ld-library-path", default=default_ld_library_path())
    p.add_argument("--distribution", default="uniform_random")
    p.add_argument("--rows", default="64,256,1024")
    p.add_argument("--sources", default="64,256,1024")
    p.add_argument("--local-ks", default="8,32")
    p.add_argument("--global-ks", default="8,20,64")
    p.add_argument("--thread-topks", default="2,4,8,16,32")
    p.add_argument("--local-k-from-global-k", action="store_true",
                   help="Use local_k=global_k for strategy comparison cases.")
    p.add_argument("--thread-topk-by-global-k", default="",
                   help="Map global_k to one thread_topk, e.g. 32:20,64:28.")
    p.add_argument("--backend-mode", default="compare",
                   choices=["warpsort", "cub", "cub_block", "tiered", "tiered_fusion", "compare", "all"])
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed", type=int, default=0x715517)
    p.add_argument("--case-csv", default="tests/results/tiered_recall/perf/topk_perf_cases.csv")
    p.add_argument("--out-csv", default="tests/results/tiered_recall/perf/topk_perf_raw.csv")
    p.add_argument("--log", default="tests/results/tiered_recall/perf/topk_perf_run.log")
    return p.parse_args()


def run(cmd, env=None, allow_policy_fail=False, log_path=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    if log_path is None:
        result = subprocess.run(cmd, env=env, check=False)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w") as log:
            result = subprocess.run(cmd, env=env, check=False, stdout=log, stderr=subprocess.STDOUT)
        print(f"log={log_path}")
    if result.returncode == 1 and allow_policy_fail:
        print("  note: benchmark returned 1 because exact backends need not match tiered policy")
        return
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd)



def write_cases(
    path,
    distribution,
    rows,
    sources,
    local_ks,
    global_ks,
    thread_topks,
    local_k_from_global_k=False,
    thread_topk_by_global_k=None):
    thread_topk_by_global_k = thread_topk_by_global_k or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["distribution", "rows", "sources", "local_k", "global_k", "thread_topk"])
        for r in rows:
            for s in sources:
                for gk in global_ks:
                    lk_values = [gk] if local_k_from_global_k else local_ks
                    tk_values = [thread_topk_by_global_k[gk]] if gk in thread_topk_by_global_k else sorted(thread_topks)
                    for lk in lk_values:
                        for tk in tk_values:
                            writer.writerow([distribution, r, s, lk, gk, tk])
                            count += 1
    return count


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    build_dir = root / args.build_dir
    binary = build_dir / "tests/benchmark/select_k/test_tiered_recall"
    case_csv = root / args.case_csv
    out_csv = root / args.out_csv
    latest_csv = root / "tests/results/tiered_recall/recall.csv"

    if not args.skip_build:
        run(["cmake", "--build", str(build_dir), "--target", "test_tiered_recall", "-j", "4"])
    if not binary.exists():
        raise SystemExit(f"binary not found: {binary}")

    count = write_cases(
        case_csv,
        args.distribution,
        parse_int_list(args.rows),
        parse_int_list(args.sources),
        parse_int_list(args.local_ks),
        parse_int_list(args.global_ks),
        parse_int_list(args.thread_topks),
        args.local_k_from_global_k,
        parse_int_map(args.thread_topk_by_global_k),
    )
    print(f"cases={count} case_csv={case_csv}")
    if count == 0:
        raise SystemExit("empty performance case set")

    env = os.environ.copy()
    if args.ld_library_path:
        old = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + old if old else "")

    run([
        str(binary),
        "batch",
        str(case_csv),
        args.backend_mode,
        "none",
        str(args.trials),
        str(args.seed),
    ], env=env, allow_policy_fail=True, log_path=root / args.log)

    if not latest_csv.exists():
        raise SystemExit(f"expected CSV not found: {latest_csv}")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(latest_csv, out_csv)
    print(f"raw_csv={out_csv}")


if __name__ == "__main__":
    main()
