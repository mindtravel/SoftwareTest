#!/usr/bin/env python3
import argparse
import os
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


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the single-case uniform-random k=20 probabilistic tiered fault experiment.")
    p.add_argument("--build-dir", default="build")
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=0x715517)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--ld-library-path", default=default_ld_library_path())
    return p.parse_args()


def run(cmd, env=None):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    if not args.skip_build:
        subprocess.run(
            ["cmake", "--build", str(root / args.build_dir), "--target", "test_tiered_recall", "-j", "4"],
            check=True)

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    if args.ld_library_path:
        old = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = args.ld_library_path + (":" + old if old else "")

    runner = root / "software_testing/experiments/tiered_recall/run_tiered_recall_experiment.py"
    run([
        "python",
        str(runner),
        "--skip-build",
        "--scale", "prob_k20",
        "--threads",
        *[str(x) for x in args.threads],
        "--backend-mode", "tiered",
        "--fault-mode", "suite",
        "--trials", str(args.trials),
        "--seed", str(args.seed),
    ], env=env)


if __name__ == "__main__":
    main()
