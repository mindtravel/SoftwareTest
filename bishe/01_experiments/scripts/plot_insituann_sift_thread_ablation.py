#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK TC",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False


TITLE_FONTSIZE = 16
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 13
LEGEND_FONTSIZE = 12


def parse_float(v: str, default: float = 0.0) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def latest_csv_from_logs(raw_dir: Path) -> Optional[Tuple[Path, Path]]:
    logs = sorted(raw_dir.glob("SIFT_100M_thread_ablation_*.log"), reverse=True)
    for log_path in logs:
        stem = log_path.stem
        csv_path = raw_dir / f"{stem}.csv"
        if csv_path.exists():
            return log_path, csv_path
    return None


def pick_latest_csv(repo_root: Path, args_csv: str, raw_dir: Path) -> Tuple[Path, Optional[Path], str]:
    if args_csv:
        p = Path(args_csv)
        if not p.is_absolute():
            p = repo_root / p
        if not p.exists():
            raise FileNotFoundError(f"csv not found: {p}")
        return p, None, "manual"

    from_log = latest_csv_from_logs(raw_dir)
    if from_log is not None:
        log_path, csv_path = from_log
        return csv_path, log_path, "log+csv"

    latest = raw_dir / "SIFT_100M_thread_ablation_all_latest.csv"
    if latest.exists():
        return latest, None, "latest_csv"

    matches = sorted(raw_dir.glob("SIFT_100M_thread_ablation_*.csv"))
    if not matches:
        raise FileNotFoundError(f"no thread ablation csv found under {raw_dir}")
    return matches[-1], None, "csv"


def load_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            rows.append({
                "thread_profile_id": int(parse_float(raw.get("thread_profile_id"), -1)),
                "thread_profile_name": raw.get("thread_profile_name", ""),
                "cpu_fine_threads": int(parse_float(raw.get("cpu_fine_threads"), 0)),
                "omp_proc_bind": raw.get("omp_proc_bind", ""),
                "omp_places": raw.get("omp_places", ""),
                "n_probes": int(parse_float(raw.get("n_probes"), 0)),
                "gpu_ms": parse_float(raw.get("gpu_ms")),
                "cpu_fine_ms": parse_float(raw.get("cpu_fine_ms")),
                "coarse_search_ms": parse_float(raw.get("coarse_search_ms")),
                "probe_metadata_ms": parse_float(raw.get("probe_metadata_ms")),
                "qps": parse_float(raw.get("qps")),
                "recall": parse_float(raw.get("recall")),
                "pass_rate": parse_float(raw.get("pass_rate"), 1.0),
            })
    rows = [r for r in rows if r["pass_rate"] > 0 and r["n_probes"] > 0 and r["gpu_ms"] > 0]
    if not rows:
        raise RuntimeError(f"no valid rows in {csv_path}")
    return rows


def profile_key(row: Dict[str, float]) -> str:
    return f"{row['omp_proc_bind']}_{row['omp_places']}"


def write_summary(rows: List[Dict[str, float]], out_path: Path):
    by_probe = {}
    for r in rows:
        by_probe.setdefault(r["n_probes"], []).append(r)

    fieldnames = [
        "n_probes", "best_profile", "best_threads", "best_qps", "best_cpu_fine_ms",
        "worst_qps", "speedup_best_vs_worst"
    ]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for nprobe in sorted(by_probe):
            pts = by_probe[nprobe]
            best = max(pts, key=lambda x: x["qps"])
            worst = min(pts, key=lambda x: x["qps"])
            writer.writerow({
                "n_probes": nprobe,
                "best_profile": best["thread_profile_name"],
                "best_threads": best["cpu_fine_threads"],
                "best_qps": best["qps"],
                "best_cpu_fine_ms": best["cpu_fine_ms"],
                "worst_qps": worst["qps"],
                "speedup_best_vs_worst": best["qps"] / max(worst["qps"], 1e-12),
            })


def plot_heatmap(rows: List[Dict[str, float]], out_png: Path, out_pdf: Path):
    profiles = sorted({r["thread_profile_name"] for r in rows})
    nprobes = sorted({r["n_probes"] for r in rows})
    val = np.full((len(profiles), len(nprobes)), np.nan, dtype=float)

    by_probe = {}
    for r in rows:
        by_probe.setdefault(r["n_probes"], []).append(r)
    best_cpu_by_probe = {npb: min(x["cpu_fine_ms"] for x in pts) for npb, pts in by_probe.items()}

    profile_index = {p: i for i, p in enumerate(profiles)}
    probe_index = {p: i for i, p in enumerate(nprobes)}
    for r in rows:
        i = profile_index[r["thread_profile_name"]]
        j = probe_index[r["n_probes"]]
        val[i, j] = r["cpu_fine_ms"] / best_cpu_by_probe[r["n_probes"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(val, cmap="viridis", aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(nprobes)), [str(x) for x in nprobes])
    ax.set_yticks(range(len(profiles)), profiles)
    ax.set_xlabel("nprobe", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("线程配置", fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("cpu_fine_ms / 同 nprobe 最优值", fontsize=LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_thread_scaling(rows: List[Dict[str, float]], out_png: Path, out_pdf: Path):
    target_nprobes = [16, 64, 128, 256, 512]
    policies = ["close_cores", "spread_cores", "close_sockets", "spread_sockets"]
    fig, axes = plt.subplots(1, len(target_nprobes), figsize=(18, 4.4), sharey=True)

    for ax, npb in zip(axes, target_nprobes):
        pts = [r for r in rows if r["n_probes"] == npb]
        for pol in policies:
            sub = sorted([r for r in pts if profile_key(r) == pol], key=lambda r: r["cpu_fine_threads"])
            if not sub:
                continue
            ax.plot(
                [r["cpu_fine_threads"] for r in sub],
                [r["cpu_fine_ms"] for r in sub],
                marker="o",
                linewidth=1.8,
                label=pol,
            )
        ax.set_xlabel("线程数", fontsize=LABEL_FONTSIZE)
        ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    axes[0].set_ylabel("CPU fine 时间（ms）", fontsize=LABEL_FONTSIZE)
    axes[-1].legend(fontsize=LEGEND_FONTSIZE, loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)


def print_key_findings(rows: List[Dict[str, float]]):
    by_probe = {}
    for r in rows:
        by_probe.setdefault(r["n_probes"], []).append(r)
    print("[sift_thread_ablation] key findings:")
    for npb in sorted(by_probe):
        pts = by_probe[npb]
        best = max(pts, key=lambda x: x["qps"])
        print(
            f"  nprobe={npb:>3d} best={best['thread_profile_name']} "
            f"qps={best['qps']:.1f} cpu_fine_ms={best['cpu_fine_ms']:.2f}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="", help="input csv path; default auto-detect latest")
    parser.add_argument(
        "--raw-dir",
        default="bishe/01_experiments/raw_results/insituann/sift_thread_ablation",
        help="raw results directory",
    )
    parser.add_argument(
        "--processed-dir",
        default="bishe/01_experiments/processed",
        help="processed output directory",
    )
    parser.add_argument(
        "--fig-dir",
        default="bishe/01_experiments/figures/100m_e2e/sift_thread_ablation",
        help="figure output directory",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    raw_dir = (repo_root / args.raw_dir).resolve()
    processed_dir = (repo_root / args.processed_dir).resolve()
    fig_dir = (repo_root / args.fig_dir).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path, source_log, source_kind = pick_latest_csv(repo_root, args.csv, raw_dir)
    rows = load_rows(csv_path)

    summary_csv = processed_dir / "insituann_sift100m_thread_ablation_summary.csv"
    write_summary(rows, summary_csv)

    heat_png = fig_dir / "figure_sift100m_thread_ablation_cpu_fine_heatmap.png"
    heat_pdf = fig_dir / "figure_sift100m_thread_ablation_cpu_fine_heatmap.pdf"
    plot_heatmap(rows, heat_png, heat_pdf)

    scale_png = fig_dir / "figure_sift100m_thread_ablation_scaling.png"
    scale_pdf = fig_dir / "figure_sift100m_thread_ablation_scaling.pdf"
    plot_thread_scaling(rows, scale_png, scale_pdf)

    if source_log is not None:
        print(f"[sift_thread_ablation] source log: {source_log}")
    print(f"[sift_thread_ablation] input csv: {csv_path} ({source_kind})")
    print(f"[sift_thread_ablation] summary csv: {summary_csv}")
    print(f"[sift_thread_ablation] figure: {heat_png}")
    print(f"[sift_thread_ablation] figure: {heat_pdf}")
    print(f"[sift_thread_ablation] figure: {scale_png}")
    print(f"[sift_thread_ablation] figure: {scale_pdf}")
    print_key_findings(rows)


if __name__ == "__main__":
    main()
