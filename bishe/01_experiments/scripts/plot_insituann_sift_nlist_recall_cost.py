#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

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


def load_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {
                "n_clusters": parse_float(raw.get("n_clusters")),
                "n_probes": parse_float(raw.get("n_probes")),
                "batch_size": parse_float(raw.get("batch_size")),
                "recall": parse_float(raw.get("recall")),
                "qps": parse_float(raw.get("qps")),
                "gpu_ms": parse_float(raw.get("gpu_ms")),
                "cpu_fine_ms": parse_float(raw.get("cpu_fine_ms")),
                "coarse_search_ms": parse_float(raw.get("coarse_search_ms")),
                "probe_metadata_ms": parse_float(raw.get("probe_metadata_ms")),
                "pass_rate": parse_float(raw.get("pass_rate"), 1.0),
            }
            rows.append(row)
    if not rows:
        raise RuntimeError(f"no rows in {csv_path}")
    return rows


def pick_latest_csv(args_csv: str, repo_root: Path, raw_dir: Path) -> Path:
    if args_csv:
        p = Path(args_csv)
        if not p.is_absolute():
            p = repo_root / p
        if not p.exists():
            raise FileNotFoundError(f"csv not found: {p}")
        return p

    latest_path = raw_dir / "SIFT_100M_nlist_sweep_latest.csv"
    if latest_path.exists():
        return latest_path

    matches = sorted(raw_dir.glob("SIFT_100M_nlist_sweep_*.csv"))
    if matches:
        return matches[-1]

    fallback = repo_root / "ivfflat_search_sift_nlist_100M_metrics.csv"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(
        "no SIFT nlist csv found; expected one of "
        f"{latest_path}, {raw_dir}/SIFT_100M_nlist_sweep_*.csv, "
        f"or {fallback}"
    )


def collect_points(rows: List[Dict[str, float]], batch_size: int):
    valid = [r for r in rows if int(r["batch_size"]) == batch_size and r["pass_rate"] > 0.0]
    by_nlist: Dict[int, List[Dict[str, float]]] = {}
    for r in valid:
        nlist = int(r["n_clusters"])
        by_nlist.setdefault(nlist, []).append(r)

    out_rows = []
    for nlist in sorted(by_nlist):
        points = sorted(by_nlist[nlist], key=lambda r: (r["n_probes"], r["recall"]))
        for pick in points:
            out_rows.append({
                "n_clusters": nlist,
                "recall": pick["recall"],
                "n_probes": int(pick["n_probes"]),
                "qps": pick["qps"],
                "gpu_ms": pick["gpu_ms"],
                "cpu_fine_ms": pick["cpu_fine_ms"],
                "coarse_search_ms": pick["coarse_search_ms"],
                "probe_metadata_ms": pick["probe_metadata_ms"],
            })
    return out_rows


def write_selected_csv(path: Path, rows: List[Dict[str, float]]):
    fieldnames = [
        "n_clusters", "recall", "n_probes",
        "qps", "gpu_ms", "cpu_fine_ms", "coarse_search_ms", "probe_metadata_ms",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def pick_real_ratio_xticks(rows: List[Dict[str, float]], max_ticks: int = 12) -> List[float]:
    xs = sorted({float(r["recall"]) for r in rows})
    if len(xs) <= max_ticks:
        return xs
    # Down-sample by index so each tick is still an actual measured point.
    idx = sorted({round(i * (len(xs) - 1) / (max_ticks - 1)) for i in range(max_ticks)})
    return [xs[i] for i in idx]


def plot_cost_curves(rows: List[Dict[str, float]], out_png: Path, out_pdf: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 5))

    nlists = sorted({int(r["n_clusters"]) for r in rows})
    for nlist in nlists:
        pts = sorted([r for r in rows if int(r["n_clusters"]) == nlist], key=lambda r: r["recall"])
        if not pts:
            continue
        ax.plot(
            [r["recall"] for r in pts],
            [r["qps"] for r in pts],
            marker="o",
            linewidth=2.0,
            label=f"nlist={nlist}",
        )

    xvals = [float(r["recall"]) for r in rows]
    ax.set_xlim(min(xvals), max(xvals))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:.2f}%"))
    ax.set_xlabel("Recall@10", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("吞吐（QPS）", fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)
    ax.legend(fontsize=LEGEND_FONTSIZE)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="",
        help="input CSV path (default: auto-detect latest sift_nlist csv)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10000,
        help="batch size filter for plotting",
    )
    parser.add_argument(
        "--raw-dir",
        default="bishe/01_experiments/raw_results/insituann/sift_nlist",
        help="directory containing sift_nlist raw csv outputs",
    )
    parser.add_argument(
        "--processed-dir",
        default="bishe/01_experiments/processed",
        help="directory for selected-point csv",
    )
    parser.add_argument(
        "--fig-dir",
        default="bishe/01_experiments/figures/100m_e2e/sift_nlist",
        help="directory for output figures",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[3]
    raw_dir = (repo_root / args.raw_dir).resolve()
    processed_dir = (repo_root / args.processed_dir).resolve()
    fig_dir = (repo_root / args.fig_dir).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path = pick_latest_csv(args.csv, repo_root, raw_dir)
    rows = load_rows(csv_path)
    selected = collect_points(rows, args.batch_size)
    if not selected:
        raise RuntimeError("no selected points found; check batch_size or csv content")

    selected_csv = processed_dir / "insituann_sift100m_nlist_recall_cost_points.csv"
    write_selected_csv(selected_csv, selected)

    out_png = fig_dir / "figure_sift100m_nlist_recall_cost.png"
    out_pdf = fig_dir / "figure_sift100m_nlist_recall_cost.pdf"
    plot_cost_curves(
        selected,
        out_png,
        out_pdf,
        "SIFT100M：不同 nlist 的 QPS-Recall@10 曲线（全部点）",
    )

    selected_hi = [r for r in selected if r["recall"] > 0.9]
    if not selected_hi:
        raise RuntimeError("no points with recall > 0.9")
    out_png_hi = fig_dir / "figure_sift100m_nlist_recall_cost_recall_gt_0.9.png"
    out_pdf_hi = fig_dir / "figure_sift100m_nlist_recall_cost_recall_gt_0.9.pdf"
    plot_cost_curves(
        selected_hi,
        out_png_hi,
        out_pdf_hi,
        "SIFT100M：不同 nlist 的 QPS-Recall@10 曲线（Recall@10 > 0.9）",
    )

    print(f"[sift_nlist] input csv: {csv_path}")
    print(f"[sift_nlist] selected points csv: {selected_csv}")
    print(f"[sift_nlist] figure: {out_png}")
    print(f"[sift_nlist] figure: {out_pdf}")
    print(f"[sift_nlist] figure: {out_png_hi}")
    print(f"[sift_nlist] figure: {out_pdf_hi}")


if __name__ == "__main__":
    main()
