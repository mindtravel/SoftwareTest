#!/usr/bin/env python3
import argparse
import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK TC",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False


COMBO_NAME = {
    1: "fp32_avx_cluster_dynamic",
    2: "fp32_scalar_cluster_dynamic",
    4: "fp32_aosoa_cluster_dynamic",
    5: "fp32_aosoa_v1_cluster_dynamic",
    6: "u8_cluster_dynamic",
    7: "fp32_avx_cluster_dynamic_numa",
    8: "u8_cluster_dynamic_numa",
}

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
    logs = sorted(
        raw_dir.glob("SIFT_100M_ablation_*.log"),
        key=lambda p: _extract_timestamp_key(p.stem),
        reverse=True,
    )
    for log_path in logs:
        stem = log_path.stem  # SIFT_100M_ablation_<combo>_<stamp>
        csv_path = raw_dir / f"{stem}.csv"
        if csv_path.exists():
            return log_path, csv_path
    return None


def _extract_timestamp_key(stem: str) -> int:
    # 统一按文件名末尾时间戳排序：..._<YYYYMMDD_HHMMSS>
    m = re.search(r"_(\d{8}_\d{6})$", stem)
    if not m:
        return -1
    return int(m.group(1).replace("_", ""))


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

    latest = raw_dir / "SIFT_100M_ablation_all_latest.csv"
    if latest.exists():
        return latest, None, "latest_csv"

    matches = sorted(raw_dir.glob("SIFT_100M_ablation_*.csv"))
    if not matches:
        raise FileNotFoundError(f"no ablation csv found under {raw_dir}")
    return matches[-1], None, "csv"


def pick_ivfpq_csvs(raw_dir: Path) -> List[Tuple[Path, str, str]]:
    return []


def load_rows(
    csv_path: Path,
    ivfpq_csvs: Iterable[Tuple[Path, str, str]] = (),
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            combo_id = int(parse_float(raw.get("cpu_fine_combo_id"), -1.0))
            if combo_id != 8:
                continue
            fine_combo_name = COMBO_NAME.get(combo_id, f"combo_{combo_id}")
            rows.append({
                "cpu_fine_combo_id": combo_id,
                "fine_combo_name": fine_combo_name,
                "series_id": "ivfflat_u8",
                "series_name": "IVFFlat u8",
                "gpu_ms": parse_float(raw.get("gpu_ms")),
                "cpu_fine_ms": parse_float(raw.get("cpu_fine_ms")),
                "coarse_search_ms": parse_float(raw.get("coarse_search_ms")),
                "probe_metadata_ms": parse_float(raw.get("probe_metadata_ms")),
                "query_preprocess_ms": parse_float(raw.get("query_preprocess_ms")),
                "qps": parse_float(raw.get("qps")),
                "recall": parse_float(raw.get("recall")),
                "batch_size": parse_float(raw.get("batch_size")),
                "n_probes": parse_float(raw.get("n_probes")),
                "n_clusters": parse_float(raw.get("n_clusters")),
            })
    if not rows:
        raise RuntimeError(f"no rows in {csv_path}")
    # keep only valid rows and sort by (nprobe, combo)
    rows = [r for r in rows if r["n_probes"] > 0 and r["gpu_ms"] > 0]
    return sorted(rows, key=lambda r: (r["n_probes"], r["cpu_fine_combo_id"], r["series_id"]))


def write_summary_csv(rows: List[Dict[str, float]], out_path: Path):
    fieldnames = [
        "cpu_fine_combo_id", "fine_combo_name", "series_name", "batch_size", "n_probes", "n_clusters",
        "rpq_kernel_version", "rpq_global_k",
        "gpu_ms", "cpu_fine_ms", "coarse_search_ms", "probe_metadata_ms",
        "query_preprocess_ms", "qps", "recall", "build_pq_ms",
        "norm_gpu_ms_vs_fp32_avx_cluster_dynamic",
    ]
    baseline_by_nprobe: Dict[int, float] = {}
    for r in rows:
        if int(r["cpu_fine_combo_id"]) == 1:
            baseline_by_nprobe[int(r["n_probes"])] = r["gpu_ms"]
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = dict(r)
            base = baseline_by_nprobe.get(int(r["n_probes"]), 0.0)
            out["norm_gpu_ms_vs_fp32_avx_cluster_dynamic"] = (r["gpu_ms"] / base) if base > 0 else ""
            writer.writerow({k: out.get(k, "") for k in fieldnames})


def setup_axes(ax, title: str, xlabel: str, ylabel: str):
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.35)


def plot_latency_compare(rows: List[Dict[str, float]], out_png: Path, out_pdf: Path):
    by_nprobe: Dict[int, Dict[str, Dict[str, float]]] = {}
    for r in rows:
        nprobe = int(r["n_probes"])
        by_nprobe.setdefault(nprobe, {})[r["series_id"]] = r

    nprobes = sorted(by_nprobe.keys())
    series_ids = sorted(
        {r["series_id"] for r in rows},
        key=lambda sid: next((r["cpu_fine_combo_id"] for r in rows if r["series_id"] == sid), 999),
    )
    series_labels = [
        next((r["series_name"] for r in rows if r["series_id"] == sid), sid)
        for sid in series_ids
    ]

    width = min(0.82 / max(len(series_ids), 1), 0.22)
    x_base = list(range(len(nprobes)))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))

    for k, series_id in enumerate(series_ids):
        xs = [x + (k - (len(series_ids) - 1) / 2.0) * width for x in x_base]
        ys = [
            by_nprobe[nprobe].get(series_id, {}).get("gpu_ms", float("nan"))
            for nprobe in nprobes
        ]
        ax.bar(xs, ys, width=width, label=series_labels[k])

    ax.set_xticks(x_base, [str(p) for p in nprobes])
    setup_axes(
        ax,
        "",
        "nprobe",
        "平均 batch 延迟（ms）",
    )
    ax.legend(fontsize=LEGEND_FONTSIZE, ncols=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)


def plot_latency_compare_normalized(rows: List[Dict[str, float]], out_png: Path, out_pdf: Path):
    by_nprobe: Dict[int, Dict[str, Dict[str, float]]] = {}
    for r in rows:
        nprobe = int(r["n_probes"])
        by_nprobe.setdefault(nprobe, {})[r["series_id"]] = r

    nprobes = sorted(by_nprobe.keys())
    series_ids = sorted(
        {r["series_id"] for r in rows},
        key=lambda sid: next((r["cpu_fine_combo_id"] for r in rows if r["series_id"] == sid), 999),
    )
    series_labels = [
        next((r["series_name"] for r in rows if r["series_id"] == sid), sid)
        for sid in series_ids
    ]
    flat_series_ids = [
        sid for sid in series_ids
        if next((int(r["cpu_fine_combo_id"]) for r in rows if r["series_id"] == sid), 999) < 100
    ]
    baseline_series_id = "flat_1" if "flat_1" in flat_series_ids else (flat_series_ids[0] if flat_series_ids else series_ids[0])

    width = min(0.82 / max(len(series_ids), 1), 0.22)
    x_base = list(range(len(nprobes)))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))

    for k, series_id in enumerate(series_ids):
        xs = [x + (k - (len(series_ids) - 1) / 2.0) * width for x in x_base]
        ys = []
        for nprobe in nprobes:
            base = by_nprobe[nprobe].get(baseline_series_id)
            cur = by_nprobe[nprobe].get(series_id)
            if base is None or cur is None or base["gpu_ms"] <= 0:
                ys.append(float("nan"))
            else:
                ys.append(cur["gpu_ms"] / base["gpu_ms"])
        ax.bar(xs, ys, width=width, label=series_labels[k])

    ax.axhline(1.0, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x_base, [str(p) for p in nprobes])
    setup_axes(
        ax,
        "",
        "nprobe",
        "归一化延迟",
    )
    ax.legend(fontsize=LEGEND_FONTSIZE, ncols=1, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    fig.savefig(out_pdf)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="", help="input csv path; default auto-detect latest")
    parser.add_argument(
        "--raw-dir",
        default="bishe/01_experiments/raw_results/insituann/sift_ablation",
        help="raw results directory",
    )
    parser.add_argument(
        "--processed-dir",
        default="bishe/01_experiments/processed",
        help="processed output directory",
    )
    parser.add_argument(
        "--fig-dir",
        default="bishe/01_experiments/figures/100m_e2e/sift_ablation",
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
    ivfpq_csvs = pick_ivfpq_csvs(raw_dir)
    rows = load_rows(csv_path, ivfpq_csvs)

    summary_csv = processed_dir / "insituann_sift100m_ablation_summary.csv"
    write_summary_csv(rows, summary_csv)

    out_png_abs = fig_dir / "figure_sift100m_ablation_latency_compare.png"
    out_pdf_abs = fig_dir / "figure_sift100m_ablation_latency_compare.pdf"
    plot_latency_compare(rows, out_png_abs, out_pdf_abs)

    out_png = fig_dir / "figure_sift100m_ablation_latency_compare_normalized.png"
    out_pdf = fig_dir / "figure_sift100m_ablation_latency_compare_normalized.pdf"
    plot_latency_compare_normalized(rows, out_png, out_pdf)
    if source_log is not None:
        print(f"[sift_ablation] source log: {source_log}")
    print(f"[sift_ablation] input csv: {csv_path} ({source_kind})")
    print(f"[sift_ablation] summary csv: {summary_csv}")
    print(f"[sift_ablation] figure: {out_png_abs}")
    print(f"[sift_ablation] figure: {out_pdf_abs}")
    print(f"[sift_ablation] figure: {out_png}")
    print(f"[sift_ablation] figure: {out_pdf}")


if __name__ == "__main__":
    main()
