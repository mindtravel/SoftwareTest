#!/usr/bin/env python3
import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from pathlib import Path
from typing import Optional

_PREFERRED_CJK_FONTS = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK TC",
    "Noto Sans CJK HK",
    "Noto Sans CJK KR",
]
_AVAILABLE_FONT_NAMES = {f.name for f in font_manager.fontManager.ttflist}
for _font_name in _PREFERRED_CJK_FONTS:
    if _font_name in _AVAILABLE_FONT_NAMES:
        matplotlib.rcParams["font.family"] = "sans-serif"
        matplotlib.rcParams["font.sans-serif"] = [_font_name, "DejaVu Sans"]
        break
else:
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


def save_figure(fig, path: Path, *, dpi=None):
    """
    Raster/PDF viewers and IDEs often cache PNG by path. Write via a neighbor
    temp file then os.replace so the inode/content swap is atomic on POSIX.
    """
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    fmt = suffix.lstrip(".") or None
    tmp = path.parent / ("." + path.name + ".tmp" + suffix)
    kwargs = {"format": fmt} if fmt else {}
    if dpi is not None:
        kwargs["dpi"] = dpi
    fig.savefig(tmp, **kwargs)
    tmp.replace(path)


DATASETS = ("SIFT", "DEEP", "TEXT")


def normalize_dataset_filters(values):
    if not values:
        return list(DATASETS)
    out = []
    for value in values:
        upper = value.upper()
        if upper not in DATASETS:
            raise ValueError(f"unknown dataset filter: {value}")
        out.append(upper)
    return out
SYSTEM_ORDER = ("InSituANN", "Faiss-CPU", "Rummy")
REQUIRED_SYSTEMS = ("InSituANN", "Faiss-CPU", "Rummy")
STAGE_COLUMNS = (
    ("query_preprocess_ms", "查询预处理"),
    ("coarse_search_ms", "粗筛"),
    ("probe_metadata_ms", "probe 元数据"),
    ("cpu_fine_ms", "CPU fine"),
)

SYSTEM_LABELS = {
    "InSituANN": "InSituANN",
    "Faiss-CPU": "Faiss-CPU",
    "Rummy": "Rummy",
}

SYSTEM_MARKERS = {
    "InSituANN": "o",
    "Faiss-CPU": "s",
    "Rummy": "^",
}

DATASET_LABELS = {
    "SIFT": "SIFT100M",
    "DEEP": "DEEP100M",
    "TEXT": "TEXT100M",
}

TITLE_FONTSIZE = 16
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 13
LEGEND_FONTSIZE = 12


def latest_log(raw_dir: Path, dataset: str) -> Path:
    matches = sorted(raw_dir.glob(f"{dataset}_100M_all_nprobe_*.log"))
    if not matches:
        raise FileNotFoundError(f"no log found for {dataset} under {raw_dir}")
    return matches[-1]


def latest_parseable_rows(raw_dir: Path, dataset: str):
    matches = sorted(raw_dir.glob(f"{dataset}_100M_all_nprobe_*.log"), reverse=True)
    if not matches:
        raise FileNotFoundError(f"no log found for {dataset} under {raw_dir}")

    skipped = []
    for path in matches:
        try:
            return path, parse_metrics_table(path, dataset)
        except RuntimeError as exc:
            skipped.append(f"{path.name}: {exc}")

    raise RuntimeError(
        f"no parseable metrics log found for {dataset} under {raw_dir}; "
        f"skipped {len(skipped)} candidate(s)"
    )


def parse_metrics_table(path: Path, dataset: str):
    rows = []
    header = None
    in_table = False

    for line in path.read_text(errors="replace").splitlines():
        if line.strip() == "Metrics:":
            in_table = True
            continue
        if not in_table or not line.startswith("|"):
            continue

        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if not parts:
            continue
        if parts[0] == "pass_rate":
            header = parts
            continue
        if header is None or parts[0].startswith("-"):
            continue
        if len(parts) != len(header):
            continue

        row = {"dataset": dataset, "source_log": str(path)}
        for key, value in zip(header, parts):
            try:
                row[key] = float(value)
            except ValueError:
                row[key] = value
        rows.append(row)

    if not rows:
        raise RuntimeError(f"no metrics rows parsed from {path}")
    return rows


def latest_csv(raw_dir: Path, dataset: str) -> Optional[Path]:
    matches = sorted(raw_dir.glob(f"{dataset}_100M_all_nprobe_*.csv"))
    return matches[-1] if matches else None


def load_rows_from_insituann_csv(path: Path, dataset: str):
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {"dataset": dataset, "source_log": str(path)}
            for key, value in raw.items():
                if key is None or value is None or value == "":
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
            rows.append(row)

    if not rows:
        raise RuntimeError(f"no rows in {path}")
    return rows


def deduplicate(rows):
    # SIFT currently emits two rows per point with different cpu_impl_id.
    # For E2E plots, keep the fastest measured internal GPU/batch latency.
    best = {}
    for row in rows:
        key = (row["dataset"], int(row["batch_size"]), int(row["n_probes"]))
        prev = best.get(key)
        if prev is None or row["gpu_ms"] < prev["gpu_ms"]:
            best[key] = row
    out = sorted(best.values(), key=lambda r: (r["dataset"], r["batch_size"], r["n_probes"]))
    for row in out:
        row["system"] = "InSituANN"
        row["qps"] = row["batch_size"] * 1000.0 / row["gpu_ms"]
    return out


def load_faiss_cpu_rows(csv_paths):
    best = {}
    for path in csv_paths:
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                try:
                    out = {
                        "system": row.get("system", "Faiss-CPU"),
                        "dataset": row["dataset"],
                        "n_vectors": float(row["n_vectors"]),
                        "dim": float(row["dim"]),
                        "n_clusters": float(row["nlist"]),
                        "n_query": float(row["n_queries"]),
                        "batch_size": float(row["batch_size"]),
                        "n_probes": float(row["nprobe"]),
                        "topk": float(row["topk"]),
                        "qps": float(row["qps"]),
                        "recall": float(row["recall_at_k"]),
                        "source_log": str(path),
                    }
                except (KeyError, ValueError):
                    continue
                key = (out["dataset"], int(out["batch_size"]), int(out["n_probes"]))
                best[key] = out
    return sorted(best.values(), key=lambda r: (r["dataset"], r["batch_size"], r["n_probes"]))


def load_rummy_rows(csv_paths):
    best = {}
    for path in csv_paths:
        if not path.exists():
            continue
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                try:
                    out = {
                        "system": row.get("system", "Rummy"),
                        "dataset": row["dataset"],
                        "n_vectors": float(row["n_vectors"]) if row.get("n_vectors") not in ("", None) else "",
                        "dim": float(row["dim"]) if row.get("dim") not in ("", None) else "",
                        "n_clusters": float(row["nlist"]) if row.get("nlist") not in ("", None) else "",
                        "n_query": float(row["n_queries"]) if row.get("n_queries") not in ("", None) else 10000.0,
                        "batch_size": float(row["batch_size"]),
                        "n_probes": float(row["nprobe"]),
                        "topk": float(row["topk"]),
                        "qps": float(row["qps"]),
                        "recall": float(row["recall_at_k"]),
                        "source_log": row.get("source_log", str(path)),
                    }
                except (KeyError, ValueError):
                    continue
                key = (out["dataset"], int(out["batch_size"]), int(out["n_probes"]))
                best[key] = out
    return sorted(best.values(), key=lambda r: (r["dataset"], r["batch_size"], r["n_probes"]))


def load_processed_rows(path: Path):
    rows = []
    with path.open(newline="") as f:
        for raw in csv.DictReader(f):
            row = {}
            for key, value in raw.items():
                if key is None or value is None or value == "":
                    continue
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
            rows.append(row)

    if not rows:
        raise RuntimeError(f"no rows in {path}")
    return rows


def write_csv(rows, path: Path):
    fieldnames = [
        "system", "dataset", "n_vectors", "dim", "n_clusters", "n_query", "batch_size",
        "n_probes", "topk", "load_data_ms", "load_base_ms", "kmeans_ms",
        "gpu_ms", "query_preprocess_ms", "coarse_search_ms", "probe_metadata_ms", "cpu_fine_ms",
        "qps", "recall", "search_impl", "build_pq_ms", "source_log",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def setup_axes(ax, title, xlabel, ylabel):
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.35)


def plot_recall_throughput_by_dataset_batch(rows, out_dir: Path, *, min_recall: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset]
        subset = [r for r in subset if float(r.get("recall", 0.0) or 0.0) >= min_recall]
        for batch in sorted({int(r["batch_size"]) for r in subset}):
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            batch_rows = [r for r in subset if int(r["batch_size"]) == batch]
            systems = [s for s in SYSTEM_ORDER if any(r["system"] == s for r in batch_rows)]
            systems.extend(sorted({r["system"] for r in batch_rows} - set(SYSTEM_ORDER)))
            for system in systems:
                pts = sorted(
                    [r for r in batch_rows if r["system"] == system],
                    key=lambda r: r["recall"],
                )
                ax.plot(
                    [r["recall"] for r in pts],
                    [r["qps"] for r in pts],
                    marker=SYSTEM_MARKERS.get(system, "o"),
                    linewidth=2.0,
                    label=SYSTEM_LABELS.get(system, system),
                )
            setup_axes(
                ax,
                "",
                "召回率（Recall@10）",
                "吞吐（QPS）",
            )
            ax.set_yscale("log")
            ax.legend(fontsize=LEGEND_FONTSIZE)
            fig.tight_layout()
            stem = f"figure_e2e_{dataset.lower()}100m_bs{batch}"
            save_figure(fig, out_dir / f"{stem}.png", dpi=220)
            save_figure(fig, out_dir / f"{stem}.pdf")
            plt.close(fig)


def print_recall_throughput_coverage(rows, *, min_recall: float):
    missing = []
    for dataset in DATASETS:
        for batch in sorted({int(r["batch_size"]) for r in rows if r["dataset"] == dataset}):
            batch_rows = [
                r for r in rows
                if r["dataset"] == dataset
                and int(r["batch_size"]) == batch
                and float(r.get("recall", 0.0) or 0.0) >= min_recall
            ]
            counts = {
                system: sum(1 for r in batch_rows if r["system"] == system)
                for system in SYSTEM_ORDER
            }
            missing_systems = [system for system in REQUIRED_SYSTEMS if counts.get(system, 0) == 0]
            summary = ", ".join(f"{system}={counts[system]}" for system in SYSTEM_ORDER)
            print(f"Recall-throughput coverage {dataset} bs={batch}: {summary}")
            if missing_systems:
                missing.append((dataset, batch, missing_systems))

    if missing:
        detail = "; ".join(
            f"{dataset} bs={batch} missing {','.join(systems)}"
            for dataset, batch, systems in missing
        )
        print(f"[warning] missing recall-throughput curves after filtering: {detail}")


def filter_rummy_throughput_outliers(rows, *, max_increase_ratio: float = 1.05):
    out = [r for r in rows if r.get("system") != "Rummy"]
    rummy_rows = [r for r in rows if r.get("system") == "Rummy"]

    grouped = {}
    for row in rummy_rows:
        key = (row["dataset"], int(row["batch_size"]))
        grouped.setdefault(key, []).append(row)

    dropped = []
    for key, group_rows in sorted(grouped.items()):
        prev_kept = None
        for row in sorted(group_rows, key=lambda r: r["n_probes"]):
            nprobe = int(row["n_probes"])
            qps = float(row["qps"])
            if (
                prev_kept is not None
                and nprobe >= 4
                and qps > float(prev_kept["qps"]) * max_increase_ratio
            ):
                dropped.append((key[0], key[1], nprobe, qps, int(prev_kept["n_probes"]), float(prev_kept["qps"])))
                continue
            out.append(row)
            prev_kept = row

    for dataset, batch, nprobe, qps, prev_nprobe, prev_qps in dropped:
        print(
            "Dropped Rummy throughput outlier "
            f"{dataset} bs={batch} nprobe={nprobe} qps={qps:.3f} "
            f"> {max_increase_ratio:.2f}x previous nprobe={prev_nprobe} qps={prev_qps:.3f}"
        )

    return sorted(out, key=lambda r: (r["dataset"], r["batch_size"], r["system"], r["n_probes"]))


def plot_search_stage_breakdown(rows, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        subset = [r for r in rows if r["dataset"] == dataset and r.get("system") == "InSituANN"]
        for batch in sorted({int(r["batch_size"]) for r in subset}):
            pts = sorted(
                [r for r in subset if int(r["batch_size"]) == batch],
                key=lambda r: r["n_probes"],
            )
            fig, ax = plt.subplots(figsize=(7.0, 4.4))
            x = list(range(len(pts)))
            bottom = [0.0] * len(pts)
            for key, label in STAGE_COLUMNS:
                values = [float(r.get(key, 0.0) or 0.0) for r in pts]
                ax.bar(x, values, bottom=bottom, label=label)
                bottom = [b + v for b, v in zip(bottom, values)]

            totals = [float(r["gpu_ms"]) for r in pts]
            ax.plot(x, totals, marker="o", linewidth=1.8, color="black", label="总测量时间")
            ax.set_xticks(x, [str(int(r["n_probes"])) for r in pts])
            setup_axes(
                ax,
                "",
                "nprobe",
                "平均 batch 延迟（ms）",
            )
            ax.legend(fontsize=LEGEND_FONTSIZE)
            fig.tight_layout()
            stem = f"figure_stage_{dataset.lower()}100m_bs{batch}"
            save_figure(fig, out_dir / f"{stem}.png", dpi=220)
            save_figure(fig, out_dir / f"{stem}.pdf")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", help="optional dataset filters: sift deep text")
    parser.add_argument(
        "--raw-dir",
        default="bishe/01_experiments/raw_results/insituann/e2e",
        help="directory containing InSituANN e2e logs",
    )
    parser.add_argument(
        "--out-dir",
        default="bishe/01_experiments/figures/100m_e2e",
        help="directory for generated figures",
    )
    parser.add_argument(
        "--processed-dir",
        default="bishe/01_experiments/processed",
        help="directory for parsed CSV outputs",
    )
    parser.add_argument(
        "--faiss-csv",
        action="append",
        default=[
            "bishe/01_experiments/raw_results/faiss_cpu/e2e/faiss_cpu_e2e_20260511_121341.csv",
            "bishe/01_experiments/raw_results/faiss_cpu/e2e/faiss_cpu_e2e_20260511_123125.csv",
        ],
        help="Faiss-CPU CSV to overlay; can be passed multiple times",
    )
    parser.add_argument(
        "--rummy-csv",
        action="append",
        default=[
            "bishe/01_experiments/raw_results/rummy/e2e/rummy_e2e_latest.csv",
        ],
        help="Rummy CSV to overlay; can be passed multiple times",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.0,
        help="Minimum recall retained in recall-throughput overlay plots.",
    )
    parser.add_argument(
        "--from-processed",
        action="store_true",
        help="render figures from tracked processed CSVs instead of local raw results",
    )
    args = parser.parse_args()
    selected_datasets = normalize_dataset_filters(args.datasets)

    repo = Path(__file__).resolve().parents[3]
    raw_dir = (repo / args.raw_dir).resolve()
    out_dir = (repo / args.out_dir).resolve()
    processed_dir = (repo / args.processed_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    if args.from_processed:
        rows = load_processed_rows(processed_dir / "insituann_100m_metrics.csv")
        faiss_combined_rows = load_processed_rows(processed_dir / "insituann_faiss_cpu_100m_metrics.csv")
        combined_rows = load_processed_rows(processed_dir / "insituann_rummy_faiss_cpu_100m_metrics.csv")
        faiss_rows = [r for r in faiss_combined_rows if r.get("system") == "Faiss-CPU"]
        rummy_rows = [r for r in combined_rows if r.get("system") == "Rummy"]
        print(f"Loaded processed CSVs from {processed_dir}")
    else:
        rows = []
        for dataset in selected_datasets:
            csv_path = latest_csv(raw_dir, dataset)
            if csv_path is not None:
                dataset_rows = load_rows_from_insituann_csv(csv_path, dataset)
                print(f"{dataset}: {csv_path} (csv)")
            else:
                path, dataset_rows = latest_parseable_rows(raw_dir, dataset)
                print(f"{dataset}: {path} (log)")
            rows.extend(dataset_rows)

        rows = deduplicate(rows)
        faiss_rows = load_faiss_cpu_rows([(repo / p).resolve() for p in args.faiss_csv])
        rummy_rows = load_rummy_rows([(repo / p).resolve() for p in args.rummy_csv])
        insituann_rows = rows
        faiss_combined_rows = insituann_rows + faiss_rows
        combined_rows = filter_rummy_throughput_outliers(faiss_combined_rows + rummy_rows)
        write_csv(insituann_rows, processed_dir / "insituann_100m_metrics.csv")
        write_csv(combined_rows, processed_dir / "insituann_rummy_faiss_cpu_100m_metrics.csv")
        write_csv(faiss_combined_rows, processed_dir / "insituann_faiss_cpu_100m_metrics.csv")

    print_recall_throughput_coverage(combined_rows, min_recall=args.min_recall)
    rows = [r for r in rows if r["dataset"] in selected_datasets]
    faiss_rows = [r for r in faiss_rows if r["dataset"] in selected_datasets]
    rummy_rows = [r for r in rummy_rows if r["dataset"] in selected_datasets]
    faiss_combined_rows = [r for r in faiss_combined_rows if r["dataset"] in selected_datasets]
    combined_rows = [r for r in combined_rows if r["dataset"] in selected_datasets]

    plot_search_stage_breakdown(rows, out_dir / "stage_breakdown")
    plot_recall_throughput_by_dataset_batch(
        combined_rows,
        out_dir / "recall_throughput",
        min_recall=args.min_recall,
    )

    print(f"Parsed {len(rows)} deduplicated points")
    print(f"Loaded {len(faiss_rows)} Faiss-CPU points")
    print(f"Loaded {len(rummy_rows)} Rummy points")
    if args.from_processed:
        print(f"Read processed CSV from {processed_dir}")
    else:
        print(f"Wrote processed CSV to {processed_dir}")
    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
