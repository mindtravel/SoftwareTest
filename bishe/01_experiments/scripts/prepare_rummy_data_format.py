#!/usr/bin/env python3
"""Prepare local datasets into Rummy overall_billion expected format/layout.

Default output layout (relative to --out-root):
  billion-data/data1/deep1B.fbin
  billion-data/data1/deep1Bgti.ivecs
  billion-data/data1/deep1Bgtd.fvecs
  billion-data/data2/sift1B.fbin
  billion-data/data2/sift1Bgti.ivecs
  billion-data/data2/sift1Bgtd.fvecs
  billion-data/data3/text1B.fbin
  billion-data/data3/text1Bgti.ivecs
  billion-data/data3/text1Bgtd.fvecs
  workspace/data4/sift/sift10M/sift10M.fvecs
  workspace/data4/sift/sift10M/query.fvecs
  workspace/data4/deep/deep10M.fvecs
  workspace/data4/deep/query.fvecs
  workspace/data4/text/text10M.fvecs
  workspace/data4/text/query.fvecs
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

import numpy as np


def parse_scale_to_n(scale: str) -> int:
    scale = scale.strip().upper()
    if scale.endswith("M"):
        return int(scale[:-1]) * 1_000_000
    if scale.endswith("B"):
        return int(scale[:-1]) * 1_000_000_000
    return int(scale)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_fvecs_block(fout, arr: np.ndarray, dim: int) -> None:
    """Write vectors in fvecs format: int32 dim + float32[d] per row."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    n = arr.shape[0]
    if n == 0:
        return
    out = np.empty((n, 4 + dim * 4), dtype=np.uint8)
    dims = np.full(n, dim, dtype=np.int32).view(np.uint8).reshape(n, 4)
    out[:, :4] = dims
    out[:, 4:] = arr.view(np.uint8).reshape(n, dim * 4)
    fout.write(out.tobytes())


def write_ivecs_block(fout, arr: np.ndarray, dim: int) -> None:
    """Write vectors in ivecs format: int32 dim + int32[d] per row."""
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    n = arr.shape[0]
    if n == 0:
        return
    out = np.empty((n, 4 + dim * 4), dtype=np.uint8)
    dims = np.full(n, dim, dtype=np.int32).view(np.uint8).reshape(n, 4)
    out[:, :4] = dims
    out[:, 4:] = arr.view(np.uint8).reshape(n, dim * 4)
    fout.write(out.tobytes())


def read_bvecs_header(path: Path) -> tuple[int, int]:
    size = path.stat().st_size
    with path.open("rb") as f:
        dim = struct.unpack("i", f.read(4))[0]
    stride = 4 + dim
    n = size // stride
    return n, dim


def convert_bvecs_to_fbin(src: Path, dst: Path, max_n: int) -> tuple[int, int]:
    n_total, dim = read_bvecs_header(src)
    n = min(max_n, n_total)
    ensure_parent(dst)
    stride = 4 + dim
    chunk = 200_000
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("II", n, dim))
        for offset in range(0, n, chunk):
            cur = min(chunk, n - offset)
            raw = np.fromfile(fin, dtype=np.uint8, count=cur * stride)
            raw = raw.reshape(cur, stride)
            xb = raw[:, 4:].astype(np.float32, copy=False)
            xb.tofile(fout)
    return n, dim


def convert_bvecs_to_fvecs(src: Path, dst: Path, max_n: int) -> tuple[int, int]:
    n_total, dim = read_bvecs_header(src)
    n = min(max_n, n_total)
    ensure_parent(dst)
    stride = 4 + dim
    chunk = 200_000
    with src.open("rb") as fin, dst.open("wb") as fout:
        for _ in range(0, n, chunk):
            cur = min(chunk, n)
            n -= cur
            raw = np.fromfile(fin, dtype=np.uint8, count=cur * stride).reshape(cur, stride)
            xb = raw[:, 4:].astype(np.float32, copy=False)
            write_fvecs_block(fout, xb, dim)
    return min(max_n, n_total), dim


def read_fbin_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        n, d = struct.unpack("II", f.read(8))
    return n, d


def slice_fbin(src: Path, dst: Path, max_n: int) -> tuple[int, int]:
    n_total, dim = read_fbin_header(src)
    n = min(max_n, n_total)
    ensure_parent(dst)
    chunk = 200_000
    with src.open("rb") as fin, dst.open("wb") as fout:
        fout.write(struct.pack("II", n, dim))
        fin.seek(8)
        remaining = n
        while remaining > 0:
            cur = min(chunk, remaining)
            arr = np.fromfile(fin, dtype=np.float32, count=cur * dim)
            arr.tofile(fout)
            remaining -= cur
    return n, dim


def fbin_to_fvecs(src: Path, dst: Path, max_n: int) -> tuple[int, int]:
    n_total, dim = read_fbin_header(src)
    n = min(max_n, n_total)
    ensure_parent(dst)
    chunk = 200_000
    with src.open("rb") as fin, dst.open("wb") as fout:
        fin.seek(8)
        remaining = n
        while remaining > 0:
            cur = min(chunk, remaining)
            arr = np.fromfile(fin, dtype=np.float32, count=cur * dim).reshape(cur, dim)
            write_fvecs_block(fout, arr, dim)
            remaining -= cur
    return n, dim


def ibin_to_ivecs(src: Path, dst: Path, max_n: int) -> tuple[int, int]:
    with src.open("rb") as f:
        n_total, dim = struct.unpack("II", f.read(8))
    n = min(max_n, n_total)
    ensure_parent(dst)
    chunk = 200_000
    with src.open("rb") as fin, dst.open("wb") as fout:
        fin.seek(8)
        remaining = n
        while remaining > 0:
            cur = min(chunk, remaining)
            arr = np.fromfile(fin, dtype=np.int32, count=cur * dim).reshape(cur, dim)
            write_ivecs_block(fout, arr, dim)
            remaining -= cur
    return n, dim


def fbin_to_fvecs_gt(src: Path, dst: Path, max_n: int) -> tuple[int, int]:
    return fbin_to_fvecs(src, dst, max_n)


def copy_or_symlink(src: Path, dst: Path, symlink: bool) -> None:
    ensure_parent(dst)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if symlink:
        os.symlink(src, dst)
    else:
        with src.open("rb") as fin, dst.open("wb") as fout:
            while True:
                b = fin.read(16 * 1024 * 1024)
                if not b:
                    break
                fout.write(b)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", type=Path, default=Path("/data/raw_dataset"))
    parser.add_argument("--out-root", type=Path, default=Path("/home/diy/lzx/rummy_data"))
    parser.add_argument("--scale", default="100M", help="subset size for generated db/gt, e.g. 100M")
    parser.add_argument("--train-size", type=int, default=10_000_000)
    parser.add_argument("--query-size", type=int, default=10_000)
    parser.add_argument("--symlink-sift-gt", action="store_true", help="symlink SIFT ivecs/fvecs GT if available")
    args = parser.parse_args()

    n_db = parse_scale_to_n(args.scale)
    out = args.out_root
    src = args.src_root

    # ---------- SIFT ----------
    sift_src = src / "sift1b"
    print("[prepare_rummy] SIFT: base bvecs -> fbin")
    n, d = convert_bvecs_to_fbin(
        sift_src / "bigann_base.bvecs",
        out / "billion-data/data2/sift1B.fbin",
        n_db,
    )
    print(f"  wrote sift1B.fbin n={n} d={d}")

    print("[prepare_rummy] SIFT: learn/query bvecs -> fvecs")
    n_learn, d_learn = convert_bvecs_to_fvecs(
        sift_src / "bigann_learn.bvecs",
        out / "workspace/data4/sift/sift10M/sift10M.fvecs",
        args.train_size,
    )
    n_q, d_q = convert_bvecs_to_fvecs(
        sift_src / "bigann_query.bvecs",
        out / "workspace/data4/sift/sift10M/query.fvecs",
        args.query_size,
    )
    print(f"  wrote sift learn/query fvecs train_n={n_learn} query_n={n_q} d={d_learn}/{d_q}")

    gt_i = sift_src / "gnd" / f"idx_{args.scale}.ivecs"
    gt_d = sift_src / "gnd" / f"dis_{args.scale}.fvecs"
    if args.symlink_sift_gt:
        copy_or_symlink(gt_i, out / "billion-data/data2/sift1Bgti.ivecs", symlink=True)
        copy_or_symlink(gt_d, out / "billion-data/data2/sift1Bgtd.fvecs", symlink=True)
    else:
        copy_or_symlink(gt_i, out / "billion-data/data2/sift1Bgti.ivecs", symlink=False)
        copy_or_symlink(gt_d, out / "billion-data/data2/sift1Bgtd.fvecs", symlink=False)
    print("  wrote sift gt ivecs/fvecs")

    # ---------- DEEP ----------
    deep_src = src / "deep1b"
    print("[prepare_rummy] DEEP: base fbin slice + train/query fvecs + gt")
    n_deep, d_deep = slice_fbin(
        deep_src / "base.1B.fbin",
        out / "billion-data/data1/deep1B.fbin",
        n_db,
    )
    fbin_to_fvecs(
        deep_src / "base.1B.fbin",
        out / "workspace/data4/deep/deep10M.fvecs",
        args.train_size,
    )
    fbin_to_fvecs(
        deep_src / "query.public.10K.fbin",
        out / "workspace/data4/deep/query.fvecs",
        args.query_size,
    )
    ibin_to_ivecs(
        deep_src / "gnd" / f"idx_{args.scale}.ibin",
        out / "billion-data/data1/deep1Bgti.ivecs",
        args.query_size,
    )
    fbin_to_fvecs_gt(
        deep_src / "gnd" / f"dis_{args.scale}.fbin",
        out / "billion-data/data1/deep1Bgtd.fvecs",
        args.query_size,
    )
    print(f"  wrote deep1B.fbin n={n_deep} d={d_deep}")

    # ---------- TEXT ----------
    text_src = src / "text1b"
    print("[prepare_rummy] TEXT: base fbin slice + train/query fvecs + gt")
    n_text, d_text = slice_fbin(
        text_src / "base.1B.fbin",
        out / "billion-data/data3/text1B.fbin",
        n_db,
    )
    fbin_to_fvecs(
        text_src / "base.1B.fbin",
        out / "workspace/data4/text/text10M.fvecs",
        args.train_size,
    )
    fbin_to_fvecs(
        text_src / "query.public.100K.fbin",
        out / "workspace/data4/text/query.fvecs",
        args.query_size,
    )
    ibin_to_ivecs(
        text_src / "gnd" / f"idx_{args.scale}.ibin",
        out / "billion-data/data3/text1Bgti.ivecs",
        args.query_size,
    )
    fbin_to_fvecs_gt(
        text_src / "gnd" / f"dis_{args.scale}.fbin",
        out / "billion-data/data3/text1Bgtd.fvecs",
        args.query_size,
    )
    print(f"  wrote text1B.fbin n={n_text} d={d_text}")

    print(f"[prepare_rummy] done. output root: {out}")
    print("[prepare_rummy] you can now point Rummy paths to this root (or symlink it to /billion-data and /workspace/data4).")


if __name__ == "__main__":
    main()

