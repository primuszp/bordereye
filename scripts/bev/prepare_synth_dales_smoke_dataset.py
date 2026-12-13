"""Standalone Prepare a small synth+dales BEV dataset for pipeline smoke measurements.

DALES v4 tiles are intentionally large. This tool writes smaller DALES crop NPZs
around vehicle boxes so quick training/eval runs do not need to load 350+ MiB
tiles through the DataLoader.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np


def _box_centers_in_crop(boxes: np.ndarray, origin: np.ndarray, cell: float,
                         h_full: int, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    if boxes.size == 0:
        return boxes.reshape(0, 7)
    cx = boxes[:, 0]
    cy = boxes[:, 1]
    cols = np.floor((cx - origin[0]) / cell).astype(np.int64)
    rows = np.floor(h_full - (cy - origin[1]) / cell).astype(np.int64)
    keep = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
    return boxes[keep].astype(np.float32).reshape(-1, 7)


def _copy_or_link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _write_dales_crop(src: Path, dst: Path, crop: int) -> bool:
    if dst.exists():
        return True
    with np.load(src, allow_pickle=False) as d:
        channels = d["channels"]
        h_full, w_full = channels.shape[1:]
        boxes_valid = d["boxes_valid"].astype(np.float32).reshape(-1, 7)
        if len(boxes_valid) == 0:
            return False
        origin = d["origin"].astype(np.float64)
        cell = float(d["cell"])

        cols = np.floor((boxes_valid[:, 0] - origin[0]) / cell).astype(np.int64)
        rows = np.floor(h_full - (boxes_valid[:, 1] - origin[1]) / cell).astype(np.int64)
        center_r = int(np.clip(np.median(rows), crop // 2, max(crop // 2, h_full - crop // 2)))
        center_c = int(np.clip(np.median(cols), crop // 2, max(crop // 2, w_full - crop // 2)))
        r0 = int(np.clip(center_r - crop // 2, 0, max(0, h_full - crop)))
        c0 = int(np.clip(center_c - crop // 2, 0, max(0, w_full - crop)))
        r1 = min(h_full, r0 + crop)
        c1 = min(w_full, c0 + crop)

        payload = {}
        for key in d.files:
            arr = d[key]
            if key == "channels":
                payload[key] = arr[:, r0:r1, c0:c1].astype(np.float32)
            elif key in ("seg_mask", "fp_mask", "seg_box_mask") or key == "seg_box_weight":
                payload[key] = arr[r0:r1, c0:c1].astype(arr.dtype)
            elif key == "origin":
                payload[key] = np.asarray(
                    [origin[0] + c0 * cell, origin[1] + (h_full - r1) * cell],
                    np.float64,
                )
            elif key == "shape":
                payload[key] = np.asarray([r1 - r0, c1 - c0], np.int64)
            elif key in ("boxes", "boxes_valid", "boxes_pseudo", "boxes_ignore"):
                payload[key] = _box_centers_in_crop(
                    arr.astype(np.float32).reshape(-1, 7), origin, cell, h_full, r0, r1, c0, c1)
            else:
                payload[key] = arr

    if payload["boxes_valid"].shape[0] == 0:
        return False
    payload["boxes"] = payload["boxes_valid"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **payload)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-synth-train", type=int, default=20)
    p.add_argument("--max-synth-test", type=int, default=6)
    p.add_argument("--max-dales-train", type=int, default=12)
    p.add_argument("--max-dales-test", type=int, default=6)
    p.add_argument("--dales-crop", type=int, default=512)
    p.add_argument("--resume-existing", action="store_true",
                   help="keep existing output files and create only missing NPZs")
    args = p.parse_args()

    src_root = Path(args.source)
    out_root = Path(args.out)
    if out_root.exists() and not args.resume_existing:
        shutil.rmtree(out_root)
    for split in ("train", "test"):
        (out_root / split).mkdir(parents=True, exist_ok=True)

    counts: dict[tuple[str, str], int] = {}
    for split, limit in (("train", args.max_synth_train), ("test", args.max_synth_test)):
        n = 0
        for src in sorted((src_root / split).glob("synth_*.npz"))[:limit]:
            _copy_or_link(src, out_root / split / src.name)
            n += 1
        counts[("synth", split)] = n

    for split, limit in (("train", args.max_dales_train), ("test", args.max_dales_test)):
        n = 0
        for src in sorted((src_root / split).glob("dales_*.npz")):
            if n >= limit:
                break
            dst = out_root / split / f"{src.stem}_crop{n:02d}.npz"
            if _write_dales_crop(src, dst, args.dales_crop):
                n += 1
        counts[("dales", split)] = n

    for source in ("synth", "dales"):
        print(f"{source}: train={counts.get((source, 'train'), 0)} "
              f"test={counts.get((source, 'test'), 0)}")
    if counts.get(("synth", "train"), 0) < 2 or counts.get(("dales", "train"), 0) < 2:
        raise SystemExit("Not enough synth/dales smoke tiles were prepared.")
    print(f"prepared: {out_root}")


if __name__ == "__main__":
    main()
