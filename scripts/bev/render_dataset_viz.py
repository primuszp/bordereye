"""Standalone Re-render dataset viz PNGs from the NPZ tiles already on disk.

The builder's viz images show the fp_mask that existed at build time; after an
an older in-place mask migration, they are stale. This tool redraws
them straight from the stored channels/boxes/masks — no point clouds needed —
into <dataset>/viz/<split>/<tile>.png, so the fix can be inspected visually.

Overlay legend (same as build_dataset viz):
  lime   = boxes_valid (GT)
  cyan   = boxes_pseudo (mask teacher)
  red    = fp_mask contour (footprint training target)
  yellow = seg_box_mask contour (only when fp_mask is empty)

Example:
  python scripts/bev/render_dataset_viz.py --sources yuto,eclair,isprs
"""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

from bordereye.ml.bev.data.build_dataset import _save_viz
from bordereye.ml.bev.data.tooling import load_npz, parse_csv_set, resolve_dataset_dir


class _RasterLike:
    """Minimal origin/cell carrier matching what _save_viz reads."""

    def __init__(self, origin, cell):
        self.origin = np.asarray(origin, np.float64)
        self.cell_size = (float(cell), float(cell))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", default="",
                   help="BEV NPZ dataset root; default: $BORDEREYE_BEV_DATASET_DIR or the "
                        "newest bordereye_lib/data/bev_dataset_v<N>")
    p.add_argument("--sources", default="all",
                   help="comma-separated sources to render, or 'all'")
    p.add_argument("--splits", default="train,test")
    p.add_argument("--max-tiles", type=int, default=0)
    p.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-overwrite skips tiles whose PNG already exists")
    p.add_argument("--background", choices=("band", "seg"), default="band",
                   help="'band' = veh_h_* height-band input channel (everything "
                        "0.3-4 m above ground, what the network sees); "
                        "'seg' = semantic vehicle-class seg_mask only")
    return p.parse_args()


def render_tile(path: Path, viz_dir: Path, background: str = "band") -> str:
    with load_npz(path) as d:
        channels = d["channels"]
        names = tuple(str(x) for x in d["channel_names"].tolist())
        r = _RasterLike(d["origin"], float(d["cell"]))
        boxes_valid = (d["boxes_valid"] if "boxes_valid" in d
                       else np.zeros((0, 7), np.float32))
        boxes_pseudo = (d["boxes_pseudo"] if "boxes_pseudo" in d
                        else np.zeros((0, 7), np.float32))
        fp_mask = d.get("fp_mask", None)
        seg_box_mask = d.get("seg_box_mask", None)
        source = str(d["source"]) if "source" in d else "unknown"
        bg = (d["seg_mask"].astype(np.float32)
              if background == "seg" and "seg_mask" in d else None)
    _save_viz(viz_dir / f"{path.stem}.png", channels, names, r,
              boxes_valid, boxes_pseudo, fp_mask=fp_mask, seg_box_mask=seg_box_mask,
              background=bg)
    return source


def main():
    for _s in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            _s.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    ds = resolve_dataset_dir(args.dataset_dir)
    allowed = parse_csv_set(args.sources)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    jobs: list[tuple[Path, Path]] = []
    for split in splits:
        viz_dir = ds / ("viz_seg" if args.background == "seg" else "viz") / split
        viz_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted((ds / split).glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            if allowed is not None and not any(p.name.startswith(s + "_") for s in allowed):
                continue
            if not args.overwrite and (viz_dir / f"{p.stem}.png").exists():
                continue
            jobs.append((p, viz_dir))
    if args.max_tiles > 0:
        jobs = jobs[: args.max_tiles]
    if not jobs:
        raise FileNotFoundError(f"no matching tiles under {ds} for sources={args.sources}")

    t0 = time.perf_counter()
    counts: dict[str, int] = {}
    for i, (p, viz_dir) in enumerate(jobs, 1):
        try:
            src = render_tile(p, viz_dir, background=args.background)
            counts[src] = counts.get(src, 0) + 1
        except Exception as exc:
            print(f"  ERROR {p.name}: {exc}", flush=True)
        if i % 25 == 0 or i == len(jobs):
            el = time.perf_counter() - t0
            eta = el / i * (len(jobs) - i)
            print(f"  {i}/{len(jobs)}  ({el:.0f}s elapsed, ~{eta:.0f}s left)", flush=True)
    print("rendered:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"output: {ds / ('viz_seg' if args.background == 'seg' else 'viz')}")


if __name__ == "__main__":
    main()
