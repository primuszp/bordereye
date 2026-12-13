"""Standalone Render high-resolution label-audit contact sheets for BEV NPZ tiles.

For every tile this CLI proposes fixed-size content windows (core.label_viz),
renders each window at a constant metric scale (default 4 image px per grid
cell -> a 4.7 m car is ~95 px wide at 0.2 m cells) and tiles the crops into
one or more contact-sheet PNGs per tile under <dataset>/viz_audit/<split>/.

Overlay legend (RenderStyle defaults):
  cyan   = seg_mask boundary (semantic vehicle points, straight from source)
  green  = boxes_pseudo OBB
  gold   = boxes_valid OBB (GT sources)
  red    = fp_mask boundary (only with --show-fp)

The background shows vehicle-cell values only (veh_h_* channel), everything
else is black, so every visible blob is claimed vehicle evidence.

Example:
  python scripts/bev/render_label_audit.py --dataset-dir bordereye_lib/data/bev_dataset_v7 ^
      --sources yuto,eclair,isprs --show-scores
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import contextlib

import matplotlib.pyplot as plt

from bordereye.ml.bev.core.label_viz import (
    RenderStyle,
    TileLabels,
    content_windows,
    render_window,
)
from bordereye.ml.bev.data.tooling import parse_csv_set, resolve_dataset_dir

SHEET_COLS = 4
SHEET_ROWS = 4


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", default="",
                   help="BEV NPZ dataset root; default: $BORDEREYE_BEV_DATASET_DIR or the "
                        "newest bordereye_lib/data/bev_dataset_v<N>")
    p.add_argument("--sources", default="yuto,eclair,isprs",
                   help="comma-separated sources, or 'all'")
    p.add_argument("--splits", default="train,test")
    p.add_argument("--max-tiles", type=int, default=0)
    p.add_argument("--win-m", type=float, default=51.2,
                   help="crop window edge length in metres")
    p.add_argument("--px-per-cell", type=float, default=4.0,
                   help="rendered image pixels per grid cell (resolution)")
    p.add_argument("--background-channel", default="",
                   help="channel name; default: first of veh_h_p50/veh_hmax/veh_h_p90")
    p.add_argument("--full-band", action="store_true",
                   help="background = whole height-band channel instead of "
                        "seg-cell values only")
    p.add_argument("--context", type=float, default=0.0,
                   help="alpha of the dimmed full-band context layer under the "
                        "seg-cell background (default 0 = off: only source "
                        "vehicle-class points are visible)")
    p.add_argument("--show-seg-contour", action="store_true",
                   help="also outline the raw seg_mask boundary (cyan); off by "
                        "default — the points themselves are already shown")
    p.add_argument("--show-fp", action=argparse.BooleanOptionalAction, default=True,
                   help="draw the fp_mask contour (red) — the actual seg "
                        "training target; --no-show-fp hides it")
    p.add_argument("--show-scores", action="store_true",
                   help="annotate pseudo boxes with their teacher score")
    p.add_argument("--overwrite", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def render_tile_sheets(npz_path: Path, out_dir: Path, args) -> tuple[int, int]:
    """Render all contact sheets for one tile; returns (windows, sheets)."""
    tile = TileLabels.from_npz(npz_path,
                               background_channel=args.background_channel or None)
    win_px = max(32, int(round(args.win_m / tile.grid.cell)))
    windows = content_windows(tile, win_px=win_px)
    if not windows:
        return 0, 0
    style = RenderStyle().with_overrides(show_fp_contour=args.show_fp,
                                         show_scores=args.show_scores,
                                         show_seg_contour=args.show_seg_contour,
                                         seg_cells_only=not args.full_band,
                                         context_alpha=max(0.0, args.context))
    per_sheet = SHEET_COLS * SHEET_ROWS
    inches = win_px * args.px_per_cell / 100.0  # dpi=100 -> px_per_cell px/cell
    n_sheets = (len(windows) + per_sheet - 1) // per_sheet
    for si in range(n_sheets):
        chunk = windows[si * per_sheet:(si + 1) * per_sheet]
        ncols = min(SHEET_COLS, len(chunk))
        nrows = (len(chunk) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * inches, nrows * inches),
                                 squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, w in zip(axes.flat, chunk, strict=False):
            ax.axis("on")
            render_window(ax, tile, w, style)
        suffix = f"_{si + 1:02d}" if n_sheets > 1 else ""
        fig.suptitle(f"{tile.name}  pseudo={len(tile.boxes_pseudo)} "
                     f"valid={len(tile.boxes_valid)}  bg={tile.background_name}",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"{tile.name}{suffix}.png", dpi=100,
                    facecolor="black")
        plt.close(fig)
    return len(windows), n_sheets


def main():
    for _s in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            _s.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    ds = resolve_dataset_dir(args.dataset_dir)
    allowed = parse_csv_set(args.sources)

    jobs: list[tuple[Path, Path]] = []
    for split in (s.strip() for s in args.splits.split(",") if s.strip()):
        out_dir = ds / "viz_audit" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted((ds / split).glob("*.npz")):
            if p.name.endswith(".tmp.npz"):
                continue
            if allowed is not None and not any(
                    p.name.startswith(s + "_") for s in allowed):
                continue
            if not args.overwrite and (out_dir / f"{p.stem}.png").exists():
                continue
            jobs.append((p, out_dir))
    if args.max_tiles > 0:
        jobs = jobs[: args.max_tiles]
    if not jobs:
        raise FileNotFoundError(f"no matching tiles under {ds} for {args.sources}")

    t0 = time.perf_counter()
    total_win = total_sheet = 0
    for i, (p, out_dir) in enumerate(jobs, 1):
        try:
            nw, ns = render_tile_sheets(p, out_dir, args)
            total_win += nw
            total_sheet += ns
        except Exception as exc:
            print(f"  ERROR {p.name}: {exc}", flush=True)
        if i % 10 == 0 or i == len(jobs):
            el = time.perf_counter() - t0
            print(f"  {i}/{len(jobs)} tiles, {total_win} windows, "
                  f"{total_sheet} sheets ({el:.0f}s)", flush=True)
    print(f"output: {ds / 'viz_audit'}")


if __name__ == "__main__":
    main()
