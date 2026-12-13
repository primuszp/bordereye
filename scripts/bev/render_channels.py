"""Standalone Render every BEV channel of a tile separately for visual channel QA.

For one NPZ tile this writes:
  <out>/<tile>/overview.png          4x4 grid of all channels + seg_mask
  <out>/<tile>/<idx>_<channel>.png   one full-resolution PNG per channel

Channel meanings come from bordereye.ml.bev.data.bev_channels.CHANNEL_DESCRIPTIONS, so the
captions cannot drift from the builder code.

Example:
  python scripts/bev/render_channels.py --tile bordereye_lib/data/bev_dataset_v7/test/eclair_pointcloud_910.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bordereye.ml.bev.data.bev_channels import CHANNEL_DESCRIPTIONS
from bordereye.ml.bev.data.tooling import OUTPUT_DIR, load_npz


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tile", required=True, help="path to one BEV .npz tile")
    p.add_argument("--out-dir", default=str(OUTPUT_DIR / "channel_viz"))
    p.add_argument("--dpi", type=int, default=150)
    return p.parse_args()


def _imshow(ax, img, title, robust=True):
    pos = img[img > 0]
    vmax = float(np.percentile(pos, 99)) if robust and pos.size else (
        float(img.max()) if img.size else 1.0)
    vmax = vmax if vmax > 0 else 1.0
    im = ax.imshow(img, cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def main():
    args = parse_args()
    tile = Path(args.tile)
    with load_npz(tile) as d:
        channels = d["channels"].astype(np.float32)
        names = [str(x) for x in d["channel_names"].tolist()]
        seg = d["seg_mask"].astype(np.float32) if "seg_mask" in d else None
        source = str(d["source"]) if "source" in d else "unknown"
        cell = float(d["cell"]) if "cell" in d else float("nan")
    out = Path(args.out_dir) / tile.stem
    out.mkdir(parents=True, exist_ok=True)

    # per-channel full-resolution PNGs
    for i, name in enumerate(names):
        fig, ax = plt.subplots(figsize=(9, 9))
        desc = CHANNEL_DESCRIPTIONS.get(name, "")
        _imshow(ax, channels[i], f"{tile.stem}  [{i}] {name}\n{desc}")
        fig.colorbar(ax.images[0], ax=ax, fraction=0.035, pad=0.02)
        fig.tight_layout()
        fig.savefig(out / f"{i:02d}_{name}.png", dpi=args.dpi)
        plt.close(fig)
        print(f"  [{i:02d}] {name:15s} min={channels[i].min():.3g} "
              f"max={channels[i].max():.3g} nonzero={(channels[i] > 0).mean():.3%}")

    # overview grid: all channels + seg_mask
    n_panels = len(names) + (1 if seg is not None else 0)
    cols = 4
    rows = (n_panels + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for i, name in enumerate(names):
        _imshow(axes[i], channels[i], f"[{i}] {name}")
    if seg is not None:
        _imshow(axes[len(names)], seg, "seg_mask (semantic vehicle)", robust=False)
    for ax in axes[n_panels:]:
        ax.axis("off")
    fig.suptitle(f"{tile.stem}  source={source}  cell={cell:g} m", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "overview.png", dpi=max(args.dpi - 40, 90))
    plt.close(fig)
    print(f"output: {out}")


if __name__ == "__main__":
    main()
