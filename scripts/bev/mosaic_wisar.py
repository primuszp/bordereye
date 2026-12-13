"""Standalone Pack small WiSAR tiles into DALES-sized mosaics (CLI wrapper).

Lone WiSAR tiles (~200 px, ~2 vehicles) waste ~78% of each crop on zero
padding. Mosaicking grid*grid scenes into one canvas raises vehicles-per-crop
to a DALES-comparable level and removes the padding waste. Implementation:
dataset.wisar.mosaic_tiles.

Run:
  python scripts/bev/mosaic_wisar.py --grid 3 --out ..\\bev_dataset_wisar_mosaic
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from bordereye.ml.bev.data import wisar
from bordereye.ml.bev.data.tooling import DATA_ROOT

_FRAME_RE = re.compile(r"wisar_(\d+)_\d+\.npz$")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wisar-dir",
                   default=str(DATA_ROOT / "bev_dataset_wisar"))
    p.add_argument("--out",
                   default=str(DATA_ROOT / "bev_dataset_wisar_mosaic"))
    p.add_argument("--grid", type=int, default=3, help="grid*grid scenes per mosaic")
    p.add_argument("--gap-px", type=int, default=4)
    p.add_argument("--test-frac", type=float, default=0.15,
                   help="fraction of FRAMES held out for the test split "
                        "(0 = train only). Split is by frame id so a scene "
                        "never appears in both splits.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    a = parse_args()
    src = Path(a.wisar_dir) / "train"
    tiles = [t for t in sorted(src.glob("wisar_*.npz"))
             if not t.name.endswith(".tmp.npz") and _FRAME_RE.search(t.name)]
    if not tiles:
        raise SystemExit(f"no small wisar tiles under {src}")

    by_frame = defaultdict(list)
    for t in tiles:
        by_frame[_FRAME_RE.search(t.name).group(1)].append(t)
    frames = sorted(by_frame)
    rng = np.random.default_rng(a.seed)
    rng.shuffle(frames)
    n_test = int(len(frames) * a.test_frac)
    test_frames = set(frames[:n_test])
    train_tiles = [t for f in frames if f not in test_frames for t in by_frame[f]]
    test_tiles = [t for f in test_frames for t in by_frame[f]]
    print(f"{len(frames)} frames -> train {len(frames)-n_test} ({len(train_tiles)} tiles), "
          f"test {n_test} ({len(test_tiles)} tiles)")

    wisar.mosaic_tiles(train_tiles, Path(a.out), grid=a.grid, gap_px=a.gap_px,
                       split="train")
    if test_tiles:
        wisar.mosaic_tiles(test_tiles, Path(a.out), grid=a.grid, gap_px=a.gap_px,
                           split="test")


if __name__ == "__main__":
    main()
