"""Stream a large LAS/LAZ file and save its ground mask without loading XYZ."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bordereye import ground_mask

parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("--output", type=Path, default=Path("ground-mask.npy"))
parser.add_argument("--cell-size", type=float, default=1.0)
parser.add_argument("--tile-size", type=float, default=250.0)
args = parser.parse_args()

mask = ground_mask(
    args.input,
    cell_size=args.cell_size,
    tile_size=args.tile_size,
    chunk_size=2_000_000,
)
np.save(args.output, mask)
print(f"saved {np.count_nonzero(mask):,} ground labels to {args.output}")
