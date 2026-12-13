"""Standalone CLI wrapper: build WiSAR3D vehicle BEV tiles.

The implementation lives in :mod:`bordereye.ml.bev.data.wisar`
(CSF ground segmentation + vehicle-centred tiling).
This wrapper only parses args and calls it.

Run:
  python scripts/bev/build_wisar_tiles.py --out ..\\bev_dataset_wisar --max-frames 20
  python scripts/bev/build_wisar_tiles.py --out ..\\bev_dataset_wisar   # full
"""
from __future__ import annotations

import argparse
from pathlib import Path

from bordereye.ml.bev.data import wisar


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wisar-dir", required=True)
    p.add_argument("--csf-exe", required=True)
    p.add_argument("--out", required=True, help="output dataset dir")
    p.add_argument("--cell", type=float, default=0.20)
    p.add_argument("--context-m", type=float, default=18.0)
    p.add_argument("--cluster-eps-m", type=float, default=12.0)
    p.add_argument("--max-window-m", type=float, default=80.0)
    p.add_argument("--split", default="train")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all")
    p.add_argument("--frames", default="", help="comma-separated frame ids")
    return p.parse_args()


def main():
    a = parse_args()
    frames = ({f.strip() for f in a.frames.split(",") if f.strip()}
              if a.frames.strip() else None)
    wisar.generate(
        Path(a.wisar_dir), Path(a.out), Path(a.csf_exe),
        cell=a.cell, context_m=a.context_m, cluster_eps_m=a.cluster_eps_m,
        max_window_m=a.max_window_m, split=a.split, frames=frames,
        max_frames=a.max_frames)


if __name__ == "__main__":
    main()
