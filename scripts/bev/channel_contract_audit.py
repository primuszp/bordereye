"""Standalone Audit stored v7 channels against the current deterministic reconstruction.

This tool is read-only. It measures binary IoU for ``veh_width_hole`` and
reports builder-version metadata, making incompatible historical/new channel
contracts visible before datasets are mixed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from bordereye.ml.bev.data.bev_channels import (
    CHANNEL_BUILDER_VERSION,
    WIDTH_HOLE_VERSION,
    width_gated_holes,
)
from bordereye.ml.bev.data.tooling import iter_tiles, resolve_dataset_dir, source_from_filename


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--splits", default="train,test")
    parser.add_argument("--sources", default="synth,synthsparse,wisar")
    parser.add_argument("--max-per-source", type=int, default=4)
    parser.add_argument("--min-width-iou", type=float, default=0.0,
                        help="return failure when mean IoU is below this value")
    return parser.parse_args()


def audit_tile(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        names = [str(x) for x in data["channel_names"].tolist()]
        result = {
            "path": path,
            "source": str(data["source"]),
            "builder": (str(data["channel_builder_version"])
                        if "channel_builder_version" in data else "historical_unversioned"),
        }
        if "veh_width_hole" not in names or "ground_shadow" not in names:
            result["width_iou"] = None
            return result
        stored = data["channels"][names.index("veh_width_hole")] > 0.5
        rebuilt = width_gated_holes(
            data["channels"][names.index("ground_shadow")], float(data["cell"])
        ) > 0.5
    union = int((stored | rebuilt).sum())
    result["width_iou"] = float((stored & rebuilt).sum() / max(union, 1))
    return result


def main() -> int:
    args = parse_args()
    dataset = resolve_dataset_dir(args.dataset_dir)
    sources = {item.strip() for item in args.sources.split(",") if item.strip()}
    splits = {item.strip() for item in args.splits.split(",") if item.strip()}
    selected, counts = [], Counter()
    for path in iter_tiles(dataset, splits=splits):
        source = source_from_filename(path)
        if source in sources and counts[source] < args.max_per_source:
            selected.append(path)
            counts[source] += 1
    rows = [audit_tile(path) for path in selected]
    print(f"current builder: {CHANNEL_BUILDER_VERSION}; width: {WIDTH_HOLE_VERSION}")
    for source in sorted(sources):
        values = [row["width_iou"] for row in rows
                  if row["source"] == source and row["width_iou"] is not None]
        builders = Counter(row["builder"] for row in rows if row["source"] == source)
        mean = float(np.mean(values)) if values else float("nan")
        print(f"{source:12s} tiles={len(values):3d} width_iou={mean:.4f} builders={dict(builders)}")
        if values and mean < args.min_width_iou:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
