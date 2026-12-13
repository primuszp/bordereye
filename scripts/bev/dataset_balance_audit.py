"""Standalone Audit a built BEV dataset for split balance and fp_mask/seg_mask coverage.

Answers two release-gating questions per source and split:

1. Balance — how are vehicles distributed over tiles? Flags test tiles with
   zero or very few vehicles, and reports whether the train/test vehicle
   density is proportionate.
2. Mask coverage — fp_mask is built by clipping seg_mask to the (pseudo) OBBs,
   so vehicle evidence outside every box is dropped from the footprint target.
   This tool measures the dropped fraction and counts seg components that have
   NO fp coverage at all (vehicles the mask teacher missed entirely).

Example:
  python scripts/bev/dataset_balance_audit.py --dataset-dir bordereye_lib/data/bev_dataset_v7
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

from bordereye.ml.bev.data.tooling import (
    OUTPUT_DIR,
    add_tile_args,
    iter_tiles,
    load_npz,
    resolve_dataset_dir,
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_tile_args(p)
    p.add_argument("--out", default=str(OUTPUT_DIR / "audits" / "dataset_balance_audit.csv"))
    p.add_argument("--min-test-boxes", type=int, default=3,
                   help="test tiles with fewer total boxes than this are flagged")
    p.add_argument("--min-comp-px", type=int, default=25,
                   help="ignore seg components smaller than this (noise) when "
                        "counting uncovered vehicles; 25 px = 1 m^2 at 0.2 m cells")
    return p.parse_args()


def audit_tile(path: Path, min_comp_px: int) -> dict:
    with load_npz(path) as d:
        source = str(d["source"]) if "source" in d else "unknown"
        split = path.parent.name if path.parent.name in ("train", "test") else (
            str(d["source_split"]) if "source_split" in d else "train")
        n_valid = len(d["boxes_valid"]) if "boxes_valid" in d else 0
        n_pseudo = len(d["boxes_pseudo"]) if "boxes_pseudo" in d else 0
        seg = d["seg_mask"].astype(bool) if "seg_mask" in d else None
        fp = d["fp_mask"].astype(bool) if "fp_mask" in d else None
        cell = float(d["cell"]) if "cell" in d else 0.2

    row = {
        "tile": path.name, "source": source, "split": split,
        "boxes_valid": n_valid, "boxes_pseudo": n_pseudo,
        "boxes_total": n_valid + n_pseudo,
        "seg_px": 0, "fp_px": 0, "seg_covered_px": 0,
        "seg_coverage": 1.0,
        "seg_components": 0, "uncovered_components": 0,
        "uncovered_area_m2": 0.0,
    }
    if seg is None or not seg.any():
        return row
    row["seg_px"] = int(seg.sum())
    if fp is None:
        fp = np.zeros_like(seg)
    row["fp_px"] = int(fp.sum())
    # Dilate fp by 2 px before intersecting: fp is deliberately clipped to the
    # strict OBB and eroded 1 px, so a thin sliver of seg just outside the box
    # boundary is expected, not a missed vehicle.
    fp_dil = ndi.binary_dilation(fp, iterations=2) if fp.any() else fp
    covered = seg & fp_dil
    row["seg_covered_px"] = int(covered.sum())
    row["seg_coverage"] = row["seg_covered_px"] / max(row["seg_px"], 1)

    # Vehicle-evidence components with zero fp coverage = teacher misses that
    # also vanish from the footprint training target.
    labels, n_lab = ndi.label(ndi.binary_closing(seg, iterations=2))
    n_comp = 0
    n_uncov = 0
    uncov_px = 0
    for lab in range(1, n_lab + 1):
        m = labels == lab
        area = int(m.sum())
        if area < min_comp_px:
            continue
        n_comp += 1
        if not (m & fp_dil).any():
            n_uncov += 1
            uncov_px += area
    row["seg_components"] = n_comp
    row["uncovered_components"] = n_uncov
    row["uncovered_area_m2"] = round(uncov_px * cell * cell, 2)
    return row


def main():
    args = parse_args()
    paths = iter_tiles(resolve_dataset_dir(args.dataset_dir),
                       sources=args.sources, splits=args.splits,
                       max_tiles=args.max_tiles)
    rows = []
    for i, p in enumerate(paths, 1):
        rows.append(audit_tile(p, args.min_comp_px))
        if i % 50 == 0:
            print(f"  {i}/{len(paths)} tiles", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}\n")

    def _fmt_group(sel: list[dict]) -> str:
        boxes = np.array([r["boxes_total"] for r in sel])
        cov = np.array([r["seg_coverage"] for r in sel if r["seg_px"] > 0])
        uncov = sum(r["uncovered_components"] for r in sel)
        comps = sum(r["seg_components"] for r in sel)
        empty = int((boxes == 0).sum())
        return (f"tiles={len(sel):4d} empty={empty:3d} "
                f"boxes/tile median={np.median(boxes) if len(boxes) else 0:6.1f} "
                f"mean={boxes.mean() if len(boxes) else 0:6.1f} "
                f"seg_coverage mean={cov.mean() if len(cov) else 1:5.3f} "
                f"min={cov.min() if len(cov) else 1:5.3f} "
                f"uncovered_comps={uncov}/{max(comps, 1)}")

    print(f"{'source/split':22s} summary")
    sources = sorted({r["source"] for r in rows})
    for src in sources:
        for split in ("train", "test"):
            sel = [r for r in rows if r["source"] == src and r["split"] == split]
            if sel:
                print(f"{src + '/' + split:22s} {_fmt_group(sel)}")

    flagged = [r for r in rows
               if r["split"] == "test" and r["boxes_total"] < args.min_test_boxes]
    if flagged:
        print(f"\nFLAGGED test tiles (< {args.min_test_boxes} boxes):")
        for r in flagged:
            print(f"  {r['source']:8s} {r['tile']:36s} boxes={r['boxes_total']} "
                  f"seg_px={r['seg_px']}")
    worst = sorted((r for r in rows if r["seg_px"] > 0), key=lambda r: r["seg_coverage"])[:12]
    print("\nWorst fp/seg coverage tiles:")
    for r in worst:
        print(f"  {r['source']:8s} {r['split']:5s} {r['tile']:36s} "
              f"coverage={r['seg_coverage']:.3f} uncovered={r['uncovered_components']}"
              f"/{r['seg_components']} ({r['uncovered_area_m2']:.1f} m2)")


if __name__ == "__main__":
    main()
