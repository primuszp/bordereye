"""Standalone Seed label-editor sidecars with the model's novel detections for review.

Reads the per-source ``novel_candidates.csv`` files of an eval run, filters
them (score, segmentation OBB support), drops candidates that overlap an
existing label, and appends the survivors to the tile's edit sidecar
(``<dataset>/_edits/<split>/<tile>.npz``) with a distinctive low
``boxes_pseudo_score`` (--proposal-score, default 0.25). In the editor the
proposals therefore show up alongside the existing labels; delete the wrong
ones, keep/adjust the real cars, save — apply_edits bakes the result as
usual. Until reviewed, the low score also keeps their training weight soft.

Existing sidecars are merged, never overwritten: current sidecar (or tile)
boxes always survive unchanged.

Run:
  python scripts/bev/export_novel_to_edits.py --eval-dir output/eval/all_sources_big_12ch_scratch
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from bordereye.geometry import polygon_iou
from bordereye.ml.bev.core.nn_contract import box_corners
from bordereye.ml.bev.data.paths import output_root
from bordereye.ml.bev.data.tooling import load_npz, resolve_dataset_dir


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir",
                   default="output/eval/all_sources_big_12ch_scratch",
                   help="eval run directory containing <source>/novel_candidates.csv")
    p.add_argument("--dataset-dir", default="")
    p.add_argument("--sources", default="yuto,eclair,isprs")
    p.add_argument("--min-score", type=float, default=0.30)
    p.add_argument("--min-seg-support", type=float, default=0.50)
    p.add_argument("--max-per-tile", type=int, default=250)
    p.add_argument("--dedup-iou", type=float, default=0.20,
                   help="drop a proposal if it overlaps an existing label or an "
                        "already accepted proposal above this rotated IoU")
    p.add_argument("--proposal-score", type=float, default=0.25)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _verts(b):
    return box_corners(b[0], b[1], b[2], b[3], np.deg2rad(b[4]))


def _iou_max(box, other_verts):
    if not other_verts:
        return 0.0
    v = _verts(box)
    return max(polygon_iou(v, ov) for ov in other_verts)


def main():
    args = parse_args()
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    eval_dir = Path(args.eval_dir)
    if not eval_dir.is_absolute():
        eval_dir = output_root() / eval_dir

    rows_by_tile: dict[str, list[dict]] = defaultdict(list)
    for src in (s.strip() for s in args.sources.split(",") if s.strip()):
        csv_path = eval_dir / src / "novel_candidates.csv"
        if not csv_path.exists():
            print(f"[skip] no novel CSV for {src}: {csv_path}")
            continue
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                if float(r["score"]) < args.min_score:
                    continue
                if float(r.get("seg_obb_support", 1.0)) < args.min_seg_support:
                    continue
                rows_by_tile[r["tile"]].append(r)

    total_added = tiles_touched = total_skipped_dup = 0
    for tile_stem, rows in sorted(rows_by_tile.items()):
        split = rows[0]["split"]
        tile_path = dataset_dir / split / f"{tile_stem}.npz"
        if not tile_path.exists():
            print(f"[skip] tile missing: {tile_path.name}")
            continue
        sidecar = dataset_dir / "_edits" / split / f"{tile_stem}.npz"

        d = load_npz(tile_path)
        origin = np.asarray(d["origin"], np.float64)
        if sidecar.exists():
            with np.load(sidecar, allow_pickle=False) as e:
                base = np.asarray(e["boxes_pseudo"], np.float32).reshape(-1, 7)
                base_scores = (np.asarray(e["boxes_pseudo_score"], np.float32)
                               if "boxes_pseudo_score" in e
                               else np.ones(len(base), np.float32))
        else:
            base = np.asarray(d["boxes_pseudo"], np.float32).reshape(-1, 7)
            base_scores = (np.asarray(d["boxes_pseudo_score"], np.float32)
                           if "boxes_pseudo_score" in d
                           else np.ones(len(base), np.float32))
        ignore = np.asarray(d["boxes_ignore"], np.float32).reshape(-1, 7)

        existing = [_verts(b) for b in base] + [_verts(b) for b in ignore]
        rows.sort(key=lambda r: -float(r["score"]))
        accepted = []
        for r in rows[: args.max_per_tile * 3]:
            box = (origin[0] + float(r["cx"]), origin[1] + float(r["cy"]),
                   float(r["L"]), float(r["W"]),
                   float(np.rad2deg(float(r["theta_rad"]))) % 180.0,
                   float(r.get("z", 1.0)), float(r.get("height", 1.5)))
            if _iou_max(box, existing) >= args.dedup_iou:
                total_skipped_dup += 1
                continue
            accepted.append(box)
            existing.append(_verts(box))
            if len(accepted) >= args.max_per_tile:
                break
        if not accepted:
            continue
        tiles_touched += 1
        total_added += len(accepted)
        if args.dry_run:
            print(f"[dry] {tile_stem}: +{len(accepted)} proposals "
                  f"(existing {len(base)})")
            continue
        new_boxes = np.concatenate(
            [base, np.asarray(accepted, np.float32).reshape(-1, 7)], axis=0)
        new_scores = np.concatenate(
            [base_scores, np.full(len(accepted), args.proposal_score, np.float32)])
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sidecar, boxes_pseudo=new_boxes,
                            boxes_pseudo_score=new_scores,
                            label_source="human_edit_pending")
        print(f"{tile_stem}: +{len(accepted)} proposals -> {sidecar.name} "
              f"(existing {len(base)})")

    print(f"\ntiles touched: {tiles_touched}  proposals added: {total_added}  "
          f"skipped as duplicate/overlap: {total_skipped_dup}")
    if not args.dry_run and tiles_touched:
        print("Review them in the label editor, then run "
              "bordereye.ml.bev.label_editor.apply_edits to bake accepted boxes.")


if __name__ == "__main__":
    main()
