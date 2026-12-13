"""Bake label-editor sidecars into their dataset tiles.

The editor saves corrections to small ``<dataset>/_edits/<split>/<tile>.npz``
sidecars (instant — no channel recompression). This tool folds each sidecar
into its tile once: replaces ``boxes_pseudo`` / ``boxes_pseudo_score``,
rebuilds ``fp_mask`` (solid fill for the airborne weak sources), stamps
``label_source='human_edited'``, and resaves the tile (the one slow
recompress). Applied sidecars move to ``_edits_applied/`` unless --keep.

Run before the next training / relabel round:
  python -m bordereye.ml.bev.label_editor.apply_edits --dataset-dir bordereye_lib/data/bev_dataset_v7
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from bordereye.ml.bev.core.footprint_masks import fp_mask_from_boxes

SOLID_FILL_SOURCES = {"yuto", "eclair", "isprs"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--split", default="",
                   help="optional split under _edits to apply, e.g. train or test")
    p.add_argument("--keep", action="store_true",
                   help="keep sidecars in place instead of moving to _edits_applied")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def apply_one(tile_path: Path, sidecar: Path) -> dict:
    with np.load(sidecar, allow_pickle=False) as e:
        boxes = e["boxes_pseudo"].astype(np.float32)
        scores = (e["boxes_pseudo_score"].astype(np.float32)
                  if "boxes_pseudo_score" in e else np.ones(len(boxes), np.float32))
        target = str(e["box_target"]) if "box_target" in e else "pseudo"
        reconstructed = (e["reconstructed_fp_mask"].astype(np.uint8)
                         if "reconstructed_fp_mask" in e else None)
    with np.load(tile_path, allow_pickle=False) as d:
        payload = {k: d[k] for k in d.files}
    origin = payload["origin"].astype(np.float64)
    cell = float(payload["cell"])
    source = str(payload["source"]) if "source" in payload else tile_path.name.split("_")[0]
    seg = payload["seg_mask"].astype(np.uint8)

    if target == "valid":
        # Hand-GT sources (DALES/WiSAR): bake into boxes_valid + the 'boxes'
        # backward-compat alias; footprint target follows the GT boxes.
        payload["boxes_valid"] = boxes
        payload["boxes"] = boxes
    else:
        payload["boxes_pseudo"] = boxes
        payload["boxes_pseudo_score"] = scores
    box_fp = fp_mask_from_boxes(
        seg, boxes, origin, cell,
        solid_fill=source in SOLID_FILL_SOURCES).astype(np.uint8)
    if reconstructed is not None and reconstructed.shape == seg.shape:
        # Respect box edits/deletions: reconstructed evidence is accepted only
        # inside the final reviewed boxes. Original seg evidence inside those
        # boxes is retained even if the automatic reconstruction missed it.
        payload["fp_mask"] = ((reconstructed.astype(bool) | seg.astype(bool))
                              & box_fp.astype(bool)).astype(np.uint8)
        payload["fp_mask_source"] = np.str_("multicue_reconstructed_human_reviewed")
    else:
        payload["fp_mask"] = box_fp
    payload["label_source"] = np.str_("human_edited")

    tmp = tile_path.with_name(tile_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(tile_path)
    return {"source": source, "boxes": len(boxes)}


def main():
    args = parse_args()
    ds = Path(args.dataset_dir)
    edits_root = ds / "_edits"
    if args.split:
        edit_scan_root = edits_root / args.split
        sidecars = sorted(edit_scan_root.rglob("*.npz")) if edit_scan_root.exists() else []
    else:
        sidecars = sorted(edits_root.rglob("*.npz")) if edits_root.exists() else []
    sidecars = [s for s in sidecars if not s.name.endswith(".tmp.npz")]
    if not sidecars:
        print(f"no sidecars under {edits_root}")
        return
    print(f"applying {len(sidecars)} edited tile(s) -> {ds}")
    t0 = time.perf_counter()
    counts: dict = {}
    for i, sc in enumerate(sidecars, 1):
        rel = sc.relative_to(edits_root)
        tile_path = ds / rel
        if not tile_path.exists():
            print(f"  SKIP {rel}: tile missing")
            continue
        if args.dry_run:
            print(f"  would apply {rel}")
            continue
        stats = apply_one(tile_path, sc)
        counts[stats["source"]] = counts.get(stats["source"], 0) + 1
        if not args.keep:
            dest = ds / "_edits_applied" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            sc.replace(dest)
        print(f"  [{i}/{len(sidecars)}] {rel}: {stats['boxes']} boxes", flush=True)
    print(f"done in {time.perf_counter() - t0:.0f}s  "
          + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
