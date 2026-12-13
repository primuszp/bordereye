"""Standalone Record per-tile vehicle counts into <dataset>/tile_manifest.csv.

WHY: training must weight tiles by VEHICLE count, not tile count — a DALES tile
holds ~275 vehicles while a small WiSAR scene holds ~2, so equal per-tile
sampling starves the dense sources of signal (and vice versa). This manifest
persists the counts so the rationale and the numbers are not lost; regenerate
it whenever tiles are added/mosaicked/relabelled.

Columns: split, source, tile, n_valid, n_pseudo, n_vehicles, h_px, w_px, mpx.

Run:
  python scripts/bev/tile_manifest.py                 # default dataset (v7)
  python scripts/bev/tile_manifest.py --dataset-dir ..\\bev_dataset_v7
"""
from __future__ import annotations

import argparse
import csv

import numpy as np

from bordereye.ml.bev.data.tooling import iter_tiles, resolve_dataset_dir, source_from_filename


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", default="")
    p.add_argument("--out", default="", help="CSV path; default <dataset>/tile_manifest.csv")
    return p.parse_args()


def main():
    a = parse_args()
    dataset_dir = resolve_dataset_dir(a.dataset_dir)
    out = a.out or str(dataset_dir / "tile_manifest.csv")

    rows = []
    per_source: dict[str, dict] = {}
    for split in ("train", "test"):
        for p in iter_tiles(dataset_dir, splits={split}):
            src = source_from_filename(p)
            with np.load(p, allow_pickle=False) as d:
                nv = len(d["boxes_valid"]) if "boxes_valid" in d else 0
                nps = len(d["boxes_pseudo"]) if "boxes_pseudo" in d else 0
                h, w = (int(d["shape"][0]), int(d["shape"][1])) if "shape" in d \
                    else d["channels"].shape[1:]
            nveh = nv + nps
            rows.append({"split": split, "source": src, "tile": p.name,
                         "n_valid": nv, "n_pseudo": nps, "n_vehicles": nveh,
                         "h_px": h, "w_px": w, "mpx": round(h * w / 1e6, 3)})
            s = per_source.setdefault((split, src), {"tiles": 0, "veh": 0, "mpx": 0.0})
            s["tiles"] += 1
            s["veh"] += nveh
            s["mpx"] += h * w / 1e6

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} tiles -> {out}\n")
    print(f"{'split/source':22s} {'tiles':>7} {'vehicles':>9} {'veh/tile':>9} {'mpx/tile':>9}")
    for (split, src), s in sorted(per_source.items()):
        print(f"{split+'/'+src:22s} {s['tiles']:>7} {s['veh']:>9} "
              f"{s['veh']/max(s['tiles'],1):>9.1f} {s['mpx']/max(s['tiles'],1):>9.2f}")


if __name__ == "__main__":
    main()
