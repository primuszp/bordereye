"""Debug rasters: hole-OBB vs blob-OBB vs real instance-OBB + IoU overlap.

Processes a couple of tiles per source and writes one debug PNG per tile
showing, on the same canvas:

  * real/derived instance OBBs (car=blue, truck=red, translucent fill)
  * hole-derived candidate OBBs (orange)
  * blob-derived candidate OBBs (green)
  * the OBB IoU value written at each matched candidate (zoom in to read)
  * solid outline = accepted into the dataset, dashed = rejected

Run:
  python debug_vehicle_tiles.py                 # 2 tiles for both las+ply
  python debug_vehicle_tiles.py --source ply --tiles 5080_54400 5080_54470
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import (
    CandidateConfig,
    DbscanConfig,
    MatchConfig,
    detect_candidates,
    diagnose_candidates,
    load_tile_las,
    load_tile_ply,
    plot_candidate_debug,
)
from bordereye.paths import datasets_root, output_root

ROOTS = {"las": datasets_root() / "DALES", "ply": datasets_root() / "DALESObjects"}
DEFAULT_TILES = ["5080_54400", "5080_54470"]   # both exist in the test split


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", choices=["las", "ply"], default=["las", "ply"])
    p.add_argument("--split", default="test")
    p.add_argument("--tiles", nargs="+", default=DEFAULT_TILES)
    p.add_argument("--out-dir", default=str(output_root() / "debug_obb"))
    p.add_argument("--purity-min", type=float, default=0.7)
    p.add_argument("--coverage-min", type=float, default=0.5)
    p.add_argument("--min-points", type=int, default=20)
    p.add_argument("--iou-min", type=float, default=0.0)
    p.add_argument("--dpi", type=int, default=260)
    p.add_argument("--zoom", nargs=4, type=float, default=None,
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="Render a zoomed crop instead of the full tile (world coords).")
    p.add_argument("--iou-fontsize", type=float, default=4.0)
    return p.parse_args()


def tile_path(source: str, split: str, tile: str) -> Path:
    root = ROOTS[source] / split
    return root / (f"{tile}.las" if source == "las" else f"{tile}_new.ply")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    match_cfg = MatchConfig(purity_min=args.purity_min, coverage_min=args.coverage_min,
                            min_points=args.min_points, iou_min=args.iou_min)
    cand_cfg = CandidateConfig()
    dbscan = DbscanConfig(eps=0.5, min_samples=6, min_cluster_points=10)

    for source in args.source:
        for tile in args.tiles:
            path = tile_path(source, args.split, tile)
            if not path.exists():
                print(f"[skip] {source} {tile}: not found ({path})")
                continue
            tile_obj = (load_tile_ply(path, args.split) if source == "ply"
                        else load_tile_las(path, args.split, dbscan=dbscan))
            cands = detect_candidates(tile_obj, cand_cfg)
            diags, instance_obbs = diagnose_candidates(tile_obj, cands, match_cfg)

            hole = [(d.cand_corners, d.iou, d.accepted) for d in diags if d.source == "hole"]
            blob = [(d.cand_corners, d.iou, d.accepted) for d in diags if d.source == "blob"]
            acc = sum(1 for d in diags if d.accepted)
            suffix = "_zoom" if args.zoom else ""
            png = out_dir / f"{source}_{tile}_debug{suffix}.png"
            xlim = (args.zoom[0], args.zoom[2]) if args.zoom else None
            ylim = (args.zoom[1], args.zoom[3]) if args.zoom else None
            plot_candidate_debug(
                png, instance_obbs=instance_obbs, hole_obbs=hole, blob_obbs=blob,
                dpi=args.dpi, iou_fontsize=args.iou_fontsize, xlim=xlim, ylim=ylim,
                title=f"{source}:{args.split}/{tile}  inst={len(instance_obbs)} "
                      f"hole={len(hole)} blob={len(blob)} accepted={acc}",
            )
            print(f"[{source}] {tile}: inst={len(instance_obbs)} hole={len(hole)} "
                  f"blob={len(blob)} accepted={acc} -> {png}", flush=True)


if __name__ == "__main__":
    main()
