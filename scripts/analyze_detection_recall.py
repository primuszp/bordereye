"""Detection recall: do hole/blob candidates actually find the vehicles?

For each tile, every real (PLY) / derived (LAS) car & truck instance is checked
against the hole/blob candidates:

  detected@any      = some candidate's dominant instance is this one (coverage>0)
  detected@accepted = some candidate matched it AND passed the dataset thresholds
  by source         = was it found via a hole candidate / a blob candidate

Reports per-class recall so we can see if e.g. trucks are missed more than cars.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import (
    CandidateConfig,
    DbscanConfig,
    MatchConfig,
    detect_candidates,
    diagnose_candidates,
    load_tile_las,
    load_tile_ply,
)
from bordereye.paths import datasets_root
from bordereye.vehicle_pipeline import CLASS_NAMES, VEHICLE_CLASSES

ROOTS = {"las": datasets_root() / "DALES", "ply": datasets_root() / "DALESObjects"}
DEFAULT_TILES = ["5080_54400", "5080_54470"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs="+", choices=["las", "ply"], default=["las", "ply"])
    p.add_argument("--split", default="test")
    p.add_argument("--tiles", nargs="+", default=DEFAULT_TILES)
    p.add_argument("--purity-min", type=float, default=0.7)
    p.add_argument("--coverage-min", type=float, default=0.5)
    p.add_argument("--min-points", type=int, default=20)
    return p.parse_args()


def tile_path(source: str, split: str, tile: str) -> Path:
    root = ROOTS[source] / split
    return root / (f"{tile}.las" if source == "las" else f"{tile}_new.ply")


def analyze(tile_obj, diags) -> dict:
    sem, inst = tile_obj.sem_class, tile_obj.instance_id
    # real instance set with class
    inst_class: dict[int, str] = {}
    for iid in np.unique(inst[inst > 0]):
        sm = sem[inst == iid]
        c = int(np.bincount(sm[sm > 0]).argmax()) if np.any(sm > 0) else 0
        if c in VEHICLE_CLASSES:
            inst_class[int(iid)] = CLASS_NAMES[c]

    best_cov: dict[int, float] = defaultdict(float)
    accepted_hit: set[int] = set()
    src_hit: dict[int, set[str]] = defaultdict(set)
    for d in diags:
        if d.inst_id == 0:
            continue
        best_cov[d.inst_id] = max(best_cov[d.inst_id], d.coverage)
        src_hit[d.inst_id].add(d.source)
        if d.accepted:
            accepted_hit.add(d.inst_id)

    out: dict[str, dict] = {}
    for cls in ("car", "truck"):
        ids = [i for i, c in inst_class.items() if c == cls]
        n = len(ids)
        any_hit = sum(1 for i in ids if best_cov.get(i, 0) > 0)
        acc = sum(1 for i in ids if i in accepted_hit)
        by_hole = sum(1 for i in ids if "hole" in src_hit.get(i, ()))
        by_blob = sum(1 for i in ids if "blob" in src_hit.get(i, ()))
        missed = [i for i in ids if best_cov.get(i, 0) == 0]
        out[cls] = dict(n=n, any_hit=any_hit, accepted=acc,
                        by_hole=by_hole, by_blob=by_blob, missed=len(missed))
    return out


def main() -> None:
    args = parse_args()
    match_cfg = MatchConfig(purity_min=args.purity_min, coverage_min=args.coverage_min,
                            min_points=args.min_points)
    cand_cfg = CandidateConfig()
    dbscan = DbscanConfig(eps=0.5, min_samples=6, min_cluster_points=10)

    for source in args.source:
        print(f"\n========== source={source} ==========")
        for tile in args.tiles:
            path = tile_path(source, args.split, tile)
            if not path.exists():
                print(f"[skip] {tile}: {path} not found")
                continue
            tobj = (load_tile_ply(path, args.split) if source == "ply"
                    else load_tile_las(path, args.split, dbscan=dbscan))
            cands = detect_candidates(tobj, cand_cfg)
            diags, _ = diagnose_candidates(tobj, cands, match_cfg)
            stats = analyze(tobj, diags)
            print(f"\n{tile}  (candidates={len(cands)})")
            for cls in ("car", "truck"):
                s = stats[cls]
                if s["n"] == 0:
                    continue
                rec_any = 100 * s["any_hit"] / s["n"]
                rec_acc = 100 * s["accepted"] / s["n"]
                print(f"  {cls:5s} n={s['n']:4d}  "
                      f"found@any={s['any_hit']:4d} ({rec_any:5.1f}%)  "
                      f"found@accepted={s['accepted']:4d} ({rec_acc:5.1f}%)  "
                      f"via_hole={s['by_hole']}  via_blob={s['by_blob']}  "
                      f"missed={s['missed']}")


if __name__ == "__main__":
    main()
