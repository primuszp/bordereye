"""Reproducible hot-path benchmark against the legacy omnieye raster.

Run from the repository root:
    python bordereye_lib/benchmarks/compare_omnieye.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye.paths import project_root

ROOT = project_root()
# omnieye is archived reference code; both layouts are accepted.
for _legacy in (ROOT / "_archive" / "omnieye_lib", ROOT / "omnieye_lib"):
    if _legacy.is_dir():
        sys.path.insert(0, str(_legacy))
        break
else:  # pragma: no cover - benchmark-only guard
    raise SystemExit("omnieye_lib not found; the legacy comparison needs it")

from omnieye.raster import Raster
from omnieye.spatial import fec_cluster as legacy_fec_cluster
from omnieye.spatial import query_point_cloud as legacy_query_point_cloud

from bordereye import RasterGrid, VoxelGrid, fec_cluster, query_point_cloud_obb, voxel_downsample


def best_time(fn, repeats: int = 5) -> float:
    result = float("inf")
    for _ in range(repeats):
        start = perf_counter()
        fn()
        result = min(result, perf_counter() - start)
    return result


def report(name: str, border_fn, legacy_fn=None) -> None:
    border = best_time(border_fn)
    if legacy_fn is None:
        print(f"{name:28s} bordereye={border:.4f}s")
        return
    legacy = best_time(legacy_fn)
    print(f"{name:28s} bordereye={border:.4f}s omnieye={legacy:.4f}s speedup={legacy / border:.2f}x")


def main() -> None:
    rng = np.random.default_rng(42)
    points = np.empty((1_000_000, 3), dtype=np.float64)
    points[:, :2] = rng.random((len(points), 2)) * 100.0
    points[:, 2] = rng.random(len(points)) * 10.0

    report(
        "rasterize (all vs mean)",
        lambda: RasterGrid.from_point_cloud(points, 0.25),
        lambda: Raster.from_point_cloud(points, 0.25, "mean"),
    )
    report("voxelize all stats", lambda: VoxelGrid.from_point_cloud(points, 0.5))
    report("voxel downsample", lambda: voxel_downsample(points, 0.5))
    report(
        "OBB point query",
        lambda: query_point_cloud_obb(points, (50.0, 50.0, 0.0), 10.0, 20.0, 10.0, 30.0),
        lambda: legacy_query_point_cloud(points, (50.0, 50.0, 0.0), 10.0, 20.0, 10.0, 30.0),
    )
    clustered = np.vstack(
        [rng.normal((i * 3.0, 0.0, 0.0), 0.15, (500, 3)) for i in range(20)]
    )
    report(
        "FEC clustering",
        lambda: fec_cluster(clustered, 0.5, min_cluster_size=10),
        lambda: legacy_fec_cluster(clustered, 0.5, max_n=50, min_cluster_size=10),
    )


if __name__ == "__main__":
    main()
