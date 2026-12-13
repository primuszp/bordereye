from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import RasterGrid, VoxelGrid, voxel_downsample


def best_elapsed(label, fn, repeats=5):
    """Run a stable best-of-N micro-benchmark and return the last result."""
    best = float("inf")
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - t0)
    print(f"{label}: {best:.4f}s")
    return result


def aggregation_megabytes(grid):
    aggregation = grid.aggregation
    arrays = (
        aggregation.coords,
        aggregation.count,
        aggregation.minimum,
        aggregation.maximum,
        aggregation.mean,
        aggregation.linear_index,
    )
    return sum(array.nbytes for array in arrays if array is not None) / 1_000_000


rng = np.random.default_rng(42)
points = rng.random((1_000_000, 3)) * np.array([1000.0, 1000.0, 40.0])

raster = best_elapsed("Raster build", lambda: RasterGrid.from_point_cloud(points, cell_size=1.0))
best_elapsed("Raster sample 100k cold", lambda: raster.sample(points[:100_000], "mean"), 1)
best_elapsed("Raster sample 100k warm", lambda: raster.sample(points[:100_000], "mean"))
best_elapsed("Raster dense count", lambda: raster.to_dense("count"))
best_elapsed("Raster components", lambda: raster.connected_components(min_size=3))

voxel = best_elapsed(
    "Voxel build",
    lambda: VoxelGrid.from_point_cloud(points, voxel_size=(2.0, 2.0, 2.0)),
)
best_elapsed("Voxel sample 100k cold", lambda: voxel.sample(points[:100_000], "mean"), 1)
best_elapsed("Voxel sample 100k warm", lambda: voxel.sample(points[:100_000], "mean"))
best_elapsed("Voxel dense count", lambda: voxel.to_dense("count"))
best_elapsed("Voxel downsample", lambda: voxel_downsample(points, (2.0, 2.0, 2.0)))

print(f"Raster occupied cells: {raster.occupied_count:,}")
print(f"Voxel occupied cells:  {voxel.occupied_count:,}")
print(f"Raster sparse storage: {aggregation_megabytes(raster):.1f} MB")
print(f"Voxel sparse storage:  {aggregation_megabytes(voxel):.1f} MB")
