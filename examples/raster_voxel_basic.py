from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import RasterGrid, VoxelGrid, extract_raster_candidates, extract_voxel_candidates

points = np.array(
    [
        [0.1, 0.1, 1.0],
        [0.2, 0.2, 3.0],
        [1.1, 0.1, 5.0],
        [1.1, 0.1, 7.0],
        [0.1, 1.1, 2.0],
    ],
    dtype=float,
)

raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
voxel = VoxelGrid.from_point_cloud(points, voxel_size=1.0)

print("Raster mean")
print(raster.mean)
print("Raster count")
print(raster.count)

print("Voxel occupied centers + mean value")
print(voxel.voxel_centers("mean"))

print("Raster candidates")
for candidate in extract_raster_candidates(raster, diagonal=True):
    print(candidate.id, candidate.source, candidate.dimensions, candidate.point_count)

print("Voxel candidates")
for candidate in extract_voxel_candidates(voxel, diagonal=True):
    print(candidate.id, candidate.source, candidate.dimensions, candidate.point_count)
