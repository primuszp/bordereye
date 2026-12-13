"""Build and query exact sparse voxel statistics at multiple resolutions."""
from __future__ import annotations

import numpy as np

from bordereye import voxel_hierarchy

rng = np.random.default_rng(42)
points = rng.random((100_000, 3)) * np.array([100.0, 100.0, 20.0])
hierarchy = voxel_hierarchy(points, voxel_size=0.25)

for level, grid in enumerate(hierarchy.levels):
    print(level, grid.voxel_size[0], grid.occupied_count)

coarse = hierarchy.level_for_size(4.0)
selection = hierarchy.query_box((20.0, 20.0, 0.0), (30.0, 30.0, 10.0), level=coarse)
print(f"selected {len(selection)} level-{coarse} voxels")
