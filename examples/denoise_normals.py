"""Denoise a point cloud and compute local geometric descriptors."""
from __future__ import annotations

import numpy as np

from bordereye import denoise, local_geometry, spatial_index

# A slightly noisy horizontal surface plus deliberately isolated measurements.
rng = np.random.default_rng(42)
surface = np.column_stack(
    (
        rng.uniform(0.0, 10.0, 20_000),
        rng.uniform(0.0, 10.0, 20_000),
        rng.normal(0.0, 0.01, 20_000),
    )
)
outliers = rng.uniform(20.0, 30.0, (50, 3))
points = np.vstack((surface, outliers))

# Reuse the lazily built tree when several operations target the same cloud.
index = spatial_index(points)
clean, keep = denoise(points, radius=0.15, min_neighbors=3, index=index)

# Filtering changes the point set, therefore its geometry gets a fresh index.
geometry = local_geometry(clean, neighbors=20)
print(f"kept {len(clean):,} / {len(points):,} points")
print(f"median normal: {np.median(geometry.normals, axis=0)}")
print(f"median planarity: {np.median(geometry.planarity):.3f}")
print(f"removed original indexes: {np.flatnonzero(~keep)[:10]}")
