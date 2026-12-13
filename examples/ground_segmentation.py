"""Classify ground points without pre-existing LAS class labels."""
from __future__ import annotations

import numpy as np

from bordereye import progressive_ground_dtm, segment_ground

rng = np.random.default_rng(42)
x, y = np.meshgrid(np.arange(0.0, 30.0, 0.25), np.arange(0.0, 30.0, 0.25))
points = np.column_stack((x.ravel(), y.ravel(), (0.08 * x + 0.03 * y).ravel()))
points[:, 2] += rng.normal(0.0, 0.015, len(points))

# Simulate a building footprint where only elevated returns are visible.
building = (
    (points[:, 0] >= 10.0)
    & (points[:, 0] <= 15.0)
    & (points[:, 1] >= 10.0)
    & (points[:, 1] <= 15.0)
)
points[building, 2] += 3.0

ground, mask = segment_ground(points, cell_size=0.5, max_window_size=8.0)
dtm = progressive_ground_dtm(points, cell_size=0.5, max_window_size=8.0)
print(f"ground: {len(ground):,}; off-ground: {np.count_nonzero(~mask):,}")
print(f"DTM shape: {dtm.shape}; elevation range: {dtm.mean.min():.2f}..{dtm.mean.max():.2f} m")
