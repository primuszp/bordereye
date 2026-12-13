"""Fit canonical 2-D, gravity-aligned 3-D, and free 3-D boxes."""
from __future__ import annotations

import numpy as np

from bordereye import fit_box

rng = np.random.default_rng(42)
local = rng.uniform([-2.5, -1.0, 0.0], [2.5, 1.0, 1.6], (5_000, 3))
angle = np.deg2rad(32.0)
rotation = np.array(
    [[np.cos(angle), -np.sin(angle), 0.0],
     [np.sin(angle), np.cos(angle), 0.0],
     [0.0, 0.0, 1.0]]
)
points = local @ rotation.T + np.array([650_000.0, 240_000.0, 120.0])

# Exact minimum-area footprint. Angle is the long axis in [0, 180) degrees.
footprint = fit_box(points, method="obb")
# Gravity-aligned vehicle/building box: optimized XY footprint plus Z extent.
gravity_box = fit_box(points, method="obb3d")
# Fully free 3-D orientation. Use max_face_orientations=None for exhaustive mode.
free_box = fit_box(points, method="mvbb", max_face_orientations=32)

print(footprint.length, footprint.width, footprint.rotation_deg)
print(gravity_box.length, gravity_box.width, gravity_box.height, gravity_box.volume)
print(free_box.length, free_box.width, free_box.height, free_box.volume)
print(f"all points enclosed: {free_box.contains(points, margin=1e-9).all()}")
