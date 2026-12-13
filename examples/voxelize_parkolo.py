"""Voxelize the jeli_parkolo parking-lot scan and visualise the voxel grid.

Demonstrates:
  * VoxelGrid.from_point_cloud — sparse 3D aggregation (count/min/max/mean)
  * voxel_downsample — one centroid per occupied voxel
  * 3D visualisation of occupied voxels coloured by height
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bordereye import VoxelGrid, read_las, voxel_downsample
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("voxelize_parkolo")

cloud = read_las(data_file("jeli_parkolo.las"))
print(f"{len(cloud):,} points, extent "
      + " x ".join(f"{e:.1f}" for e in np.ptp(cloud, axis=0)) + " m")

# ── Sparse voxel grid ────────────────────────────────────────────────────────
t0 = time.perf_counter()
grid = VoxelGrid.from_point_cloud(cloud, voxel_size=0.5)
print(f"0.5 m voxel grid: {grid.occupied_count:,} occupied voxels "
      f"of {np.prod(grid.grid_shape):,} "
      f"({time.perf_counter() - t0:.2f} s)")

# ── Voxel downsampling (centroid per voxel) ──────────────────────────────────
t0 = time.perf_counter()
centroids = voxel_downsample(cloud, voxel_size=0.5)
print(f"voxel_downsample: {len(cloud):,} -> {len(centroids):,} points "
      f"({time.perf_counter() - t0:.2f} s)")

# ── Visualisation ────────────────────────────────────────────────────────────
centers = grid.voxel_centers("mean")          # (N, 4): x, y, z-centre, mean value
counts = grid.values("count")

fig = plt.figure(figsize=(16, 7))

ax = fig.add_subplot(121, projection="3d")
sc = ax.scatter(centers[:, 0], centers[:, 1], centers[:, 2],
                c=centers[:, 2], cmap="viridis", s=1, marker="s")
ax.set_box_aspect(np.ptp(centers[:, :3], axis=0))
ax.set_title(f"Occupied voxels (0.5 m), colour = height\n{grid.occupied_count:,} voxels")
fig.colorbar(sc, ax=ax, shrink=0.6, label="Z (m)")

ax2 = fig.add_subplot(122)
sc2 = ax2.scatter(centers[:, 0], centers[:, 1], c=np.log10(counts),
                  cmap="magma", s=2, marker="s")
ax2.set_aspect("equal")
ax2.set_title("Top view, colour = log10(points per voxel column)")
fig.colorbar(sc2, ax=ax2, shrink=0.8, label="log10(count)")

plt.tight_layout()
plt.savefig(OUT_DIR / "voxelize_parkolo.png", dpi=150)
plt.show()
