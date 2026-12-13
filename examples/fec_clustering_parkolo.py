"""FEC clustering of off-ground objects in the jeli_parkolo parking-lot scan.

Full pipeline on a raw classified scan:
  1. DTM from the ground-classified points (class 2)
  2. height-above-ground band filter (0.3-3.5 m: vehicles, poles, shrubs)
  3. voxel downsample to tame the 11.7M-point cloud
  4. Fast Euclidean Clustering on the remaining object points

See fec_clustering.py for the minimal version on pre-filtered points.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bordereye import (
    build_dtm,
    fec_cluster_labels,
    fill_nodata_nn,
    filter_by_height_above_ground,
    read_las_full,
    voxel_downsample,
)
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("fec_clustering_parkolo")

data = read_las_full(data_file("jeli_parkolo.las"))
xyz, cls = data["xyz"], data["classification"]
print(f"{len(xyz):,} points ({int((cls == 2).sum()):,} ground-classified)")

# 1) DTM from ground points, holes filled by nearest neighbour
dtm = fill_nodata_nn(build_dtm(xyz[cls == 2], cell_size=0.5), stat="min")

# 2) keep the vehicle-height band above the terrain
band, _ = filter_by_height_above_ground(xyz, dtm, min_height=0.3, max_height=3.5)
print(f"{len(band):,} points in the 0.3-3.5 m HAG band")

# 3) thin to one centroid per 10 cm voxel (FEC input)
pts = voxel_downsample(band, voxel_size=0.1)
print(f"{len(pts):,} points after 0.1 m voxel downsampling")

# 4) cluster
t0 = time.perf_counter()
labels, n_clusters = fec_cluster_labels(pts, radius=0.4, min_cluster_size=80)
print(f"{n_clusters} clusters in {time.perf_counter() - t0:.2f} s")

sizes = np.bincount(labels)[1:]
for cid in np.argsort(sizes)[::-1][:10] + 1:
    ext = np.ptp(pts[labels == cid], axis=0)
    print(f"  cluster {cid}: {sizes[cid - 1]:6d} pts, "
          f"{ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:4.1f} m")

# ── Visualisation ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharex=True, sharey=True)
axes[0].scatter(xyz[cls == 2][::50, 0], xyz[cls == 2][::50, 1],
                s=0.5, c="0.85", linewidths=0)
axes[0].scatter(band[:, 0], band[:, 1], s=0.5, c=band[:, 2],
                cmap="viridis", linewidths=0)
axes[0].set_title("Off-ground band (0.3-3.5 m HAG)")

shown = labels > 0
axes[1].scatter(pts[~shown, 0], pts[~shown, 1], s=0.5, c="0.85", linewidths=0)
axes[1].scatter(pts[shown, 0], pts[shown, 1], s=1.5,
                c=labels[shown] % 20, cmap="tab20", linewidths=0)
axes[1].set_title(f"FEC clusters ({n_clusters})")
for ax in axes:
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig(OUT_DIR / "fec_clustering_parkolo.png", dpi=150)
plt.show()
