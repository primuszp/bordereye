"""Fast Euclidean Clustering (FEC) on off-ground points.

Modernised port of samples/efec.py and samples/cluster.py: the hand-rolled
KDTree region growing is replaced by bordereye.fec_cluster.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bordereye import fec_cluster_labels, read_las
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("fec_clustering")

cloud = read_las(data_file("jeli_cars_off_ground.las"))
print(f"{len(cloud):,} off-ground points")

labels, n_clusters = fec_cluster_labels(
    cloud, radius=0.5, min_cluster_size=100, max_neighbors=50
)
noise = int((labels == 0).sum())
print(f"{n_clusters} clusters, {noise:,} noise points")
for cid in range(1, n_clusters + 1):
    pts = cloud[labels == cid]
    ext = pts.max(axis=0) - pts.min(axis=0)
    print(f"  cluster {cid}: {len(pts):5d} pts, extent "
          f"{ext[0]:.1f} x {ext[1]:.1f} x {ext[2]:.1f} m")

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")
shown = labels > 0
ax.scatter(*cloud[shown].T, c=labels[shown], cmap="tab20", s=2, marker="o")
ax.scatter(*cloud[~shown].T, c="0.8", s=1, marker=".")
ax.set_box_aspect(np.ptp(cloud, axis=0))
ax.set_title(f"FEC clustering: {n_clusters} clusters")
plt.tight_layout()
plt.savefig(OUT_DIR / "fec_clustering.png", dpi=150)
plt.show()
