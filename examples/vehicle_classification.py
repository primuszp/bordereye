"""Cluster off-ground points and classify each cluster as a vehicle type.

Modernised port of samples/car_box_class: FEC clustering + OBB dimensions +
the rule-based classify_vehicle() registry replace the hand-tuned decision
tree of the prototype.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bordereye import (
    CandidateFeatures,
    classify_vehicle_name,
    fec_cluster_labels,
    read_las,
    rectangularity_2d,
)
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("vehicle_classification")


cloud = read_las(data_file("jeli_cars_off_ground.las"))
labels, n_clusters = fec_cluster_labels(cloud, radius=0.5, min_cluster_size=100)
print(f"{n_clusters} clusters from {len(cloud):,} points")

fig, ax = plt.subplots(figsize=(10, 10))
ax.set_aspect("equal")
ax.scatter(cloud[:, 0], cloud[:, 1], s=1, c="0.8")

for cid in range(1, n_clusters + 1):
    pts = cloud[labels == cid]
    rectangularity, obb = rectangularity_2d(pts[:, :2])
    height = float(np.ptp(pts[:, 2]))
    volume = obb.area * max(height, 1e-9)
    features = CandidateFeatures(
        length=obb.length,
        width=obb.width,
        height=height,
        elongatedness=obb.length / max(obb.width, 1e-9),
        rectangularity=rectangularity,
        compactness=1.0,
        point_density=len(pts) / volume,
        aspect_hw=height / max(obb.width, 1e-9),
        footprint_area=obb.area,
        volume=volume,
    )
    name = classify_vehicle_name(features) or "unknown"
    print(f"  cluster {cid}: L={obb.length:5.2f} W={obb.width:5.2f} "
          f"H={height:5.2f} m -> {name}")

    ax.scatter(pts[:, 0], pts[:, 1], s=2)
    poly = np.vstack([obb.vertices, obb.vertices[0]])
    ax.plot(poly[:, 0], poly[:, 1], "k-", lw=1)
    ax.annotate(name, obb.center, ha="center", fontsize=8,
                bbox=dict(boxstyle="round", fc="yellow", alpha=0.7))

ax.set_title("Rule-based vehicle classification (FEC clusters + OBB)")
plt.tight_layout()
plt.savefig(OUT_DIR / "vehicle_classification.png", dpi=150)
plt.show()
