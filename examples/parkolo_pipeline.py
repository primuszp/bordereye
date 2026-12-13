"""End-to-end object extraction pipeline on the jeli_parkolo parking-lot scan.

The full bordereye workflow in one script:
  1. DTM from the ground-classified points (0.5 m raster, per-cell minimum)
  2. pit filtering + hole filling (Delaunay interpolation)
  3. terrain normalisation: subtract ground elevation from every point (HAG)
  4. height-band filter: keep points 0.25 m - 3.0 m above the terrain
  5. Fast Euclidean Clustering of the remaining object points
  5b. shape-guided cluster refinement: chained clusters (low convex-hull /
      OBB area ratio) are recursively split along their principal axes
  6. gravity-aligned 3D OBB fit on every cluster
  7. crop the original cloud with each 3D OBB and save one LAS per scene,
     cluster id stored in point_source_id
  8. publication-quality overview figure

Outputs (in examples/../output/):
  parkolo_objects.las   — cropped object points, point_source_id = cluster id
  parkolo_pipeline.png  — 4-panel overview
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from matplotlib.patches import Polygon as MplPolygon

from bordereye import (
    build_dtm,
    fec_cluster_labels,
    fill_nodata,
    height_above_ground,
    oriented_bounding_box_3d,
    pit_filter,
    read_las_full,
    refine_cluster_labels,
    write_las,
)
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("parkolo_pipeline")

t_start = time.perf_counter()


def stage(msg: str) -> None:
    print(f"[{time.perf_counter() - t_start:6.2f} s] {msg}")


# ── 1-2. Terrain model: ground points -> pit filter -> hole filling ──────────
data = read_las_full(data_file("jeli_parkolo.las"))
xyz, cls = data["xyz"], data["classification"]
stage(f"loaded {len(xyz):,} points ({int((cls == 2).sum()):,} ground)")

# Data hygiene: drop absurd elevations (this scan contains a few z=0 returns)
ground = xyz[cls == 2]
z_lo, z_hi = np.percentile(ground[:, 2], [0.1, 99.9])
ground = ground[(ground[:, 2] > z_lo - 5.0) & (ground[:, 2] < z_hi + 5.0)]

dtm_raw = build_dtm(ground, cell_size=0.5)
dtm = fill_nodata(pit_filter(dtm_raw, kernel_size=3), stat="mean")
n_holes = int(np.isnan(dtm_raw.mean).sum() - np.isnan(dtm.mean).sum())
stage(f"DTM {dtm.height}x{dtm.width} @ 0.5 m, {n_holes:,} hole cells filled")

# ── 3. Terrain normalisation (HAG) ────────────────────────────────────────────
hag = height_above_ground(xyz, dtm, terrain_stat="mean")
stage("height above ground computed for every point")

# ── 4. Height-band filter: 0.25 m < HAG < 3.0 m ──────────────────────────────
band_mask = np.isfinite(hag) & (hag > 0.25) & (hag < 3.0)
band_xyz = xyz[band_mask]                      # original world coordinates
band_hag = hag[band_mask]
band_norm = band_xyz.copy()
band_norm[:, 2] = band_hag                     # terrain-normalised cloud
stage(f"{len(band_xyz):,} points in the 0.25-3.0 m band")

# ── 5. FEC clustering ─────────────────────────────────────────────────────────
labels, n_clusters = fec_cluster_labels(band_norm, radius=0.35, min_cluster_size=150)
stage(f"FEC: {n_clusters} clusters")

# ── 5b. Shape-guided refinement ───────────────────────────────────────────────
# Euclidean clustering chains touching objects together. Split every cluster
# whose convex hull fills its OBB loosely (< 75%); pass max_width= to also cut
# side-by-side vehicle pairs at their spatial gap.
labels = refine_cluster_labels(band_norm, labels, min_rectangularity=0.75)
n_clusters = int(labels.max())
stage(f"refined to {n_clusters} clusters (chained clusters split)")

# ── 6-7. 3D OBB per cluster + crop + save ─────────────────────────────────────
instance_id = np.zeros(len(band_xyz), dtype=np.uint16)
obbs = []
for cid in range(1, n_clusters + 1):
    members = labels == cid
    obb = oriented_bounding_box_3d(band_norm[members])
    inside = obb.contains(band_norm, margin=0.05)   # crop by the 3D box
    obbs.append(obb)
    instance_id[inside & (instance_id == 0)] = cid

kept = instance_id > 0
write_las(
    OUT_DIR / "parkolo_objects.las",
    band_xyz[kept],                                # original world Z
    classification=cls[band_mask][kept],
    point_source_id=instance_id[kept],
)
stage(f"saved {int(kept.sum()):,} OBB-cropped points -> parkolo_objects.las")

print("\nLargest clusters:")
sizes = np.bincount(instance_id, minlength=n_clusters + 1)[1:]
for cid in np.argsort(sizes)[::-1][:8] + 1:
    o = obbs[cid - 1]
    print(f"  #{cid:3d}: {sizes[cid - 1]:6d} pts, "
          f"L={o.length:5.2f} W={o.width:5.2f} H={o.height:4.2f} m, "
          f"yaw={o.rotation_deg:6.1f} deg")

# ── 8. Overview figure ────────────────────────────────────────────────────────
plt.rcParams.update({"font.size": 9, "axes.titlesize": 11})
fig = plt.figure(figsize=(18, 14))
extent = [*dtm.bounds[::2], *dtm.bounds[1::2]]     # (minx, maxx, miny, maxy)
extent = [dtm.bounds[0], dtm.bounds[2], dtm.bounds[1], dtm.bounds[3]]

# (a) hillshaded DTM
ax = fig.add_subplot(2, 2, 1)
ls = LightSource(azdeg=315, altdeg=45)
z1, z99 = np.nanpercentile(dtm.mean, [1, 99])   # robust colour range
shaded = ls.shade(np.nan_to_num(np.clip(dtm.mean, z1, z99), nan=z1),
                  cmap=plt.cm.terrain, vert_exag=8, vmin=z1, vmax=z99,
                  dx=dtm.cell_size[0], dy=dtm.cell_size[1], blend_mode="soft")
ax.imshow(shaded, extent=extent)
ax.set_title(f"(a) DTM 0.5 m, pit-filtered + hole-filled ({n_holes:,} cells)")
ax.set_aspect("equal")

# (b) HAG band, top view
ax = fig.add_subplot(2, 2, 2)
sub = slice(None, None, max(1, len(band_norm) // 400_000))
sc = ax.scatter(band_norm[sub, 0], band_norm[sub, 1], c=band_norm[sub, 2],
                cmap="viridis", s=0.6, linewidths=0, vmin=0.25, vmax=3.0)
ax.set_title("(b) 0.25-3.0 m height band (colour = HAG)")
ax.set_aspect("equal")
fig.colorbar(sc, ax=ax, shrink=0.8, label="HAG (m)")

# (c) clusters + OBB footprints
ax = fig.add_subplot(2, 2, 3)
noise = labels == 0
ax.scatter(band_norm[noise, 0], band_norm[noise, 1], s=0.4, c="0.88", linewidths=0)
shown = ~noise
ax.scatter(band_norm[shown, 0], band_norm[shown, 1], s=0.6,
           c=labels[shown] % 20, cmap="tab20", linewidths=0)
for cid, o in enumerate(obbs, start=1):
    ax.add_patch(MplPolygon(o.vertices[:4, :2], closed=True,
                            fill=False, ec="black", lw=0.8))
    if sizes[cid - 1] > 2000:
        ax.annotate(f"{o.length:.1f}x{o.width:.1f}", o.center[:2],
                    ha="center", fontsize=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75))
ax.set_title(f"(c) {n_clusters} FEC clusters with fitted 3D OBB footprints")
ax.set_aspect("equal")

# (d) 3D view with OBB wireframes
ax = fig.add_subplot(2, 2, 4, projection="3d")
sub3 = slice(None, None, max(1, int(kept.sum()) // 120_000))
ax.scatter(band_norm[kept][sub3, 0], band_norm[kept][sub3, 1],
           band_norm[kept][sub3, 2], c=instance_id[kept][sub3] % 20,
           cmap="tab20", s=0.5, linewidths=0)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0),
         (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
for o in obbs:
    for i, j in EDGES:
        ax.plot(*zip(o.vertices[i], o.vertices[j], strict=True), c="black", lw=0.5)
span = np.ptp(band_norm[kept][:, :3], axis=0)
ax.set_box_aspect(span)
ax.set_zlim(0, 4)
ax.view_init(elev=55, azim=-60)
ax.set_title("(d) OBB-cropped objects (terrain-normalised Z)")

plt.tight_layout()
plt.savefig(OUT_DIR / "parkolo_pipeline.png", dpi=150)
stage("figure saved -> parkolo_pipeline.png")
plt.show()
