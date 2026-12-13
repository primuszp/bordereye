"""Fit OBBs to car/truck instances, overlay them on the CNN channels and
analyse which channel gives the strongest signal for vehicle bounding boxes.

Steps
-----
1.  Read the DALES PLY and select car (sem_class==3) and truck (sem_class==4)
    points, grouped by instance id (ins_class).
2.  Fit a 2-D oriented bounding box (bordereye.oriented_bounding_box_2d) to
    each instance's XY footprint.
3.  Load the normalised CNN channel stack produced by make_cnn_channels.py.
4.  Rasterise the OBB footprints into a vehicle mask and, per channel, compare
    the in-OBB pixel distribution against the background -> contrast / d-prime,
    to rank which layer responds most strongly to vehicles.
5.  Render the channels with OBB overlays + a bar-chart of the ranking.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage as _ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bordereye import oriented_bounding_box_2d, read_dales_ply
from bordereye.paths import datasets_root

PLY_PATH = datasets_root() / "DALESObjects" / "test" / "5080_54400_new.ply"
OUT_DIR = Path(__file__).resolve().parent / "output"

CELL_SIZE = 0.20
ORIGIN = np.array([0.0, 0.0])         # matches make_cnn_channels.py (tile min)
CAR_CLASS, TRUCK_CLASS = 3, 4
MIN_INSTANCE_PTS = 20                 # skip tiny / noise instances


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# --- load channel stack + names ------------------------------------------
stack = np.load(OUT_DIR / "cnn_channels.npy")          # (C, H, W), normalised
names: list[str] = []
for line in (OUT_DIR / "cnn_channels.txt").read_text(encoding="utf-8").splitlines():
    if line.strip().startswith("channel "):
        names.append(line.split(":", 1)[1].strip())
C, H, W = stack.shape
log(f"Loaded channel stack {stack.shape}: {names}")


# --- read vehicle points + group by instance ----------------------------
rec = read_dales_ply(PLY_PATH)
sem = rec["sem_class"]
ins = rec["ins_class"]
xy = np.column_stack((rec["x"], rec["y"])).astype(np.float64)

obbs = []   # (vertices, kind)
for cls, kind in ((CAR_CLASS, "car"), (TRUCK_CLASS, "truck")):
    m = sem == cls
    inst_ids = ins[m]
    pts = xy[m]
    for iid in np.unique(inst_ids):
        sel = pts[inst_ids == iid]
        if len(sel) < MIN_INSTANCE_PTS:
            continue
        obb = oriented_bounding_box_2d(sel)
        obbs.append((obb, kind))

n_car = sum(1 for _, k in obbs if k == "car")
n_truck = sum(1 for _, k in obbs if k == "truck")
log(f"Fitted {len(obbs)} OBBs ({n_car} cars, {n_truck} trucks)")


# --- rasterise OBB footprints into a vehicle mask ------------------------
def world_to_rc(verts: np.ndarray) -> np.ndarray:
    cols = (verts[:, 0] - ORIGIN[0]) / CELL_SIZE
    rows = (H - 1) - (verts[:, 1] - ORIGIN[1]) / CELL_SIZE
    return np.column_stack((cols, rows))

veh_mask = np.zeros((H, W), dtype=bool)
for obb, _ in obbs:
    rc = world_to_rc(obb.vertices)
    c0 = max(int(np.floor(rc[:, 0].min())), 0)
    c1 = min(int(np.ceil(rc[:, 0].max())) + 1, W)
    r0 = max(int(np.floor(rc[:, 1].min())), 0)
    r1 = min(int(np.ceil(rc[:, 1].max())) + 1, H)
    if c1 <= c0 or r1 <= r0:
        continue
    cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    grid_pts = np.column_stack((cc.ravel() + 0.5, rr.ravel() + 0.5))
    inside = MplPath(rc).contains_points(grid_pts)
    flat_idx = (rr.ravel()[inside]) * W + cc.ravel()[inside]
    np.put(veh_mask, flat_idx, True)

n_veh_px = int(veh_mask.sum())
log(f"Vehicle mask: {n_veh_px:,} px ({100*n_veh_px/(H*W):.2f}% of tile)")


# --- per-channel signal analysis -----------------------------------------
bg_mask = ~veh_mask
rows = []
for i, name in enumerate(names):
    ch = stack[i].astype(np.float64)
    inside = ch[veh_mask]
    outside = ch[bg_mask]
    mu_in, mu_out = inside.mean(), outside.mean()
    sd_in, sd_out = inside.std(), outside.std()
    pooled = np.sqrt(0.5 * (sd_in ** 2 + sd_out ** 2)) + 1e-9
    dprime = (mu_in - mu_out) / pooled        # separability (can be negative)
    rows.append((name, mu_in, mu_out, abs(dprime), dprime))

# --- local contrast: vehicle vs immediate surrounding halo ---------------
# A detector keys off how an object stands out from its *local* neighbourhood,
# not from the global background (which here is inflated by buildings/trees).
halo = _ndi.binary_dilation(veh_mask, iterations=round(1.5 / CELL_SIZE))
halo &= ~_ndi.binary_dilation(veh_mask, iterations=2)   # ring, excluding OBB edge
local_rows = []
for i, name in enumerate(names):
    ch = stack[i].astype(np.float64)
    contrast = ch[veh_mask].mean() - ch[halo].mean()     # signed local contrast
    local_rows.append((name, abs(contrast), contrast))
local_lookup = {r[0]: r[2] for r in local_rows}

rows.sort(key=lambda r: r[3], reverse=True)
log("Channel ranking by |d'| (vehicle vs GLOBAL background separability):")
print(f"  {'channel':<28} {'mean_in':>8} {'mean_bg':>8} {'d-prime':>8}")
for name, mi, mo, _, dp in rows:
    print(f"  {name:<28} {mi:8.3f} {mo:8.3f} {dp:8.3f}")

local_rows.sort(key=lambda r: r[1], reverse=True)
log("Channel ranking by LOCAL contrast (vehicle vs 1.5 m surrounding halo):")
print(f"  {'channel':<28} {'local_contrast':>14}")
for name, _, c in local_rows:
    print(f"  {name:<28} {c:14.3f}")

with open(OUT_DIR / "vehicle_obb_analysis.txt", "w", encoding="utf-8") as f:
    f.write(f"OBBs: {len(obbs)} ({n_car} cars, {n_truck} trucks)\n")
    f.write(f"vehicle mask px: {n_veh_px}\n\n")
    f.write("=== Global separability (vehicle vs whole-tile background) ===\n")
    f.write(f"{'channel':<28} {'mean_in':>8} {'mean_bg':>8} {'d-prime':>8}\n")
    for name, mi, mo, _, dp in rows:
        f.write(f"{name:<28} {mi:8.3f} {mo:8.3f} {dp:8.3f}\n")
    f.write("\n=== Local contrast (vehicle vs 1.5 m surrounding halo) ===\n")
    f.write(f"{'channel':<28} {'local_contrast':>14}\n")
    for name, _, c in local_rows:
        f.write(f"{name:<28} {c:14.3f}\n")


# =========================================================================
# visualisation: channels with OBB overlay
# =========================================================================
plt.rcParams.update({
    "figure.facecolor": "#10131a", "axes.facecolor": "#10131a",
    "text.color": "#e8eaf0", "axes.titlecolor": "#e8eaf0",
    "axes.edgecolor": "#3a3f4b", "font.family": "DejaVu Sans",
})
extent = (ORIGIN[0], ORIGIN[0] + W * CELL_SIZE, ORIGIN[1], ORIGIN[1] + H * CELL_SIZE)
cmap_by_name = {
    "HAG surface": "viridis",
    "Gaussian smooth (sigma=1)": "viridis",
    "Sobel gradient magnitude": "inferno",
    "Laplacian of Gaussian": "coolwarm",
    "Local roughness (std 5x5)": "cividis",
    "White top-hat (vehicle scale)": "magma",
    "Difference of Gaussians": "coolwarm",
    "Vertical relief (max-min)": "plasma",
    "DTM slope": "cividis",
    "DTM holes (binary)": "gray",
}
cmaps = [cmap_by_name.get(n, "viridis") for n in names]

cols = 4
rows_n = int(np.ceil(C / cols))
fig, axes = plt.subplots(rows_n, cols, figsize=(5.2 * cols, 5.0 * rows_n))
axes = axes.ravel()
dprime_lookup = {r[0]: r[4] for r in rows}
for i, name in enumerate(names):
    ax = axes[i]
    ax.imshow(stack[i], cmap=cmaps[i % len(cmaps)], extent=extent, origin="upper")
    for obb, kind in obbs:
        col = "#00e5ff" if kind == "car" else "#ff4081"
        v = np.vstack((obb.vertices, obb.vertices[0]))
        ax.add_patch(Polygon(v[:-1], closed=True, fill=False,
                             edgecolor=col, linewidth=0.6))
    ax.set_title(f"{name}\n|d'| vehicle vs bg = {abs(dprime_lookup[name]):.2f}",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
for k in range(C, len(axes)):
    axes[k].axis("off")
fig.suptitle("Vehicle OBBs over CNN channels  (cyan=car, pink=truck)",
             fontsize=16, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(OUT_DIR / "vehicle_obb_channels.png", dpi=150,
            facecolor=fig.get_facecolor())
plt.close(fig)
log(f"Saved -> {OUT_DIR / 'vehicle_obb_channels.png'}")

# --- zoom crop on a dense vehicle area + ranking bar chart ---------------
fig, (axc, axb) = plt.subplots(1, 2, figsize=(16, 7),
                               gridspec_kw={"width_ratios": [1, 1]})
# pick the highest local-contrast channel (detector-relevant) for the zoom
best_idx = names.index(local_rows[0][0])
# crop window around the centroid of all OBB centres
centres = np.array([obb.center for obb, _ in obbs])
cx, cy = centres.mean(axis=0)
half = 60.0  # m
def w2c(x): return int((x - ORIGIN[0]) / CELL_SIZE)
def w2r(y): return int((H - 1) - (y - ORIGIN[1]) / CELL_SIZE)
c0, c1 = max(w2c(cx - half), 0), min(w2c(cx + half), W)
r1c, r0c = min(w2r(cy - half), H), max(w2r(cy + half), 0)
crop = stack[best_idx][r0c:r1c, c0:c1]
crop_ext = (ORIGIN[0] + c0 * CELL_SIZE, ORIGIN[0] + c1 * CELL_SIZE,
            ORIGIN[1] + (H - r1c) * CELL_SIZE, ORIGIN[1] + (H - r0c) * CELL_SIZE)
axc.imshow(crop, cmap=cmaps[best_idx % len(cmaps)], extent=crop_ext, origin="upper")
for obb, kind in obbs:
    if abs(obb.center[0] - cx) < half and abs(obb.center[1] - cy) < half:
        col = "#00e5ff" if kind == "car" else "#ff4081"
        axc.add_patch(Polygon(obb.vertices, closed=True, fill=False,
                              edgecolor=col, linewidth=1.5))
axc.set_title(f"Zoom: strongest channel '{local_rows[0][0]}'", fontsize=13, fontweight="bold")
axc.set_xlabel("X [m]")
axc.set_ylabel("Y [m]")

# rank by local contrast (the detector-relevant metric)
labels = [r[0] for r in local_rows]
vals = [r[1] for r in local_rows]
y = np.arange(len(labels))
bars = axb.barh(y, vals, color="#4fc3f7")
bars[0].set_color("#ffca28")
axb.set_yticks(y)
axb.set_yticklabels(labels, fontsize=10)
axb.invert_yaxis()
axb.set_xlabel("|local contrast|  (vehicle vs 1.5 m halo)")
axb.set_title("Channel ranking for vehicle OBB signal", fontsize=13, fontweight="bold")
axb.grid(axis="x", alpha=0.2)
for yi, v in zip(y, vals, strict=True):
    axb.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(OUT_DIR / "vehicle_obb_ranking.png", dpi=150,
            facecolor=fig.get_facecolor())
plt.close(fig)
log(f"Saved -> {OUT_DIR / 'vehicle_obb_ranking.png'}")
log("Done.")
