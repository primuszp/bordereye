"""Generate raster CNN input channels for the DALESObjects test tile.

Pipeline
--------
1.  Read the DALES PLY (x, y, z, intensity, sem_class, ins_class).
2.  Build a DTM (digital terrain model) from the ground-classified points
    (sem_class == 1) at a 0.2 m cell size and fill the gaps.
3.  Subtract the DTM from *every* point -> normalised Height-Above-Ground (HAG)
    point cloud.  All raster channels below are derived from this cloud.
4.  Produce a stack of raster channels using a variety of convolution
    techniques (Gaussian smoothing, Sobel gradient, Laplacian-of-Gaussian,
    local-variance roughness, ...) plus a data-gap / hole-detection channel
    (using bordereye.find_raster_holes).  These are meant to feed a CNN that
    predicts semantic + instance segmentation.
5.  Save the channels as a normalised float32 .npy stack and render a
    professional multi-panel PNG overview, plus per-channel PNGs.

The script only depends on bordereye_lib, numpy, scipy and matplotlib.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import scipy.ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource

# --- bordereye_lib import -------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bordereye import (
    RasterGrid,
    fill_nodata_nn,
    find_raster_holes,
    height_above_ground,
    read_dales_ply,
)
from bordereye.paths import datasets_root

# --- configuration --------------------------------------------------------
PLY_PATH = datasets_root() / "DALESObjects" / "test" / "5080_54400_new.ply"
OUT_DIR = Path(__file__).resolve().parent / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CELL_SIZE = 0.20            # m
GROUND_CLASS = 1           # DALESObjects: 1 == ground
HOLE_MIN_CELLS = int(2.0 / CELL_SIZE)   # ignore holes smaller than ~2 m extent


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================================
# 1. read + 2. DTM + 3. HAG point cloud
# =========================================================================
log(f"Reading {PLY_PATH.name} ...")
rec = read_dales_ply(PLY_PATH)
xyz = np.column_stack((rec["x"], rec["y"], rec["z"])).astype(np.float64)
sem = rec["sem_class"]
log(f"  {len(xyz):,} points  bbox x[{xyz[:,0].min():.1f},{xyz[:,0].max():.1f}] "
    f"y[{xyz[:,1].min():.1f},{xyz[:,1].max():.1f}] z[{xyz[:,2].min():.1f},{xyz[:,2].max():.1f}]")

ground = xyz[sem == GROUND_CLASS]
log(f"  {len(ground):,} ground points -> building DTM @ {CELL_SIZE} m")

# Build DTM on the full tile extent so the raster grid matches every channel.
bounds = (xyz[:, 0].min(), xyz[:, 1].min(), xyz[:, 0].max(), xyz[:, 1].max())
dtm_raw = RasterGrid.from_point_cloud(ground, cell_size=CELL_SIZE, bounds=bounds)
# Conservative minimum ground height per cell.
dtm_min = RasterGrid.from_dense(
    dtm_raw.to_dense("min"), cell_size=dtm_raw.cell_size, origin=dtm_raw.origin
)

# --- detect DTM holes BEFORE filling -> binary mask (1 = data gap) --------
H_dtm, W_dtm = dtm_min.shape
dtm_holes = find_raster_holes(dtm_min, stat="min", min_cells=HOLE_MIN_CELLS, snap_edge=True)
hole_binary = np.zeros((H_dtm, W_dtm), dtype=np.float32)
for hole in dtm_holes:
    rc = hole.cells                       # (n, 2) -> (row, col) image coords
    hole_binary[rc[:, 0], rc[:, 1]] = 1.0
log(f"  {len(dtm_holes)} DTM holes (>= {HOLE_MIN_CELLS} cells) -> binary mask")

# Now fill the DTM gaps for the height-above-ground computation.
dtm = fill_nodata_nn(dtm_min, stat="mean")
log(f"  DTM grid {dtm.shape} (HxW), origin {dtm.origin}")

# Subtract the DTM from every point -> HAG cloud.
hag = height_above_ground(xyz, dtm, terrain_stat="mean")
finite = np.isfinite(hag)
hag = np.clip(hag, 0.0, None)          # below-ground noise -> 0
hag_xyz = np.column_stack((xyz[finite, 0], xyz[finite, 1], hag[finite]))
log(f"  HAG cloud: {len(hag_xyz):,} points, hag range [0, {hag_xyz[:,2].max():.1f}] m")


# =========================================================================
# 4. raster channels from the HAG cloud
# =========================================================================
# Base rasters on the SAME grid (bounds) as the DTM.
hag_max = RasterGrid.from_point_cloud(hag_xyz, cell_size=CELL_SIZE, bounds=bounds)
H, W = hag_max.shape
log(f"  Base raster {H}x{W}")

surf = hag_max.to_dense("max")          # tallest return per cell (object surface)
hag_lo = hag_max.to_dense("min")        # lowest return per cell
occupied = hag_max.to_dense("count") > 0

# Fill empty cells for the convolution stack (so kernels do not bleed NaN).
surf_filled = fill_nodata_nn(
    RasterGrid.from_dense(surf, cell_size=hag_max.cell_size, origin=hag_max.origin),
    stat="mean",
).to_dense("mean")
surf_filled = np.nan_to_num(surf_filled, nan=0.0)

# vehicle scale in cells (~ 2-5 m objects)
veh_cells = round(4.0 / CELL_SIZE)   # ~20 cells / 4 m structuring element

channels: dict[str, np.ndarray] = {}

# --- (a) raw normalised height surface (nDSM) ----------------------------
channels["HAG surface"] = surf_filled

# --- (b) Gaussian smoothing (low-pass convolution) -----------------------
channels["Gaussian smooth (sigma=1)"] = ndi.gaussian_filter(surf_filled, sigma=1.0)

# --- (c) Sobel gradient magnitude (edge / object boundary) ---------------
gx = ndi.sobel(surf_filled, axis=1)
gy = ndi.sobel(surf_filled, axis=0)
channels["Sobel gradient magnitude"] = np.hypot(gx, gy)

# --- (d) Laplacian of Gaussian (blob / step response) --------------------
channels["Laplacian of Gaussian"] = ndi.gaussian_laplace(surf_filled, sigma=1.5)

# --- (e) local roughness: std via box convolution ------------------------
#     var = E[x^2] - E[x]^2 over a sliding window (uniform_filter == box conv)
win = 5
local_mean = ndi.uniform_filter(surf_filled, size=win)
local_sqr = ndi.uniform_filter(surf_filled ** 2, size=win)
roughness = np.sqrt(np.clip(local_sqr - local_mean ** 2, 0.0, None))
channels["Local roughness (std 5x5)"] = roughness

# --- (f) white top-hat: compact objects raised above local surroundings --
#     opening with a SE larger than a vehicle removes it; tophat keeps it.
#     Strong, sensor-independent response for cars/trucks against ground.
channels["White top-hat (vehicle scale)"] = ndi.white_tophat(
    surf_filled, size=veh_cells
)

# --- (g) Difference of Gaussians: multi-scale blob detector --------------
dog = ndi.gaussian_filter(surf_filled, 1.0) - ndi.gaussian_filter(surf_filled, 4.0)
channels["Difference of Gaussians"] = dog

# --- (h) vertical relief per cell (max - min HAG) ------------------------
#     thickness of returns in a cell: thin (roof/ground) vs bulky (tree/car).
relief = np.where(occupied, surf - hag_lo, 0.0)
channels["Vertical relief (max-min)"] = np.nan_to_num(relief, nan=0.0)

# --- (i) DTM slope (terrain gradient, sensor independent) ----------------
dtm_dense_for_slope = dtm.to_dense("mean")
sgx = ndi.sobel(dtm_dense_for_slope, axis=1) / (8.0 * CELL_SIZE)
sgy = ndi.sobel(dtm_dense_for_slope, axis=0) / (8.0 * CELL_SIZE)
channels["DTM slope"] = np.hypot(sgx, sgy)

# --- (j) hole / data-gap detection (binary, from DTM before filling) -----
#     1 = data gap in the terrain model, 0 = covered.  See hole_binary above.
channels["DTM holes (binary)"] = hole_binary
log(f"  {len(channels)} channels built")


# =========================================================================
# 5a. normalised float32 stack for the CNN
# =========================================================================
def norm01(a: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(a, nan=0.0).astype(np.float32)
    uniq = np.unique(a)
    if len(uniq) <= 2:  # already binary / constant: leave as-is
        return a
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


names = list(channels.keys())
stack = np.stack([norm01(channels[n]) for n in names], axis=0)  # (C, H, W)
np.save(OUT_DIR / "cnn_channels.npy", stack)
with open(OUT_DIR / "cnn_channels.txt", "w", encoding="utf-8") as f:
    f.write(f"shape (C,H,W) = {stack.shape}\n")
    f.write(f"cell_size = {CELL_SIZE} m\n")
    f.write(f"origin (x,y) = {tuple(hag_max.origin)}\n")
    for i, n in enumerate(names):
        f.write(f"  channel {i}: {n}\n")
log(f"Saved CNN stack {stack.shape} -> {OUT_DIR / 'cnn_channels.npy'}")


# =========================================================================
# 5b. professional multi-panel overview PNG
# =========================================================================
plt.rcParams.update({
    "figure.facecolor": "#10131a",
    "axes.facecolor": "#10131a",
    "text.color": "#e8eaf0",
    "axes.titlecolor": "#e8eaf0",
    "axes.edgecolor": "#3a3f4b",
    "font.family": "DejaVu Sans",
})

extent = (hag_max.origin[0], hag_max.origin[0] + W * CELL_SIZE,
          hag_max.origin[1], hag_max.origin[1] + H * CELL_SIZE)

panel_cmaps = {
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

n_panels = len(names) + 1   # + hillshade context panel
cols = 4
rows = int(np.ceil(n_panels / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.0 * rows))
axes = axes.ravel()

# context panel: DTM hillshade
ls = LightSource(azdeg=315, altdeg=45)
dtm_dense = dtm.to_dense("mean")
hs = ls.hillshade(np.nan_to_num(dtm_dense, nan=np.nanmin(dtm_dense)),
                  vert_exag=2.0, dx=CELL_SIZE, dy=CELL_SIZE)
ax0 = axes[0]
ax0.imshow(hs, cmap="gray", extent=extent, origin="upper")
ax0.set_title("DTM hillshade (terrain context)", fontsize=12, fontweight="bold")
ax0.set_xlabel("X [m]")
ax0.set_ylabel("Y [m]")

for k, n in enumerate(names, start=1):
    ax = axes[k]
    data = norm01(channels[n])
    im = ax.imshow(data, cmap=panel_cmaps.get(n, "viridis"),
                   extent=extent, origin="upper")
    ax.set_title(n, fontsize=12, fontweight="bold")
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=8, colors="#e8eaf0")

for k in range(n_panels, len(axes)):
    axes[k].axis("off")

fig.suptitle(
    f"CNN input channels — DALESObjects {PLY_PATH.stem}  "
    f"(cell {CELL_SIZE} m, {H}x{W} px)",
    fontsize=16, fontweight="bold", y=0.995,
)
fig.tight_layout(rect=(0, 0, 1, 0.98))
overview = OUT_DIR / "cnn_channels_overview.png"
fig.savefig(overview, dpi=150, facecolor=fig.get_facecolor())
plt.close(fig)
log(f"Saved overview -> {overview}")

# =========================================================================
# 5c. per-channel PNGs (full resolution, no axes)
# =========================================================================
for n in names:
    data = norm01(channels[n])
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(data, cmap=panel_cmaps.get(n, "viridis"), origin="upper")
    ax.axis("off")
    fname = OUT_DIR / ("channel_" + n.split("(")[0].strip()
                       .lower().replace(" ", "_").replace("/", "") + ".png")
    fig.savefig(fname, dpi=150, bbox_inches="tight", pad_inches=0,
                facecolor="#10131a")
    plt.close(fig)
log(f"Saved {len(names)} per-channel PNGs -> {OUT_DIR}")
log("Done.")
