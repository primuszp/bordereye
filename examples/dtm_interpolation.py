"""DTM building, pit filtering, and nodata interpolation.

Modernised port of samples/dempy4-6.py: rasterisation, median pit removal,
and hole filling are one-liners with RasterGrid + raster_ops.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from bordereye import RasterGrid, fill_nodata, fill_nodata_nn, pit_filter, read_las
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("dtm_interpolation")

ground = read_las(data_file("jeli_ground_mini.las"))
raster = RasterGrid.from_point_cloud(ground, cell_size=1.0)
print(f"raster {raster.height} x {raster.width}, "
      f"{raster.occupied_count:,} occupied cells")

smoothed = pit_filter(raster, kernel_size=3)          # median pit/spike removal
filled_nn = fill_nodata_nn(smoothed, stat="mean")     # fast nearest-neighbour
filled_lin = fill_nodata(smoothed, stat="mean")       # Delaunay (slower, smoother)

vmin, vmax = np.nanpercentile(raster.mean, [2, 98])
fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharex=True, sharey=True)
for ax, (title, grid) in zip(axes, [
    ("raw mean-Z", raster),
    ("pit-filtered", smoothed),
    ("fill_nodata_nn", filled_nn),
    ("fill_nodata (Delaunay)", filled_lin),
], strict=True):
    im = ax.imshow(grid.mean, cmap="terrain", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
fig.colorbar(im, ax=axes, shrink=0.8, label="elevation (m)")
plt.savefig(OUT_DIR / "dtm_interpolation.png", dpi=150, bbox_inches="tight")
plt.show()
