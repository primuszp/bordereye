import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import ERMapper, RasterGrid, find_raster_holes, read_las, save_holes_shapefile
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("grid_hole")

cloud = read_las(data_file("jeli_ground_mini.las"))
raster = RasterGrid.from_point_cloud(cloud, cell_size=0.20)
ERMapper().write(OUT_DIR / "jeli_ground_mini.ers", raster)

holes = find_raster_holes(raster, min_cells=int(10 / 0.20), snap_edge=True)
save_holes_shapefile(holes, OUT_DIR / "holes.shp")

fig, ax = plt.subplots()
ax.imshow(raster.mean, cmap="terrain")
for hole in holes:
    ax.add_patch(Polygon(hole.hull_pixels, closed=True, fill=False, edgecolor="r"))
plt.title("DTM holes")
plt.show()
