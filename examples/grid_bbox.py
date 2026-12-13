import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import (
    RasterGrid,
    VehicleGeometryLimits,
    detect_vehicle_candidates_from_raster,
    read_las,
    save_candidates_shapefile,
)
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("grid_bbox")

cloud = read_las(data_file("jeli_ground_mini.las"))
raster = RasterGrid.from_point_cloud(cloud, cell_size=0.2)
candidates = detect_vehicle_candidates_from_raster(
    raster,
    limits=VehicleGeometryLimits(min_length=1.2, max_length=8.0, min_width=0.6, max_width=4.0),
    min_cells=5,
)
save_candidates_shapefile(candidates, OUT_DIR / "boxes.shp")

fig, ax = plt.subplots()
ax.imshow(raster.mean, cmap="terrain")
for candidate in candidates:
    if candidate.obb_2d is not None:
        ax.add_patch(Polygon(candidate.obb_2d.vertices, fill=False, edgecolor="r"))
plt.title("Vehicle candidates")
plt.show()
