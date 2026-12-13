import sys
from pathlib import Path

import laspy
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import (
    VehicleGeometryLimits,
    detect_offground_vehicle_candidates,
    read_las,
    save_candidates_geojson,
    save_candidates_shapefile,
)
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("grid_off_ground")

las_path = data_file("pilis_100_off-ground_points.las")
cloud = read_las(las_path)
candidates = detect_offground_vehicle_candidates(
    cloud,
    cell_size=0.2,
    limits=VehicleGeometryLimits(min_length=1.2, max_length=8.0, min_width=0.6, max_width=4.0),
    min_cells=5,
)
save_candidates_shapefile(candidates, OUT_DIR / "boxes.shp")
with laspy.open(las_path) as reader:
    crs = reader.header.parse_crs()
save_candidates_geojson(candidates, OUT_DIR / "gepjarmu.geojson",
                        crs_name=crs.to_string() if crs else None, name=las_path.stem)

fig, ax = plt.subplots()
ax.scatter(cloud[:, 0], cloud[:, 1], s=0.2, c="0.7")
for candidate in candidates:
    if candidate.obb_2d is not None:
        ax.add_patch(Polygon(candidate.obb_2d.vertices, fill=False, edgecolor="b"))
ax.set_aspect("equal", adjustable="box")
plt.title("Vehicle candidates from off-ground points")
plt.show()
