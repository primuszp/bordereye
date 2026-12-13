import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import RasterGrid, filter_by_height_above_ground, read_las, write_las
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("filtered_pc_ground")

ground = read_las(data_file("jeli_ground.las"))
points = read_las(data_file("jeli_off_ground.las"))

dtm = RasterGrid.from_point_cloud(ground, cell_size=2.0)
filtered_points, _ = filter_by_height_above_ground(points, dtm, min_height=0.2, max_height=3.0)

# The saved points keep their original x, y, z coordinates.
write_las(OUT_DIR / "filtered_pc_ground.las", filtered_points)
print(f"Saved {len(filtered_points)} original-coordinate points")
