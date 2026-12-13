import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import RasterGrid, filter_by_height_above_ground, read_las, write_las
from bordereye.paths import data_file, example_output

OUT_DIR = example_output("grid_pc_filter")

ground = read_las(data_file("jeli_ground.las"))
off_ground = read_las(data_file("jeli_off_ground.las"))

dtm = RasterGrid.from_point_cloud(ground, cell_size=2.0)
filtered, _ = filter_by_height_above_ground(off_ground, dtm, min_height=0.2, max_height=3.0)
write_las(OUT_DIR / "filtered_pc_ground.las", filtered)

rows, cols = dtm.row_col(filtered)
plt.imshow(dtm.mean, cmap="terrain")
plt.scatter(cols, rows, s=1, c="red")
plt.axis("equal")
plt.title("Off-ground points above DTM")
plt.show()
