import sys
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import calculate_mvbb, random_downsample, read_las
from bordereye.paths import data_file

EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]

points = read_las(data_file("jeli_car.las"))
corners, _ = calculate_mvbb(points)
sample = random_downsample(points, 5, seed=42)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(*corners.T, color="red", s=20)
ax.add_collection3d(Line3DCollection([[corners[s], corners[e]] for s, e in EDGES], colors="blue"))
ax.scatter(*sample.T, s=1, alpha=0.3, color="gray")
plt.title("Minimum Volume Bounding Box")
plt.show()
