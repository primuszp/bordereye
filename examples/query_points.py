import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import query_point_cloud_obb, random_downsample, read_las
from bordereye.paths import data_file

EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]

cloud = read_las(data_file("jeli_off_ground.las"))
center = tuple(cloud[:, :3].mean(axis=0))
points, corners = query_point_cloud_obb(cloud, center=center, width=2.5, length=5.0, height=2.1, rotation_angle=0.0)
points = random_downsample(points, 40, seed=42) if len(points) else points

print(f"Points inside OBB: {len(points)}")

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
if len(points):
    ax.scatter(*points.T, c="r", s=5)
for s, e in EDGES:
    ax.plot(*zip(corners[s], corners[e], strict=True), color="steelblue")
plt.title("Points inside Oriented Bounding Box")
plt.show()
