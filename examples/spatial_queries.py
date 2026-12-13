"""Build one spatial index and reuse it for several query types."""
import numpy as np

from bordereye import spatial_index

rng = np.random.default_rng(42)
points = rng.random((100_000, 3)) * np.array([100.0, 100.0, 10.0])
index = spatial_index(points)

# Methods return original point indices; index.select(...) returns point rows.
nearby = index.radius((50.0, 50.0, 5.0), 2.0)
distances, nearest = index.knn(np.array([50.0, 50.0, 5.0]), k=8)
in_box = index.box((40.0, 45.0), (60.0, 55.0))
in_oriented_box = index.oriented_box((50.0, 50.0), 8.0, 3.0, 30.0)
in_polygon = index.polygon(np.array([[40, 40], [60, 40], [55, 60], [45, 60]]))

print(len(nearby), distances[0], nearest[0])
print(len(in_box), len(in_oriented_box), len(in_polygon))
