"""Fast instance segmentation with the simplest BorderEye API.

Replace ``points`` with ``bordereye.read_las(path)`` for real LAS/LAZ data.
FEC is the recommended fast default; DBSCAN remains available for datasets
where density-aware noise handling is more important than throughput.
"""
import numpy as np

from bordereye import FecInstanceConfig, segment_instances_fec

rng = np.random.default_rng(42)
car_a = rng.normal((0.0, 0.0, 1.0), (0.7, 0.3, 0.2), size=(500, 3))
car_b = rng.normal((6.0, 0.0, 1.0), (0.7, 0.3, 0.2), size=(500, 3))
points = np.vstack((car_a, car_b))

instance_id, stats = segment_instances_fec(
    points,
    FecInstanceConfig(radius=0.35, min_cluster_points=20),
)
print(f"instances={stats.n_instances_after_filter}, labelled={np.count_nonzero(instance_id)}")
