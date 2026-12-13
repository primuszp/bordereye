"""Clean instance labels from FEC, DBSCAN, or a neural network."""
from bordereye import InstancePostprocessConfig, postprocess_instances, read_las_full

cloud = read_las_full("data/segmented.laz")
clean_id = postprocess_instances(
    cloud["xyz"],
    cloud["point_source_id"],
    InstancePostprocessConfig(orphan_radius=0.5),
)
print(f"clean instances: {clean_id.max()}")
