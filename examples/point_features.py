"""Extract the complete 25-feature vehicle descriptor in one call."""
from bordereye import extract_point_features, read_las_full

cloud = read_las_full("data/object.laz")
features = extract_point_features(cloud["xyz"], cloud.get("intensity"))
for name, value in features.items():
    print(f"{name:24s} {value:.4f}")
