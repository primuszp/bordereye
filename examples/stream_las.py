"""Process a large LAS/LAZ file without loading every point into memory."""
from bordereye import iter_points

point_count = 0
for chunk in iter_points("data/large_cloud.laz", chunk_size=1_000_000, attributes=True):
    xyz = chunk["xyz"]
    classification = chunk["classification"]
    point_count += len(xyz)
    print(f"chunk: {len(xyz):,} points, ground: {(classification == 2).sum():,}")

print(f"total: {point_count:,} points")
