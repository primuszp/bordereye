"""Out-of-core raster and voxel construction directly from LAS/LAZ."""
from pathlib import Path

from bordereye import rasterize, voxelize

SOURCE = Path("data/cloud.laz")

# Only one chunk and the compact grid accumulators are resident at a time.
# The returned objects are normal RasterGrid/VoxelGrid instances, so all
# existing sampling, dense conversion and candidate APIs work unchanged.
raster = rasterize(SOURCE, cell_size=0.25, chunk_size=2_000_000)
voxel = voxelize(SOURCE, voxel_size=(0.5, 0.5, 0.5), chunk_size=2_000_000)

print("raster cells:", raster.occupied_count)
print("voxel cells:", voxel.occupied_count)
