"""BorderEye quick start: grids, instances and a fitted vehicle box."""
from bordereye import downsample, fit_box, rasterize, read_points, segment_instances, voxelize

points = read_points("data/cloud.laz")
points = downsample(points, 0.10)
raster = rasterize(points, 0.25)
voxels = voxelize(points, 0.25)
instance_id, stats = segment_instances(points)  # fast FEC by default

first = instance_id == 1
box = fit_box(points[first])
print(raster.shape, voxels.shape, stats.n_instances_after_filter, box.length, box.width)
