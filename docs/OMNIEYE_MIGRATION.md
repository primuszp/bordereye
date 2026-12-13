# OmniEye core migration

`bordereye` is the maintained implementation. `omnieye_lib` is a historical
reference and is not imported by the package or its examples.

| OmniEye capability | BorderEye replacement |
|---|---|
| `Raster` | `RasterGrid`, `rasterize` |
| Full-file raster/voxel processing | `rasterize(path, chunk_size=...)`, `voxelize(path, chunk_size=...)` |
| `find_hole`, `fill_hole` | `find_raster_holes`, `fill_nodata` |
| OBB query / MVBB | `query_point_cloud_obb`, `calculate_mvbb`, `fit_box` |
| Repeated spatial queries | `SpatialIndex`, `spatial_index` |
| Radius/statistical outlier filtering | `denoise`, `filter_radius_outliers`, `filter_statistical_outliers` |
| Normals and local PCA descriptors | `estimate_normals`, `local_geometry` |
| Ground classification from raw points | `segment_ground`, `ground_mask`, `progressive_ground_dtm` |
| Multi-resolution sparse voxels | `VoxelHierarchy`, `voxel_hierarchy` |
| ER Mapper | `ERMapper.read`, `ERMapper.write` |
| LAS read/write | `read_las_full`, `write_las` |
| Tile scan/layout | `scan_tiles`, `summarize_tiles`, `plot_tile_layout` |
| LAS merge/schema union | `merge_las`, `merge_pointclouds` |
| DBSCAN instances | `segment_instances(..., method="dbscan")` |
| FEC instances | `segment_instances` or `segment_instances_fec` |
| Stable instance IDs | `reindex_instance_id_by_centroid` |
| Split/merge/orphan cleanup | `postprocess_instances` |
| Instance hull/DXF | `collect_instance_hulls`, `save_hulls_dxf` |
| 25 vehicle features | `extract_point_features` |
| Shape/vehicle rules | `extract_features`, `classify_vehicle` |
| Generic polygon SHP | `read_shapefile`, `write_shapefile` |

## Deliberate consolidation

- One sparse aggregation core serves raster and voxel grids.
- One convex polygon clip/IoU implementation serves every detector.
- One shape-guided instance splitter serves FEC, DBSCAN and ML labels.
- One streaming merge implementation serves both explicit file lists and
  directory-based legacy workflows.
- One bounded-memory streaming aggregation core serves LAS/LAZ raster and
  voxel construction with dense and sparse global grids.
- One internal PMF terrain pipeline replaces the need for pre-classified ground
  in common workflows; the external CSF adapter remains optional.
- The same PMF API streams LAS/LAZ through overlapping tiles for bounded
  working memory, while a sparse voxel hierarchy serves multiple resolutions.
- Compatibility names are aliases or thin wrappers, never copied algorithms.

Performance comparisons live in `benchmarks/`; correctness and regression
coverage lives in `tests/`.
