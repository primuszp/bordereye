# BorderEye examples

Every core capability has a small executable example. Paths in data-backed
examples are intentionally obvious placeholders; point them at your own data.

| Capability | Example |
|---|---|
| Quick API | `quickstart.py` |
| Raster and voxel grids | `raster_voxel_basic.py` |
| Out-of-core LAS/LAZ raster and voxel grids | `streaming_grids.py` |
| Generic bounded-memory LAS/LAZ iteration | `stream_las.py` |
| Raster filtering / DTM interpolation | `dtm_interpolation.py` |
| Height above ground | `grid_off_ground.py`, `grid_pc_filter.py` |
| Ground segmentation from arrays | `ground_segmentation.py` |
| Out-of-core LAS/LAZ ground segmentation | `streaming_ground_segmentation.py` |
| Hole detection and SHP export | `grid_hole.py` |
| Generic SHP input/output | `shapefile_io.py` |
| ER Mapper input/output | `ers.py` |
| OBB point query | `query_points.py` |
| Reusable radius/KNN/box/polygon index | `spatial_queries.py` |
| Denoising, normals and PCA shape features | `denoise_normals.py` |
| OBB and MVBB fitting | `grid_bbox.py`, `mvbb.py` |
| Unified professional box-fitting API | `box_fitting.py` |
| L-shape and vehicle detection | `parkolo_pipeline.py` |
| Fast FEC clustering | `fec_clustering.py`, `fec_clustering_parkolo.py` |
| Instance segmentation / cleanup | `instance_segmentation.py`, `instance_postprocess.py` |
| Complete point features | `point_features.py` |
| Vehicle classification | `vehicle_classification.py` |
| LAS/LAZ tile catalog | `tile_catalog.py` |
| Streaming LAS/LAZ merge | `merge_las.py` |
| Voxel downsampling | `voxelize_parkolo.py` |
| Multi-resolution sparse voxel hierarchy | `voxel_hierarchy.py` |
| Visual diagnostics | `visualize_*.py`, `cnn_channel/` |
| BEV v19/v20 evaluation and Jeli inference | `bev/` |

Run synthetic examples directly from the package root. Data-backed examples
show the complete API call but require the referenced input file.
