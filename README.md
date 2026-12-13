# bordereye

Licensed under the Apache License, Version 2.0.

BorderEye is a Python library for LiDAR point-cloud processing, clustering,
and segmentation. Its optional BEV workflows use BevNet and BevNetDeep.

Training datasets and run outputs are intentionally kept outside public Git
history. The curated runtime and continuation checkpoints are stored under
`artifacts/checkpoints/` with Git LFS, documented in
[`models/checkpoints.json`](models/checkpoints.json), and verified with
`python scripts/verify_checkpoints.py`.

## Installation

The base install contains the numerical point-cloud algorithms only:

```powershell
git clone https://github.com/primuszp/bordereye.git
cd bordereye
python -m pip install .
```

See the [checkpoint guide](models/README.md) to fetch model weights with Git LFS.

Install the extras for the formats and workflows you use.

```powershell
python -m pip install ".[io]"          # LAS/LAZ: laspy + lazrs
python -m pip install ".[vector]"      # Shapefile: pyshp
python -m pip install ".[viz]"         # matplotlib plots
python -m pip install ".[dbscan]"      # scikit-learn DBSCAN backend
python -m pip install ".[analysis]"    # pandas/seaborn analysis examples
python -m pip install ".[bev-core]"    # BEV checkpoint/model inference API
python -m pip install ".[bev]"         # BEV v19/v20 training and evaluation
python -m pip install ".[bev,io]"      # BEV + Jeli LAS/LAZ inference
python -m pip install ".[bev-editor]"  # standalone BEV label editor
```

## BevNet and BevNetDeep

For new vehicle survey work, evaluate the retained v19 and v20 models together
with `BevEnsemblePredictor`: matching objects are strong candidates, while
single-model objects remain weaker candidates. Apply observed-point verification
before consensus. See [joint v19/v20 evaluation](docs/BEV_ENSEMBLE.md).

Both backbones live under `bordereye.ml.bev`, together with training,
inference, dataset tools, and the label editor. The supplied checkpoint
selects the architecture for inference. The retained v19 and v20 vehicle
checkpoints use BevNetDeep.

Install `[bev]` for training/evaluation, `[bev,io]` for Jeli inference, or the
small `[bev-editor]` extra when only the label editor is needed. See
`docs/ML_DEPENDENCIES.md` for the complete dependency map.

```powershell
bordereye-bev-train --config recipe.json --resume v20-bootstrap
bordereye-bev-evaluate --weights v20 --source dales
bordereye-bev-jeli --weights v20 --ground ground.las --off-ground objects.las
bordereye-bev-detect --weights v20 --input survey.laz --output-dir output/survey
bordereye-bev-label-editor
```

Evaluation and point-cloud prediction automatically batch sliding windows on
CUDA devices with sufficient memory. Use `--infer-batch-size 1` for the
minimum-memory path or set a larger explicit value when accelerator memory
allows.
`--device auto` selects CUDA, Apple MPS, or CPU in that order and is the
default for BEV training, evaluation, and prediction.

For repeated programmatic prediction, load the model once through the stable
high-level API. It validates the channel order, applies the checkpoint's own
normalization contract, returns the vehicle segmentation raster and linked
NMS-filtered OBB detections, and keeps only lightweight checkpoint metadata:

```python
from bordereye.ml.bev import BevPredictor

predictor = BevPredictor("final.pt", device="auto")
prediction = predictor.predict(
    channels,
    channel_names=predictor.channel_names,
    origin=(650_000.0, 240_000.0),
)
print(len(prediction.detections), prediction.segmentation.shape)
```

Use `predict_bev(weights, channels, ...)` for a single prediction. Reuse
`BevPredictor` for several tiles to avoid loading the checkpoint repeatedly.

The detector writes one centre point per vehicle to
`<prefix>_vehicles.geojson` in project EOV (EPSG:23700), rounded to 0.01 m.
Nonempty GeoJSON exports require a known input CRS. The collection includes
the project name and the extent of its points. Empty collections omit the extent.
Vehicle attributes are in `properties.extra`; timestamps record export time in UTC.
Enable `--output-shp auto` to write separate footprint and centre shapefiles; SHP output requires the
`vector` extra. The georeferenced vehicle-segment raster is written to
`<prefix>_mask.ers` plus its ER Mapper binary companion. Use
`--output-geojson none`, `--output-shp none`, or `--output-mask-ers none` to
disable an output.
The mask uses `0=background`, `1=vehicle`, `255=NoData`; its threshold is set
with `--mask-threshold`. CRS is read from LAS/LAZ metadata when available.
For metadata-free EOV input, pass `--crs-name EPSG:23700`,
`--ers-datum HD72`, and `--ers-projection EOV` explicitly.

Paths can be overridden with `BORDEREYE_PROJECT_ROOT`,
`BORDEREYE_BEV_DATASET_DIR`, and `BORDEREYE_BEV_OUTPUT_DIR`. Complete
platform-independent examples are in `examples/bev/`.

The training dataset is resolved from the source checkout or the per-user
data directory. Set `BORDEREYE_BEV_DATASET_DIR` to use a dataset elsewhere.

In an installed wheel, large datasets and checkpoints are external assets, not
wheel payload. Put them below `BORDEREYE_DATA_HOME` (models under `models/` and
the dataset under `datasets/bev_dataset_v7`) or set the explicit model/dataset
environment variables above. In a source checkout, pass a checkpoint from
`artifacts/checkpoints/` explicitly (after `git lfs pull`) or point the model
environment variable at that directory.

## Current core

- `RasterGrid`: 2.5D raster model with per-cell `min`, `max`, `mean`, `count`.
- `VoxelGrid`: sparse 3D voxel model with per-voxel `min`, `max`, `mean`, `count`.
- `terrain`: DTM construction and height-above-ground filtering.
- `segment_ground`: internal progressive morphological ground classification;
  no pre-classified input or external executable is required.
- `VoxelHierarchy`: exact sparse voxel statistics at power-of-two resolutions.
- `holes`: NoData/NaN raster hole detection.
- `candidates`: shared raster/voxel connected-component candidates and
  vehicle-like geometry filters.
- `geometry`: 2-D convex hull and oriented bounding box helpers.
- `instances`: FEC and optional DBSCAN instance segmentation, postprocessing,
  and LAS `instance_id` export.
- `io`: lightweight LAS/LAZ read/write helpers.
- `voxel_downsample`: fast centroid downsampling that preserves averaged
  continuous point attributes.
- `SpatialIndex`: reusable lazy XY/XYZ radius, KNN, box, polygon and OBB
  queries without rebuilding a tree for every operation.
- `denoise`, `estimate_normals`, `local_geometry`: radius/statistical outlier
  filtering and batched PCA descriptors backed by the reusable spatial index.

## Performance

`RasterGrid` uses a hybrid linear/sparse aggregation path and computes
`min`, `max`, `mean`, and `count` together. Run the legacy comparison:

```powershell
python benchmarks/compare_omnieye.py
```

See `PERFORMANCE_AUDIT.md` for measured results and the prioritized roadmap.
The complete module/API review and remaining refactoring priorities are in
[`docs/CODE_AUDIT.md`](docs/CODE_AUDIT.md).

## Quick example

```python
from bordereye import downsample, fit_box, rasterize, read_points, segment_instances

points = read_points("cloud.laz")
points = downsample(points, voxel_size=0.10)
raster = rasterize(points, cell_size=0.25)

# The default is fast Euclidean clustering. Common tuning parameters can be
# passed directly; reusable config objects remain available for advanced use.
instance_id, stats = segment_instances(
    points,
    radius=0.35,
    min_cluster_points=20,
)

first_box = fit_box(points[instance_id == 1])
print(stats.n_instances_after_filter, first_box.length, first_box.width)
```

The compact public API covers the normal workflow:

| Task | Function |
|---|---|
| LAS/LAZ I/O | `read_points`, `iter_points`, `write_points` |
| ERS raster I/O | `read_raster`, `write_raster` |
| Shapefile polygon I/O | `read_polygons`, `write_polygons` |
| Raster / voxel construction | `rasterize`, `voxelize` |
| Point reduction | `downsample` |
| Instance segmentation | `segment_instances` |
| L-shape / 2-D / 3-D OBB fitting | `fit_box` |
| Reusable spatial queries | `spatial_index` |
| Denoising | `denoise`, `filter_radius_outliers`, `filter_statistical_outliers` |
| Normals / local shape | `estimate_normals`, `local_geometry` |
| Ground segmentation / DTM | `segment_ground`, `ground_mask`, `progressive_ground_dtm` |
| Multi-resolution voxels | `voxel_hierarchy` |

Large LAS/LAZ files can be rasterized or voxelized directly without first
loading the complete point cloud:

```python
from bordereye import iter_points, rasterize, voxelize

raster = rasterize("cloud.laz", 0.25, chunk_size=2_000_000)
voxel = voxelize("cloud.laz", 0.50, chunk_size=2_000_000)

for chunk in iter_points("cloud.laz", chunk_size=1_000_000, attributes=True):
    process(chunk["xyz"], chunk["classification"])
```

The result is the same `RasterGrid` or `VoxelGrid` used by the in-memory API.
Chunk statistics are merged into a bounded dense accumulator when the global
grid is compact, otherwise a hierarchical sparse merge keeps memory bounded.
`bounds=` is supported in both modes.

For repeated queries, build the spatial index once:

```python
from bordereye import spatial_index

index = spatial_index(points)
nearby = index.radius((650000.0, 240000.0, 120.0), 2.0)
distances, nearest = index.knn(query_points, k=8)
inside = index.oriented_box((650000.0, 240000.0), 7.0, 3.0, 25.0)
```

The same object supports 2-D/3-D radius search, batch radius, KNN, AABB,
polygon, Z-filtered polygon and oriented-box queries. XY and XYZ trees are
built lazily and then reused.

Denoising and local surface features use the same compact API:

```python
from bordereye import denoise, local_geometry, spatial_index

index = spatial_index(points)
clean, keep_mask = denoise(
    points,
    radius=0.30,
    min_neighbors=3,
    statistical_neighbors=20,
    index=index,
)
geometry = local_geometry(clean, neighbors=20)
print(geometry.normals, geometry.planarity, geometry.curvature)
```

The routines process KNN neighbourhoods in bounded batches. Pass the same
`SpatialIndex` to multiple operations on an unchanged cloud to avoid rebuilding
its KD-tree.

Classify raw point clouds and build a bare-earth terrain model directly:

```python
from bordereye import progressive_ground_dtm, segment_ground

ground, ground_mask = segment_ground(
    points,
    cell_size=1.0,
    max_window_size=20.0,
)
dtm = progressive_ground_dtm(points, cell_size=1.0, max_window_size=20.0)
```

The internal PMF implementation uses the optimized minimum raster and
progressive slope-aware morphological openings. `max_window_size` should cover
the widest object footprint to remove. `csf_ground_mask` remains available when
the external CSF executable is preferred.

Large LAS/LAZ files use overlapping PMF tiles automatically:

```python
from bordereye import ground_mask

mask = ground_mask(
    "large-cloud.laz",
    cell_size=1.0,
    tile_size=250.0,
    chunk_size=2_000_000,
)
```

For multi-resolution occupancy and statistics, build the hierarchy from an
array or stream it from a file:

```python
from bordereye import voxel_hierarchy

hierarchy = voxel_hierarchy("large-cloud.laz", voxel_size=0.25)
level = hierarchy.level_for_size(4.0)
voxels = hierarchy.query_box(lower_xyz, upper_xyz, level=level)
```

Box fitting uses one entry point with explicit geometry models:

```python
footprint = fit_box(points, method="obb")    # exact minimum-area XY rectangle
upright = fit_box(points, method="obb3d")   # XY orientation plus Z extent
free = fit_box(points, method="mvbb")       # unrestricted 3-D orientation
vehicle = fit_box(points, method="lshape")  # partial vehicle-side returns
```

Every 2-D result uses the same convention: `length >= width`, counter-clockwise
vertices, edge 0→1 along the length, and a long-axis angle in `[0, 180)` degrees.
The free 3-D result exposes orthonormal axes, local-coordinate conversion and
vectorized containment testing.

Detailed building blocks remain importable from `bordereye` when a pipeline
needs lower-level control. For example:

```python
from bordereye import extract_raster_candidates, extract_voxel_candidates, voxelize

# Same candidate flow for raster and voxel
raster_candidates = extract_raster_candidates(raster)
voxel = voxelize(points, voxel_size=(0.25, 0.25, 0.5))
voxel_candidates = extract_voxel_candidates(voxel)
```

See [`examples/README.md`](examples/README.md) for one runnable example per
capability and [`docs/OMNIEYE_MIGRATION.md`](docs/OMNIEYE_MIGRATION.md) for the
complete migration map.

Run tests:

```powershell
cd path\to\bordereye
python -m pip install -e ".[dev,bev,bev-editor]"
python -m pytest -q
```
