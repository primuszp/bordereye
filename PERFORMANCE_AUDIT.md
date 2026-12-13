# BorderEye performance audit

## Measured result

Run `python benchmarks/compare_omnieye.py` from `bordereye_lib`.

Migrated capability benchmarks are available through:

```powershell
python benchmarks/migrated_capabilities.py
```

Current vectorised centroid-ID reindex result (250,000 points / 500
instances): **21.28x faster** in the latest run (0.0112 s vs 0.2372 s).
Repeated runs have ranged from roughly 12x to 21x. The benchmark verifies
bit-identical output before reporting the timing.

Synthetic benchmark, 1,000,000 points:

| Operation | BorderEye | legacy OmniEye | Result |
|---|---:|---:|---:|
| Rasterize (BorderEye computes min/max/mean/count, OmniEye mean only) | 0.1137 s | 0.2028 s | 1.78x faster |
| OBB point query | 0.0340 s | 0.0527 s | 1.55x faster |
| FEC clustering | 0.0191 s | 0.0176 s | 0.92x (near parity) |

The BorderEye FEC result uses an exact connected-components pass over the
capped neighbour graph. This fixes the legacy implementation's order-dependent
cluster merging while remaining close to its runtime. Compared with the
previous BorderEye implementation measured during this audit (0.0518 s), the
new sparse-graph path is about **2.7x faster**.

BorderEye-only results from the same one-million-point run:

| Operation | Time |
|---|---:|
| Voxelize with min/max/mean/count | 0.1715 s |
| Voxel-centroid downsample | 0.1621 s |

### Raster/voxel core optimization

Best-of-five results before and after the dedicated grid-core pass:

| One-million-point operation | Before | After | Improvement |
|---|---:|---:|---:|
| Compact raster build, all statistics | 0.1325 s | 0.1137 s | 14% |
| Compact voxel build, all statistics | 0.2054 s | 0.1715 s | 17% |
| Compact voxel centroid downsample | 0.2585 s | 0.1621 s | 37% |
| Sparse 1000×1000 raster build | 0.199 s | 0.1646 s | 17% |
| Sparse 500×500×20 voxel build | 0.306 s | 0.2332 s | 24% |

The sparse-grid benchmark also measures lookup and materialization separately:

| Operation, 100,000 queries | Cold | Warm |
|---|---:|---:|
| Raster sample | 0.0117 s | 0.0065 s |
| Voxel sample | 0.0181 s | 0.0089 s |

The gains come from grouping by one linear cell ID instead of sorting and
copying an Nx2/Nx3 coordinate matrix, compact `int32` occupied coordinates,
a bounded `int32` cell-to-row lookup shared by all statistics, direct flat
voxel materialization, and a measured dense/sort crossover. Compact-domain
voxel downsampling uses linear-time `bincount`; sparse domains retain the
bounded-memory sort/reduce path.

### Out-of-core LAS/LAZ grids

`rasterize(path, ...)` and `voxelize(path, ...)` now read LAS/LAZ in chunks.
The benchmark includes file decoding and grid construction and samples process
RSS every 5 ms. Run it with:

```powershell
python benchmarks/streaming_grids.py ../data/street.las --chunk-size 250000
```

| Dataset / mode | In-memory | Streaming | Peak memory before | Peak memory streaming |
|---|---:|---:|---:|---:|
| street raster, 1.13M points | 0.221 s | 0.173 s | 80 MB | 36 MB |
| street voxel, 1.13M points | 0.276 s | 0.195 s | 109 MB | 22 MB |
| Pilis raster, 2.56M points | 0.518 s | 0.444 s | 275 MB | 170 MB |
| Pilis voxel, 2.56M points | 0.694 s | 0.468 s | 247 MB | 57 MB |

On `jeli_off_ground.las` (61,598,322 points), streaming completed without
materializing the full point matrix: raster 17.70 s / 225 MB peak delta and
voxel 12.09 s / 463 MB. The latter includes a 9-million-cell dense statistics
accumulator; the full XYZ array alone would require about 1.48 GB as float64.

### Reusable spatial index

Run `python benchmarks/spatial_index.py`. On 500,000 points with 200 repeated
queries, the cached `SpatialIndex` produced identical index sets:

| Query workload | Indexed | Repeated full scan | Speedup |
|---|---:|---:|---:|
| XY radius batch | 0.0035 s | 3.2850 s | 927x |
| Axis-aligned boxes | 0.0093 s | 3.1381 s | 338x |
| Oriented 3-D boxes | 0.0100 s | 1.2950 s | 129x |

The lazy XY tree plus first query takes 0.126 s. A 100,000-query, four-neighbour
XYZ KNN workload takes 0.1725 s including construction and 0.0340 s after tree
reuse. Sliding-midpoint KD-tree construction was selected from measurements;
it reduced build time without a query penalty. The vehicle pipeline's existing
specialized uniform-grid index remains in place because it still builds and
queries slightly faster for its narrow OBB-only workload.

### Neighbourhood filtering and local geometry

Run `python benchmarks/neighborhood.py`. On 250,000 points with a shared XYZ
index, the development measurement was 0.133 s for the first radius filter
(including tree construction), 0.150 s for the statistical 20-neighbour
filter, and 0.787 s for normals plus all eigenvalue descriptors. Batch sizes
from 10,000 through 250,000 points were compared; 100,000 is the default because
it approaches the best throughput while keeping temporary neighbourhood arrays
bounded. Moment and explicit covariance variants were also measured and were
not faster than the retained vectorized implementation.

### Ground segmentation

Run `python benchmarks/ground_segmentation.py` for the synthetic million-point
case, or pass a classified LAS file to compare the result with ASPRS class 2.
The internal progressive morphological filter combines the optimized minimum-Z
raster, linear-time nearest-cell gap filling, SciPy separable min/max filters,
and vectorized point classification.

On `jeli_parkolo.las` (11,693,964 points), the complete segmentation took
2.60 s, or 4.50 million points/s. Against its existing class-2 labels the PMF
result achieved 99.18% precision, 99.71% recall, and 98.89% IoU. These labels
are a useful reference rather than absolute truth; parameters and acquisition
conditions affect agreement. The synthetic one-million-point benchmark took
0.79 s. Dense PMF rasters are protected by a configurable cell-count limit,
and completed terrain rasters support direct sampling without constructing or
sorting a redundant sparse index.

LAS/LAZ paths now use an overlapping tile implementation. It first creates a
bounded sparse minimum raster, filters only occupied tile neighbourhoods, then
streams the source again to classify original points. On `street.las` (1.13M
points) it took 0.64 s with 250k-point chunks; only 0.0028% of classifications
differed from the global in-memory surface near tile boundaries.

### Sparse voxel hierarchy

`voxel_hierarchy` creates exact power-of-two parent statistics directly from
occupied child voxels. No source points or dense 3-D volume are reconstructed.
For one million synthetic points, eight levels built in 0.60 s and occupied
990,266 / 924,437 / 571,009 / 108,154 / 15,876 / 2,048 / 256 / 64 voxels.
All levels together used about 115 MB for coordinates and statistics.

### Performance regression gates

`python benchmarks/performance_gate.py` runs deterministic raster, voxel, PMF,
sparse-FEC, voxel-hierarchy, 2-D OBB, and 3-D MVBB workloads. Conservative limits catch
algorithmic regressions without failing on normal shared-runner jitter. The
GitHub Actions workflow runs Ruff, the complete test suite on Python 3.10/3.12,
and a separate Python 3.12 performance job.

### BEV feature construction and inference

The canonical v18 channel builder now computes all requested per-cell height
percentiles in one lexicographic sort with vectorized linear interpolation.
Previously it sorted the same points separately for p05/p50/p95 and called
`np.percentile` once per occupied cell in Python. Multi-azimuth hillshade also
reuses one smoothed surface gradient instead of repeating that work eight
times.

On 300,000 synthetic points over a 100 x 100 m scene at 0.25 m resolution,
the 12-channel checkpoint subset improved from **3.415 s to 0.133 s (25.7x)**;
the complete 18-channel stored schema improved from **6.927 s to 0.211 s
(32.8x)**. Numerical equivalence to NumPy's linear percentile and the previous
multi-hillshade output is covered by tests. The CI performance gate now also
builds the 12-channel schema for 150,000 points.

Sliding-window neural inference batches windows per model call, performs each
head activation once, and transfers complete batches from the accelerator.
The high-level `BevPredictor` owns checkpoint normalization, channel-schema
validation, world-origin handling, segmentation output, and rotated OBB NMS;
CUDA, Apple MPS, and CPU selection share one device contract.

### Correctness and memory audit

Randomized invariant checks now cover raster/voxel count preservation, sampled
statistics, hierarchy consistency, OBB containment, and dense-versus-sparse
2-D/3-D component labels. The audit also fixed several cases that ordinary
compact test clouds did not expose:

- DTM construction now honours the requested min/max/mean statistic.
- Pit filtering uses nearest boundary handling instead of zero padding.
- Connected components switch to a sparse graph for enormous empty extents.
- Linear grid identifiers reject shapes beyond the signed 64-bit address space.
- Label propagation compresses sparse numeric class IDs before majority voting.
- Polygon IoU is independent of clockwise/counter-clockwise vertex order.
- Candidate volume uses its oriented footprint rather than the larger AABB.

Vehicle-instance metadata previously scanned the full label array once per
instance in two duplicated code paths. One stable grouping pass now supplies
counts, semantics, and OBB point indices. On 100,000 points split among 2,000
instances this reduced metadata time from 0.0590 s to 0.0162 s (3.6x).

Shape refinement now shares a single convex-hull pass between OBB fitting and
rectangularity calculation. A 41,569-point, 40-cluster refinement workload fell
from 0.1164 s to 0.0606 s (1.9x). Raw rectangle refinement now reuses one lazy
XY spatial index instead of scanning the complete cloud per detection. On
500,000 points and 100 boxes it fell from 1.8008 s to 0.1450 s (12.4x), with
matching vertices and point counts. Both workloads are covered by CI gates.

### I/O correctness and throughput

The I/O audit added bounded-memory `iter_points` / `iter_las_chunks`, and
`read_las_full` now returns every stored standard and extra-byte dimension
instead of silently omitting fields such as `point_source_id`. LAS writes reject
non-finite coordinates and attributes that would wrap or truncate. Streaming
merge writes through a temporary sibling, refuses output/input aliasing and
rejects mismatched raw CRS metadata.

ERS reading now avoids a second immutable bytes copy, validates dimensions and
byte order, and preserves NaN NoData correctly. Integer ERS output rejects
unrepresentable NoData, fractional values and range overflow. The DALES PLY
reader validates binary little-endian encoding and scopes properties to the
vertex element. Shapefile I/O closes handles deterministically, disambiguates
10-character DBF names and preserves polygon holes.

Point-cloud tiling now groups points by core tile once instead of scanning the
complete cloud per tile. On 500,000 points and 400 tiles it fell from 1.7147 s
to 0.2160 s (7.9x); the maintained CI workload currently runs near 0.22 s.

### Oriented bounding boxes

Run `python benchmarks/obb_quality.py`. The 2-D minimum-area rectangle now
handles collinear input as an oriented zero-width box, centers coordinates
before projection, bounds projection workspace, and guarantees one canonical
vertex/angle convention. The free 3-D box evaluates the in-plane exact 2-D
rectangle for each selected hull face instead of leaving rotation about the
face normal arbitrary.

On a randomly rotated 6×2×1 m synthetic object with 10,000 interior points,
the historical axis-only candidate search returned volume 16.9418 in 0.0514 s.
The new 32-face default returned 11.9913 in 0.0451 s; the sampled object's true
bounding volume approaches 12. Exhaustive face evaluation returned the same
volume in 0.3013 s. Across 20 distorted synthetic clouds the 32-face result was
at most 0.69% above exhaustive evaluation. A 100,000-point 2-D OBB took 0.0733 s.

FEC now passes `distance_upper_bound` into its KD queries and constructs CSR in
bounded batches. On sparse 200k-point data the complete clustering took 0.167 s;
on a dense 200k-point, 200-cluster workload it took 0.356 s. The small legacy
workload remains near parity (0.97x), so no unsupported speedup is claimed.

Real LAS benchmark:

| Dataset | Points | BorderEye raster | OmniEye raster | Result |
|---|---:|---:|---:|---:|
| `jeli_off_ground.las` | 61,598,322 | 6.72 s | 9.98 s | 1.48x faster |
| `pilis_100_off-ground_points.las` | 2,559,535 | 0.341 s | 0.536 s | 1.57x faster |
| `street.las` | 1,129,267 | 0.122 s | 0.216 s | 1.78x faster |

Times are best-of-five on the same machine. Results vary with CPU, memory,
point density, and OneDrive file availability.

Sorting variants were also measured inside voxel downsampling. The current
default sort took 0.160 s for its sort/reduce phase; stable/mergesort variants
took about 0.200 s. The implementation therefore keeps the faster default
instead of making an unmeasured stylistic change.

The broader existing `benchmarks/compare_omnieye_examples.py` benchmark also
passes every compared example:

| Example path | Speedup |
|---|---:|
| Grid build | 1.44x |
| Grid sample, 100k queries | 1.58x |
| Grid hole detection | 5.47x |
| OBB point query | 1.69x |
| MVBB | 1.08x |
| ERS read and array access | 1.01x |

## Implemented in this audit

- Hybrid linear/sparse raster and voxel aggregation.
- Linear cell-ID grouping without full coordinate-matrix sorting.
- Shared bounded dense lookup for repeated raster/voxel sampling.
- Density-adaptive voxel centroid downsampling.
- Reusable lazy XY/XYZ spatial index for radius, KNN, box, polygon and OBB queries.
- Radius and statistical outlier removal with a composable denoising pipeline.
- Batched normal estimation and PCA linearity, planarity, scattering, curvature,
  and verticality features.
- Internal progressive morphological ground segmentation and bare-earth DTM.
- Overlapping out-of-core PMF classification for LAS/LAZ paths.
- Exact multi-resolution sparse voxel hierarchy.
- Radius-bounded, batch-CSR FEC clustering with a correct bounded-memory fallback.
- CI quality checks and fixed synthetic performance gates.
- Fast exact OBB point query.
- Vectorized NoData distance limiting.
- Batch KD-tree Fast Euclidean Clustering.
- Vectorized instance-ID remapping.
- `voxel_downsample`, including averaging of extra continuous attributes.
- Reproducible legacy comparison benchmark and performance-path tests.

## Code-quality pass (2026-08-09)

Every change below was verified to leave results bit-identical, either against a
recorded baseline or against the previous implementation on randomised inputs.

### Measured speedups

| Change | Before | After |
|---|---:|---:|
| `labeling` majority vote (2M points, k=20): flattened `bincount` instead of `np.add.at` on a 2-D index pair | 1291 ms | 86 ms (15x) |
| `rect_search` on a 40-vehicle scene: one convex hull per point set instead of three, plus hoisted per-seed invariants and a `weights @ mask` matvec | 51 ms | 38 ms (1.3x) |
| `SegMetrics.update` confusion matrix (4M points) | 21 ms | 6 ms (3.2x) |
| `points_in_convex_hull` (2M points, 50 facets): peak memory, via chunked facet-distance evaluation | ~800 MB | 66 MB |
| `in_classes` label membership vs `np.isin` | 17 ms | 6 ms (3x) |

`np.minimum.at` / `np.maximum.at` in `_aggregation.group_by_cell` were measured
and **kept**: on this NumPy version the dense path is 4-5x faster than a
sort-based grouping, so the existing dense/sort crossover is correct.

### Correctness fixes

- `RasterGrid.index()` floored with `* (1/cell_size)` while `from_point_cloud`
  divided. The reciprocal is inexact for most cell sizes, so 235 of 2394 tested
  boundary points were binned into a different cell than the grid itself used.
  Now both divide; covered by a regression test.
- `SpatialIndex` rejected clouds whose non-coordinate columns (intensity,
  classification) contained NaN. Only the queryable columns are validated now.

### Duplication removed

- `_lazy.py`: one lazy-import implementation instead of three copies.
- `_grid.py`: `GridStatsMixin` shared by `RasterGrid` and `VoxelGrid`
  (13 members that were duplicated verbatim).
- `geometry.rect_corners_2d` / `to_box_frame_2d`: one rotated-box construction
  and one world-to-box transform, replacing five and four copies respectively.
- `_nms.py`: one greedy rotated-box NMS. The blob/hole detector previously
  lacked the bounding-circle prefilter the rectangle search already had.
- `geometry.fit_hull_obb_2d`: hull area, OBB and rectangularity from a single
  convex-hull pass.
- `_aggregation.group_by_cell`: the dense/sort grouping core, previously
  reimplemented in `streaming`.
- `checkpoints.save_config_checkpoint` / `load_config_checkpoint`: one
  implementation for the KPConv and RandLA-Net model families.
- `polygon_iou` is the single name for polygon IoU; the `rotated_iou` and
  `obb_iou` aliases are gone.

### v19/v20 weight compatibility

The shipped `models/bev_v19` and `models/bev_v20` checkpoints were verified
against the refactored code, and `tests/test_bev_shipped_weights.py` now guards
them (skipped when the checkpoints are absent):

- All four checkpoints load; `load_bevnet_checkpoint` raises on any state-dict
  mismatch, so a clean load proves the factory still builds their architecture.
- Full inference path (sliding window, decode, rotated-box NMS) produces
  vehicle-sized boxes with the real weights.
- Every production recipe warm-starts from the weights it was built on:
  v19_final from bootstrap_v18 and from v19 final, v20_bootstrap from v19 final,
  and v20_final_slowteacher from both v20 checkpoints.
- A real training step (forward, focal + reg + seg with the v19 dice/Tversky
  settings, backward) yields a finite loss and gradients on all 101 tensors.

**Jeli golden output.** The strongest check is `tests/test_bev_jeli_reference.py`
(marked `slow`, run with `pytest -m slow`): it re-runs the full Jeli pipeline —
3.4 GB of LAS, DTM, HAG, BEV channels, sliding-window inference, decode, NMS —
with `models/bev_v20/final.pt` and compares against the box CSV recorded in
`output/bev_evidence/jeli/v20_best` before any refactoring. All 10 detections
reproduce in the same order, with `cx`, `cy` and `score` identical to the
recorded precision; `L`, `W`, `theta_deg` and `z` differ only in the last
printed digit (2 mm, 0.01°), consistent with running on CPU where the reference
used CUDA. `max heatmap` and `max seg` match exactly (0.5309 / 1.0000).

Reproducing that run needs `--decode-score-mode hm_seg_center_obb --conf 0.25`;
the stored run used those rather than the CLI defaults, which is recoverable
from the CSV itself (its scores satisfy `hm*(0.5+0.5*seg_center)*(0.5+0.5*seg_obb)`,
and its weakest box has `hm_score` 0.256, below the default 0.30 threshold).

The v19 evidence directory is not used as a golden reference: its log names
checkpoint `all_sources_v19_footprint`, whereas the shipped `bev_v19/final.pt`
is the seed-123 run. They are different weights, so they legitimately differ —
the shipped checkpoint finds the same six strong vehicles within a few
centimetres, with slightly different box geometry and scores.

The removed `seg_gate` arguments were already discarded inside
`build_bev_model`, so no architecture changed. The saved checkpoints do contain
`seg_gate` keys in their `args` payload, but nothing reads them; the live
`shadow_no_seg_gate` option is unrelated and untouched. None of the shipped
config JSONs reference the removed keys, which matters because the config loader
rejects unknown keys.

### Dead code removed

- The `seg_gate` chain: CLI flag to `build_bev_model` parameters that were
  discarded on arrival.
- `seg_bce_loss` / `seg_dice_loss` / `seg_tversky_loss` alias wrappers; callers
  now use the `weighted_seg_*` functions directly.
- `SparseAggregation.with_linear_index`, `VoxelGrid.centers`,
  `TileInfo.height`, `Window.contains_point`, a silent `**_deprecated` kwargs
  sink on `BevNet`, and two misleadingly named single-caller raster wrappers
  (`hag_max_raster`, `occupancy_raster_from_points`).

## Highest-priority missing capabilities

1. CRS-aware transforms and metadata-preserving LAS/LAZ write helpers.
2. Point-cloud registration: ICP and transform utilities.
3. Optional GPU backends with identical CPU fallback semantics.
