# BorderEye code and API audit

## Scope and current baseline

The audit covers the complete `bordereye` package, its command-line workflows,
examples, tests, benchmarks, and packaging contract. At the audit point the
library contains 117 Python modules and 28,668 lines of package code.

The dependency-light numerical core is already well optimized. Raster, voxel,
ground segmentation, clustering, OBB, hierarchy, spatial-query, rectangle
refinement, and tiling workloads all pass deterministic performance gates with
substantial headroom. Those algorithms should only change with a measured
benchmark and an equivalence test.

## Canonical public APIs

For normal point-cloud work, prefer the small convenience surface:

```python
from bordereye import (
    downsample,
    fit_box,
    iter_points,
    rasterize,
    read_points,
    segment_instances,
    voxelize,
    write_points,
)
```

These functions accept standard path-like objects, have explicit return types,
and load their implementation modules lazily. Detailed building blocks remain
available for advanced pipelines without forcing them into the normal workflow.

For repeated BEV inference, use one loaded predictor:

```python
from bordereye.ml.bev import BevPredictor

predictor = BevPredictor("final.pt", device="auto")
result = predictor.predict(channels, channel_names=channel_names, origin=origin)
```

`BevPredictor` owns checkpoint normalization, channel-schema validation,
device selection, sliding inference, segmentation output, world coordinates,
and rotated OBB NMS. Use `predict_bev` only for a one-shot prediction.

## Implemented performance changes

- BEV p05/p50/p95 cell statistics use one grouped lexicographic sort and
  vectorized linear interpolation instead of a Python `np.percentile` call per
  cell and quantile.
- Multi-azimuth hillshade reuses one smoothed gradient for all eight azimuths.
- Sliding neural inference batches windows, applies head activations once, and
  transfers complete batches from the accelerator.
- Jeli HAG storage is `float32`, matching the channel contract and saving about
  246 MB on the 61.6M-point reference cloud.
- BatchNorm adaptation skips GroupNorm-only models and restores all model state.

The 300,000-point BEV benchmark improved from 3.415 s to 0.133 s for the
12-channel model contract and from 6.927 s to 0.211 s for the complete
18-channel stored schema. The CI performance gate now includes BEV channel
construction.

## Architecture findings and next priorities

### P1: split the BEV trainer orchestration

`training/train_bev.py::main` is approximately 1,690 lines and owns dataset
selection, model setup, loss composition, numerical recovery, validation,
checkpoint policy, and reporting. The loss function alone closes over many
run-local values. The next safe step is not a mechanical file split: introduce
a typed run context and a loss-computer object, then extract one epoch at a
time under the shipped-weight training-step tests.

### P1: separate evaluation accumulation from reporting

`evaluation.py::main` is approximately 504 lines. Tile inference, matching,
threshold aggregation, AP accounting, exports, and plotting should become
independent tested functions. This enables library users to consume metrics
without invoking the CLI report generator.

### P2: make vehicle-pipeline levels explicit

`vehicles`, `detection`, `rect_search`, and `vehicle_pipeline` serve different
levels: candidate extraction, rule-based detection, rectangle search, and
training-dataset preparation. Keep the implementations separate, but document
one recommended entry point per level and avoid adding cross-level aliases.

### P2: reduce broad exception handling in dataset tools

Dataset builders intentionally tolerate corrupt or cloud-only source files,
but several broad `except Exception` blocks make operational failures difficult
to classify. Replace them incrementally with named I/O/parse exceptions and
preserve the current per-file diagnostics.

### P3: dependency-version maintenance

Python 3.14 currently emits upstream deprecation warnings from Laspy,
Torch JIT, and Torch Geometric. They do not fail the suite, but Python 3.15+
compatibility should be tracked independently from algorithm work.

## Required guardrails

Every optimization must keep:

- full Ruff and configured pytest success;
- shipped BEV v19/v20 checkpoint load, forward, loss, and backward tests;
- channel-name and normalization compatibility failures as hard errors;
- numerical equivalence tests for vectorized replacements;
- the deterministic performance gate below its conservative limits;
- wheel build and lazy base import without mandatory Torch or format extras.
