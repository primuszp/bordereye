# Joint v19/v20 vehicle evaluation

For new vehicle survey work, use both retained models together through
`BevEnsemblePredictor`. The individual checkpoint aliases remain reproducible.

```python
from bordereye.ml.bev import BevEnsemblePredictor

predictor = BevEnsemblePredictor()  # retained v19 and v20 checkpoints
prediction = predictor.predict(
    raw_channels, channel_names=predictor.channel_names, origin=origin,
    detection_filter=verify_observed_points,
)
```

`verify_observed_points(model_name, detection)` returns a boolean and should
apply the same `review_vehicle_detection` configuration to each model with
original non-ground XYZ and HAG selected inside its OBB. Failed point-cloud
reviews cannot strengthen consensus. Omitting the callback fuses raw model
detections and must be reported as an unverified result.

Both models receive the same raw canonical channels and use their own
checkpoint normalization. Already normalized channels are rejected. Ordered
channel schema, cell size, and output-grid shape must match. Separate source
predictions remain accessible under `prediction.source_predictions`.

For cached, independently verified runs:

```powershell
python scripts/bev/ensemble_vehicle_runs.py --v19-json flight_v19_accepted.json --v20-json flight_v20_accepted.json --output-dir ensemble --prefix flight
```

The reusable low-level API is `fuse_bev_detections(v19, v20)`. OBBs of the same
class pair only at rotated IoU >= 0.30 and center separation <= 1.50 m. A global
one-to-one assignment maximizes pair count, then total IoU. Each source box can
support only one ensemble object; unmatched detections remain in the output.
The preferred matched geometry is v20, reflecting the current case review;
geometry is not averaged between neighboring vehicles or periodic angles.

Output tiers:

- `strong`, support 2: both verified model lists contain a matching object.
- `weak`, support 1: only one verified model list supports this object.

`score` is a heuristic consensus rank: 0.5 + 0.5 times the mean model score
for strong pairs and 0.5 times the source score for singletons. Sorting uses
support count first. These correlated models do not provide independent
probability evidence; the rank is not a calibrated confidence or accuracy
claim. Original source IDs and scores, pair IoU, selected geometry model, and
new `ensemble_id` are preserved for auditing.

`segmentation` and `heatmap` are arithmetic means. `segmentation_support`
contains 0/1/2 raw pixel votes at probability 0.50. These pixel votes differ
from object-level consensus; use accepted OBB masks when constructing verified
pixel-support products. Geometry/point verification and the existing 12 m
decoder limit still apply to the ensemble.

DXFs use green `STRONG_OBB` and yellow `WEAK_OBB` layers, with separate ID
layers. The cached-run exporter also saves strong-only and weak-only DXFs plus
JSON/CSV provenance. Coordinates remain in the source CRS and DXFs use Z=0.
