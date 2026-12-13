# BEV benchmark API

Benchmark calculations live in `bordereye.ml.bev.benchmark`, not in executable
scripts. They do not train models, change checkpoints, fit calibration or mutate
global arguments. The vehicle-only training and inference API is unchanged.

```python
from bordereye.ml.bev.benchmark import evaluate_predictions

metrics = evaluate_predictions(ground_truth, predictions)
```

`ground_truth`: all 22 WiSAR class names mapped to the same nonempty frame-ID
universe; each frame contains arrays of `[x,y,z,length,width,height,yaw_radians]`.
Empty frames/classes use empty lists. `predictions`: all class names mapped to
lists of dictionaries with `frame, score, cx, cy, z, length, width, height,
yaw_rad`. Unknown frames are rejected. Output preserves the historical metric
keys `mAP, NDS, mATE, mASE, mAOE_rad, mAOE_deg, per_class, frames`.

This first extraction preserves historical numeric semantics (including
degenerate-box behavior); upstream parity and stricter numeric validation remain
separate audit tasks. It must not be mistaken for an upstream-certified evaluator.

```python
from bordereye.ml.bev.benchmark.provenance import audit_split, audit_checkpoint

report = audit_split(train_names, validation_names, scenes=tile_to_scene)
# Only trusted local checkpoints: torch checkpoint loading uses pickle.
provenance = audit_checkpoint(checkpoint_path)
```

```powershell
python -m bordereye.ml.bev.benchmark.provenance --checkpoint <trusted-checkpoint> --out <new-report.json>
```

Optional `--scenes` supplies a JSON mapping from tile basenames to scene IDs.
Reports refuse overwrite. Unknown or incomplete scene mappings remain unknown.

The historical quality-evaluation CLI remains a compatibility adapter. The
inference evaluator imports the same distance thresholds.

## Dynamic upstream comparison

Run from the repository root in an environment with the evaluation dependencies.

```powershell
python -m scripts.bev.audit_wisar_numerical_parity --upstream-root <pinned-clean-checkout> --evaluation-dir <existing-evaluation> --dataset-dir <dataset> --out-dir <new-audit-directory>
```

The adapter imports the original WiSAR evaluator without importing OpenPCDet's
CUDA operators, preserves the exported prediction order and dimensions, and
runs the local evaluator on the same GT and predictions. It does not run model
inference, fix boxes or select thresholds. It records source/package versions,
input hashes, local metrics and upstream metrics/deltas. If upstream rejects
input, it records the failure rather than silently repairing detections.
The full boundary export contains 109 non-positive-dimension predictions;
their presence must be disclosed and their handling audited.
