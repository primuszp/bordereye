# V8 centre correction

The score-only fine-tune reduced validation mAP from 0.623328 to 0.621774.
It is not selected. Continue using the original v8 checkpoint.

Class-dependent translations were fitted using median centre residuals from
103 validation frames (seed 2042, confidence >= 0.3, one-to-one matching at
the middle official distance threshold). Classes with fewer than 20 matches
receive no correction; shifts are limited to 10 cm per axis. All classes were
retained without cherry-picking based on audit or test outcomes.

On the remaining 103 validation frames, mAP increased from 0.625692 to 0.664166.
The validation set was previously used for checkpoint and NMS calibration, so
this audit is not a completely untouched holdout.

The configuration was frozen before evaluating the existing 1261-frame official
test predictions. Scores, box sizes, yaw and NMS decisions were unchanged.
A constant translation within each class preserves class-wise polygon overlaps,
so applying it after NMS is equivalent to translating its boxes before NMS.

| Test metric | V8 | V8 + correction |
|---|---:|---:|
| mAP | 0.606463881 | 0.643463756 |
| NDS | 0.689432294 | 0.711747909 |
| mATE (m) | 0.094871018 | 0.071652449 |
| mASE | 0.185828440 | 0.185792958 |
| mAOE (degrees) | 23.038542 | 23.059168 |

Quality matching may change after translation, hence averaged scale/yaw errors
can change despite unchanged individual dimensions and yaw predictions.

Use the original v8 checkpoint, the retained v8 classwise postprocessing, and
`--center-correction bordereye/ml/bev/configs/wisar22_v8_center_correction.json`
with `scripts.bev.eval_wisar22_official`. The correction is optional and is not
enabled in vehicle-only inference. Its use must be reported as postprocessing,
not as a newly trained network or a raw checkpoint score.

Many shifts cluster near (+0.05, -0.05) m. The training augmentation uses
`C-1-coordinate`, whereas world-to-pixel coordinates use the raster boundary.
This is a plausible half-cell convention issue, not yet a proven root cause.
Do not change shared augmentation or retrain until that convention is audited.

Evidence is under the dataset runs folder:
`bev10_v8_scores_validation_comparison/baseline/center_bias_audit.json` and
`bev10_v8_scores_validation_comparison/v8_center_corrected_test_metrics.json`.
