# WiSAR22 boundary model: dimension calibration

The boundary checkpoint and both vehicle-only training/inference paths remain
unchanged. This is an optional **post-NMS prediction export**, not a new network
or a new training run. Do not feed calibrated dimensions back into NMS: the
unchanged-AP property only holds with fixed detections, centers and scores.

## Validation experiment (2026-09-13)

Input: `bev10_v8_boundary/validation_ap`, 206 held-out training-split strips.
Deterministic seed 2042 splits them into 103 fit and 103 audit frames.
Per-class median GT/predicted log-dimension ratios are fitted with score >=0.3,
one-to-one official middle-distance matching, at least 20 matches per class,
and factors clipped to [0.8, 1.25]. All fitted corrections are audited; no
class is retained/rejected based on audit performance. Unsupported classes
retain identity. No test inputs are opened by the audit.

| Audit metric | Baseline | Calibrated |
|---|---:|---:|
| mAP | 0.7329933552 | 0.7329933552 |
| mATE | 0.0581287276 | 0.0581287276 |
| mASE | 0.1806501485 | 0.1721714880 |
| mAOE (rad) | 0.3509570993 | 0.3509570993 |
| NDS | 0.7682073484 | 0.7696204585 |

This is +0.1413 percentage points NDS, not a new test score or leaderboard
result. Largest ASE improvements: Pipe, Play_tunnel, Box, Standing_person,
Small_bin. Some classes regress; the policy is not cherry-picked.
Z residuals are reported but not corrected: this evaluator uses XY ATE and
aligned scale IoU, so Z center error does not enter NDS. Height does.

Outputs are in the dataset runs directory `bev10_v8_boundary_box_audit`.
The report records fit/audit frame IDs, factors, per-axis signed and absolute
residuals, per-class metrics and input evaluation path. These factors are
frozen from the fit half; do not refit on audit or test.

## Commands

Run the commands from the repository root.

```powershell
python -m scripts.bev.audit_wisar_box_bias --evaluation-dir <boundary-validation-ap> --dataset-dir <dataset> --out-dir <new-audit-directory>
python -m scripts.bev.apply_wisar_box_calibration --audit <audit-directory>/box_bias_audit.json --predictions <predictions.jsonl> --out <new-predictions.jsonl>
```

Both tools refuse existing outputs. The exporter changes only length, width,
height and never changes the source file or a checkpoint.
The source validation export contains 19 of 98,430 predictions with non-positive
dimensions. These are counted and retained (multiplicatively scaled, as in the
audit), not silently filtered or clamped. Positivity of the original height
decoder merits a separate investigation; it is not changed by this calibration.

## Limits and next decision

The gain is modest and insufficient to claim the NDS lead. No large training
run is justified by this alone. Frame splitting is not proof of scene-level
independence, nor does a single audit establish statistical significance.
Further learned refinement should be selected using validation, with the
original boundary checkpoint retained. Do not repeatedly tune on the test.
