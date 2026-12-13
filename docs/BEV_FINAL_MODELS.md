# Final BEV model selection and migration

## Retained models

The default model is **v20 slow-teacher**
(`artifacts/checkpoints/bev_vehicle_12ch_v20_best.pt`). The best v19 model is
also retained (`artifacts/checkpoints/bev_v19_final.pt`, seed 123). Both are
Git LFS assets and can be selected with the `v20` and `v19` aliases.

Four-source test means (DALES, synthetic, sparse synthetic, WiSAR):

| Model | Detection F1 | AP@rIoU 0.30 | Footprint IoU |
|---|---:|---:|---:|
| v19 seed 123 | 0.981825 | 0.985143 | 0.693877 |
| v20 slow-teacher | 0.978594 | 0.986091 | 0.756540 |
| v20 det-refine | 0.978532 | 0.986115 | 0.756626 |

The det-refine run is not selected because its tiny IoU/AP change comes with a
slightly lower F1 and no meaningful combined improvement. v20 slow-teacher is
the balanced default; v19 remains available when maximum detection F1 is the
priority.

## One-cloud console detector

`bordereye-bev-detect` accepts one LAS/LAZ cloud, classifies its points as
ground/off-ground, then runs the supplied weights through the same channel
construction, normalization, sliding inference, decoding, and NMS used by the
Jeli workflow:

```bash
bordereye-bev-detect \
  --weights v20 \
  --input survey.laz \
  --output-dir output/survey \
  --ground-method auto \
  --confidence 0.30 \
  --device cuda \
  --save-splits
```

`auto` uses the configured LAS ground class (2 by default) when usable and
falls back to the internal progressive morphological filter. Explicit
`las-class`, `pmf`, and external `csf` modes are available. `--help` lists the
split/classified-cloud exports, PMF and CSF parameters, weights, window,
overlap, confidence, NMS, CUDA/AMP, and CSV/JSON/image output locations.

## Reproduction chain

- v19: `--resume v19-bootstrap` -> `configs/v19_final.json`, seed 123.
- v20: `--resume v20-bootstrap` -> `configs/v20_final_slowteacher.json`, seed 42.
- The v20 final warmups were reconstructed from the winning run log and tested
  against its effective per-epoch weights.

## WiSAR3D 22-class benchmark line

`configs/wisar22_bev.json` is an isolated, geometry-only 22-class experiment.
It does not replace or modify the shipped vehicle detector. Prepared tiles must
come from `build_wisar_official_full_strips.py --all-classes`, using the bundled
official split files. Vehicle-specific segmentation-consistency teachers are
disabled for this multi-class line; the shared head predicts center, footprint,
yaw, Z and height for every class.

The maintained multi-class model is `wisar22_bev_v8_dense_smallreg.json`.
Later quality/centre and auxiliary-axis experiments did not improve the official
test score and are intentionally not part of the maintained code. This WiSAR
architecture remains opt-in and does not change the retained v19/v20 vehicle-only
aliases, checkpoints, configs, model shapes, or inference contract.
