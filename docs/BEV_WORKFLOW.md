# Train and run BevNet and BevNetDeep

Run the commands from the BorderEye checkout with Python 3.10 or later in an
activated virtual environment. Install LAS/LAZ support alongside the BEV tools.

```bash
python -m pip install ".[bev,io]"
```

| Model | Training option | Checkpoint for inference |
| --- | --- | --- |
| BevNet | `--arch v1` | `.pt` from your BevNet training run |
| BevNetDeep | `--arch deep` | `v20`, `v19`, or a `.pt` from your BevNetDeep run |

The shipped v19 and v20 vehicle checkpoints both use BevNetDeep. The inference
commands read the architecture, ordered channels, and normalization from the
checkpoint. LAS/LAZ inference also uses its cell size by default.

## Try both models on CPU

This example builds four synthetic training tiles and two held-out test tiles.
It requires no survey, labels, or downloaded weights.

```bash
python -m bordereye.ml.bev.data.build_dataset --sources synth --out work/bev-smoke --n-train 4 --n-test 2 --tile-size 24 --veh-per-scene 2 3 --trees-per-scene 0 0 --houses-per-scene 0 0 --bushes-per-scene 0 0 --roof-clutter-per-scene 0 0 --workers 1 --no-viz
python -m scripts.bev.tile_manifest --dataset-dir work/bev-smoke

bordereye-bev-train --dataset-dir work/bev-smoke --sources synth --arch v1 --smoke --crop 96 --workers 0 --device cpu --output-dir work/runs/bevnet-smoke --out-name bevnet.pt
bordereye-bev-train --dataset-dir work/bev-smoke --sources synth --arch deep --arch-base 16 --smoke --crop 96 --workers 0 --device cpu --output-dir work/runs/bevnetdeep-smoke --out-name bevnetdeep.pt

bordereye-bev-evaluate --weights work/runs/bevnet-smoke/bevnet.pt --dataset-dir work/bev-smoke --split test --source synth --device cpu --win 128 --overlap 16 --out-dir work/eval/bevnet-smoke
bordereye-bev-evaluate --weights work/runs/bevnetdeep-smoke/bevnetdeep.pt --dataset-dir work/bev-smoke --split test --source synth --device cpu --win 128 --overlap 16 --out-dir work/eval/bevnetdeep-smoke
```

Each training run writes a best checkpoint, a `*_last.pt` checkpoint, and
`train_log.csv`. Each evaluation writes `summary.json` and per-tile metrics.
Smoke training uses a single tile for two epochs and reuses it for internal
validation. Treat the results as a check that the pipeline runs.

## Prepare and manage training data

Keep raw data and processed tiles in separate directories. Set
`BORDEREYE_DATASETS_DIR` to the raw data root before running the builder. Its
default is `work/datasets` in the checkout. Use `--out` when building tiles
and `--dataset-dir` when training or evaluating them. The latter overrides
`BORDEREYE_BEV_DATASET_DIR`.

| Source | Raw inputs or preparation | Labels | Dataset page |
| --- | --- | --- | --- |
| `synth`, `synthsparse` | Built in. Pass `--scan-profile` to select the sparse scan simulation. | Ground-truth boxes and masks | Generated locally |
| `dales` | `DALESObjects/train/*_new.ply` and `DALESObjects/test/*_new.ply` | Instance-derived boxes and masks | [University of Dayton DALES Objects](https://sites.google.com/a/udayton.edu/vasari1/research/earth-vision/dales) |
| `yuto` | `YutoSemantic/v1/*.las`. The builder holds out whole LAS files for testing. | Semantic masks and pseudo-boxes | [YUTO Semantic](https://yutosemantic.ausmlab.com/) |
| `eclair` | `ECLAIR/dataset/labels.json` and `ECLAIR/dataset/pointclouds/pointcloud_*.laz` | Semantic masks and pseudo-boxes | [ECLAIR dataset](https://github.com/SharperShape/eclair-dataset) |
| `isprs` | `Urban/3DLabeling/Vaihingen3D_Traininig.pts` and `Vaihingen3D_EVAL_WITH_REF.pts` | Semantic masks and pseudo-boxes | [ISPRS 3D semantic labeling](https://isprs.org/resources/datasets/benchmarks/UrbanSemLab/default.aspx) |
| `wisar` | `points_*.tar` and `labels.tar` under the WiSAR3D root. Run the full-strip builder with a compatible `csfground` executable. | Labeled vehicle boxes and derived masks | [WiSAR3D downloads](https://cgmdata.ece.technion.ac.il/public/data/WiSAR3D/) |

Supply the real source files separately. Select sources explicitly because
the builder's `all` preset omits `synthsparse` and `wisar`. The following
example builds the four sources for the v19 vehicle recipe. Replace
`/path/to/wisar` and `/path/to/csf` with local paths.

```bash
python -m scripts.bev.build_wisar_official_full_strips --wisar-dir /path/to/wisar --csf-exe /path/to/csf --out work/wisar-vehicle
python -m bordereye.ml.bev.data.build_dataset --sources synth,synthsparse,dales,wisar --wisar-dataset-dir work/wisar-vehicle --out work/bev_dataset_v7 --cell 0.20 --no-viz
python -m scripts.bev.tile_manifest --dataset-dir work/bev_dataset_v7
```

Add `yuto,eclair,isprs` to the builder's source list for the seven-source v20
recipes. The unified builder imports WiSAR training tiles. To score the
official WiSAR holdout, point the evaluator at `work/wisar-vehicle`, which
contains its separate `test/` tiles. Keep the 22-class WiSAR variant in a
separate dataset directory. [WiSAR benchmark notes](BEV_FINAL_MODELS.md#wisar3d-22-class-benchmark-line)

Both models consume the same versioned NPZ layout under `train/` and
`test/`. Use names such as `dales_5080_54400.npz` so source-specific
evaluation can select them. A tile contains a float32 `channels[C,H,W]`
array, ordered `channel_names`, XY `origin`, `cell` in metres, `source`,
`source_split`, and the label arrays. `seg_mask` represents observed
vehicle pixels. `fp_mask` can carry the prepared footprint target.
`boxes_valid`, `boxes_pseudo`, and `boxes_ignore` contain rows of
`[cx, cy, length, width, yaw_degrees, z_center_hag, height]`. Reuse the
library's channel builder and NPZ writer when adapting another labeled
source. [Channel and NPZ implementation](../bordereye/ml/bev/data/bev_dataset.py)

Use the same cell size and ordered schema across the selected tiles.
`generic_v2` stores 18 channels. Training with `--use-channels default`
selects the canonical 12 when available. Change the dataset output directory
when changing grid size, channels, or split. The builder skips existing
tiles by default. Regenerate `tile_manifest.csv` after adding or editing
tiles and check the reported counts for every expected source and split.

Split by independent survey, strip, or scene before tiling. Keep test tiles
outside the training pool. Use `--split-manifest` to freeze the internal
train/validation split. Its JSON has nonempty `train_tiles` and `val_tiles`
lists of NPZ basenames that together cover every eligible training tile
exactly once. Retain the recipe, seeds, split manifest, and source versions
with each run. Include box-labeled tiles with positive detection weight in
training and validation.

To review labels in a browser, install `.[bev-editor]` and run
`bordereye-bev-label-editor --dataset-dir work/bev_dataset_v7`. The local
editor writes sidecars under `_edits/`. Preview a bake with
`python -m bordereye.ml.bev.label_editor.apply_edits --dataset-dir work/bev_dataset_v7 --split train --dry-run`.
Run the same command without `--dry-run` to update the selected training
tiles in place. Regenerate the tile manifest after the bake.

## Train on a prepared dataset

For a fresh vehicle detector, choose sources with ground-truth boxes. The two
commands below use the same DALES tiles and separate output directories.
Use `--device auto` to select an available backend, or `cpu`, `cuda`, or `mps`
to select one explicitly. Set crop size and batch size for your tiles and
device.

```bash
bordereye-bev-train --arch v1 --dataset-dir work/bev_dataset_v7 --sources dales --device auto --output-dir work/runs/bevnet --out-name bevnet.pt
bordereye-bev-train --arch deep --dataset-dir work/bev_dataset_v7 --sources dales --device auto --output-dir work/runs/bevnetdeep --out-name bevnetdeep.pt
```

For the retained BevNetDeep recipes, fetch the model checkpoints with Git LFS.
The recipes contain the original source and loss settings. Use data with
the expected sources and 12-channel model contract. [Checkpoint guide](../models/README.md)

```bash
git lfs pull
bordereye-bev-train --config bordereye/ml/bev/configs/v19_final.json --resume v19-bootstrap --seed 123 --dataset-dir work/bev_dataset_v7 --output-dir work/runs/v19 --out-name v19.pt
bordereye-bev-train --config bordereye/ml/bev/configs/v20_final_slowteacher.json --resume v20-bootstrap --seed 42 --dataset-dir work/bev_dataset_v7 --output-dir work/runs/v20 --out-name v20.pt
```

To train the v20 bootstrap from scratch, use `configs/v20_bootstrap.json`
from the same config directory with its own output directory and omit
`--resume`. For v20, YUTO, ECLAIR, and ISPRS provide segmentation
supervision. Their detection loss weight is zero.

`--resume <checkpoint>` warm-starts model weights. To continue the same
training run with its optimizer, scheduler, and epoch state, reuse the
original run arguments and pass `--resume <run>/<name>_last.pt
--resume-training-state`. Keep the model architecture, ordered channels,
labels, and split consistent. Verify the input checkpoint exists before
resuming because the trainer can fall back to fresh initialization if it
is missing.

## Evaluate and run inference

Use the held-out `test` split for reporting. Choose a fixed `--conf` on
validation data before reporting test results. Replace the checkpoint in
any inference command with the best `.pt` from either training workflow.

```bash
bordereye-bev-evaluate --weights v20 --dataset-dir work/bev_dataset_v7 --source dales --split test --conf 0.30 --out-dir work/eval/dales-v20
bordereye-bev-detect --weights v20 --input survey.laz --output-dir work/predictions/survey --device auto
bordereye-bev-jeli --weights v20 --ground ground.las --off-ground objects.las --out work/predictions/jeli --device auto
```

For one cloud, `bordereye-bev-detect` uses LAS ground class 2 when usable
and falls back to progressive morphological ground filtering. It writes
detection JSON, vehicle-center GeoJSON, and an ER Mapper segmentation
mask by default. The point cloud must have a known coordinate reference
system for a nonempty GeoJSON export. Pass `--crs-name` for metadata-free
inputs whose CRS you know. For repeated in-memory prediction, load the
checkpoint once with `BevPredictor`. [Python API example](../README.md#bevnet-and-bevnetdeep)
