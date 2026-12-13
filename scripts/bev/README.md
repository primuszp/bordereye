# BEV workflows

These wrappers contain no machine-specific or model-version paths. Weights and
training recipes are always supplied explicitly.

Install `bordereye[bev]` for training/evaluation and `bordereye[bev,io]` when
using the Jeli LAS/LAZ runner.

```powershell
.\scripts\bev\train.ps1 -ExtraArgs "--config", "recipe.json", "--device", "cuda"
.\scripts\bev\evaluate.ps1 -Weights "final.pt" -ExtraArgs "--source", "dales"
.\scripts\bev\run_jeli.ps1 -Weights "final.pt" -ExtraArgs "--ground", "ground.las", "--off-ground", "objects.las"
```

Platform-independent Python examples are available in `examples/bev/`.

## BevNet and BevNetDeep

[Data preparation, training, evaluation, and inference](../../docs/BEV_WORKFLOW.md)

Both architectures are in `bordereye/ml/bev/core/nn_backbones.py`. Use the
recipes in `bordereye/ml/bev/configs/` to train and a compatible checkpoint to
evaluate or predict. Both architectures share the channel, training and
inference APIs under `bordereye.ml.bev`.

Dataset maintenance, WiSAR ingestion, rendering, and smoke utilities are also
standalone Python scripts in this directory. Run them from the repository root.

```powershell
python scripts/bev/tile_manifest.py
python scripts/bev/channel_contract_audit.py
python scripts/bev/render_label_audit.py --sources yuto,eclair,isprs
```
