# BEV examples

Install the dependencies and run the examples from the repository root.

```bash
pip install -e ".[bev,io]"

python examples/bev/evaluate.py --weights /models/final.pt --source all --device cuda

python examples/bev/jeli_inference.py --weights /models/final.pt \
  --ground /data/jeli_ground.las --off-ground /data/jeli_off_ground.las
```

Training uses an explicit recipe and optional warm-start weights:

```bash
bordereye-bev-train --config /recipes/final.json --resume /models/bootstrap.pt --device cuda
```
