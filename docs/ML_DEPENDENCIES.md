# BEV dependency map

The base package uses NumPy, SciPy, and pyproj. Install the extras for the BEV
workflow you use.

| Extra | Direct dependencies | Use |
|---|---|---|
| `bev-core` | `torch` | BEV model construction, checkpoint loading and programmatic inference |
| `bev` | `torch`, `matplotlib` | BevNet and BevNetDeep training and NPZ evaluation |
| `bev-editor` | `pillow` | Standalone local label editor |
| `io` | `laspy`, `lazrs` | LAS/LAZ I/O, including Jeli and LAZ dataset sources |

Recommended installations:

```bash
python -m pip install ".[bev-core]"   # model API only
python -m pip install ".[bev]"        # training + NPZ evaluation
python -m pip install ".[bev,io]"     # training/evaluation + Jeli LAS/LAZ
python -m pip install ".[bev-editor]" # label editor without Torch/Matplotlib
```

Dataset builders import Matplotlib when visualization is enabled and laspy
when reading LAS or LAZ sources.
