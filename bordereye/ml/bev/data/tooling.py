"""Shared dataset I/O and selection infrastructure for BEV maintenance scripts.

Standalone maintenance and research scripts import this module instead of
duplicating dataset discovery, NPZ I/O, and tile-selection code.

Provides the universal building blocks the tools share:

* project roots and the run-output directory,
* dataset resolution (``--dataset-dir`` default: $BORDEREYE_BEV_DATASET_DIR,
  else the newest ``bordereye_lib/data/bev_dataset_v*``),
* tile discovery over flat and train/-test/ layouts with source/split filters,
* cloud-placeholder-safe NPZ reads,
* the OBB footprint rasterizer used by every audit.
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np

# ── shared paths ───────────────────────────────────────────────────────────────
from bordereye.ml.bev.data.paths import dataset_root, output_root, project_root
from bordereye.ml.bev.data.selection import parse_csv_set, source_from_filename

PROJECT_ROOT = project_root()  # .../BorderEye
DATA_ROOT = dataset_root().parent
OUTPUT_DIR = output_root()


# ── dataset resolution ─────────────────────────────────────────────────────────


def default_dataset_dir() -> Path | None:
    """Configured dataset, or the newest library-owned ``bev_dataset_v<N>``."""
    env = os.environ.get("BORDEREYE_BEV_DATASET_DIR", "").strip()
    if env:
        return Path(env)
    best: tuple[int, Path] | None = None
    for p in DATA_ROOT.glob("bev_dataset_v*"):
        m = re.fullmatch(r"bev_dataset_v(\d+).*", p.name)
        if p.is_dir() and m:
            ver = int(m.group(1))
            if best is None or ver > best[0]:
                best = (ver, p)
    return best[1] if best else None


def resolve_dataset_dir(value: str) -> Path:
    """Resolve a --dataset-dir value; '' means the discovered default."""
    if value.strip():
        p = Path(value)
        return p if p.is_absolute() else (PROJECT_ROOT / p)
    p = default_dataset_dir()
    if p is None:
        raise FileNotFoundError(
            "no dataset directory: pass --dataset-dir, set BORDEREYE_BEV_DATASET_DIR, "
            f"or create bordereye_lib/data/bev_dataset_v<N> (searched {DATA_ROOT})"
        )
    return p


# ── argparse building blocks ───────────────────────────────────────────────────


def add_tile_args(
    p: argparse.ArgumentParser,
    *,
    sources: str = "all",
    splits: str = "train,test",
    max_tiles: int = 0,
) -> None:
    """Standard tile-selection options shared by every dataset tool."""
    p.add_argument(
        "--dataset-dir",
        default="",
        help="BEV NPZ dataset root; default: $BORDEREYE_BEV_DATASET_DIR or the "
        "newest bordereye_lib/data/bev_dataset_v<N>",
    )
    p.add_argument("--sources", default=sources, help="comma-separated source prefixes, or 'all'")
    p.add_argument(
        "--splits", default=splits, help="comma-separated split subdirs (train,test), or 'all'"
    )
    p.add_argument(
        "--max-tiles", type=int, default=max_tiles, help="stop after this many tiles; 0 = no limit"
    )


# ── tile discovery ─────────────────────────────────────────────────────────────


def iter_tiles(
    dataset_dir: Path | str,
    *,
    sources: set[str] | str | None = None,
    splits: set[str] | str | None = None,
    max_tiles: int = 0,
) -> list[Path]:
    """Discover NPZ tiles in flat or train/+test/ layouts, filtered and sorted.

    Raises FileNotFoundError when nothing matches — a silently empty selection
    turns audits into false "everything is fine" reports.
    """
    ds = Path(dataset_dir)
    if isinstance(sources, str):
        sources = parse_csv_set(sources)
    if isinstance(splits, str):
        splits = parse_csv_set(splits)

    flat = [p for p in sorted(ds.glob("*.npz")) if not p.name.endswith(".tmp.npz")]
    paths: list[Path] = []
    if flat:
        paths = flat
    else:
        for sub in ("train", "test"):
            if splits is not None and sub not in splits:
                continue
            paths.extend(
                p for p in sorted((ds / sub).glob("*.npz")) if not p.name.endswith(".tmp.npz")
            )
    if sources is not None:
        paths = [p for p in paths if source_from_filename(p) in sources]
    if not paths:
        raise FileNotFoundError(
            f"no .npz tiles under {ds} (sources={sorted(sources) if sources else 'all'}, "
            f"splits={sorted(splits) if splits else 'all'}; flat and train/+test/ checked)"
        )
    if max_tiles and max_tiles > 0:
        paths = paths[:max_tiles]
    return paths


# ── NPZ IO ─────────────────────────────────────────────────────────────────────


class CloudPlaceholderError(OSError):
    """The file exists in the directory listing but its bytes are cloud-only."""


def load_npz(path: Path):
    """np.load with an actionable error for OneDrive cloud-only placeholders."""
    try:
        return np.load(path, allow_pickle=False)
    except OSError as exc:
        if getattr(exc, "errno", None) == 22:
            raise CloudPlaceholderError(
                f"{path} is a cloud-only OneDrive placeholder; enable "
                "'Always keep on this device' on the dataset folder and retry"
            ) from exc
        raise


def channel_names_list(npz) -> list[str]:
    """Return an NPZ channel schema as plain Python strings."""
    if "channel_names" not in npz:
        return []
    return [str(x) for x in npz["channel_names"].tolist()]


# ── geometry ───────────────────────────────────────────────────────────────────


def obb_footprint(
    box, origin, cell: float, shape
) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    """Rasterise one [cx,cy,L,W,theta_deg,...] box onto the tile grid.

    Returns ((r0, r1, c0, c1), inside_bool) on the clipped window, or None when
    the box falls outside the raster.
    """
    H, W = shape
    cx, cy, L, Wd, thd = (float(v) for v in np.asarray(box, np.float64)[:5])
    th = np.deg2rad(thd)
    rad = int(np.ceil(0.5 * np.hypot(L, Wd) / cell)) + 2
    col = round((cx - float(origin[0])) / cell)
    row = round(H - (cy - float(origin[1])) / cell)
    r0, r1 = max(0, row - rad), min(H, row + rad + 1)
    c0, c1 = max(0, col - rad), min(W, col + rad + 1)
    if r1 <= r0 or c1 <= c0:
        return None
    yy, xx = np.mgrid[r0:r1, c0:c1]
    x = float(origin[0]) + (xx + 0.5) * cell
    y = float(origin[1]) + (H - yy - 0.5) * cell
    dx, dy = x - cx, y - cy
    ca, sa = np.cos(th), np.sin(th)
    inside = (np.abs(dx * ca + dy * sa) <= L / 2) & (np.abs(-dx * sa + dy * ca) <= Wd / 2)
    return (r0, r1, c0, c1), inside


# ── per-tile driver ────────────────────────────────────────────────────────────
