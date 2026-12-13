"""Label-audit rendering library for BEV NPZ tiles.

Layered, side-effect-free building blocks for visual label inspection:

  TileLabels     — immutable snapshot of everything a tile stores about labels
                   (background channel, seg/fp masks, OBB sets, geometry).
  GridTransform  — the single place where world <-> pixel conversion lives.
  content_windows — proposes fixed-size crop windows that contain label
                   content, so vehicles are rendered at a readable scale
                   instead of 2-3 px on a full-tile overview.
  RenderStyle    — all colours/line widths/toggles in one value object.
  render_window  — draws one crop (background + contours + boxes) on an Axes.

I/O policy: TileLabels.from_npz is the only function that touches disk; every
renderer takes in-memory arrays and a matplotlib Axes. CLI batching, figure
layout and file naming belong to scripts/bev/render_label_audit.py, not here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from bordereye.ml.bev.core.nn_contract import box_corners

__all__ = [
    "GridTransform",
    "RenderStyle",
    "TileLabels",
    "Window",
    "content_windows",
    "render_window",
]


# ── Geometry ──────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class GridTransform:
    """World <-> pixel mapping for one BEV grid (y-up world, row-down image)."""
    origin_x: float
    origin_y: float
    cell: float
    height: int  # grid rows

    def world_to_px(self, x: np.ndarray | float, y: np.ndarray | float):
        col = (np.asarray(x, np.float64) - self.origin_x) / self.cell
        row = self.height - (np.asarray(y, np.float64) - self.origin_y) / self.cell
        return col, row

    def box_polygon_px(self, box: np.ndarray) -> np.ndarray:
        """(7,) box row [cx, cy, L, W, theta_deg, z, h] -> (4, 2) pixel corners."""
        verts = box_corners(float(box[0]), float(box[1]), float(box[2]),
                            float(box[3]), float(np.deg2rad(box[4])))
        col, row = self.world_to_px(verts[:, 0], verts[:, 1])
        return np.column_stack([col, row])


@dataclass(frozen=True)
class Window:
    """One crop region in pixel coordinates: rows [r0, r1), cols [c0, c1)."""
    r0: int
    r1: int
    c0: int
    c1: int

    @property
    def extent(self):
        """imshow extent so overlay pixel coordinates stay in tile space."""
        return (self.c0, self.c1, self.r1, self.r0)


# ── Tile data ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class TileLabels:
    """Everything one NPZ tile stores about labels, decoupled from the file."""
    name: str
    source: str
    split: str
    grid: GridTransform
    background: np.ndarray            # (H, W) float32 vehicle-cell values
    background_name: str
    seg_mask: np.ndarray              # (H, W) bool — semantic vehicle points
    fp_mask: np.ndarray               # (H, W) bool — footprint training target
    boxes_valid: np.ndarray           # (N, 7) GT OBBs
    boxes_pseudo: np.ndarray          # (M, 7) pseudo OBBs
    boxes_pseudo_score: np.ndarray    # (M,) teacher scores (empty if absent)

    PREFERRED_BACKGROUNDS = ("veh_h_p50", "veh_hmax", "veh_h_p90")

    @classmethod
    def from_npz(cls, path: Path | str,
                 background_channel: str | None = None) -> TileLabels:
        path = Path(path)
        with np.load(path, allow_pickle=False) as d:
            names = tuple(str(x) for x in d["channel_names"].tolist())
            bg_name = background_channel or next(
                (n for n in cls.PREFERRED_BACKGROUNDS if n in names), names[0])
            if bg_name not in names:
                raise KeyError(f"{path.name}: channel {bg_name!r} not in {names}")
            background = d["channels"][names.index(bg_name)].astype(np.float32)
            H, W = background.shape
            zeros_mask = np.zeros((H, W), bool)
            zeros_boxes = np.zeros((0, 7), np.float32)
            pseudo = d.get("boxes_pseudo", zeros_boxes)
            score = (d["boxes_pseudo_score"]
                     if "boxes_pseudo_score" in d
                     and len(d["boxes_pseudo_score"]) == len(pseudo)
                     else np.zeros((len(pseudo),), np.float32))
            return cls(
                name=path.stem,
                source=str(d["source"]) if "source" in d else path.stem.split("_")[0],
                split=str(d["source_split"]) if "source_split" in d else "",
                grid=GridTransform(float(d["origin"][0]), float(d["origin"][1]),
                                   float(d["cell"]), H),
                background=background,
                background_name=bg_name,
                seg_mask=(d["seg_mask"].astype(bool) if "seg_mask" in d else zeros_mask),
                fp_mask=(d["fp_mask"].astype(bool) if "fp_mask" in d else zeros_mask),
                boxes_valid=(d.get("boxes_valid", zeros_boxes)).astype(np.float32),
                boxes_pseudo=np.asarray(pseudo, np.float32),
                boxes_pseudo_score=np.asarray(score, np.float32),
            )

    def box_centers_px(self, boxes: np.ndarray) -> np.ndarray:
        if len(boxes) == 0:
            return np.zeros((0, 2), np.float64)
        col, row = self.grid.world_to_px(boxes[:, 0], boxes[:, 1])
        return np.column_stack([row, col])


# ── Window proposal ───────────────────────────────────────────────────────────

def content_windows(tile: TileLabels, *, win_px: int = 256,
                    margin_px: int = 16) -> list[Window]:
    """Fixed-size windows covering every labelled region of a tile.

    Fixed windows keep the metric scale identical across all crops (win_px
    cells per image), which makes vehicle size errors directly comparable
    between crops and tiles. A window is kept when it contains seg/fp mask
    pixels or a box center; windows are anchored on content bounding boxes so
    isolated vehicles land near the crop center rather than a corner.
    """
    H, W = tile.seg_mask.shape
    content = tile.seg_mask | tile.fp_mask
    centers = np.concatenate([tile.box_centers_px(tile.boxes_pseudo),
                              tile.box_centers_px(tile.boxes_valid)], axis=0)
    for row, col in centers:
        r, c = round(row), round(col)
        if 0 <= r < H and 0 <= c < W:
            content[r, c] = True
    if not content.any():
        return []

    # Cluster content coarsely (one window may host several vehicles).
    lab, _n = ndi.label(ndi.binary_dilation(content, iterations=margin_px))
    windows: list[Window] = []
    covered = np.zeros_like(content)
    for sl in ndi.find_objects(lab):
        region = content[sl]
        if not region.any():
            continue
        rc, cc = (sl[0].start + sl[0].stop) // 2, (sl[1].start + sl[1].stop) // 2
        # Tile the cluster bounding box with win_px windows centred on it.
        rows = range(max(0, sl[0].start - margin_px), sl[0].stop + margin_px, win_px)
        cols = range(max(0, sl[1].start - margin_px), sl[1].stop + margin_px, win_px)
        small = (sl[0].stop - sl[0].start <= win_px - 2 * margin_px
                 and sl[1].stop - sl[1].start <= win_px - 2 * margin_px)
        anchors = ([(rc - win_px // 2, cc - win_px // 2)] if small
                   else [(r, c) for r in rows for c in cols])
        for r0, c0 in anchors:
            r0 = int(np.clip(r0, 0, max(0, H - win_px)))
            c0 = int(np.clip(c0, 0, max(0, W - win_px)))
            w = Window(r0, min(H, r0 + win_px), c0, min(W, c0 + win_px))
            sub = content[w.r0:w.r1, w.c0:w.c1] & ~covered[w.r0:w.r1, w.c0:w.c1]
            if not sub.any():
                continue
            covered[w.r0:w.r1, w.c0:w.c1] = True
            windows.append(w)
    return windows


# ── Rendering ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RenderStyle:
    """All appearance decisions in one place; renderers take no loose kwargs."""
    background_cmap: str = "inferno"
    background_gamma: float = 0.6         # lift faint sparse returns
    seg_cells_only: bool = True           # background = channel values AT seg
                                          # cells only (label evidence); False
                                          # shows the whole height-band channel
    context_alpha: float = 0.0            # 0 disables; >0 draws the full band
                                          # channel dimmed underneath for context
    seg_contour_color: str = "#00e5ff"    # cyan — semantic point mask boundary
    seg_contour_width: float = 1.2
    fp_contour_color: str = "#ff3030"     # red — footprint training target
    fp_contour_width: float = 1.0
    pseudo_box_color: str = "#7CFC00"     # lawn green — pseudo OBB
    pseudo_box_width: float = 1.4
    valid_box_color: str = "#ffd700"      # gold — GT OBB
    valid_box_width: float = 1.4
    show_seg_contour: bool = True
    show_fp_contour: bool = False
    show_pseudo_boxes: bool = True
    show_valid_boxes: bool = True
    show_scores: bool = False

    def with_overrides(self, **kw) -> RenderStyle:
        return replace(self, **kw)


def _draw_mask_contour(ax, mask: np.ndarray, window: Window,
                       color: str, width: float) -> None:
    sub = mask[window.r0:window.r1, window.c0:window.c1]
    if not sub.any():
        return
    yy = np.arange(window.r0, window.r1) + 0.5
    xx = np.arange(window.c0, window.c1) + 0.5
    ax.contour(xx, yy, sub.astype(np.float32), levels=[0.5],
               colors=[color], linewidths=width)


def _draw_boxes(ax, tile: TileLabels, boxes: np.ndarray, scores: np.ndarray | None,
                window: Window, color: str, width: float, show_scores: bool) -> None:
    from matplotlib.patches import Polygon

    for i, b in enumerate(boxes):
        poly = tile.grid.box_polygon_px(b)
        rows, cols = poly[:, 1], poly[:, 0]
        if (rows.max() < window.r0 or rows.min() >= window.r1
                or cols.max() < window.c0 or cols.min() >= window.c1):
            continue
        ax.add_patch(Polygon(poly, closed=True, fill=False,
                             edgecolor=color, linewidth=width))
        if show_scores and scores is not None and i < len(scores):
            ax.annotate(f"{scores[i]:.2f}", (cols.mean(), rows.min() - 1),
                        color=color, fontsize=6, ha="center")


def render_window(ax, tile: TileLabels, window: Window,
                  style: RenderStyle | None = None) -> None:
    """Draw one crop: vehicle-cell background, mask contours, OBB outlines."""
    style = style or RenderStyle()
    ax.set_facecolor("black")
    band = tile.background[window.r0:window.r1, window.c0:window.c1]
    vmax = float(band.max())
    norm = (band / vmax) ** style.background_gamma if vmax > 0 else band
    if style.seg_cells_only:
        if style.context_alpha > 0:
            ax.imshow(norm, extent=window.extent, cmap="gray",
                      vmin=0.0, vmax=1.0, alpha=style.context_alpha,
                      interpolation="nearest")
        seg = tile.seg_mask[window.r0:window.r1, window.c0:window.c1]
        # Brightness floor: the low end of the colormap is nearly black, and a
        # low vehicle (dark value) on the black canvas would be invisible.
        img = np.ma.masked_where(~seg, 0.35 + 0.65 * norm)
        ax.imshow(img, extent=window.extent, cmap=style.background_cmap,
                  vmin=0.0, vmax=1.0, interpolation="nearest")
    else:
        ax.imshow(norm, extent=window.extent, cmap=style.background_cmap,
                  vmin=0.0, vmax=1.0, interpolation="nearest")
    if style.show_seg_contour:
        _draw_mask_contour(ax, tile.seg_mask, window,
                           style.seg_contour_color, style.seg_contour_width)
    if style.show_fp_contour:
        _draw_mask_contour(ax, tile.fp_mask, window,
                           style.fp_contour_color, style.fp_contour_width)
    if style.show_pseudo_boxes:
        _draw_boxes(ax, tile, tile.boxes_pseudo, tile.boxes_pseudo_score,
                    window, style.pseudo_box_color, style.pseudo_box_width,
                    style.show_scores)
    if style.show_valid_boxes:
        _draw_boxes(ax, tile, tile.boxes_valid, None, window,
                    style.valid_box_color, style.valid_box_width, False)
    ax.set_xlim(window.c0, window.c1)
    ax.set_ylim(window.r1, window.r0)
    ax.set_xticks([])
    ax.set_yticks([])
