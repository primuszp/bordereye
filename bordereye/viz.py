"""Lightweight visualisation helpers (matplotlib imported lazily)."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import plotstyle


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("matplotlib is required for visualisation") from exc
    return plt


def plot_instances_with_obb(
    out_path: str | Path,
    instances: Sequence[tuple[str, np.ndarray, np.ndarray | None]],
    *,
    class_colors: dict[str, str],
    rejected_xy: np.ndarray | None = None,
    title: str | None = None,
    point_size: float = 1.0,
    dpi: int = plotstyle.DPI_SCREEN,
    figsize: tuple[float, float] = (18.0, 18.0),
) -> Path:
    """Render an instance-segmentation overview with oriented bounding boxes.

    Args:
        out_path:     PNG output path.
        instances:    Sequence of ``(class_name, points_xy (M,2), obb_vertices (4,2)|None)``.
                      Each instance's points are drawn in its class colour and its
                      OBB outline overlaid — this is the box used for training.
        class_colors: Mapping ``class_name -> matplotlib colour``.
        rejected_xy:  Optional (K,2) points dropped by clustering/bbox filtering,
                      drawn faint grey for context (esp. useful for LAS-semantic tiles).
        title:        Optional figure title.
        point_size:   Scatter marker size.
        dpi/figsize:  Output resolution controls.

    Returns:
        The output path.
    """
    plt = _require_matplotlib()
    from matplotlib.patches import Polygon as MplPolygon

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")

    if rejected_xy is not None and len(rejected_xy):
        ax.scatter(rejected_xy[:, 0], rejected_xy[:, 1], s=point_size * 0.5,
                   c="0.8", linewidths=0, label="rejected", zorder=1)

    per_class_counts: dict[str, int] = {}
    for class_name, pts_xy, obb_vertices in instances:
        color = class_colors.get(class_name, "black")
        per_class_counts[class_name] = per_class_counts.get(class_name, 0) + 1
        if pts_xy is not None and len(pts_xy):
            ax.scatter(pts_xy[:, 0], pts_xy[:, 1], s=point_size, c=color,
                       linewidths=0, alpha=0.6, zorder=2)
        if obb_vertices is not None and len(obb_vertices) >= 3:
            ax.add_patch(MplPolygon(obb_vertices, closed=True, fill=False,
                                    edgecolor=color, linewidth=0.8, zorder=3))

    # Legend with per-class instance counts.
    handles = []
    for class_name, color in class_colors.items():
        n = per_class_counts.get(class_name, 0)
        handles.append(plt.Line2D([0], [0], marker="s", linestyle="",
                                   markerfacecolor=color, markeredgecolor=color,
                                   label=f"{class_name} ({n})"))
    if rejected_xy is not None and len(rejected_xy):
        handles.append(plt.Line2D([0], [0], marker="s", linestyle="",
                                   markerfacecolor="0.8", markeredgecolor="0.8",
                                   label="rejected"))
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=12, framealpha=0.9)

    if title:
        ax.set_title(title, fontsize=14)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_vehicle_matching(
    out_path: str | Path,
    *,
    gt_points: dict[str, np.ndarray],
    accepted_obbs: Sequence[tuple[str, np.ndarray]],
    rejected_points: np.ndarray | None = None,
    class_colors: dict[str, str] | None = None,
    title: str | None = None,
    point_size: float = 1.5,
    obb_linewidth: float = 1.4,
    dpi: int = plotstyle.DPI_SCREEN,
    figsize: tuple[float, float] = (22.0, 22.0),
) -> Path:
    """Render candidate↔instance matching: GT instance points + training OBBs.

    Args:
        out_path:        PNG output path.
        gt_points:       ``class_name -> (N,2)`` ground-truth/derived instance points.
        accepted_obbs:   Sequence of ``(class_name, corners (4,2))`` — the OBBs of
                         accepted candidates (the boxes whose point clouds are
                         extracted for training).
        rejected_points: Optional (K,2) points for context (e.g. unmatched vehicle pts).
        class_colors:    ``class_name -> colour`` (defaults: car=blue, truck=red).
        title:           Figure title.
    """
    plt = _require_matplotlib()
    from matplotlib.patches import Polygon as MplPolygon

    colors = class_colors or {"car": "tab:blue", "truck": "tab:red"}
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")

    if rejected_points is not None and len(rejected_points):
        ax.scatter(rejected_points[:, 0], rejected_points[:, 1], s=point_size * 0.4,
                   c="0.82", linewidths=0, zorder=1)

    # GT instance points (faint, filled scatter)
    for class_name, pts in gt_points.items():
        if pts is None or len(pts) == 0:
            continue
        ax.scatter(pts[:, 0], pts[:, 1], s=point_size, c=colors.get(class_name, "gray"),
                   linewidths=0, alpha=0.35, zorder=2)

    # Accepted candidate OBBs (the training boxes), solid coloured outline
    obb_counts: dict[str, int] = {}
    for class_name, corners in accepted_obbs:
        obb_counts[class_name] = obb_counts.get(class_name, 0) + 1
        ax.add_patch(MplPolygon(corners, closed=True, fill=False,
                                edgecolor=colors.get(class_name, "k"),
                                linewidth=obb_linewidth, zorder=3))

    handles = []
    for class_name, color in colors.items():
        handles.append(plt.Line2D([0], [0], marker="s", linestyle="",
                                   markerfacecolor=color, markeredgecolor=color,
                                   label=f"{class_name} GT pts"))
        handles.append(plt.Line2D([0], [0], marker="None", color=color, linewidth=2,
                                   label=f"{class_name} OBB ({obb_counts.get(class_name, 0)})"))
    if rejected_points is not None and len(rejected_points):
        handles.append(plt.Line2D([0], [0], marker="s", linestyle="",
                                   markerfacecolor="0.82", markeredgecolor="0.82",
                                   label="unmatched pts"))
    ax.legend(handles=handles, loc="upper right", fontsize=12, framealpha=0.9)

    if title:
        ax.set_title(title, fontsize=15)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_candidate_debug(
    out_path: str | Path,
    *,
    instance_obbs: Sequence[tuple[str, np.ndarray]],
    hole_obbs: Sequence[tuple[np.ndarray, float, bool]],
    blob_obbs: Sequence[tuple[np.ndarray, float, bool]],
    class_colors: dict[str, str] | None = None,
    annotate_iou: bool = True,
    iou_fontsize: float = 4.0,
    title: str | None = None,
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
    dpi: int = plotstyle.DPI_PRINT,
    figsize: tuple[float, float] = (26.0, 26.0),
) -> Path:
    """Debug raster: real instance OBBs vs hole-OBB vs blob-OBB + IoU overlap.

    Args:
        instance_obbs: ``(class_name, corners (4,2))`` real/derived instance OBBs.
        hole_obbs:     ``(corners (4,2), iou, accepted)`` hole-derived candidate OBBs.
        blob_obbs:     ``(corners (4,2), iou, accepted)`` blob-derived candidate OBBs.
        annotate_iou:  Write the IoU value at each candidate centroid (zoom to read).
    """
    plt = _require_matplotlib()
    from matplotlib.patches import Polygon as MplPolygon

    colors = class_colors or {"car": "tab:blue", "truck": "tab:red"}
    HOLE_C, BLOB_C = "tab:orange", "tab:green"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")

    # real/derived instance OBBs — solid, filled translucent
    for class_name, corners in instance_obbs:
        c = colors.get(class_name, "0.4")
        ax.add_patch(MplPolygon(corners, closed=True, fill=True, facecolor=c,
                                edgecolor=c, alpha=0.18, linewidth=1.0, zorder=2))

    def _draw(obbs, color):
        for corners, iou, accepted in obbs:
            ax.add_patch(MplPolygon(
                corners, closed=True, fill=False, edgecolor=color,
                linewidth=1.1 if accepted else 0.6,
                linestyle="-" if accepted else "--", zorder=3))
            if annotate_iou and iou > 0:
                cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
                ax.text(cx, cy, f"{iou:.2f}", fontsize=iou_fontsize, color=color,
                        ha="center", va="center", zorder=4)

    _draw(hole_obbs, HOLE_C)
    _draw(blob_obbs, BLOB_C)

    # Fix axis limits to the (bounded) instance-OBB extent so a stray candidate
    # OBB cannot blow up the figure via equal-aspect autoscaling.
    if xlim is not None and ylim is not None:
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
    else:
        ref = [c for _, c in instance_obbs]
        if not ref:
            ref = [c for c, _, _ in (*hole_obbs, *blob_obbs)]
        if ref:
            allc = np.vstack(ref)
            margin = 10.0
            ax.set_xlim(allc[:, 0].min() - margin, allc[:, 0].max() + margin)
            ax.set_ylim(allc[:, 1].min() - margin, allc[:, 1].max() + margin)

    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=colors["car"],
                   markeredgecolor=colors["car"], alpha=0.4, label="car instance OBB"),
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=colors["truck"],
                   markeredgecolor=colors["truck"], alpha=0.4, label="truck instance OBB"),
        plt.Line2D([0], [0], color=HOLE_C, linewidth=2,
                   label=f"hole OBB ({len(hole_obbs)})"),
        plt.Line2D([0], [0], color=BLOB_C, linewidth=2,
                   label=f"blob OBB ({len(blob_obbs)})"),
        plt.Line2D([0], [0], color="0.3", linewidth=1.4, linestyle="-", label="accepted"),
        plt.Line2D([0], [0], color="0.3", linewidth=1.0, linestyle="--", label="rejected"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=12, framealpha=0.9)
    if title:
        ax.set_title(title, fontsize=15)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


__all__ = ["plot_candidate_debug", "plot_instances_with_obb", "plot_vehicle_matching"]
