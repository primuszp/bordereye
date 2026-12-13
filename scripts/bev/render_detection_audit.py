"""Standalone Visualise a model's detected OBBs against the vehicle SEGMENT in the dataset.

The eval_bev overlay draws the full point cloud and scores detections against
the (incomplete) pseudo boxes, so real-but-unlabelled vehicles show up as
"false positives". This tool answers the question that actually matters on the
weak domains: given the vehicle segment the dataset stores (seg_mask / fp_mask
— the training signal), how much of it does the model cover with OBBs?

  background   = vehicle-class seg cells only (clean, like render_label_audit)
  red contour  = fp_mask (the segmentation training target)
  green->orange OBBs = model detections, coloured by confidence
  metric       = seg coverage: fraction of vehicle-seg cells inside a detected
                 OBB, and fraction of seg components with a detection.

Run:
  python scripts/bev/render_detection_audit.py --weights <best.pt> --sources yuto,eclair \
      --max-tiles 8 --conf 0.25
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")
import contextlib

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy import ndimage as ndi

from bordereye import plotstyle
from bordereye.ml.bev.core.inference import load_bevnet_checkpoint, match_detections_one_to_one, nms
from bordereye.ml.bev.core.label_viz import TileLabels, content_windows
from bordereye.ml.bev.core.nn_contract import box_corners, channel_scale
from bordereye.ml.bev.core.normalization import normalize_bev_channels, validate_norm_config
from bordereye.ml.bev.data.tooling import load_npz, resolve_dataset_dir
from bordereye.ml.bev.evaluation import run_model


def _mask_cmap(colour: str):
    """A colormap that is one flat colour — for boolean overlay masks."""
    from matplotlib.colors import ListedColormap

    return ListedColormap([colour])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--dataset-dir", default="",
                   help="BEV NPZ dataset root; default: $BORDEREYE_BEV_DATASET_DIR or the "
                        "newest bordereye_lib/data/bev_dataset_v<N>")
    p.add_argument("--sources", default="yuto,eclair,isprs")
    p.add_argument("--splits", default="test")
    p.add_argument("--max-tiles", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.25,
                   help="min detection confidence to draw/score")
    p.add_argument("--win", type=int, default=512)
    p.add_argument("--overlap", type=int, default=64)
    p.add_argument("--nms-iou", type=float, default=0.20)
    p.add_argument("--win-m", type=float, default=51.2)
    p.add_argument("--px-per-cell", type=float, default=4.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default="")
    p.add_argument("--no-viz", action="store_true",
                   help="compute coverage metrics only, skip PNG rendering")
    return p.parse_args()


def detect(model, dev, tile: TileLabels, npz_path, norm_cfg, ch_scale_ck, ck_names,
           args) -> list[dict]:
    """Sliding-window inference -> detections in WORLD coords above --conf."""
    with load_npz(npz_path) as d:
        raw = d["channels"].astype(np.float32)
        scale = ch_scale_ck if len(ch_scale_ck) == raw.shape[0] else channel_scale(d)
    ch = normalize_bev_channels(raw, scale, norm_cfg)
    run_args = SimpleNamespace(win=args.win, overlap=args.overlap, amp=True,
                               decode_score_mode="hm_seg_center_obb")
    dets_raw, _hm, _seg = run_model(ch, model, dev, run_args, tile.grid.cell,
                                    decode_conf=max(0.05, args.conf))
    dets = nms([x for x in dets_raw if x["score"] >= args.conf], args.nms_iou)
    ox, oy = tile.grid.origin_x, tile.grid.origin_y
    for x in dets:
        x["verts_local"] = x["verts"].copy()
        x["cx"] += ox
        x["cy"] += oy
        x["verts"] = x["verts"] + np.array([ox, oy], np.float32)
    return dets


def coverage_metrics(tile: TileLabels, dets: list[dict]) -> dict:
    """How much of the vehicle segment the detections cover."""
    seg = tile.seg_mask
    H, W = seg.shape
    cell = tile.grid.cell
    ox, oy = tile.grid.origin_x, tile.grid.origin_y
    covered = np.zeros((H, W), bool)
    dets_on_seg = 0                      # detections with real vehicle evidence
    for x in dets:
        th = float(x["th"])          # radians, world convention (from decode)
        cx, cy, L, Wd = x["cx"], x["cy"], x["L"], x["W"]
        rad = int(np.ceil(0.5 * np.hypot(L, Wd) / cell)) + 1
        col = int(round((cx - ox) / cell))
        row = int(round(H - (cy - oy) / cell))
        r0, r1 = max(0, row - rad), min(H, row + rad + 1)
        c0, c1 = max(0, col - rad), min(W, col + rad + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        px = ox + (xx + 0.5) * cell
        py = oy + (H - yy - 0.5) * cell
        lx = (px - cx) * np.cos(th) + (py - cy) * np.sin(th)
        ly = -(px - cx) * np.sin(th) + (py - cy) * np.cos(th)
        inside = (np.abs(lx) <= L / 2) & (np.abs(ly) <= Wd / 2)
        covered[r0:r1, c0:c1] |= inside
        # a detection is "on evidence" if >=2 vehicle-seg cells fall inside it
        if int((seg[r0:r1, c0:c1] & inside).sum()) >= 2:
            dets_on_seg += 1
    seg_total = int(seg.sum())
    seg_hit = int((seg & covered).sum())
    lab, n = ndi.label(seg)
    comp_hit = sum(1 for i in range(1, n + 1) if (covered[lab == i]).any())
    nd = len(dets)
    return {"seg_cells": seg_total,
            "seg_coverage": seg_hit / max(seg_total, 1),
            "components": n, "components_detected": comp_hit,
            "component_recall": comp_hit / max(n, 1),
            "detections": nd, "dets_on_seg": dets_on_seg,
            "det_precision": dets_on_seg / max(nd, 1)}


def pseudo_recall(tile: TileLabels, dets: list[dict], match_iou: float = 0.30) -> dict:
    """Match detections to stored pseudo OBBs for weak-label recall accounting."""
    pseudo = tile.boxes_pseudo
    if len(pseudo) == 0:
        return {"pseudo_boxes": 0, "pseudo_hit": 0, "pseudo_missed": 0, "pseudo_recall": 0.0}
    ox, oy = tile.grid.origin_x, tile.grid.origin_y
    gt_verts = [
        box_corners(b[0] - ox, b[1] - oy, b[2], b[3], np.deg2rad(b[4]))
        for b in np.asarray(pseudo, np.float32)
    ]
    local_dets = [{**d, "verts": d.get("verts_local", d["verts"] - np.array([ox, oy], np.float32))}
                  for d in dets]
    matched_gt, _matched_det, _ignore = match_detections_one_to_one(
        local_dets, gt_verts, [], match_iou)
    hit = int((matched_gt >= match_iou).sum())
    return {
        "pseudo_boxes": len(pseudo),
        "pseudo_hit": int(hit),
        "pseudo_missed": int(len(pseudo) - hit),
        "pseudo_recall": hit / max(len(pseudo), 1),
    }


def write_summary(out_dir: Path, rows: list[dict], args) -> None:
    if not rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "segment_detection_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    total_seg = sum(int(r["seg_cells"]) for r in rows)
    total_seg_hit = sum(int(round(float(r["seg_coverage"]) * int(r["seg_cells"]))) for r in rows)
    total_comp = sum(int(r["components"]) for r in rows)
    total_comp_hit = sum(int(r["components_detected"]) for r in rows)
    total_det = sum(int(r["detections"]) for r in rows)
    total_det_on_seg = sum(int(r["dets_on_seg"]) for r in rows)
    total_pseudo = sum(int(r["pseudo_boxes"]) for r in rows)
    total_pseudo_hit = sum(int(r["pseudo_hit"]) for r in rows)
    summary = {
        "tiles": len(rows),
        "conf": args.conf,
        "seg_cells": total_seg,
        "seg_coverage_micro": total_seg_hit / max(total_seg, 1),
        "component_recall_micro": total_comp_hit / max(total_comp, 1),
        "det_precision_on_seg_micro": total_det_on_seg / max(total_det, 1),
        "detections": total_det,
        "detections_on_seg": total_det_on_seg,
        "pseudo_boxes": total_pseudo,
        "pseudo_hit": total_pseudo_hit,
        "pseudo_recall_micro": total_pseudo_hit / max(total_pseudo, 1),
        "mean_seg_coverage": float(np.mean([r["seg_coverage"] for r in rows])),
        "mean_component_recall": float(np.mean([r["component_recall"] for r in rows])),
        "mean_det_precision_on_seg": float(np.mean([r["det_precision"] for r in rows])),
        "mean_pseudo_recall": float(np.mean([r["pseudo_recall"] for r in rows])),
    }
    (out_dir / "segment_detection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "segment_detection_summary.txt").write_text(
        "\n".join([
            f"tiles: {summary['tiles']}",
            f"conf: {summary['conf']:.3f}",
            f"pseudo boxes hit/all: {summary['pseudo_hit']} / {summary['pseudo_boxes']} "
            f"({summary['pseudo_recall_micro']:.1%})",
            f"seg coverage micro: {summary['seg_coverage_micro']:.1%}",
            f"component recall micro: {summary['component_recall_micro']:.1%}",
            f"detections on segment/all: {summary['detections_on_seg']} / {summary['detections']} "
            f"({summary['det_precision_on_seg_micro']:.1%})",
            f"mean per-tile seg coverage: {summary['mean_seg_coverage']:.1%}",
            f"mean per-tile component recall: {summary['mean_component_recall']:.1%}",
        ]) + "\n",
        encoding="utf-8",
    )

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].hist([r["seg_coverage"] for r in rows], bins=20, color="#0f766e", alpha=0.85)
    ax[0].set_title("per-tile segment coverage")
    ax[0].set_xlabel("covered vehicle-seg cells")
    ax[0].grid(alpha=0.2)
    ax[1].scatter([r["pseudo_recall"] for r in rows],
                  [r["component_recall"] for r in rows],
                  s=np.clip([r["pseudo_boxes"] for r in rows], 8, 120),
                  c=[r["det_precision"] for r in rows],
                  cmap="viridis", vmin=0, vmax=1, alpha=0.8)
    ax[1].set_title("pseudo recall vs segment-component recall")
    ax[1].set_xlabel("pseudo box recall")
    ax[1].set_ylabel("segment component recall")
    ax[1].set_xlim(-0.02, 1.02)
    ax[1].set_ylim(-0.02, 1.02)
    ax[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "segment_detection_plots.png", dpi=150)
    plt.close(fig)


def _draw_boxes(ax, grid, dets, window):
    import matplotlib as mpl
    lut = mpl.colormaps["summer"]   # low score -> yellow, high -> green
    for x in dets:
        v = grid.box_polygon_px(np.array([x["cx"], x["cy"], x["L"], x["W"],
                                          np.rad2deg(x["th"]), 0, 0]))
        rows, cols = v[:, 1], v[:, 0]
        if (rows.max() < window.r0 or rows.min() >= window.r1
                or cols.max() < window.c0 or cols.min() >= window.c1):
            continue
        col = lut(float(np.clip(x["score"], 0, 1)))
        ax.add_patch(Polygon(v, closed=True, fill=False, edgecolor=col, linewidth=1.5))
        ax.annotate(f"{x['score']:.2f}", (cols.mean(), rows.min() - 1),
                    color=col, fontsize=6, ha="center")


def render_tile(tile: TileLabels, dets, out_dir: Path, args):
    win_px = max(32, int(round(args.win_m / tile.grid.cell)))
    windows = content_windows(tile, win_px=win_px)
    if not windows:
        return 0
    per = 16
    inches = win_px * args.px_per_cell / 100.0
    n_sheets = (len(windows) + per - 1) // per
    for si in range(n_sheets):
        chunk = windows[si * per:(si + 1) * per]
        ncols = min(4, len(chunk))
        nrows = (len(chunk) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * inches, nrows * inches),
                                 squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, w in zip(axes.flat, chunk, strict=False):
            ax.axis("on")
            ax.set_facecolor("black")
            ext = w.extent
            bg = tile.background[w.r0:w.r1, w.c0:w.c1]
            vmax = np.percentile(bg[bg > 0], 99) if (bg > 0).any() else 1.0
            ax.imshow(bg, extent=ext, cmap="bone", vmin=0, vmax=vmax,
                      interpolation="nearest")
            seg = tile.seg_mask[w.r0:w.r1, w.c0:w.c1]
            fp = tile.fp_mask[w.r0:w.r1, w.c0:w.c1]
            # footprint target and raw vehicle segment over the raster background
            # Both overlays are constant-1 masks, so a colour ramp only ever
            # samples its own endpoint — and those endpoints (magenta for
            # "cool", red for "autumn_r") did not match the blue/orange the
            # caption below promises. One flat colour per mask instead.
            if fp.any():
                fp_img = np.ma.masked_where(~fp, np.ones_like(fp, float))
                ax.imshow(fp_img, extent=ext, cmap=_mask_cmap(plotstyle.SERIES[0]),
                          vmin=0, vmax=1, alpha=0.40, interpolation="nearest")
            if seg.any():
                seg_img = np.ma.masked_where(~seg, np.ones_like(seg, float))
                ax.imshow(seg_img, extent=ext, cmap=_mask_cmap(plotstyle.SERIES[1]),
                          vmin=0, vmax=1, alpha=0.65, interpolation="nearest")
            _draw_boxes(ax, tile.grid, dets, w)
            ax.set_xlim(w.c0, w.c1)
            ax.set_ylim(w.r1, w.r0)
            ax.set_xticks([])
            ax.set_yticks([])
        m = coverage_metrics(tile, dets)
        fig.suptitle(f"{tile.name}  seg_coverage={m['seg_coverage']:.0%}  "
                     f"components {m['components_detected']}/{m['components']} "
                     f"({m['component_recall']:.0%})  dets={m['detections']}  "
                     f"[gray={tile.background_name}, blue=footprint target, "
                     f"orange=raw vehicle segment, "
                     f"green/yellow boxes=detections by conf]",
                     fontsize=10, color="black")
        fig.tight_layout()
        suffix = f"_{si + 1:02d}" if n_sheets > 1 else ""
        fig.savefig(out_dir / f"{tile.name}{suffix}.png", dpi=100, facecolor="white")
        plt.close(fig)
    return n_sheets


def main():
    for _s in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            _s.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    ds = resolve_dataset_dir(args.dataset_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (ds / "viz_detection")
    allowed = {s.strip() for s in args.sources.split(",") if s.strip()}

    import torch
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, ck, ch_scale_ck, ck_names = load_bevnet_checkpoint(args.weights, dev)
    norm_cfg = validate_norm_config(ck.get("norm_config", {"mode": "legacy_tile_percentile"}))

    agg = {"seg_cov": [], "comp_rec": [], "det_prec": [], "pseudo_rec": []}
    rows: list[dict] = []
    n = 0
    for split in (s.strip() for s in args.splits.split(",") if s.strip()):
        sp_out = out_dir / split
        sp_out.mkdir(parents=True, exist_ok=True)
        for p in sorted((ds / split).glob("*.npz")):
            if not any(p.name.startswith(s + "_") for s in allowed):
                continue
            if args.max_tiles and n >= args.max_tiles:
                break
            tile = TileLabels.from_npz(p)
            dets = detect(model, dev, tile, p, norm_cfg, ch_scale_ck, ck_names, args)
            m = coverage_metrics(tile, dets)
            pm = pseudo_recall(tile, dets)
            if not args.no_viz:
                render_tile(tile, dets, sp_out, args)
            agg["seg_cov"].append(m["seg_coverage"])
            agg["comp_rec"].append(m["component_recall"])
            agg["det_prec"].append(m["det_precision"])
            agg["pseudo_rec"].append(pm["pseudo_recall"])
            rows.append({
                "tile": p.stem,
                "split": split,
                **m,
                **pm,
            })
            print(f"  {split}/{p.name}: seg_coverage={m['seg_coverage']:.1%} "
                  f"pseudo={pm['pseudo_hit']}/{pm['pseudo_boxes']} "
                  f"det_precision={m['det_precision']:.1%} "
                  f"dets={m['detections']} (on_seg={m['dets_on_seg']})", flush=True)
            n += 1
    if agg["seg_cov"]:
        print(f"\nMEAN over {n} tiles: seg_coverage(recall)={np.mean(agg['seg_cov']):.1%}  "
              f"det_precision={np.mean(agg['det_prec']):.1%}  "
              f"component_recall={np.mean(agg['comp_rec']):.1%}  "
              f"pseudo_recall={np.mean(agg['pseudo_rec']):.1%}")
    write_summary(out_dir, rows, args)
    print(f"output: {out_dir}")


if __name__ == "__main__":
    main()
