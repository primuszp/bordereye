"""Local human-in-the-loop OBB label editor for BEV NPZ tiles.

A dependency-light (stdlib http.server + Pillow) web app to review and correct
the auto-generated pseudo labels the pipeline cannot get right — dense parking
lots above all. Corrected tiles become perfect GT: their boxes are saved with
score 1.0 and ``label_source='human_edited'`` so training can weight them up
and the label benchmark can score the pipeline on real data.

The editor works on the raster the NPZ stores (no raw points): background is
the vehicle-class seg_mask cells (same view as scripts/bev/render_label_audit.py), and
edits write ``boxes_pseudo`` / ``boxes_pseudo_score`` and rebuild ``fp_mask``.

Run:
  python -m bordereye.ml.bev.label_editor.server --dataset-dir bordereye_lib/data/bev_dataset_v7 \
      --sources yuto,eclair,isprs
then open http://127.0.0.1:8765 in a browser.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

try:
    from PIL import Image
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "The BEV label editor requires: pip install 'bordereye[bev-editor]'"
    ) from exc

from bordereye.clustering import fec_cluster_labels, refine_cluster_labels
from bordereye.geometry import oriented_bounding_box_2d, polygon_iou
from bordereye.ml.bev.core.label_viz import TileLabels
from bordereye.ml.bev.core.nn_contract import box_corners
from bordereye.ml.bev.data.paths import dataset_root

HERE = Path(__file__).resolve().parent
SOLID_FILL_SOURCES = {"yuto", "eclair", "isprs"}
_INFERNO_RGB = np.asarray([
    (0, 0, 4), (66, 10, 104), (147, 38, 103),
    (221, 81, 58), (252, 165, 10), (252, 255, 164),
], np.float32)


def _inferno_rgb(values: np.ndarray) -> np.ndarray:
    """Small dependency-free approximation of Matplotlib's inferno palette."""
    scaled = np.clip(values, 0.0, 1.0) * (_INFERNO_RGB.shape[0] - 1)
    lower = np.floor(scaled).astype(np.intp)
    upper = np.minimum(lower + 1, _INFERNO_RGB.shape[0] - 1)
    weight = (scaled - lower)[..., None]
    rgb = _INFERNO_RGB[lower] * (1.0 - weight) + _INFERNO_RGB[upper] * weight
    return rgb.astype(np.uint8)


class EditorState:
    def __init__(self, dataset_dir: Path, sources: set[str] | None, splits: list[str]):
        self.dataset_dir = dataset_dir
        self.sources = sources
        self.tiles: list[str] = []
        for split in splits:
            for p in sorted((dataset_dir / split).glob("*.npz")):
                if p.name.endswith(".tmp.npz"):
                    continue
                src = p.name.split("_")[0]
                if sources is not None and src not in sources:
                    continue
                self.tiles.append(f"{split}/{p.name}")

    def path(self, rel: str) -> Path:
        p = (self.dataset_dir / rel).resolve()
        if self.dataset_dir.resolve() not in p.parents:
            raise ValueError("path escapes dataset dir")
        return p

    def sidecar(self, rel: str) -> Path:
        """Small label-only edit file, mirroring the tile under _edits/.

        Kept out of the split dirs so the dataset-wide ``*.npz`` globs
        (training, relabel, render) never pick it up. Saving here avoids
        recompressing the tile's ~375 MB channels array on every edit; a
        separate apply_edits pass bakes the sidecars into the tiles once.
        """
        return self.dataset_dir / "_edits" / rel

    def edited_tiles(self) -> list[str]:
        base = self.dataset_dir / "_edits"
        return [rel for rel in self.tiles if (base / rel).exists()]


def render_bg_png(tile: TileLabels, channel: np.ndarray | None = None) -> bytes:
    """Background PNG. Default: seg evidence only (legacy view).

    With ``channel`` given (any BEV channel, e.g. ground_shadow/ground_edt):
    the channel fills the whole field in inferno, and the seg evidence is
    overlaid in cyan — so shadow-driven proposals under canopy can be judged
    against the occlusion signal while the scanline evidence stays visible.
    """
    seg = tile.seg_mask
    if channel is None:
        band = tile.background
        vmax = float(band[seg].max()) if seg.any() else 0.0
        norm = (band / vmax) ** 0.6 if vmax > 0 else np.zeros_like(band)
        val = np.clip(0.35 + 0.65 * norm, 0.0, 1.0)
        rgb = _inferno_rgb(val)
        rgb[~seg] = 0
    else:
        ch = np.asarray(channel, np.float32)
        pos = ch[np.isfinite(ch) & (ch > 0)]
        hi = float(np.percentile(pos, 99.0)) if len(pos) else 1.0
        norm = np.clip(ch / max(hi, 1e-6), 0.0, 1.0) ** 0.7
        rgb = _inferno_rgb(0.75 * norm)
        rgb[seg] = (0.35 * rgb[seg] + 0.65 * np.array([0, 220, 255])).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def tile_payload(state: EditorState, rel: str, bg_mode: str = "seg",
                 box_target: str = "pseudo") -> dict:
    tile = TileLabels.from_npz(state.path(rel))
    with np.load(state.path(rel), allow_pickle=False) as d:
        chan_names = [str(x) for x in d["channel_names"].tolist()]
        bg_channel = (d["channels"][chan_names.index(bg_mode)].astype(np.float32)
                      if bg_mode in chan_names else None)
    g = tile.grid
    cell = g.cell
    # Choose which box array to edit: 'pseudo' (weak sources) or 'valid'
    # (hand-GT sources like DALES/WiSAR). A saved sidecar is the source of
    # truth and records which target it edits.
    if box_target == "valid":
        src_boxes = tile.boxes_valid
        src_scores = np.ones(len(src_boxes), np.float32)
    else:
        src_boxes, src_scores = tile.boxes_pseudo, tile.boxes_pseudo_score
    sc = state.sidecar(rel)
    if sc.exists():
        with np.load(sc, allow_pickle=False) as e:
            src_boxes = e["boxes_pseudo"]
            src_scores = (e["boxes_pseudo_score"] if "boxes_pseudo_score" in e
                          else np.ones(len(src_boxes), np.float32))
            box_target = str(e["box_target"]) if "box_target" in e else box_target
    boxes = []
    for i, b in enumerate(src_boxes):
        col, row = g.world_to_px(float(b[0]), float(b[1]))
        score = float(src_scores[i]) if i < len(src_scores) else 1.0
        boxes.append({"x": float(col), "y": float(row),
                      "l": float(b[2]) / cell, "w": float(b[3]) / cell,
                      "a": -float(b[4]), "z": float(b[5]), "h": float(b[6]),
                      "score": score})
    import base64
    return {
        "name": rel, "source": tile.source, "split": tile.split,
        "W": int(tile.seg_mask.shape[1]), "H": int(tile.seg_mask.shape[0]),
        "cell": cell, "carL_px": 4.7 / cell, "carW_px": 1.9 / cell,
        "bg": "data:image/png;base64,"
              + base64.b64encode(render_bg_png(tile, bg_channel)).decode(),
        "bg_mode": bg_mode if bg_channel is not None else "seg",
        "channels": chan_names,
        "box_target": box_target,
        "n_valid": len(tile.boxes_valid),
        "n_pseudo": len(tile.boxes_pseudo),
        "boxes": boxes,
    }


def _boxes_px_to_world(boxes_px, origin, cell, H):
    rows = []
    for b in boxes_px:
        cx = origin[0] + float(b["x"]) * cell
        cy = origin[1] + (H - float(b["y"])) * cell
        L = max(float(b["l"]) * cell, 0.5)
        W = max(float(b["w"]) * cell, 0.5)
        theta = (-float(b["a"])) % 180.0
        rows.append([cx, cy, L, W, theta, float(b.get("z", 1.0)), float(b.get("h", 1.5))])
    return np.asarray(rows, np.float32).reshape(-1, 7)


def save_tile(state: EditorState, rel: str, boxes_px: list[dict],
              box_target: str = "pseudo", mask_pack: str = "",
              mask_shape: list[int] | None = None) -> dict:
    """Write the corrected labels to a small sidecar (instant).

    Only origin/cell/shape are read from the tile (lazy zip members, no
    channels decompression). fp_mask is NOT rebuilt here — apply_edits does
    that once when baking sidecars into tiles. ``box_target`` records whether
    these edits bake into the tile's boxes_pseudo (weak sources) or boxes_valid
    (hand-GT sources like DALES/WiSAR).
    """
    with np.load(state.path(rel), allow_pickle=False) as d:
        origin = d["origin"].astype(np.float64)
        cell = float(d["cell"])
        H = int(d["shape"][0]) if "shape" in d else 2500
        W_px = int(d["shape"][1]) if "shape" in d else H
    boxes = _boxes_px_to_world(boxes_px, origin, cell, H)
    scores = np.ones(len(boxes), np.float32)   # human-reviewed => full confidence
    target = "valid" if box_target == "valid" else "pseudo"

    sc = state.sidecar(rel)
    sc.parent.mkdir(parents=True, exist_ok=True)
    tmp = sc.with_name(sc.stem + ".tmp.npz")
    payload = dict(boxes_pseudo=boxes, boxes_pseudo_score=scores,
                   box_target=np.str_(target), label_source=np.str_("human_edited"))
    if mask_pack and mask_shape and tuple(mask_shape) == (H, W_px):
        payload["reconstructed_fp_mask"] = _unpack_mask(mask_pack, tuple(mask_shape))
    np.savez_compressed(tmp, **payload)
    tmp.replace(sc)
    return {"ok": True, "boxes": len(boxes)}


def _fit_box_to_points(seg, origin, cell, H, cx, cy, L, W, theta_deg,
                       margin_m=0.35):
    """Tighten an OBB onto the vehicle-class points it encloses (PCA fit).

    Reuses the pipeline's fit convention: principal axis = length, percentile
    extents (2/98 length, 5/95 width), vehicle-size clamps. Orientation is
    re-estimated from the points only when they are clearly elongated,
    otherwise the user's angle is kept (sparse scan stripes bias PCA).
    Returns (cx, cy, L, W, theta_deg) in world units, or None if too few
    points fall inside.
    """
    ox, oy = float(origin[0]), float(origin[1])
    th = np.deg2rad(theta_deg)
    ca, sa = np.cos(th), np.sin(th)
    rad = 0.5 * float(np.hypot(L, W)) + margin_m
    row_c = H - (cy - oy) / cell
    r0 = max(0, int(row_c - rad / cell))
    r1 = min(seg.shape[0], int(row_c + rad / cell) + 1)
    c0 = max(0, int((cx - rad - ox) / cell))
    c1 = min(seg.shape[1], int((cx + rad - ox) / cell) + 1)
    if r1 <= r0 or c1 <= c0:
        return None
    rr, cc = np.nonzero(seg[r0:r1, c0:c1] > 0)
    if len(rr) < 4:
        return None
    x = ox + (cc + c0 + 0.5) * cell
    y = oy + (H - (rr + r0) - 0.5) * cell
    lx = (x - cx) * ca + (y - cy) * sa
    ly = -(x - cx) * sa + (y - cy) * ca
    inside = (np.abs(lx) <= L / 2 + margin_m) & (np.abs(ly) <= W / 2 + margin_m)
    if int(inside.sum()) < 4:
        return None
    xy = np.column_stack([x[inside], y[inside]])
    mu = xy.mean(axis=0)
    cov = np.cov((xy - mu).T)
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, int(np.argmax(vals))]
    if axis[0] < 0:
        axis = -axis
    l1, l2 = float(vals.max()), float(vals.min())
    if (l1 - l2) / (l1 + l2 + 1e-9) < 0.15:  # not clearly elongated
        axis = np.array([ca, sa])
    ortho = np.array([-axis[1], axis[0]])
    u = (xy - mu) @ axis
    v = (xy - mu) @ ortho
    u0, u1 = np.percentile(u, [2, 98])
    v0, v1 = np.percentile(v, [5, 95])
    Lf = float(np.clip(u1 - u0, 2.0, 8.5))
    Wf = float(np.clip(v1 - v0, 1.2, 3.2))
    center = mu + axis * (0.5 * (u0 + u1)) + ortho * (0.5 * (v0 + v1))
    theta_f = float(np.degrees(np.arctan2(axis[1], axis[0])) % 180.0)
    return float(center[0]), float(center[1]), Lf, Wf, theta_f


# vehicle size gate for FEC-clustered OBBs (metres / m^2)
_VEH_L = (2.2, 8.5)
_VEH_W = (1.2, 3.6)
_VEH_AREA = (3.0, 40.0)
_VEH_ASPECT = (1.3, 6.0)

def _pack_mask(mask: np.ndarray) -> str:
    return base64.b64encode(np.packbits(np.asarray(mask, bool), axis=None)).decode("ascii")


def _unpack_mask(data: str, shape: tuple[int, int]) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(data.encode("ascii")), dtype=np.uint8)
    return np.unpackbits(raw, count=int(np.prod(shape))).reshape(shape).astype(np.uint8)


def autoobb_endpoint(state: EditorState, rel: str, bg_mode: str,
                     existing_px: list[dict], dedup_iou: float = 0.20) -> dict:
    """Fit OBBs from the intersection of seg_mask and the selected channel.

    Clusters the vehicle seg_mask cell centres (optionally intersected with the
    selected BEV channel's evidence) with Fast Euclidean Clustering
    (bordereye.clustering.fec_cluster_labels), fits an oriented bounding box per
    cluster, keeps vehicle-sized ones, and returns those that don't already
    overlap an existing box — the missing instances. The editor appends them
    for review. FEC gives one box per separated cluster (no over-slicing);
    touching vehicles that share a cluster stay merged (conservative).
    """
    with np.load(state.path(rel), allow_pickle=False) as d:
        seg = d["seg_mask"].astype(bool)
        origin = d["origin"].astype(np.float64)
        cell = float(d["cell"])
        names = [str(x) for x in d["channel_names"].tolist()]
        H = int(seg.shape[0])
        mask = seg.copy()
        used = []
        if bg_mode in names and bg_mode != "seg":
            selected_raw = np.nan_to_num(
                d["channels"][names.index(bg_mode)].astype(np.float32),
                nan=0.0, posinf=0.0, neginf=0.0)
            # Strict joint evidence: the chosen layer may reject seg pixels but
            # can never create a candidate outside the stored segmentation.
            mask &= selected_raw > 0.0
            used = [bg_mode]
        reconstructed = mask
        evidence = mask.astype(np.float32)

    rr, cc = np.nonzero(mask)
    n_clusters = 0
    fitted = []  # (box7, verts)
    if len(rr):
        xy = np.column_stack([origin[0] + (cc + 0.5) * cell,
                              origin[1] + (H - rr - 0.5) * cell])
        labels, n_clusters = fec_cluster_labels(
            xy, radius=2.2 * cell, min_cluster_size=5, use_3d=False)
        labels = refine_cluster_labels(
            xy, labels, min_rectangularity=0.70,
            max_length=_VEH_L[1], max_width=_VEH_W[1],
            min_split_points=5, min_split_fraction=0.12, model_penalty=0.05)
        cluster_ids = [int(k) for k in np.unique(labels) if k > 0]
        n_clusters = len(cluster_ids)
        for k in cluster_ids:
            pts = xy[labels == k]
            if len(pts) < 5:
                continue
            obb = oriented_bounding_box_2d(pts)
            L, W = float(obb.length), float(obb.width)
            angle = float(obb.rotation_deg) % 180.0
            if L < W:
                L, W = W, L
                angle = (angle + 90.0) % 180.0
            area = L * W
            aspect = L / max(W, 1e-6)
            if not (_VEH_L[0] <= L <= _VEH_L[1] and _VEH_W[0] <= W <= _VEH_W[1]
                    and _VEH_AREA[0] <= area <= _VEH_AREA[1]
                    and _VEH_ASPECT[0] <= aspect <= _VEH_ASPECT[1]):
                continue
            cols = np.clip(((pts[:, 0] - origin[0]) / cell).astype(int), 0, mask.shape[1] - 1)
            rows = np.clip((H - (pts[:, 1] - origin[1]) / cell).astype(int), 0, H - 1)
            support_score = float(np.mean(evidence[rows, cols]))
            size_score = float(np.exp(-0.5 * ((L - 4.7) / 2.0) ** 2
                                      -0.5 * ((W - 1.9) / 0.8) ** 2))
            score = float(np.clip(0.25 + 0.50 * support_score + 0.25 * size_score,
                                  0.25, 0.95))
            box7 = [float(obb.center[0]), float(obb.center[1]), L, W,
                    angle, 1.0, 1.5]
            fitted.append((box7, box_corners(box7[0], box7[1], L, W,
                                             np.deg2rad(box7[4])), score))

    # drop candidates overlapping an existing (unsaved) editor box
    exist_v = []
    for b in existing_px:
        cx = origin[0] + float(b["x"]) * cell
        cy = origin[1] + (H - float(b["y"])) * cell
        exist_v.append(box_corners(cx, cy, float(b["l"]) * cell,
                                   float(b["w"]) * cell, np.deg2rad((-float(b["a"])) % 180.0)))
    out = []
    for box7, v, score in fitted:
        if exist_v and max(polygon_iou(v, ev) for ev in exist_v) >= dedup_iou:
            continue
        out.append({"x": (box7[0] - origin[0]) / cell,
                    "y": H - (box7[1] - origin[1]) / cell,
                    "l": box7[2] / cell, "w": box7[3] / cell, "a": -box7[4],
                    "z": box7[5], "h": box7[6], "score": score})
    return {"ok": True, "boxes": out, "n_clusters": int(n_clusters),
            "n_fitted": len(fitted), "n_new": len(out),
            "mask_pack": _pack_mask(reconstructed),
            "mask_shape": list(reconstructed.shape),
            "mask_pixels": int(reconstructed.sum()),
            "evidence_channels": list(used)}


def fit_box_endpoint(state: EditorState, rel: str, b: dict) -> dict:
    with np.load(state.path(rel), allow_pickle=False) as d:
        seg = d["seg_mask"].astype(np.uint8)
        origin = d["origin"].astype(np.float64)
        cell = float(d["cell"])
    H = seg.shape[0]
    cx = origin[0] + float(b["x"]) * cell
    cy = origin[1] + (H - float(b["y"])) * cell
    fit = _fit_box_to_points(seg, origin, cell, H, cx, cy,
                             float(b["l"]) * cell, float(b["w"]) * cell,
                             (-float(b["a"])) % 180.0)
    if fit is None:
        return {"ok": False, "reason": "no points inside box"}
    fcx, fcy, L, W, theta = fit
    return {"ok": True, "box": {
        "x": (fcx - origin[0]) / cell, "y": H - (fcy - origin[1]) / cell,
        "l": L / cell, "w": W / cell, "a": -theta,
        "z": float(b.get("z", 1.0)), "h": float(b.get("h", 1.5))}}


def make_handler(state: EditorState):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                # Never cache: restarting the server on a different dataset/source
                # must show the new tile list, not a stale browser copy.
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Expires", "0")
                self.end_headers()
                self.wfile.write(data)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                # Client refreshed/navigated away mid-response — harmless.
                pass

        def log_message(self, fmt, *args):  # quieter console
            pass

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/api/tiles":
                    self._send(200, {"tiles": state.tiles, "edited": state.edited_tiles()})
                elif u.path == "/api/tile":
                    q = parse_qs(u.query)
                    rel = q.get("path", [""])[0]
                    self._send(200, tile_payload(state, rel,
                                                 q.get("bg", ["seg"])[0],
                                                 q.get("target", ["pseudo"])[0]))
                else:
                    self._send(404, {"error": "not found"})
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._send(500, {"error": str(exc)})

        def do_POST(self):
            u = urlparse(self.path)
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/save":
                    self._send(200, save_tile(state, body["path"], body["boxes"],
                                              body.get("target", "pseudo"),
                                              body.get("mask_pack", ""),
                                              body.get("mask_shape")))
                elif u.path == "/api/fitbox":
                    self._send(200, fit_box_endpoint(state, body["path"], body["box"]))
                elif u.path == "/api/autoobb":
                    self._send(200, autoobb_endpoint(
                        state, body["path"], body.get("bg", "seg"),
                        body.get("boxes", [])))
                else:
                    self._send(404, {"error": "not found"})
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._send(500, {"error": str(exc)})

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", default=str(dataset_root()))
    p.add_argument("--sources", default="yuto,eclair,isprs",
                   help="comma-separated source filter, or 'all'")
    p.add_argument("--splits", default="train,test")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    sources = (None if args.sources.strip().lower() == "all"
               else {s.strip() for s in args.sources.split(",") if s.strip()})
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    state = EditorState(Path(args.dataset_dir), sources, splits)
    if not state.tiles:
        raise SystemExit(f"no tiles under {args.dataset_dir} for sources={args.sources}")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"label editor: http://{args.host}:{args.port}  "
          f"({len(state.tiles)} tiles from {args.dataset_dir})", flush=True)
    print("Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped.")


if __name__ == "__main__":
    main()
