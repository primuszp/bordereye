"""Conservatively calibrate WiSAR3D v8 scoring and class-wise NMS.

The detector weights stay frozen. Raw validation detections are cached one
frame at a time so an interrupted GPU run can resume without recomputation.
Parameters are selected on one half of the v8 validation split and accepted
only when they also improve the held-out audit half over the v8 defaults.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from bordereye.geometry import polygon_iou
from bordereye.ml.bev.core.inference import (
    _joint_detection_score,
    box_corners,
    load_bevnet_checkpoint,
    run_sliding_window,
)
from bordereye.ml.bev.core.metrics import wisar_official_vehicle_ap as official_ap
from bordereye.ml.bev.core.normalization import validate_norm_config
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
from bordereye.ml.bev.evaluation import load_tile
from bordereye.ml.bev.training.train_splits import stratified_train_val_split
from scripts.bev.eval_wisar22_official import DISTANCE_THRESHOLDS_M


RAW_COLUMNS = (
    "class_id", "cx", "cy", "length", "width", "yaw", "z", "height",
    "hm_score", "seg_center_score", "seg_obb_support",
)
SCORE_SPECS = (
    "hm", "obb_0.30", "obb_0.40", "obb_0.50", "obb_0.60", "obb_0.70",
    "obb_0.80", "obb_0.90",
)
NMS_GRID = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path,
                        help="reuse a cache from an earlier calibration run")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--conf", type=float, default=0.01)
    parser.add_argument("--win", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--infer-batch-size", type=int, default=1)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--audit-seed", type=int, default=2042)
    parser.add_argument("--max-boxes-per-frame", type=int, default=500)
    parser.add_argument("--max-tiles", type=int, default=0,
                        help="diagnostic limit; zero processes all validation frames")
    return parser.parse_args()


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def cache_is_valid(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            return data["detections"].ndim == 2 and data["ground_truth"].ndim == 2
    except (OSError, KeyError, ValueError):
        return False


def cache_validation(args: argparse.Namespace, cache_dir: Path) -> list[Path]:
    device = torch.device(
        args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model, checkpoint, scales, channel_names = load_bevnet_checkpoint(args.weights, device)
    norm = validate_norm_config(checkpoint.get("norm_config", {"mode": "legacy_tile_percentile"}))
    paths = sorted((args.dataset_dir / "train").glob("wisar_*.npz"))
    _, validation = stratified_train_val_split(paths, args.val_frac, args.split_seed)
    validation = sorted(validation)
    if args.max_tiles:
        validation = validation[:args.max_tiles]
    if not validation:
        raise FileNotFoundError(f"no validation tiles under {args.dataset_dir / 'train'}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    orientation_source = (
        "wisar" if checkpoint.get("orientation_encoding") == "wisar_class_aware_v1"
        else "generic"
    )
    started = time.time()
    for index, path in enumerate(validation, 1):
        cache_path = cache_dir / f"{path.stem}.npz"
        if cache_path.exists() and cache_is_valid(cache_path):
            continue
        channels, _names, origin, cell, boxes, *_ = load_tile(
            path, scales, channel_names, norm, "valid")
        with np.load(path, allow_pickle=False) as data:
            frame = str(data["source_frame"]).zfill(6)
            classes = np.asarray(data["box_classes"], np.int64)
        detections, _, _ = run_sliding_window(
            model, channels, device, cell=cell, win=args.win, overlap=args.overlap,
            conf=args.conf, score_mode="hm", amp=False,
            batch_size=args.infer_batch_size, origin=origin,
            orientation_source=orientation_source,
        )
        raw = np.asarray([
            [
                row["class_id"], row["cx"], row["cy"], row["L"], row["W"],
                row["th"], row["z"], row["height"], row["hm_score"],
                row["seg_center_score"], row["seg_obb_support"],
            ]
            for row in detections
        ], dtype=np.float32).reshape(-1, len(RAW_COLUMNS))
        gt = np.column_stack((classes, boxes[:, :2])).astype(np.float32, copy=False)
        atomic_npz(
            cache_path, detections=raw, ground_truth=gt,
            frame=np.asarray(frame), source_path=np.asarray(str(path)),
        )
        if index == 1 or index % 10 == 0 or index == len(validation):
            print(
                f"cache [{index}/{len(validation)}] frame={frame} raw={len(raw)} "
                f"elapsed={time.time() - started:.1f}s", flush=True)
    return [cache_dir / f"{path.stem}.npz" for path in validation]


def load_cache(paths: list[Path]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    frames = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            frames[str(data["frame"])] = (
                np.asarray(data["detections"], np.float32),
                np.asarray(data["ground_truth"], np.float32),
            )
    return frames


def detection_score(row: np.ndarray, spec: str) -> float:
    if spec == "hm":
        return float(row[8])
    if spec.startswith("obb_"):
        floor = float(spec.removeprefix("obb_"))
        return float(row[8]) * (floor + (1.0 - floor) * float(row[10]))
    return _joint_detection_score(float(row[8]), float(row[9]), float(row[10]), spec)


def scored_detection(row: np.ndarray, spec: str) -> dict:
    class_id = int(row[0])
    cx, cy, length, width, yaw = (float(value) for value in row[1:6])
    score = detection_score(row, spec)
    return {
        "class_id": class_id, "cx": cx, "cy": cy, "L": length, "W": width,
        "th": yaw, "z": float(row[6]), "height": float(row[7]), "score": score,
        "verts": box_corners(cx, cy, length, width, yaw),
    }


def calibrated_nms(
    detections: list[dict], thresholds: dict[str, float], max_items: int,
) -> list[dict]:
    """Exact class-aware NMS with early stop at the global score prefix."""
    kept: list[dict] = []
    accepted_verts: list[list[np.ndarray]] = [[] for _ in WISAR3D_CLASSES]
    accepted_circles = np.empty((len(WISAR3D_CLASSES), max(max_items, 1), 3), np.float64)
    accepted_counts = np.zeros(len(WISAR3D_CLASSES), np.int64)
    for detection in sorted(detections, key=lambda row: row["score"], reverse=True):
        verts = np.asarray(detection["verts"], np.float64)
        center = verts.mean(axis=0)
        radius = float(np.sqrt(((verts - center) ** 2).sum(axis=1).max()))
        class_id = int(detection["class_id"])
        count = int(accepted_counts[class_id])
        circles = accepted_circles[class_id, :count]
        overlap_candidates = ()
        if count:
            distances = np.hypot(center[0] - circles[:, 0], center[1] - circles[:, 1])
            overlap_candidates = np.flatnonzero(
                distances <= (radius + circles[:, 2]) * (1.0 + 1e-9) + 1e-9)
        threshold = thresholds[WISAR3D_CLASSES[class_id]]
        if any(
            polygon_iou(verts, accepted_verts[class_id][int(candidate)]) > threshold
            for candidate in overlap_candidates
        ):
            continue
        kept.append(detection)
        accepted_verts[class_id].append(verts)
        accepted_circles[class_id, count] = (center[0], center[1], radius)
        accepted_counts[class_id] += 1
        if len(kept) >= max_items:
            break
    return kept


def evaluate(
    frames: dict[str, tuple[np.ndarray, np.ndarray]],
    selected_frames: list[str],
    score_spec: str | dict[str, str],
    thresholds: dict[str, float],
    confidence: float,
    max_boxes: int,
) -> dict:
    ground_truth = {name: {} for name in WISAR3D_CLASSES}
    predictions = {name: [] for name in WISAR3D_CLASSES}
    for frame in selected_frames:
        raw, gt = frames[frame]
        for class_id, name in enumerate(WISAR3D_CLASSES):
            ground_truth[name][frame] = gt[gt[:, 0].astype(np.int64) == class_id, 1:3]
        detections = [
            scored_detection(
                row,
                score_spec[WISAR3D_CLASSES[int(row[0])]]
                if isinstance(score_spec, dict) else score_spec,
            )
            for row in raw
        ]
        detections = [row for row in detections if row["score"] >= confidence]
        kept = calibrated_nms(detections, thresholds, max_boxes)
        for row in kept:
            name = WISAR3D_CLASSES[row["class_id"]]
            predictions[name].append((frame, row["score"], row["cx"], row["cy"]))

    per_class = {}
    for name in WISAR3D_CLASSES:
        ranked = sorted(predictions[name], key=lambda row: row[1], reverse=True)
        values = [
            official_ap(ground_truth[name], ranked, threshold)["ap"]
            for threshold in DISTANCE_THRESHOLDS_M[name]
        ]
        per_class[name] = float(np.mean(values))
    return {"mAP": float(np.mean(list(per_class.values()))), "per_class": per_class}


def calibrate(args: argparse.Namespace, cache_paths: list[Path]) -> dict:
    frames = load_cache(cache_paths)
    names = sorted(frames)
    rng = np.random.default_rng(args.audit_seed)
    shuffled = list(np.asarray(names)[rng.permutation(len(names))])
    midpoint = len(shuffled) // 2
    tune, audit = sorted(shuffled[:midpoint]), sorted(shuffled[midpoint:])
    baseline_thresholds = {name: 0.20 for name in WISAR3D_CLASSES}
    baseline_tune = evaluate(
        frames, tune, "hm", baseline_thresholds, args.conf, args.max_boxes_per_frame)
    baseline_audit = evaluate(
        frames, audit, "hm", baseline_thresholds, args.conf, args.max_boxes_per_frame)

    global_rows = []
    for spec in SCORE_SPECS:
        for threshold in NMS_GRID:
            thresholds = {name: threshold for name in WISAR3D_CLASSES}
            result = evaluate(
                frames, tune, spec, thresholds, args.conf, args.max_boxes_per_frame)
            global_rows.append({"score_spec": spec, "nms_iou": threshold, **result})
            print(f"search score={spec} nms={threshold:.2f} tune_mAP={result['mAP']:.6f}",
                  flush=True)
    best_global = max(global_rows, key=lambda row: row["mAP"])
    best_spec = str(best_global["score_spec"])

    class_specs = {}
    class_thresholds = {}
    for name in WISAR3D_CLASSES:
        candidates_for_class = [
            (row["per_class"][name], str(row["score_spec"]), float(row["nms_iou"]))
            for row in global_rows
        ]
        _, class_specs[name], class_thresholds[name] = max(
            candidates_for_class,
            key=lambda item: (item[0], item[1] == "hm", -abs(item[2] - 0.20)),
        )

    global_thresholds = {
        name: float(best_global["nms_iou"]) for name in WISAR3D_CLASSES}
    global_specs = {name: best_spec for name in WISAR3D_CLASSES}
    fallback_specs = {}
    fallback_thresholds = {}
    for name in WISAR3D_CLASSES:
        if best_global["per_class"][name] > baseline_tune["per_class"][name]:
            fallback_specs[name] = best_spec
            fallback_thresholds[name] = global_thresholds[name]
        else:
            fallback_specs[name] = "hm"
            fallback_thresholds[name] = 0.20
    candidates = [
        ("global", global_specs, global_thresholds),
        ("tune_fallback", fallback_specs, fallback_thresholds),
        ("classwise", class_specs, class_thresholds),
    ]
    audited = []
    for label, candidate_specs, thresholds in candidates:
        tune_result = evaluate(
            frames, tune, candidate_specs, thresholds, args.conf, args.max_boxes_per_frame)
        audit_result = evaluate(
            frames, audit, candidate_specs, thresholds, args.conf, args.max_boxes_per_frame)
        audited.append({
            "label": label, "class_score_spec": candidate_specs,
            "class_nms_iou": thresholds, "tune": tune_result, "audit": audit_result,
        })
    eligible = [
        row for row in audited
        if row["tune"]["mAP"] > baseline_tune["mAP"]
        and row["audit"]["mAP"] > baseline_audit["mAP"]
    ]
    accepted = max(eligible, key=lambda row: row["audit"]["mAP"]) if eligible else None
    return {
        "definition": "WiSAR3D v8 validation-only conservative postprocess calibration",
        "weights": str(args.weights.resolve()),
        "validation_frames": len(names), "tune_frames": len(tune),
        "audit_frames": len(audit), "split_seed": args.split_seed,
        "audit_seed": args.audit_seed, "confidence_floor": args.conf,
        "max_boxes_per_frame": args.max_boxes_per_frame,
        "baseline": {"class_score_spec": {name: "hm" for name in WISAR3D_CLASSES},
                     "class_nms_iou": baseline_thresholds,
                     "tune": baseline_tune, "audit": baseline_audit},
        "global_search": global_rows, "audited_candidates": audited,
        "accepted": accepted,
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_paths = cache_validation(args, args.cache_dir or args.out_dir / "cache")
    result = calibrate(args, cache_paths)
    output = args.out_dir / "wisar22_v8_postprocess_calibration.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    accepted = result["accepted"]
    print(json.dumps({
        "output": str(output),
        "baseline_tune_mAP": result["baseline"]["tune"]["mAP"],
        "baseline_audit_mAP": result["baseline"]["audit"]["mAP"],
        "accepted": None if accepted is None else {
            "label": accepted["label"], "class_score_spec": accepted["class_score_spec"],
            "tune_mAP": accepted["tune"]["mAP"],
            "audit_mAP": accepted["audit"]["mAP"],
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
