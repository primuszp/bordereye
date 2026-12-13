"""Standalone Evaluate vehicle detections with the official WiSAR3D center-distance AP.

Predictions must be a CSV with columns:
    frame,score,cx,cy

Coordinates must be in the original local coordinate system of each official
WiSAR3D strip. The implementation mirrors the matching/interpolation and AP
clipping in the official WACV 2026 evaluator, restricted to Vehicle.
"""
from __future__ import annotations

import argparse
import csv
import json
import tarfile
from pathlib import Path

import numpy as np

from bordereye.ml.bev.core.metrics import (
    WISAR_MIN_PRECISION as MIN_PRECISION,
)
from bordereye.ml.bev.core.metrics import (
    WISAR_MIN_RECALL as MIN_RECALL,
)
from bordereye.ml.bev.core.metrics import (
    wisar_official_vehicle_ap as official_ap,
)

DISTANCE_THRESHOLDS_M = (0.19, 0.95, 1.72)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels-tar", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_ground_truth(labels_tar: Path, frames: set[str]) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    with tarfile.open(labels_tar) as archive:
        for frame in sorted(frames):
            member = archive.getmember(f"label/{frame}.txt")
            centers = []
            for raw in archive.extractfile(member):
                fields = raw.decode("utf-8").strip().split()
                if len(fields) == 8 and fields[0].lower() == "vehicle":
                    centers.append((float(fields[1]), float(fields[2])))
            result[frame] = np.asarray(centers, np.float64).reshape(-1, 2)
    return result


def load_predictions(path: Path, frames: set[str]) -> list[tuple[str, float, float, float]]:
    predictions = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = str(row["frame"]).zfill(6)
            if frame in frames:
                predictions.append(
                    (frame, float(row["score"]), float(row["cx"]), float(row["cy"]))
                )
    predictions.sort(key=lambda item: item[1], reverse=True)
    return predictions


def main() -> None:
    args = parse_args()
    frames = {
        line.strip().zfill(6)
        for line in args.split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    gt = load_ground_truth(args.labels_tar, frames)
    predictions = load_predictions(args.predictions, frames)
    per_threshold = [official_ap(gt, predictions, threshold)
                     for threshold in DISTANCE_THRESHOLDS_M]
    result = {
        "definition": "Official WiSAR3D Vehicle center-distance AP",
        "frames": len(frames),
        "gt_vehicles": sum(len(boxes) for boxes in gt.values()),
        "predictions": len(predictions),
        "distance_thresholds_m": list(DISTANCE_THRESHOLDS_M),
        "min_recall": MIN_RECALL,
        "min_precision": MIN_PRECISION,
        "per_threshold": per_threshold,
        "vehicle_ap": float(np.mean([row["ap"] for row in per_threshold])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
