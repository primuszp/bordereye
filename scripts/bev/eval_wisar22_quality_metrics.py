"""Compute WiSAR3D official TP quality metrics from exported BEV predictions.

This is a dependency-light implementation of the official WiSAR3D evaluator's
nuScenes-derived matching and metric rules.  It reports mATE (center distance),
mASE (1 - aligned 3-D scale IoU), mAOE (yaw error), and NDS, together with AP.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES

from bordereye.ml.bev.benchmark.wisar22 import (
    DISTANCE_THRESHOLDS_M, PI_ORIENTATION_NAMES, NO_ORIENTATION_NAMES,
    MIN_RECALL, MIN_PRECISION, MEAN_AP_WEIGHT,
    _yaw_error, _scale_error, _metric_arrays, _ap, _tp_error,
    evaluate_predictions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-tiles", type=int, default=0)
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    start = time.time()
    gt = {name: defaultdict(list) for name in WISAR3D_CLASSES}
    paths = sorted((args.dataset_dir / "test").glob("wisar_*.npz"))
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    paths = paths[args.start_index:]
    if args.max_tiles:
        paths = paths[:args.max_tiles]
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            frame = str(data["source_frame"]).zfill(6)
            boxes = np.asarray(data["boxes_valid"], np.float64).reshape(-1, 7)
            classes = np.asarray(data["box_classes"], np.int64)
        for class_id, name in enumerate(WISAR3D_CLASSES):
            gt[name][frame] = [box for box in boxes[classes == class_id]]
    predictions = {name: [] for name in WISAR3D_CLASSES}
    with args.predictions.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["class"] in predictions:
                predictions[row["class"]].append(row)
    result = evaluate_predictions(gt, predictions)
    result["elapsed_seconds"] = time.time() - start
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("mAP", "mATE", "mASE", "mAOE_rad", "mAOE_deg", "NDS", "elapsed_seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
