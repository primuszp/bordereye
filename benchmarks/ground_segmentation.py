"""Benchmark internal PMF ground segmentation, optionally against LAS class 2."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import ground_mask, read_las_full


def synthetic_scene(size: int = 1_000) -> np.ndarray:
    axis = np.arange(size, dtype=np.float64)
    x, y = np.meshgrid(axis, axis)
    points = np.column_stack((x.ravel(), y.ravel(), (0.01 * x + 0.005 * y).ravel()))
    object_mask = (
        ((points[:, 0] % 100) >= 40)
        & ((points[:, 0] % 100) < 50)
        & ((points[:, 1] % 100) >= 40)
        & ((points[:, 1] % 100) < 50)
    )
    points[object_mask, 2] += 2.0
    return points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("las", nargs="?", type=Path)
    parser.add_argument("--in-memory", action="store_true")
    args = parser.parse_args()

    if args.las is None:
        points = synthetic_scene()
        truth = None
        started = time.perf_counter()
        predicted = ground_mask(points)
        elapsed = time.perf_counter() - started
    elif args.in_memory:
        data = read_las_full(args.las)
        points = data["xyz"]
        truth = data["classification"] == 2
        started = time.perf_counter()
        predicted = ground_mask(points)
        elapsed = time.perf_counter() - started
    else:
        import laspy

        started = time.perf_counter()
        predicted = ground_mask(args.las)
        elapsed = time.perf_counter() - started
        truth = np.empty(len(predicted), dtype=bool)
        offset = 0
        with laspy.open(args.las) as reader:
            for chunk in reader.chunk_iterator(2_000_000):
                truth[offset:offset + len(chunk)] = np.asarray(chunk.classification) == 2
                offset += len(chunk)
    print(
        f"points={len(predicted):,}, time={elapsed:.4f}s, "
        f"throughput={len(predicted) / elapsed:,.0f}/s"
    )

    if truth is not None and np.any(truth):
        true_positive = np.count_nonzero(predicted & truth)
        false_positive = np.count_nonzero(predicted & ~truth)
        false_negative = np.count_nonzero(~predicted & truth)
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / (true_positive + false_negative)
        iou = true_positive / (true_positive + false_positive + false_negative)
        print(f"class-2 precision={precision:.4%}, recall={recall:.4%}, IoU={iou:.4%}")


if __name__ == "__main__":
    main()
