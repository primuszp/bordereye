"""Measure 2-D OBB throughput and 3-D MVBB tightness/runtime."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import calculate_mvbb, oriented_bounding_box_2d


def measure(function, repeats: int = 5):
    best = float("inf")
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        best = min(best, time.perf_counter() - started)
    return best, result


def main() -> None:
    rng = np.random.default_rng(1)
    local = rng.uniform([-3.0, -1.0, -0.5], [3.0, 1.0, 0.5], (10_000, 3))
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation[:, 0] *= np.linalg.det(rotation)
    points = local @ rotation.T + np.array([10.0, 20.0, 30.0])

    tight_time, (_, tight_volume) = measure(lambda: calculate_mvbb(points))
    full_time, (_, full_volume) = measure(
        lambda: calculate_mvbb(points, max_face_orientations=None),
        repeats=3,
    )
    points_2d = rng.normal(size=(100_000, 2)) * np.array([4.0, 1.0])
    time_2d, box_2d = measure(lambda: oriented_bounding_box_2d(points_2d))

    print(f"2-D OBB, 100k: {time_2d:.4f}s, area={box_2d.area:.4f}")
    print(f"tight 32 faces:      {tight_time:.4f}s, volume={tight_volume:.6f}")
    print(f"exhaustive faces:    {full_time:.4f}s, volume={full_volume:.6f}")


if __name__ == "__main__":
    main()
