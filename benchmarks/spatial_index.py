"""Reusable SpatialIndex benchmark against repeated full point scans."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import SpatialIndex, query_point_cloud_obb


def best_time(function, repeats: int = 3) -> tuple[float, object]:
    best = float("inf")
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        current = function()
        elapsed = time.perf_counter() - started
        if elapsed < best:
            best, result = elapsed, current
    return best, result


def main() -> None:
    rng = np.random.default_rng(42)
    points = rng.random((500_000, 3)) * np.array([1000.0, 1000.0, 40.0])
    centers = rng.random((200, 2)) * 1000.0
    half_box = np.array([4.0, 3.0])
    boxes = [
        (center - half_box, center + half_box)
        for center in centers
    ]
    obb_args = [
        dict(
            center=(float(center[0]), float(center[1]), 0.0),
            width=3.0,
            length=7.0,
            height=4.0,
            rotation_angle=float(angle),
        )
        for center, angle in zip(centers[:100], rng.uniform(0.0, 180.0, 100), strict=True)
    ]

    index = SpatialIndex(points)
    build_2d, _ = best_time(lambda: SpatialIndex(points).radius(centers[0], 5.0, use_3d=False))
    index.radius(centers[0], 5.0, use_3d=False)  # materialize once for warm queries

    radius_indexed, indexed_radius = best_time(
        lambda: index.radius_batch(centers, 5.0, use_3d=False)
    )
    radius_scan, scanned_radius = best_time(
        lambda: [
            np.flatnonzero(np.linalg.norm(points[:, :2] - center, axis=1) <= 5.0)
            for center in centers
        ],
        repeats=1,
    )
    assert all(np.array_equal(a, b) for a, b in zip(indexed_radius, scanned_radius, strict=True))

    box_indexed, indexed_boxes = best_time(
        lambda: [index.box(lower, upper) for lower, upper in boxes]
    )
    box_scan, scanned_boxes = best_time(
        lambda: [
            np.flatnonzero(np.all((points[:, :2] >= lower) & (points[:, :2] <= upper), axis=1))
            for lower, upper in boxes
        ],
        repeats=1,
    )
    assert all(np.array_equal(a, b) for a, b in zip(indexed_boxes, scanned_boxes, strict=True))

    obb_indexed, indexed_obbs = best_time(
        lambda: [query_point_cloud_obb(points, **args, index=index)[0] for args in obb_args]
    )
    obb_scan, scanned_obbs = best_time(
        lambda: [query_point_cloud_obb(points, **args)[0] for args in obb_args],
        repeats=1,
    )
    assert all(np.array_equal(a, b) for a, b in zip(indexed_obbs, scanned_obbs, strict=True))

    queries = rng.random((100_000, 3)) * np.array([1000.0, 1000.0, 40.0])
    knn_cold, _ = best_time(lambda: SpatialIndex(points).knn(queries, k=4), repeats=1)
    index.knn(queries[:1], k=4)  # build and retain the 3-D tree
    knn_warm, _ = best_time(lambda: index.knn(queries, k=4))

    print(f"points={len(points):,}, repeated queries={len(centers)}")
    print(f"XY index build + first query: {build_2d:.4f}s")
    print(
        f"radius batch: indexed={radius_indexed:.4f}s scan={radius_scan:.4f}s "
        f"speedup={radius_scan / radius_indexed:.1f}x"
    )
    print(
        f"AABB batch:   indexed={box_indexed:.4f}s scan={box_scan:.4f}s "
        f"speedup={box_scan / box_indexed:.1f}x"
    )
    print(
        f"OBB batch:    indexed={obb_indexed:.4f}s scan={obb_scan:.4f}s "
        f"speedup={obb_scan / obb_indexed:.1f}x"
    )
    print(f"KNN 100k × 4: cold={knn_cold:.4f}s warm={knn_warm:.4f}s")


if __name__ == "__main__":
    main()
