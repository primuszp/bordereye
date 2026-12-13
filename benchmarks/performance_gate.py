"""Conservative CI performance gates for deterministic synthetic workloads."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import (
    RasterGrid,
    VoxelGrid,
    calculate_mvbb,
    fec_cluster,
    ground_mask,
    oriented_bounding_box_2d,
    refine_cluster_labels,
    tile_point_cloud,
    voxel_hierarchy,
)
from bordereye.ml.bev.data.bev_channels import (
    GENERIC_V2_MODEL_CHANNELS_12,
    build_generic_v2,
)
from bordereye.rect_search import (
    RectDetection,
    RectSearchConfig,
    _refine_rectangles_from_raw_points,
)

# Limits intentionally leave broad shared-runner headroom. Their job is to
# catch algorithmic regressions (extra full sorts, quadratic loops), not minor
# CPU-frequency noise. Local measurements are printed for tighter review.
LIMITS_SECONDS = {
    "raster_500k": 1.00,
    "voxel_500k": 1.50,
    "pmf_250k": 2.00,
    "fec_sparse_200k": 2.00,
    "voxel_hierarchy_500k": 2.50,
    "obb_2d_100k": 1.00,
    "mvbb_3d_10k": 1.50,
    "cluster_refine_40k": 0.75,
    "raw_rect_refine_500k": 0.80,
    "tile_grouping_500k": 0.80,
    "bev_channels_150k": 1.00,
}


def _measure(function, repeats: int = 3) -> tuple[float, object]:
    best = float("inf")
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        current = function()
        best = min(best, time.perf_counter() - started)
        result = current
    return best, result


def run() -> dict[str, float]:
    rng = np.random.default_rng(20260805)
    points = rng.random((500_000, 3)) * np.array([500.0, 500.0, 30.0])
    sparse = rng.random((200_000, 3)) * 1000.0
    refine_points = rng.random((40_000, 2))
    refine_points += np.repeat(np.arange(40)[:, None], 1_000, axis=0) * np.array([3.0, 0.0])
    refine_labels = np.repeat(np.arange(1, 41, dtype=np.int32), 1_000)
    rectangle_points = rng.random((500_000, 3)) * np.array([1_000.0, 1_000.0, 2.0])
    rectangle_config = RectSearchConfig(raw_refine_margin=0.3)
    rectangle_detections = []
    base_vertices = np.array([[-2.25, -1.1], [2.25, -1.1], [2.25, 1.1], [-2.25, 1.1]])
    for center_y in np.linspace(50.0, 950.0, 10):
        for center_x in np.linspace(50.0, 950.0, 10):
            center = np.array([center_x, center_y])
            rectangle_detections.append(
                RectDetection(
                    tuple(center), 4.5, 2.2, 0.0, 1.0, 1.0, 0.0, 1.0,
                    10, 10, 1.0, 1.0, 0.0, base_vertices + center,
                )
            )

    raster_time, raster = _measure(lambda: RasterGrid.from_point_cloud(points, 0.5))
    voxel_time, voxel = _measure(lambda: VoxelGrid.from_point_cloud(points, 0.5))
    pmf_time, pmf = _measure(lambda: ground_mask(points[:250_000], 1.0), repeats=2)
    fec_time, labels = _measure(
        lambda: fec_cluster(sparse, 0.5, min_cluster_size=2),
        repeats=2,
    )
    hierarchy_time, hierarchy = _measure(
        lambda: voxel_hierarchy(points, 1.0, levels=7),
        repeats=2,
    )
    obb_time, obb = _measure(lambda: oriented_bounding_box_2d(points[:100_000, :2]))
    mvbb_time, mvbb = _measure(lambda: calculate_mvbb(points[:10_000]), repeats=2)
    refine_time, refined = _measure(
        lambda: refine_cluster_labels(refine_points, refine_labels),
        repeats=2,
    )
    raw_rect_time, refined_rectangles = _measure(
        lambda: _refine_rectangles_from_raw_points(
            rectangle_points,
            rectangle_detections,
            rectangle_config,
        ),
        repeats=2,
    )
    tile_time, tiles = _measure(
        lambda: list(tile_point_cloud(rectangle_points, 50.0, overlap=0.5, min_points=1)),
        repeats=2,
    )
    bev_points = points[:150_000].copy()
    bev_points[:, :2] %= 100.0
    bev_hag = np.clip(bev_points[:, 2], 0.0, 4.0).astype(np.float32)
    bev_time, bev = _measure(
        lambda: build_generic_v2(
            bev_points,
            bev_hag,
            0.25,
            (0.0, 0.0, 100.0, 100.0),
            channel_names=GENERIC_V2_MODEL_CHANNELS_12,
        ),
        repeats=2,
    )

    assert raster.aggregation.count.sum() == len(points)
    assert voxel.aggregation.count.sum() == len(points)
    assert pmf.shape == (250_000,)
    assert labels.shape == (200_000,)
    assert hierarchy.finest.aggregation.count.sum() == len(points)
    assert obb.area > 0
    assert mvbb[1] > 0
    assert refined.shape == (40_000,)
    assert len(refined_rectangles) == 100
    assert len(tiles) == 400
    assert bev[0].shape == (12, 400, 400)
    assert np.isfinite(bev[0]).all()
    return {
        "raster_500k": raster_time,
        "voxel_500k": voxel_time,
        "pmf_250k": pmf_time,
        "fec_sparse_200k": fec_time,
        "voxel_hierarchy_500k": hierarchy_time,
        "obb_2d_100k": obb_time,
        "mvbb_3d_10k": mvbb_time,
        "cluster_refine_40k": refine_time,
        "raw_rect_refine_500k": raw_rect_time,
        "tile_grouping_500k": tile_time,
        "bev_channels_150k": bev_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    args = parser.parse_args()
    results = run()
    failures = {
        name: (elapsed, LIMITS_SECONDS[name])
        for name, elapsed in results.items()
        if elapsed > LIMITS_SECONDS[name]
    }
    if args.json:
        print(json.dumps({"seconds": results, "limits": LIMITS_SECONDS}, indent=2))
    else:
        for name, elapsed in results.items():
            status = "PASS" if name not in failures else "FAIL"
            print(f"{status:4s} {name:24s} {elapsed:.4f}s <= {LIMITS_SECONDS[name]:.2f}s")
    if failures:
        details = ", ".join(f"{name}={value:.3f}s>{limit:.3f}s" for name, (value, limit) in failures.items())
        raise SystemExit(f"performance regression: {details}")


if __name__ == "__main__":
    main()
