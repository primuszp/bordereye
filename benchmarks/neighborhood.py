"""Benchmark denoising and local PCA features on a synthetic point cloud."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import (
    local_geometry,
    radius_outlier_mask,
    spatial_index,
    statistical_outlier_mask,
)


def elapsed(function):
    started = time.perf_counter()
    result = function()
    return time.perf_counter() - started, result


def main() -> None:
    rng = np.random.default_rng(42)
    points = rng.random((250_000, 3)) * np.array([1000.0, 1000.0, 30.0])
    index = spatial_index(points)

    radius_cold, radius_keep = elapsed(
        lambda: radius_outlier_mask(points, 2.0, min_neighbors=1, index=index)
    )
    radius_warm, repeated_keep = elapsed(
        lambda: radius_outlier_mask(points, 2.0, min_neighbors=1, index=index)
    )
    assert np.array_equal(radius_keep, repeated_keep)

    statistical, statistical_keep = elapsed(
        lambda: statistical_outlier_mask(points, neighbors=20, index=index)
    )
    features, geometry = elapsed(lambda: local_geometry(points, neighbors=20, index=index))
    assert len(statistical_keep) == len(points)
    assert geometry.normals.shape == points.shape

    print(f"points={len(points):,}, neighbours=20")
    print(f"radius filter:      cold={radius_cold:.4f}s warm={radius_warm:.4f}s")
    print(f"statistical filter: warm={statistical:.4f}s")
    print(f"local PCA features: warm={features:.4f}s ({len(points) / features:,.0f} points/s)")


if __name__ == "__main__":
    main()
