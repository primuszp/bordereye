"""Micro-benchmarks for capabilities migrated from OmniEye."""
from __future__ import annotations

import time

import numpy as np

from bordereye import reindex_instance_id_by_centroid


def _legacy_centroid_reindex(points, ids):
    """Reference loop used only to quantify the vectorised replacement."""
    unique = np.unique(ids[ids > 0])
    centroids = np.array([points[ids == uid, :2].mean(0) for uid in unique])
    order = np.lexsort((unique, np.round(centroids[:, 1], 6), np.round(centroids[:, 0], 6)))
    result = np.zeros_like(ids)
    for new_id, index in enumerate(order, 1):
        result[ids == unique[index]] = new_id
    return result


def _seconds(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return time.perf_counter() - start, result


def main():
    rng = np.random.default_rng(42)
    points = rng.random((250_000, 3)) * (1000, 1000, 30)
    ids = rng.integers(0, 501, len(points), dtype=np.uint32)
    old_time, old = _seconds(_legacy_centroid_reindex, points, ids)
    new_time, new = _seconds(reindex_instance_id_by_centroid, points, ids)
    np.testing.assert_array_equal(old, new)
    print(f"centroid ID reindex: {new_time:.4f}s, legacy {old_time:.4f}s, "
          f"speedup {old_time / new_time:.2f}x")


if __name__ == "__main__":
    main()
