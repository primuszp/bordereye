from __future__ import annotations

import numpy as np

from bordereye import read_points, voxel_hierarchy, write_points


def test_hierarchy_preserves_statistics_and_reaches_single_root() -> None:
    rng = np.random.default_rng(7)
    points = rng.random((10_000, 3)) * np.array([16.0, 8.0, 4.0])
    hierarchy = voxel_hierarchy(points, 0.5)

    assert hierarchy.coarsest.grid_shape == (1, 1, 1)
    for grid in hierarchy.levels:
        assert grid.aggregation.count.sum() == len(points)
        np.testing.assert_allclose(
            np.average(grid.aggregation.mean, weights=grid.aggregation.count),
            points[:, 2].mean(),
        )
        assert grid.aggregation.minimum.min() == points[:, 2].min()
        assert grid.aggregation.maximum.max() == points[:, 2].max()


def test_hierarchy_level_selection_and_box_query() -> None:
    points = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [5.1, 5.1, 5.1]])
    hierarchy = voxel_hierarchy(points, 0.5)

    assert hierarchy.level_for_size(1.0) == 1
    selected = hierarchy.query_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert selected.shape == (1, 5)
    assert selected[0, 4] == 2


def test_streaming_hierarchy_matches_array_hierarchy(tmp_path) -> None:
    rng = np.random.default_rng(8)
    points = rng.random((2_000, 3)) * 20.0
    path = write_points(tmp_path / "cloud.las", points)
    streamed = voxel_hierarchy(path, 1.0, levels=4, chunk_size=113)
    memory = voxel_hierarchy(read_points(path), 1.0, levels=4)

    assert len(streamed) == len(memory) == 4
    for actual, expected in zip(streamed.levels, memory.levels, strict=True):
        np.testing.assert_array_equal(actual.aggregation.coords, expected.aggregation.coords)
        np.testing.assert_array_equal(actual.aggregation.count, expected.aggregation.count)
        np.testing.assert_allclose(actual.aggregation.mean, expected.aggregation.mean)
