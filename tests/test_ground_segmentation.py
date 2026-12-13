from __future__ import annotations

import numpy as np
import pytest

from bordereye import ground_mask, progressive_ground_dtm, segment_ground, write_points


def _sloped_scene() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x, y = np.meshgrid(np.arange(0.0, 30.0, 0.25), np.arange(0.0, 30.0, 0.25))
    xyz = np.column_stack((x.ravel(), y.ravel(), (0.08 * x + 0.03 * y).ravel()))
    xyz[:, 2] += rng.normal(0.0, 0.015, len(xyz))

    # Replace terrain returns inside two footprints with elevated object returns.
    object_mask = (
        ((xyz[:, 0] >= 8.0) & (xyz[:, 0] <= 11.0) & (xyz[:, 1] >= 8.0) & (xyz[:, 1] <= 11.0))
        | ((xyz[:, 0] >= 18.0) & (xyz[:, 0] <= 23.0) & (xyz[:, 1] >= 16.0) & (xyz[:, 1] <= 20.0))
    )
    xyz[object_mask, 2] += 2.0
    return xyz, ~object_mask


def test_pmf_separates_objects_from_sloped_ground() -> None:
    points, expected_ground = _sloped_scene()
    actual = ground_mask(
        points,
        cell_size=0.5,
        max_window_size=8.0,
        slope=0.2,
        classify_threshold=0.20,
    )

    ground_recall = np.count_nonzero(actual & expected_ground) / expected_ground.sum()
    object_rejection = np.count_nonzero(~actual & ~expected_ground) / (~expected_ground).sum()
    assert ground_recall > 0.98
    assert object_rejection > 0.98


def test_segment_ground_preserves_columns_and_returns_mask() -> None:
    points, _ = _sloped_scene()
    intensity = np.arange(len(points), dtype=np.float64)
    cloud = np.column_stack((points, intensity))
    selected, mask = segment_ground(cloud, 0.5, max_window_size=8.0, slope=0.2)

    np.testing.assert_array_equal(selected, cloud[mask])
    assert selected.shape[1] == 4
    assert mask.dtype == np.bool_


def test_streaming_tiled_ground_mask_matches_in_memory(tmp_path) -> None:
    points, _ = _sloped_scene()
    path = write_points(tmp_path / "scene.las", points)
    loaded_mask = ground_mask(
        path,
        0.5,
        max_window_size=8.0,
        slope=0.2,
        classify_threshold=0.20,
        chunk_size=997,
        tile_size=7.0,
    )
    memory_mask = ground_mask(
        points,
        0.5,
        max_window_size=8.0,
        slope=0.2,
        classify_threshold=0.20,
    )

    assert np.count_nonzero(loaded_mask != memory_mask) / len(points) < 0.005


def test_progressive_ground_dtm_is_finite_and_tracks_slope() -> None:
    points, _ = _sloped_scene()
    dtm = progressive_ground_dtm(points, 0.5, max_window_size=8.0, slope=0.2)
    query = np.array([[2.0, 2.0, 0.0], [27.0, 27.0, 0.0]])
    expected = 0.08 * query[:, 0] + 0.03 * query[:, 1]

    assert np.isfinite(dtm.mean).all()
    np.testing.assert_allclose(dtm.sample(query), expected, atol=0.15)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cell_size": 0.0}, "cell_size"),
        ({"max_window_size": 0.0}, "max_window_size"),
        ({"slope": -1.0}, "thresholds"),
        ({"initial_distance": 2.0, "max_distance": 1.0}, "initial_distance"),
        ({"max_raster_cells": 10}, "terrain raster"),
    ],
)
def test_ground_filter_validation(kwargs: dict[str, float | int], message: str) -> None:
    points, _ = _sloped_scene()
    with pytest.raises(ValueError, match=message):
        progressive_ground_dtm(points, **kwargs)
