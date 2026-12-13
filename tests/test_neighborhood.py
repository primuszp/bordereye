from __future__ import annotations

import numpy as np
import pytest

from bordereye import (
    SpatialIndex,
    denoise,
    estimate_normals,
    filter_radius_outliers,
    filter_statistical_outliers,
    local_geometry,
    radius_outlier_mask,
    statistical_outlier_mask,
)


def test_radius_outlier_filter_removes_isolated_points_and_preserves_columns():
    xy = np.array([(x, y) for x in (0.0, 0.1, 0.2) for y in (0.0, 0.1, 0.2)])
    cluster = np.column_stack((xy, np.zeros(len(xy)), np.arange(len(xy))))
    points = np.vstack((cluster, [5.0, 5.0, 5.0, 99.0])).astype(np.float32)
    index = SpatialIndex(points)

    mask = radius_outlier_mask(points, 0.15, min_neighbors=2, index=index)
    filtered, returned_mask = filter_radius_outliers(
        points,
        0.15,
        min_neighbors=2,
        index=index,
    )
    np.testing.assert_array_equal(mask, [True] * 9 + [False])
    np.testing.assert_array_equal(returned_mask, mask)
    assert filtered.shape == (9, 4)
    assert filtered.dtype == np.float32


def test_statistical_outlier_filter_removes_far_points_and_reuses_index():
    rng = np.random.default_rng(40)
    cluster = rng.normal(0.0, 0.2, (600, 3))
    points = np.vstack((cluster, [[8.0, 8.0, 8.0], [15.0, 15.0, 15.0]]))
    index = SpatialIndex(points)

    direct = statistical_outlier_mask(points, neighbors=20, std_ratio=1.5)
    reused = statistical_outlier_mask(
        points,
        neighbors=20,
        std_ratio=1.5,
        index=index,
        batch_size=73,
    )
    np.testing.assert_array_equal(reused, direct)
    assert direct[:-2].mean() > 0.95
    assert not direct[-2:].any()

    filtered, mask = filter_statistical_outliers(points, 20, 1.5, index=index)
    np.testing.assert_array_equal(mask, direct)
    assert len(filtered) == int(direct.sum())


def test_denoise_combines_filters_and_maps_mask_to_original_rows():
    rng = np.random.default_rng(41)
    cluster = rng.normal(0.0, 0.05, (200, 3))
    points = np.vstack((cluster, [[3.0, 3.0, 3.0], [6.0, 6.0, 6.0]]))
    filtered, mask = denoise(
        points,
        radius=0.2,
        min_neighbors=4,
        statistical_neighbors=12,
        std_ratio=2.0,
    )
    assert mask.shape == (len(points),)
    assert not mask[-2:].any()
    np.testing.assert_allclose(filtered, points[mask])


def test_plane_normals_planarity_and_curvature():
    axis = np.linspace(-2.0, 2.0, 20)
    x, y = np.meshgrid(axis, axis)
    plane = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    index = SpatialIndex(plane)
    features = local_geometry(plane, neighbors=20, index=index, batch_size=37)

    assert np.median(features.normals[:, 2]) > 0.999
    assert np.median(features.planarity) > 0.4
    assert np.max(features.curvature) < 1e-12
    assert np.median(features.verticality) < 1e-12
    assert index.built_dimensions == (3,)


def test_linearity_and_batch_independent_normal_estimation():
    x = np.linspace(-5.0, 5.0, 200)
    line = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
    features = local_geometry(line, neighbors=15, batch_size=23)
    assert np.median(features.linearity) > 0.999
    assert np.max(features.planarity) < 1e-12

    axis = np.linspace(-1.0, 1.0, 12)
    x_grid, y_grid = np.meshgrid(axis, axis)
    plane = np.column_stack((x_grid.ravel(), y_grid.ravel(), np.zeros(x_grid.size)))
    small_batches = estimate_normals(plane, neighbors=12, batch_size=17)
    one_batch = estimate_normals(plane, neighbors=12, batch_size=1000)
    np.testing.assert_allclose(small_batches, one_batch)


def test_neighborhood_validation():
    points = np.zeros((5, 3))
    with pytest.raises(ValueError, match="radius"):
        radius_outlier_mask(points, 0.0)
    with pytest.raises(ValueError, match="neighbors"):
        statistical_outlier_mask(points, neighbors=0)
    with pytest.raises(ValueError, match="at least three"):
        estimate_normals(points[:2])
    with pytest.raises(ValueError, match="built from points"):
        radius_outlier_mask(points, 1.0, index=SpatialIndex(np.ones((5, 3))))
