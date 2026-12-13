from __future__ import annotations

import numpy as np
import pytest

from bordereye import SpatialIndex, query_point_cloud_obb, spatial_index


def test_radius_queries_match_vectorized_distance_and_reuse_lazy_trees():
    rng = np.random.default_rng(30)
    points = rng.normal(size=(500, 3))
    index = spatial_index(points)
    assert index.built_dimensions == ()

    center_2d = np.array([0.2, -0.1])
    expected_2d = np.flatnonzero(np.linalg.norm(points[:, :2] - center_2d, axis=1) <= 0.7)
    np.testing.assert_array_equal(index.radius(center_2d, 0.7, use_3d=False), expected_2d)
    assert index.built_dimensions == (2,)

    center_3d = np.array([0.2, -0.1, 0.3])
    expected_3d = np.flatnonzero(np.linalg.norm(points - center_3d, axis=1) <= 0.7)
    np.testing.assert_array_equal(index.radius(center_3d, 0.7), expected_3d)
    assert index.built_dimensions == (2, 3)

    groups = index.radius_batch(np.vstack((center_3d, center_3d + 0.5)), 0.7)
    np.testing.assert_array_equal(groups[0], expected_3d)


def test_knn_returns_original_indices_and_minus_one_for_missing_neighbours():
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    index = SpatialIndex(points)

    distances, indices = index.knn(np.array([0.2, 0.0, 0.0]), k=2)
    np.testing.assert_allclose(distances, [0.2, 0.8])
    np.testing.assert_array_equal(indices, [0, 1])

    distances, indices = index.knn(
        np.array([10.0, 0.0, 0.0]),
        k=2,
        max_distance=1.0,
    )
    assert np.isinf(distances).all()
    np.testing.assert_array_equal(indices, [-1, -1])


def test_axis_aligned_box_polygon_and_z_filter_are_boundary_inclusive():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 3.0],
            [0.5, 0.5, 1.5],
            [2.0, 2.0, 1.0],
        ]
    )
    index = SpatialIndex(points)
    np.testing.assert_array_equal(index.box([0.0, 0.0], [1.0, 1.0]), [0, 1, 2, 3, 4])

    polygon = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_array_equal(index.polygon(polygon), [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(index.polygon(polygon, z_bounds=(1.0, 2.0)), [1, 2, 4])


def test_oriented_box_and_geometry_query_match_full_scan():
    rng = np.random.default_rng(31)
    points = rng.uniform([-10.0, -10.0, 0.0], [10.0, 10.0, 5.0], (5000, 3))
    index = SpatialIndex(points)
    args = dict(
        center=(1.0, -2.0, 0.5),
        width=3.0,
        length=7.0,
        height=2.5,
        rotation_angle=37.0,
    )

    expected, expected_corners = query_point_cloud_obb(points, **args)
    actual, actual_corners = query_point_cloud_obb(points, **args, index=index)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual_corners, expected_corners)

    indices = index.oriented_box(
        args["center"][:2],
        args["length"],
        args["width"],
        args["rotation_angle"],
        z_bounds=(args["center"][2], args["center"][2] + args["height"]),
    )
    np.testing.assert_allclose(index.select(indices), expected)
    np.testing.assert_array_equal(np.flatnonzero(index.mask(indices)), indices)


def test_spatial_index_validation():
    with pytest.raises(ValueError, match="Nx2"):
        SpatialIndex(np.ones((3, 1)))
    with pytest.raises(ValueError, match="finite"):
        SpatialIndex(np.array([[0.0, np.nan]]))

    index = SpatialIndex(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="3-D"):
        index.radius([0.0, 0.0, 0.0], 1.0)
    with pytest.raises(ValueError, match="maximum"):
        index.box([1.0, 1.0], [0.0, 0.0])


def test_non_coordinate_columns_may_be_nan():
    """Intensity/classification columns are never indexed, so NaN there is fine."""
    points = np.array([[0.0, 0.0, 0.0, np.nan], [1.0, 1.0, 1.0, 5.0]])
    index = SpatialIndex(points)
    np.testing.assert_array_equal(index.radius([0.0, 0.0, 0.0], 0.5), [0])
