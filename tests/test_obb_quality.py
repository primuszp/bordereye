from __future__ import annotations

import numpy as np
import pytest

from bordereye import (
    calculate_mvbb,
    calculate_obb_corners,
    fit_box,
    fit_lshape,
    oriented_bounding_box_2d,
    polygon_iou,
    rectangularity_2d,
)
from bordereye.candidates import GridCandidate


def _rotation_2d(angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def test_collinear_obb_is_tight_and_oriented() -> None:
    points = np.column_stack((np.arange(11.0), np.arange(11.0)))
    box = oriented_bounding_box_2d(points)

    assert box.length == pytest.approx(np.sqrt(200.0))
    assert box.width == pytest.approx(0.0, abs=1e-12)
    assert box.area == pytest.approx(0.0, abs=1e-12)
    assert box.rotation_deg == pytest.approx(45.0)
    assert box.contains(points).all()


def test_obb_is_stable_for_large_world_coordinates() -> None:
    rectangle = np.array([[-3.0, -1.0], [3.0, -1.0], [3.0, 1.0], [-3.0, 1.0]])
    points = rectangle @ _rotation_2d(37.0).T + np.array([1.0e12, -2.0e12])
    box = oriented_bounding_box_2d(points)

    assert box.length == pytest.approx(6.0, abs=5e-4)
    assert box.width == pytest.approx(2.0, abs=5e-4)
    assert box.rotation_deg == pytest.approx(37.0, abs=0.01)
    assert box.contains(points, margin=2e-4).all()
    assert np.linalg.norm(box.vertices[1] - box.vertices[0]) == pytest.approx(box.length, abs=2e-4)


def test_mvbb_recovers_arbitrarily_rotated_cuboid() -> None:
    local = np.array(
        [[x, y, z] for z in (-0.5, 0.5) for y in (-1.0, 1.0) for x in (-3.0, 3.0)]
    )
    rng = np.random.default_rng(9)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation[:, 0] *= np.linalg.det(rotation)
    points = local @ rotation.T + np.array([500_000.0, 200_000.0, 120.0])

    corners, volume = calculate_mvbb(points)

    assert corners.shape == (8, 3)
    assert volume == pytest.approx(12.0, rel=1e-8)


def test_mvbb_handles_coplanar_and_repeated_points() -> None:
    plane = np.array([[0.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    corners, volume = calculate_mvbb(plane)
    point_corners, point_volume = calculate_mvbb(np.repeat([[1.0, 2.0, 3.0]], 4, axis=0))

    assert corners.shape == (8, 3)
    assert volume == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_array_equal(point_corners, np.repeat([[1.0, 2.0, 3.0]], 8, axis=0))
    assert point_volume == 0.0


def test_fit_box_exposes_all_box_models() -> None:
    points = np.array(
        [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 2.0) for x in (0.0, 4.0)]
    )

    assert fit_box(points, method="obb").area == pytest.approx(8.0)
    assert fit_box(points, method="obb3d").volume == pytest.approx(8.0)
    assert fit_box(points, method="mvbb").volume == pytest.approx(8.0)
    assert fit_box(points, method="mvbb").contains(points, margin=1e-10).all()


def test_lshape_uses_same_canonical_long_edge_convention() -> None:
    rectangle = np.array([[-3.0, -1.0], [3.0, -1.0], [3.0, 1.0], [-3.0, 1.0]])
    points = rectangle @ _rotation_2d(120.0).T
    result = fit_lshape(points, criterion="area", angle_resolution_deg=0.25)

    assert 0.0 <= result.rotation_deg < 180.0
    assert np.linalg.norm(result.vertices[1] - result.vertices[0]) == pytest.approx(result.length)


@pytest.mark.parametrize(
    "points",
    [np.array([[np.nan, 0.0]]), np.array([[0.0, np.inf]])],
)
def test_obb_rejects_nonfinite_points(points: np.ndarray) -> None:
    with pytest.raises(ValueError, match="finite"):
        oriented_bounding_box_2d(points)


def test_corner_builder_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="finite"):
        calculate_obb_corners(-1.0, 2.0, 3.0, 0.0)
    with pytest.raises(ValueError, match="center"):
        calculate_obb_corners(1.0, 2.0, 3.0, 0.0, center=(0.0, 1.0))


def test_grid_candidate_uses_oriented_footprint_area() -> None:
    rectangle = np.array([[-3.0, -1.0], [3.0, -1.0], [3.0, 1.0], [-3.0, 1.0]])
    rotated = rectangle @ _rotation_2d(45.0).T
    obb = oriented_bounding_box_2d(rotated)
    candidate = GridCandidate(
        id=1,
        source="voxel",
        coords=np.zeros((1, 3), dtype=np.int64),
        world_bounds=(-3.0, -3.0, 0.0, 3.0, 3.0, 2.0),
        dimensions=(6.0, 6.0, 2.0),
        cell_count=1,
        point_count=1,
        value_min=0.0,
        value_max=2.0,
        value_mean=1.0,
        obb_2d=obb,
    )

    assert candidate.footprint_area == pytest.approx(12.0)
    assert candidate.volume == pytest.approx(24.0)


def test_polygon_iou_is_independent_of_vertex_winding() -> None:
    rectangle = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])

    assert polygon_iou(rectangle, rectangle) == pytest.approx(1.0)
    assert polygon_iou(rectangle, rectangle[::-1]) == pytest.approx(1.0)
    assert polygon_iou(rectangle[::-1], rectangle) == pytest.approx(1.0)
    assert polygon_iou(rectangle[::-1], rectangle[::-1]) == pytest.approx(1.0)


def test_rectangularity_reuses_the_fitted_convex_hull() -> None:
    rectangle = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [0.0, 2.0]])
    l_shape = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 1.0], [1.0, 1.0], [1.0, 2.0], [0.0, 2.0]])

    ratio, box = rectangularity_2d(rectangle)
    l_ratio, _ = rectangularity_2d(l_shape)

    assert ratio == pytest.approx(1.0)
    assert box.area == pytest.approx(8.0)
    assert l_ratio == pytest.approx(6.5 / 8.0)
