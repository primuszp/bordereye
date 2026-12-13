from __future__ import annotations

import numpy as np
import pytest

from bordereye import (
    ERMapper,
    RasterGrid,
    VehicleGeometryLimits,
    calculate_obb_corners,
    detect_offground_vehicle_candidates,
    oriented_bounding_box_2d,
    query_point_cloud_obb,
)


def test_query_point_cloud_obb() -> None:
    points = np.array(
        [
            [0.0, 0.0, 0.5],
            [0.5, 0.5, 0.5],
            [5.0, 5.0, 0.5],
        ],
        dtype=float,
    )
    selected, corners = query_point_cloud_obb(
        points,
        center=(0.0, 0.0, 0.0),
        width=2.0,
        length=2.0,
        height=1.0,
        rotation_angle=0.0,
    )
    assert corners.shape == (8, 3)
    assert len(selected) == 2


def test_calculate_obb_corners_shape() -> None:
    corners = calculate_obb_corners(width=2.0, length=4.0, height=1.5, rotation_angle=30.0)
    assert corners.shape == (8, 3)
    assert np.isclose(corners[:, 2].min(), 0.0)


def test_oriented_bbox_rotation_follows_long_side() -> None:
    rect = np.array(
        [
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=float,
    )
    angle = np.deg2rad(30.0)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    obb = oriented_bounding_box_2d(rect @ rot.T)

    assert np.isclose(obb.length, 4.0)
    assert np.isclose(obb.width, 1.0)
    normalized = (obb.rotation_deg + 180.0) % 180.0
    assert np.isclose(normalized, 30.0)


def test_vehicle_candidates_from_offground_points() -> None:
    xs, ys = np.meshgrid(np.arange(0.1, 3.0, 1.0), np.arange(0.1, 2.0, 1.0))
    points = np.column_stack((xs.ravel(), ys.ravel(), np.full(xs.size, 1.5)))
    candidates = detect_offground_vehicle_candidates(
        points,
        cell_size=1.0,
        limits=VehicleGeometryLimits(
            min_length=2.0,
            max_length=4.0,
            min_width=1.0,
            max_width=3.0,
            min_height=0.0,
            max_height=2.0,
            min_points=4,
        ),
        min_cells=4,
    )
    assert len(candidates) == 1


def test_ermapper_roundtrip(tmp_path) -> None:
    points = np.array([[0.1, 0.1, 1.0], [1.1, 0.1, 2.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
    path = tmp_path / "grid.ers"
    ERMapper().write(path, raster)
    loaded = ERMapper().read(path)
    np.testing.assert_allclose(loaded.mean, raster.mean)


def test_oriented_bounding_box_3d_contains():
    import numpy as np

    from bordereye import oriented_bounding_box_3d

    rng = np.random.default_rng(3)
    # 4 x 2 x 1.5 box rotated 30 deg, centred at (10, 20, 1)
    local = rng.uniform([-2, -1, -0.75], [2, 1, 0.75], (500, 3))
    a = np.deg2rad(30)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    pts = local @ rot.T + [10, 20, 1]

    obb = oriented_bounding_box_3d(pts)
    assert abs(obb.length - 4) < 0.2 and abs(obb.width - 2) < 0.2
    assert abs(obb.height - 1.5) < 0.1
    assert abs(obb.center[2] - 1.0) < 0.05
    assert obb.contains(pts, margin=1e-6).all()
    outside = pts + rot @ [5, 0, 0]
    assert not obb.contains(outside).any()
    assert obb.vertices.shape == (8, 3)
    assert abs(obb.volume - obb.length * obb.width * obb.height) < 1e-9


def test_write_las_attributes(tmp_path):
    import numpy as np

    from bordereye import read_las_full, write_las

    xyz = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    write_las(tmp_path / "a.las", xyz,
              classification=[1, 2, 3], intensity=[10, 20, 30],
              point_source_id=[7, 7, 9])
    back = read_las_full(tmp_path / "a.las")
    assert np.allclose(back["xyz"], xyz, atol=1e-3)
    assert back["classification"].tolist() == [1, 2, 3]
    assert back["intensity"].tolist() == [10, 20, 30]
    assert back["point_source_id"].tolist() == [7, 7, 9]

    from bordereye import iter_points
    chunks = list(iter_points(tmp_path / "a.las", chunk_size=2, attributes=True))
    assert [len(chunk["xyz"]) for chunk in chunks] == [2, 1]
    assert np.concatenate([chunk["point_source_id"] for chunk in chunks]).tolist() == [7, 7, 9]


def test_write_las_rejects_values_that_would_wrap_or_truncate(tmp_path):
    from bordereye import write_las

    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    with pytest.raises(ValueError, match="classification values"):
        write_las(tmp_path / "class.las", xyz, classification=np.array([0, 32]))
    with pytest.raises(ValueError, match="intensity must contain finite integer"):
        write_las(tmp_path / "intensity.las", xyz, intensity=np.array([1.0, 2.5]))
    with pytest.raises(ValueError, match="coordinates must be finite"):
        write_las(tmp_path / "nan.las", np.array([[0.0, np.nan, 0.0]]))


def test_detected_vehicle_derived_properties():
    """bounds_2d / has_height are part of the DetectedVehicle result contract."""
    import math

    from bordereye.detection import detect_vehicles

    rng = np.random.default_rng(5)
    ground = np.column_stack((
        rng.uniform(0.0, 30.0, 8000), rng.uniform(0.0, 30.0, 8000), np.zeros(8000),
    ))
    body = []
    for cx, cy in ((8.0, 8.0), (20.0, 18.0)):
        n = 1500
        body.append(np.column_stack((
            cx + rng.uniform(-2.2, 2.2, n),
            cy + rng.uniform(-0.9, 0.9, n),
            rng.uniform(1.0, 1.6, n),
        )))
    vehicles = detect_vehicles(np.vstack([ground, *body]))
    assert vehicles, "the synthetic scene must produce detections"
    for vehicle in vehicles:
        min_x, min_y, max_x, max_y = vehicle.bounds_2d
        assert (min_x, min_y) == (
            float(vehicle.vertices_2d[:, 0].min()), float(vehicle.vertices_2d[:, 1].min())
        )
        assert (max_x, max_y) == (
            float(vehicle.vertices_2d[:, 0].max()), float(vehicle.vertices_2d[:, 1].max())
        )
        assert max_x >= min_x and max_y >= min_y
        assert vehicle.has_height is (not math.isnan(vehicle.height))
