from __future__ import annotations

import numpy as np
import pytest

from bordereye import (
    RasterGrid,
    VehicleGeometryLimits,
    VoxelGrid,
    extract_raster_candidates,
    extract_voxel_candidates,
    filter_vehicle_candidates,
)
from bordereye.holes import find_raster_holes
from bordereye.terrain import build_dtm, filter_by_height_above_ground, height_above_ground


def test_raster_cell_statistics() -> None:
    points = np.array(
        [
            [0.1, 0.1, 1.0],
            [0.2, 0.2, 3.0],
            [1.1, 0.1, 5.0],
        ],
        dtype=float,
    )

    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)

    assert raster.shape == (1, 2)
    assert raster.ndim == 2
    assert raster.grid_shape == (2, 1)
    assert raster.occupied_count == 2
    assert raster.bounds == (0.1, 0.1, 2.1, 1.1)
    np.testing.assert_allclose(raster.mean, [[2.0, 5.0]])
    np.testing.assert_allclose(raster.minimum, [[1.0, 5.0]])
    np.testing.assert_allclose(raster.maximum, [[3.0, 5.0]])
    np.testing.assert_array_equal(raster.count, [[2, 1]])


def test_raster_sample_uses_same_stats() -> None:
    points = np.array(
        [
            [0.1, 0.1, 2.0],
            [0.2, 0.2, 4.0],
            [5.0, 5.0, 10.0],
        ],
        dtype=float,
    )
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)

    query = np.array([[0.3, 0.3, 0.0], [9.0, 9.0, 0.0]], dtype=float)
    np.testing.assert_allclose(raster.sample(query, "mean"), [3.0, np.nan])
    np.testing.assert_array_equal(raster.sample(query, "count"), [2, 0])


def test_lazy_dense_raster_samples_without_sparse_materialization() -> None:
    dense = np.array([[3.0, np.nan], [1.0, 2.0]])
    raster = RasterGrid.from_dense(dense, 1.0, (0.0, 0.0), lazy=True)
    query = np.array([[0.5, 0.5], [1.5, 1.5], [9.0, 9.0]])

    np.testing.assert_allclose(raster.sample(query), [1.0, np.nan, np.nan])
    np.testing.assert_array_equal(raster.sample(query, "count"), [1, 0, 0])
    assert raster._aggregation is None


def test_raster_sparse_sample_matches_dense_after_internal_sort() -> None:
    rng = np.random.default_rng(1)
    points = rng.random((500, 3)) * np.array([20.0, 15.0, 5.0])
    raster = RasterGrid.from_point_cloud(points, cell_size=0.5, bounds=(0.0, 0.0, 20.0, 15.0))
    query = points[:50]

    rows, cols = raster.row_col(query)
    dense = raster.mean
    expected = dense[rows, cols]

    np.testing.assert_allclose(raster.sample(query, "mean"), expected)


def test_voxel_cell_statistics() -> None:
    points = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.2, 0.2, 0.2],
            [1.1, 0.1, 0.1],
        ],
        dtype=float,
    )
    values = np.array([10.0, 20.0, 5.0], dtype=float)

    voxel = VoxelGrid.from_point_cloud(points, voxel_size=1.0, values=values)

    assert voxel.shape == (1, 1, 2)
    assert voxel.ndim == 3
    assert voxel.grid_shape == (2, 1, 1)
    assert voxel.occupied_count == 2
    assert voxel.bounds == (0.1, 0.1, 0.1, 2.1, 1.1, 1.1)
    np.testing.assert_allclose(voxel.mean, [[[15.0, 5.0]]])
    np.testing.assert_allclose(voxel.minimum, [[[10.0, 5.0]]])
    np.testing.assert_allclose(voxel.maximum, [[[20.0, 5.0]]])
    np.testing.assert_array_equal(voxel.count, [[[2, 1]]])


def test_voxel_sample() -> None:
    points = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]], dtype=float)
    voxel = VoxelGrid.from_point_cloud(points, voxel_size=1.0)

    query = np.array([[0.3, 0.3, 0.3], [2.0, 2.0, 2.0]], dtype=float)
    np.testing.assert_allclose(voxel.sample(query, "mean"), [0.15, np.nan])
    np.testing.assert_array_equal(voxel.sample(query, "count"), [2, 0])


def test_voxel_sparse_sample_matches_dense_after_internal_sort() -> None:
    rng = np.random.default_rng(2)
    points = rng.random((500, 3)) * np.array([10.0, 8.0, 6.0])
    voxel = VoxelGrid.from_point_cloud(points, voxel_size=0.5, bounds=(0.0, 0.0, 0.0, 10.0, 8.0, 6.0))
    query = points[:50]
    coords = voxel.index(query)
    dense = voxel.mean
    expected = dense[coords[:, 2], coords[:, 1], coords[:, 0]]

    np.testing.assert_allclose(voxel.sample(query, "mean"), expected)


def test_height_above_ground_filter() -> None:
    ground = np.array([[0.0, 0.0, 100.0], [1.0, 0.0, 101.0]], dtype=float)
    dtm = RasterGrid.from_point_cloud(ground, cell_size=1.0)
    off = np.array([[0.37, 0.42, 101.5], [1.27, 0.33, 105.0]], dtype=float)

    np.testing.assert_allclose(height_above_ground(off, dtm), [1.5, 4.0])
    filtered, mask = filter_by_height_above_ground(
        off, dtm, min_height=1.0, max_height=2.0
    )
    np.testing.assert_array_equal(mask, [True, False])
    np.testing.assert_allclose(filtered, [[0.37, 0.42, 101.5]])
    assert not np.allclose(filtered[0, :2], [0.5, 0.5])


def test_build_dtm_honors_selected_statistic() -> None:
    points = np.array([[0.1, 0.1, 1.0], [0.2, 0.2, 5.0], [1.1, 0.1, 3.0]])

    minimum = build_dtm(points, 1.0, stat="min")
    mean = build_dtm(points, 1.0, stat="mean")

    np.testing.assert_allclose(minimum.sample(points[:1]), [1.0])
    np.testing.assert_allclose(mean.sample(points[:1]), [3.0])
    assert minimum._aggregation is None


def test_find_raster_holes() -> None:
    points = np.array([[0.1, 0.1, 1.0], [2.1, 0.1, 1.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(
        points,
        cell_size=1.0,
        bounds=(0.0, 0.0, 3.0, 1.0),
    )

    holes = find_raster_holes(raster, min_cells=1)

    assert len(holes) == 1
    assert holes[0].area_cells == 1


def test_find_raster_holes_handles_degenerate_line() -> None:
    points = np.array([[0.1, 0.1, 1.0], [4.1, 0.1, 1.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(
        points,
        cell_size=1.0,
        bounds=(0.0, 0.0, 5.0, 1.0),
    )

    holes = find_raster_holes(raster, min_cells=3)

    assert len(holes) == 1
    assert holes[0].area_cells == 3
    assert holes[0].hull_area == 0.0


def test_explicit_raster_bounds_are_extent_not_inclusive_max() -> None:
    points = np.array([[0.1, 0.1, 1.0], [2.9, 0.1, 3.0], [3.0, 0.1, 9.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0, bounds=(0.0, 0.0, 3.0, 1.0))

    assert raster.grid_shape == (3, 1)
    assert raster.bounds == (0.0, 0.0, 3.0, 1.0)
    np.testing.assert_array_equal(raster.count, [[1, 0, 1]])
    np.testing.assert_allclose(raster.sample(np.array([[3.0, 0.1, 0.0]]), "mean"), [np.nan])


def test_explicit_voxel_bounds_are_extent_not_inclusive_max() -> None:
    points = np.array([[0.1, 0.1, 0.1], [2.9, 0.1, 0.1], [3.0, 0.1, 0.1]], dtype=float)
    voxel = VoxelGrid.from_point_cloud(points, voxel_size=1.0, bounds=(0.0, 0.0, 0.0, 3.0, 1.0, 1.0))

    assert voxel.grid_shape == (3, 1, 1)
    assert voxel.bounds == (0.0, 0.0, 0.0, 3.0, 1.0, 1.0)
    np.testing.assert_array_equal(voxel.count, [[[1, 0, 1]]])
    np.testing.assert_allclose(voxel.sample(np.array([[3.0, 0.1, 0.1]]), "mean"), [np.nan])


def test_raster_and_voxel_connected_components_are_parallel() -> None:
    raster_points = np.array(
        [[0.1, 0.1, 1.0], [1.1, 0.1, 1.0], [5.1, 0.1, 1.0]],
        dtype=float,
    )
    raster = RasterGrid.from_point_cloud(raster_points, cell_size=1.0)
    raster_components = raster.connected_components()

    assert [c.size for c in raster_components] == [2, 1]
    assert raster.component_world_bounds(raster_components[0]) == (0.1, 0.1, 2.1, 1.1)

    voxel_points = np.array(
        [[0.1, 0.1, 0.1], [1.1, 0.1, 0.1], [5.1, 0.1, 0.1]],
        dtype=float,
    )
    voxel = VoxelGrid.from_point_cloud(voxel_points, voxel_size=1.0)
    voxel_components = voxel.connected_components()

    assert [c.size for c in voxel_components] == [2, 1]
    assert voxel.component_world_bounds(voxel_components[0]) == (
        0.1,
        0.1,
        0.1,
        2.1,
        1.1,
        1.1,
    )


def test_sparse_components_do_not_allocate_the_empty_bounding_extent() -> None:
    from bordereye import connected_components_sparse

    coords = np.array(
        [[0, 0, 0], [1, 0, 0], [1_000_000_000, 1_000_000_000, 1_000_000_000]]
    )
    components = connected_components_sparse(coords)

    assert sorted(component.size for component in components) == [1, 2]


def test_raster_and_voxel_candidates_are_parallel() -> None:
    points = np.array(
        [
            [0.1, 0.1, 0.5],
            [1.1, 0.1, 1.5],
            [2.1, 0.1, 2.5],
        ],
        dtype=float,
    )

    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
    raster_candidates = extract_raster_candidates(raster)

    assert len(raster_candidates) == 1
    assert raster_candidates[0].source == "raster"
    assert raster_candidates[0].cell_count == 3
    assert raster_candidates[0].point_count == 3
    assert raster_candidates[0].length == 3.0
    assert raster_candidates[0].width == 1.0
    assert raster_candidates[0].height == 2.0

    voxel = VoxelGrid.from_point_cloud(points, voxel_size=(1.0, 1.0, 3.0))
    voxel_candidates = extract_voxel_candidates(voxel)

    assert len(voxel_candidates) == 1
    assert voxel_candidates[0].source == "voxel"
    assert voxel_candidates[0].cell_count == 3
    assert voxel_candidates[0].point_count == 3
    assert voxel_candidates[0].length == 3.0
    assert voxel_candidates[0].width == 1.0
    assert voxel_candidates[0].height == 3.0

    limits = VehicleGeometryLimits(
        min_length=2.0,
        max_length=4.0,
        min_width=0.5,
        max_width=2.0,
        min_height=1.0,
        max_height=3.5,
        min_points=3,
    )
    assert len(filter_vehicle_candidates(raster_candidates, limits)) == 1
    assert len(filter_vehicle_candidates(voxel_candidates, limits)) == 1


def test_index_agrees_with_from_point_cloud_on_cell_boundaries():
    """index() must bin a point into the same cell the grid built it into.

    Flooring with a reciprocal multiply (``* (1/cell_size)``) disagrees with the
    division used by from_point_cloud for points that land exactly on a cell
    boundary, because 1/cell_size is inexact for most cell sizes.
    """
    for cell_size in (0.1, 0.2, 0.7, 1.3, 2.9):
        steps = np.arange(1, 400)
        edge = steps * cell_size
        points = np.column_stack((edge, edge, np.zeros_like(edge)))
        grid = RasterGrid.from_point_cloud(points, cell_size)
        expected = np.floor((points[:, :2] - grid.origin) / grid.cell_size).astype(np.int64)
        np.testing.assert_array_equal(grid.index(points), expected)


def test_raster_sample_round_trips_every_occupied_cell_center():
    """sample() at a cell centre must return that cell's own aggregated value."""
    rng = np.random.default_rng(0)
    points = np.column_stack((
        rng.uniform(0.0, 50.0, 5000),
        rng.uniform(0.0, 50.0, 5000),
        rng.uniform(0.0, 10.0, 5000),
    ))
    for cell_size in (0.1, 0.7, 1.3):
        grid = RasterGrid.from_point_cloud(points, cell_size)
        centers = grid.cell_centers("mean")
        np.testing.assert_allclose(grid.sample(centers, "mean"), grid.values("mean"))


def _aligned_tile(origin_x, origin_y, cell_size, seed):
    rng = np.random.default_rng(seed)
    coords = np.arange(20) * cell_size + cell_size / 2.0
    grid_x, grid_y = np.meshgrid(origin_x + coords, origin_y + coords)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel(), rng.uniform(0.0, 5.0, grid_x.size)))
    return RasterGrid.from_point_cloud(
        points,
        cell_size,
        bounds=(origin_x, origin_y, origin_x + 10.0, origin_y + 10.0),
    )


def test_merge_rasters_mean_averages_overlapping_cells():
    from bordereye.raster_ops import merge_rasters

    cell_size = 0.5
    tiles = [_aligned_tile(0.0, 0.0, cell_size, 1), _aligned_tile(5.0, 5.0, cell_size, 2)]
    merged = merge_rasters(tiles, prefer="mean")
    actual = merged.to_dense("mean")

    rows, cols = actual.shape
    accumulated = np.zeros((rows, cols))
    weight = np.zeros((rows, cols))
    for tile in tiles:
        dense = tile.to_dense("mean")
        col_off = int(round((tile.origin[0] - merged.origin[0]) / cell_size))
        row_off = rows - int(round((tile.origin[1] - merged.origin[1]) / cell_size)) - tile.height
        valid = np.isfinite(dense)
        src_rows, src_cols = np.where(valid)
        accumulated[src_rows + row_off, src_cols + col_off] += dense[valid]
        weight[src_rows + row_off, src_cols + col_off] += 1
    expected = np.where(weight > 0, accumulated / np.maximum(weight, 1), np.nan)

    assert (weight > 1).sum() == 100, "the two tiles must genuinely overlap"
    np.testing.assert_allclose(actual, expected, equal_nan=True)


def test_grid_occupancy_and_occupied_coords_agree_with_dense_counts():
    """Public grid surface: occupancy(), occupied_coords, occupied_count."""
    rng = np.random.default_rng(11)
    points = np.column_stack((
        rng.uniform(0.0, 20.0, 4000),
        rng.uniform(0.0, 20.0, 4000),
        rng.uniform(0.0, 6.0, 4000),
    ))
    for grid in (
        RasterGrid.from_point_cloud(points, 1.0),
        VoxelGrid.from_point_cloud(points, 1.0),
    ):
        occupancy = grid.occupancy()
        assert occupancy.dtype == np.bool_
        assert occupancy.shape == grid.shape
        # An occupied cell is exactly a cell with a non-zero point count.
        np.testing.assert_array_equal(occupancy, grid.to_dense("count") > 0)
        assert int(occupancy.sum()) == grid.occupied_count

        coords = grid.occupied_coords
        assert len(coords) == grid.occupied_count
        # The view is read-only so callers cannot corrupt the shared aggregation.
        with pytest.raises(ValueError):
            coords[0, 0] = 0
