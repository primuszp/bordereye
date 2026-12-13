from __future__ import annotations

import laspy
import numpy as np
import pytest

from bordereye import RasterGrid, VoxelGrid, rasterize, read_points, voxelize, write_points


def _assert_same_aggregation(expected, actual) -> None:
    assert expected.shape == actual.shape
    np.testing.assert_allclose(expected.origin, actual.origin)
    np.testing.assert_array_equal(expected.aggregation.linear_index, actual.aggregation.linear_index)
    np.testing.assert_array_equal(expected.aggregation.coords, actual.aggregation.coords)
    np.testing.assert_array_equal(expected.aggregation.count, actual.aggregation.count)
    np.testing.assert_allclose(expected.aggregation.minimum, actual.aggregation.minimum)
    np.testing.assert_allclose(expected.aggregation.maximum, actual.aggregation.maximum)
    np.testing.assert_allclose(expected.aggregation.mean, actual.aggregation.mean, rtol=1e-14)


@pytest.mark.parametrize("suffix", [".las", ".laz"])
def test_streaming_raster_matches_in_memory_for_las_and_laz(tmp_path, suffix):
    rng = np.random.default_rng(20)
    points = rng.random((1200, 3)) * np.array([30.0, 20.0, 8.0])
    path = write_points(tmp_path / f"cloud{suffix}", points)
    loaded = read_points(path)

    expected = RasterGrid.from_point_cloud(loaded, cell_size=(0.5, 0.75))
    actual = rasterize(path, cell_size=(0.5, 0.75), chunk_size=97)

    _assert_same_aggregation(expected, actual)


def test_streaming_voxel_sparse_merge_matches_in_memory(tmp_path):
    rng = np.random.default_rng(21)
    points = rng.random((1400, 3)) * np.array([100.0, 80.0, 30.0])
    path = write_points(tmp_path / "sparse.las", points)
    loaded = read_points(path)

    expected = VoxelGrid.from_point_cloud(loaded, voxel_size=(0.5, 0.75, 1.25))
    actual = voxelize(path, voxel_size=(0.5, 0.75, 1.25), chunk_size=83)

    _assert_same_aggregation(expected, actual)


def test_streaming_explicit_bounds_match_in_memory_clipping(tmp_path):
    rng = np.random.default_rng(22)
    points = rng.uniform(-5.0, 15.0, (1000, 3))
    path = write_points(tmp_path / "bounded.las", points)
    loaded = read_points(path)
    raster_bounds = (0.0, 1.0, 10.0, 9.0)
    voxel_bounds = (0.0, 1.0, 2.0, 10.0, 9.0, 8.0)

    _assert_same_aggregation(
        RasterGrid.from_point_cloud(loaded, 1.0, bounds=raster_bounds),
        rasterize(path, 1.0, bounds=raster_bounds, chunk_size=71),
    )
    _assert_same_aggregation(
        VoxelGrid.from_point_cloud(loaded, 1.0, bounds=voxel_bounds),
        voxelize(path, 1.0, bounds=voxel_bounds, chunk_size=71),
    )


def test_streaming_api_validates_source_and_chunk_size(tmp_path):
    points = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    path = write_points(tmp_path / "points.las", points)

    with pytest.raises(ValueError, match="chunk_size"):
        rasterize(path, chunk_size=0)
    with pytest.raises(ValueError, match="only valid"):
        voxelize(points, chunk_size=10)
    with pytest.raises(ValueError, match="custom values"):
        rasterize(path, values=np.ones(2))


def test_streaming_rejects_empty_las(tmp_path):
    path = tmp_path / "empty.las"
    laspy.LasData(laspy.LasHeader(point_format=0, version="1.2")).write(path)

    with pytest.raises(ValueError, match="must not be empty"):
        rasterize(path)


@pytest.mark.parametrize("cell_size", [0.5, 2.0])
@pytest.mark.parametrize("chunk_size", [7777, 20000])
def test_streaming_matches_in_memory_for_every_statistic(tmp_path, cell_size, chunk_size):
    """The chunked LAS path and the in-memory path must agree exactly.

    Both share one grouping core, and the streaming side additionally merges
    partial results across chunks, so every statistic is compared at several
    chunk sizes that do not divide the point count evenly.
    """
    rng = np.random.default_rng(7)
    points = np.column_stack((
        rng.uniform(0.0, 80.0, 150_000),
        rng.uniform(0.0, 80.0, 150_000),
        rng.uniform(0.0, 20.0, 150_000),
    ))
    path = tmp_path / "cloud.las"
    write_points(path, points)
    # Compare against the quantised coordinates the reader actually returns.
    quantised = read_points(path)[:, :3]

    raster_bounds = (0.0, 0.0, 80.0, 80.0)
    voxel_bounds = (0.0, 0.0, 0.0, 80.0, 80.0, 20.0)
    pairs = (
        (RasterGrid.from_point_cloud(quantised, cell_size, bounds=raster_bounds),
         RasterGrid.from_las(path, cell_size, chunk_size=chunk_size, bounds=raster_bounds)),
        (VoxelGrid.from_point_cloud(quantised, cell_size, bounds=voxel_bounds),
         VoxelGrid.from_las(path, cell_size, chunk_size=chunk_size, bounds=voxel_bounds)),
    )
    for expected, actual in pairs:
        for stat in ("min", "max", "mean", "count"):
            np.testing.assert_allclose(
                expected.to_dense(stat), actual.to_dense(stat),
                equal_nan=True, rtol=1e-12,
            )
