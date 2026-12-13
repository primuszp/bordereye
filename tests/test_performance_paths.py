import numpy as np
import pytest

from bordereye import RasterGrid, fec_cluster, fill_nodata, voxel_downsample
from bordereye._aggregation import aggregate_linear, linearize_coords


def test_dense_aggregation_matches_expected_statistics():
    points = np.array(
        [[0.1, 0.1, 1.0], [0.2, 0.2, 3.0], [1.1, 0.1, 5.0]],
        dtype=np.float64,
    )
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
    np.testing.assert_array_equal(raster.aggregation.count, [2, 1])
    np.testing.assert_allclose(raster.aggregation.minimum, [1.0, 5.0])
    np.testing.assert_allclose(raster.aggregation.maximum, [3.0, 5.0])
    np.testing.assert_allclose(raster.aggregation.mean, [2.0, 5.0])


def test_voxel_downsample_averages_all_columns_and_returns_counts():
    points = np.array(
        [[0.1, 0.1, 0.1, 10.0], [0.2, 0.2, 0.2, 20.0], [1.1, 0.1, 0.1, 30.0]]
    )
    downsampled, counts = voxel_downsample(points, 1.0, return_counts=True)
    np.testing.assert_array_equal(counts, [2, 1])
    np.testing.assert_allclose(downsampled, [[0.15, 0.15, 0.15, 15.0], [1.1, 0.1, 0.1, 30.0]])


def test_linear_aggregation_dense_and_sparse_paths_match_reference():
    values = np.array([2.0, 4.0, 10.0, -1.0])
    for shape, cell_ids in (
        ((3, 2), np.array([0, 0, 4, 5])),
        ((1000, 1000, 10), np.array([0, 0, 5_000_001, 9_999_999])),
    ):
        aggregation = aggregate_linear(cell_ids, values, shape)
        np.testing.assert_array_equal(aggregation.linear_index, np.unique(cell_ids))
        np.testing.assert_array_equal(aggregation.count, [2, 1, 1])
        np.testing.assert_allclose(aggregation.minimum, [2.0, 10.0, -1.0])
        np.testing.assert_allclose(aggregation.maximum, [4.0, 10.0, -1.0])
        np.testing.assert_allclose(aggregation.mean, [3.0, 10.0, -1.0])
        np.testing.assert_array_equal(
            linearize_coords(aggregation.coords, shape),
            aggregation.linear_index,
        )


def test_voxel_downsample_sparse_domain_matches_group_means():
    points = np.array(
        [
            [0.0, 0.0, 0.0, 2.0],
            [0.1, 0.1, 0.1, 4.0],
            [1000.0, 1000.0, 1000.0, 8.0],
        ]
    )
    downsampled, counts = voxel_downsample(points, 1.0, return_counts=True)
    np.testing.assert_array_equal(counts, [2, 1])
    np.testing.assert_allclose(
        downsampled,
        [[0.05, 0.05, 0.05, 3.0], [1000.0, 1000.0, 1000.0, 8.0]],
    )


def test_fec_cluster_labels_connected_groups_and_filters_small_clusters():
    points = np.array(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [5.0, 0.0, 0.0]]
    )
    labels = fec_cluster(points, radius=0.2, min_cluster_size=2)
    np.testing.assert_array_equal(labels, [1, 1, 0])


def test_fill_nodata_respects_world_distance_limit():
    raster = RasterGrid.from_dense(
        np.array([[1.0, np.nan, np.nan], [1.0, np.nan, np.nan], [1.0, 1.0, 1.0]]),
        cell_size=1.0,
        origin=(0.0, 0.0),
    )
    filled = fill_nodata(raster, max_search_radius=1.1).mean
    assert np.isfinite(filled[1, 1])
    assert np.isnan(filled[0, 2])


def test_linear_cell_ids_reject_int64_overflow() -> None:
    with pytest.raises(ValueError, match="int64"):
        linearize_coords(np.array([[0, 0, 0]]), (10_000_000, 10_000_000, 10_000_000))
