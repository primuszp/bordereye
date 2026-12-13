import numpy as np
import pytest

from bordereye import (
    RasterGrid,
    fill_nodata,
    fill_nodata_nn,
    find_raster_holes,
    fit_lshape,
    merge_rasters,
    pit_filter,
    random_downsample,
)


def test_degenerate_inputs_have_defined_behavior():
    empty = np.empty((0, 3))
    assert random_downsample(empty, 50).shape == (0, 3)
    raster = RasterGrid.from_dense(np.full((2, 2), np.nan), 1.0, (0, 0))
    assert np.isnan(fill_nodata_nn(raster).mean).all()
    assert np.isnan(fill_nodata(raster).mean).all()
    assert np.isnan(pit_filter(raster).mean).all()
    with pytest.raises(ValueError):
        fit_lshape(np.array([[0, 0], [1, 1]]), angle_resolution_deg=0)
    with pytest.raises(ValueError):
        merge_rasters([raster, raster], prefer="typo")


def test_hole_area_is_world_area_and_border_can_be_excluded():
    data = np.ones((5, 5))
    data[0, 0] = np.nan
    data[2, 2] = np.nan
    raster = RasterGrid.from_dense(data, (2.0, 3.0), (0, 0))
    holes = find_raster_holes(raster, snap_edge=True, exclude_border=True)
    assert len(holes) == 1
    assert holes[0].hull_area == pytest.approx(6.0)


def test_pit_filter_does_not_create_zero_height_edges() -> None:
    raster = RasterGrid.from_dense(np.full((5, 5), 230.0), 1.0, (0.0, 0.0))

    filtered = pit_filter(raster)

    np.testing.assert_array_equal(filtered.mean, raster.mean)


def test_raster_rejects_nonfinite_point_coordinates() -> None:
    with pytest.raises(ValueError, match="finite"):
        RasterGrid.from_point_cloud(np.array([[0.0, np.nan, 1.0]]), 1.0)
