import numpy as np
import pytest

from bordereye.ml.bev.core.data import _rotate_px, _rotate_ignore_corners


@pytest.mark.parametrize('fx', [False, True])
@pytest.mark.parametrize('fy', [False, True])
@pytest.mark.parametrize('k', range(4))
def test_continuous_cell_center_follows_raster_under_all_transforms(fx, fy, k):
    size = 16
    raster = np.zeros((size, size))
    raster[3, 7] = 1
    x, y = 7.5, 3.5
    if fx:
        raster = raster[:, ::-1]
        x = size - x
    if fy:
        raster = raster[::-1, :]
        y = size - y
    raster = np.rot90(raster, k)
    tx, ty, _ = _rotate_px(x, y, 0, size, k, boundary_coordinates=True)
    row, col = np.argwhere(raster == 1)[0]
    assert (tx, ty) == (col + 0.5, row + 0.5)
    cols, rows = _rotate_ignore_corners(np.array([x]), np.array([y]), size, k,
                                       boundary_coordinates=True)
    np.testing.assert_allclose([cols[0], rows[0]], [tx, ty])


def test_legacy_default_stays_index_based():
    assert _rotate_px(7.5, 3.5, 0, 16, 1) == (3.5, 7.5, 90)
