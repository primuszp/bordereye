import importlib

import numpy as np

from bordereye import (
    InstanceBBoxLimits,
    downsample,
    fit_box,
    rasterize,
    read_points,
    read_polygons,
    read_raster,
    segment_instances,
    voxelize,
    write_points,
    write_polygons,
    write_raster,
)


def test_simple_grid_and_box_api():
    points = np.array([[0, 0, 0], [1, 0, 1], [1, 1, 2], [0, 1, 1]], float)
    assert rasterize(points, 0.5).ndim == 2
    assert voxelize(points, 0.5).ndim == 3
    assert fit_box(points, method="obb").area == 1.0
    assert len(downsample(points, 1.0)) <= len(points)


def test_all_declared_top_level_exports_resolve():
    package = importlib.import_module("bordereye")
    assert package.__all__ == sorted(package.__all__)
    assert len(package.__all__) == len(set(package.__all__))
    for name in package.__all__:
        assert getattr(package, name) is not None


def test_simple_instance_api_accepts_direct_options():
    a = np.array([[0, 0, 0], [0.1, 0, 0.5], [0, 0.1, 1]], float)
    b = a + np.array([5, 5, 0])
    labels, stats = segment_instances(
        np.vstack((a, b)),
        radius=0.3,
        min_cluster_points=3,
        bbox_limits=InstanceBBoxLimits(0.01, 1, 0.01, 1, 0.5, 2),
    )
    assert stats.n_instances_after_filter == 2
    assert labels.max() == 2


def test_simple_io_api_roundtrips_supported_formats(tmp_path):
    points = np.array([[10, 20, 1], [11, 21, 2], [12, 22, 3]], dtype=float)
    las_path = write_points(tmp_path / "points.las", points)
    np.testing.assert_allclose(read_points(las_path), points, atol=0.001)

    raster = rasterize(points, 1.0)
    ers_path = write_raster(tmp_path / "surface", raster)
    assert ers_path.suffix == ".ers"
    np.testing.assert_allclose(read_raster(ers_path).mean, raster.mean, equal_nan=True)

    polygon = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], dtype=float)
    shp_path = write_polygons(tmp_path / "box.shp", [polygon])
    loaded = read_polygons(shp_path)
    assert len(loaded) == 1
    # Shapefile writers may normalize ring orientation; compare vertices as a set.
    expected = polygon[np.lexsort((polygon[:, 1], polygon[:, 0]))]
    actual = loaded[0].vertices[:4]
    actual = actual[np.lexsort((actual[:, 1], actual[:, 0]))]
    np.testing.assert_allclose(actual, expected)
