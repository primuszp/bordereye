from pathlib import Path

import numpy as np
import pytest

from bordereye import (
    TileInfo,
    export_tile_layout_csv,
    scan_tiles,
    summarize_tiles,
    tile_point_cloud,
    write_las,
)


def test_tile_summary_and_csv_do_not_load_points(tmp_path):
    tile = TileInfo(Path("tile10.laz"), 0, 0, 1, 10, 20, 6, 123)
    assert "Total points: 123" in summarize_tiles([tile])
    output = export_tile_layout_csv([tile], tmp_path / "layout" / "tiles.csv")
    text = output.read_text(encoding="utf-8")
    assert "point_count" in text and "tile10.laz" in text


def test_tile_point_cloud_uses_nonoverlapping_cores_and_one_overlap_border():
    points = np.column_stack((np.array([0.0, 0.9, 1.0, 1.1, 2.0]), np.zeros(5), np.arange(5)))

    plain = list(tile_point_cloud(points, 1.0, min_points=1))
    overlapping = list(tile_point_cloud(points, 1.0, overlap=0.2, min_points=1))

    assert [tile[:, 0].tolist() for tile, _ in plain] == [[0.0, 0.9], [1.0, 1.1, 2.0]]
    assert [tile[:, 0].tolist() for tile, _ in overlapping] == [
        [0.0, 0.9, 1.0, 1.1],
        [0.9, 1.0, 1.1, 2.0],
    ]
    assert [bounds for _, bounds in overlapping] == [
        (0.0, 0.0, 1.0, 1.0),
        (1.0, 0.0, 2.0, 1.0),
    ]


def test_tile_point_cloud_handles_one_point_and_validates_parameters():
    point = np.array([[3.0, 4.0, 5.0]])
    tiles = list(tile_point_cloud(point, 10.0, min_points=1))

    assert len(tiles) == 1
    np.testing.assert_array_equal(tiles[0][0], point)
    with pytest.raises(ValueError, match="overlap"):
        list(tile_point_cloud(point, 1.0, overlap=1.0, min_points=1))


def test_scan_tiles_default_accepts_uppercase_extensions(tmp_path):
    path = tmp_path / "TILE10.LAS"
    write_las(path, np.array([[1.0, 2.0, 3.0]]))

    tiles = scan_tiles(tmp_path)

    assert len(tiles) == 1
    assert tiles[0].path == path


def test_tile_info_bounds_accessors():
    """bounds_xy / bounds_xyz are part of the TileInfo result contract."""
    from bordereye.tiles import TileInfo

    tile = TileInfo(
        path=Path("a.las"),
        min_x=1.0, min_y=2.0, min_z=3.0,
        max_x=4.0, max_y=6.0, max_z=9.0,
        point_count=10,
    )
    assert tile.bounds_xy == (1.0, 2.0, 4.0, 6.0)
    assert tile.bounds_xyz == (1.0, 2.0, 3.0, 4.0, 6.0, 9.0)
    assert (tile.width, tile.height_xy, tile.z_range) == (3.0, 4.0, 6.0)
