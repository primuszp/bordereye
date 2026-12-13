import numpy as np
import pytest

from bordereye import PolygonFeature, read_shapefile, write_shapefile


def test_generic_shapefile_roundtrip(tmp_path):
    polygon = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    path = write_shapefile(
        [PolygonFeature(polygon, {"kind": "car", "score": 0.75})],
        tmp_path / "nested" / "boxes.shp",
        crs_wkt="LOCAL_CS[\"test\"]",
    )
    result = read_shapefile(path)
    assert len(result) == 1
    assert result[0].properties["id"] == 1
    assert result[0].properties["kind"] == "car"
    assert np.allclose(result[0].vertices[0], result[0].vertices[-1])
    assert path.with_suffix(".prj").exists()


def test_long_dbf_names_are_disambiguated_and_reader_closes_files(tmp_path):
    polygon = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    path = write_shapefile(
        [PolygonFeature(polygon, {"abcdefghij_A": 1, "abcdefghij_B": 2, "ID": 3})],
        tmp_path / "fields.shp",
    )

    properties = read_shapefile(path)[0].properties

    assert sorted(properties.values()) == [1, 1, 2, 3]
    assert len({name.upper() for name in properties}) == 4
    # A leaked pyshp reader keeps the DBF locked on Windows.
    path.with_suffix(".dbf").rename(tmp_path / "renamed.dbf")


def test_shapefile_rejects_nonfinite_coordinates(tmp_path):
    polygon = np.array([[0, 0], [1, 0], [np.nan, 1]], float)
    with pytest.raises(ValueError, match="finite"):
        write_shapefile([polygon], tmp_path / "invalid.shp")


def test_polygon_hole_roundtrip_stays_one_feature(tmp_path):
    shell = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
    hole = np.array([[1, 1], [1, 3], [3, 3], [3, 1]], float)
    path = write_shapefile(
        [PolygonFeature(shell, {"kind": "courtyard"}, holes=(hole,))],
        tmp_path / "donut.shp",
    )

    result = read_shapefile(path)

    assert len(result) == 1
    assert len(result[0].holes) == 1
    assert result[0].properties["kind"] == "courtyard"
