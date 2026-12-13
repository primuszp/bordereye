from __future__ import annotations

import json
from datetime import datetime
from uuid import UUID

import numpy as np
import pytest

from bordereye import ERMapper, RasterGrid
from bordereye.ml.bev.jeli import _ers_coordinate_space
from bordereye.ml.bev.outputs import (
    write_detection_shapefiles,
    write_detections_geojson,
    write_segmentation_mask_ers,
)


def _detection():
    return {
        "cx": 102.0,
        "cy": 201.0,
        "L": 4.0,
        "W": 2.0,
        "th": np.deg2rad(30.0),
        "z": 1.2,
        "height": 1.5,
        "score": 0.91,
        "hm_score": 0.92,
        "seg_center_score": 0.81,
        "seg_obb_support": 0.73,
        "verts": np.array([[100.0, 200.0], [104.0, 200.0], [104.0, 202.0], [100.0, 202.0]]),
    }


def test_geojson_writes_one_project_point_per_vehicle(tmp_path):
    first = dict(_detection(), cx=650000.126, cy=240000.254)
    second = dict(_detection(), cx=650006.123, cy=240002.124)
    output = write_detections_geojson(
        [first, second], tmp_path / "vehicles.geojson", crs_name="EPSG:23700", name="flight-1"
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert list(payload) == ["type", "name", "crs", "bbox", "features"]
    assert payload["type"] == "FeatureCollection"
    assert payload["name"] == "flight-1"
    assert payload["crs"] == {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::23700"}}
    assert payload["bbox"] == [650000.13, 240000.25, 650006.12, 240002.12]
    features = payload["features"]
    assert len({UUID(f["properties"]["id"]) for f in features}) == 2
    for feature, center in zip(features, [[650000.13, 240000.25], [650006.12, 240002.12]], strict=True):
        assert list(feature) == ["type", "properties", "geometry"]
        assert feature["type"] == "Feature"
        assert feature["geometry"] == {"type": "Point", "coordinates": center}
        props = feature["properties"]
        assert set(props) == {"id", "timestamp", "source", "label", "extra"}
        datetime.strptime(props["timestamp"], "%Y-%m-%d %H:%M:%S")
        assert (props["source"], props["label"]) == ("LiDAR", "gepjarmu")
        extra = props["extra"]
        assert extra["pointSource"] == "detected" and extra["detected"] is True
        assert (extra["length"], extra["height"], extra["rotation_deg"], extra["score"]) == (4, 1.5, 30, 0.91)


def test_geojson_transforms_sopron_center_to_eov(tmp_path):
    det = {"cx": 16.527757012, "cy": 47.650764732}
    output = write_detections_geojson([det], tmp_path / "flight.geojson", crs_name="EPSG:4326")
    payload = json.loads(output.read_text())
    xy = payload["features"][0]["geometry"]["coordinates"]
    # Independent GDAL reference; HD72 datum operation can vary by installed grids.
    np.testing.assert_allclose(xy, [460739.66, 259378.18], rtol=0, atol=1)
    assert xy == [round(v, 2) for v in xy]
    assert payload["bbox"] == xy + xy
    assert payload["name"] == "flight"


def test_unknown_crs_and_invalid_centers_do_not_replace_output(tmp_path):
    path = tmp_path / "vehicles.geojson"
    path.write_text("existing")
    with pytest.raises(ValueError, match="source CRS"):
        write_detections_geojson([_detection()], path)
    with pytest.raises(ValueError, match="finite"):
        write_detections_geojson([dict(_detection(), cx=float("nan"))], path, crs_name="EOV")
    assert path.read_text() == "existing"


def test_shapefiles_split_obb_and_center_geometry(tmp_path):
    shapefile = __import__("shapefile")
    obb, centers = write_detection_shapefiles([_detection()], tmp_path / "vehicles.shp")

    with shapefile.Reader(str(obb)) as reader:
        assert reader.shapeType == shapefile.POLYGON
        assert len(reader) == 1
        assert reader.record(0)["OBJECT_ID"] == 1
    with shapefile.Reader(str(centers)) as reader:
        assert reader.shapeType == shapefile.POINT
        assert len(reader) == 1
        assert reader.record(0)["OBJECT_ID"] == 1
        np.testing.assert_allclose(reader.shape(0).points[0], [102.0, 201.0])


def test_ers_is_georeferenced_binary_vehicle_mask(tmp_path):
    probability = np.array([[0.1, 0.5, 0.9], [0.7, 0.49, 0.0]], np.float32)
    reference = RasterGrid.from_dense(
        np.zeros_like(probability), cell_size=0.2, origin=(650000.0, 240000.0), lazy=True
    )
    path = write_segmentation_mask_ers(
        probability, reference, tmp_path / "vehicle_mask.ers", threshold=0.5
    )
    result = ERMapper().read(path)

    assert result.bounds == reference.bounds
    np.testing.assert_array_equal(result.mean, [[0, 1, 1], [1, 0, 0]])
    assert (tmp_path / "vehicle_mask").stat().st_size == probability.size


def test_empty_geojson_is_a_valid_feature_collection(tmp_path):
    output = write_detections_geojson([], tmp_path / "empty.geojson")
    payload = json.loads(output.read_text())
    assert payload["features"] == []
    assert "bbox" not in payload
    assert payload["crs"]["properties"]["name"].endswith("::23700")


def test_ers_coordinate_space_is_not_assumed_without_crs():
    args = type("Args", (), {"ers_datum": "auto", "ers_projection": "auto"})()
    assert _ers_coordinate_space(args, None) == ("RAW", "RAW")
    assert _ers_coordinate_space(args, "EPSG:23700") == ("HD72", "EOV")
