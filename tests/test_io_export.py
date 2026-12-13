from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest

from bordereye import (
    RasterGrid,
    extract_raster_candidates,
    find_raster_holes,
    read_dales_ply,
    save_candidates_dxf,
    save_candidates_geojson,
    save_holes_shapefile,
)


def test_save_candidates_geojson_creates_parent_dir(tmp_path) -> None:
    points = np.array([[0.1, 0.1, 1.0], [1.1, 0.1, 2.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
    candidates = extract_raster_candidates(raster)
    out = tmp_path / "nested" / "candidates.geojson"

    save_candidates_geojson(candidates, out, crs_name="EOV", name="survey")

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["type"] == "FeatureCollection"
    assert payload["name"] == "survey"
    assert payload["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::23700"
    feature, = payload["features"]
    assert feature["geometry"]["type"] == "Point"
    assert payload["bbox"] == feature["geometry"]["coordinates"] * 2
    props = feature["properties"]
    assert UUID(props["id"]) and props["timestamp"]
    assert (props["source"], props["label"]) == ("LiDAR", "gepjarmu")
    assert props["extra"]["method"] == "raster"
    assert props["extra"]["detected"] is True

    voxel = replace(
        candidates[0], source="voxel", obb_2d=None, dimensions=(4, 2, 1),
        world_bounds=(640000, 258000, 100, 640004, 258002, 101),
    )
    save_candidates_geojson([voxel], out, crs_name="EPSG:23700")
    assert json.loads(out.read_text())["features"][0]["geometry"]["coordinates"] == [640002, 258001]


def test_save_holes_shapefile_creates_parent_dir(tmp_path) -> None:
    points = np.array([[0.1, 0.1, 1.0], [2.1, 0.1, 1.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0, bounds=(0.0, 0.0, 3.0, 1.0))
    holes = find_raster_holes(raster)
    out = tmp_path / "nested" / "holes.shp"

    save_holes_shapefile(holes, out)

    assert out.exists()


def test_save_candidates_dxf_creates_parent_dir(tmp_path) -> None:
    points = np.array([[0.1, 0.1, 1.0], [1.1, 0.1, 2.0]], dtype=float)
    raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
    candidates = extract_raster_candidates(raster)
    out = tmp_path / "nested" / "candidates.dxf"

    save_candidates_dxf(candidates, out)

    assert out.exists()
    assert "SECTION" in out.read_text(encoding="ascii")

    with pytest.raises(ValueError, match="layer_name"):
        save_candidates_dxf(candidates, tmp_path / "bad.dxf", layer_name="bad\nlayer")


def _write_dales_ply(path: Path, *, file_format: str = "binary_little_endian", with_face: bool = False) -> None:
    lines = [
        "ply",
        f"format {file_format} 1.0",
        "element vertex 1",
        "property float x",
        "property float y",
        "property float z",
        "property int intensity",
        "property int sem_class",
        "property int ins_class",
    ]
    if with_face:
        lines.extend(("element face 0", "property list uchar int vertex_indices"))
    lines.append("end_header")
    with path.open("wb") as stream:
        stream.write(("\n".join(lines) + "\n").encode("ascii"))
        np.array(
            [(1.0, 2.0, 3.0, 4, 5, 6)],
            dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("intensity", "<i4"), ("sem", "<i4"), ("ins", "<i4")],
        ).tofile(stream)


def test_dales_ply_ignores_properties_of_later_elements(tmp_path) -> None:
    path = tmp_path / "faces.ply"
    _write_dales_ply(path, with_face=True)

    points = read_dales_ply(path)

    assert len(points) == 1
    assert tuple(points[["x", "y", "z"]][0]) == (1.0, 2.0, 3.0)


def test_dales_ply_rejects_ascii_before_reading_binary_payload(tmp_path) -> None:
    path = tmp_path / "ascii.ply"
    _write_dales_ply(path, file_format="ascii")

    with pytest.raises(ValueError, match="binary_little_endian"):
        read_dales_ply(path)
