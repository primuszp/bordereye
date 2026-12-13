import laspy
import numpy as np
import pytest

from bordereye import merge_las


def _write(path, xyz, extra_name=None, extra_type=None, extra_values=None, crs_tag=None):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.array([0.0, 0.0, 0.0])
    if extra_name:
        header.add_extra_dim(laspy.ExtraBytesParams(name=extra_name, type=extra_type))
    if crs_tag is not None:
        header.vlrs.append(laspy.VLR("LASF_Projection", 2112, record_data=crs_tag.encode()))
    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz.T
    if extra_name:
        las[extra_name] = extra_values
    las.write(path)


def test_merge_las_streams_and_unions_extra_dimensions(tmp_path):
    a, b = tmp_path / "a.las", tmp_path / "b.las"
    _write(a, np.array([[0, 0, 0], [1, 1, 1.0]]), "score", np.float32, [0.1, 0.2])
    _write(b, np.array([[2, 2, 2.0]]), "class_id", np.uint16, [7])
    report = merge_las([a, b], tmp_path / "merged.las", chunk_size=1)
    merged = laspy.read(report.output_file)
    assert len(merged.points) == 3
    assert {"score", "class_id"} <= set(merged.point_format.dimension_names)
    assert report.total_points == 3


def test_merge_las_disambiguates_conflicting_extra_dimension_types(tmp_path):
    a, b = tmp_path / "a.las", tmp_path / "b.las"
    _write(a, np.array([[0, 0, 0.0]]), "score", np.float32, [0.5])
    _write(b, np.array([[1, 1, 1.0]]), "score", np.uint16, [5])
    report = merge_las([a, b], tmp_path / "merged.las")
    assert report.extra_dim_conflicts == {"score": 2}
    assert len([n for n in laspy.read(report.output_file).point_format.dimension_names
                if n.startswith("score")]) == 2


def test_merge_las_rejects_output_that_is_also_an_input(tmp_path):
    source = tmp_path / "source.las"
    _write(source, np.array([[0.0, 0.0, 0.0]]))

    with pytest.raises(ValueError, match="must not be one of the input"):
        merge_las([source], source, overwrite=True)

    assert len(laspy.read(source).points) == 1


def test_merge_las_rejects_different_crs_metadata(tmp_path):
    a, b = tmp_path / "a.las", tmp_path / "b.las"
    _write(a, np.array([[0.0, 0.0, 0.0]]), crs_tag="EPSG:23700")
    _write(b, np.array([[1.0, 1.0, 1.0]]), crs_tag="EPSG:4326")

    with pytest.raises(ValueError, match="Incompatible core LAS header"):
        merge_las([a, b], tmp_path / "merged.las")
