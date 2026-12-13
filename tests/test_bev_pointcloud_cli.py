from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bordereye.ml.bev.pointcloud import classify_ground, main, parse_args


def _args(**overrides):
    values = dict(
        ground_classes="2",
        ground_method="auto",
        minimum_ground_points=3,
        ground_cell=1.0,
        ground_max_window=20.0,
        ground_slope=0.15,
        ground_initial_distance=0.15,
        ground_max_distance=2.5,
        ground_threshold=0.25,
        below_tolerance=0.10,
        chunk_size=100,
        terrain_tile_size=250.0,
        csf_exe="",
        csf_cloth_resolution=0.5,
        csf_slope_smooth=False,
        csf_rigidness=None,
    )
    values.update(overrides)
    return Namespace(**values)


def test_cli_requires_explicit_weights():
    args = parse_args(["--input", "cloud.laz", "--weights", "model.pt"])
    assert Path(args.weights) == Path("model.pt")
    assert args.ground_method == "auto"
    assert args.save_splits is False
    assert args.output_json == "auto"


def test_auto_prefers_usable_las_ground_class():
    xyz = np.zeros((6, 3), np.float64)
    classification = np.array([2, 2, 2, 1, 1, 1], np.int32)
    mask, method = classify_ground(Path("cloud.las"), xyz, classification, _args())
    assert method == "las-class"
    assert mask.tolist() == [True, True, True, False, False, False]


def test_auto_falls_back_to_pmf_without_ground_classes():
    xyz = np.zeros((6, 3), np.float64)
    expected = np.array([True, True, True, False, False, False])
    with patch("bordereye.ml.bev.pointcloud.ground_mask", return_value=expected) as classify:
        mask, method = classify_ground(Path("cloud.las"), xyz, np.zeros(6, np.int32), _args())
    assert method == "pmf"
    assert np.array_equal(mask, expected)
    classify.assert_called_once()


def test_csf_requires_executable():
    xyz = np.zeros((6, 3), np.float64)
    with np.testing.assert_raises_regex(ValueError, "requires --csf-exe"):
        classify_ground(Path("cloud.las"), xyz, np.zeros(6, np.int32), _args(ground_method="csf"))


def test_input_cannot_be_used_as_split_output(tmp_path):
    source = tmp_path / "cloud.las"
    source.touch()
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    fake_las = Namespace(
        x=np.arange(6.0),
        y=np.zeros(6),
        z=np.zeros(6),
        classification=np.array([2, 2, 2, 1, 1, 1]),
    )
    with (
        patch("bordereye.ml.bev.pointcloud.read_las_data", return_value=fake_las),
        np.testing.assert_raises_regex(ValueError, "must not overwrite --input"),
    ):
        main(
            [
                "--input",
                str(source),
                "--weights",
                str(checkpoint),
                "--output-dir",
                str(tmp_path / "out"),
                "--ground-output",
                str(source),
                "--minimum-ground-points",
                "3",
            ]
        )
