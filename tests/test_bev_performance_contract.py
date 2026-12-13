from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy.ndimage as ndi
import torch

from bordereye import RasterGrid
from bordereye.ml.bev.core.inference import match_detections_one_to_one, run_sliding_window
from bordereye.ml.bev.core.nn_contract import box_corners
from bordereye.ml.bev.data.bev_channels import (
    _cell_percentiles,
    surface_hillshade,
    surface_hillshade_multi,
)
from bordereye.ml.bev.evaluation import evaluate_dets
from bordereye.ml.bev.jeli import _bn_adapt, _read_xyz_files


def test_threshold_match_cache_is_equivalent_to_recomputing():
    gt = [box_corners(0.0, 0.0, 4.0, 2.0, 0.0),
          box_corners(10.0, 0.0, 4.0, 2.0, 0.0)]
    detections = [
        {"score": 0.9, "verts": box_corners(0.0, 0.0, 4.0, 2.0, 0.0)},
        {"score": 0.7, "verts": box_corners(10.0, 0.0, 4.0, 2.0, 0.0)},
        {"score": 0.2, "verts": box_corners(20.0, 0.0, 4.0, 2.0, 0.0)},
    ]
    _, matched_det, matched_ignore = match_detections_one_to_one(
        detections, gt, [], 0.3)
    cache = (matched_det, matched_ignore)

    for threshold in (0.1, 0.5, 0.8, 0.95):
        fresh = evaluate_dets(detections, gt, [], threshold, 0.3)
        cached = evaluate_dets(
            detections, gt, [], threshold, 0.3, precomputed_matches=cache)
        assert fresh[0] == cached[0]
        assert np.array_equal(fresh[2], cached[2])
        assert np.array_equal(fresh[3], cached[3])


class _Points:
    def __init__(self, values):
        array = np.asarray(values, np.float64)
        self.x, self.y, self.z = array.T

    def __len__(self):
        return len(self.x)


class _Reader:
    def __init__(self, chunks):
        self.chunks = chunks
        self.header = SimpleNamespace(point_count=sum(len(chunk) for chunk in chunks))

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def chunk_iterator(self, _chunk_size):
        return iter(self.chunks)


def test_jeli_reader_preallocates_and_preserves_file_boundaries():
    paths = (Path("ground.las"), Path("off-ground.las"))
    chunks = {
        str(paths[0]): [_Points([[1, 2, 3], [4, 5, 6]]), _Points([[7, 8, 9]])],
        str(paths[1]): [_Points([[10, 11, 12], [13, 14, 15]])],
    }

    with patch("bordereye.ml.bev.jeli.laspy.open",
               side_effect=lambda path: _Reader(chunks[path])):
        xyz, counts = _read_xyz_files(paths, chunk=2)

    assert counts == (3, 2)
    assert xyz.shape == (5, 3)
    assert np.array_equal(xyz[2], [7, 8, 9])
    assert np.array_equal(xyz[3], [10, 11, 12])


def test_bn_adaptation_skips_groupnorm_and_restores_model_state():
    no_bn = torch.nn.Sequential(torch.nn.GroupNorm(1, 1), torch.nn.Identity())
    no_bn.eval()
    assert _bn_adapt(no_bn, torch.zeros(1, 8, 8), 8, 3, torch.device("cpu")) == 0

    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, 1),
        torch.nn.BatchNorm2d(2, momentum=0.25),
    )
    model.eval()
    model[0].weight.requires_grad_(False)
    states = [parameter.requires_grad for parameter in model.parameters()]

    assert _bn_adapt(model, torch.zeros(1, 8, 8), 8, 2, torch.device("cpu")) == 2
    assert not model.training
    assert not model[1].training
    assert model[1].momentum == 0.25
    assert [parameter.requires_grad for parameter in model.parameters()] == states


class _CountingBevModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        batch, _channels, height, width = x.shape
        out_shape = (batch, 1, height // 2, width // 2)
        hm = torch.full(out_shape, -20.0, device=x.device)
        hm[:, :, height // 4, width // 4] = 10.0
        seg = torch.zeros(out_shape, device=x.device)
        reg = torch.zeros((batch, 8, height // 2, width // 2), device=x.device)
        reg[:, 2] = np.log(4.6)
        reg[:, 3] = np.log(1.8)
        reg[:, 5] = 1.0
        reg[:, 6] = 1.0
        reg[:, 7] = 1.5
        return hm, reg, seg


def test_sliding_window_batching_preserves_results_and_reduces_model_calls():
    channels = np.zeros((3, 28, 28), np.float32)
    single = _CountingBevModel()
    batched = _CountingBevModel()

    single_result = run_sliding_window(
        single, channels, torch.device("cpu"), cell=0.2, win=16, overlap=4, batch_size=1
    )
    batched_result = run_sliding_window(
        batched,
        channels,
        torch.device("cpu"),
        cell=0.2,
        win=16,
        overlap=4,
        batch_size=3,
        origin=(100.0, 200.0),
    )

    assert single.calls == 4
    assert batched.calls == 2
    assert len(single_result[0]) == len(batched_result[0])
    np.testing.assert_allclose(single_result[1], batched_result[1])
    np.testing.assert_allclose(single_result[2], batched_result[2])
    for expected, actual in zip(single_result[0], batched_result[0], strict=True):
        for key in ("L", "W", "th", "score", "z", "height"):
            assert actual[key] == expected[key]
        assert actual["cx"] == expected["cx"] + 100.0
        assert actual["cy"] == expected["cy"] + 200.0
        np.testing.assert_allclose(actual["verts"], expected["verts"] + (100.0, 200.0))


def test_batched_cell_percentiles_match_numpy_reference():
    rng = np.random.default_rng(23)
    xyz = rng.uniform(0.0, 8.0, size=(2_000, 3))
    values = rng.normal(size=len(xyz))
    raster = RasterGrid.from_point_cloud(xyz, 0.5, bounds=(0.0, 0.0, 8.0, 8.0))

    actual = _cell_percentiles(xyz, values, raster, (5.0, 50.0, 95.0))
    rows, cols = raster.row_col(xyz)
    for q, result in actual.items():
        expected = np.zeros(raster.shape, np.float32)
        for row, col in set(zip(rows.tolist(), cols.tolist(), strict=True)):
            expected[row, col] = np.percentile(values[(rows == row) & (cols == col)], q)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


def test_multi_hillshade_reuses_one_smoothed_gradient():
    rng = np.random.default_rng(41)
    surface = rng.normal(size=(64, 48)).astype(np.float32)
    expected = np.std(
        np.stack([surface_hillshade(surface, az) for az in range(0, 360, 45)]), axis=0
    ).astype(np.float32)

    with patch(
        "bordereye.ml.bev.data.bev_channels.ndi.gaussian_filter",
        wraps=ndi.gaussian_filter,
    ) as gaussian_filter:
        actual = surface_hillshade_multi(surface)

    assert gaussian_filter.call_count == 1
    np.testing.assert_array_equal(actual, expected)
