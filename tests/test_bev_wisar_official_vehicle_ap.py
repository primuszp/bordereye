import numpy as np
import pytest

from bordereye.ml.bev.core.metrics import wisar_official_vehicle_ap as official_ap


def test_perfect_predictions_have_unit_ap():
    gt = {"000001": np.asarray([[1.0, 2.0], [5.0, 8.0]])}
    pred = [
        ("000001", 0.9, 1.0, 2.0),
        ("000001", 0.8, 5.0, 8.0),
    ]
    result = official_ap(gt, pred, 0.19)
    assert result["tp"] == 2
    assert result["fp"] == 0
    assert result["ap"] == pytest.approx(1.0)


def test_duplicate_prediction_is_false_positive():
    gt = {"000001": np.asarray([[1.0, 2.0]])}
    pred = [
        ("000001", 0.9, 1.0, 2.0),
        ("000001", 0.8, 1.0, 2.0),
    ]
    result = official_ap(gt, pred, 0.19)
    assert result["tp"] == 1
    assert result["fp"] == 1
