import numpy as np

from bordereye import ALL_FEATURE_NAMES, extract_point_features


def test_extract_point_features_returns_complete_finite_geometry():
    rng = np.random.default_rng(4)
    points = rng.uniform((-2, -1, 0), (2, 1, 1.5), (1000, 3))
    result = extract_point_features(points, np.arange(1000))
    assert tuple(result) == ALL_FEATURE_NAMES
    assert 3.8 < result["L_xy"] < 4.1
    assert 1.8 < result["W_xy"] < 2.1
    assert result["point_density"] > 0
