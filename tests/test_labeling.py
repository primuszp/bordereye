"""KNN label propagation (bordereye.labeling)."""
import numpy as np
import pytest

from bordereye import SpatialIndex, interpolate_sparse_to_dense, label_original_points


def test_nearest_label_transfer():
    sparse = np.array([[0, 0, 0], [10, 0, 0]], dtype=float)
    labels = np.array([1, 2])
    dense = np.array([[0.1, 0, 0], [9.8, 0.2, 0], [5.1, 0, 0]])
    out = interpolate_sparse_to_dense(sparse, labels, dense, k=1)
    assert out.tolist() == [1, 2, 2]


def test_majority_vote():
    rng = np.random.default_rng(0)
    sparse = np.vstack([rng.normal(0, 0.1, (30, 3)), rng.normal(5, 0.1, (30, 3))])
    labels = np.r_[np.full(30, 3), np.full(30, 7)]
    dense = np.array([[0.05, 0, 0], [5.0, 5.0, 5.05]])
    out = interpolate_sparse_to_dense(sparse, labels, dense, k=20)
    assert out.tolist() == [3, 7]


def test_radius_default_label():
    sparse = np.zeros((5, 3))
    labels = np.full(5, 4)
    dense = np.array([[0.01, 0, 0], [100, 0, 0]])
    out = interpolate_sparse_to_dense(sparse, labels, dense, k=3, radius=1.0,
                                      default_label=9)
    assert out.tolist() == [4, 9]


def test_empty_sparse_and_wrapper():
    dense = np.random.rand(4, 3)
    out = interpolate_sparse_to_dense(np.empty((0, 3)), np.empty(0), dense,
                                      default_label=5)
    assert out.tolist() == [5, 5, 5, 5]
    out2 = label_original_points(dense, np.zeros((1, 3)), np.array([2]))
    assert out2.tolist() == [2, 2, 2, 2]


def test_label_interpolation_reuses_spatial_index():
    sparse = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0]], dtype=np.float32)
    labels = np.array([1, 1, 2])
    dense = np.array([[0.2, 0, 0], [3.9, 0, 0]], dtype=float)
    expected = interpolate_sparse_to_dense(sparse, labels, dense, k=2)
    actual = interpolate_sparse_to_dense(
        sparse,
        labels,
        dense,
        k=2,
        index=SpatialIndex(sparse),
    )
    np.testing.assert_array_equal(actual, expected)


def test_sparse_numeric_class_ids_use_compact_voting_memory() -> None:
    sparse = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [10.0, 0.0, 0.0]])
    labels = np.array([1, 1_000_000, 1_000_000])

    result = interpolate_sparse_to_dense(sparse, labels, [[0.05, 0.0, 0.0]], k=3)

    np.testing.assert_array_equal(result, [1_000_000])


def test_label_interpolation_rejects_fractional_labels_and_negative_radius() -> None:
    sparse = np.zeros((1, 3))
    with pytest.raises(ValueError, match="integers"):
        interpolate_sparse_to_dense(sparse, [1.5], sparse)
    with pytest.raises(ValueError, match="radius"):
        interpolate_sparse_to_dense(sparse, [1], sparse, radius=-1.0)
