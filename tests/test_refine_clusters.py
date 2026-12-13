"""refine_cluster_labels: shape-guided splitting of chained clusters."""
import numpy as np
import pytest

from bordereye import refine_cluster_labels


def _bar(cx, cy, length, width, angle_deg, n, rng):
    local = rng.uniform([-length / 2, -width / 2], [length / 2, width / 2], (n, 2))
    a = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return local @ rot.T + [cx, cy]


def test_l_shaped_merged_cluster_is_split():
    rng = np.random.default_rng(0)
    # Two touching cars in an L arrangement -> hull fills the OBB loosely
    a = _bar(0.0, 0.0, 4.5, 1.9, 0.0, 400, rng)
    b = _bar(3.2, 2.6, 4.5, 1.9, 90.0, 400, rng)
    pts = np.vstack((a, b))
    labels = np.ones(len(pts), dtype=np.int32)

    refined = refine_cluster_labels(pts, labels)
    assert refined.max() == 2
    # each original bar should be (almost) pure in one refined label
    for part in (slice(0, 400), slice(400, 800)):
        _, counts = np.unique(refined[part], return_counts=True)
        assert counts.max() / counts.sum() > 0.95


def test_compact_cluster_untouched():
    rng = np.random.default_rng(1)
    pts = _bar(5.0, 5.0, 4.5, 1.9, 30.0, 500, rng)
    labels = np.full(len(pts), 3, dtype=np.int32)
    refined = refine_cluster_labels(pts, labels)
    assert (refined == refined[0]).all() and refined[0] > 0


def test_side_by_side_split_via_width_gate():
    rng = np.random.default_rng(2)
    # Two parallel cars with a small gap form a wide, still rectangular blob
    a = _bar(0.0, 0.0, 4.5, 1.9, 0.0, 400, rng)
    b = _bar(0.0, 2.4, 4.5, 1.9, 0.0, 400, rng)
    pts = np.vstack((a, b))
    labels = np.ones(len(pts), dtype=np.int32)

    # rectangularity alone keeps it merged...
    assert refine_cluster_labels(pts, labels).max() == 1
    # ...the physical width gate triggers the split
    refined = refine_cluster_labels(pts, labels, max_width=3.2)
    assert refined.max() == 2


def test_noise_and_ids_preserved():
    rng = np.random.default_rng(3)
    pts = np.vstack((_bar(0, 0, 4, 2, 0, 300, rng), rng.uniform(20, 21, (10, 2))))
    labels = np.r_[np.ones(300, dtype=np.int32), np.zeros(10, dtype=np.int32)]
    refined = refine_cluster_labels(pts, labels)
    assert (refined[300:] == 0).all()
    assert set(np.unique(refined[:300])) == {1}


def test_sparse_large_instance_ids_do_not_drive_memory_use():
    rng = np.random.default_rng(4)
    pts = np.vstack((_bar(0, 0, 4, 2, 0, 100, rng), _bar(10, 0, 4, 2, 0, 100, rng)))
    labels = np.repeat(np.array([7, 1_000_000_000], dtype=np.int64), 100)

    refined = refine_cluster_labels(pts, labels)

    assert set(refined) == {1, 2}


@pytest.mark.parametrize("labels", [np.array([1.5, 1.5]), np.array([-1, 1])])
def test_refinement_rejects_invalid_labels(labels):
    with pytest.raises(ValueError, match="non-negative integers"):
        refine_cluster_labels(np.array([[0.0, 0.0], [1.0, 1.0]]), labels)
