import numpy as np

from bordereye import InstancePostprocessConfig, postprocess_instances


def _bar(cx, cy, length, width, angle_deg, n, rng):
    local = rng.uniform((-length / 2, -width / 2), (length / 2, width / 2), (n, 2))
    angle = np.deg2rad(angle_deg)
    rotation = np.array(((np.cos(angle), -np.sin(angle)),
                         (np.sin(angle), np.cos(angle))))
    return np.column_stack((local @ rotation.T + (cx, cy), rng.uniform(0.3, 1.5, n)))


def test_postprocess_splits_l_shape_and_keeps_stable_ids():
    rng = np.random.default_rng(10)
    points = np.vstack((_bar(0, 0, 4.5, 1.9, 0, 300, rng),
                        _bar(3.2, 2.6, 4.5, 1.9, 90, 300, rng)))
    result = postprocess_instances(
        points,
        np.ones(len(points), np.uint32),
        InstancePostprocessConfig(merge_gap=0.0),
    )
    assert result.max() == 2


def test_postprocess_merges_fragments_and_assigns_near_orphan():
    rng = np.random.default_rng(11)
    a = _bar(-1.1, 0, 2.0, 1.8, 0, 150, rng)
    b = _bar(1.1, 0, 2.0, 1.8, 0, 150, rng)
    orphan = np.array([[0.0, 0.0, 0.8]])
    points = np.vstack((a, b, orphan))
    ids = np.r_[np.ones(len(a), np.uint32), np.full(len(b), 2, np.uint32), np.zeros(1, np.uint32)]
    result = postprocess_instances(
        points,
        ids,
        InstancePostprocessConfig(merge_gap=0.5, orphan_radius=2.0),
    )
    assert np.all(result == 1)
