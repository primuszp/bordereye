import numpy as np

from bordereye import (
    FecInstanceConfig,
    InstanceBBoxLimits,
    reindex_instance_id_by_centroid,
    segment_instances_fec,
)


def test_centroid_reindex_is_stable_and_vectorized():
    points = np.array([[10, 0, 0], [10, 1, 0], [0, 0, 0], [0, 1, 0]], float)
    ids = np.array([4, 4, 9, 9], dtype=np.uint32)
    assert reindex_instance_id_by_centroid(points, ids).tolist() == [2, 2, 1, 1]


def test_fec_instance_segmentation_uses_xy_and_bbox_filter():
    a = np.array([[0, 0, 0], [0.1, 0, 0.5], [0, 0.1, 1.0]], float)
    b = a + np.array([5, 5, 0])
    ids, stats = segment_instances_fec(
        np.vstack([a, b]),
        FecInstanceConfig(
            radius=0.3,
            min_cluster_points=3,
            bbox_limits=InstanceBBoxLimits(0.01, 1, 0.01, 1, 0.5, 2),
        ),
    )
    assert ids.tolist() == [1, 1, 1, 2, 2, 2]
    assert stats.n_instances_after_filter == 2
