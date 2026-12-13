from __future__ import annotations

import numpy as np

from bordereye import DbscanConfig, InstanceBBoxLimits, segment_instances_dbscan


def test_segment_instances_dbscan() -> None:
    cluster_a = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.5], [0.0, 0.1, 1.0]])
    cluster_b = np.array([[5.0, 5.0, 0.0], [5.1, 5.0, 0.5], [5.0, 5.1, 1.0]])
    points = np.vstack((cluster_a, cluster_b))
    labels, stats = segment_instances_dbscan(
        points,
        DbscanConfig(
            eps=0.3,
            min_samples=1,
            min_cluster_points=3,
            cluster_space="xy",
            bbox_limits=InstanceBBoxLimits(
                min_length=0.01,
                max_length=1.0,
                min_width=0.01,
                max_width=1.0,
                min_height=0.5,
                max_height=2.0,
            ),
        ),
    )

    assert stats.n_instances_after_filter == 2
    assert set(labels.tolist()) == {1, 2}
