import numpy as np

from bordereye import clustering, fec_cluster


def test_fec_connects_a_chain_through_symmetric_knn_graph():
    points = np.column_stack((np.arange(100) * 0.1, np.zeros(100), np.zeros(100)))
    labels = fec_cluster(points, 0.11, min_cluster_size=1, max_neighbors=2)
    assert np.unique(labels).tolist() == [1]


def test_fec_size_filters_are_applied_after_components():
    points = np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0]], float)
    assert fec_cluster(points, 0.2, min_cluster_size=2).tolist() == [1, 1, 0]
    assert fec_cluster(points, 0.2, max_cluster_size=1).tolist() == [0, 0, 1]


def test_bounded_memory_fec_path_keeps_chain_connectivity(monkeypatch):
    monkeypatch.setattr(clustering, "_MAX_SPARSE_FEC_EDGES", 1)
    points = np.column_stack((np.arange(20) * 0.1, np.zeros(20), np.zeros(20)))

    labels = fec_cluster(points, 0.11, max_neighbors=2)

    assert np.all(labels == 1)
