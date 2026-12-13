"""KNN-based label propagation between point clouds.

Typical use: a model (or any per-point process) produces labels on a
downsampled cloud, and those labels must be transferred to every original
point. Each dense point inherits the majority-vote label of its k nearest
labelled neighbours.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

# One bincount temporary is int64, so cap how many (row, class) counter slots
# a single block materialises. 8M slots = 64 MB.
_MAX_VOTE_COUNTER_SLOTS = 8_000_000


def _majority_vote_rows(
    neighbour_labels: np.ndarray,
    n_classes: int,
    *,
    tally_classes: int | None = None,
) -> np.ndarray:
    """Row-wise majority vote over an (N, k) label matrix.

    Counting with a single flattened ``bincount`` is ~20x faster than
    ``np.add.at`` on a 2-D index pair, which walks the index arrays element by
    element. Rows are processed in blocks so peak memory stays bounded.

    Args:
        neighbour_labels: (N, k) compact class indices in ``[0, tally_classes)``.
        n_classes: number of real classes considered by the argmax.
        tally_classes: width of the counting table; larger than *n_classes* when
            a trailing sentinel class absorbs votes that must not win.
    """
    n = len(neighbour_labels)
    width = n_classes if tally_classes is None else tally_classes
    winners = np.empty(n, dtype=np.int64)
    if n == 0:
        return winners
    block = max(1, _MAX_VOTE_COUNTER_SLOTS // width)
    offsets = np.arange(block, dtype=np.int64)[:, None] * width
    for start in range(0, n, block):
        rows = neighbour_labels[start:start + block]
        flat = (offsets[:len(rows)] + rows).ravel()
        counts = np.bincount(flat, minlength=len(rows) * width).reshape(len(rows), width)
        winners[start:start + len(rows)] = counts[:, :n_classes].argmax(axis=1)
    return winners


def interpolate_sparse_to_dense(
    sparse_xyz: np.ndarray,
    sparse_labels: np.ndarray,
    dense_xyz: np.ndarray,
    *,
    k: int = 20,
    radius: float | None = None,
    default_label: int = 0,
    index=None,
) -> np.ndarray:
    """Propagate per-point labels from a sparse to a dense point cloud.

    For each dense point, queries its k nearest sparse neighbours and assigns
    the majority-vote label among them. If *radius* is set, only neighbours
    within that distance vote; dense points with no neighbour within radius
    receive *default_label*.

    Args:
        sparse_xyz:    (M, 3) points with known labels.
        sparse_labels: (M,)   integer class labels for each sparse point.
        dense_xyz:     (N, 3) target points (typically N >> M).
        k:             number of nearest neighbours for voting.
        radius:        maximum search radius in world units (None = unlimited).
        default_label: label assigned when no neighbour is within *radius*.
        index:          optional reusable SpatialIndex built from sparse_xyz.

    Returns:
        (N,) integer array of propagated labels.
    """
    sparse_source = sparse_xyz
    sparse_xyz = np.asarray(sparse_xyz, dtype=np.float64)
    raw_labels = np.asarray(sparse_labels)
    sparse_labels = np.asarray(sparse_labels, dtype=np.int64)
    dense_xyz = np.asarray(dense_xyz, dtype=np.float64)
    if sparse_xyz.ndim != 2 or sparse_xyz.shape[1] < 3:
        raise ValueError("sparse_xyz must be an Nx3+ array")
    if dense_xyz.ndim != 2 or dense_xyz.shape[1] < 3:
        raise ValueError("dense_xyz must be an Nx3+ array")
    if not np.isfinite(sparse_xyz[:, :3]).all() or not np.isfinite(dense_xyz[:, :3]).all():
        raise ValueError("point coordinates must be finite")
    if sparse_labels.shape != (len(sparse_xyz),):
        raise ValueError("sparse_labels must have one label per sparse point")
    if not np.array_equal(raw_labels, sparse_labels):
        raise ValueError("sparse_labels must contain integers")
    if k <= 0:
        raise ValueError("k must be > 0")
    if radius is not None and radius < 0:
        raise ValueError("radius must be >= 0 or None")

    if len(sparse_xyz) == 0:
        return np.full(len(dense_xyz), default_label, dtype=np.int64)
    if len(dense_xyz) == 0:
        return np.empty(0, dtype=np.int64)
    if sparse_labels.min() < 0:
        raise ValueError("labels must be non-negative integers")

    k_eff = min(k, len(sparse_xyz))
    if index is None:
        dists, idxs = cKDTree(sparse_xyz).query(dense_xyz, k=k_eff, workers=-1)
    else:
        if not index.indexes(sparse_source):
            raise ValueError("index must have been built from sparse_xyz")
        dists, idxs = index.knn(dense_xyz, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    # Compact arbitrary non-negative IDs before voting. Memory now scales with
    # the number of present classes, not the largest numeric label value.
    classes, compact_labels = np.unique(sparse_labels, return_inverse=True)
    n_classes = len(classes)
    neighbour_labels = compact_labels[idxs]                       # (N, k)

    if radius is None:
        winners = _majority_vote_rows(neighbour_labels, n_classes)
        return classes[winners]

    # Radius-capped vote: out-of-range neighbours vote for a sentinel class
    # that is excluded from the argmax; rows with no in-range neighbour get
    # default_label.
    in_range = dists <= radius
    out = np.full(len(dense_xyz), default_label, dtype=np.int64)
    has_neighbour = in_range.any(axis=1)
    if has_neighbour.any():
        votes = np.where(in_range[has_neighbour],
                         neighbour_labels[has_neighbour], n_classes)  # sentinel
        winners = _majority_vote_rows(votes, n_classes, tally_classes=n_classes + 1)
        out[has_neighbour] = classes[winners]
    return out


def label_original_points(
    block_orig_xyz: np.ndarray,
    block_sparse_xyz: np.ndarray,
    block_sparse_labels: np.ndarray,
    *,
    k: int = 20,
    radius: float | None = None,
    index=None,
) -> np.ndarray:
    """Convenience wrapper: label all original points of a block.

    Args:
        block_orig_xyz:      (N, 3) all original (unsampled) block points.
        block_sparse_xyz:    (M, 3) downsampled points with predictions.
        block_sparse_labels: (M,)   predicted labels on the downsampled points.
        k:                   KNN neighbours for voting.
        radius:              optional search radius cap.
        index:               optional reusable index for block_sparse_xyz.

    Returns:
        (N,) integer label array for the original block points.
    """
    return interpolate_sparse_to_dense(
        sparse_xyz=block_sparse_xyz,
        sparse_labels=block_sparse_labels,
        dense_xyz=block_orig_xyz,
        k=k,
        radius=radius,
        index=index,
    )
