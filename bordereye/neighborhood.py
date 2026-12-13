"""Neighbourhood-based denoising, normals and local geometry features."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spatial import SpatialIndex


@dataclass(frozen=True)
class LocalGeometry:
    """Per-point PCA descriptors from a fixed KNN neighbourhood.

    ``eigenvalues`` columns are ordered λ1 >= λ2 >= λ3. Normals are the
    eigenvectors of λ3 and are oriented toward positive Z.
    """

    normals: np.ndarray
    eigenvalues: np.ndarray
    linearity: np.ndarray
    planarity: np.ndarray
    scattering: np.ndarray
    curvature: np.ndarray
    verticality: np.ndarray


def _validate_cloud(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    source = np.asarray(points)
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] < 3:
        raise ValueError("points must be an Nx3+ array")
    if not np.isfinite(xyz[:, :3]).all():
        raise ValueError("point coordinates must be finite")
    return source, xyz[:, :3]


def _resolve_index(source: np.ndarray, index: SpatialIndex | None) -> SpatialIndex:
    if index is None:
        return SpatialIndex(source)
    if not index.indexes(source):
        raise ValueError("index must have been built from points")
    return index


def radius_outlier_mask(
    points: np.ndarray,
    radius: float,
    min_neighbors: int = 3,
    *,
    index: SpatialIndex | None = None,
) -> np.ndarray:
    """Keep points having at least *min_neighbors* other points in a radius."""
    source, xyz = _validate_cloud(points)
    if radius <= 0:
        raise ValueError("radius must be > 0")
    if min_neighbors < 0:
        raise ValueError("min_neighbors must be >= 0")
    if len(xyz) == 0:
        return np.empty(0, dtype=bool)
    spatial = _resolve_index(source, index)
    # A point finds itself, so subtract exactly one from every query count.
    neighbour_count = spatial.radius_counts(xyz, radius) - 1
    return neighbour_count >= min_neighbors


def filter_radius_outliers(
    points: np.ndarray,
    radius: float,
    min_neighbors: int = 3,
    *,
    index: SpatialIndex | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(filtered_points, keep_mask)`` using radius density."""
    cloud = np.asarray(points)
    mask = radius_outlier_mask(cloud, radius, min_neighbors, index=index)
    return cloud[mask], mask


def statistical_outlier_mask(
    points: np.ndarray,
    neighbors: int = 20,
    std_ratio: float = 2.0,
    *,
    index: SpatialIndex | None = None,
    batch_size: int = 100_000,
) -> np.ndarray:
    """PCL-style filter based on each point's mean KNN distance.

    A point is retained when its mean distance is no larger than the global
    mean plus ``std_ratio`` standard deviations.
    """
    source, xyz = _validate_cloud(points)
    if neighbors <= 0:
        raise ValueError("neighbors must be > 0")
    if std_ratio < 0:
        raise ValueError("std_ratio must be >= 0")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if len(xyz) <= 1:
        return np.zeros(len(xyz), dtype=bool)

    spatial = _resolve_index(source, index)
    k = min(neighbors + 1, len(xyz))  # includes the query point itself
    mean_distance = np.empty(len(xyz), dtype=np.float64)
    for start in range(0, len(xyz), batch_size):
        stop = min(start + batch_size, len(xyz))
        distances, _ = spatial.knn(xyz[start:stop], k=k)
        mean_distance[start:stop] = distances[:, 1:].mean(axis=1)
    threshold = mean_distance.mean() + std_ratio * mean_distance.std()
    return mean_distance <= threshold


def filter_statistical_outliers(
    points: np.ndarray,
    neighbors: int = 20,
    std_ratio: float = 2.0,
    *,
    index: SpatialIndex | None = None,
    batch_size: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(filtered_points, keep_mask)`` using KNN distance statistics."""
    cloud = np.asarray(points)
    mask = statistical_outlier_mask(
        cloud,
        neighbors,
        std_ratio,
        index=index,
        batch_size=batch_size,
    )
    return cloud[mask], mask


def denoise(
    points: np.ndarray,
    *,
    radius: float | None = None,
    min_neighbors: int = 3,
    statistical_neighbors: int | None = None,
    std_ratio: float = 2.0,
    index: SpatialIndex | None = None,
    batch_size: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Run optional radius then statistical filtering in one compact pipeline."""
    cloud = np.asarray(points)
    _validate_cloud(cloud)
    keep = np.ones(len(cloud), dtype=bool)
    if radius is not None:
        keep &= radius_outlier_mask(
            cloud,
            radius,
            min_neighbors,
            index=index,
        )
    if statistical_neighbors is not None and np.any(keep):
        all_retained = bool(np.all(keep))
        retained = cloud if all_retained else cloud[keep]
        retained_index = index if all_retained else None
        statistical_keep = statistical_outlier_mask(
            retained,
            statistical_neighbors,
            std_ratio,
            index=retained_index,
            batch_size=batch_size,
        )
        keep[np.flatnonzero(keep)] = statistical_keep
    return cloud[keep], keep


def _local_eigendecomposition(
    points: np.ndarray,
    neighbors: int,
    index: SpatialIndex | None,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    source, xyz = _validate_cloud(points)
    if len(xyz) < 3:
        raise ValueError("at least three points are required for normal estimation")
    if neighbors < 3:
        raise ValueError("neighbors must be >= 3")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    spatial = _resolve_index(source, index)
    k = min(neighbors, len(xyz))
    normals = np.empty((len(xyz), 3), dtype=np.float64)
    eigenvalues = np.empty((len(xyz), 3), dtype=np.float64)

    for start in range(0, len(xyz), batch_size):
        stop = min(start + batch_size, len(xyz))
        _, neighbour_indices = spatial.knn(xyz[start:stop], k=k)
        neighbourhoods = xyz[neighbour_indices]
        neighbourhoods -= neighbourhoods.mean(axis=1, keepdims=True)
        covariance = np.einsum(
            "nki,nkj->nij",
            neighbourhoods,
            neighbourhoods,
            optimize=True,
        ) / max(k - 1, 1)
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, 0.0)
        batch_normals = vectors[:, :, 0]
        batch_normals[batch_normals[:, 2] < 0] *= -1.0
        normals[start:stop] = batch_normals
        eigenvalues[start:stop] = values[:, ::-1]
    return normals, eigenvalues


def estimate_normals(
    points: np.ndarray,
    neighbors: int = 20,
    *,
    index: SpatialIndex | None = None,
    batch_size: int = 100_000,
) -> np.ndarray:
    """Estimate upward-oriented PCA normals for every point."""
    normals, _ = _local_eigendecomposition(points, neighbors, index, batch_size)
    return normals


def local_geometry(
    points: np.ndarray,
    neighbors: int = 20,
    *,
    index: SpatialIndex | None = None,
    batch_size: int = 100_000,
) -> LocalGeometry:
    """Compute normals and standard local eigenvalue shape descriptors."""
    normals, eigenvalues = _local_eigendecomposition(points, neighbors, index, batch_size)
    first, second, third = eigenvalues.T
    total = eigenvalues.sum(axis=1)
    eps = np.finfo(np.float64).eps

    linearity = np.divide(first - second, first, out=np.zeros_like(first), where=first > eps)
    planarity = np.divide(second - third, first, out=np.zeros_like(first), where=first > eps)
    scattering = np.divide(third, first, out=np.zeros_like(first), where=first > eps)
    curvature = np.divide(third, total, out=np.zeros_like(first), where=total > eps)
    verticality = 1.0 - np.abs(normals[:, 2])
    return LocalGeometry(
        normals=normals,
        eigenvalues=eigenvalues,
        linearity=linearity,
        planarity=planarity,
        scattering=scattering,
        curvature=curvature,
        verticality=verticality,
    )
