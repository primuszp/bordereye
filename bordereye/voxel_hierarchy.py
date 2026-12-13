"""Multi-resolution sparse voxel hierarchy for very large point clouds."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ._aggregation import SparseAggregation, _coords_from_linear, linearize_coords
from .voxel import VoxelGrid


def _parent_grid(child: VoxelGrid) -> VoxelGrid:
    """Aggregate eight child voxels into each parent without returning to points."""
    child_agg = child.aggregation
    parent_shape = tuple((size + 1) // 2 for size in child.grid_shape)
    parent_coords = child_agg.coords.astype(np.int64, copy=False) // 2
    parent_ids = linearize_coords(parent_coords, parent_shape)
    order = np.argsort(parent_ids)
    sorted_ids = parent_ids[order]
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    ids = sorted_ids[starts]
    counts = np.add.reduceat(child_agg.count[order], starts)
    weighted = child_agg.mean[order] * child_agg.count[order]
    aggregation = SparseAggregation(
        coords=_coords_from_linear(ids, parent_shape),
        count=counts,
        minimum=np.minimum.reduceat(child_agg.minimum[order], starts),
        maximum=np.maximum.reduceat(child_agg.maximum[order], starts),
        mean=np.add.reduceat(weighted, starts) / counts,
        linear_index=ids,
    )
    return VoxelGrid(
        voxel_size=child.voxel_size * 2.0,
        origin=child.origin,
        shape=(parent_shape[2], parent_shape[1], parent_shape[0]),
        aggregation=aggregation,
    )


class VoxelHierarchy:
    """Sparse voxel statistics at power-of-two resolutions.

    Level zero is the requested base grid. Every next level combines up to
    eight children and preserves exact count/min/max/weighted-mean statistics.
    The hierarchy therefore scales with occupied voxels rather than the full
    3-D bounding volume.
    """

    def __init__(self, base: VoxelGrid, levels: int = 0) -> None:
        if levels < 0:
            raise ValueError("levels must be >= 0")
        self._levels = [base]
        requested = levels or self._automatic_level_count(base)
        for _ in range(1, requested):
            if self._levels[-1].grid_shape == (1, 1, 1):
                break
            self._levels.append(_parent_grid(self._levels[-1]))

    @staticmethod
    def _automatic_level_count(base: VoxelGrid) -> int:
        return int(np.ceil(np.log2(max(base.grid_shape)))) + 1

    @classmethod
    def from_points(
        cls,
        points: np.ndarray | str | Path,
        voxel_size: float = 0.25,
        *,
        levels: int = 0,
        chunk_size: int = 2_000_000,
    ) -> VoxelHierarchy:
        """Build from an array or directly from a streaming LAS/LAZ source."""
        if isinstance(points, (str, Path)):
            base = VoxelGrid.from_las(points, voxel_size, chunk_size=chunk_size)
        else:
            base = VoxelGrid.from_point_cloud(points, voxel_size)
        return cls(base, levels)

    def __len__(self) -> int:
        return len(self._levels)

    def __getitem__(self, level: int) -> VoxelGrid:
        return self._levels[level]

    @property
    def levels(self) -> tuple[VoxelGrid, ...]:
        return tuple(self._levels)

    @property
    def finest(self) -> VoxelGrid:
        return self._levels[0]

    @property
    def coarsest(self) -> VoxelGrid:
        return self._levels[-1]

    def level_for_size(self, target_size: float) -> int:
        """Finest level whose largest voxel edge is at least ``target_size``."""
        if target_size <= 0:
            raise ValueError("target_size must be > 0")
        sizes = np.array([grid.voxel_size.max() for grid in self._levels])
        matches = np.flatnonzero(sizes >= target_size)
        return int(matches[0]) if len(matches) else len(self._levels) - 1

    def query_box(
        self,
        lower: tuple[float, float, float] | np.ndarray,
        upper: tuple[float, float, float] | np.ndarray,
        *,
        level: int = 0,
        stat: str = "mean",
    ) -> np.ndarray:
        """Return ``[x, y, z, value, count]`` rows for voxels touching a box."""
        grid = self._levels[level]
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,) or np.any(lo > hi):
            raise ValueError("lower and upper must be ordered length-3 coordinates")
        voxel_min = grid.origin + grid.aggregation.coords * grid.voxel_size
        voxel_max = voxel_min + grid.voxel_size
        keep = np.all(voxel_max >= lo, axis=1) & np.all(voxel_min <= hi, axis=1)
        centers = voxel_min[keep] + 0.5 * grid.voxel_size
        return np.column_stack(
            (centers, grid.aggregation.values(stat)[keep], grid.aggregation.count[keep])
        )


def voxel_hierarchy(
    points: np.ndarray | str | Path,
    voxel_size: float = 0.25,
    *,
    levels: int = 0,
    chunk_size: int = 2_000_000,
) -> VoxelHierarchy:
    """Build a power-of-two sparse voxel hierarchy with one concise call."""
    return VoxelHierarchy.from_points(
        points,
        voxel_size,
        levels=levels,
        chunk_size=chunk_size,
    )
