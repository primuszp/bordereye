from __future__ import annotations

import numpy as np

from .candidates import (
    GridCandidate,
    VehicleGeometryLimits,
    extract_raster_candidates,
    extract_voxel_candidates,
    filter_vehicle_candidates,
)
from .raster import RasterGrid
from .voxel import VoxelGrid


def detect_vehicle_candidates_from_raster(
    raster: RasterGrid,
    *,
    limits: VehicleGeometryLimits | None = None,
    diagonal: bool = True,
    min_cells: int = 1,
) -> list[GridCandidate]:
    candidates = extract_raster_candidates(raster, diagonal=diagonal, min_cells=min_cells)
    return filter_vehicle_candidates(candidates, limits)


def detect_vehicle_candidates_from_voxel(
    voxel: VoxelGrid,
    *,
    limits: VehicleGeometryLimits | None = None,
    diagonal: bool = True,
    min_cells: int = 1,
) -> list[GridCandidate]:
    candidates = extract_voxel_candidates(voxel, diagonal=diagonal, min_cells=min_cells)
    return filter_vehicle_candidates(candidates, limits)


def detect_offground_vehicle_candidates(
    points: np.ndarray,
    *,
    cell_size: float | tuple[float, float] = 0.2,
    limits: VehicleGeometryLimits | None = None,
    min_cells: int = 3,
) -> list[GridCandidate]:
    raster = RasterGrid.from_point_cloud(points, cell_size=cell_size)
    return detect_vehicle_candidates_from_raster(
        raster,
        limits=limits,
        diagonal=True,
        min_cells=min_cells,
    )
