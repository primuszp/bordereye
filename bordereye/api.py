"""Small convenience API for the most common BorderEye operations."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

import numpy as np

if TYPE_CHECKING:
    from .geometry import MinimumVolumeBox3D, OrientedBoundingBox2D, OrientedBoundingBox3D
    from .instances import (
        DbscanConfig,
        FecInstanceConfig,
        InstanceSegmentationStats,
    )
    from .lshape import LShapeResult
    from .raster import RasterGrid
    from .vector_io import PolygonFeature
    from .voxel import VoxelGrid

__all__ = [
    "downsample",
    "fit_box",
    "iter_points",
    "rasterize",
    "read_points",
    "read_polygons",
    "read_raster",
    "segment_instances",
    "voxelize",
    "write_points",
    "write_polygons",
    "write_raster",
]

PointSource = np.ndarray | str | PathLike[str]


def rasterize(
    points: PointSource,
    cell_size: float = 0.25,
    *,
    chunk_size: int | None = None,
    **kwargs,
) -> RasterGrid:
    """Build a RasterGrid from an array or stream one directly from LAS/LAZ."""
    from .raster import RasterGrid
    if isinstance(points, (str, PathLike)):
        if "values" in kwargs:
            raise ValueError("custom values are only supported for in-memory point arrays")
        return RasterGrid.from_las(
            points,
            cell_size,
            chunk_size=2_000_000 if chunk_size is None else chunk_size,
            **kwargs,
        )
    if chunk_size is not None:
        raise ValueError("chunk_size is only valid when rasterizing a LAS/LAZ path")
    return RasterGrid.from_point_cloud(points, cell_size=cell_size, **kwargs)


def voxelize(
    points: PointSource,
    voxel_size: float | Iterable[float] = 0.25,
    *,
    chunk_size: int | None = None,
    **kwargs,
) -> VoxelGrid:
    """Build a VoxelGrid from an array or stream one directly from LAS/LAZ."""
    from .voxel import VoxelGrid
    if isinstance(points, (str, PathLike)):
        if "values" in kwargs:
            raise ValueError("custom values are only supported for in-memory point arrays")
        return VoxelGrid.from_las(
            points,
            voxel_size,
            chunk_size=2_000_000 if chunk_size is None else chunk_size,
            **kwargs,
        )
    if chunk_size is not None:
        raise ValueError("chunk_size is only valid when voxelizing a LAS/LAZ path")
    return VoxelGrid.from_point_cloud(points, voxel_size=voxel_size, **kwargs)


def segment_instances(
    points: np.ndarray,
    *,
    method: Literal["fec", "dbscan"] = "fec",
    config: FecInstanceConfig | DbscanConfig | None = None,
    **options,
) -> tuple[np.ndarray, InstanceSegmentationStats]:
    """Segment instances; fast FEC is the default, DBSCAN is optional.

    Common use stays compact: ``segment_instances(points, radius=0.35)``.
    Pass a config object for advanced/reusable setups, but do not mix it with
    keyword options.
    """
    if config is not None and options:
        raise ValueError("pass either config or keyword options, not both")
    if method == "fec":
        from .instances import FecInstanceConfig, segment_instances_fec
        config = config or FecInstanceConfig(**options)
        return segment_instances_fec(points, config)
    if method == "dbscan":
        from .instances import DbscanConfig, segment_instances_dbscan
        config = config or DbscanConfig(**options)
        return segment_instances_dbscan(points, config)
    raise ValueError("method must be 'fec' or 'dbscan'")


def fit_box(
    points: np.ndarray,
    *,
    method: Literal["lshape", "obb", "obb3d", "mvbb"] = "lshape",
    **options,
) -> LShapeResult | OrientedBoundingBox2D | OrientedBoundingBox3D | MinimumVolumeBox3D:
    """Fit an L-shape, 2-D/3-D gravity box, or free-orientation 3-D box."""
    if method == "lshape":
        from .lshape import fit_lshape
        return fit_lshape(points, **options)
    if method == "obb":
        if options:
            raise ValueError("OBB fitting has no configurable options")
        from .geometry import oriented_bounding_box_2d
        return oriented_bounding_box_2d(np.asarray(points)[:, :2])
    if method == "obb3d":
        if options:
            raise ValueError("3-D gravity OBB fitting has no configurable options")
        from .geometry import oriented_bounding_box_3d
        return oriented_bounding_box_3d(points)
    if method == "mvbb":
        from .geometry import minimum_volume_box_3d
        return minimum_volume_box_3d(points, **options)
    raise ValueError("method must be 'lshape', 'obb', 'obb3d', or 'mvbb'")


def downsample(
    points: np.ndarray,
    voxel_size: float | Iterable[float] = 0.25,
    **options,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Fast voxel-centroid downsampling, including extra numeric columns."""
    from .voxel import voxel_downsample
    return voxel_downsample(points, voxel_size, **options)


@overload
def read_points(path: str | PathLike[str], *, attributes: Literal[False] = False) -> np.ndarray: ...


@overload
def read_points(path: str | PathLike[str], *, attributes: Literal[True]) -> dict[str, np.ndarray]: ...


def read_points(
    path: str | PathLike[str], *, attributes: bool = False
) -> np.ndarray | dict[str, np.ndarray]:
    """Read LAS/LAZ points; request attributes for the full field dictionary."""
    from .io import read_las, read_las_full
    return read_las_full(path) if attributes else read_las(path)


def iter_points(
    path: str | PathLike[str],
    *,
    chunk_size: int = 2_000_000,
    attributes: bool = False,
) -> Iterator[np.ndarray | dict[str, np.ndarray]]:
    """Stream LAS/LAZ chunks with the same output convention as read_points."""
    from .io import iter_las_chunks
    return iter_las_chunks(path, chunk_size=chunk_size, attributes=attributes)


def write_points(path: str | PathLike[str], points: np.ndarray, **attributes) -> Path:
    """Write LAS/LAZ points and return the output path."""
    from .io import write_las
    write_las(path, points, **attributes)
    return Path(path)


def read_raster(path: str | PathLike[str]) -> RasterGrid:
    """Read an ER Mapper raster."""
    from .ermapper import ERMapper
    return ERMapper().read(path)


def write_raster(path: str | PathLike[str], raster: RasterGrid, **options) -> Path:
    """Write an ER Mapper raster and return its header path."""
    from .ermapper import ERMapper
    ERMapper().write(path, raster, **options)
    path = Path(path)
    return path if path.suffix.lower() == ".ers" else Path(str(path) + ".ers")


def read_polygons(path: str | PathLike[str]) -> list[PolygonFeature]:
    """Read polygon features from a Shapefile."""
    from .vector_io import read_shapefile
    return read_shapefile(path)


def write_polygons(
    path: str | PathLike[str],
    polygons: Iterable[np.ndarray | PolygonFeature],
    **options,
) -> Path:
    """Write polygon features to a Shapefile."""
    from .vector_io import write_shapefile
    return write_shapefile(polygons, path, **options)
