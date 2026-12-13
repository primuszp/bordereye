from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye.paths import project_root

ROOT = project_root()
# omnieye is archived reference code; both layouts are accepted.
for _legacy in (ROOT / "_archive" / "omnieye_lib", ROOT / "omnieye_lib"):
    if _legacy.is_dir():
        sys.path.insert(0, str(_legacy))
        break
else:  # pragma: no cover - benchmark-only guard
    raise SystemExit("omnieye_lib not found; the legacy comparison needs it")

from omnieye import ERMapper as OmniERMapper
from omnieye import Raster as OmniRaster
from omnieye.spatial import (
    calculate_mvbb as omni_mvbb,
)
from omnieye.spatial import (
    find_hole,
    query_point_cloud,
)

from bordereye import (
    ERMapper as BorderERMapper,
)
from bordereye import (
    RasterGrid,
    find_raster_holes,
    query_point_cloud_obb,
)
from bordereye import (
    calculate_mvbb as border_mvbb,
)


def median_seconds(fn, *, repeat: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    timings = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def main() -> None:
    rng = np.random.default_rng(42)
    points = rng.random((1_000_000, 3)) * np.array([1000.0, 1000.0, 40.0])
    queries = points[:100_000]
    mvbb_points = rng.normal(size=(5_000, 3)) * np.array([4.0, 2.0, 1.0])

    dense = np.zeros((800, 800), dtype=np.float64)
    for row in range(20, 780, 40):
        for col in range(20, 780, 40):
            dense[row : row + 8, col : col + 18] = np.nan
    border_dense = RasterGrid.from_dense(dense, cell_size=0.2, origin=(0.0, 0.0))
    omni_dense = OmniRaster(
        dense.copy(),
        np.array([0.2, 0.2, 1.0]),
        np.array([0.0, 0.0, 0.0]),
        np.array([160.0, 160.0, 0.0]),
    )

    border_raster = RasterGrid.from_point_cloud(points, cell_size=1.0)
    omni_raster = OmniRaster.from_point_cloud(points, cell_size=1.0)

    cases = [
        (
            "grid build",
            lambda: RasterGrid.from_point_cloud(points, cell_size=1.0),
            lambda: OmniRaster.from_point_cloud(points, cell_size=1.0),
        ),
        (
            "grid sample 100k",
            lambda: border_raster.sample(queries),
            lambda: omni_raster.ground_level(queries),
        ),
        (
            "grid hole",
            lambda: find_raster_holes(border_dense, min_cells=5, snap_edge=True),
            lambda: find_hole(omni_dense, min_size=5, snap_edge=True),
        ),
        (
            "query points",
            lambda: query_point_cloud_obb(points, (500.0, 500.0, 0.0), 4.0, 8.0, 3.0, 32.0),
            lambda: query_point_cloud(points, (500.0, 500.0, 0.0), 4.0, 8.0, 3.0, 32.0),
        ),
        ("mvbb", lambda: border_mvbb(mvbb_points), lambda: omni_mvbb(mvbb_points)),
    ]

    ers_path = ROOT / "data" / "rasters" / "jeli_mean_z_ground.ers"
    if ers_path.exists():
        cases.append(
            (
                "ers read + display array",
                lambda: BorderERMapper().read(ers_path).mean,
                lambda: OmniERMapper().read(str(ers_path)).grid_data,
            )
        )

    print(f"{'case':<26} {'bordereye':>12} {'omnieye':>12} {'speedup':>10} {'result':>8}")
    print("-" * 73)
    for name, border_fn, omni_fn in cases:
        border_time = median_seconds(border_fn)
        omni_time = median_seconds(omni_fn)
        speedup = omni_time / border_time
        result = "PASS" if speedup > 1.0 else "SLOWER"
        print(f"{name:<26} {border_time:>11.4f}s {omni_time:>11.4f}s {speedup:>9.2f}x {result:>8}")


if __name__ == "__main__":
    main()
