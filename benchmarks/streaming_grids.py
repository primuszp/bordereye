"""Compare end-to-end in-memory and streaming LAS/LAZ grid construction.

Examples:
    python benchmarks/streaming_grids.py street.las
    python benchmarks/streaming_grids.py jeli_off_ground.las --repeats 1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bordereye import RasterGrid, VoxelGrid, rasterize, read_points, voxelize
from bordereye.paths import data_file


def _worker(mode: str, path: Path, chunk_size: int, raster_size: float, voxel_size: float) -> None:
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = baseline
    stop = threading.Event()

    def sample_memory() -> None:
        nonlocal peak
        while not stop.wait(0.005):
            peak = max(peak, process.memory_info().rss)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    started = time.perf_counter()
    if mode == "raster-memory":
        points = read_points(path)
        grid = RasterGrid.from_point_cloud(points, raster_size)
    elif mode == "raster-stream":
        grid = rasterize(path, raster_size, chunk_size=chunk_size)
    elif mode == "voxel-memory":
        points = read_points(path)
        grid = VoxelGrid.from_point_cloud(points, voxel_size)
    elif mode == "voxel-stream":
        grid = voxelize(path, voxel_size, chunk_size=chunk_size)
    else:
        raise ValueError(mode)
    elapsed = time.perf_counter() - started
    peak = max(peak, process.memory_info().rss)
    stop.set()
    sampler.join()
    print(json.dumps({
        "seconds": elapsed,
        "peak_mb": (peak - baseline) / 1_000_000,
        "occupied": grid.occupied_count,
    }))


def _measure(args, mode: str) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        mode,
        str(args.path),
        "--chunk-size",
        str(args.chunk_size),
        "--raster-size",
        str(args.raster_size),
        "--voxel-size",
        str(args.voxel_size),
    ]
    runs = []
    for _ in range(args.repeats):
        output = subprocess.check_output(command, text=True)
        runs.append(json.loads(output))
    best = min(runs, key=lambda item: item["seconds"])
    best["peak_mb"] = min(item["peak_mb"] for item in runs)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        nargs="?",
        type=data_file,
        default=data_file("street.las"),
        help="LAS/LAZ input; a bare name resolves through the workspace data/ layout",
    )
    parser.add_argument("--chunk-size", type=int, default=2_000_000)
    parser.add_argument("--raster-size", type=float, default=0.25)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--worker", choices=[
        "raster-memory", "raster-stream", "voxel-memory", "voxel-stream",
    ])
    args = parser.parse_args()
    if args.worker:
        _worker(args.worker, args.path, args.chunk_size, args.raster_size, args.voxel_size)
        return
    if not args.path.is_file():
        raise FileNotFoundError(args.path)
    print(f"Dataset: {args.path}")
    print(f"Chunk size: {args.chunk_size:,}")
    print("mode              seconds   peak delta MB   occupied")
    for mode in ("raster-memory", "raster-stream", "voxel-memory", "voxel-stream"):
        result = _measure(args, mode)
        print(
            f"{mode:17s} {result['seconds']:8.3f} {result['peak_mb']:15.1f} "
            f"{result['occupied']:10,d}"
        )


if __name__ == "__main__":
    main()
