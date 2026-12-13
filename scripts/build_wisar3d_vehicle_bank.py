"""Build a geometry-only vehicle object bank from WiSAR3D oriented boxes.

The source dataset provides detection boxes, not point-semantic labels.  Only
the unambiguous Vehicle -> BorderEye vehicle mapping is exported.  Points near
the box floor are removed to reduce ground leakage, and all other categories
and all points outside boxes remain unused.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--points-tar", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-points", type=int, default=20)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--floor-margin", type=float, default=0.12)
    parser.add_argument("--box-scale", type=float, default=0.96)
    return parser.parse_args()


def vehicle_boxes(path: Path) -> list[np.ndarray]:
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[0] == "Vehicle" and len(fields) == 8:
            boxes.append(np.asarray(fields[1:], dtype=np.float64))
    return boxes


def points_in_box(xyz: np.ndarray, box: np.ndarray, scale: float, floor_margin: float) -> np.ndarray:
    center, size, heading = box[:3], box[3:6], float(box[6])
    delta = xyz - center
    cosine, sine = np.cos(heading), np.sin(heading)
    local_x = cosine * delta[:, 0] + sine * delta[:, 1]
    local_y = -sine * delta[:, 0] + cosine * delta[:, 1]
    half = 0.5 * size * scale
    return (
        (np.abs(local_x) <= half[0])
        & (np.abs(local_y) <= half[1])
        & (np.abs(delta[:, 2]) <= half[2])
        & (xyz[:, 2] >= center[2] - 0.5 * size[2] + floor_margin)
    )


def main() -> None:
    args = parse_args()
    rng = np.random.RandomState(2026)
    label_paths = {path.stem: path for path in args.labels.rglob("*.txt")}
    objects: list[np.ndarray] = []
    skipped_sparse = 0
    scenes = 0
    boxes_seen = 0

    for archive_path in args.points_tar:
        with tarfile.open(archive_path, "r:") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".npy"):
                    continue
                stem = Path(member.name).stem
                label_path = label_paths.get(stem)
                if label_path is None:
                    continue
                boxes = vehicle_boxes(label_path)
                if not boxes:
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                cloud = np.load(io.BytesIO(extracted.read()), allow_pickle=False)
                if cloud.ndim != 2 or cloud.shape[1] < 3:
                    raise ValueError(f"unexpected point shape {cloud.shape} in {member.name}")
                xyz = np.asarray(cloud[:, :3], dtype=np.float64)
                scenes += 1
                for box in boxes:
                    boxes_seen += 1
                    obj = xyz[points_in_box(xyz, box, args.box_scale, args.floor_margin)]
                    if len(obj) < args.min_points:
                        skipped_sparse += 1
                        continue
                    if len(obj) > args.max_points:
                        obj = obj[rng.choice(len(obj), args.max_points, replace=False)]
                    anchor = np.array([box[0], box[1], np.min(obj[:, 2])])
                    objects.append((obj - anchor).astype(np.float32))

    if not objects:
        raise RuntimeError("no valid WiSAR3D vehicles found")
    offsets = np.cumsum([0] + [len(points) for points in objects], dtype=np.int64)
    points = np.concatenate(objects)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        points=points,
        colors=np.zeros_like(points, dtype=np.float32),
        offsets=offsets,
        labels=np.full(len(objects), 4, dtype=np.int16),
        sources=np.zeros(len(objects), dtype=np.int8),
        source_names=np.asarray(["wisar3d"]),
    )
    report = {
        "source": "WiSAR3D oriented 3D detection boxes",
        "mapping": {"Vehicle": 4},
        "feature_policy": "XYZ geometry only; intensity and return number discarded",
        "archives": [str(path) for path in args.points_tar],
        "scenes_with_vehicle_boxes": scenes,
        "vehicle_boxes_seen": boxes_seen,
        "objects_saved": len(objects),
        "sparse_boxes_skipped": skipped_sparse,
        "floor_margin_m": args.floor_margin,
        "box_scale": args.box_scale,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
