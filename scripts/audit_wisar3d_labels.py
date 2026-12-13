"""Audit WiSAR3D 3D-box labels before weak semantic conversion.

WiSAR3D is an object-detection dataset: labels describe oriented boxes rather
than a semantic class for every point.  This script deliberately performs no
class remapping.  It records the evidence needed to decide which categories
can safely augment BorderEye and flags malformed rows.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EXPECTED_CLASSES = (
    "Vehicle", "Mattress", "Ball", "Gazebo", "Canopy", "Chair",
    "Small_table", "Big_table", "Tripod_pipe", "Barrel", "Tent", "Box",
    "Drone_case", "Small_bin", "Ramp", "Sitting_person", "Standing_person",
    "Cone", "Flag", "Pipe", "Porta_potty", "Play_tunnel",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path, help="Directory containing WiSAR3D label txt files")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(args.labels.rglob("*.txt"))
    counts: Counter[str] = Counter()
    dimensions: dict[str, list[list[float]]] = defaultdict(list)
    malformed: list[dict[str, object]] = []
    empty_files = 0

    for path in files:
        rows = 0
        with path.open("r", encoding="utf-8") as stream:
            reader = csv.reader(stream, delimiter=" ", skipinitialspace=True)
            for line_number, row in enumerate(reader, 1):
                row = [value for value in row if value]
                if not row:
                    continue
                rows += 1
                if len(row) != 8:
                    malformed.append({"file": str(path), "line": line_number, "fields": len(row)})
                    continue
                name = row[0]
                try:
                    values = [float(value) for value in row[1:]]
                except ValueError:
                    malformed.append({"file": str(path), "line": line_number, "fields": "non_numeric"})
                    continue
                counts[name] += 1
                dimensions[name].append(values[3:6])
        empty_files += int(rows == 0)

    classes: dict[str, object] = {}
    for name in sorted(set(EXPECTED_CLASSES) | set(counts)):
        dims = np.asarray(dimensions.get(name, []), dtype=np.float64)
        classes[name] = {
            "boxes": counts[name],
            "dimensions_m": None if not dims.size else {
                "median": np.median(dims, axis=0).round(4).tolist(),
                "p05": np.percentile(dims, 5, axis=0).round(4).tolist(),
                "p95": np.percentile(dims, 95, axis=0).round(4).tolist(),
            },
        }

    report = {
        "format": "category x y z dx dy dz heading_angle",
        "dataset_kind": "oriented_3d_object_detection_boxes",
        "label_files": len(files),
        "empty_label_files": empty_files,
        "valid_boxes": sum(counts.values()),
        "malformed_rows": malformed,
        "unexpected_classes": sorted(set(counts) - set(EXPECTED_CLASSES)),
        "classes": classes,
        "bordereye_safe_mapping": {"Vehicle": "vehicle"},
        "unmapped_policy": "ignore; never coerce ambiguous object boxes to semantic classes",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
