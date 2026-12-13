"""Fuse verified v19/v20 OBB JSON lists and export auditable DXF/JSON/CSV.

For new inference use bordereye.ml.bev.BevEnsemblePredictor. This command
combines existing decoded runs without reading the LAS or running either NN.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from bordereye import save_hulls_dxf
from bordereye.ml.bev import BevEnsembleConfig, fuse_bev_detections


def load_detections(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload["detections"] if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("input must be a decoded OBB list or contain detections")
    # An explicit failed review must not strengthen another model's vote.
    return [dict(row, original_id=row.get("original_id", row.get("id", i)))
            for i, row in enumerate(rows, 1) if row.get("accepted", True)]


def export_consensus(detections, output_dir, prefix, config):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    def serial(value):
        return value.tolist() if isinstance(value, np.ndarray) else value.item()
    (out / f"{prefix}_ensemble.json").write_text(
        json.dumps({"config": asdict(config), "detections": detections}, default=serial,
                   indent=2, allow_nan=False), encoding="utf-8")
    fields = ["ensemble_id", "confidence_tier", "model_support", "score", "cx", "cy",
              "L", "W", "height", "geometry_model", "match_iou", "source_ids", "source_scores"]
    with (out / f"{prefix}_ensemble.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for detection in detections:
            writer.writerow({**detection, "source_ids": json.dumps(detection["source_ids"]),
                             "source_scores": json.dumps(detection["source_scores"])})
    blocks = []
    for tier, color in [("strong", 3), ("weak", 2)]:
        layer = tier.upper() + "_OBB"
        path = out / f"{prefix}_{tier}_obb.dxf"
        save_hulls_dxf([(d["ensemble_id"], np.asarray(d["verts"])) for d in detections
                        if d["confidence_tier"] == tier], path, layer_name=layer)
        text = path.read_text(encoding="ascii").replace("62\n3\n", f"62\n{color}\n")
        path.write_text(text, encoding="ascii", newline="\n")
        blocks.append(text.split("0\nSECTION\n2\nENTITIES\n", 1)[1].rsplit("0\nENDSEC\n0\nEOF", 1)[0])
    labels = ""
    for detection in detections:
        color = 3 if detection["model_support"] == 2 else 2
        layer = detection["confidence_tier"].upper() + "_ID"
        labels += (f"0\nTEXT\n8\n{layer}\n62\n{color}\n10\n{detection['cx']:.6f}\n"
                   f"20\n{detection['cy']:.6f}\n30\n0.0\n40\n0.65\n1\n"
                   f"{detection['ensemble_id']}\n50\n0.0\n")
    header = "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n0\nENDSEC\n"
    tables = "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n4\n"
    for layer, color in [("STRONG_OBB",3),("STRONG_ID",3),("WEAK_OBB",2),("WEAK_ID",2)]:
        tables += f"0\nLAYER\n2\n{layer}\n70\n0\n62\n{color}\n6\nCONTINUOUS\n"
    tables += "0\nENDTAB\n0\nENDSEC\n"
    (out / f"{prefix}_ensemble_obb.dxf").write_text(
        header + tables + "0\nSECTION\n2\nENTITIES\n" + "".join(blocks) + labels + "0\nENDSEC\n0\nEOF\n",
        encoding="ascii", newline="\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v19-json", required=True)
    parser.add_argument("--v20-json", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--prefix", default="vehicles")
    parser.add_argument("--match-iou", type=float, default=.30)
    parser.add_argument("--max-center-distance", type=float, default=1.50)
    args = parser.parse_args(argv)
    if not args.prefix or Path(args.prefix).name != args.prefix:
        raise ValueError("prefix must be a nonempty basename")
    cfg = BevEnsembleConfig(match_iou=args.match_iou, max_center_distance=args.max_center_distance)
    detections = fuse_bev_detections(load_detections(args.v19_json), load_detections(args.v20_json), cfg)
    export_consensus(detections, args.output_dir, args.prefix, cfg)
    print(json.dumps({"total":len(detections), "strong":sum(d["model_support"]==2 for d in detections),
                      "weak":sum(d["model_support"]==1 for d in detections)}))


if __name__ == "__main__":
    main()
