"""Measure the published BEV inference path with fixed, reproducible tiles.

This benchmark intentionally measures disk load/normalisation separately from
the complete sliding-window neural inference and decoding path.  It does not
report accuracy and never modifies a checkpoint or dataset.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bordereye.ml.bev.core.inference import load_bevnet_checkpoint
from bordereye.ml.bev.core.normalization import validate_norm_config
from bordereye.ml.bev.evaluation import load_tile, run_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--sources", default="dales,wisar")
    p.add_argument("--split", default="test")
    p.add_argument("--tiles-per-source", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, checkpoint, ck_scale, ck_names = load_bevnet_checkpoint(args.weights, device)
    norm = validate_norm_config(checkpoint.get("norm_config", {"mode": "legacy_tile_percentile"}))
    paths: list[Path] = []
    for source in (s.strip() for s in args.sources.split(",") if s.strip()):
        candidates = sorted((args.dataset_dir / args.split).glob(f"{source}_*.npz"))
        if not candidates:
            raise FileNotFoundError(f"No {source} tiles in {args.dataset_dir / args.split}")
        # Fixed lexical selection makes subsequent benchmark runs comparable.
        paths.extend(candidates[:args.tiles_per_source])
    run_args = SimpleNamespace(win=512, overlap=64, amp=False, infer_batch_size=1,
                               decode_score_mode="hm_seg_center_obb")
    prepared = []
    rows: list[dict[str, object]] = []
    for path in paths:
        t0 = time.perf_counter()
        data = load_tile(path, ck_scale, ck_names, norm, "valid")
        load_norm_s = time.perf_counter() - t0
        prepared.append((path, data, load_norm_s))
    # Separate warm-up from timed results: GPU clock/cache/model setup must not bias the table.
    for _ in range(args.warmup):
        _, data, _ = prepared[0]
        sync(device)
        run_model(data[0], model, device, run_args, data[3], 0.01)
        sync(device)
    for path, data, load_norm_s in prepared:
        sync(device)
        t0 = time.perf_counter()
        dets, _, _ = run_model(data[0], model, device, run_args, data[3], 0.01)
        sync(device)
        inference_s = time.perf_counter() - t0
        rows.append({"tile": path.stem, "source": data[8], "shape": "x".join(map(str, data[0].shape)),
                     "load_and_normalize_s": load_norm_s, "inference_and_decode_s": inference_s,
                     "detections_at_0.01": len(dets)})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "per_tile_runtime.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for source in sorted({str(r["source"]) for r in rows}):
        subset = [r for r in rows if r["source"] == source]
        values = np.array([float(r["inference_and_decode_s"]) for r in subset])
        summaries.append({"source": source, "tiles": len(subset), "mean_s": float(values.mean()),
                          "std_s": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                          "median_s": float(np.median(values)), "min_s": float(values.min()), "max_s": float(values.max())})
    metadata = {"weights": str(args.weights), "device": str(device), "torch": torch.__version__,
                "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "amp": False, "infer_batch_size": 1, "window": 512, "overlap": 64,
                "warmup_runs": args.warmup, "python": platform.python_version(), "summary": summaries}
    (args.out_dir / "runtime_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
