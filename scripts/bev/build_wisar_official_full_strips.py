"""Standalone Build leakage-safe full-strip BEV tiles for the official WiSAR3D split."""
from __future__ import annotations

import argparse
from pathlib import Path

from bordereye.ml.bev.data.wisar import generate_full_strips

OFFICIAL_SPLITS = (
    Path(__file__).resolve().parents[2]
    / "bordereye" / "ml" / "bev" / "data" / "official_splits"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wisar-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, default=OFFICIAL_SPLITS / "train.txt")
    parser.add_argument("--val-split", type=Path, default=OFFICIAL_SPLITS / "val.txt")
    parser.add_argument(
        "--csf-exe",
        type=Path,
        required=True,
    )
    parser.add_argument("--cell", type=float, default=0.20)
    parser.add_argument("--csf-cache", type=Path, default=None,
                        help="reuse an existing CSF ground-mask cache")
    parser.add_argument("--only", choices=("train", "test", "both"), default="both")
    parser.add_argument("--all-classes", action="store_true",
                        help="retain all 22 official WiSAR3D object classes")
    return parser.parse_args()


def read_frames(path: Path) -> list[str]:
    return [line.strip().zfill(6) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main() -> None:
    args = parse_args()
    if args.only in ("train", "both"):
        generate_full_strips(
            args.wisar_dir,
            args.out,
            args.csf_exe,
            cell=args.cell,
            split="train",
            frames=read_frames(args.train_split),
            all_classes=args.all_classes,
            csf_cache_dir=args.csf_cache,
        )
    if args.only in ("test", "both"):
        generate_full_strips(
            args.wisar_dir,
            args.out,
            args.csf_exe,
            cell=args.cell,
            split="test",
            frames=read_frames(args.val_split),
            all_classes=args.all_classes,
            csf_cache_dir=args.csf_cache,
        )


if __name__ == "__main__":
    main()
