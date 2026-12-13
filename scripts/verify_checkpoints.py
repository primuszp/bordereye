"""Verify retained local checkpoint hashes and compatibility contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "checkpoints.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_metadata(path: Path) -> tuple[int | None, int | None]:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required for checkpoint contract verification") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    channels = checkpoint.get("n_ch") if isinstance(checkpoint, dict) else None
    if channels is None and isinstance(checkpoint, dict):
        names = checkpoint.get("channel_names")
        channels = len(names) if isinstance(names, (list, tuple)) else None
    return epoch, channels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-only", action="store_true", help="do not load PyTorch metadata")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failed = False
    for artifact in manifest["artifacts"]:
        path = ROOT / artifact["local_path"]
        if not path.is_file():
            print(f"MISSING  {artifact['id']}: {path}")
            failed = True
            continue
        actual_hash = sha256(path)
        if actual_hash.lower() != artifact["sha256"].lower():
            print(f"BAD HASH {artifact['id']}: {actual_hash}")
            failed = True
            continue
        if not args.hash_only:
            epoch, channels = checkpoint_metadata(path)
            expected_epoch = artifact.get("epoch")
            expected_channels = artifact.get("input_channels")
            epoch_mismatch = "epoch" in artifact and epoch != expected_epoch
            channels_mismatch = (
                "input_channels" in artifact
                and channels is not None
                and channels != expected_channels
            )
            if epoch_mismatch or channels_mismatch:
                print(
                    f"BAD META {artifact['id']}: epoch={epoch}, channels={channels}; "
                    f"expected epoch={expected_epoch}, channels={expected_channels}"
                )
                failed = True
                continue
        print(f"OK       {artifact['id']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
