"""Recompute normalization using trusted parent checkpoint's saved train order."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from bordereye.ml.bev.core.normalization import compute_train_stats_norm
from bordereye.ml.bev.core.nn_contract import channel_scale
from bordereye.ml.bev.benchmark.provenance import sha256_file


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--reference-config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = ck['norm_config']
    count = config['stat_tiles']
    names = ck['train_tiles'][:count]
    if len(names) != count or len(set(names)) != count:
        raise ValueError('Invalid fitting manifest')
    if set(names) & set(ck['val_tiles']):
        raise ValueError('Fitting and validation overlap')
    if any(Path(n).name != n for n in names):
        raise ValueError('Expected basenames')
    paths = [args.dataset_dir / 'train' / n for n in names]
    print(f'Recomputing {count} training tiles, without validation inputs.', flush=True)
    recomputed = compute_train_stats_norm(paths, channel_scale)
    reference = json.loads(args.reference_config.read_text())
    result = dict(checkpoint_sha256=sha256_file(args.checkpoint),
        reference_config_sha256=sha256_file(args.reference_config),
        fitting_tiles=names, fitting_tile_sha256={p.name:sha256_file(p) for p in paths},
        validation_overlap=[], stat_tiles=count,
        exact_parent_match=all(np.array_equal(recomputed[k], config[k]) for k in ('clip_min','clip_max')),
        exact_reference_match=all(np.array_equal(recomputed[k], reference[k]) for k in ('clip_min','clip_max')),
        max_abs_parent_difference=max(float(np.max(abs(np.array(recomputed[k])-config[k]))) for k in ('clip_min','clip_max')),
        recomputed=recomputed,
        limitation='Verifies normalization fitting inputs, not historical parent training or scene independence.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print({k:result[k] for k in ('stat_tiles','exact_parent_match','exact_reference_match','max_abs_parent_difference')})


if __name__ == '__main__':
    main()
