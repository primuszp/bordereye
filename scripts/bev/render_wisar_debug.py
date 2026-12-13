"""Render a fixed validation crop on CPU without changing the training run."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from bordereye.ml.bev.core.data import BevCrops
from bordereye.ml.bev.core.model_factory import build_bev_model
from bordereye.ml.bev.training.reporting import save_epoch_viz
from bordereye.ml.bev.training.train_bev import tile_has_viz_signal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    if opts.out.exists():
        raise FileExistsError(opts.out)
    torch.set_num_threads(2)
    ck = torch.load(opts.checkpoint, map_location='cpu', weights_only=False)
    args = SimpleNamespace(**ck['args'])
    model = build_bev_model(ck['arch'], n_ch=ck['n_ch'],
        cue_idx=ck['cue_idx'], cbam_max=args.cbam_max,
        reg_gate=ck['reg_gate'], num_classes=args.num_classes)
    model.load_state_dict(ck['model'], strict=True)
    paths = [Path(ck['dataset_dir']) / 'train' / n for n in ck['val_tiles']]
    for path in sorted(paths, key=lambda p: not tile_has_viz_signal(p)):
        ds = BevCrops([path], ck['cell'], args.crop, 32, 1., seed=1000,
            augment=False, deterministic=True, cache_tiles=1,
            num_classes=args.num_classes, norm_config=ck['norm_config'],
            seg_target=args.seg_target, output_stride=ck['stride'],
            stored_channel_names=ck['channel_names'],
            boundary_coordinate_augmentation=args.boundary_coordinate_augmentation)
        for sample in ds:
            if sample[5].sum() > 0 or sample[1].sum() > 0 or sample[3].sum() > 0:
                with torch.no_grad():
                    save_epoch_viz(model, sample, torch.device('cpu'), opts.out,
                                   args, 0, ck['epoch'], ck['cell'])
                print(f'checkpoint epoch={ck["epoch"]+1}, tile={path.name}, output={opts.out}')
                return
    raise RuntimeError('No labelled validation crop found')


if __name__ == '__main__':
    main()
