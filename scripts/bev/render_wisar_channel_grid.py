"""Reproducible 3-row, 6-column display of the 18 stored WiSAR inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--language', choices=('hu', 'en'), default='hu',
                        help='Keep historical Hungarian output or create the English paper figure.')
    args = parser.parse_args()
    candidates = []
    for tile in sorted((args.dataset / 'test').glob('wisar_*.npz')):
        label = args.labels / (tile.stem.removeprefix('wisar_') + '.txt')
        if not label.exists():
            continue
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if rows:
            candidates.append((len(set(r[0] for r in rows)), len(rows), tile, label, rows))
    # Select by scene diversity, then object count, then ascending frame ID.
    distinct, count, tile, label, rows = sorted(candidates, key=lambda r: (-r[0], -r[1], r[2].name))[0]
    with np.load(tile, allow_pickle=False) as data:
        channels = data['channels'].astype(np.float32)
        names = list(map(str, data['channel_names']))
        origin, cell = data['origin'], float(data['cell'])
    assert channels.shape[0] == len(names) == 18
    boxes = np.array([[float(v) for v in r[1:8]] for r in rows])
    # Same metric crop on all channels; diagonal radius contains rotated GT boxes.
    radius = np.hypot(boxes[:, 3], boxes[:, 4]) / 2
    low = (boxes[:, :2] - radius[:, None]).min(axis=0) - 3
    high = (boxes[:, :2] + radius[:, None]).max(axis=0) + 3
    h, w = channels.shape[1:]
    c0, c1 = max(0, int(np.floor((low[0]-origin[0])/cell))), min(w, int(np.ceil((high[0]-origin[0])/cell)))
    r0, r1 = max(0, int(np.floor(h-(high[1]-origin[1])/cell))), min(h, int(np.ceil(h-(low[1]-origin[1])/cell)))
    extent = [origin[0]+c0*cell, origin[0]+c1*cell, origin[1]+(h-r1)*cell, origin[1]+(h-r0)*cell]
    titles = ['Talajfoglaltság', 'Talajhiány-maszk', 'Talaj távolságtranszformáció',
              'Talajhiány távolságtranszformáció', 'DTM lejtés', 'Alsó magasságpercentilis',
              'Medián magasság', 'Felső magasságpercentilis', 'Magassági terjedelem',
              'Pontszám: log(1+n)', 'Magassági DoG', 'Magassági élválasz',
              'Többirányú hillshade szórása', 'Többléptékű lokális relief',
              'Teljes magassági p95', 'Teljes magassági élválasz',
              'Teljes pontszám: log(1+n)', 'Mérettel szűrt talajhiány']
    args.out.mkdir(parents=True, exist_ok=True)
    english = args.language == 'en'
    if english:
        titles = ['Ground occupancy', 'Ground gaps', 'Ground EDT', 'Gap EDT',
                  'Ground slope', 'Band height p05', 'Band height p50',
                  'Band height p95', 'Band height span', 'Band log density',
                  'Height DoG', 'Height edges', 'Hillshade variation',
                  'Local relief', 'All height p95', 'All height edges',
                  'All log density', 'Width-gated gaps']
    fig, axes = plt.subplots(3, 6, figsize=(18, 11) if english else (24, 14), layout='constrained')
    ranges = []
    for i, (ax, name, title) in enumerate(zip(axes.flat, names, titles)):
        values = channels[i, r0:r1, c0:c1]
        finite = values[np.isfinite(values)]
        active = finite[finite != 0]
        binary = name in {'ground_occ', 'ground_shadow', 'veh_width_hole'}
        signed = name == 'veh_dog'
        vmax = 1. if binary or not active.size else max(float(np.percentile(np.abs(active), 99)), 1e-6)
        vmin = -vmax if signed else min(0., float(finite.min()))
        kwargs = dict(cmap='RdBu_r', norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)) if signed else dict(cmap='viridis', vmin=vmin, vmax=vmax)
        im = ax.imshow(values, origin='upper', extent=extent, interpolation='nearest', **kwargs)
        ax.set_title(f'{i:02d}  {title}' if english else f'{i+1:02d}  {title}\n{name}',
                     fontsize=15 if english else 9.5, pad=7)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=12 if english else 7)
        ax.set_xlabel('x [m]', fontsize=13 if english else 8)
        if i % 6 == 0:
            ax.set_ylabel('y [m]', fontsize=13 if english else 8)
        bar = fig.colorbar(im, ax=ax, fraction=.036, pad=.02, shrink=.8)
        bar.ax.tick_params(labelsize=12 if english else 7)
        ranges.append(dict(channel=name, vmin=vmin, vmax=vmax))
    if english:
        fig.suptitle(f'WiSAR3D: 18 raster input channels\n{tile.stem} | {count} annotations | {distinct} classes | {cell:g} m cells', fontsize=22)
        fig.supxlabel('Same crop and spatial scale. Raw channels; independent color ranges.\nZero-based channel IDs correspond to Supplement S3; EDT = Euclidean distance transform, DoG = difference of Gaussians.', fontsize=13)
    else:
        fig.suptitle(f'WiSAR3D – a modell 18 BEV-bemeneti csatornája\n{tile.stem}  |  {count} annotált objektum, {distinct} osztály  |  cellaméret: {cell:g} m', fontsize=19)
        fig.supxlabel('Azonos kivágat és térbeli méretarány minden panelen. Nyers csatornák, nem train-stats-normalizált értékek.\nCsatornánként külön színskála; a nem nulla abszolút értékek 99. percentilisén telítve (bináris maszkok: 0–1).', fontsize=11)
    fig.savefig(args.out / 'wisar_18_channels_3x6.png', dpi=180)
    fig.savefig(args.out / 'wisar_18_channels_3x6.svg', dpi=180)
    plt.close(fig)
    manifest = dict(language=args.language, panel_index_base=0 if english else 1,
                    tile=str(tile), tile_sha256=hashlib.sha256(tile.read_bytes()).hexdigest(),
                    label=str(label), label_sha256=hashlib.sha256(label.read_bytes()).hexdigest(),
                    selection='Maximum distinct GT classes, then object count, then ascending frame ID; official test tiles. Not selected using predictions.',
                    classes=sorted(set(r[0] for r in rows)), objects=count,
                    crop_rows=[r0,r1], crop_columns=[c0,c1], extent_m=list(map(float,extent)), channels=ranges,
                    note='veh prefix is a historical height-band name, not a vehicle ground-truth mask. Ground shadow is morphological missing-ground support, not ray-traced shadow.')
    (args.out / 'provenance.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
