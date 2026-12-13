"""Rebuild selected full-strip features from raw points and verified ground cache.

Labels and segmentation masks are never read. Does not independently rerun CSF.
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from bordereye import RasterGrid
from bordereye.ml.bev.data.wisar import _frame_members
from bordereye.ml.bev.data.bev_channels import build_generic_v2, CHANNEL_BUILDER_VERSION
from bordereye.ml.bev.benchmark.provenance import sha256_file
from bordereye.raster_ops import fill_nodata_nn
from bordereye.terrain import height_above_ground


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--ground-cache', type=Path, required=True)
    parser.add_argument('--tiles', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    for tile in args.tiles:
        if not tile.is_file():
            raise FileNotFoundError(tile)
    members = _frame_members(args.raw_dir)
    report = dict(builder_version=CHANNEL_BUILDER_VERSION,
        scope='Raw XYZ with XYZ-hash-verified historical CSF cache; labels not opened; CSF not rerun', tiles=[])
    for tile in args.tiles:
        frame = tile.stem.removeprefix('wisar_')
        archive, member = members[frame]
        with tarfile.open(archive) as tar:
            raw = tar.extractfile(member).read()
        xyz = np.asarray(np.load(io.BytesIO(raw), allow_pickle=False)[:, :3], np.float64)
        meta_path = args.ground_cache / (frame + '.npy.json')
        cache_path = args.ground_cache / (frame + '.npy')
        meta = json.loads(meta_path.read_text())
        xyz_hash = hashlib.sha256(np.ascontiguousarray(xyz).view(np.uint8)).hexdigest()
        if meta['xyz_sha256'] != xyz_hash or meta['point_count'] != len(xyz):
            raise ValueError(f'Ground cache does not match raw points: {frame}')
        ground = np.load(cache_path, allow_pickle=False).astype(bool)
        if ground.shape != (len(xyz),) or ground.sum() < 10:
            raise ValueError('Invalid ground cache')
        with np.load(tile, allow_pickle=False) as stored:
            cell = float(stored['cell'])
            names = tuple(str(n) for n in stored['channel_names'])
            expected = stored['channels'].astype(np.float32)
            expected_origin = stored['origin'].copy()
            stored_version = str(stored['channel_builder_version']) if 'channel_builder_version' in stored else None
        dtm = fill_nodata_nn(RasterGrid.from_point_cloud(xyz[ground], cell_size=cell), stat='min')
        hag = height_above_ground(xyz, dtm)
        lo = np.floor(xyz[:, :2].min(axis=0) / cell) * cell
        hi = np.ceil(xyz[:, :2].max(axis=0) / cell) * cell
        bounds = (lo[0], lo[1], hi[0], hi[1])
        actual, raster, actual_names = build_generic_v2(xyz, hag, cell, bounds, channel_names=names)
        row = dict(frame=frame, tile=str(tile), tile_sha256=sha256_file(tile),
            raw_member=member, raw_member_sha256=hashlib.sha256(raw).hexdigest(),
            ground_cache_sha256=sha256_file(cache_path), ground_metadata=meta,
            stored_builder_version=stored_version, shape_match=actual.shape == expected.shape,
            origin_match=bool(np.allclose(raster.origin, expected_origin)), channels={})
        if actual.shape == expected.shape:
            for i, name in enumerate(names):
                delta = abs(actual[i].astype(float) - expected[i])
                row['channels'][name] = dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()),
                    equal=bool(np.array_equal(actual[i], expected[i])),
                    close_1e_6=bool(np.allclose(actual[i], expected[i], rtol=0, atol=1e-6)))
        report['tiles'].append(row)
        print(f"{frame}: shape_match={row['shape_match']}; exact_channels={sum(c['equal'] for c in row['channels'].values())}/{len(names)}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)


if __name__ == '__main__':
    main()
