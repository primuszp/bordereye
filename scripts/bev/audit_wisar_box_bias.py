"""Validation-only, held-out audit of fixed per-class box dimension biases.

No checkpoint, inference defaults, predictions or test data are modified.
Fits on one half of validation; applies every fitted class correction without
cherry-picking on the other half. Z is diagnostic only (not part of NDS).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
from scripts.bev.eval_wisar22_quality_metrics import (
    DISTANCE_THRESHOLDS_M, NO_ORIENTATION_NAMES, _ap, _metric_arrays, _tp_error,
)

DIMENSIONS = ('length', 'width', 'height')


def match_boxes(gt, predictions, threshold, min_score=0.3):
    """Same class, score-ordered, nearest unused XY matching as evaluator."""
    taken, pairs = set(), []
    for row in sorted(predictions, key=lambda r: -r['score']):
        if row['score'] < min_score:
            continue
        frame = row['frame']
        boxes = gt.get(frame, ())
        available = [i for i in range(len(boxes)) if (frame, i) not in taken]
        if not available:
            continue
        distances = [np.linalg.norm(boxes[i][:2] - [row['cx'], row['cy']]) for i in available]
        index = int(np.argmin(distances))
        if distances[index] >= threshold:
            continue
        index = available[index]
        taken.add((frame, index))
        pred = np.array([row[k] for k in ('cx', 'cy', 'z', *DIMENSIONS, 'yaw_rad')])
        if not np.isfinite(pred).all() or np.any(pred[3:6] <= 0):
            raise ValueError('Non-finite box or non-positive dimensions')
        pairs.append((pred, boxes[index]))
    return pairs


def fit_scale(pairs, minimum=20):
    if len(pairs) < minimum:
        return np.ones(3)
    pred, truth = map(np.asarray, zip(*pairs))
    # Robust multiplicative calibration, capped before seeing audit outcomes.
    return np.clip(np.exp(np.median(np.log(truth[:, 3:6] / pred[:, 3:6]), axis=0)), 0.8, 1.25)


def corrected(rows, factors):
    return [dict(row, **{key: row[key] * float(factor)
                        for key, factor in zip(DIMENSIONS, factors)}) for row in rows]


def residual_summary(pairs):
    if not pairs:
        return {'matches': 0}
    pred, truth = map(np.asarray, zip(*pairs))
    residual = pred[:, 2:6] - truth[:, 2:6]
    return {
        'matches': len(pairs),
        'median_signed_error_m': dict(zip(('z', *DIMENSIONS), np.median(residual, axis=0).tolist())),
        'mean_absolute_error_m': dict(zip(('z', *DIMENSIONS), np.mean(abs(residual), axis=0).tolist())),
    }


def class_metrics(name, gt, rows):
    aps = []
    for threshold in DISTANCE_THRESHOLDS_M[name]:
        arrays = _metric_arrays(gt, rows, threshold, quality=False, class_name=name)
        aps.append(_ap(arrays[1]))
    _, _, conf, ate, ase, aoe = _metric_arrays(
        gt, rows, DISTANCE_THRESHOLDS_M[name][1], quality=True, class_name=name)
    return dict(ap=float(np.mean(aps)), ate=_tp_error(ate, conf),
                ase=_tp_error(ase, conf),
                aoe=None if name in NO_ORIENTATION_NAMES else _tp_error(aoe, conf))


def aggregate(rows):
    result = {out: float(np.mean([r[key] for r in rows if r[key] is not None]))
              for out, key in [('mAP', 'ap'), ('mATE', 'ate'), ('mASE', 'ase'), ('mAOE_rad', 'aoe')]}
    result['NDS'] = (3 * result['mAP'] + sum(max(0, 1 - result[k])
                     for k in ('mATE', 'mASE', 'mAOE_rad'))) / 6
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    metadata = json.loads((args.evaluation_dir / 'wisar22_official_metrics.json').read_text())
    if metadata.get('split') != 'validation':
        raise ValueError('Only validation input is allowed')
    gt = {name: {} for name in WISAR3D_CLASSES}
    frames = set()
    for filename in metadata['tile_names']:
        if Path(filename).name != filename:
            raise ValueError('Expected a tile basename')
        with np.load(args.dataset_dir / 'train' / filename, allow_pickle=False) as data:
            frame = str(data['source_frame']).zfill(6)
            if frame in frames:
                raise ValueError('Repeated frame: full-strip validation is required')
            frames.add(frame)
            for cid, name in enumerate(WISAR3D_CLASSES):
                gt[name][frame] = data['boxes_valid'][data['box_classes'] == cid].astype(float)
    ordered = sorted(frames)
    np.random.default_rng(2042).shuffle(ordered)
    fit, audit = set(ordered[:len(ordered)//2]), set(ordered[len(ordered)//2:])
    if not fit or not audit:
        raise ValueError('Need at least two validation frames')
    predictions = {name: [] for name in WISAR3D_CLASSES}
    with (args.evaluation_dir / 'wisar22_predictions.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['frame'] not in frames:
                raise ValueError('Prediction outside validation manifest')
            predictions[row['class']].append(row)
    classes = {}
    for name in WISAR3D_CLASSES:
        fit_gt = {f: b for f, b in gt[name].items() if f in fit}
        audit_gt = {f: b for f, b in gt[name].items() if f in audit}
        fit_rows = [r for r in predictions[name] if r['frame'] in fit]
        audit_rows = [r for r in predictions[name] if r['frame'] in audit]
        pairs = match_boxes(fit_gt, fit_rows, DISTANCE_THRESHOLDS_M[name][1])
        factors = fit_scale(pairs)
        new_rows = corrected(audit_rows, factors)
        before = class_metrics(name, audit_gt, audit_rows)
        after = class_metrics(name, audit_gt, new_rows)
        assert before['ap'] == after['ap'] and before['ate'] == after['ate'] and before['aoe'] == after['aoe']
        classes[name] = dict(scale_lwh=factors.tolist(), fit=residual_summary(pairs),
            audit=residual_summary(match_boxes(audit_gt, audit_rows, DISTANCE_THRESHOLDS_M[name][1])),
            before=before, after=after)
        print(f"{name}: scale={factors.round(4)} ASE {before['ase']:.5f} -> {after['ase']:.5f}", flush=True)
    before = aggregate([r['before'] for r in classes.values()])
    after = aggregate([r['after'] for r in classes.values()])
    result = dict(definition='Validation-only held-out dimension calibration audit',
        evaluation_dir=str(args.evaluation_dir.resolve()), seed=2042,
        fit_frames=sorted(fit), audit_frames=sorted(audit),
        policy='All classes; minimum 20 matches at score >=0.3; scale clipped to [0.8,1.25]; no Z or yaw correction',
        before=before, after=after, classes=classes,
        note='Diagnostic candidate only; not enabled in inference. Frame split does not establish scene independence.')
    args.out_dir.mkdir(parents=True)
    (args.out_dir / 'box_bias_audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(dict(before=before, after=after), indent=2), flush=True)


if __name__ == '__main__':
    main()
