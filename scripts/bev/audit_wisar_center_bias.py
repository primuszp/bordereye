"""Fit constant class centre corrections on half of validation, audit on the other."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.bev.eval_wisar22_official import DISTANCE_THRESHOLDS_M, official_ap
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir', type=Path, required=True)
    parser.add_argument('--dataset-dir', type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.evaluation_dir / 'wisar22_official_metrics.json').read_text())
    if metrics.get('split') != 'validation':
        raise ValueError('Only validation input is allowed')
    gt = {name: {} for name in WISAR3D_CLASSES}
    for name in metrics['tile_names']:
        with np.load(args.dataset_dir / 'train' / name) as data:
            frame = str(data['source_frame']).zfill(6)
            for cid, cls in enumerate(WISAR3D_CLASSES):
                gt[cls][frame] = data['boxes_valid'][data['box_classes'] == cid, :2].astype(float)
    predictions = {name: [] for name in WISAR3D_CLASSES}
    for line in (args.evaluation_dir / 'wisar22_predictions.jsonl').read_text().splitlines():
        row = json.loads(line)
        predictions[row['class']].append((row['frame'], row['score'], row['cx'], row['cy']))
    frames = sorted(gt[WISAR3D_CLASSES[0]])
    np.random.default_rng(2042).shuffle(frames)
    fit = set(frames[:len(frames)//2])
    audit = set(frames[len(frames)//2:])
    report = []
    for cls in WISAR3D_CLASSES:
        ranked = sorted(predictions[cls], key=lambda row: -row[1])
        used, residuals = set(), []
        for frame, score, x, y in ranked:
            if frame not in fit or score < 0.3:
                continue
            boxes = gt[cls][frame]
            if not len(boxes):
                continue
            distances = np.linalg.norm(boxes - [x, y], axis=1)
            for index in np.argsort(distances):
                if (frame, int(index)) in used:
                    continue
                if distances[index] < DISTANCE_THRESHOLDS_M[cls][1]:
                    used.add((frame, int(index)))
                    residuals.append(boxes[index] - [x, y])
                break
        shift = np.median(residuals, axis=0) if len(residuals) >= 20 else np.zeros(2)
        shift = np.clip(shift, -0.1, 0.1)
        agt = {f: b for f, b in gt[cls].items() if f in audit}
        rows = [r for r in ranked if r[0] in audit]
        corrected = [(f,s,x+shift[0],y+shift[1]) for f,s,x,y in rows]
        old = np.mean([official_ap(agt, rows, t)['ap'] for t in DISTANCE_THRESHOLDS_M[cls]])
        new = np.mean([official_ap(agt, corrected, t)['ap'] for t in DISTANCE_THRESHOLDS_M[cls]])
        report.append({'class': cls, 'fit_matches': len(residuals), 'shift_xy_m': shift.tolist(),
                       'audit_ap_before': old, 'audit_ap_after': new, 'delta': new-old})
    result = {'fit_frames': len(fit), 'audit_frames': len(audit),
              'audit_mAP_before': float(np.mean([r['audit_ap_before'] for r in report])),
              'audit_mAP_after': float(np.mean([r['audit_ap_after'] for r in report])),
              'note': 'Diagnostic only; no class cherry-picking or test-set tuning.',
              'classes': report}
    (args.evaluation_dir / 'center_bias_audit.json').write_text(json.dumps(result, indent=2))
    (args.evaluation_dir / 'center_correction.json').write_text(json.dumps({
        'definition': 'Class translations in world metres, fitted on 103 validation frames',
        'class_shift_xy_m': {r['class']: r['shift_xy_m'] for r in report},
        'fit_frames': sorted(fit), 'audit_frames': sorted(audit),
    }, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
