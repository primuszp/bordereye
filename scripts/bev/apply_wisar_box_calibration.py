"""Export dimension-calibrated predictions after decoding/NMS, without mutation.

Consumes the frozen validation audit, never fits on the target predictions.
Does not change center, confidence, Z or yaw, or rerun suppression.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
from scripts.bev.audit_wisar_box_bias import corrected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    audit = json.loads(args.audit.read_text(encoding='utf-8'))
    if audit.get('definition') != 'Validation-only held-out dimension calibration audit':
        raise ValueError('Expected a validation-only calibration audit')
    if set(audit['fit_frames']) & set(audit['audit_frames']):
        raise ValueError('Overlapping fit and audit frames')
    if set(audit['classes']) != set(WISAR3D_CLASSES):
        raise ValueError('Expected all WiSAR22 classes')
    factors = {name: np.asarray(row['scale_lwh'], dtype=float) for name, row in audit['classes'].items()}
    for value in factors.values():
        if value.shape != (3,) or not np.isfinite(value).all() or np.any(value < .8) or np.any(value > 1.25):
            raise ValueError('Invalid dimension factors')
    # Validate the entire input before creating an output file.
    rows = []
    nonpositive = 0
    with args.predictions.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            dims = np.array([row[k] for k in ('length', 'width', 'height')])
            if not np.isfinite(dims).all():
                raise ValueError('Invalid prediction dimensions')
            # Preserve all detections, including pre-existing degenerate boxes,
            # exactly as in the audit. Filtering/clamping would be another change.
            nonpositive += int(np.any(dims <= 0))
            rows.extend(corrected([row], factors[row['class']]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    print(f'Exported {len(rows)} predictions to {args.out}; source unchanged.')
    print(f'Pre-existing non-positive dimension boxes retained: {nonpositive}')


if __name__ == '__main__':
    main()
