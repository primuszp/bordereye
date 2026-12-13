import numpy as np
import pytest
import json

from scripts.bev.audit_wisar_box_bias import corrected, fit_scale, match_boxes, main


def test_scale_recovers_known_bias_and_requires_support():
    gt = np.array([0, 0, 1, 4, 2, 1, 0.])
    pred = gt.copy()
    pred[3:6] *= [0.9, 1.1, 0.95]
    assert fit_scale([(pred, gt)] * 20) == pytest.approx(1 / np.array([.9, 1.1, .95]))
    assert fit_scale([(pred, gt)] * 19) == pytest.approx([1, 1, 1])


def test_correction_preserves_detection_and_input():
    row = dict(frame='1', score=.9, cx=0, cy=0, z=1, length=4, width=2, height=1, yaw_rad=.2)
    result = corrected([row], [1.1, .9, 1.2])[0]
    assert [result[k] for k in ('length', 'width', 'height')] == pytest.approx([4.4, 1.8, 1.2])
    assert row['length'] == 4
    for key in ('frame', 'score', 'cx', 'cy', 'z', 'yaw_rad'):
        assert result[key] == row[key]


def test_matching_uses_next_unused_gt():
    row = dict(frame='1', score=.9, cx=0, cy=0, z=1, length=4, width=2, height=1, yaw_rad=0)
    gt = {'1': np.array([[0, 0, 1, 4, 2, 1, 0], [.1, 0, 1, 4, 2, 1, 0]])}
    assert len(match_boxes(gt, [row, dict(row, score=.8)], .2)) == 2


def test_test_split_rejected(tmp_path, monkeypatch):
    (tmp_path / 'wisar22_official_metrics.json').write_text('{"split":"test"}')
    monkeypatch.setattr('sys.argv', ['audit', '--evaluation-dir', str(tmp_path),
        '--dataset-dir', str(tmp_path), '--out-dir', str(tmp_path / 'out')])
    with pytest.raises(ValueError, match='validation'):
        main()
    assert not (tmp_path / 'out').exists()


def test_export_is_opt_in_and_refuses_overwrite(tmp_path, monkeypatch):
    from scripts.bev.apply_wisar_box_calibration import main as export
    from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
    audit = tmp_path / 'audit.json'
    source = tmp_path / 'predictions.jsonl'
    out = tmp_path / 'corrected.jsonl'
    audit.write_text(json.dumps(dict(definition='Validation-only held-out dimension calibration audit',
        fit_frames=['1'], audit_frames=['2'],
        classes={name: {'scale_lwh': [1.1, .9, 1.2]} for name in WISAR3D_CLASSES})))
    row = dict(frame='2', score=.9, cx=0, cy=0, z=1, length=4, width=2, height=1, yaw_rad=.2)
    row['class'] = 'Vehicle'
    source.write_text(json.dumps(row) + '\n')
    monkeypatch.setattr('sys.argv', ['export', '--audit', str(audit), '--predictions', str(source), '--out', str(out)])
    export()
    assert json.loads(out.read_text())['height'] == pytest.approx(1.2)
    assert json.loads(source.read_text()) == row
    with pytest.raises(FileExistsError):
        export()
