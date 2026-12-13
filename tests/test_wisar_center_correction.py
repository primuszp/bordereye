import json

import pytest

from scripts.bev.apply_wisar_center_correction import main


def test_export_translation_preserves_other_fields_and_rejects_overwrite(tmp_path, monkeypatch):
    source = tmp_path / 'predictions.jsonl'
    correction = tmp_path / 'correction.json'
    output = tmp_path / 'corrected.jsonl'
    row = dict(frame='000123', **{'class': 'Vehicle'}, cx=1.0, cy=2.0,
               score=0.9, yaw_rad=0.3, length=4.0, width=2.0, height=1.5, z=0.2)
    source.write_text(json.dumps(row) + '\n')
    correction.write_text(json.dumps({'class_shift_xy_m': {'Vehicle': [0.05, -0.05]}}))
    monkeypatch.setattr('sys.argv', ['apply', '--predictions', str(source),
                                   '--correction', str(correction), '--out', str(output)])
    main()
    result = json.loads(output.read_text())
    assert result.pop('cx') == pytest.approx(1.05)
    assert result.pop('cy') == pytest.approx(1.95)
    assert result == {k: v for k, v in row.items() if k not in ('cx', 'cy')}
    with pytest.raises(FileExistsError):
        main()
