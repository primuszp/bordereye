import numpy as np
import pytest

from bordereye.ml.bev.benchmark import evaluate_predictions
from bordereye.ml.bev.benchmark.provenance import audit_split, sha256_file
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES


def fixture():
    box = np.array([0, 0, 1, 2, 1, 1, 0.])
    gt = {c: {'a': [box]} for c in WISAR3D_CLASSES}
    pred = {c: [dict(frame='a', score=.9, cx=0., cy=0., z=1.,
                    length=2., width=1., height=1., yaw_rad=0.)] for c in WISAR3D_CLASSES}
    return gt, pred


def test_perfect_predictions():
    result = evaluate_predictions(*fixture())
    assert result['mAP'] == pytest.approx(1.)
    assert result['NDS'] == pytest.approx(1.)
    assert result['mASE'] == 0


def test_unknown_frame_rejected():
    gt, pred = fixture()
    pred['Vehicle'][0]['frame'] = 'not-in-manifest'
    with pytest.raises(ValueError, match='manifest'):
        evaluate_predictions(gt, pred)


def test_scene_audit_is_not_frame_audit():
    assert audit_split(['a'], ['b'])['scene_status'] == 'unknown'
    assert audit_split(['a'], ['b'], {'a': 'same', 'b': 'same'})['scene_status'] == 'fail'
    assert audit_split(['a'], ['b'], {'a': 'one', 'b': 'two'})['scene_status'] == 'pass'
    assert audit_split(['a'], ['a'])['frame_status'] == 'fail'
    assert audit_split([], [])['frame_status'] == 'fail'


def test_hash_content(tmp_path):
    path = tmp_path / 'input'
    path.write_bytes(b'abc')
    assert sha256_file(path) == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
