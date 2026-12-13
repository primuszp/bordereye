from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from bordereye.geometry import rect_corners_2d
from bordereye.ml.bev.ensemble import BevEnsembleConfig, BevEnsemblePredictor, fuse_bev_detections


def box(x=0., y=0., score=.4, original_id=1, class_id=0):
    return dict(cx=x,cy=y,L=4.,W=1.8,th=0.,height=1.5,score=score,
                class_id=class_id,original_id=original_id,
                verts=rect_corners_2d(x,y,4.,1.8,0.))


def test_agreement_is_strong_retains_v20_geometry_and_source_ids():
    left, right = box(score=.3,original_id=8), box(.2,score=.6,original_id=12)
    result=fuse_bev_detections([left],[right])[0]
    assert result['confidence_tier']=='strong' and result['model_support']==2
    assert result['source_ids']=={'v19':8,'v20':12}
    assert result['source_scores']=={'v19':.3,'v20':.6}
    assert result['cx']==right['cx']
    assert np.array_equal(result['verts'],right['verts'])
    assert left['score']==.3 and right['score']==.6


def test_single_model_is_retained_with_weaker_priority():
    results=fuse_bev_detections([box()],[box(.1),box(20.,score=.99,original_id=2)])
    assert len(results)==2
    assert [d['confidence_tier'] for d in results]==['strong','weak']
    assert results[0]['score']>results[1]['score']
    assert results[1]['source_ids']=={'v20':2}


def test_adjacent_cars_and_different_classes_cannot_strengthen_one_another():
    assert all(d['model_support']==1 for d in fuse_bev_detections([box()],[box(y=2.5)]))
    assert all(d['model_support']==1 for d in fuse_bev_detections([box(class_id=1)],[box()]))


def test_one_model_detection_cannot_support_two_other_boxes():
    results=fuse_bev_detections([box(),box(.2,original_id=2)],[box(.1)])
    assert sum(d['model_support']==2 for d in results)==1
    assert sum(d['model_support']==1 for d in results)==1


def test_assignment_maximizes_pairs_before_total_iou():
    # Greedy would take .9 first and strand the second car; global pairing gets two.
    with patch('bordereye.ml.bev.ensemble.polygon_iou',side_effect=[.9,.4,.4,.0]):
        results=fuse_bev_detections([box(),box(.1,original_id=2)],
                                   [box(.2),box(.3,original_id=2)])
    assert len(results)==2 and all(d['model_support']==2 for d in results)


def test_empty_and_invalid_inputs():
    assert fuse_bev_detections([],[])==[]
    assert fuse_bev_detections([box()],[])[0]['confidence_tier']=='weak'
    with pytest.raises(ValueError):
        fuse_bev_detections([box(score=np.nan)],[])
    with pytest.raises(ValueError):
        fuse_bev_detections([],[],BevEnsembleConfig(match_iou=0))


def test_joint_predictor_runs_each_model_normalization_and_filters_before_voting():
    class FakePredictor:
        channel_names=('height',)
        channel_count=1
        cell=.2
        def __init__(self,weights,device): self.name=weights
        def predict(self,channels,**options):
            value=.8 if self.name=='v19' else .3
            return SimpleNamespace(detections=[box()],heatmap=np.full((2,2),value),
                                   segmentation=np.full((2,2),value))
    with patch('bordereye.ml.bev.predict.BevPredictor',FakePredictor):
        predictor=BevEnsemblePredictor()
        result=predictor.predict(np.zeros((1,4,4)),detection_filter=lambda name,d:name=='v20')
        assert result.detections[0]['model_support']==1
        assert np.all(result.segmentation_support==1)
        assert np.allclose(result.segmentation,.55)
        assert set(result.source_predictions)=={'v19','v20'}
        with pytest.raises(ValueError): predictor.predict(np.zeros((1,4,4)),normalized=True)
