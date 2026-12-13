import numpy as np
import pytest
from bordereye.ml.bev.postprocess import review_vehicle_detection


def cloud(height=1.6):
    x,y=np.meshgrid(np.linspace(-2,2,12),np.linspace(-.8,.8,8))
    return np.column_stack([x.ravel(),y.ravel(),np.full(x.size,height)])


def detection(**kwargs):
    return {'L':4.5,'W':1.9,'height':1.7,'seg_obb_support':.6,**kwargs}


def test_roof_only_returns_do_not_require_vertical_span():
    xyz=cloud()
    assert review_vehicle_detection(detection(),xyz,xyz[:,2]).accepted


def test_long_bus_is_retained_and_excessive_width_rejected():
    xyz=cloud(3.7)
    assert review_vehicle_detection(detection(L=18.75,W=2.6,height=4),xyz,xyz[:,2]).accepted
    assert 'model_width_outside_limits' in review_vehicle_detection(detection(W=4),xyz,xyz[:,2]).reasons


def test_high_canopy_with_plausible_model_box_is_rejected():
    xyz=cloud(12)
    review=review_vehicle_detection(detection(seg_obb_support=.02),xyz,xyz[:,2])
    assert not review.accepted
    assert 'insufficient_vehicle_height_points' in review.reasons


def test_vehicle_under_canopy_is_preserved_when_supported():
    xyz=np.vstack([cloud(1.6),cloud(12),cloud(13)])
    assert review_vehicle_detection(detection(),xyz,xyz[:,2]).accepted
    assert review_vehicle_detection(detection(seg_obb_support=.17),xyz,xyz[:,2]).accepted


def test_scattered_low_points_with_weak_segmentation_are_rejected():
    xyz=cloud()[::8]
    xyz=np.repeat(xyz,4,axis=0)
    result=review_vehicle_detection(detection(seg_obb_support=.20),xyz,xyz[:,2])
    assert 'sparse_low_footprint_without_strong_segmentation' in result.reasons


def test_round_low_patch_under_tree_is_not_a_coherent_vehicle():
    low=cloud()
    low[:,0]*=.4
    xyz=np.vstack([low,cloud(12),cloud(13)])
    result=review_vehicle_detection(detection(seg_obb_support=.18),xyz,xyz[:,2])
    assert 'dominant_high_structure_without_coherent_low_object' in result.reasons


def test_empty_and_nonfinite_evidence_cannot_pass():
    assert not review_vehicle_detection(detection(),np.empty((0,3)),np.empty(0)).accepted
    xyz=cloud()
    assert not review_vehicle_detection(detection(height=np.nan),xyz,xyz[:,2]).accepted
    with pytest.raises(ValueError):
        review_vehicle_detection(detection(),xyz,np.empty(0))
