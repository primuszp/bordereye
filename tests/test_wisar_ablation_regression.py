import pytest
import torch
from bordereye.ml.bev.core.data import batch_reg_l1_class_aware
from bordereye.ml.bev.core.model_factory import build_bev_model
from bordereye.ml.bev.core.nn_contract import select_class_regression


@pytest.mark.parametrize('arch', ['v1_hr','v1_hr_classreg'])
def test_shared_and_class_heads_support_same_yaw_mask(arch):
    torch.set_num_threads(2)
    model=build_bev_model(arch,18,num_classes=22)
    hm,raw,seg=model(torch.zeros(1,18,16,16))
    classes=torch.full((1,16,16),2,dtype=torch.long)  # Ball has no orientation.
    pred=select_class_regression(raw,classes)
    target=pred.detach().clone()
    target[:,4:6]+=10
    loss=batch_reg_l1_class_aware(pred,target,torch.ones(1,1,16,16),torch.ones(8),torch.ones(1),classes,(2,))
    assert loss.item()==0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    directed=batch_reg_l1_class_aware(pred,target,torch.ones(1,1,16,16),torch.ones(8),torch.ones(1),torch.zeros_like(classes),(2,))
    assert directed.item()>0
