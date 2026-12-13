import pytest
import torch

from bordereye.ml.bev.core.model_factory import build_bev_model
from bordereye.ml.bev.training.finetune import freeze_for_heatmap_finetuning


def test_score_update_preserves_boxes_segmentation_and_features():
    model = build_bev_model("v1_hr_classreg", 3, base=8, num_classes=22)
    freeze_for_heatmap_finetuning(model)
    x = torch.randn(2, 3, 16, 16)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        initial = model(x)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(x)[0].square().mean().backward()
    optimizer.step()
    with torch.no_grad():
        updated = model(x)
    assert not torch.equal(initial[0], updated[0])
    assert torch.equal(initial[1], updated[1])
    assert torch.equal(initial[2], updated[2])
    for k, v in model.state_dict().items():
        if not k.startswith("hm_head."):
            assert torch.equal(before[k], v), k


def test_active_geometry_gate_is_rejected():
    model = build_bev_model("v1_hr_classreg", 3, base=8, num_classes=22)
    with torch.no_grad():
        model.reg_gate_alpha.fill_(1)
    with pytest.raises(ValueError, match="gate"):
        freeze_for_heatmap_finetuning(model)
