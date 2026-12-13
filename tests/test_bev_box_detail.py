import torch
from bordereye.ml.bev.core.model_factory import build_bev_model
from bordereye.ml.bev.core.nn_contract import output_stride_for_arch


def test_warmstart_identity_and_learnable_detail():
    torch.set_num_threads(2)
    old = build_bev_model('v1_hr_classreg', 10, base=8, num_classes=22).eval()
    new = build_bev_model('v1_hr_boxdetail', 10, base=8, num_classes=22).eval()
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert missing and all(k.startswith('box_detail.') for k in missing)
    assert not unexpected
    x = torch.randn(1, 10, 32, 32)
    with torch.no_grad():
        baseline = old(x)
        candidate = new(x)
    for a, b in zip(baseline, candidate):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    new(x)[1].square().mean().backward()
    assert new.box_detail[-1].weight.grad.abs().sum() > 0
    assert output_stride_for_arch('v1_hr_boxdetail') == 1
    new.train()
    assert not new.stem.training and not new.drop.training
    assert new.box_detail.training
    assert all(p.requires_grad == k.startswith('box_detail.') for k, p in new.named_parameters())
    with torch.no_grad():
        new.box_detail[-1].bias.fill_(.1)
        changed = new(x)
    torch.testing.assert_close(changed[0], baseline[0], rtol=0, atol=0)
    torch.testing.assert_close(changed[2], baseline[2], rtol=0, atol=0)
    torch.testing.assert_close(changed[1][:, :, 4:6], baseline[1][:, :, 4:6], rtol=0, atol=0)


def test_vehicle_default_has_no_new_parameters():
    model = build_bev_model('v1', 10, base=8)
    assert not any(k.startswith('box_detail.') for k in model.state_dict())
