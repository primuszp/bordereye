"""Focused gradient smoke tests extracted from the runtime consistency module."""
from __future__ import annotations

import torch

from bordereye.ml.bev.core.consistency import (
    seg_obb_consistency_loss,
    seg_orientation_loss,
)


def test_consistency_losses_are_finite_and_reach_regression_channels():
    torch.manual_seed(0)
    heatmap = torch.randn(2, 1, 24, 24, requires_grad=True)
    regression = torch.randn(2, 8, 24, 24, requires_grad=True)
    segmentation = torch.randn(2, 1, 24, 24, requires_grad=True)
    loss, _ = seg_obb_consistency_loss(
        heatmap, regression, segmentation, cell=0.25, stride=4,
        topk=16, hm_thresh=0.3, sharp=2.0,
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(regression.grad).all()
    assert (regression.grad.abs() > 0).any()


def test_orientation_loss_only_updates_angle_channels():
    torch.manual_seed(1)
    heatmap = torch.randn(2, 1, 24, 24, requires_grad=True)
    regression = torch.randn(2, 8, 24, 24, requires_grad=True)
    segmentation = torch.randn(2, 1, 24, 24, requires_grad=True)
    loss, _ = seg_orientation_loss(
        heatmap, regression, segmentation, topk=16, hm_thresh=0.3,
        win_radius=6.0, min_mass=0.0, min_aniso=0.0,
    )
    loss.backward()
    per_channel = regression.grad.abs().sum(dim=(0, 2, 3))
    assert torch.isfinite(loss)
    assert per_channel[4] + per_channel[5] > 0
    assert per_channel[[0, 1, 2, 3, 6, 7]].sum() == 0
