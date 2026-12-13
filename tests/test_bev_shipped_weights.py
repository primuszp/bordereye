"""End-to-end checks against the shipped v19/v20 BEV weights.

The other BEV tests build a synthetic checkpoint, so nothing guarded the real
production weights: a refactor could keep every unit test green while breaking
the ability to load, run, or warm-start from the retained v19/v20 Git LFS
checkpoints. These tests close that gap.

They skip when the weight files are absent, since a source checkout does not
necessarily carry the ~100 MB checkpoints.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bordereye.ml.bev.core.inference import (  # noqa: E402
    load_bevnet_checkpoint,
    nms,
    run_sliding_window,
)
from bordereye.ml.bev.core.nn_contract import (  # noqa: E402
    REG_DIM,
    STRIDE,
    unpack_model_output,
)
from bordereye.ml.bev.data.bev_channels import GENERIC_V2_MODEL_CHANNELS_12  # noqa: E402
from bordereye.ml.bev.data.paths import config_root  # noqa: E402
from bordereye.paths import retained_checkpoint_path  # noqa: E402

WEIGHTS = {
    "v19_final": "bev_v19_final",
    "v19_bootstrap_v18": "bev_v19_bootstrap_v18",
    "v20_bootstrap": "bev_v20_bootstrap",
    "v20_final": "bev_vehicle_12ch_v20_best",
}


def _weight_path(name: str) -> Path:
    path = retained_checkpoint_path(WEIGHTS[name])
    if not path.is_file():
        pytest.skip(f"shipped weights not present: {path}")
    return path


@pytest.mark.parametrize("name", sorted(WEIGHTS))
def test_shipped_checkpoint_loads_with_matching_architecture(name):
    """load_bevnet_checkpoint raises on any state-dict mismatch, so this pins
    that the factory still builds exactly the architecture these weights need."""
    _weight_path(name)
    model, metadata, ch_scale, ck_names = load_bevnet_checkpoint(
        WEIGHTS[name], torch.device("cpu")
    )
    assert len(ck_names) == 12
    assert len(ch_scale) == len(ck_names)
    assert metadata["arch"] == "deep"

    with torch.inference_mode():
        hm, reg, seg = unpack_model_output(model(torch.zeros(1, len(ck_names), 64, 64)))
    out = 64 // STRIDE
    assert hm.shape == seg.shape == (1, 1, out, out)
    assert reg.shape == (1, REG_DIM, out, out)


@pytest.mark.parametrize("name", ["v19_final", "v20_final"])
def test_shipped_checkpoint_detects_through_the_full_inference_path(name):
    """Sliding window -> decode -> rotated-box NMS, on the real weights."""
    _weight_path(name)
    model, _, _, ck_names = load_bevnet_checkpoint(WEIGHTS[name], torch.device("cpu"))
    rng = np.random.default_rng(1)
    channels = (rng.random((len(ck_names), 640, 640)) * 3).astype(np.float32)

    detections, heatmap, segmentation = run_sliding_window(
        model, channels, torch.device("cpu"), cell=0.2, win=512, overlap=64, conf=1e-6,
    )
    assert heatmap.shape == segmentation.shape == (320, 320)
    assert detections, "a near-zero confidence threshold must yield candidate boxes"

    previous = len(detections)
    for threshold in (0.5, 0.2, 0.05):
        kept = nms(detections, threshold)
        # Suppression only removes boxes, and does so monotonically in IoU.
        assert 0 < len(kept) <= previous
        previous = len(kept)
    for det in kept:
        assert det["verts"].shape == (4, 2)
        assert np.isfinite(det["verts"]).all()


@pytest.mark.parametrize(
    ("config_name", "weight_name"),
    [
        ("v19_final.json", "v19_bootstrap_v18"),
        ("v19_final.json", "v19_final"),
        ("v20_bootstrap.json", "v19_final"),
        ("v20_final_slowteacher.json", "v20_bootstrap"),
        ("v20_final_slowteacher.json", "v20_final"),
    ],
)
def test_shipped_config_warm_starts_from_shipped_weights(config_name, weight_name, tmp_path):
    """Each production recipe must still resume from the weights it was built on."""
    from bordereye.ml.bev.training.setup import build_and_resume_model, resolve_cue_idx
    from bordereye.ml.bev.training.train_args import parse_args

    names = tuple(GENERIC_V2_MODEL_CHANNELS_12)
    argv = [
        "train",
        "--config", str(config_root() / config_name),
        "--resume", WEIGHTS[weight_name],
    ]
    original_argv, sys.argv = sys.argv, argv
    try:
        args = parse_args()
    finally:
        sys.argv = original_argv

    result = build_and_resume_model(
        args, 12, names, resolve_cue_idx(names, args.cue_channels),
        torch.device("cpu"), tmp_path,
    )
    assert result is not None, "resume must not abort"
    model, loaded = result
    assert loaded is not None, "the checkpoint payload must be returned"
    assert sum(p.numel() for p in model.parameters()) > 8_000_000


def test_shipped_weights_take_a_real_training_step():
    """Forward, the full v19 loss stack, and backward on the real weights.

    Exercises batch_seg_loss with the v19 dice/Tversky weights, which is the
    path the training loop actually uses.
    """
    import bordereye.ml.bev.core.data as T
    from bordereye.ml.bev.core.losses import angle_loss
    from bordereye.ml.bev.training.train_args import parse_args

    argv = ["train", "--config", str(config_root() / "v19_final.json")]
    original_argv, sys.argv = sys.argv, argv
    try:
        args = parse_args()
    finally:
        sys.argv = original_argv

    _weight_path("v19_final")
    model, _, _, ck_names = load_bevnet_checkpoint(WEIGHTS["v19_final"], torch.device("cpu"))
    model.train()
    torch.manual_seed(0)
    batch, size = 2, 128
    out = size // STRIDE
    crop = torch.randn(batch, len(ck_names), size, size)
    heatmap = torch.rand(batch, 1, out, out)
    regression = torch.randn(batch, REG_DIM, out, out)
    mask = (torch.rand(batch, 1, out, out) > 0.7).float()
    ignore = torch.zeros(batch, 1, out, out)
    segmentation = (torch.rand(batch, 1, out, out) > 0.6).float()
    seg_weight = torch.rand(batch, 1, out, out)
    ones = torch.ones(batch)

    pred_hm, pred_reg, pred_seg = unpack_model_output(model(crop))
    loss = (
        T.batch_focal_loss(pred_hm, heatmap, ignore, ones)
        + T.batch_reg_l1(pred_reg, regression, mask, torch.ones(REG_DIM), ones)
        + float(args.seg_weight) * T.batch_seg_loss(
            pred_seg, segmentation, seg_weight, ignore, ones,
            dice_weight=args.seg_dice_weight,
            tversky_weight=args.seg_tversky_weight,
            tversky_alpha=args.seg_tversky_alpha,
            tversky_beta=args.seg_tversky_beta,
        )
        + float(args.angle_loss_weight) * angle_loss(pred_reg, regression, mask)
    )
    assert torch.isfinite(loss), "the training loss must be finite"

    loss.backward()
    parameters = list(model.parameters())
    assert all(p.grad is not None for p in parameters), "every parameter must receive a gradient"
    assert sum(float(p.grad.norm()) for p in parameters) > 0.0
