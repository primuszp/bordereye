from __future__ import annotations

import numpy as np
import torch

from bordereye.ml.bev.core.data import BevCrops, canonicalize_wisar_boxes
from bordereye.ml.bev.core.inference import decode_window, load_bevnet_checkpoint
from bordereye.ml.bev.core.losses import (
    class_aware_yaw_geodesic_loss,
    vertical_overlap_loss,
)
from bordereye.ml.bev.core.metrics import (
    mean_obb_regression_metrics,
    obb_regression_metric_sums,
)
from bordereye.ml.bev.core.model_factory import build_bev_model
from bordereye.ml.bev.core.nn_contract import select_class_regression
from bordereye.ml.bev.data.wisar import WISAR3D_CLASSES
from bordereye.ml.bev.training.validation import ValidationMetricAccumulator


def test_wisar22_model_contract() -> None:
    model = build_bev_model("v1", 3, base=8, num_classes=len(WISAR3D_CLASSES))
    hm, reg, seg = model(torch.zeros(2, 3, 32, 32))
    assert hm.shape == (2, 22, 16, 16)
    assert reg.shape == (2, 8, 16, 16)
    assert seg.shape == (2, 1, 16, 16)


def test_wisar22_high_resolution_contract() -> None:
    model = build_bev_model("v1_hr", 3, base=8, num_classes=22)
    hm, reg, seg = model(torch.zeros(2, 3, 32, 32))
    assert model.output_stride == 1
    assert hm.shape == (2, 22, 32, 32)
    assert reg.shape == (2, 8, 32, 32)
    assert seg.shape == (2, 1, 32, 32)


def test_wisar22_checkpoint_and_decoder_keep_class_identity(tmp_path) -> None:
    model = build_bev_model("v1", 3, base=8, num_classes=22)
    path = tmp_path / "multi.pt"
    torch.save({
        "model": model.state_dict(), "args": {"num_classes": 22},
        "arch": "v1", "arch_base": 8, "reg_gate": True, "n_ch": 3,
        "channel_names": ("a", "b", "c"), "ch_scale": np.ones(3),
    }, path)
    loaded, *_ = load_bevnet_checkpoint(path, torch.device("cpu"))
    assert loaded(torch.zeros(1, 3, 32, 32))[0].shape[1] == 22

    hm = torch.full((22, 4, 4), -20.0)
    hm[3, 1, 1] = 20.0
    hm[17, 2, 2] = 20.0
    reg = torch.zeros(8, 4, 4)
    dets = decode_window(hm, reg, 0, 0, (0.0, 0.0), 0.2, 8, 0.5)
    assert {d["class_id"] for d in dets} == {3, 17}


def test_wisar22_dataset_routes_boxes_to_class_heatmaps(tmp_path) -> None:
    path = tmp_path / "wisar_000000.npz"
    boxes = np.asarray([
        [3.0, 3.0, 0.5, 2.0, 1.0, 1.0, 0.0],
        [5.0, 5.0, 0.5, 1.0, 0.5, 1.7, 0.0],
    ], np.float32)
    np.savez(
        path,
        channels=np.ones((1, 32, 32), np.float32),
        channel_names=np.asarray(["occ"]),
        origin=np.asarray([0.0, 0.0]),
        cell=np.float64(0.25),
        boxes_valid=boxes,
        boxes_pseudo=np.zeros((0, 7), np.float32),
        boxes_ignore=np.zeros((0, 7), np.float32),
        box_classes=np.asarray([0, 16], np.int16),
        source=np.asarray("wisar"),
        seg_mask=np.zeros((32, 32), np.uint8),
    )
    dataset = BevCrops(
        [path], 0.25, 32, 1, 1.0, augment=False, deterministic=True,
        seg_target="rounded_box", num_classes=22,
    )
    _crop, hm, reg, mask, *_rest = dataset[0]
    assert hm.shape == (22, 16, 16)
    assert hm[0].max() == 1
    assert hm[16].max() == 1
    assert hm[1:16].max() == 0
    assert mask.sum() == 2
    assert torch.isfinite(reg).all()


def test_wisar22_raw_box_schema_is_canonicalised_before_target_encoding(tmp_path) -> None:
    # Official WiSAR order is x, y, z, L, W, H, yaw(rad).  A schema mix-up
    # here silently trains valid-looking but physically wrong regression heads,
    # so assert both the boundary conversion and the actual encoded target.
    raw = np.asarray([[3.0, 3.0, 0.7, 4.5, 1.8, 1.6, np.pi / 6]], np.float32)
    canonical = canonicalize_wisar_boxes(raw)
    np.testing.assert_allclose(canonical[0], [3.0, 3.0, 4.5, 1.8, 30.0, 0.7, 1.6])

    path = tmp_path / "wisar_schema.npz"
    np.savez(
        path, channels=np.ones((1, 32, 32), np.float32),
        channel_names=np.asarray(["occ"]), origin=np.asarray([0.0, 0.0]),
        cell=np.float64(0.25), boxes_valid=raw,
        boxes_pseudo=np.zeros((0, 7), np.float32),
        boxes_ignore=np.zeros((0, 7), np.float32),
        box_classes=np.asarray([0], np.int16), source=np.asarray("wisar"),
        seg_mask=np.zeros((32, 32), np.uint8),
    )
    dataset = BevCrops([path], 0.25, 32, 1, 1.0, augment=False,
                       deterministic=True, seg_target="rounded_box", num_classes=22)
    _crop, _hm, reg, mask, *_ = dataset[0]
    iy, ix = torch.nonzero(mask[0], as_tuple=True)
    assert len(iy) == 1
    target = reg[:, iy[0], ix[0]].numpy()
    np.testing.assert_allclose(
        target,
        [0.0, 0.0, np.log(4.5), np.log(1.8), np.sin(np.pi / 6),
         np.cos(np.pi / 6), 0.7, 1.6], atol=1e-5,
    )


def test_wisar_directional_classes_decode_full_yaw() -> None:
    hm = torch.full((22, 4, 4), -20.0)
    hm[0, 1, 1] = 20.0  # Vehicle: directed yaw in the official protocol.
    reg = torch.zeros(8, 4, 4)
    reg[4, 1, 1] = 1.0
    reg[5, 1, 1] = 0.0
    det = decode_window(hm, reg, 0, 0, (0.0, 0.0), 0.2, 4, 0.5,
                        orientation_source="wisar")[0]
    assert np.isclose(det["th"], np.pi / 2)


def test_wisar_validation_metrics_decode_directional_yaw_without_halving() -> None:
    target = torch.zeros((1, 8, 2, 2))
    pred = target.clone()
    mask = torch.zeros((1, 1, 2, 2))
    classes = torch.zeros((1, 2, 2), dtype=torch.long)  # directed Vehicle
    mask[0, 0, 0, 0] = 1
    target[0, 2:4, 0, 0] = torch.tensor([np.log(4.0), np.log(1.8)])
    pred[0, 2:4, 0, 0] = target[0, 2:4, 0, 0]
    target[0, 4:6, 0, 0] = torch.tensor([0.0, 1.0])
    pred[0, 4:6, 0, 0] = torch.tensor([1.0, 0.0])  # +90 degrees
    target[0, 7, 0, 0] = pred[0, 7, 0, 0] = 1.5
    metrics = mean_obb_regression_metrics(obb_regression_metric_sums(
        pred, target, mask, cell=0.2, stride=1, class_ids=classes,
        orientation_source="wisar",
    ))
    assert np.isclose(metrics["yaw_abs_error_deg"], 90.0)
    assert metrics["bev_iou"] < 0.3


def test_wisar_validation_yaw_excludes_no_orientation_classes() -> None:
    target = torch.zeros((1, 8, 2, 2))
    pred = target.clone()
    mask = torch.ones((1, 1, 2, 2))
    classes = torch.tensor([[[0, 2], [0, 2]]])
    target[:, 2] = pred[:, 2] = np.log(2.0)
    target[:, 3] = pred[:, 3] = np.log(1.0)
    target[:, 5] = 1.0
    pred[:, 4] = 1.0
    target[:, 7] = pred[:, 7] = 1.0
    metrics = mean_obb_regression_metrics(obb_regression_metric_sums(
        pred, target, mask, cell=0.2, stride=1, class_ids=classes,
        orientation_source="wisar", no_orientation_ids={2, 9, 13, 17, 18},
    ))
    assert metrics["yaw_count"] == 2
    assert np.isclose(metrics["yaw_abs_error_deg"], 90.0)


def test_class_aware_geodesic_yaw_loss_has_large_error_gradient() -> None:
    target = torch.zeros((1, 8, 1, 1))
    target[:, 5] = 1.0
    pred = target.clone().detach().requires_grad_(True)
    pred.data[:, 5] = -1.0
    pred.data[:, 4] = 1e-3  # near the hard 180-degree case
    loss = class_aware_yaw_geodesic_loss(
        pred, target, torch.ones((1, 1, 1, 1)),
        torch.zeros((1, 1, 1), dtype=torch.long),
    )
    loss.backward()
    assert loss.item() > 3.0
    assert torch.isfinite(pred.grad).all()
    assert pred.grad[:, 4].abs().item() > 0.1


def test_vertical_overlap_loss_rewards_exact_3d_interval() -> None:
    target = torch.zeros((1, 8, 1, 1))
    target[:, 6] = 1.0
    target[:, 7] = 1.5
    exact = vertical_overlap_loss(target, target, torch.ones((1, 1, 1, 1)))
    shifted = target.clone()
    shifted[:, 6] += 0.4
    wrong = vertical_overlap_loss(shifted, target, torch.ones((1, 1, 1, 1)))
    assert exact.item() < 1e-6
    assert wrong.item() > 0.3


def test_macro_yaw_loss_gives_rare_class_equal_weight() -> None:
    target = torch.zeros((1, 8, 1, 3))
    target[:, 5] = 1.0
    pred = target.clone()
    pred[0, 4, 0, 2] = 1.0
    pred[0, 5, 0, 2] = 0.0
    classes = torch.tensor([[[0, 0, 1]]])
    mask = torch.ones((1, 1, 1, 3))
    micro = class_aware_yaw_geodesic_loss(pred, target, mask, classes)
    macro = class_aware_yaw_geodesic_loss(
        pred, target, mask, classes, macro_average=True)
    assert macro > micro


def test_macro_vertical_loss_gives_rare_class_equal_weight() -> None:
    target = torch.zeros((1, 8, 1, 3))
    target[:, 7] = 1.0
    pred = target.clone()
    pred[0, 6, 0, 2] = 0.5
    classes = torch.tensor([[[0, 0, 1]]])
    mask = torch.ones((1, 1, 1, 3))
    micro = vertical_overlap_loss(pred, target, mask)
    macro = vertical_overlap_loss(
        pred, target, mask, classes, macro_average=True)
    assert macro > micro


def test_validation_reports_official_style_macro_yaw() -> None:
    target = torch.zeros((1, 8, 1, 3))
    target[:, 2] = np.log(2.0)
    target[:, 3] = np.log(1.0)
    target[:, 5] = 1.0
    target[:, 7] = 1.0
    pred = target.clone()
    pred[0, 5, 0, 2] = -1.0  # class 1: encoded 180 deg -> physical 90 deg
    classes = torch.tensor([[[0, 0, 1]]])
    mask = torch.ones((1, 1, 1, 3))
    acc = ValidationMetricAccumulator()
    zeros = torch.zeros((1, 1, 1, 3))
    acc.update(
        zeros, zeros, torch.ones_like(zeros), pred, target, mask,
        cell=0.1, stride=1, class_ids=classes, orientation_source="wisar",
    )
    _seg, obb = acc.compute()
    assert np.isclose(obb["yaw_abs_error_deg"], 30.0)
    assert np.isclose(obb["yaw_abs_error_deg_macro"], 45.0)


def test_wisar_decoder_preserves_submetre_boxes_without_changing_generic_floor() -> None:
    hm = torch.full((22, 4, 4), -20.0)
    hm[2, 1, 1] = 20.0
    reg = torch.zeros(8, 4, 4)
    reg[2, 1, 1] = np.log(0.3)
    reg[3, 1, 1] = np.log(0.2)
    wisar = decode_window(
        hm, reg, 0, 0, (0.0, 0.0), 0.2, 4, 0.5,
        orientation_source="wisar",
    )[0]
    generic = decode_window(hm, reg, 0, 0, (0.0, 0.0), 0.2, 4, 0.5)[0]
    assert np.isclose(wisar["L"], 0.3)
    assert np.isclose(wisar["W"], 0.2)
    assert np.isclose(generic["L"], 1.0)
    assert np.isclose(generic["W"], 1.0)


def test_class_residual_model_starts_from_shared_regression() -> None:
    model = build_bev_model("v1_hr_classreg", n_ch=3, base=8, num_classes=22)
    model.eval()
    assert torch.count_nonzero(model.reg_residual_head.weight) == 0
    assert torch.count_nonzero(model.reg_residual_head.bias) == 0
    with torch.no_grad():
        hm, class_reg, _seg = model(torch.randn(2, 3, 16, 16))
    assert class_reg.shape == (2, 22, 8, 16, 16)
    torch.testing.assert_close(class_reg[:, 0], class_reg[:, 21])
    selected = select_class_regression(class_reg, hm.argmax(dim=1))
    assert selected.shape == (2, 8, 16, 16)


def test_class_residual_decoder_uses_heatmap_class_plane() -> None:
    hm = torch.full((22, 4, 4), -20.0)
    hm[7, 1, 1] = 20.0
    reg = torch.zeros(22, 8, 4, 4)
    reg[:, 2] = np.log(1.0)
    reg[:, 3] = np.log(1.0)
    reg[:, 5] = 1.0
    reg[7, 2, 1, 1] = np.log(3.5)
    reg[7, 3, 1, 1] = np.log(1.7)
    det = decode_window(
        hm, reg, 0, 0, (0.0, 0.0), 0.2, 4, 0.5,
        orientation_source="wisar",
    )[0]
    assert det["class_id"] == 7
    assert np.isclose(det["L"], 3.5)
    assert np.isclose(det["W"], 1.7)


def test_wisar22_high_resolution_targets_and_class_weights(tmp_path) -> None:
    path = tmp_path / "wisar_000001.npz"
    boxes = np.asarray([
        [3.0, 3.0, 0.5, 2.0, 1.0, 1.0, 0.0],
        [5.0, 5.0, 0.5, 0.4, 0.3, 0.5, 0.0],
    ], np.float32)
    np.savez(
        path, channels=np.ones((1, 64, 64), np.float32),
        channel_names=np.asarray(["occ"]), origin=np.asarray([0.0, 0.0]),
        cell=np.float64(0.1), boxes_valid=boxes,
        boxes_pseudo=np.zeros((0, 7), np.float32),
        boxes_ignore=np.zeros((0, 7), np.float32),
        box_classes=np.asarray([0, 21], np.int16), source=np.asarray("wisar"),
        seg_mask=np.zeros((64, 64), np.uint8),
    )
    weights = np.ones(22, np.float32)
    weights[21] = 8.0
    dataset = BevCrops(
        [path], 0.1, 64, 1, 1.0, augment=True, deterministic=True,
        seg_target="rounded_box", num_classes=22, output_stride=1,
        class_sampling_weights=weights,
        copy_paste_prob=1.0, copy_paste_max=1, copy_paste_classes=(21,),
    )
    _crop, hm, reg, mask, *_ = dataset[0]
    assert hm.shape == (22, 64, 64)
    assert reg.shape == (8, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert hm[21].max() == 1
    assert mask.sum() >= 3


def test_dense_small_object_regression_adds_support_without_changing_heatmap(tmp_path) -> None:
    path = tmp_path / "wisar_dense.npz"
    boxes = np.asarray([[3.0, 3.0, 0.7, 0.8, 0.4, 0.6, np.pi / 6]], np.float32)
    np.savez(
        path, channels=np.ones((1, 32, 32), np.float32),
        channel_names=np.asarray(["occ"]), origin=np.asarray([0.0, 0.0]),
        cell=np.float64(0.25), boxes_valid=boxes,
        boxes_pseudo=np.zeros((0, 7), np.float32),
        boxes_ignore=np.zeros((0, 7), np.float32), box_classes=np.asarray([0], np.int16),
        source=np.asarray("wisar"), seg_mask=np.zeros((32, 32), np.uint8),
    )
    legacy = BevCrops([path], 0.25, 32, 1, 1.0, augment=False,
                      deterministic=True, seg_target="rounded_box", num_classes=22,
                      output_stride=1)
    dense = BevCrops([path], 0.25, 32, 1, 1.0, augment=False,
                     deterministic=True, seg_target="rounded_box", num_classes=22,
                     output_stride=1, reg_support_radius=1,
                     reg_support_max_size_m=1.5)
    _, hm_legacy, reg_legacy, mask_legacy, *_ = legacy[0]
    _, hm_dense, reg_dense, mask_dense, *_ = dense[0]
    torch.testing.assert_close(hm_dense, hm_legacy)
    assert mask_legacy.sum() == 1
    assert mask_dense.sum() == 5
    active = mask_dense[0] > 0
    centre = mask_legacy[0] > 0
    torch.testing.assert_close(reg_dense[4, active], reg_legacy[4, centre].expand(5))
    torch.testing.assert_close(reg_dense[5, active], reg_legacy[5, centre].expand(5))
    torch.testing.assert_close(reg_dense[6, active], torch.full((5,), 0.7))
    torch.testing.assert_close(reg_dense[7, active], torch.full((5,), 0.6))


def test_dense_regression_is_limited_to_small_objects(tmp_path) -> None:
    path = tmp_path / "wisar_large.npz"
    np.savez(
        path, channels=np.ones((1, 32, 32), np.float32),
        channel_names=np.asarray(["occ"]), origin=np.asarray([0.0, 0.0]),
        cell=np.float64(0.25),
        boxes_valid=np.asarray([[3.0, 3.0, 0.7, 4.0, 1.8, 1.6, 0.0]], np.float32),
        boxes_pseudo=np.zeros((0, 7), np.float32),
        boxes_ignore=np.zeros((0, 7), np.float32), box_classes=np.asarray([0], np.int16),
        source=np.asarray("wisar"), seg_mask=np.zeros((32, 32), np.uint8),
    )
    dataset = BevCrops([path], 0.25, 32, 1, 1.0, augment=False,
                       deterministic=True, seg_target="rounded_box", num_classes=22,
                       output_stride=1, reg_support_radius=1,
                       reg_support_max_size_m=1.5)
    _, _, _, mask, *_ = dataset[0]
    assert mask.sum() == 1
