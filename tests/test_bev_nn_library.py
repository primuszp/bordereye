"""Fast contract tests for the reusable BEV NN library."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from bordereye.ml.bev.core.data import (
    BevCrops, WarmupThenPlateau, _draw_seg_box, batch_seg_loss,
)
from bordereye.ml.bev.core.footprint_masks import fp_seg_close
from bordereye.ml.bev.core.footprint_targets import (
    build_incomplete_supervision,
    oriented_rounded_rect_mask,
)
from bordereye.ml.bev.core.inference import match_detections_one_to_one
from bordereye.ml.bev.core.losses import weighted_seg_dice, weighted_seg_tversky
from bordereye.ml.bev.core.metrics import (
    incomplete_segmentation_counts,
    incomplete_segmentation_metrics,
    mean_obb_regression_metrics,
    obb_regression_metric_sums,
)
from bordereye.ml.bev.core.model_factory import build_bev_model
from bordereye.ml.bev.core.nn_contract import REG_DIM, STRIDE, cue_indices
from bordereye.ml.bev.evaluation import average_precision_from_ranked
from bordereye.ml.bev.predict import BevPrediction, BevPredictor
from bordereye.ml.bev.training.checkpointing import checkpoint_score


class ModelContractTests(unittest.TestCase):
    def test_zero_length_warmup_preserves_requested_learning_rate(self):
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = AdamW([parameter], lr=1e-5)
        WarmupThenPlateau(optimizer, warmup_epochs=0)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-5)

    def test_high_level_predictor_owns_checkpoint_normalization_and_outputs(self):
        model = build_bev_model("v1", 1, reg_gate=False)
        checkpoint = {
            "model": model.state_dict(),
            "n_ch": 1,
            "channel_names": ["ground_occ"],
            "ch_scale": np.ones(1, np.float32),
            "cell": 0.2,
            "arch": "v1",
            "reg_gate": False,
            "norm_config": {"mode": "physical"},
            "args": {},
        }
        predictor = BevPredictor(checkpoint, device="cpu", channel_names=("ground_occ",))
        prediction = predictor.predict(
            np.zeros((1, 32, 32), np.float32),
            confidence=1.0,
            window=32,
            overlap=8,
        )

        self.assertIsInstance(prediction, BevPrediction)
        self.assertEqual(prediction.detections, [])
        self.assertEqual(prediction.heatmap.shape, (16, 16))
        self.assertEqual(prediction.segmentation.shape, (16, 16))
        self.assertNotIn("model", predictor.checkpoint)
        with self.assertRaisesRegex(ValueError, "schema"):
            predictor.predict(
                np.zeros((1, 32, 32), np.float32),
                channel_names=("wrong",),
                window=32,
                overlap=8,
            )

    def test_all_point_average_precision(self):
        ap = average_precision_from_ranked([(0.9, True), (0.8, False), (0.7, True)], gt_count=2)
        self.assertAlmostEqual(ap, 5.0 / 6.0, places=6)
        self.assertEqual(average_precision_from_ranked([], gt_count=2), 0.0)

    def test_gt_match_takes_precedence_over_ignore_region(self):
        square = np.asarray([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        dets = [{"score": 0.9, "verts": square.copy()}]
        matched_gt, matched_det, matched_ignore = match_detections_one_to_one(
            dets, [square.copy()], [square.copy()], 0.3
        )
        self.assertAlmostEqual(float(matched_gt[0]), 1.0, places=6)
        self.assertAlmostEqual(float(matched_det[0]), 1.0, places=6)
        self.assertEqual(float(matched_ignore[0]), 0.0)

    def test_all_architectures_share_output_contract(self):
        x = torch.randn(2, 12, 64, 64)
        for arch, base in (("v1", 16), ("deep", 16)):
            with self.subTest(arch=arch):
                model = build_bev_model(arch, 12, base=base, cue_idx=(0, 1), reg_gate=True)
                hm, reg, seg = model(x)
                out_hw = 64 // STRIDE
                self.assertEqual(tuple(hm.shape), (2, 1, out_hw, out_hw))
                self.assertEqual(tuple(reg.shape), (2, REG_DIM, out_hw, out_hw))
                self.assertEqual(tuple(seg.shape), (2, 1, out_hw, out_hw))
                (hm.mean() + reg.mean() + seg.mean()).backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_v18_cues_include_width_hole(self):
        names = ("ground_shadow", "veh_width_hole", "veh_h_span", "noise")
        self.assertEqual(cue_indices(names), (0, 1, 2))

    def test_factory_rejects_invalid_contracts(self):
        with self.assertRaisesRegex(ValueError, "n_ch"):
            build_bev_model("deep", 0)
        with self.assertRaisesRegex(ValueError, "cue_idx"):
            build_bev_model("deep", 3, cue_idx=(0, 3))
        with self.assertRaisesRegex(ValueError, "divisible by 8"):
            build_bev_model("deep", 3, base=10)

    def test_composite_checkpoint_prefers_better_geometry(self):
        args = SimpleNamespace(
            checkpoint_metric="footprint_composite",
            checkpoint_seg_lf_weight=0.25,
            checkpoint_center_weight=0.1,
            checkpoint_yaw_weight=0.05,
            checkpoint_bev_iou_weight=0.15,
            checkpoint_3d_iou_weight=0.1,
            checkpoint_observed_recall_weight=0.1,
            checkpoint_outside_weight=0.15,
        )
        footprint_good = {"observed_recall": 1.0, "outside_allowed_fraction": 0.0}
        footprint_bad = {"observed_recall": 0.5, "outside_allowed_fraction": 0.4}
        obb_good = {"center_error_m": 0.1, "yaw_abs_error_deg": 2, "bev_iou": 0.9, "iou3d": 0.8}
        obb_bad = {"center_error_m": 1.0, "yaw_abs_error_deg": 35, "bev_iou": 0.2, "iou3d": 0.1}
        good = checkpoint_score(
            args, 0.5, float("nan"), footprint_good, obb_good, has_detection_metric=True
        )
        bad = checkpoint_score(
            args, 0.5, float("nan"), footprint_bad, obb_bad, has_detection_metric=True
        )
        self.assertLess(good, bad)


class DataContractTests(unittest.TestCase):
    def test_full_coverage_expands_short_epoch(self):
        paths = [f"tile_{i}.npz" for i in range(7)]
        ds = BevCrops(
            paths, cell=0.2, crop=32, n_crops=3, pos_frac=0.5, augment=False, full_coverage=True
        )
        self.assertEqual(len(ds), len(paths))
        ds.set_epoch(0)
        visited = {ds._choose_tile_index(None, i) for i in range(len(ds))}
        self.assertEqual(visited, set(range(len(paths))))

    def test_schema_drift_fails_with_actionable_error(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.npz"
            np.savez(
                path,
                channels=np.zeros((1, 8, 8), np.float32),
                channel_names=np.asarray(["old_channel"]),
            )
            ds = BevCrops(
                [path],
                cell=0.2,
                crop=8,
                n_crops=1,
                pos_frac=0.5,
                augment=False,
                stored_channel_names=("expected_channel",),
            )
            with self.assertRaisesRegex(ValueError, "schema changed after startup"):
                ds._load(0)

    def test_spawned_workers_accept_pre_upgrade_dataset_state(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.npz"
            shape = (32, 32)
            np.savez(
                path,
                channels=np.ones((1, *shape), np.float32),
                channel_names=np.asarray(["ground_occ"]),
                origin=np.asarray([0.0, 0.0]),
                cell=np.float32(0.2),
                boxes_valid=np.zeros((0, 7), np.float32),
                boxes_pseudo=np.zeros((0, 7), np.float32),
                boxes_ignore=np.zeros((0, 7), np.float32),
                seg_mask=np.zeros(shape, np.uint8),
                source=np.str_("smoke"),
            )
            ds = BevCrops(
                [path],
                cell=0.2,
                crop=16,
                n_crops=2,
                pos_frac=0.0,
                augment=False,
                channel_subset=(0,),
                stored_channel_names=("ground_occ",),
            )
            # Reproduce a Dataset pickled before these attributes existed.
            del ds.stored_channel_names
            del ds.selected_channel_names
            batches = list(DataLoader(ds, batch_size=1, num_workers=2))
            self.assertEqual(len(batches), 2)
            self.assertEqual(tuple(batches[0][0].shape), (1, 1, 16, 16))


class FootprintContractTests(unittest.TestCase):
    def test_seg_close_filters_small_components_without_changing_large_ones(self):
        mask = np.zeros((32, 32), np.uint8)
        mask[5:10, 5:10] = 1
        mask[25, 25] = 1
        closed = fp_seg_close(mask, cell=0.5)
        self.assertGreater(int(closed[5:10, 5:10].sum()), 0)
        self.assertEqual(int(closed[25, 25]), 0)

    def test_rounded_footprint_is_vehicle_sized_and_not_a_hard_box(self):
        rounded = oriented_rounded_rect_mask(
            (64, 64), 32, 32, 24, 10, 0.0, corner_radius_fraction=0.25
        )
        hard = oriented_rounded_rect_mask((64, 64), 32, 32, 24, 10, 0.0, corner_radius_fraction=0.0)
        self.assertGreater(int(rounded.sum()), 0)
        self.assertLess(int(rounded.sum()), int(hard.sum()))

    def test_unknown_allowed_pixels_are_not_background(self):
        observed = np.zeros((8, 8), bool)
        observed[3, 3] = True
        footprint = observed.copy()
        allowed = np.zeros((8, 8), bool)
        allowed[2:6, 2:6] = True
        sup = build_incomplete_supervision(observed, footprint, allowed)
        self.assertEqual(float(sup.weight[3, 3]), 1.0)
        self.assertEqual(float(sup.weight[2, 2]), 0.0)
        self.assertEqual(float(sup.weight[0, 0]), 1.0)

    def test_partial_metrics_do_not_count_inside_completion_as_false_positive(self):
        observed = np.zeros((8, 8), bool)
        observed[3, 3:5] = True
        allowed = np.zeros((8, 8), bool)
        allowed[2:6, 2:6] = True
        pred = allowed.copy()
        m = incomplete_segmentation_metrics(incomplete_segmentation_counts(pred, observed, allowed))
        self.assertEqual(m["observed_recall"], 1.0)
        self.assertEqual(m["obb_containment"], 1.0)
        self.assertEqual(m["outside_allowed_fraction"], 0.0)

    def test_soft_weights_are_applied_once_and_remain_finite(self):
        pred = torch.zeros((1, 1, 4, 4), requires_grad=True)
        target = torch.zeros_like(pred)
        target[:, :, 1:3, 1:3] = 1
        weight = torch.full_like(pred, 0.35)
        dice = weighted_seg_dice(pred, target, weight)
        tv = weighted_seg_tversky(pred, target, weight)
        (dice + tv).backward()
        self.assertTrue(torch.isfinite(dice + tv))
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_exact_3d_obb_prediction_has_unit_iou(self):
        target = torch.zeros((1, 8, 4, 4))
        target[0, :, 2, 2] = torch.tensor([0.25, 0.5, np.log(4.6), np.log(1.8), 0.0, 1.0, 1.0, 1.5])
        mask = torch.zeros((1, 1, 4, 4))
        mask[0, 0, 2, 2] = 1
        metrics = mean_obb_regression_metrics(
            obb_regression_metric_sums(target, target, mask, cell=0.2, stride=2)
        )
        self.assertAlmostEqual(metrics["center_error_m"], 0.0, places=6)
        self.assertAlmostEqual(metrics["bev_iou"], 1.0, places=5)
        self.assertAlmostEqual(metrics["iou3d"], 1.0, places=5)

    def test_pseudo_footprint_keeps_its_confidence_weight(self):
        seg = np.zeros((32, 32), np.float32)
        weight = np.ones((32, 32), np.float32)
        _draw_seg_box(seg, weight, 16, 16, 12, 6, 0.0, 0.35)
        self.assertGreater(int((seg > 0).sum()), 0)
        self.assertTrue(np.allclose(weight[seg > 0], 0.35))
        _draw_seg_box(seg, weight, 16, 16, 12, 6, 0.0, 1.0)
        self.assertTrue(np.allclose(weight[seg > 0], 1.0))

    def test_rounded_target_runs_through_model_and_loss(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tile.npz"
            shape = (32, 32)
            box = np.asarray([[3.2, 3.2, 4.6, 1.8, 20.0, 1.0, 1.5]], np.float32)
            np.savez(
                path,
                channels=np.ones((1, *shape), np.float32),
                channel_names=np.asarray(["ground_occ"]),
                origin=np.asarray([0.0, 0.0]),
                cell=np.float32(0.2),
                boxes_valid=box,
                boxes_pseudo=np.zeros((0, 7), np.float32),
                boxes_ignore=np.zeros((0, 7), np.float32),
                seg_mask=np.zeros(shape, np.uint8),
                source=np.str_("smoke"),
            )
            ds = BevCrops(
                [path],
                cell=0.2,
                crop=32,
                n_crops=1,
                pos_frac=1.0,
                augment=False,
                seg_target="rounded_box",
                stored_channel_names=("ground_occ",),
            )
            crop, _hm, _reg, _mask, ignore, seg, seg_w, _dw, sw = ds[0]
            model = build_bev_model("v1", 1, base=16)
            _phm, _preg, pseg = model(crop[None])
            loss = batch_seg_loss(
                pseg,
                seg[None],
                seg_w[None],
                ignore[None],
                sw[None],
                dice_weight=0.25,
                tversky_weight=0.5,
            )
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(seg.sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
