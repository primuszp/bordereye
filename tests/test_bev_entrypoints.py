"""Smoke tests for BEV entry points and the canonical channel contract."""

from __future__ import annotations

import importlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from bordereye.ml.bev.core.inference import resolve_device
from bordereye.ml.bev.core.pseudo_obb import PseudoObbConfig, pseudo_obbs_from_segmentation
from bordereye.ml.bev.data.bev_channels import (
    GENERIC_V2_CHANNEL_NAMES,
    GENERIC_V2_MODEL_CHANNELS_12,
    WIDTH_HOLE_VERSION,
    build_generic_v2,
    width_gated_holes,
)
from bordereye.ml.bev.data.build_dataset import _build_dtm
from bordereye.ml.bev.data.selection import parse_csv_set, source_from_filename
from bordereye.ml.bev.data.wisar import mosaic_tiles


class EntrypointTests(unittest.TestCase):
    def test_auto_device_selects_fastest_available_backend(self):
        device = resolve_device("auto")
        if torch.cuda.is_available():
            self.assertEqual(device.type, "cuda")
        elif torch.backends.mps.is_available():
            self.assertEqual(device.type, "mps")
        else:
            self.assertEqual(device.type, "cpu")

    def test_shared_tile_selection_helpers(self):
        self.assertIsNone(parse_csv_set("all"))
        self.assertEqual(parse_csv_set("dales, yuto"), {"dales", "yuto"})
        self.assertEqual(source_from_filename("ply_5080_54400.npz"), "dales")
        self.assertEqual(source_from_filename("synthsparse_test_0001.npz"), "synthsparse")

    def test_real_source_dtm_builder(self):
        x, y = np.meshgrid(np.arange(4.0), np.arange(4.0))
        xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        dtm = _build_dtm(xyz, np.ones(len(xyz), dtype=bool), cell=1.0)
        self.assertIsNotNone(dtm)
        self.assertTrue(np.isfinite(dtm).all())
        self.assertIsNone(_build_dtm(xyz[:9], np.ones(9, dtype=bool), cell=1.0))

    def test_core_public_exports_resolve_from_real_modules(self):
        core = importlib.import_module("bordereye.ml.bev.core")
        for name in core.__all__:
            with self.subTest(name=name):
                self.assertIsNotNone(getattr(core, name))

    def test_real_workflows_import_from_library_bev(self):
        modules = (
            "bordereye.ml.bev.data.bev_dataset",
            "bordereye.ml.bev.data.build_dataset",
            "bordereye.ml.bev.data.wisar",
            "bordereye.ml.bev.label_editor.server",
            "bordereye.ml.bev.training.train_bev",
            "bordereye.ml.bev.evaluation",
            "bordereye.ml.bev.workflow",
        )
        for module in modules:
            with self.subTest(module=module):
                importlib.import_module(module)

    def test_channel_builder_emits_named_18_channel_contract(self):
        rng = np.random.default_rng(4)
        xy = rng.uniform(0, 8, size=(500, 2))
        z = rng.uniform(0, 2, size=500)
        xyz = np.column_stack((xy, z))
        channels, raster, names = build_generic_v2(xyz, z, 0.5, (0.0, 0.0, 8.0, 8.0))
        self.assertEqual(channels.shape, (18, *raster.shape))
        self.assertEqual(tuple(names), GENERIC_V2_CHANNEL_NAMES)
        self.assertEqual(
            GENERIC_V2_MODEL_CHANNELS_12,
            (
                "ground_occ",
                "ground_shadow",
                "ground_edt",
                "shadow_edt",
                "veh_width_hole",
                "veh_h_p05",
                "veh_h_p95",
                "veh_h_span",
                "veh_sobel",
                "veh_h_p95_hillshade_multi",
                "dtm_slope",
                "all_density",
            ),
        )
        self.assertTrue(np.isfinite(channels).all())
        width = channels[GENERIC_V2_CHANNEL_NAMES.index("veh_width_hole")]
        self.assertTrue(set(np.unique(width)).issubset({0.0, 1.0}))
        self.assertTrue(WIDTH_HOLE_VERSION)

    def test_channel_builder_directly_emits_checkpoint_subset(self):
        rng = np.random.default_rng(14)
        xy = rng.uniform(0, 8, size=(500, 2))
        z = rng.uniform(0, 2, size=500)
        xyz = np.column_stack((xy, z))
        full, raster, names = build_generic_v2(xyz, z, 0.5, (0.0, 0.0, 8.0, 8.0))
        subset, subset_raster, subset_names = build_generic_v2(
            xyz,
            z,
            0.5,
            (0.0, 0.0, 8.0, 8.0),
            channel_names=GENERIC_V2_MODEL_CHANNELS_12,
        )
        expected = full[[names.index(name) for name in GENERIC_V2_MODEL_CHANNELS_12]]
        self.assertEqual(subset.shape, (12, *raster.shape))
        self.assertEqual(tuple(subset_names), GENERIC_V2_MODEL_CHANNELS_12)
        self.assertEqual(subset_raster.shape, raster.shape)
        np.testing.assert_array_equal(subset, expected)

    def test_width_hole_keeps_complete_vehicle_scale_component(self):
        shadow = np.zeros((40, 40), np.uint8)
        shadow[10:22, 12:32] = 1  # 2.4 x 4.0 m at 20 cm
        shadow[2:5, 2:5] = 1  # too small
        selected = width_gated_holes(shadow, 0.2)
        self.assertTrue(np.all(selected[10:22, 12:32] == 1))
        self.assertTrue(np.all(selected[2:5, 2:5] == 0))

    def test_pseudo_obb_accepts_decoder_field_names(self):
        seg = np.zeros((32, 32), np.float32)
        seg[10:18, 8:24] = 1.0
        detections = [
            {
                "cx": 8.0,
                "cy": 9.0,
                "L": 8.0,
                "W": 4.0,
                "th": 0.0,
                "z": 1.0,
                "height": 1.5,
                "score": 0.9,
            }
        ]
        boxes = pseudo_obbs_from_segmentation(
            seg,
            detections,
            np.zeros(2),
            0.5,
            cfg=PseudoObbConfig(min_area_m2=0.5),
        )
        self.assertEqual(len(boxes), 1)
        self.assertGreater(boxes[0]["length"], boxes[0]["width"])

    def test_wisar_mosaic_retains_frame_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for index in range(2):
                path = root / f"wisar_000043_{index:02d}.npz"
                np.savez_compressed(
                    path,
                    channels=np.zeros((18, 8, 8), np.float32),
                    channel_names=np.asarray(GENERIC_V2_CHANNEL_NAMES),
                    cell=np.float64(0.2),
                    origin=np.zeros(2),
                    shape=np.asarray((8, 8)),
                    seg_mask=np.zeros((8, 8), np.uint8),
                    fp_mask=np.zeros((8, 8), np.uint8),
                    boxes_valid=np.zeros((0, 7), np.float32),
                    source_frame=np.asarray("000043"),
                )
                paths.append(path)
            mosaic_tiles(paths, root / "mosaic", grid=2, split="train")
            with np.load(root / "mosaic/train/wisar_m00000.npz", allow_pickle=False) as data:
                self.assertEqual(data["channels"].shape[0], 18)
                self.assertEqual(data["source_frames"].tolist(), ["000043", "000043"])


if __name__ == "__main__":
    unittest.main()
