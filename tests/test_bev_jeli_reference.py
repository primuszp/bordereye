"""Golden-output check: the v20 weights must reproduce the stored Jeli run.

``output/bev_evidence/jeli/v20_best`` holds the box CSV produced by the shipped
the retained Git LFS v20 checkpoint on the Jeli ground/off-ground LAS pair. Re-running
the pipeline and comparing against that CSV exercises the whole chain — LAS
reading, DTM, HAG, BEV channel construction, sliding-window inference, decode
and rotated-box NMS — against a result recorded before any refactoring.

Marked ``slow``: it reads ~3.4 GB of LAS and takes over a minute. Run with
``pytest -m slow``; the default suite deselects it via ``-m "not slow"``.

The v19 evidence directory is deliberately not checked here: its log names
checkpoint ``all_sources_v19_footprint`` while the shipped ``bev_v19/final.pt``
is the seed-123 retained v19 checkpoint, so the two are different
weights and cannot agree exactly.
"""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from bordereye.paths import data_file, output_root, retained_checkpoint_path

pytestmark = pytest.mark.slow

# The stored run used a non-default score mode and confidence threshold; both
# are recoverable from its CSV (score == hm*(0.5+0.5*sc)*(0.5+0.5*so), and the
# weakest box has hm_score 0.256).
REFERENCE_SCORE_MODE = "hm_seg_center_obb"
REFERENCE_CONF = 0.25
# The reference ran on CUDA; re-running on CPU moves the last printed digit.
TOLERANCES = {
    "cx": 0.005, "cy": 0.005, "L": 0.01, "W": 0.01, "theta_deg": 0.05,
    "z": 0.02, "height": 0.02, "score": 0.005, "hm_score": 0.005,
    "seg_center_score": 0.005, "seg_obb_support": 0.005,
}


def _require(path: Path, what: str) -> Path:
    if not path.is_file():
        pytest.skip(f"{what} not present: {path}")
    return path


def test_v20_weights_reproduce_the_stored_jeli_boxes(tmp_path):
    reference_csv = _require(
        output_root() / "bev_evidence/jeli/v20_best/jeli_bev3_boxes.csv",
        "Jeli reference boxes",
    )
    weights = _require(retained_checkpoint_path("v20"), "v20 weights")
    ground = _require(data_file("jeli_ground.las"), "Jeli ground LAS")
    off_ground = _require(data_file("jeli_off_ground.las"), "Jeli off-ground LAS")

    subprocess.run(
        [
            sys.executable, "-m", "bordereye.ml.bev.workflow", "jeli",
            "--ground", str(ground), "--off-ground", str(off_ground),
            "--weights", str(weights), "--out", str(tmp_path), "--device", "cpu",
            "--decode-score-mode", REFERENCE_SCORE_MODE, "--conf", str(REFERENCE_CONF),
        ],
        check=True, capture_output=True, text=True,
    )

    expected = list(csv.DictReader(reference_csv.open()))
    actual = list(csv.DictReader((tmp_path / "jeli_bev_boxes.csv").open()))
    assert len(actual) == len(expected), (
        f"detection count changed: {len(expected)} -> {len(actual)}"
    )

    # Rows are score-ordered, so a positional comparison also pins the ranking.
    for index, (want, got) in enumerate(zip(expected, actual, strict=True)):
        for field, tolerance in TOLERANCES.items():
            delta = abs(float(got[field]) - float(want[field]))
            assert delta <= tolerance, (
                f"box {index + 1} field {field}: {want[field]} -> {got[field]} "
                f"(delta {delta:.4f} > {tolerance})"
            )
