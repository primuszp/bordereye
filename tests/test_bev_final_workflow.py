from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

import pytest

from bordereye.ml.bev import workflow
from bordereye.ml.bev.data import paths as bev_paths
from bordereye.ml.bev.data.paths import dataset_root, library_root, project_root, user_data_root
from bordereye.paths import resolve_checkpoint_path, retained_checkpoint_path


def test_retained_model_manifest_has_continuation_baselines():
    manifest_path = project_root() / "models" / "checkpoints.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifacts = {item["id"]: item for item in manifest["artifacts"]}
    assert set(artifacts) == {
        "bev_v19_bootstrap_v18",
        "bev_v19_final",
        "bev_v20_bootstrap",
        "bev_vehicle_12ch_v20_best",
    }
    assert artifacts["bev_vehicle_12ch_v20_best"]["input_channels"] == 12
    assert all(len(item["sha256"]) == 64 for item in artifacts.values())


def test_v19_v20_aliases_resolve_to_repository_lfs_checkpoints():
    assert resolve_checkpoint_path("v19") == retained_checkpoint_path("bev_v19_final")
    assert resolve_checkpoint_path("v19-bootstrap") == retained_checkpoint_path(
        "bev_v19_bootstrap_v18"
    )
    assert resolve_checkpoint_path("v20") == retained_checkpoint_path(
        "bev_vehicle_12ch_v20_best"
    )
    assert resolve_checkpoint_path("v20-bootstrap") == retained_checkpoint_path(
        "bev_v20_bootstrap"
    )
    assert "OneDrive" not in str(resolve_checkpoint_path("v20"))


def test_dataset_default_uses_the_per_user_data_root_in_a_clean_checkout():
    with (patch.dict(os.environ, {"BORDEREYE_BEV_DATASET_DIR": ""}),
          patch.object(bev_paths, "_source_data", return_value=None)):
        expected = user_data_root() / "datasets" / "bev_dataset_v7"
        assert dataset_root() == expected


def test_project_root_supports_the_standalone_repository_layout():
    assert project_root() == library_root()


def test_installed_layout_uses_user_data_home_for_large_dataset():
    with TemporaryDirectory() as directory:
        data_home = Path(directory) / "assets"
        missing_library = Path(directory) / "site-packages"
        with (
            patch.dict(
                os.environ,
                {"BORDEREYE_DATA_HOME": str(data_home), "BORDEREYE_BEV_DATASET_DIR": ""},
            ),
            patch.object(bev_paths, "library_root", return_value=missing_library),
            patch.object(bev_paths, "derived_root", return_value=missing_library / "derived"),
        ):
            assert user_data_root() == data_home.resolve()
            assert dataset_root() == data_home.resolve() / "datasets" / "bev_dataset_v7"


def test_dataset_contract_is_complete():
    configured = os.environ.get("BORDEREYE_BEV_DATASET_DIR", "").strip()
    if not configured:
        pytest.skip("full BEV dataset is an external integration-test dependency")
    root = Path(configured)
    assert sum(1 for _ in (root / "train").glob("*.npz")) == 1322
    assert sum(1 for _ in (root / "test").glob("*.npz")) == 186
    assert sum(1 for _ in (root / "_edits").rglob("*.npz")) == 253
    assert sum(1 for _ in (root / "tile_manifest.csv").open()) == 1509


def test_workflow_forwards_explicit_arguments_without_mutating_sys_argv():
    received = []

    def probe(args):
        received.append(list(args))

    with patch.dict(workflow.COMMANDS, {"probe": probe}):
        workflow.run("probe", ["--device", "cpu"])
        workflow.main(["probe", "--source", "wisar"])

    assert received == [["--device", "cpu"], ["--source", "wisar"]]


def test_workflow_is_version_independent():
    assert set(workflow.COMMANDS) == {"train", "evaluate", "jeli", "detect"}


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_workflow_help_succeeds(flag, capsys):
    workflow.main([flag])
    assert "train | evaluate | jeli | detect" in capsys.readouterr().out


def test_evaluation_forwards_only_explicit_weights_and_options():
    calls = []
    fake = ModuleType("bordereye.ml.bev.evaluation")
    fake.main = lambda args: calls.append(list(args))

    with patch.dict(sys.modules, {fake.__name__: fake}):
        workflow.evaluate(["--weights", "model.pt", "--device", "cpu"])

    assert calls == [["--weights", "model.pt", "--device", "cpu"]]


def test_jeli_forwards_only_explicit_weights_and_options():
    calls = []
    fake = ModuleType("bordereye.ml.bev.jeli")
    fake.main = lambda args: calls.append(list(args))

    with patch.dict(sys.modules, {fake.__name__: fake}):
        workflow.jeli(["--weights", "model.pt", "--device", "cpu"])

    assert calls == [["--weights", "model.pt", "--device", "cpu"]]


def test_training_forwards_explicit_recipe_arguments():
    calls = []
    fake = ModuleType("bordereye.ml.bev.training.train_bev")
    fake.main = lambda args: calls.append(list(args))

    with patch.dict(sys.modules, {fake.__name__: fake}):
        workflow.train(["--config", "recipe.json", "--resume", "model.pt"])

    assert calls == [["--config", "recipe.json", "--resume", "model.pt"]]
