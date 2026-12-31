# Copyright (c) 2026 Valentin Boussot
# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""``--output-format`` and ``--seed``: the run's own choices, each the ``--set`` it stands for."""

import json
from pathlib import Path

import pytest
from konfai_apps import app_repository as app_repository_module
from konfai_apps import cli
from konfai_apps.app_repository import apply_overrides, run_overrides
from konfai_apps.errors import AppRepositoryError
from ruamel.yaml import YAML

_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    classpath: Model:RegistrationNet\n"
    "    RegistrationNet:\n"
    "      iterations: 80\n"
    "  outputs_dataset:\n"
    "    DisplacementField:\n"
    "      OutputDataset:\n"
    "        dataset_filename: Transform:itktransform\n"
    "        group: Transform\n"
    "    Seg:\n"
    "      OutputDataset:\n"
    "        dataset_filename: ./Dataset:a:mha\n"
    "  manual_seed: 42\n"
)


def _config() -> dict:
    return YAML(typ="safe").load(_CONFIG)


def test_one_format_for_every_output_keeps_each_path_and_flag() -> None:
    assert run_overrides(_config(), ["omezarr"]) == [
        "Predictor.outputs_dataset.DisplacementField.OutputDataset.dataset_filename=Transform:omezarr",
        "Predictor.outputs_dataset.Seg.OutputDataset.dataset_filename=./Dataset:a:omezarr",
    ]


def test_a_format_for_one_output_and_a_pyramid_level() -> None:
    assert run_overrides(_config(), ["Seg=nii.gz", "DisplacementField=omezarr@1"]) == [
        "Predictor.outputs_dataset.Seg.OutputDataset.dataset_filename=./Dataset:a:nii.gz",
        "Predictor.outputs_dataset.DisplacementField.OutputDataset.dataset_filename=Transform:omezarr@1",
    ]


def test_the_seed() -> None:
    assert run_overrides(_config(), seed=7) == ["Predictor.manual_seed=7"]
    assert run_overrides({"Trainer": {"manual_seed": 1}}, seed=3) == ["Trainer.manual_seed=3"]
    assert run_overrides(_config()) == []


@pytest.mark.parametrize(
    ("patch", "overrides"),
    [
        ({"patch_size": [0, 0, 0], "mode": "resample"}, ["Predictor.Dataset.Patch.mode=whole"]),
        ({"patch_size": [0, 0, 0]}, []),  # cut into patches, at the image's own resolution
        ({"patch_size": [96, 96, 96], "mode": "tile"}, []),
        (None, []),
    ],
)
def test_no_downsample_holds_whole_what_the_app_would_coarsen(patch: dict | None, overrides: list[str]) -> None:
    config = {"Predictor": {"Dataset": {"Patch": patch}}}
    assert run_overrides(config, no_downsample=True) == overrides
    assert run_overrides(config) == []


@pytest.mark.parametrize("root", ["Predictor", "Trainer"])
def test_the_seed_applies_to_a_config_that_leaves_manual_seed_to_its_default(root: str) -> None:
    config = {root: {"Model": {"classpath": "Model:Net", "Net": {}}}}
    apply_overrides(config, run_overrides(config, seed=7), lambda config: None)
    assert config[root]["manual_seed"] == 7
    with pytest.raises(AppRepositoryError, match="does not exist"):  # the one root key a config may omit
        apply_overrides(config, [f"{root}.other_seed=7"], lambda config: None)


def test_a_format_for_every_output_of_an_app_that_writes_none_is_refused() -> None:
    with pytest.raises(AppRepositoryError, match="no output file"):
        run_overrides({"Predictor": {"Model": {"classpath": "Model:Net", "Net": {}}}}, ["omezarr"])


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("omezar", "Did you mean 'omezarr'"),
        ("memory", "not a format KonfAI writes"),
        ("Sge=mha", "Did you mean 'Seg'"),
        ("Moved=mha", "DisplacementField, Seg"),
    ],
)
def test_a_format_or_an_output_the_app_cannot_write_is_refused(spec: str, message: str) -> None:
    with pytest.raises(AppRepositoryError) as raised:
        run_overrides(_config(), [spec])
    assert message in str(raised.value)


def test_they_resolve_as_any_other_set_does() -> None:
    config = _config()
    apply_overrides(config, run_overrides(config, ["omezarr"], seed=5), lambda config: None)
    output = config["Predictor"]["outputs_dataset"]["DisplacementField"]["OutputDataset"]
    assert output["dataset_filename"] == "Transform:omezarr" and output["exact_format"] is True
    assert config["Predictor"]["manual_seed"] == 5


def test_they_come_after_the_run_s_own_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "repo" / "Engine"
    root.mkdir(parents=True)
    manifest = {"display_name": "E", "description": "d", "short_description": "d", "tta": 0, "mc_dropout": 0}
    (root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "Prediction.yml").write_text(_CONFIG, encoding="utf-8")
    overrides = cli._with_run_options(str(root), None, "Prediction.yml", ["iterations=3"], ["Seg=mha"], 9)
    assert overrides == [
        "iterations=3",
        "Predictor.manual_seed=9",
        "Predictor.outputs_dataset.Seg.OutputDataset.dataset_filename=./Dataset:a:mha",
    ]
    assert cli._with_run_options(str(root), None, "Prediction.yml", None, None, None) is None


@pytest.mark.parametrize(
    ("shipped", "app", "given", "held"),
    [
        ("tile", "Engine", ["Predictor.Dataset.Patch.mode=resample"], True),
        ("tile", "Engine#coarse", None, True),  # the preset's
        ("tile", "Engine#coarse", ["Predictor.Dataset.Patch.mode=tile"], False),  # the run's own wins
        ("resample", "Engine", ["Predictor.Dataset.Patch.mode=tile"], False),
        ("resample", "Engine", ["iterations=3"], True),
    ],
)
def test_no_downsample_reads_the_mode_the_run_would_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shipped: str, app: str, given: list[str] | None, held: bool
) -> None:
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "repo" / "Engine"
    root.mkdir(parents=True)
    manifest = {"display_name": "E", "description": "d", "short_description": "d", "tta": 0, "mc_dropout": 0}
    manifest["presets"] = {"coarse": {"set": ["Predictor.Dataset.Patch.mode=resample"]}}
    (root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    patch = f"  Dataset:\n    Patch:\n      patch_size: [0, 0, 0]\n      mode: {shipped}\n"
    (root / "Prediction.yml").write_text(_CONFIG.replace("Predictor:\n", "Predictor:\n" + patch, 1), encoding="utf-8")
    overrides = cli._with_run_options(
        str(root.with_name(app)), None, "Prediction.yml", given, None, None, no_downsample=True
    )
    assert overrides == [*(given or []), *(["Predictor.Dataset.Patch.mode=whole"] if held else [])]


@pytest.mark.parametrize(("uncertainty", "held"), [(False, False), (True, True)])
def test_no_downsample_reads_the_config_an_uncertainty_run_installs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, uncertainty: bool, held: bool
) -> None:
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "repo" / "Engine"
    root.mkdir(parents=True)
    manifest = {"display_name": "E", "description": "d", "short_description": "d", "tta": 0, "mc_dropout": 0}
    (root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name, mode in (("Prediction.yml", "tile"), ("Prediction_uncertainty.yml", "resample")):
        patch = f"  Dataset:\n    Patch:\n      patch_size: [0, 0, 0]\n      mode: {mode}\n"
        (root / name).write_text(_CONFIG.replace("Predictor:\n", "Predictor:\n" + patch, 1), encoding="utf-8")
    overrides = cli._with_run_options(
        str(root), None, "Prediction.yml", None, None, None, no_downsample=True, uncertainty=uncertainty
    )
    assert overrides == (["Predictor.Dataset.Patch.mode=whole"] if held else [])


def test_a_config_named_by_its_path_in_the_app_takes_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--prediction-file configs/Alternate.yml is the file a run reads: its outputs take --output-format."""
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "repo" / "Engine"
    (root / "configs").mkdir(parents=True)
    manifest = {"display_name": "E", "description": "d", "short_description": "d", "tta": 0, "mc_dropout": 0}
    (root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "configs" / "Alternate.yml").write_text(_CONFIG, encoding="utf-8")
    overrides = cli._with_run_options(str(root), None, "configs/Alternate.yml", None, ["Seg=mha"], None)
    assert overrides == ["Predictor.outputs_dataset.Seg.OutputDataset.dataset_filename=./Dataset:a:mha"]


def test_they_are_read_off_the_refreshed_config_under_force_update(monkeypatch: pytest.MonkeyPatch) -> None:
    """--force-update refreshes the app before the run: --seed is checked against that config, not the cached one."""
    import sys

    asked: list[bool] = []

    def resolve(app: str, force_update: bool) -> None:
        asked.append(force_update)
        raise AppRepositoryError("resolved")

    monkeypatch.setattr(cli, "get_app_repository_info", resolve)
    monkeypatch.setattr(
        sys, "argv", ["konfai-apps", "infer", "org/repo:App", "-i", "x.mha", "--force-update", "--seed", "3"]
    )
    with pytest.raises(SystemExit):
        cli.main_apps()
    assert asked == [True]


def test_an_ensemble_reduces_with_the_operator_a_named_parameter_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    root = tmp_path / "repo" / "Engine"
    root.mkdir(parents=True)
    manifest = {"display_name": "E", "description": "d", "short_description": "d", "tta": 0, "mc_dropout": 0}
    manifest["parameters"] = {"reducer": "Predictor.combine"}
    (root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "Prediction.yml").write_text(_CONFIG.replace("Predictor:\n", "Predictor:\n  combine: Mean\n", 1))
    assert cli._combine_of([str(root)], None, "Prediction.yml", ["reducer=Median"]) == "Median"
