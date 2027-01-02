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

"""Presets: ``APP#PRESET``, named lists of ``--set`` applied before the run's own."""

import json
import sys
from pathlib import Path

import pytest
from konfai_apps import app_repository as app_repository_module
from konfai_apps import cli
from konfai_apps.errors import AppRepositoryError
from konfai_apps.presets import Preset, read_presets, split_preset, user_presets_file, write_preset
from ruamel.yaml import YAML

_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    classpath: Model:RegistrationNet\n"
    "    RegistrationNet:\n"
    "      iterations: 80\n"
    "      grid_spacing: 6\n"
    "      stages: [coarse, fine]\n"
)

_PRESETS = {
    "composite": {"description": "Coarse then fine", "set": []},
    "coarse": {"description": "The coarse search alone", "set": ["stages=[coarse]"]},
    "fine_grid": {"description": "A finer grid, more steps", "set": ["grid_spacing=3", "iterations=150"]},
}


@pytest.fixture(autouse=True)
def _own_caches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A Hugging Face cache and a presets folder of the test's own."""
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("KONFAI_PRESETS_DIR", str(tmp_path / "presets"))
    app_repository_module._release_tag.cache_clear()


def _app(tmp_path: Path, presets: dict | None = None) -> Path:
    root = tmp_path / "repo" / "ConvexAdam"
    root.mkdir(parents=True)
    manifest = {"display_name": "ConvexAdam", "description": "d", "short_description": "d", "tta": 0, "mc_dropout": 0}
    if presets is not None:
        manifest["presets"] = presets
    (root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    (root / "Prediction.yml").write_text(_CONFIG, encoding="utf-8")
    return root


def _model(path: Path) -> dict:
    return YAML().load(path.read_text())["Predictor"]["Model"]["RegistrationNet"]


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        ("VBoussot/ImpactReg:ConvexAdam#composite", ("VBoussot/ImpactReg:ConvexAdam", "composite")),
        ("VBoussot/ImpactReg:ConvexAdam", ("VBoussot/ImpactReg:ConvexAdam", None)),
        ("host:8000:ConvexAdam#impact_cbct|secret", ("host:8000:ConvexAdam|secret", "impact_cbct")),
        ("VBoussot/ImpactReg@v1.2:ConvexAdam#impact-v2", ("VBoussot/ImpactReg@v1.2:ConvexAdam", "impact-v2")),
    ],
)
def test_a_reference_splits_into_its_app_and_its_preset(reference: str, expected: tuple) -> None:
    assert split_preset(reference) == expected


def test_an_existing_folder_with_a_hash_in_its_name_is_a_folder(tmp_path: Path) -> None:
    folder = tmp_path / "apps#2026"
    folder.mkdir()
    assert split_preset(str(folder)) == (str(folder), None)


@pytest.mark.parametrize("reference", ["repo:App#", "repo:App#two words", "repo:App#v1.0", "#composite"])
def test_a_malformed_preset_name_is_refused(reference: str) -> None:
    with pytest.raises(AppRepositoryError, match="names no preset"):
        split_preset(reference)


@pytest.mark.parametrize(
    "entries",
    [
        ["composite"],
        {"composite": {"set": "iterations=3"}},
        {"composite": {"set": ["iterations"]}},
        {"composite": {"set": [], "tiles": "no"}},
        {"two words": {"set": []}},
    ],
)
def test_a_preset_is_a_description_and_a_list_of_name_value(entries: object) -> None:
    with pytest.raises(AppRepositoryError):
        read_presets(entries, "app.json")


def test_a_preset_may_say_more_than_is_read_here() -> None:
    presets = read_presets({"composite": {"set": ["iterations=3"], "tuned_on": "a dataset"}}, "app.json")
    assert presets["composite"] == Preset("composite", "", ("iterations=3",))


def test_a_preset_may_never_run_in_tiles() -> None:
    presets = read_presets(
        {"rigid": {"description": "", "set": [], "tiles": False}, "bspline": {"set": []}}, "app.json"
    )
    assert presets["rigid"].tiles is False and presets["bspline"].tiles is True
    assert presets["rigid"].to_json() == {"description": "", "set": [], "tiles": False}
    assert "tiles" not in presets["bspline"].to_json()


def test_choosing_a_preset_shows_the_values_the_run_starts_from(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    info = app_repository_module.get_app_repository_info(f"{root}#fine_grid", False)
    assert info.get_preset() == Preset("fine_grid", "A finer grid, more steps", ("grid_spacing=3", "iterations=150"))
    values = info.get_parameters()["values"]
    assert values["grid_spacing"] == 3 and values["iterations"] == 150
    base = app_repository_module.get_app_repository_info(str(root), False)
    assert base.get_preset() is None and base.get_parameters()["values"]["grid_spacing"] == 6
    info.use_preset(None)  # back to the base config, as a UI's "base" entry does
    assert info.get_preset() is None and info.get_parameters()["values"]["grid_spacing"] == 6
    assert sorted(base.get_presets()) == ["coarse", "composite", "fine_grid"]


def test_an_unknown_preset_is_refused_with_the_app_s_presets(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    with pytest.raises(AppRepositoryError, match="Did you mean 'coarse'") as raised:
        app_repository_module.get_app_repository_info(f"{root}#corse", False)
    assert "coarse, composite, fine_grid" in str(raised.value)


def test_a_preset_that_no_longer_fits_its_app_is_refused_when_chosen(tmp_path: Path) -> None:
    root = _app(tmp_path, {"broken": {"description": "", "set": ["no_such_knob=1"]}})
    app_repository_module.get_app_repository_info(str(root), False)  # the app itself still runs
    with pytest.raises(AppRepositoryError, match="preset 'broken'"):
        app_repository_module.get_app_repository_info(f"{root}#broken", False)


def test_the_preset_comes_first_and_the_run_s_own_set_wins(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    info = app_repository_module.get_app_repository_info(f"{root}#fine_grid", False)
    config = tmp_path / "Prediction.yml"
    config.write_text(_CONFIG, encoding="utf-8")
    info._apply_config_overrides(str(config), ["iterations=200"])
    model = _model(config)
    assert model["grid_spacing"] == 3 and model["iterations"] == 200


def test_saving_a_preset_of_a_local_app_writes_its_app_json(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    info = app_repository_module.get_app_repository_info(str(root), False)
    written = info.save_preset("hippo", "Small crops", ["grid_spacing=3", "iterations=150", "grid_spacing=2"])
    assert written == root / "app.json"
    saved = json.loads(written.read_text())["presets"]["hippo"]
    assert saved == {"description": "Small crops", "set": ["iterations=150", "grid_spacing=2"]}  # the last one, once
    assert _model(root / "Prediction.yml")["grid_spacing"] == 6  # the base config is untouched
    with pytest.raises(AppRepositoryError, match="no_such_knob"):
        info.save_preset("bad", "", ["no_such_knob=1"])
    # each at its last position: a parent set again after its child is replayed after it
    written = info.save_preset("order", "", ["iterations=1", "grid_spacing=2", "iterations=3"])
    assert json.loads(written.read_text())["presets"]["order"]["set"] == ["grid_spacing=2", "iterations=3"]


def test_the_preset_save_command_starts_from_another_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _app(tmp_path, _PRESETS)
    # APP#PRESET is what the run starts from, as everywhere: the new preset is the next argument
    monkeypatch.setattr(
        sys, "argv", ["konfai-apps", "preset", "save", f"{root}#fine_grid", "mine", "--set", "iterations=90"]
    )
    cli.main_apps()
    saved = json.loads((root / "app.json").read_text())["presets"]
    assert saved["mine"]["set"] == ["grid_spacing=3", "iterations=90"]
    # no '#': from the base config
    monkeypatch.setattr(sys, "argv", ["konfai-apps", "preset", "save", str(root), "plain", "--set", "iterations=70"])
    cli.main_apps()
    assert json.loads((root / "app.json").read_text())["presets"]["plain"]["set"] == ["iterations=70"]
    # a name that is not one
    monkeypatch.setattr(sys, "argv", ["konfai-apps", "preset", "save", f"{root}#fine_grid", "x.y"])
    with pytest.raises(SystemExit):
        cli.main_apps()
    assert "x.y" not in json.loads((root / "app.json").read_text())["presets"]


def test_a_preset_saved_from_one_that_never_runs_in_tiles_does_not_either(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _app(tmp_path, {**_PRESETS, "whole": {"description": "", "set": ["stages=[coarse]"], "tiles": False}})
    monkeypatch.setattr(
        sys, "argv", ["konfai-apps", "preset", "save", f"{root}#whole", "mine", "--set", "iterations=90"]
    )
    cli.main_apps()
    assert json.loads((root / "app.json").read_text())["presets"]["mine"] == {
        "description": "",
        "set": ["stages=[coarse]", "iterations=90"],
        "tiles": False,
    }


def test_a_presets_file_that_is_not_a_json_object_is_refused_on_write_as_on_read(tmp_path: Path) -> None:
    for text in ("{not json", "[]"):
        (tmp_path / "ConvexAdam.json").write_text(text, encoding="utf-8")
        with pytest.raises(AppRepositoryError, match="JSON"):
            write_preset(tmp_path / "ConvexAdam.json", Preset("mine", "", ("iterations=90",)))
        assert (tmp_path / "ConvexAdam.json").read_text(encoding="utf-8") == text  # nothing overwritten


def test_a_preset_of_one_s_own_never_hides_a_published_one(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    own = tmp_path / "own.json"

    class WithOwnPresets(app_repository_module.LocalAppRepositoryFromDirectory):
        def _user_presets_file(self) -> Path:
            return own

    info = WithOwnPresets(root.parent, root.name)
    assert info.save_preset("mine", "", ["iterations=10"]) == own
    assert json.loads(own.read_text()) == {"mine": {"description": "", "set": ["iterations=10"]}}
    assert "mine" in info.get_presets() and "fine_grid" in info.get_presets()
    with pytest.raises(AppRepositoryError, match="publishes a preset 'coarse'"):
        info.save_preset("coarse", "", ["iterations=10"])
    own.write_text(json.dumps({"coarse": {"description": "", "set": []}}), encoding="utf-8")
    with pytest.raises(AppRepositoryError, match="never hides a published one"):
        info.get_presets()


def test_a_user_s_presets_of_a_hub_app_are_kept_by_repository_and_app(tmp_path: Path) -> None:
    assert (
        user_presets_file("VBoussot/ImpactReg", "ConvexAdam") == tmp_path / "presets/VBoussot/ImpactReg/ConvexAdam.json"
    )


def test_an_exported_preset_is_the_copy_s_base_and_its_presets_stay_behind(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    info = app_repository_module.get_app_repository_info(f"{root}#coarse", False)
    info.export_app(tmp_path / "export")
    assert _model(tmp_path / "export" / "Prediction.yml")["stages"] == ["coarse"]
    assert "presets" not in json.loads((tmp_path / "export" / "app.json").read_text())
    app_repository_module.get_app_repository_info(str(root), False).export_app(tmp_path / "plain")
    assert "presets" in json.loads((tmp_path / "plain" / "app.json").read_text())  # nothing baked: they travel


def test_show_lists_the_presets_and_marks_the_chosen_one(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    root = _app(tmp_path, _PRESETS)
    cli._show(f"{root}#coarse")
    out = capsys.readouterr().out
    assert "Presets: ConvexAdam#NAME" in out
    assert " *coarse  The coarse search alone" in out and "--set stages=[coarse]" in out
    assert "Parameters, after preset 'coarse'" in out


def test_a_server_allows_the_presets_of_the_apps_it_serves(monkeypatch: pytest.MonkeyPatch) -> None:
    app_server = pytest.importorskip("konfai_apps.app_server")
    from fastapi import HTTPException

    monkeypatch.setattr(app_server, "_APPS", ["VBoussot/ImpactReg:ConvexAdam"])
    app_server._require_configured_app("VBoussot/ImpactReg:ConvexAdam#coarse")
    with pytest.raises(HTTPException):
        app_server._require_configured_app("VBoussot/ImpactReg:FireANTs#coarse")


def test_a_remote_app_s_preset_travels_encoded_and_the_server_lists_its_presets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    urls: list[str] = []
    listing = {
        "app": "VBoussot/ImpactReg:ConvexAdam",
        "available": True,
        "has_capabilities": [True, False, False],
        "display_name": "ConvexAdam",
        "description": "d",
        "short_description": "d",
        "checkpoints_name": [],
        "checkpoints_name_available": [],
        "maximum_tta": 0,
        "mc_dropout": 0,
        "inputs": {},
        "outputs": {},
        "inputs_evaluations": {},
        "inputs_uncertainties": {},
        "task": "registration",
        "finetunable": False,
        "presets": _PRESETS,
    }

    class Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return listing

    def get(url: str, **_: object) -> Response:
        urls.append(url)
        return Response()

    monkeypatch.setattr(app_repository_module.requests, "get", get)
    info = app_repository_module.get_app_repository_info("host:8000:VBoussot/ImpactReg:ConvexAdam#coarse", False)
    assert info.get_preset() == Preset("coarse", "The coarse search alone", ("stages=[coarse]",))
    assert urls == ["http://host:8000/repo_apps/VBoussot/ImpactReg:ConvexAdam"]


def test_a_run_records_what_it_ran(tmp_path: Path) -> None:
    root = _app(tmp_path, _PRESETS)
    chosen = app_repository_module.get_app_repository_info(f"{root}#fine_grid", False)
    record = chosen.record(["iterations=200"])
    assert record["app"] == str(root) and record["revision"] is None and record["preset"] == "fine_grid"
    assert record["set"] == ["grid_spacing=3", "iterations=150", "iterations=200"]  # in the order applied


@pytest.mark.parametrize("cache", ["hub", "snapshots/hub"])
def test_a_hub_app_s_revision_is_the_snapshot_it_runs_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: str
) -> None:
    # The cache may lie under a folder named snapshots of its own.
    source = app_repository_module.LocalAppRepositoryFromHF
    info = object.__new__(source)
    info._repo_id, info._app_name, info._force_update = "VBoussot/ImpactReg", "ConvexAdam", False
    snapshot = tmp_path / cache / "models--VBoussot--ImpactReg" / "snapshots" / "09d2a191" / "ConvexAdam" / "app.json"
    monkeypatch.setattr(source, "download", staticmethod(lambda *_: snapshot))
    info._settle()
    assert info.get_revision() == "09d2a191"


def test_list_shows_each_app_s_presets(capsys: pytest.CaptureFixture) -> None:
    cli.print_apps("konfai-apps", [("ConvexAdam", {"display_name": "ConvexAdam", "presets": _PRESETS}), ("Demons", {})])
    out = capsys.readouterr().out
    assert "#composite, #coarse, #fine_grid" in out and "NAME#PRESET runs a preset" in out


@pytest.mark.parametrize(
    "name",
    [
        "Predictor.manual_seed",
        "Predictor.Dataset.batch_size",
        "Predictor..Dataset.batch_size",
        "Predictor.outputs_dataset.x",
        "Predictor.",
    ],
)
def test_a_preset_sets_no_seed_data_or_output(tmp_path: Path, name: str) -> None:
    """A preset is a set of method parameters, so one preset gives one result whatever the run's own choices."""
    info = app_repository_module.get_app_repository_info(str(_app(tmp_path, _PRESETS)), False)
    with pytest.raises(AppRepositoryError, match="the method's parameters"):
        info.save_preset("bad", "", [f"{name}=7"])
    # a fully qualified method parameter is one
    assert info.save_preset("fine", "", ["Predictor.Model.RegistrationNet.iterations=7"]).is_file()


def test_a_preset_sets_a_parameter_the_app_declares_in_its_data(tmp_path: Path) -> None:
    """A stage's setting named in app.json's parameters is the method's: a preset sets it by its name,
    whose value is checked. Its path, its neighbors and a seed the app names stay refused."""
    root = _app(tmp_path)
    (root / "Prediction.yml").write_text(
        "Predictor:\n  Model:\n    classpath: Model:RegistrationNet\n    RegistrationNet: {iterations: 1}\n"
        "  Dataset:\n    Patch: {overlap: 10}\n",
        encoding="utf-8",
    )
    path = "Predictor.Dataset.Patch.overlap"
    manifest = json.loads((root / "app.json").read_text(encoding="utf-8"))
    (root / "app.json").write_text(
        json.dumps({**manifest, "parameters": {"overlap": path, "seed": "Predictor.manual_seed"}}), encoding="utf-8"
    )
    info = app_repository_module.get_app_repository_info(str(root), False)
    assert info.save_preset("wide", "", ["overlap=12"]).is_file()
    for override in (f"{path}=14", "Predictor.Dataset.Patch.patch_size=[1]", "seed=42"):
        with pytest.raises(AppRepositoryError, match="the method's parameters"):
            info.save_preset("bad", "", [override])


def test_a_preset_may_make_the_model_s_block_before_setting_one_of_its_parameters(tmp_path: Path) -> None:
    """A preset's names resolve against the config its earlier entries leave, as the run applies them."""
    root = _app(tmp_path)
    (root / "Prediction.yml").write_text(
        "Predictor:\n  Model:\n    classpath: Model:RegistrationNet\n", encoding="utf-8"
    )
    info = app_repository_module.get_app_repository_info(str(root), False)
    block = "Predictor.Model={classpath: 'Model:RegistrationNet', RegistrationNet: {iterations: 1}}"
    assert info.save_preset("made", "", [block, "iterations=2"]).is_file()
    info.use_preset("made", read_model=False)
