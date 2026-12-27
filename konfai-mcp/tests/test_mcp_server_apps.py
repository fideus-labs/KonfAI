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

import asyncio
import hashlib
import json
import re
import sys
from collections.abc import Callable
from fnmatch import fnmatch
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import fastmcp
import pytest
import torch

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from konfai_mcp.server_apps import AppService  # noqa: E402
from konfai_mcp.workspace import WorkspaceLayout  # noqa: E402

#: A Prediction.yml writing the group ``sCT``, the output :func:`_write_local_app` declares.
_WRITES_SCT = "Predictor:\n  outputs_dataset:\n    Head:\n      OutputDataset:\n        group: sCT\n"


def _write_local_app(root: Path, name: str = "TinyLocalApp") -> Path:
    """Create a minimal, offline-resolvable local app bundle and return its folder path."""
    app_dir = root / name
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Tiny Local",
                "description": "Local synthesis app for MCP tests",
                "short_description": "tiny local",
                "task": "synthesis",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["tiny.safetensors"],
                "inputs": {"Volume_0": {"display_name": "MR", "volume_type": "VOLUME", "required": True}},
                "outputs": {"sCT": {"display_name": "sCT", "volume_type": "VOLUME", "required": True}},
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "tiny.safetensors").write_bytes(b"")
    # A train config makes the app finetunable (run_resume warm-starts from Config.yml).
    (app_dir / "Config.yml").write_text("Trainer: {}\n", encoding="utf-8")
    return app_dir


def _service(tmp_path: Path, default_catalog: list[str] | None = None) -> AppService:
    layout = WorkspaceLayout(tmp_path / "workspaces")
    if default_catalog is None:
        return AppService(workspace_layout=layout)
    default_path = tmp_path / "default_catalog.json"
    default_path.write_text(json.dumps({"apps": default_catalog}), encoding="utf-8")
    return AppService(workspace_layout=layout, default_catalog_path=default_path)


def test_describe_app_hands_the_model_text_and_label_names(tmp_path: Path) -> None:
    """An app.json is written for a viewer: HTML descriptions, a colour per label. A model reads neither."""
    app_dir = _write_local_app(tmp_path)
    manifest = json.loads((app_dir / "app.json").read_text(encoding="utf-8"))
    cite = "<br><br><b>How to cite:</b><br><cite>J. Doe, <i>A Title</i>, 2023.</cite>"
    manifest["short_description"] = (
        "<b>Description:</b><br>Adaptation of <a href='https://example.org/ts'>TotalSeg</a> at <b>3 mm</b>, CT &amp; MR."
        + cite
    )
    manifest["description"] = "<b>Capabilities:</b><br>\u2022 118 structures" + cite
    manifest["terminology"] = {"1": {"name": "spleen", "color": "#4B79EA"}, "2": {"name": "liver", "color": "#A8EA4B"}}
    (app_dir / "app.json").write_text(json.dumps(manifest), encoding="utf-8")

    payload = _service(tmp_path).describe_app(str(app_dir))

    # the reference stays in the description, which is where the short one would have repeated it
    assert (
        payload["short_description"] == "Description: Adaptation of TotalSeg (https://example.org/ts) at 3 mm, CT & MR."
    )
    assert payload["description"] == "Capabilities: \u2022 118 structures How to cite: J. Doe, A Title, 2023."
    assert payload["terminology"] == {"1": "spleen", "2": "liver"}


def test_describe_app_reads_local_manifest(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    outputs = {"Head": {"OutputDataset": {"group": "sCT"}}}
    prediction = {"Dataset": {"Patch": {"patch_size": [1, 64, 64]}}, "outputs_dataset": outputs}
    (app_dir / "Prediction.yml").write_text(json.dumps({"Predictor": prediction}), encoding="utf-8")
    payload = _service(tmp_path).describe_app(str(app_dir))

    assert payload["source"] == "local"
    assert payload["display_name"] == "Tiny Local"
    assert payload["short_description"] == "tiny local"
    assert payload["inputs"] == {"Volume_0": {"display_name": "MR", "volume_type": "VOLUME", "required": True}}
    assert payload["outputs"]["sCT"]["volume_type"] == "VOLUME"
    assert payload["capabilities"] == {"inference": True, "evaluation": False, "uncertainty": False}
    assert payload["checkpoints"] == ["tiny.safetensors"]
    assert payload["checkpoints_available"] == ["tiny.safetensors"]
    assert payload["patch_size"] == [1, 64, 64]
    assert payload["task"] == "synthesis"
    # The bundle ships a Config.yml, so it is finetunable and offers fine_tune_app.
    assert payload["finetunable"] is True
    # An inference-capable app routes forward to the run/tune tools instead of dead-ending.
    assert payload["next_actions"][0] == "run_app"
    assert "fine_tune_app" in payload["next_actions"]
    assert "fetch_app" in payload["next_actions"]  # the modify-then-run path stays offered


def test_describe_app_no_inference_routes_to_design(tmp_path: Path) -> None:
    """A bundle KonfAI cannot run for inference must route to design_config_strategy, not to a run tool."""
    app_dir = tmp_path / "no_inputs"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "No IO",
                "description": "bundle without declared inputs",
                "short_description": "no io",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["tiny.safetensors"],
                "inputs": {},
                "outputs": {},
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "tiny.safetensors").write_bytes(b"")

    payload = _service(tmp_path).describe_app(str(app_dir))
    assert payload["capabilities"]["inference"] is False
    assert "run_app" not in payload["next_actions"]
    assert "fetch_app" not in payload["next_actions"]
    assert "design_config_strategy" in payload["next_actions"]


def test_describe_app_marks_optional_input_not_required(tmp_path: Path) -> None:
    """An optional input reports required=False; the app runtime (not the manifest) supplies its fallback."""
    app_dir = tmp_path / "with_optional"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Masked Reg",
                "description": "Registration app with an optional mask",
                "short_description": "masked reg",
                "task": "registration",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["tiny.safetensors"],
                "inputs": {
                    "Fixed": {"display_name": "Fixed", "volume_type": "VOLUME", "required": True},
                    "Mask": {"display_name": "Mask", "volume_type": "SEGMENTATION", "required": False},
                },
                "outputs": {"Moved": {"display_name": "Moved", "volume_type": "VOLUME", "required": True}},
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "tiny.safetensors").write_bytes(b"")

    payload = _service(tmp_path).describe_app(str(app_dir))

    assert payload["inputs"]["Mask"]["required"] is False
    assert payload["inputs"]["Fixed"]["required"] is True
    assert payload["task"] == "registration"


def test_list_apps_override_with_local_path(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    result = _service(tmp_path).list_apps(repos=[str(app_dir)], include_summary=True)

    assert result["count"] == 1
    assert result["errors"] == []
    entry = result["apps"][0]
    assert entry["source"] == "local"
    assert entry["ref"] == str(app_dir)
    assert entry["display_name"] == "Tiny Local"
    assert entry["inputs"] == ["Volume_0"]
    assert entry["outputs"] == ["sCT"]


def test_classify_reference_shapes(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    classify = AppService._classify
    assert classify(str(app_dir)) == "local"
    assert classify("VBoussot/ImpactSynth") == "hf_repo"
    assert classify("VBoussot/ImpactSynth:MyApp") == "hf_app"
    assert classify("localhost:8000:MyApp") == "remote"
    assert classify("localhost:8000") == "remote_server"  # bare host:port = a server to enumerate
    assert classify("192.168.0.5:8080") == "remote_server"
    assert classify("https://gpu-box:8443:MyApp") == "remote"
    assert classify("https://gpu-box:8443|token") == "remote_server"
    assert classify("mysteryword") == "unknown"


def test_resolve_catalog_merges_default_workspace_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(tmp_path, default_catalog=["org/DefaultRepo"])

    workspace_path = service.workspace_layout.apps_catalog_path()
    workspace_path.parent.mkdir(parents=True, exist_ok=True)
    workspace_path.write_text(json.dumps({"apps": ["org/WorkspaceRepo", "org/DefaultRepo"]}), encoding="utf-8")

    env_path = tmp_path / "env_catalog.json"
    env_path.write_text(json.dumps({"apps": ["org/EnvRepo"]}), encoding="utf-8")
    monkeypatch.setenv("KONFAI_MCP_APP_CATALOG", str(env_path))

    refs, provenance = service.resolve_catalog()

    # default first, then workspace (dedup drops the repeated DefaultRepo), then env.
    assert refs == ["org/DefaultRepo", "org/WorkspaceRepo", "org/EnvRepo"]
    assert provenance["default"]["apps"] == ["org/DefaultRepo"]
    assert provenance["workspace"]["apps"] == ["org/WorkspaceRepo", "org/DefaultRepo"]
    assert provenance["env"]["exists"] is True


def test_register_and_unregister_roundtrip(tmp_path: Path) -> None:
    service = _service(tmp_path, default_catalog=[])
    path = service.workspace_layout.apps_catalog_path()

    added = service.register_app_source("org/MyRepo", allow_untrusted_code=True)
    assert added["added"] is True
    assert added["apps"] == ["org/MyRepo"]
    assert json.loads(path.read_text(encoding="utf-8"))["apps"] == ["org/MyRepo"]

    # idempotent
    again = service.register_app_source("org/MyRepo")
    assert again["added"] is False
    assert again["apps"] == ["org/MyRepo"]

    removed = service.unregister_app_source("org/MyRepo")
    assert removed["removed"] is True
    assert removed["apps"] == []
    assert json.loads(path.read_text(encoding="utf-8"))["apps"] == []


def test_a_source_is_accepted_once_and_its_apps_then_run_without_the_flag(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    service = _service(tmp_path, default_catalog=["org/Repo", "org/Other:One"])
    inputs = _dummy_inputs(tmp_path)

    # Adding a source accepts its code for every later run: the one moment the flag is asked for.
    with pytest.raises(ValueError, match="allow_untrusted_code=True"):
        service.register_app_source(str(app_dir))
    with pytest.raises(ValueError, match="no source of the catalogue"):
        service.prepare_action("infer", ref=str(app_dir), inputs=inputs)
    service.register_app_source(str(app_dir), allow_untrusted_code=True)
    assert service.prepare_action("infer", ref=str(app_dir), inputs=inputs)["kind"] == "infer"
    assert service._trusted(f"{app_dir}#Fast")
    # A remote server keeps its code on its own machine.
    assert service.register_app_source("localhost:8000")["added"] is True

    # A repository covers its apps at any branch, tag and preset; a source that is one app covers that app alone.
    for ref in ("org/Repo:App", "org/Repo@v1.9.0:App#Fast", "org/Other:One", "org/Other@main:One"):
        assert service._trusted(ref), ref
    # Anyone can open a pull request: its ref, and a commit id that may be one of its commits, are not the source's.
    for revision in ("refs/pr/1", "pr/1", "a1" * 20, "A1" * 20, "81fd", "x-1-g81fd1d6e"):
        assert not service._trusted(f"org/Repo@{revision}:App"), revision
    assert not service._trusted("org/Other@refs/pr/7:One#Fast")
    # Nothing is matched by prefix, and a copy of an accepted folder is another folder.
    copy = _write_local_app(tmp_path / "exported")
    for ref in ("org/Repo2:App", "org/Other:Two", "org/Other", "other/Repo:App", str(copy)):
        assert not service._trusted(ref), ref


def test_read_catalog_file_rejects_malformed(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid app catalog JSON"):
        AppService._read_catalog_file(bad_json)

    wrong_shape = tmp_path / "wrong.json"
    wrong_shape.write_text(json.dumps({"models": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a JSON object with an 'apps' list"):
        AppService._read_catalog_file(wrong_shape)


def test_missing_catalog_file_is_empty(tmp_path: Path) -> None:
    assert AppService._read_catalog_file(tmp_path / "does_not_exist.json") == []


def test_import_app_gates_local_and_rejects_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_dir = _write_local_app(tmp_path)
    service = _service(tmp_path)

    # A local/HF app copies + runs its code and pip-installs -> gated behind allow_untrusted_code.
    with pytest.raises(ValueError, match="allow_untrusted_code=True"):
        service.import_app(str(app_dir))

    # A remote server keeps its code remote and cannot be imported into the session.
    with pytest.raises(ValueError, match="Importing is only supported for local"):
        service.import_app("localhost:8000:MyApp", allow_untrusted_code=True)

    # With the gate confirmed, it dispatches to the spawn-subprocess import API (never in-process).
    calls: list[tuple[str, dict]] = []
    from konfai_mcp import runner as mcp_runner

    def _fake_subprocess(target: str, kwargs: dict) -> dict:
        calls.append((target, kwargs))
        return {
            "files": ["app.json", "tiny.safetensors"],
            "checkpoints": ["tiny.safetensors"],
            "configs": {"prediction": "Prediction.yml"},
        }

    monkeypatch.setattr(mcp_runner, "run_api_in_subprocess", _fake_subprocess)
    result = service.import_app(str(app_dir), allow_untrusted_code=True)

    assert calls and calls[0][0] == "konfai_mcp.runner:import_app_api"
    assert calls[0][1]["ref"] == str(app_dir)
    # The target is the session root (in-jail), never a per-app sub-folder.
    assert Path(calls[0][1]["target"]) == service.workspace_layout.ensure_session_workspace()
    assert result["checkpoints"] == ["tiny.safetensors"]
    assert result["next_actions"] == ["run_resume", "run_prediction", "run_evaluation", "check_config"]

    # A file of the session is replaced only when asked.
    (service.workspace_layout.workspace_dir() / "app.json").write_text("the user's", encoding="utf-8")
    with pytest.raises(ValueError, match=r"would overwrite app\.json\. Work in another session"):
        service.import_app(str(app_dir), allow_untrusted_code=True)
    assert len(calls) == 1
    service.import_app(str(app_dir), allow_untrusted_code=True, overwrite=True)
    assert len(calls) == 2


def test_import_app_api_copies_weightless_registration_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A weightless registration app (engine-based, no .pt: e.g. ConvexAdam / FireANTs) imports cleanly:
    the runner copies its config into the session and reports checkpoints=[] so run_prediction runs it
    with the config's own engine (no models= needed)."""
    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")  # engine deps out of scope for the copy check
    app_dir = tmp_path / "ConvexAdamLike"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "ConvexAdam-like",
                "description": "Weightless registration engine app",
                "short_description": "weightless reg",
                "task": "registration",
                "tta": 0,
                "mc_dropout": 0,
                "models": [],  # weightless: the engine comes from the config classpath, not a checkpoint
                "inputs": {
                    "Fixed": {"display_name": "Fixed", "volume_type": "VOLUME", "required": True},
                    "Moving": {"display_name": "Moving", "volume_type": "VOLUME", "required": True},
                },
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "Prediction.yml").write_text("Predictor: {}\n", encoding="utf-8")

    from konfai_mcp.runner import import_app_api

    target = tmp_path / "session"
    payload = import_app_api(ref=str(app_dir), target=str(target))

    assert payload["checkpoints"] == []  # weightless -> run_prediction needs no models=
    assert payload["configs"] == {"prediction": "Prediction.yml"}
    assert (target / "Prediction.yml").is_file()
    assert (target / "app.json").is_file()


def test_list_parameters_gates_and_reads(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="allow_untrusted_code=True"):
        service.list_parameters(str(app_dir))

    with pytest.raises(ValueError, match="only supported for local or HuggingFace"):
        service.list_parameters("localhost:8000:MyApp", allow_untrusted_code=True)

    # No Prediction.yml in the fixture -> get_parameters returns empty values/constraints (no import).
    result = service.list_parameters(str(app_dir), allow_untrusted_code=True)
    assert result["values"] == {}
    assert result["constraints"] == {}
    assert result["source"] == "local"


def test_export_app_copies_bundle(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    target = tmp_path / "exported"
    result = _service(tmp_path).export_app(str(app_dir), str(target))

    assert Path(result["exported_to"]) == target.resolve()
    assert (target / "app.json").exists()
    assert (target / "tiny.safetensors").exists()

    with pytest.raises(ValueError, match="Exporting is only supported"):
        _service(tmp_path).export_app("localhost:8000:MyApp", str(tmp_path / "x"))


def test_export_app_refuses_to_overwrite_a_file_at_the_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()
    app_dir = _write_local_app(tmp_path / "apps")
    (app_dir / "Prediction.yml").write_text(_WRITES_SCT, encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "Prediction.yml").write_text("# the user's own config\n", encoding="utf-8")
    (project / "notes.txt").write_text("kept\n", encoding="utf-8")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("kept\n", encoding="utf-8")

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            with pytest.raises(Exception, match=r"would overwrite Prediction\.yml\..*overwrite=True"):
                await client.call_tool("fetch_app", {"ref": str(app_dir), "path": str(project)})
            assert (project / "Prediction.yml").read_text(encoding="utf-8") == "# the user's own config\n"
            assert not (project / "app.json").exists()

            # A folder that shares no file name with the app is not an overwrite.
            await client.call_tool("fetch_app", {"ref": str(app_dir), "path": str(unrelated)})
            assert (unrelated / "app.json").is_file()

            await client.call_tool("fetch_app", {"ref": str(app_dir), "path": str(project), "overwrite": True})
            assert (project / "Prediction.yml").read_text(encoding="utf-8") == _WRITES_SCT
            assert (project / "notes.txt").read_text(encoding="utf-8") == "kept\n"

    asyncio.run(scenario())


@pytest.mark.parametrize("nested_run", [False, True])
def test_package_from_session_builds_bundle(tmp_path: Path, nested_run: bool) -> None:
    layout = WorkspaceLayout(tmp_path / "workspaces")
    workspace = layout.workspace_dir()
    checkpoint_dir = workspace / "Checkpoints"
    if nested_run:
        checkpoint_dir /= "run"
    checkpoint_dir.mkdir(parents=True)
    _run_checkpoint(checkpoint_dir / "model.pt")
    (checkpoint_dir / "resume_latest.pt").write_bytes(b"continuation-only")
    (checkpoint_dir / "crash_2026_12_26.pt").write_bytes(b"a stopped run's")
    (workspace / "Prediction.yml").write_text("Predictor: {}\n", encoding="utf-8")

    service = AppService(workspace_layout=layout)
    result = service.package_from_session(name="MyBundle", display_name="My App", description="does useful things")

    bundle = Path(result["bundle_path"])
    assert bundle.is_dir()
    assert service._trusted(str(bundle))  # the session's own model runs with no further question
    assert (bundle / "app.json").exists()
    assert (bundle / "Prediction.yml").exists()
    assert (bundle / "model.safetensors").exists()
    assert not (bundle / "resume_latest.pt").exists()
    assert not (bundle / "crash_2026_12_26.pt").exists()
    assert result["checkpoints"] == ["model.safetensors"]
    assert result["next_actions"] == ["describe_app", "run_app", "fetch_app"]
    meta = json.loads((bundle / "app.json").read_text(encoding="utf-8"))
    assert meta["display_name"] == "My App"
    assert meta["short_description"] == "My App"


def test_package_from_session_normalizes_prediction_config_and_refreshes_support_files(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path / "workspaces")
    workspace = layout.workspace_dir()
    (workspace / "Checkpoints" / "run").mkdir(parents=True)
    _run_checkpoint(workspace / "Checkpoints" / "run" / "model.pt")
    (workspace / "UNet.yml").write_text("modules: []\n", encoding="utf-8")
    (workspace / "Prediction.yml").write_text(
        "Predictor:\n"
        "  Model:\n"
        "    classpath: UNet.yml\n"
        "  Dataset:\n"
        "    dataset_filenames: [/abs/train/Dataset:a:mha]\n"
        "    groups_src:\n"
        "      CT:\n"
        "        groups_dest:\n"
        "          CT: {}\n"  # is_input omitted: KonfAI defaults it to True -> this IS an input
        "  outputs_dataset:\n"
        "    UNet:Head:\n"
        "      OutputDataset:\n"
        "        group: PRED\n"
        "        same_as_group: CT:CT\n",
        encoding="utf-8",
    )
    service = AppService(workspace_layout=layout)

    result = service.package_from_session(name="Norm", display_name="N", description="n")
    bundle = Path(result["bundle_path"])

    from konfai_mcp.config_io import load_yaml

    data = load_yaml((bundle / "Prediction.yml").read_text(encoding="utf-8"))
    dataset = data["Predictor"]["Dataset"]
    # The bundle must read the staged app inputs, never the session's training dataset.
    assert dataset["dataset_filenames"] == ["./Dataset/:a:mha"]
    assert list(dataset["groups_src"]) == ["Volume_0"]
    assert data["Predictor"]["outputs_dataset"]["UNet:Head"]["OutputDataset"]["same_as_group"] == "Volume_0:CT"
    assert result["inputs"] == ["CT"]
    assert (bundle / "UNet.yml").read_text(encoding="utf-8") == "modules: []\n"

    # Repackaging under the same name must serve the EDITED support file, not the stale copy.
    (workspace / "UNet.yml").write_text("modules: [edited]\n", encoding="utf-8")
    service.package_from_session(name="Norm", display_name="N", description="n")
    assert (bundle / "UNet.yml").read_text(encoding="utf-8") == "modules: [edited]\n"

    # A relative path starts at the session, not where the server was launched.
    (workspace / "requirements.txt").write_text("einops\n", encoding="utf-8")
    shipped = service.package_from_session(
        name="Norm",
        display_name="N",
        description="n",
        checkpoints=["Checkpoints/run/model.pt"],
        requirements="requirements.txt",
        output="Shipped",
    )
    assert Path(shipped["bundle_path"]) == workspace / "Shipped" / "Norm"
    assert (workspace / "Shipped" / "Norm" / "requirements.txt").is_file()


def test_normalize_bundled_prediction_config_preserves_windows_drive_path(tmp_path: Path) -> None:
    from konfai_mcp.config_io import load_yaml, yaml_dump_content

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    # A naive split(":", 1) would read the drive letter 'C' as the path and '\\...:a:mha' as the token.
    config = {"Predictor": {"Dataset": {"dataset_filenames": ["C:\\data\\Dataset:a:mha"]}}}
    (bundle / "Prediction.yml").write_text(yaml_dump_content(config), encoding="utf-8")

    _app_service(tmp_path)._normalize_bundled_prediction_configs(bundle, ["Prediction.yml"])

    data = load_yaml((bundle / "Prediction.yml").read_text(encoding="utf-8"))
    # The staged root replaces the path; the ':a:mha' accessor/format token survives uncorrupted.
    assert data["Predictor"]["Dataset"]["dataset_filenames"] == ["./Dataset/:a:mha"]


def test_package_from_session_requires_checkpoints_and_config(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path / "workspaces")
    workspace = layout.workspace_dir()
    workspace.mkdir(parents=True)
    service = AppService(workspace_layout=layout)

    with pytest.raises(ValueError, match="No checkpoints to package"):
        service.package_from_session(name="B", display_name="d", description="d")

    checkpoint = workspace / "model.pt"
    checkpoint.write_bytes(b"")
    with pytest.raises(ValueError, match="No config to package"):
        service.package_from_session(name="B", display_name="d", description="d", checkpoints=[str(checkpoint)])


def test_package_from_session_runs_onnx_export_in_subprocess(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = WorkspaceLayout(tmp_path / "workspaces")
    workspace = layout.workspace_dir()
    (workspace / "Checkpoints" / "run").mkdir(parents=True)
    _run_checkpoint(workspace / "Checkpoints" / "run" / "model.pt")
    _run_checkpoint(workspace / "Checkpoints" / "run" / "fold_1.pt")
    config = {
        "Dataset": {
            "dataset_filenames": ["./Data:a:mha"],
            "groups_src": {"MASK": {"groups_dest": {"MASK": {}}}, "CT": {"groups_dest": {"CT": {}}}},
        }
    }
    (workspace / "Prediction.yml").write_text(json.dumps({"Predictor": config}), encoding="utf-8")

    import konfai_apps.bundle as bundle_module

    def _fail_in_process(*args: object, **kwargs: object) -> object:
        raise AssertionError("export_graph_into_bundle must not run in the server process")

    monkeypatch.setattr(bundle_module, "export_graph_into_bundle", _fail_in_process)

    calls: list[tuple[str, dict[str, object]]] = []
    read: dict[str, object] = {}
    refused = False

    def _fake_subprocess(target: str, kwargs: dict[str, object], *rest: object) -> str:
        calls.append((target, kwargs))
        bundle = Path(str(kwargs["bundle"]))
        if refused:
            raise RuntimeError("the graph does not give what torch gives")
        read.update(json.loads((bundle / "Prediction.yml").read_text(encoding="utf-8")))
        manifest = {"input": {"group": "MASK"}, "reads": [{"group": "CT"}]}
        (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return str(bundle / "model.onnx")

    # Patch by dotted path so it lands on the live konfai_mcp.runner module (some suites reload it),
    # which is the exact object package_from_session's `from . import runner` resolves at call time.
    monkeypatch.setattr("konfai_mcp.runner.run_api_in_subprocess", _fake_subprocess)

    result = AppService(workspace_layout=layout).package_from_session(
        name="OnnxBundle", display_name="Onnx App", description="exports onnx", onnx=True
    )

    assert len(calls) == 1
    target, kwargs = calls[0]
    assert target == "konfai_apps.bundle:export_graph_into_bundle"
    # The export runs on the bundle the update makes, beside the one it replaces.
    assert Path(str(kwargs["bundle"])).parent == Path(result["bundle_path"]).parent
    # The packaged checkpoints are handed as the bundle ships them (a run's .pt published as .safetensors).
    assert sorted(kwargs["checkpoints"]) == ["fold_1.safetensors", "model.safetensors"]  # type: ignore[arg-type]
    assert sorted(result["checkpoints"]) == ["fold_1.safetensors", "model.safetensors"]
    assert result["onnx"] == str(Path(result["bundle_path"]) / "model.onnx")
    # The export calls the sub-networks of the model on the session's cases, under the session's names; the bundle and
    # its manifest then name the inputs as an app stages them.
    assert read == {"Predictor": config} and kwargs["data"] == str(workspace)
    manifest = json.loads((Path(result["bundle_path"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == {"input": {"group": "Volume_0"}, "reads": [{"group": "Volume_1"}]}
    bundled = (Path(result["bundle_path"]) / "Prediction.yml").read_text(encoding="utf-8")
    assert "./Dataset/:a:mha" in bundled and "./Data:" not in bundled

    # An export refused leaves the bundle as it was: its checkpoints, its configs and its graph go together.
    refused = True
    before = {path.name: path.read_bytes() for path in Path(result["bundle_path"]).iterdir()}
    config["Dataset"]["groups_src"]["CT"]["groups_dest"]["CT"] = {"is_input": False}
    (workspace / "Prediction.yml").write_text(json.dumps({"Predictor": config}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="what torch gives"):
        AppService(workspace_layout=layout).package_from_session(
            name="OnnxBundle", display_name="Onnx App", description="exports onnx", onnx=True
        )
    assert {path.name: path.read_bytes() for path in Path(result["bundle_path"]).iterdir()} == before
    assert [path.name for path in Path(result["bundle_path"]).parent.iterdir()] == ["OnnxBundle"]


@pytest.mark.usefixtures("workspace_root")
def test_the_solve_task_prompt_names_the_app_tools(load_mcp_server: Callable[[], ModuleType]) -> None:
    content = load_mcp_server().prompt_solve_task("segment the liver", "one CT group")
    for tool in ("run_app", "fine_tune_app", "fetch_app", "design_config_strategy"):
        assert tool in content


@pytest.mark.usefixtures("workspace_root")
def test_a_client_gets_every_prompt(load_mcp_server: Callable[[], ModuleType]) -> None:
    async def texts() -> list[str]:
        async with fastmcp.Client(load_mcp_server().mcp) as client:
            answers = [
                await client.get_prompt(prompt.name, {argument.name: "liver" for argument in prompt.arguments or []})
                for prompt in await client.list_prompts()
            ]
        return [answer.messages[0].content.text for answer in answers]

    prompts = asyncio.run(texts())
    assert len(prompts) == 4 and all("liver" in text for text in prompts)


def test_set_parameters_preserve_value_types(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """export_app must encode --set values so their type survives the YAML re-parse in konfai_apps.

    A string "true"/"1" would otherwise come back as a bool/int; json.dumps keeps it a string while
    leaving genuine ints/bools/floats/lists untouched.
    """
    yaml_safe = pytest.importorskip("ruamel.yaml")

    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()

    captured: dict[str, list[str] | None] = {}

    def fake_export_app(ref, path, *, display_name=None, config_overrides=None, force_update=False, overwrite=False):
        captured["config_overrides"] = config_overrides
        return {"ref": ref, "exported_to": str(path)}

    monkeypatch.setattr(mcp_server.APP_SERVICE, "export_app", fake_export_app)

    set_parameters = {"mode": "true", "code": "1", "iterations": 300, "flag": True, "lr": 2.0}

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool(
                "fetch_app",
                {"ref": "org/App", "path": str(tmp_path / "out"), "set_parameters": set_parameters},
            )

    asyncio.run(scenario())

    overrides = captured["config_overrides"]
    assert overrides is not None
    parser = yaml_safe.YAML(typ="safe")
    round_tripped = {name: parser.load(value) for name, _, value in (item.partition("=") for item in overrides)}
    assert round_tripped == set_parameters
    assert isinstance(round_tripped["mode"], str) and isinstance(round_tripped["code"], str)


def _dummy_inputs(tmp_path: Path) -> list[list[str]]:
    volume = tmp_path / "case0" / "Volume_0.mha"
    volume.parent.mkdir(parents=True, exist_ok=True)
    volume.write_bytes(b"")
    return [[str(volume)]]


def test_describe_app_inference_only_is_not_finetunable(tmp_path: Path) -> None:
    """An app with no train Config.yml must not advertise fine_tune_app (it would dead-end)."""
    app_dir = _write_local_app(tmp_path)
    (app_dir / "Config.yml").unlink()

    payload = _service(tmp_path).describe_app(str(app_dir))

    assert payload["finetunable"] is False
    assert "fine_tune_app" not in payload["next_actions"]
    # Inference routing is unaffected.
    assert payload["next_actions"][0] == "run_app"


def test_prepare_infer_gates_local_app(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    service = _service(tmp_path)
    inputs = _dummy_inputs(tmp_path)

    with pytest.raises(ValueError, match="allow_untrusted_code=True"):
        service.prepare_action("infer", ref=str(app_dir), inputs=inputs)

    spec = service.prepare_action("infer", ref=str(app_dir), inputs=inputs, allow_untrusted_code=True, tta=2)
    assert spec["kind"] == "infer"
    assert spec["target"] == "konfai_mcp.runner:run_app_action_api"
    assert spec["kwargs"]["ref"] == str(app_dir)
    assert spec["kwargs"]["tta"] == 2
    assert spec["kwargs"]["inputs"] == [[str(Path(inputs[0][0]).resolve())]]
    assert "app_TinyLocalApp" in spec["output"]


def test_prepare_infer_rejects_a_remote_server_ref(tmp_path: Path) -> None:
    """Remote app servers are not driven from the MCP: the reference is refused, never run as local."""
    service = _service(tmp_path)
    inputs = _dummy_inputs(tmp_path)

    for ref in ("localhost:8000:MyApp", "localhost:8000"):
        with pytest.raises(ValueError, match="remote app server"):
            service.prepare_action("infer", ref=ref, inputs=inputs, allow_untrusted_code=True)


def test_prepare_infer_rejects_bare_repo_and_bad_inputs(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    service = _service(tmp_path)
    inputs = _dummy_inputs(tmp_path)

    with pytest.raises(ValueError, match="not a single app"):
        service.prepare_action("infer", ref="org/SomeRepo", inputs=inputs, allow_untrusted_code=True)

    with pytest.raises(ValueError, match="inputs cannot be empty"):
        service.prepare_action("infer", ref=str(app_dir), inputs=[], allow_untrusted_code=True)

    with pytest.raises(ValueError, match="path not found"):
        service.prepare_action(
            "infer", ref=str(app_dir), inputs=[[str(tmp_path / "missing.mha")]], allow_untrusted_code=True
        )


def test_prepare_infer_labels_the_tuned_trial(tmp_path: Path) -> None:
    """A tuned run's default output dir names its parameters, so the leaderboard metrics_path says which
    trial produced the score."""
    app_dir = _write_local_app(tmp_path)
    spec = _service(tmp_path).prepare_action(
        "infer",
        ref=str(app_dir),
        inputs=_dummy_inputs(tmp_path),
        allow_untrusted_code=True,
        config_overrides=["iterations=300"],
    )
    assert spec["kwargs"]["config_overrides"] == ["iterations=300"]
    assert "app_TinyLocalApp__iterations_300" in spec["output"]


def test_prepare_infer_cpu_without_gpu_forces_cpu(tmp_path: Path) -> None:
    """Selecting CPU must not leave the app on its default (every visible GPU): gpu becomes an empty list."""
    app_dir = _write_local_app(tmp_path)
    spec = _service(tmp_path).prepare_action(
        "infer", ref=str(app_dir), inputs=_dummy_inputs(tmp_path), allow_untrusted_code=True, cpu=4
    )
    assert spec["kwargs"]["gpu"] == []
    assert spec["kwargs"]["cpu"] == 4


def test_prepare_evaluate_requires_gt_and_gates(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    inputs = _dummy_inputs(tmp_path)
    gt_file = tmp_path / "gt" / "Reference_0.mha"
    gt_file.parent.mkdir(parents=True, exist_ok=True)
    gt_file.write_bytes(b"")
    gt = [[str(gt_file)]]
    evaluate = partial(
        _service(tmp_path).prepare_action,
        "evaluate",
        ref=str(app_dir),
        inputs=inputs,
        evaluation_file="Evaluation.yml",
    )

    with pytest.raises(ValueError, match="allow_untrusted_code=True"):
        evaluate(gt=gt)

    with pytest.raises(ValueError, match="requires ground-truth"):
        evaluate(gt=None, allow_untrusted_code=True)

    spec = evaluate(gt=gt, allow_untrusted_code=True)
    assert spec["kind"] == "evaluate"
    assert spec["target"] == "konfai_mcp.runner:run_app_action_api"
    assert spec["kwargs"]["action"] == "evaluate"
    assert spec["kwargs"]["gt"] == [[str(gt_file.resolve())]]
    assert spec["kwargs"]["evaluation_file"] == "Evaluation.yml"


def test_prepare_uncertainty_spec(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    spec = _service(tmp_path).prepare_action(
        "uncertainty",
        ref=str(app_dir),
        inputs=_dummy_inputs(tmp_path),
        uncertainty_file="Uncertainty.yml",
        allow_untrusted_code=True,
    )
    assert spec["kind"] == "uncertainty"
    assert spec["kwargs"]["action"] == "uncertainty"
    assert "gt" not in spec["kwargs"]
    assert spec["kwargs"]["uncertainty_file"] == "Uncertainty.yml"


def test_prepare_pipeline_spec_and_overrides(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    pipeline = partial(
        _service(tmp_path).prepare_action,
        "pipeline",
        ref=str(app_dir),
        inputs=_dummy_inputs(tmp_path),
        allow_untrusted_code=True,
    )

    spec = pipeline(uncertainty=False)
    assert spec["kind"] == "pipeline"
    assert spec["kwargs"]["action"] == "pipeline"
    assert spec["kwargs"]["uncertainty"] is False
    assert "pipeline_TinyLocalApp__iterations_300" not in spec["output"]

    tuned = pipeline(config_overrides=["iterations=300"])
    # The overrides label the trial's output dir (the leaderboard reads that path).
    assert tuned["kwargs"]["config_overrides"] == ["iterations=300"]
    assert "pipeline_TinyLocalApp__iterations_300" in tuned["output"]


def test_prepare_finetune_gates_local_app(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    dataset = tmp_path / "Dataset"
    dataset.mkdir()
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="allow_untrusted_code=True"):
        service.prepare_finetune(ref=str(app_dir), dataset=str(dataset))

    spec = service.prepare_finetune(ref=str(app_dir), dataset=str(dataset), allow_untrusted_code=True, epochs=3)
    assert spec["kind"] == "finetune"
    assert spec["target"] == "konfai_mcp.runner:run_finetune_api"
    assert spec["kwargs"]["dataset"] == str(dataset.resolve())
    assert spec["kwargs"]["epochs"] == 3
    assert "finetune_TinyLocalApp" in spec["output"]


def test_prepare_finetune_rejects_remote_and_bad_dataset(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    service = _service(tmp_path)
    dataset = tmp_path / "Dataset"
    dataset.mkdir()

    with pytest.raises(ValueError, match="remote app server"):
        service.prepare_finetune(ref="localhost:8000:MyApp", dataset=str(dataset), allow_untrusted_code=True)

    with pytest.raises(ValueError, match="dataset must be an existing directory"):
        service.prepare_finetune(ref=str(app_dir), dataset=str(tmp_path / "missing"), allow_untrusted_code=True)

    with pytest.raises(ValueError, match="epochs must be a positive integer"):
        service.prepare_finetune(ref=str(app_dir), dataset=str(dataset), epochs=0, allow_untrusted_code=True)


def test_prepare_finetune_bakes_set_parameters(tmp_path: Path) -> None:
    app_dir = _write_local_app(tmp_path)
    dataset = tmp_path / "Dataset"
    dataset.mkdir()

    spec = _service(tmp_path).prepare_finetune(
        ref=str(app_dir),
        dataset=str(dataset),
        allow_untrusted_code=True,
        config_overrides=["iterations=300"],
    )
    # The overrides reach the runner (so they bake into the training config) ...
    assert spec["kwargs"]["config_overrides"] == ["iterations=300"]
    # ... and the default output dir is param-legible, so the leaderboard metrics_path names the trial.
    assert "finetune_TinyLocalApp__iterations_300" in spec["output"]


def test_prepare_finetune_carries_the_batch_size_as_a_training_knob(tmp_path: Path) -> None:
    """batch_size is a first-class training knob like epochs, NOT an app tunable: routed through
    set_parameters it was refused ('batch_size' is no model parameter) and the job died at launch."""
    app_dir = _write_local_app(tmp_path)
    dataset = tmp_path / "Dataset"
    dataset.mkdir()
    service = _service(tmp_path)

    spec = service.prepare_finetune(ref=str(app_dir), dataset=str(dataset), allow_untrusted_code=True, batch_size=4)
    assert spec["kwargs"]["batch_size"] == 4
    # The knob still labels the trial's output dir, so the leaderboard names what produced the score.
    assert "finetune_TinyLocalApp__batch_size_4" in spec["output"]

    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        service.prepare_finetune(ref=str(app_dir), dataset=str(dataset), allow_untrusted_code=True, batch_size=0)


def test_app_tools_launch_tracked_app_jobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The tool -> prepare_* -> job-registry wiring: kind, runner target, devices, manifest and the
    tuned parameters that gate the refine loop (the launch itself is stubbed: no subprocess)."""
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "ws"))
    import importlib

    server = importlib.reload(importlib.import_module("konfai_mcp.server"))
    try:
        from konfai_mcp.server_jobs import Job

        app_dir = _write_local_app(tmp_path)
        captured: dict[str, object] = {}

        def fake_launch(**kwargs: object) -> Job:
            captured.clear()
            captured.update(kwargs)
            return Job(
                job_id="app-1",
                session="default",
                kind=kwargs["kind"],  # type: ignore[arg-type]
                command=kwargs["command"],  # type: ignore[arg-type]
                cwd=kwargs["cwd"],  # type: ignore[arg-type]
                log_path=kwargs["log_path"],  # type: ignore[arg-type]
                config_path=kwargs["config_path"],  # type: ignore[arg-type]
                run_name=kwargs["run_name"],  # type: ignore[arg-type]
                devices=kwargs["devices"],  # type: ignore[arg-type]
                set_parameters=kwargs.get("set_parameters"),  # type: ignore[arg-type]
            )

        monkeypatch.setattr(server.JOB_REGISTRY, "launch", fake_launch)

        payload = server.run_app(
            ref=str(app_dir),
            action="infer",
            inputs=_dummy_inputs(tmp_path),
            allow_untrusted_code=True,
            cpu=2,
            set_parameters={"iterations": 300},
        )
        assert captured["kind"] == "infer"
        assert captured["target"] == "konfai_mcp.runner:run_app_action_api"
        # json.dumps keeps the value's type through the YAML re-parse; the trial's parameters are recorded
        # on the job so the payload can echo them and gate the refine next_actions.
        assert captured["set_parameters"] == ["iterations=300"]
        assert captured["kwargs"]["config_overrides"] == ["iterations=300"]  # type: ignore[index]
        assert captured["devices"] == ["cpu"]  # cpu without gpu forces a CPU reservation
        assert captured["extra_manifest"]["app_ref"] == str(app_dir)  # type: ignore[index]
        # The child runs chdir'd into the session workspace, which is auto-created for an app job.
        assert captured["cwd"] == server.WORKSPACE_LAYOUT.workspace_dir()
        assert payload["kind"] == "infer"
        assert payload["output"] == captured["kwargs"]["output"]  # type: ignore[index]
        assert payload["set_parameters"] == ["iterations=300"]

        dataset = tmp_path / "Dataset"
        dataset.mkdir(exist_ok=True)
        tuned = server.fine_tune_app(ref=str(app_dir), dataset=str(dataset), allow_untrusted_code=True, epochs=2, cpu=1)
        assert captured["kind"] == "finetune"
        assert captured["target"] == "konfai_mcp.runner:run_finetune_api"
        assert captured["kwargs"]["epochs"] == 2  # type: ignore[index]
        assert tuned["kind"] == "finetune"

        # One tool, four actions, each on its runner; a parameter the action does not read is refused.
        truth = _dummy_inputs(tmp_path / "gt")
        for action, extra, kind in (
            ("evaluate", {"gt": truth}, "evaluate"),
            ("uncertainty", {}, "uncertainty"),
            ("pipeline", {"gt": truth, "tta": 2}, "pipeline"),
        ):
            server.run_app(
                ref=str(app_dir), action=action, inputs=_dummy_inputs(tmp_path), allow_untrusted_code=True, **extra
            )
            assert captured["kind"] == kind
            assert captured["target"] == "konfai_mcp.runner:run_app_action_api"
        with pytest.raises(ValueError, match="does not read tta"):
            server.run_app(ref=str(app_dir), action="evaluate", inputs=_dummy_inputs(tmp_path), gt=truth, tta=2)

        # Every app job writes inside the session workspace: an output elsewhere is refused.
        with pytest.raises(ValueError, match="escapes the session workspace"):
            server.run_app(
                ref=str(app_dir),
                action="infer",
                inputs=_dummy_inputs(tmp_path),
                output=str(tmp_path / "elsewhere"),
                allow_untrusted_code=True,
            )
        with pytest.raises(ValueError, match="escapes the session workspace"):
            server.fine_tune_app(
                ref=str(app_dir), dataset=str(dataset), output=str(tmp_path / "elsewhere"), allow_untrusted_code=True
            )
        inside = server.run_app(
            ref=str(app_dir), action="infer", inputs=_dummy_inputs(tmp_path), output="Mine", allow_untrusted_code=True
        )
        assert inside["output"] == str(server.WORKSPACE_LAYOUT.workspace_dir().resolve() / "Mine")
    finally:
        sys.modules.pop("konfai_mcp.server", None)


def test_a_client_is_asked_about_an_apps_code_when_it_adds_the_source_not_at_each_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()
    app_dir = _write_local_app(tmp_path / "apps")
    source = {"action": "add", "ref": str(app_dir)}
    parameters = {"ref": str(app_dir), "parameters": True}

    async def scenario() -> dict[str, Any]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            with pytest.raises(Exception, match="no source of the catalogue"):
                await client.call_tool("describe_app", parameters)
            with pytest.raises(Exception, match="the user's decision"):
                await client.call_tool("app_sources", source)
            added = await client.call_tool("app_sources", {**source, "allow_untrusted_code": True})
            assert added.structured_content["added"] is True
            return (await client.call_tool("describe_app", parameters)).structured_content

    assert asyncio.run(scenario())["parameters"]["source"] == "local"


def test_app_execution_tool_schemas_reach_the_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """The two app-execution tools were exercised at function level only; a broken Annotated/Field on
    any of them would surface as a client-side schema hole, invisible to those tests."""
    import fastmcp

    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()

    async def scenario() -> dict[str, dict]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            return {tool.name: (tool.input_schema or {}) for tool in await client.list_tools()}

    schemas = asyncio.run(scenario())
    expected = {
        "run_app": {"ref", "action", "inputs", "output", "gt", "uncertainty_file"},
        "fine_tune_app": {"ref", "dataset", "output"},
    }
    for name, required_params in expected.items():
        assert name in schemas, f"{name} is not exposed to the client"
        properties = schemas[name].get("properties", {})
        missing = required_params - set(properties)
        assert not missing, f"{name} lost parameters on the wire: {missing}"
        # pydantic places a union param's description inside anyOf on some versions: documented
        # means present anywhere in the property's subtree.
        undocumented = [p for p in required_params if '"description"' not in json.dumps(properties[p])]
        assert not undocumented, f"{name} has undocumented parameters: {undocumented}"


def _app_service(tmp_path: Path) -> AppService:
    return AppService(workspace_layout=WorkspaceLayout(tmp_path / "workspaces"))


def _touch(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return str(path)


def _local_app(tmp_path: Path) -> str:
    """A minimal resolvable local app bundle: enough for the prepare_* path validation."""
    app_dir = tmp_path / "PairedApp"
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Paired",
                "description": "app used for pairing checks",
                "short_description": "paired",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["tiny.safetensors"],
                "inputs": {"Volume_0": {"display_name": "MR", "volume_type": "VOLUME", "required": True}},
                "outputs": {"sCT": {"display_name": "sCT", "volume_type": "VOLUME", "required": True}},
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "tiny.safetensors").write_bytes(b"")
    return str(app_dir)


def test_check_case_pairing_rejects_mismatched_file_counts(tmp_path: Path) -> None:
    inputs = [[_touch(tmp_path / "in" / f"a{i}.mha") for i in range(3)]]
    gt = [[_touch(tmp_path / "gt" / f"g{i}.mha") for i in range(2)]]
    with pytest.raises(ValueError, match="mismatched case counts"):
        AppService._check_case_pairing([("inputs", inputs), ("gt", gt)])

    equal_gt = [[_touch(tmp_path / "gt2" / f"g{i}.mha") for i in range(3)]]
    AppService._check_case_pairing([("inputs", inputs), ("gt", equal_gt)])  # no raise


def test_check_case_pairing_skips_directory_groups(tmp_path: Path) -> None:
    # A directory expands to an unknown case count downstream, so it is not counted here: a 1-dir
    # group beside a 3-file group must NOT falsely trip the guard.
    (tmp_path / "series").mkdir()
    inputs = [[str(tmp_path / "series")]]
    gt = [[_touch(tmp_path / "gt" / f"g{i}.mha") for i in range(3)]]
    AppService._check_case_pairing([("inputs", inputs), ("gt", gt)])  # no raise


def test_prepare_infer_rejects_unequal_channel_counts(tmp_path: Path) -> None:
    a = _touch(tmp_path / "c" / "a.mha")
    b = _touch(tmp_path / "c" / "b.mha")
    c = _touch(tmp_path / "c" / "c.mha")
    with pytest.raises(ValueError, match="mismatched case counts"):
        # The pairing check runs before the trust gate, so an un-gated call still reports it.
        _app_service(tmp_path).prepare_action("infer", ref=_local_app(tmp_path), inputs=[[a, b], [c]])


def _run_checkpoint(path: Path) -> None:
    """A checkpoint a training run writes: packaging publishes its ``Model`` weights as .safetensors."""
    torch.save({"Model": {"Net": {"weight": torch.zeros(1)}}, "epoch": 1}, path)


def _packaging_session(tmp_path: Path) -> tuple[WorkspaceLayout, Path, Path]:
    layout = WorkspaceLayout(tmp_path / "workspaces")
    workspace = layout.workspace_dir()
    checkpoints = workspace / "Checkpoints" / "run"
    checkpoints.mkdir(parents=True)
    _run_checkpoint(checkpoints / "first.pt")
    return layout, workspace, checkpoints


def test_package_from_session_finds_a_quoted_model_yaml(tmp_path: Path) -> None:
    """``classpath: "UNet.yml"`` names the same file as the bare spelling; a regex over the text
    missed the quotes and the bundle shipped without its model."""
    layout, workspace, _ = _packaging_session(tmp_path)
    (workspace / "UNet.yml").write_text("modules: []\n", encoding="utf-8")
    (workspace / "Prediction.yml").write_text('Predictor:\n  Model:\n    classpath: "UNet.yml"\n', encoding="utf-8")

    result = AppService(workspace_layout=layout).package_from_session(name="Quoted", display_name="q", description="q")

    assert result["support_files"] == ["UNet.yml"]
    assert (Path(result["bundle_path"]) / "UNet.yml").read_text(encoding="utf-8") == "modules: []\n"


def test_package_from_session_makes_a_companion_mask_an_input_and_renames_its_references(tmp_path: Path) -> None:
    """A mask a Clip reads (is_input: false) is a file the app must be given: it was advertised as
    an output, and when it was a network input the rename to Volume_i left ``Clip.mask: MASK``."""
    from konfai_mcp.config_io import load_yaml, yaml_dump_content

    layout, workspace, checkpoints = _packaging_session(tmp_path)
    config = {
        "Predictor": {
            "Dataset": {
                "dataset_filenames": ["/data/Dataset:a:mha"],
                "groups_src": {
                    "MR": {
                        "groups_dest": {
                            "MR": {
                                "is_input": True,
                                "transforms": {
                                    "Clip": {"mask": "MASK"},
                                    "Crop": {"source": "MASK"},
                                    "Resample": {"transforms": {"MASK": False}},
                                    "Write": {"dataset": "./Out:mha", "group": "MASK"},
                                },
                            }
                        }
                    },
                    "MASK": {"groups_dest": {"MASK": {"is_input": False}}},
                },
            },
            "outputs_dataset": {"Head": {"OutputDataset": {"group": "PRED", "same_as_group": "MR:MR"}}},
        }
    }
    (workspace / "Prediction.yml").write_text(yaml_dump_content(config), encoding="utf-8")

    result = AppService(workspace_layout=layout).package_from_session(
        name="Companion", display_name="c", description="c", checkpoints=[str(checkpoints / "first.pt")]
    )

    assert result["inputs"] == ["MASK", "MR"] and result["outputs"] == ["PRED"]
    dataset = load_yaml((Path(result["bundle_path"]) / "Prediction.yml").read_text(encoding="utf-8"))["Predictor"]
    assert list(dataset["Dataset"]["groups_src"]) == ["Volume_0", "Volume_1"]
    assert dataset["Dataset"]["groups_src"]["Volume_0"]["groups_dest"]["MR"]["transforms"] == {
        "Clip": {"mask": "Volume_1"},
        "Crop": {"source": "Volume_1"},
        "Resample": {"transforms": {"Volume_1": False}},
        "Write": {"dataset": "./Out:mha", "group": "MASK"},  # the name of an output: kept
    }
    assert dataset["outputs_dataset"]["Head"]["OutputDataset"]["same_as_group"] == "Volume_0:MR"


def test_a_repackaged_bundle_serves_the_newly_declared_checkpoint(tmp_path: Path, monkeypatch) -> None:
    """Repackaging under the same name once left the previous checkpoint on disk, and the default
    inference enumerated it ahead of the one app.json declared."""
    from konfai_apps.app_repository import LocalAppRepositoryFromDirectory

    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    layout, workspace, checkpoints = _packaging_session(tmp_path)
    (workspace / "Prediction.yml").write_text("Predictor: {}\n", encoding="utf-8")
    service = AppService(workspace_layout=layout)
    service.package_from_session(
        name="Repack", display_name="r", description="r", checkpoints=[str(checkpoints / "first.pt")]
    )
    _run_checkpoint(checkpoints / "new.pt")
    result = service.package_from_session(
        name="Repack", display_name="r", description="r", checkpoints=[str(checkpoints / "new.pt")]
    )

    bundle = Path(result["bundle_path"])
    assert sorted(path.name for path in bundle.glob("*.safetensors")) == ["new.safetensors"]
    downloaded, _config, _assets = LocalAppRepositoryFromDirectory(bundle.parent, bundle.name).download_inference(
        1, [], "Prediction.yml"
    )
    assert [path.name for path in downloaded] == ["new.safetensors"]


@pytest.mark.parametrize("chain", ["before_reduction_transforms", "after_reduction_transforms", "final_transforms"])
@pytest.mark.parametrize("ordered", [False, True])
def test_packaging_renames_output_companion_references(tmp_path: Path, chain: str, ordered: bool) -> None:
    from konfai_mcp.config_io import load_yaml, yaml_dump_content

    layout, workspace, checkpoints = _packaging_session(tmp_path)
    stage = {"Mask": {"path": "MASK", "value_outside": -1024}}
    config = {
        "Predictor": {
            "Dataset": {
                "groups_src": {
                    "MR": {"groups_dest": {"MR": {"is_input": True}}},
                    "MASK": {"groups_dest": {"MASK": {"is_input": False}}},
                }
            },
            "outputs_dataset": {
                "Head": {
                    "OutputDataset": {
                        "group": "PRED",
                        "same_as_group": "MR:MR",
                        chain: [stage] if ordered else stage,
                    }
                }
            },
        }
    }
    source = workspace / "Prediction.yml"
    source.write_text(yaml_dump_content(config), encoding="utf-8")
    original = source.read_bytes()
    result = AppService(workspace_layout=layout).package_from_session(
        name="OutputCompanion", display_name="out", description="out", checkpoints=[str(checkpoints / "first.pt")]
    )
    predictor = load_yaml((Path(result["bundle_path"]) / "Prediction.yml").read_text())["Predictor"]
    output = predictor["outputs_dataset"]["Head"]["OutputDataset"]
    rewritten = output[chain][0] if ordered else output[chain]
    assert rewritten["Mask"]["path"] == "Volume_1"
    assert rewritten["Mask"]["value_outside"] == -1024
    assert output["same_as_group"] == "Volume_0:MR" and output["group"] == "PRED"
    assert predictor["Dataset"]["groups_src"]["Volume_1"]["groups_dest"]["MASK"]["is_input"] is False
    assert source.read_bytes() == original


def test_packaging_resolves_explicit_config_model_yaml_beside_that_config(tmp_path: Path) -> None:
    layout, workspace, checkpoints = _packaging_session(tmp_path)
    source_dir = workspace / "experiment"
    model = source_dir / "models" / "Network.yml"
    model.parent.mkdir(parents=True)
    model.write_text("name: right-model\nmodules: []\n")
    # An identically named model in the session root must not override the config-relative one.
    wrong = workspace / "models" / "Network.yml"
    wrong.parent.mkdir()
    wrong.write_text("name: wrong-model\nmodules: []\n")
    config = source_dir / "Prediction.yml"
    config.write_text('Predictor:\n  Model:\n    classpath: "models/Network.yml"\n')
    result = AppService(workspace_layout=layout).package_from_session(
        name="Relative",
        display_name="relative",
        description="relative",
        configs=[str(config)],
        checkpoints=[str(checkpoints / "first.pt")],
    )
    assert result["support_files"] == ["models/Network.yml"]
    bundle = Path(result["bundle_path"])
    assert (bundle / "models" / "Network.yml").read_bytes() == model.read_bytes()
    assert 'classpath: "models/Network.yml"' in (bundle / "Prediction.yml").read_text()


def test_packaging_support_path_cannot_write_above_the_bundle(tmp_path: Path) -> None:
    layout, workspace, checkpoints = _packaging_session(tmp_path)
    source_dir = workspace / "experiment"
    source_dir.mkdir()
    (workspace / "Network.yml").write_text("modules: []\n")
    config = source_dir / "Prediction.yml"
    config.write_text('Predictor:\n  Model:\n    classpath: "../Network.yml"\n')
    with pytest.raises(ValueError, match="escape the bundle"):
        AppService(workspace_layout=layout).package_from_session(
            name="Relative",
            display_name="relative",
            description="relative",
            configs=[str(config)],
            checkpoints=[str(checkpoints / "first.pt")],
        )
    assert not (workspace / "AppBundles" / "Network.yml").exists()


def test_package_from_session_ships_declared_support_files_beside_config_references(tmp_path: Path) -> None:
    layout, workspace, _ = _packaging_session(tmp_path)
    (workspace / "helpers").mkdir()
    (workspace / "helpers" / "__init__.py").write_text("", encoding="utf-8")
    (workspace / "helpers" / "util.py").write_text("SCALE = 2\n", encoding="utf-8")
    (workspace / "UNet.yml").write_text("modules: []\n", encoding="utf-8")
    (workspace / "Prediction.yml").write_text("Predictor:\n  Model:\n    classpath: UNet.yml\n", encoding="utf-8")

    result = AppService(workspace_layout=layout).package_from_session(
        name="Helpers", display_name="h", description="h", support_files={"helpers": "helpers"}
    )

    bundle = Path(result["bundle_path"])
    assert result["support_files"] == ["UNet.yml", "helpers/__init__.py", "helpers/util.py"]
    assert (bundle / "helpers" / "util.py").read_text(encoding="utf-8") == "SCALE = 2\n"
    assert (bundle / "UNet.yml").is_file()
    assert json.loads((bundle / "app.json").read_text(encoding="utf-8"))["support_files"] == result["support_files"]

    with pytest.raises(ValueError, match="escapes"):
        AppService(workspace_layout=layout).package_from_session(
            name="Escape", display_name="h", description="h", support_files={"helpers": "../elsewhere"}
        )


class _HubFolder(SimpleNamespace):
    pass


class _FakeHub:
    """The Hugging Face Hub of a catalogue ({repo_id: [paths]}). What it serves lands in a Hugging Face cache under
    `tmp_path`, laid out as the real client lays it out (so the real local-only reads find it), and every call that
    would reach the network is counted."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repos: dict[str, list[str]], tags=()):
        from huggingface_hub import constants
        from konfai_apps import app_repository

        self.repos, self.tags, self.display, self.legacy = repos, list(tags), {}, set()
        self.calls: list[tuple[str, ...]] = []
        self.cache = tmp_path / "hf" / "hub"
        monkeypatch.setattr(constants, "HF_HUB_CACHE", str(self.cache))
        monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
        app_repository._release_tag.cache_clear()  # a process that has not read the Hub yet
        local_file, local_snapshot = app_repository.hf_hub_download, app_repository.snapshot_download

        def hub(kind: str, *call: str | None) -> None:
            self.calls.append((kind, *(value or "" for value in call)))

        def hf_hub_download(repo_id, filename, revision=None, local_files_only=False, **kwargs):
            if local_files_only:
                return local_file(repo_id, filename, revision=revision, local_files_only=True, **kwargs)
            hub("file", repo_id, revision, filename)
            return str(self._store(repo_id, revision, [filename]) / filename)

        def snapshot_download(repo_id, revision=None, allow_patterns=None, local_files_only=False, **kwargs):
            if local_files_only:
                return local_snapshot(repo_id, revision=revision, local_files_only=True, **kwargs)
            hub("snapshot", repo_id, revision)
            patterns = [allow_patterns] if isinstance(allow_patterns, str) else allow_patterns
            wanted = [
                path for path in self.repos[repo_id] if patterns is None or any(fnmatch(path, p) for p in patterns)
            ]
            return str(self._store(repo_id, revision, wanted))

        def list_repo_tree(repo_id, path_in_repo=None, recursive=False, revision=None, repo_type=None):
            hub("tree", repo_id, revision, path_in_repo)
            prefix = f"{path_in_repo}/" if path_in_repo else ""
            entries: dict[str, SimpleNamespace] = {}
            for path in (path for path in self.repos[repo_id] if path.startswith(prefix)):
                parts = path[len(prefix) :].split("/")
                for depth in range(1, len(parts) if recursive else min(len(parts), 2)):
                    folder = prefix + "/".join(parts[:depth])
                    entries.setdefault(folder, _HubFolder(path=folder))
                if recursive or len(parts) == 1:
                    entries[path] = SimpleNamespace(path=path)
            return iter(entries.values())

        def list_repo_refs(repo_id, **kwargs):
            hub("refs", repo_id)
            return SimpleNamespace(tags=[SimpleNamespace(name=tag) for tag in self.tags])

        def model_info(repo_id, revision=None, **kwargs):
            hub("info", repo_id, revision)
            files = [SimpleNamespace(rfilename=path, lfs=None, blob_id=None) for path in self.repos[repo_id]]
            return SimpleNamespace(sha=self._commit(revision), siblings=files)

        api = SimpleNamespace(list_repo_tree=list_repo_tree, list_repo_refs=list_repo_refs, model_info=model_info)
        monkeypatch.setattr(app_repository, "HfApi", lambda: api)
        monkeypatch.setattr(app_repository, "RepoFolder", _HubFolder)
        monkeypatch.setattr(app_repository, "hf_hub_download", hf_hub_download)
        monkeypatch.setattr(app_repository, "snapshot_download", snapshot_download)

    @staticmethod
    def _commit(revision: str | None) -> str:
        if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
            return revision
        return hashlib.sha1((revision or "main").encode()).hexdigest()

    def _store(self, repo_id: str, revision: str | None, paths: list[str]) -> Path:
        repo = self.cache / f"models--{repo_id.replace('/', '--')}"
        commit = self._commit(revision)
        if commit != revision:
            (repo / "refs").mkdir(parents=True, exist_ok=True)
            (repo / "refs" / (revision or "main")).write_text(commit, encoding="utf-8")
        snapshot = repo / "snapshots" / commit
        for path in paths:
            (snapshot / path).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / path).write_text(self._content(repo_id, path), encoding="utf-8")
        return snapshot

    def _content(self, repo_id: str, path: str) -> str:
        if path == "README.md":
            return f"---\ntitle: {repo_id}\nlibrary_name: konfai\n---\n# Card"
        app, _, name = path.partition("/")
        if name == "app.json":
            slot = {"display_name": "Image", "volume_type": "VOLUME", "required": True}
            return json.dumps(
                {
                    "display_name": self.display.get(f"{repo_id}/{app}", f"{app} app"),
                    "legacy": f"{repo_id}/{app}" in self.legacy,
                    "description": f"{app} from {repo_id}",
                    "short_description": app,
                    "task": "segmentation",
                    "tta": 0,
                    "mc_dropout": 0,
                    "inputs": {"Volume_0": slot},
                    "outputs": {"Output_0": slot},
                }
            )
        if name == "Prediction.yml":
            return (
                "Predictor:\n  Dataset:\n    Patch:\n      patch_size: [32, 32]\n"
                "  outputs_dataset:\n    Head:\n      OutputDataset:\n        group: Output_0\n"
            )
        return "x"


#: Three repositories: apps with and without a picture, a train config, a checkpoint; files outside any app.
_HF_CATALOGUE = {
    "org/seg": [
        "CT/app.json",
        "CT/preview.webp",
        "CT/Prediction.yml",
        "CT/Config.yml",
        "CT/model.safetensors",
        "MR/app.json",
        "MR/Prediction.yml",
        "MR/fold_0.safetensors",
        "README.md",
    ],
    "org/reg": ["Rigid/app.json", "Rigid/preview.png", "Rigid/Prediction.yml", "Rigid/params.txt"],
    "org/syn": ["CBCT/app.json", "CBCT/Prediction.yml", "CBCT/Uncertainty.yml", "CBCT/model.safetensors", "SAM2.1.pt"],
}


def _release(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """Run as konfai-apps ``version``."""
    import importlib.metadata

    installed = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: version if name == "konfai-apps" else installed(name)
    )


def _summaries(listing: dict[str, Any]) -> dict[str, tuple[Any, ...]]:
    return {
        app["ref"]: (app.get("display_name"), app.get("previews"), app.get("summary_error")) for app in listing["apps"]
    }


def test_a_legacy_app_the_catalogue_names_is_not_listed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Named on its own, from the Hub or a folder; an app that does not exist keeps its error."""
    _release(monkeypatch, "1.9.0")
    hub = _FakeHub(monkeypatch, tmp_path, _HF_CATALOGUE)
    hub.legacy.add("org/seg/MR")
    folder = tmp_path / "Old"
    folder.mkdir()
    (folder / "app.json").write_text('{"legacy": true}', encoding="utf-8")

    listing = _service(tmp_path).list_apps(
        repos=["org/seg:CT", "org/seg:MR", "org/seg:None", str(folder)], include_summary=True
    )

    assert [app["ref"] for app in listing["apps"]] == ["org/seg:CT", "org/seg:None"]
    assert listing["count"] == 2 and "summary_error" in listing["apps"][1]


def test_an_app_named_with_a_preset_gets_its_apps_summary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _release(monkeypatch, "1.9.0")
    _FakeHub(monkeypatch, tmp_path, _HF_CATALOGUE)

    listing = _service(tmp_path).list_apps(repos=["org/seg:CT#fast"], include_summary=True)

    assert _summaries(listing) == {"org/seg:CT#fast": ("CT app", ["preview"], None)}


def test_studios_catalogue_reads_each_hf_repository_once_and_no_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Studio's catalogue is list_apps(include_summary=True): each repository's file list is read, its card and its app
    files but the checkpoints downloaded once, and a later catalogue only reads the file lists again, until the
    repository holds a file the first one lacked."""
    _release(monkeypatch, "1.9.0")
    hub = _FakeHub(monkeypatch, tmp_path, _HF_CATALOGUE, tags=["v1.8.6"])
    service = _service(tmp_path, default_catalog=sorted(_HF_CATALOGUE))

    listing = service.list_apps(include_summary=True)

    assert listing["errors"] == []
    assert [app.get("repo_card") for app in listing["apps"]] == [{}, {"title": "org/seg"}, {"title": "org/seg"}, {}]
    assert _summaries(listing) == {
        "org/reg:Rigid": ("Rigid app", ["preview"], None),
        "org/seg:CT": ("CT app", ["preview"], None),
        "org/seg:MR": ("MR app", None, None),
        "org/syn:CBCT": ("CBCT app", None, None),
    }
    assert not list(hub.cache.rglob("*.safetensors"))
    reads = sorted(call[:2] for call in hub.calls if call[0] != "refs")  # the release tag is looked up aside
    # two downloads a repository: its files, then the app.json that make its apps whole
    assert reads == sorted((kind, repo) for repo in _HF_CATALOGUE for kind in ("info", "snapshot", "snapshot"))

    hub.calls.clear()
    assert _summaries(service.list_apps(include_summary=True)) == _summaries(listing)
    assert sorted(call[0] for call in hub.calls) == ["info"] * len(_HF_CATALOGUE)

    hub.repos = {**_HF_CATALOGUE, "org/syn": [*_HF_CATALOGUE["org/syn"], "CBCT/preview.webp"]}
    assert _summaries(service.list_apps(include_summary=True))["org/syn:CBCT"] == ("CBCT app", ["preview"], None)


def _registration_app(tmp_path: Path) -> Path:
    """A local registration preset as VBoussot/ImpactReg ships them: four inputs, the field as its only output."""
    presets = tmp_path / "presets"
    app_dir = presets / "TinyRigid"
    app_dir.mkdir(parents=True, exist_ok=True)
    slot = {"volume_type": "VOLUME", "required": True}
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Tiny rigid",
                "description": "registration preset used for routing checks",
                "short_description": "tiny rigid",
                "task": "registration",
                "tta": 0,
                "mc_dropout": 0,
                "models": [],
                "inputs": {
                    "Fixed": {"display_name": "Fixed image", **slot},
                    "Moving": {"display_name": "Moving image", **slot},
                    "FixedMask": {"display_name": "Fixed mask", "volume_type": "SEGMENTATION", "required": False},
                    "MovingMask": {"display_name": "Moving mask", "volume_type": "SEGMENTATION", "required": False},
                },
                "outputs": {"DisplacementField": {"display_name": "Displacement field", **slot}},
                "inputs_evaluations": {
                    "Segmentation": {
                        "Evaluation_with_seg.yml": {
                            "FixedSeg": {"display_name": "Fixed segmentation", **slot},
                            "MovingSeg": {"display_name": "Moving segmentation", **slot},
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return app_dir


def test_describe_app_lists_the_presets_and_a_registration_preset_reaches_impact_reg(tmp_path: Path) -> None:
    """An app's presets are named lists of --set: describe_app lists them and marks the one a ref#preset chose,
    and a registration app run with one hands impact-reg-konfai the app and its preset as APP#PRESET."""
    app_dir = _registration_app(tmp_path)
    manifest = json.loads((app_dir / "app.json").read_text())
    manifest["presets"] = {"rigid": {"description": "Rigid only", "set": []}}
    (app_dir / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    service = _service(tmp_path)

    payload = service.describe_app(f"{app_dir}#rigid")
    assert payload["presets"] == {"rigid": {"description": "Rigid only", "set": []}}
    assert payload["preset"] == "rigid"
    assert "presets" not in service.describe_app(str(_write_local_app(tmp_path)))

    fixed, moving = (_touch(tmp_path / "data" / f"{name}.mha") for name in ("fixed", "moving"))
    spec = service.prepare_action(
        "infer", ref=f"{app_dir}#rigid", inputs=[[fixed], [moving]], allow_untrusted_code=True
    )
    assert (spec["kwargs"]["repo"], spec["kwargs"]["preset"]) == (str(app_dir.parent), "TinyRigid#rigid")


def test_a_registration_app_runs_through_impact_reg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The preset writes its field only: impact-reg-konfai derives the moved image, so the app runs through it,
    the repository being the folder that holds the preset, the groups read as fixed, moving, then the masks."""
    app_dir = _registration_app(tmp_path)
    fixed, moving, mask = (_touch(tmp_path / "data" / f"{name}.mha") for name in ("fixed", "moving", "mask"))
    service = _service(tmp_path)

    spec = service.prepare_action(
        "infer", ref=str(app_dir), inputs=[[fixed], [moving], [mask]], allow_untrusted_code=True
    )
    assert spec["target"] == "konfai_mcp.runner:run_registration_api"
    kwargs = spec["kwargs"]
    assert (kwargs["repo"], kwargs["preset"]) == (str(app_dir.parent), "TinyRigid")
    assert (kwargs["fixed"], kwargs["moving"]) == ([fixed], [moving])
    assert (kwargs["fixed_masks"], kwargs["moving_masks"]) == ([mask], [])

    # The runner against the real register(): a stand-in taking **kwargs let through an argument it does not have.
    from unittest.mock import patch

    from impact_reg_konfai.impact_reg import ImpactRegKonfAIApp
    from konfai_mcp import runner

    monkeypatch.setenv("KONFAI_IMPACTREG_REPO", "unused")  # the runner points it at the repository
    with (
        patch.object(runner, "_ensure_local_imports"),
        patch.object(ImpactRegKonfAIApp, "__init__", return_value=None),
        patch.object(ImpactRegKonfAIApp, "register", autospec=True) as register,
    ):
        runner.run_registration_api(**kwargs)
    register.assert_called_once()

    with pytest.raises(ValueError, match="2 to 4 input groups"):
        service.prepare_action("infer", ref=str(app_dir), inputs=[[fixed]], allow_untrusted_code=True)
    with pytest.raises(ValueError, match="no checkpoints to ensemble"):
        service.prepare_action(
            "infer", ref=str(app_dir), inputs=[[fixed], [moving]], allow_untrusted_code=True, ensemble=2
        )
    # An app that is not a registration keeps the plain konfai-apps path.
    plain = service.prepare_action("infer", ref=_local_app(tmp_path), inputs=[[fixed]], allow_untrusted_code=True)
    assert plain["target"] == "konfai_mcp.runner:run_app_action_api"


def test_a_registration_app_is_scored_through_its_transform(tmp_path: Path) -> None:
    """Its bundled evaluation configs read the moving data without the transform: the pair before registration.
    They are refused, and describe_app routes to run_registration_evaluate instead."""
    app_dir = _registration_app(tmp_path)
    seg = [[_touch(tmp_path / "data" / "fixed_labels.mha")]]
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="run_registration_evaluate"):
        service.prepare_action(
            "evaluate",
            ref=str(app_dir),
            inputs=seg,
            gt=seg,
            evaluation_file="Evaluation_with_seg.yml",
            allow_untrusted_code=True,
        )
    actions = service.describe_app(str(app_dir))["next_actions"]
    assert "run_registration_evaluate" in actions and "run_app_evaluate" not in actions


@pytest.mark.parametrize("dimensions", [[2], [2, 3]])
def test_a_registration_app_of_2d_images_only_runs_as_any_app(tmp_path: Path, dimensions: list[int]) -> None:
    """impact-reg-konfai registers volumes of one channel. An app whose app.json declares two dimensions only
    (keypoints matched on photographs) keeps the plain konfai-apps path, and its own evaluation with it."""
    app_dir = _registration_app(tmp_path)
    manifest = json.loads((app_dir / "app.json").read_text(encoding="utf-8"))
    (app_dir / "app.json").write_text(json.dumps({**manifest, "dimensions": dimensions}), encoding="utf-8")
    fixed, moving = (_touch(tmp_path / "data" / f"{name}.png") for name in ("fixed", "moving"))
    service = _service(tmp_path)
    plain = dimensions == [2]

    spec = service.prepare_action("infer", ref=str(app_dir), inputs=[[fixed], [moving]], allow_untrusted_code=True)
    assert spec["target"] == f"konfai_mcp.runner:{'run_app_action_api' if plain else 'run_registration_api'}"
    assert ("run_registration_evaluate" not in service.describe_app(str(app_dir))["next_actions"]) is plain
    evaluate = {"ref": str(app_dir), "inputs": [[fixed]], "gt": [[fixed]], "allow_untrusted_code": True}
    if plain:
        assert service.prepare_action("evaluate", **evaluate)["target"] == "konfai_mcp.runner:run_app_action_api"
    else:
        with pytest.raises(ValueError, match="run_registration_evaluate"):
            service.prepare_action("evaluate", **evaluate)


def test_prepare_registration_evaluate_pairs_what_it_scores(tmp_path: Path) -> None:
    fixed, moving, transform = (_touch(tmp_path / "data" / name) for name in ("f.mha", "m.mha", "Transform.h5"))
    service = _service(tmp_path)

    with pytest.raises(ValueError, match="at least one fixed/moving pair"):
        service.prepare_registration_evaluate(transforms=[transform])
    with pytest.raises(ValueError, match="fixed and the moving segmentations together"):
        service.prepare_registration_evaluate(fixed_seg=[fixed])

    spec = service.prepare_registration_evaluate(transforms=[transform], fixed_seg=[fixed], moving_seg=[moving])
    assert spec["target"] == "konfai_mcp.runner:run_registration_evaluate_api"
    assert spec["kind"] == "evaluate"
    assert spec["kwargs"]["transforms"] == [transform] and spec["kwargs"]["fixed_images"] == []
    # No transform scores the pair as it is: the misalignment a registration starts from.
    before = service.prepare_registration_evaluate(fixed_seg=[fixed], moving_seg=[moving])
    assert before["kwargs"]["transforms"] == []


def _app_with_a_model(tmp_path: Path) -> Path:
    """A local app whose model module leaves a mark when imported, with a preset of a bare model parameter: checked
    against the model's signature, the preset would import it."""
    app_dir = _write_local_app(tmp_path)
    (app_dir / "Prediction.yml").write_text(
        _WRITES_SCT + "  Model:\n    classpath: Model:Net\n    Net:\n      iterations: 1\n", encoding="utf-8"
    )
    (app_dir / "Model.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('imported').touch()\n\n\nclass Net:\n    pass\n",
        encoding="utf-8",
    )
    manifest = json.loads((app_dir / "app.json").read_text(encoding="utf-8"))
    manifest["presets"] = {"fast": {"description": "", "set": ["iterations=2"]}}
    (app_dir / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    return app_dir


def test_describe_app_of_a_preset_does_not_import_the_app_s_model(tmp_path: Path) -> None:
    """Reading the manifest in the server process names the preset without importing the app's code."""
    app_dir = _app_with_a_model(tmp_path)

    payload = _service(tmp_path).describe_app(f"{app_dir}#fast")

    assert payload["preset"] == "fast" and not (app_dir / "imported").exists()


def test_export_app_of_a_preset_with_overrides_does_not_import_the_app_s_model(tmp_path: Path) -> None:
    """The export bakes the preset and the overrides into the copy by name, in the server process, importing nothing."""
    app_dir = _app_with_a_model(tmp_path)
    target = tmp_path / "exported"

    _service(tmp_path).export_app(f"{app_dir}#fast", str(target), config_overrides=["iterations=3"])

    assert not (app_dir / "imported").exists() and not (target / "imported").exists()
    assert "iterations: 3" in (target / "Prediction.yml").read_text(encoding="utf-8")


def test_export_app_refuses_a_preset_that_sets_the_seed_without_importing_the_model(tmp_path: Path) -> None:
    """A preset sets method parameters only: the server refuses one that sets the seed as a run would, by its path."""
    app_dir = _app_with_a_model(tmp_path)
    manifest = json.loads((app_dir / "app.json").read_text(encoding="utf-8"))
    manifest["presets"]["seeded"] = {"description": "", "set": ["Predictor.manual_seed=7"]}
    (app_dir / "app.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(Exception, match="the method's parameters"):
        _service(tmp_path).export_app(f"{app_dir}#seeded", str(tmp_path / "exported"))

    assert not (app_dir / "imported").exists() and not (tmp_path / "exported").exists()
