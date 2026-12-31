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

import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import konfai_apps.app as app_module
import konfai_apps.cli as apps_cli_module
import pytest
from konfai_apps.errors import AppRepositoryError


def test_main_apps_dispatches_local_infer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, object]] = []

    class DummyApp:
        def __init__(self, app_name: str, download: bool, force_update: bool) -> None:
            calls.append(("init", (app_name, download, force_update)))

        def infer(self, **kwargs) -> None:
            calls.append(("infer", kwargs))

    monkeypatch.setattr(app_module, "KonfAIApp", DummyApp)
    monkeypatch.setattr(app_module, "KonfAIAppClient", object)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "konfai-apps",
            "infer",
            "demo/app",
            "--inputs",
            str(tmp_path / "input.mha"),
            "--cpu",
            "2",
            "--prediction-file",
            "Prediction.custom.yml",
            "--tta",
            "2",
            "--mc",
            "1",
        ],
    )

    apps_cli_module.main_apps()

    assert calls[0] == ("init", ("demo/app", False, False))
    infer_kwargs = cast(dict[str, Any], calls[1][1])
    assert infer_kwargs["cpu"] == 2
    assert infer_kwargs["gpu"] == []
    assert infer_kwargs["prediction_file"] == "Prediction.custom.yml"
    assert infer_kwargs["tta"] == 2
    assert infer_kwargs["mc"] == 1
    assert infer_kwargs["inputs"] == [[(tmp_path / "input.mha").resolve()]]


def _run_apps_server(monkeypatch: pytest.MonkeyPatch, apps_config: Path) -> str:
    """Drive `main_apps_server` up to its `--apps` validation and return the exit message.

    `main_apps_server` opens with `import uvicorn`, so every path through it -- including the
    validation that never reaches `uvicorn.run` -- needs the server stack importable.
    """
    uvicorn = pytest.importorskip("uvicorn")

    def _refuse_to_serve(*args: object, **kwargs: object) -> None:
        # Both callers must exit during validation. Should that validation ever regress, falling
        # through to the real `uvicorn.run` would bind a port and serve forever, hanging the unit
        # suite instead of failing it -- so make reaching this point a loud failure.
        pytest.fail("main_apps_server reached uvicorn.run: --apps validation did not reject the config")

    monkeypatch.setattr(uvicorn, "run", _refuse_to_serve)
    # --auth off keeps the test on config validation instead of token resolution; delenv first so
    # the pop the CLI performs on a real inherited token is restored at teardown.
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setattr(sys, "argv", ["konfai-apps-server", "--auth", "off", "--apps", str(apps_config)])

    with pytest.raises(SystemExit) as excinfo:
        apps_cli_module.main_apps_server()
    return str(excinfo.value)


def test_the_app_server_names_its_extra_when_it_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The HTTP job server is an extra: without it, konfai-apps-server says how to install it."""
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    monkeypatch.setattr(sys, "argv", ["konfai-apps-server", "--apps", "apps.json"])

    with pytest.raises(SystemExit, match=r"konfai-apps\[server\]"):
        apps_cli_module.main_apps_server()


def test_main_apps_server_rejects_a_missing_apps_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # A mistyped --apps must name the path it could not find, not start a server with no apps.
    missing = tmp_path / "absent.json"

    assert str(missing) in _run_apps_server(monkeypatch, missing)


def test_main_apps_server_rejects_a_config_without_an_apps_list(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Valid JSON of the wrong shape must be refused up front: the server reads `apps` as a list, so
    # binding the port first would only surface the mistake on the first request.
    apps_config = tmp_path / "apps.json"
    apps_config.write_text(json.dumps({"applications": ["demo/app"]}), encoding="utf-8")

    assert "Invalid config file" in _run_apps_server(monkeypatch, apps_config)


def test_main_apps_server_check_validates_and_exits_without_serving(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # --check is a validation command: a CI job running it must get its answer back, not a server.
    uvicorn = pytest.importorskip("uvicorn")
    served: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: served.append(kwargs))
    monkeypatch.setattr(apps_cli_module, "get_app_repository_info", lambda app_id, force_update: app_id)
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setenv("KONFAI_APPS_CONFIG", "{}")  # the CLI publishes the config; restored at teardown
    apps_config = tmp_path / "apps.json"
    apps_config.write_text(json.dumps({"apps": ["demo/app"]}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["konfai-apps-server", "--auth", "off", "--apps", str(apps_config), "--check"])

    apps_cli_module.main_apps_server()

    assert "All apps validated successfully." in capsys.readouterr().out
    assert served == []


@pytest.mark.parametrize(
    "command",
    [
        ["fine-tune", "demo/app", "Tuned", "-d", "./Dataset", "-o", "."],
        ["fine-tune", "demo/app", "Tuned", "-d", "../other", "-o", "."],
        ["infer", "demo/app", "-i", "../other/in.mha", "-o", "../out", "--tmp-dir", "."],
    ],
    ids=["fine-tune-own-dataset", "fine-tune-other-dataset", "infer-tmp-dir"],
)
def test_an_app_run_in_a_project_refuses_to_delete_its_dataset(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, command: list[str]
) -> None:
    """fine-tune works in its --output and infer in its --tmp-dir, and both stage their inputs as
    ./Dataset: in a project directory that is the user's own data, refused and left in place."""
    project = tmp_path / "project"
    user_file = project / "Dataset" / "P000" / "CT.mha"
    user_file.parent.mkdir(parents=True)
    user_file.write_text("the only copy", encoding="utf-8")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "in.mha").write_bytes(b"volume")
    monkeypatch.chdir(project)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)
    monkeypatch.setattr(app_module.KonfAIApp, "__init__", lambda self, *args: None)
    monkeypatch.setattr(
        app_module.KonfAIApp,
        "app_repository",
        SimpleNamespace(get_inputs=dict, get_name=str, held=nullcontext, get_default_tta=int),
        raising=False,
    )
    monkeypatch.setattr(sys, "argv", ["konfai-apps", *command, "--cpu", "1"])

    with pytest.raises(SystemExit) as exited:
        apps_cli_module.main_apps()

    assert exited.value.code == 1
    assert "not staged by konfai-apps" in capsys.readouterr().err
    assert user_file.read_text(encoding="utf-8") == "the only copy"


def _app_cli_mains() -> dict[str, Any]:
    return {
        "konfai-apps": apps_cli_module.main_apps,
        "app-cli": apps_cli_module.build_app_cli("demo-konfai", "demo", resolve_app=lambda args: "./no_such_app"),
    }


@pytest.mark.parametrize("cli", ["konfai-apps", "app-cli"])
def test_a_refusal_prints_its_message_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, cli: str
) -> None:
    """A mistyped app directory: the refusal names the path, with no traceback, like the konfai CLI. It does
    not read "not found", which SlicerKonfAI takes for an app gone for good and drops from its list."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KONFAI_DEBUG", raising=False)
    app = ["./no_such_app"] if cli == "konfai-apps" else []
    monkeypatch.setattr(sys, "argv", [cli, "infer", *app, "-i", "in.mha", "--cpu", "1"])

    with pytest.raises(SystemExit) as exit_info:
        _app_cli_mains()[cli]()

    message = capsys.readouterr().err.strip()
    assert exit_info.value.code == 1
    assert message.startswith(f"[App repository] No app directory at '{tmp_path / 'no_such_app'}'")
    assert "not found" not in message.lower()


@pytest.mark.parametrize("cli", ["konfai-apps", "app-cli"])
def test_an_option_written_with_an_underscore_is_refused_by_its_one_spelling(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cli: str
) -> None:
    app = ["./no_such_app"] if cli == "konfai-apps" else []
    monkeypatch.setattr(sys, "argv", [cli, "infer", *app, "-i", "in.mha", "--ensemble_models", "CV_0.pt"])

    with pytest.raises(SystemExit) as exit_info:
        _app_cli_mains()[cli]()

    assert exit_info.value.code == 2
    assert "'--ensemble_models': it is written '--ensemble-models'" in capsys.readouterr().err


def test_an_app_cli_hands_uncertainty_its_references(monkeypatch: pytest.MonkeyPatch) -> None:
    """An app's own CLI takes --gt for uncertainty, as konfai-apps does, and hands it on."""
    seen: dict[str, Any] = {}

    class _App:
        def __init__(self, *args: Any) -> None:
            pass

        def uncertainty(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr("konfai_apps.app.KonfAIApp", _App)
    monkeypatch.setattr(sys, "argv", ["app-cli", "uncertainty", "-i", "stack.mha", "--gt", "fixed.fcsv", "--cpu", "1"])
    _app_cli_mains()["app-cli"]()
    assert [[Path(path).name for path in group] for group in seen["gt"]] == [["fixed.fcsv"]]


def test_dense_transforms_asks_the_run_for_a_field(monkeypatch: pytest.MonkeyPatch) -> None:
    """--dense-transforms, what a server's job gets for a caller that averages: the run writes no native form."""
    from konfai.utils.dataset import DENSE_TRANSFORMS_ENV

    seen: dict[str, Any] = {}

    class _App:
        def __init__(self, *args: Any) -> None:
            pass

        def infer(self, **kwargs: Any) -> None:
            seen["dense"] = os.environ.get(DENSE_TRANSFORMS_ENV)

    monkeypatch.setenv(DENSE_TRANSFORMS_ENV, "")  # recorded, so the run's own setting goes with the test
    monkeypatch.setattr("konfai_apps.app.KonfAIApp", _App)
    monkeypatch.setattr(
        sys, "argv", ["konfai-apps", "infer", "demo", "-i", "in.mha", "--dense-transforms", "--cpu", "1"]
    )
    apps_cli_module.main_apps()
    assert seen["dense"] == "1"


def test_the_server_hands_the_job_the_need_for_a_field() -> None:
    import asyncio

    from konfai_apps import app_server

    command = asyncio.run(app_server.infer.__wrapped__(app_name="demo", inputs=[], dense_transforms=True))
    assert "--dense-transforms" in command
    assert "--dense-transforms" not in asyncio.run(app_server.infer.__wrapped__(app_name="demo", inputs=[]))


def test_konfai_debug_keeps_the_refusal_traceback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KONFAI_DEBUG", "1")
    monkeypatch.setattr(sys, "argv", ["konfai-apps", "infer", "./no_such_app", "-i", "in.mha", "--cpu", "1"])

    with pytest.raises(AppRepositoryError, match="No app directory at"):
        apps_cli_module.main_apps()


def test_python_m_konfai_apps_runs_the_cli(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import runpy

    monkeypatch.setattr(sys, "argv", ["konfai-apps", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("konfai_apps", run_name="__main__")
    assert exit_info.value.code == 0 and "konfai-apps" in capsys.readouterr().out


def test_list_and_show_read_an_app_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from konfai_apps.errors import AppRepositoryError

    tasks = (("B_app", "segmentation"), ("A_app", "registration"), ("Other", "evaluation"), ("C_app", None))
    for name, task in tasks:
        (tmp_path / name).mkdir()
        manifest = {"display_name": name.upper(), "short_description": "Does.", "description": "Does it."}
        (tmp_path / name / "app.json").write_text(json.dumps({**manifest, "task": task, "tta": 0, "mc_dropout": 0}))
    (tmp_path / "not_an_app").mkdir()
    assert apps_cli_module.app_id(str(tmp_path), "A_app") == str(tmp_path / "A_app")
    assert apps_cli_module.app_id("org/repo@v1", "A_app") == "org/repo@v1:A_app"
    # an app whose app.json writes "task": null declares none, as one that leaves the key out
    assert [name for name, _ in apps_cli_module.list_apps(str(tmp_path), "registration")] == ["A_app", "C_app"]

    monkeypatch.setattr(sys, "argv", ["konfai-apps", "list", str(tmp_path)])
    apps_cli_module.main_apps()
    assert capsys.readouterr().out.splitlines()[:3] == ["A_app  A_APP", "       Does.", "B_app  B_APP"]

    config = "Predictor:\n  Model:\n    classpath: torch.nn:Identity\n    Identity:\n      iterations: 3\n"
    (tmp_path / "A_app" / "Prediction.yml").write_text(config)
    manifest = json.loads((tmp_path / "A_app" / "app.json").read_text())
    manifest["model_files"] = [{"repo_id": "org/models", "revision": "0" * 40, "filename": "net.pt"}]
    (tmp_path / "A_app" / "app.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["konfai-apps", "show", str(tmp_path / "A_app")])
    apps_cli_module.main_apps()
    out = capsys.readouterr().out
    assert out.startswith("A_app: A_APP\n\nDoes it.") and "torch.nn:Identity" in out and "  iterations = 3" in out
    assert "org/models:net.pt (not cached yet" in out and "model_files" not in out
    with pytest.raises(AppRepositoryError, match="Did you mean 'A_app'"):
        apps_cli_module.describe_app(str(tmp_path), "A_ap")


def test_show_reads_the_app_s_root_files_beside_nested_ones(tmp_path: Path) -> None:
    """A nested z/app.json or z/Prediction.yml is another file: show reads the root ones, as the run does."""
    app = tmp_path / "App"
    (app / "z").mkdir(parents=True)
    manifest = {"display_name": "ROOT", "short_description": "s", "description": "d", "tta": 0, "mc_dropout": 0}
    (app / "app.json").write_text(json.dumps(manifest))
    (app / "z" / "app.json").write_text(json.dumps({**manifest, "display_name": "NESTED"}))
    (app / "Prediction.yml").write_text("Predictor:\n  Model:\n    classpath: torch.nn:Identity\n")
    (app / "z" / "Prediction.yml").write_text("Predictor:\n  Model:\n    classpath: torch.nn:Tanh\n")

    described = apps_cli_module.describe_app(str(tmp_path), "App")

    assert described["manifest"]["display_name"] == "ROOT" and described["classpath"] == "torch.nn:Identity"


def test_show_names_the_model_a_preset_runs(tmp_path: Path) -> None:
    app = tmp_path / "App"
    app.mkdir()
    manifest = {"display_name": "A", "short_description": "s", "description": "d", "tta": 0, "mc_dropout": 0}
    manifest["presets"] = {"tanh": {"description": "", "set": ["Predictor.Model.classpath=torch.nn:Tanh"]}}
    (app / "app.json").write_text(json.dumps(manifest))
    (app / "Prediction.yml").write_text("Predictor:\n  Model:\n    classpath: torch.nn:Identity\n")

    assert apps_cli_module.describe_app(str(tmp_path), "App#tanh")["classpath"] == "torch.nn:Tanh"


def test_show_of_an_unlisted_app_with_a_wrong_preset_names_the_preset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A legacy app is left out of the listing and still opens by reference: a wrong #preset is the refusal."""
    from konfai_apps.errors import AppRepositoryError

    app = tmp_path / "App"
    app.mkdir()
    manifest = {"display_name": "A", "short_description": "s", "description": "d", "tta": 0, "mc_dropout": 0}
    (app / "app.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(apps_cli_module, "app_names", lambda repo: [])

    with pytest.raises(AppRepositoryError) as refused:
        apps_cli_module.describe_app(str(tmp_path), "App#nope")
    assert "No app" not in str(refused.value) and "nope" in str(refused.value)


def test_show_of_a_local_app_whose_folder_name_holds_a_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = tmp_path / "Demo#v1.2"
    app.mkdir()
    manifest = {"display_name": "D", "short_description": "s", "description": "d", "tta": 0, "mc_dropout": 0}
    (app / "app.json").write_text(json.dumps(manifest))
    (app / "Prediction.yml").write_text("Predictor:\n  Model:\n    classpath: torch.nn:Identity\n")
    monkeypatch.chdir(tmp_path.parent)  # 'Demo#v1.2' names nothing here: only the app's folder holds it

    repo, name = apps_cli_module._split_app(str(app))
    assert apps_cli_module.describe_app(repo, name)["manifest"]["display_name"] == "D"


def test_show_reads_a_model_an_included_block_holds(tmp_path: Path) -> None:
    app = tmp_path / "Demo"
    app.mkdir()
    manifest = {"display_name": "D", "short_description": "s", "description": "d", "tta": 0, "mc_dropout": 0}
    (app / "app.json").write_text(json.dumps(manifest))
    (app / "Prediction.yml").write_text("Predictor:\n  Model: !include model.yml\n")
    (app / "model.yml").write_text("classpath: torch.nn:Identity\n")

    assert apps_cli_module.describe_app(str(tmp_path), "Demo")["classpath"] == "torch.nn:Identity"


def test_a_run_option_reads_the_shipped_config_with_its_includes(tmp_path: Path) -> None:
    app = tmp_path / "Demo"
    app.mkdir()
    manifest = {"display_name": "D", "short_description": "s", "description": "d", "tta": 0, "mc_dropout": 0}
    (app / "app.json").write_text(json.dumps(manifest))
    (app / "Prediction.yml").write_text(
        "Predictor:\n  Model:\n    classpath: torch.nn:Identity\n  manual_seed: !include seed.yml\n"
    )
    (app / "seed.yml").write_text("value: 3\n")

    _info, config = apps_cli_module._shipped_config(str(app), None, "Prediction.yml")
    assert config["Predictor"]["manual_seed"]["value"] == 3


def test_show_takes_a_cached_empty_model_file_for_cached(capsys: pytest.CaptureFixture) -> None:
    described = {
        "manifest": {"display_name": "D"},
        "classpath": "torch.nn:Identity",
        "models": {"org/models:empty.pt": 0},
        "requirements": [],
        "parameters": {"values": {}, "constraints": {}},
    }
    apps_cli_module.print_app("D", described)
    assert "org/models:empty.pt (0 MB)" in capsys.readouterr().out


def test_list_reads_each_manifest_from_the_commit_it_listed(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    """Another process moving the cache's ref between the listing and the manifests' read mixes no two commits."""
    from konfai_apps import app_repository

    (hub.root / "org/demo/CT").mkdir(parents=True)
    (hub.root / "org/demo/CT/app.json").write_text(json.dumps({"display_name": "old"}), encoding="utf-8")
    old = Path(hub.fetch("org/demo", "CT/app.json")).parents[1]
    hub.COMMIT = "4567cdef" * 5
    (hub.root / "org/demo/CT/app.json").write_text(json.dumps({"display_name": "new"}), encoding="utf-8")
    is_legacy = app_repository.is_legacy

    def moved_meanwhile(app_json: Path) -> bool:
        (old.parents[1] / "refs" / "main").write_text(old.name, encoding="utf-8")
        return is_legacy(app_json)

    monkeypatch.setattr(app_repository, "is_legacy", moved_meanwhile)
    assert apps_cli_module.list_apps("org/demo") == [("CT", {"display_name": "new"})]


def test_list_and_show_print_a_manifests_control_characters_escaped(capsys: pytest.CaptureFixture) -> None:
    manifest = {"display_name": "D\x1b[2J", "short_description": "s\x07", "description": "d\r"}
    described = {
        "manifest": manifest,
        "classpath": "torch.nn:Identity",
        "models": {},
        "requirements": [],
        "parameters": {"values": {}, "constraints": {}},
        "presets": {"p": {"description": "x\x9b", "set": []}},
    }
    apps_cli_module.print_apps("konfai-apps", [("D", manifest)])
    apps_cli_module.print_app("D", described)
    out = capsys.readouterr().out
    assert not any(c in out for c in "\x1b\x07\r\x9b")
    assert all(text in out for text in ("D\\x1b[2J", "s\\x07", "x\\x9b"))


def test_main_apps_dispatches_infer_session_with_the_options_of_infer(monkeypatch: pytest.MonkeyPatch) -> None:
    """``infer --session``: no input, the app served with infer's own options; several references are refused, and
    an ensemble of references (no --session) dispatches as before, the session flag left out of its kwargs."""
    import konfai_apps.ensemble as ensemble_module
    import konfai_apps.interactive as interactive_module

    served: list[tuple] = []
    monkeypatch.setattr(interactive_module, "serve", lambda *args, **kwargs: served.append((args, kwargs)))
    monkeypatch.setattr(
        sys,
        "argv",
        ["konfai-apps", "infer", "demo/app", "--session", "--gpu", "0", "--set", "a=b", "--patch-size", "8", "8", "8"],
    )
    apps_cli_module.main_apps()
    ((args, kwargs),) = served
    # A server's session runs the app as it is: an option it would not apply is refused, the defaults go through.
    # Each named as it was given (an explicit --batch-size 0 is); a flag no session applies is refused.
    defaults = {
        "output": "out",
        "prediction_file": "Prediction.yml",
        "tta": None,
        "patch_size": None,
        "batch_size": None,
    }
    defaults |= {"config_overrides": None, "seed": None, "output_format": None}
    for flag, value in (
        ("--patch-size", {"patch_size": [8]}),
        ("--batch-size", {"batch_size": 0}),
        ("--seed", {"seed": 3}),
    ):
        with pytest.raises(AppRepositoryError, match=flag):
            apps_cli_module._serve_session("demo/app", [], object(), {**defaults, **value})
    with pytest.raises(AppRepositoryError, match="takes no --cpu"):  # it would get the server's first GPU
        apps_cli_module._serve_session("demo/app", [], object(), {**defaults, "cpu": 1})
    with pytest.raises(AppRepositoryError, match="no -uncertainty"):
        apps_cli_module._serve_session("demo/app", [], None, {**defaults, "uncertainty": True})
    apps_cli_module._serve_session("demo/app", [], object(), defaults)
    assert "ensemble_models" not in served.pop()[1]  # a parser without it: the session's default
    assert args == ("demo/app", [0], None)
    assert kwargs["config_overrides"] == ["a=b"] and kwargs["patch_size"] == [8, 8, 8] and kwargs["tta"] is None

    monkeypatch.setattr(sys, "argv", ["konfai-apps", "infer", "demo/a", "demo/b", "--session"])
    with pytest.raises(SystemExit):
        apps_cli_module.main_apps()

    ensembles: list[dict] = []
    monkeypatch.setattr(apps_cli_module, "_combine_of", lambda *args: "Mean")
    monkeypatch.setattr(
        ensemble_module, "infer_references", lambda *args, **kwargs: ensembles.append({**kwargs, "taken": args[-1]})
    )
    inputs = {"demo/a": ["Image", "Mask"], "demo/b": ["Image"]}
    monkeypatch.setattr(
        apps_cli_module,
        "get_app_repository_info",
        lambda app, force_update: SimpleNamespace(
            get_inputs=lambda: {name: SimpleNamespace(required=name == "Image") for name in inputs[app]}
        ),
    )
    command = ["konfai-apps", "infer", "demo/a", "demo/b", "-i", "x.mha", "-i", "mask.mha", "--cpu", "1"]
    monkeypatch.setattr(sys, "argv", command)
    apps_cli_module.main_apps()
    (kwargs,) = ensembles
    assert "session" not in kwargs and kwargs["taken"] == {"demo/a": 2, "demo/b": 1}


def test_an_ensemble_reduces_with_the_operator_its_members_run_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A preset or a --set choosing Predictor.combine runs each member with it: the ensemble reduces with it too, and
    two references that end up with different operators are refused."""
    from konfai_apps.presets import Preset

    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor:\n  combine: Mean\n", encoding="utf-8")

    class Info:
        def download_config_file(self) -> list[Path]:
            return [config]

        def get_presets(self) -> dict[str, Preset]:
            return {"median": Preset("median", "", ("Predictor.combine=Median",))}

    monkeypatch.setattr(apps_cli_module, "get_app_repository_info", lambda app_id, force_update: Info())
    combine_of = apps_cli_module._combine_of
    assert combine_of(["demo/app"], None, "Prediction.yml", None) == "Mean"
    assert combine_of(["demo/app#median"], None, "Prediction.yml", None) == "Median"
    assert combine_of(["demo/app#median"], None, "Prediction.yml", ["Predictor.combine=Vote"]) == "Vote"
    assert combine_of(["demo/app"], None, "Prediction.yml", ["Predictor.combine='Median'"]) == "Median"
    with pytest.raises(AppRepositoryError, match="differently"):
        combine_of(["demo/app", "demo/app#median"], None, "Prediction.yml", None)


def test_check_overrides_refuses_what_the_run_would_and_leaves_the_config_alone() -> None:
    from konfai_apps.app_repository import check_overrides
    from konfai_apps.errors import AppRepositoryError

    config = {"Predictor": {"Model": {"classpath": "torch.nn:Identity", "Identity": {"iterations": 3}}}}
    check_overrides(config, ["iterations=5"])
    assert config["Predictor"]["Model"]["Identity"]["iterations"] == 3
    with pytest.raises(AppRepositoryError, match="Did you mean 'iterations'"):
        check_overrides(config, ["iteration=5"])


def test_the_shared_options_refuse_a_uri_and_a_negative_gpu() -> None:
    import argparse

    from konfai_apps.options import add_device, local_path

    parser = argparse.ArgumentParser()
    add_device(parser)
    assert parser.parse_args(["--gpu", "0", "--force-update"]).force_update
    with pytest.raises(SystemExit):
        parser.parse_args(["--gpu", "-1"])
    with pytest.raises(argparse.ArgumentTypeError, match="URI"):
        local_path("s3://bucket/image.nii.gz")


def test_an_input_keeps_a_uri_and_the_output_refuses_one() -> None:
    """An input may be an OME-Zarr store by URI, read in place; the output and the temporary directory are
    written, so they are local paths."""
    import argparse

    parser = argparse.ArgumentParser()
    apps_cli_module._add_app_io(parser)

    args = parser.parse_args(["-i", "s3://bucket/x/fused.ome.zarr", "scan.mha", "-o", "out"])

    assert args.inputs == [["s3://bucket/x/fused.ome.zarr", Path("scan.mha").resolve()]]
    assert args.output == Path("out").resolve()
    with pytest.raises(SystemExit):
        parser.parse_args(["-i", "scan.mha", "-o", "s3://bucket/out"])


def test_an_image_of_the_hugging_face_cache_keeps_the_name_that_says_its_format(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The cache names a file after its content: the link alone says it is a ``.mha``. A link to a file that bears its
    extension is followed, as a header beside its pixels needs it."""
    (tmp_path / "blobs").mkdir()
    for name, blob in (("CT.mha", "18b49fa974d5"), ("kept.mha", "real.mha")):
        (tmp_path / "blobs" / blob).write_bytes(b"")
        (tmp_path / name).symlink_to(tmp_path / "blobs" / blob)
    seen: list[Path] = []

    class DummyApp(app_module.KonfAIApp):
        def __init__(self, app_name: str, download: bool, force_update: bool) -> None: ...

        @app_module.run_distributed_app
        def infer(self, inputs: list[list[Path]], **_: Any) -> None:  # type: ignore[override]
            seen.extend(source for source, _form in self._list_input_units(inputs[0]))

    monkeypatch.setattr(app_module, "KonfAIApp", DummyApp)
    given = [str(tmp_path / "CT.mha"), str(tmp_path / "kept.mha")]
    monkeypatch.setattr(sys, "argv", ["konfai-apps", "infer", "demo/app", "-i", *given, "--cpu", "1"])

    apps_cli_module.main_apps()

    assert seen == [tmp_path / "CT.mha", (tmp_path / "blobs" / "real.mha").resolve()]


@pytest.mark.parametrize("debug", ["0", "1"])
def test_an_out_of_memory_run_exits_with_its_own_code(
    debug: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """IMPACT-Reg runs a preset as a child and retries smaller on EXIT_OUT_OF_MEMORY: an out-of-memory error must end
    the process with it, not with a traceback and exit code 1. KONFAI_DEBUG=1 shows PyTorch's own message too."""
    import torch
    from konfai.utils.errors import EXIT_OUT_OF_MEMORY

    monkeypatch.setenv("KONFAI_DEBUG", debug)
    with pytest.raises(SystemExit) as stopped, apps_cli_module._exit_on_refusal():
        raise torch.cuda.OutOfMemoryError("what to do") from torch.cuda.OutOfMemoryError("Tried to allocate 4.35 GiB")
    assert stopped.value.code == EXIT_OUT_OF_MEMORY
    shown = capsys.readouterr().err
    assert shown.endswith("[KonfAI] out of GPU memory: what to do\n")
    assert ("Tried to allocate 4.35 GiB" in shown) == (debug == "1")


def test_publish_checks_the_app_then_uploads_it_under_the_konfai_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An app whose app.json does not load or that misses a declared weight is refused before anything is sent; a
    complete one goes to the repository, created when missing, whose card then declares the KonfAI library."""

    import huggingface_hub
    import konfai_apps.app_repository as repository_module

    app = tmp_path / "CT_SEG"
    app.mkdir()
    manifest = {"display_name": "CT", "short_description": "S.", "description": "S.", "tta": 0, "mc_dropout": 0}
    (app / "app.json").write_text(json.dumps({**manifest, "models": ["CV_0.pt"]}))
    sent: list[tuple] = []

    class _Hub:
        def create_repo(self, repo_id: str, exist_ok: bool, private: bool | None) -> None:
            sent.append(("repo", repo_id, exist_ok, private))

        def upload_folder(self, **kwargs: Any) -> SimpleNamespace:
            sent.append(("folder", kwargs["folder_path"], kwargs["path_in_repo"], kwargs["delete_patterns"]))
            return SimpleNamespace(commit_url="https://hf.co/org/apps/commit/1")

    monkeypatch.setattr(huggingface_hub, "HfApi", _Hub)
    monkeypatch.setattr(huggingface_hub, "metadata_update", lambda repo_id, data, **_: sent.append(("card", data)))
    monkeypatch.setattr(repository_module, "_release_tag", lambda repo_id: None)
    monkeypatch.delenv("KONFAI_DEBUG", raising=False)
    monkeypatch.setattr(sys, "argv", ["konfai-apps", "publish", str(app), "org/apps"])

    with pytest.raises(SystemExit):
        apps_cli_module.main_apps()
    assert "CV_0.pt" in capsys.readouterr().err and sent == []

    (app / "app.json").write_text("{not json")  # refused with its reason, not a traceback
    with pytest.raises(SystemExit):
        apps_cli_module.main_apps()
    assert "does not load as JSON" in capsys.readouterr().err and sent == []
    (app / "app.json").write_text(json.dumps({**manifest, "models": ["CV_0.pt"]}))

    (app / "CV_0.safetensors").write_bytes(b"")
    apps_cli_module.main_apps()
    assert sent == [
        ("repo", "org/apps", True, None),
        ("card", {"library_name": "konfai"}),
        ("folder", app, "CT_SEG", "*"),
    ]
    assert "org/apps:CT_SEG is published" in capsys.readouterr().out
