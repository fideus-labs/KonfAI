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

"""``--lr`` learning-rate override plumbing for fine-tuning (local, remote client, server)."""

import asyncio
import types
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from multipart_support import stub_remote_submission

# Before importing anything that pulls in FastAPI (app_server): a module-level import runs at collection,
# so pytestmark would skip too late and collection would error when FastAPI is absent.
pytest.importorskip("fastapi")

import konfai_apps.app as app_module
import konfai_apps.app_server as app_server
import torch
from konfai.utils.runtime import safe_torch_load
from ruamel.yaml import YAML

_MIN_CONFIG = "# modèle\nTrainer:\n  train_name: PLACEHOLDER\n"


def _run_local_fine_tune(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    seen: Callable[..., None],
    install: Callable[..., None] = lambda *args, **kwargs: None,
    **options: Any,
) -> Path:
    """Drive ``KonfAIApp.fine_tune`` locally with every heavy step stubbed, in the bundle it returns: ``install`` is
    given what the app's files are installed with, ``seen`` what the training is called with."""
    source = root / "CV_0_src.pt"
    torch.save({"epoch": 10, "it": 100, "loss": 0.0, "Model": {}}, source)
    (root / "Dataset").mkdir()
    output = root / "Output"
    output.mkdir(exist_ok=True)
    (output / "Config.yml").write_text(_MIN_CONFIG, encoding="utf-8")

    def fake_install(*args, **kwargs):  # type: ignore[no-untyped-def]
        install(*args, **kwargs)
        return [("CV_0.pt", str(source))]

    def fake_train(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen(*args, **kwargs)
        with open(Path(args[7]), encoding="utf-8") as file:
            data = YAML().load(file)
        produced = Path(args[8]) / data["Trainer"]["train_name"]
        produced.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 0, "it": 5, "loss": 0.0, "Model": {}}, produced / "out.pt")
        torch.save({"epoch": 1, "it": 10, "loss": 2.0, "Model": {}}, produced / "resume_latest.pt")

    monkeypatch.setattr("konfai.trainer.train", fake_train)
    monkeypatch.setattr(app_module, "symlink", lambda *a, **k: None)
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(  # type: ignore[attr-defined]
        held=nullcontext, install_fine_tune=fake_install
    )
    app.fine_tune(
        dataset=root / "Dataset",
        name="Run",
        output=output,
        epochs=1,
        it_validation=1,
        models=["CV_0"],
        gpu=[],
        cpu=1,
        quiet=True,
        config_file="Config.yml",
        tmp_dir=output,
        **options,
    )
    return output


def test_local_fine_tune_reads_and_writes_its_config_in_utf_8_whatever_the_locale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ascii_locale
) -> None:
    trained: list[str] = []
    _run_local_fine_tune(monkeypatch, tmp_path, lambda *args, **_: trained.append(Path(args[7]).name))
    assert trained == ["Config_CV_0.yml"]


@pytest.mark.parametrize("options", [{}, {"lr": None}, {"lr": 0.03}], ids=["no lr", "none", "0.03"])
def test_local_fine_tune_forwards_lr_to_train(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, options: dict) -> None:
    captured: list[float | None] = []
    _run_local_fine_tune(monkeypatch, tmp_path, lambda *_, **kwargs: captured.append(kwargs["lr"]), **options)
    assert captured == [options.get("lr")]


def test_local_fine_tune_forwards_config_overrides_to_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``config_overrides`` must reach ``install_fine_tune`` so the tweaks bake into the training config."""
    captured: list = []
    _run_local_fine_tune(
        monkeypatch,
        tmp_path,
        lambda *_, **__: None,
        install=lambda *args, **kwargs: captured.append(args[6] if len(args) > 6 else kwargs.get("overrides")),
        config_overrides=["iterations=300"],
    )
    assert captured == [["iterations=300"]]


def test_fine_tune_keeps_the_best_checkpoint_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The bundle receives the run's checkpoint, not ``resume_latest.pt``, and none of the run's folders."""

    def starts_from_the_weights_alone(*args, **_) -> None:  # type: ignore[no-untyped-def]
        assert "epoch" not in safe_torch_load(args[2], "cpu")

    bundle = _run_local_fine_tune(monkeypatch, tmp_path, starts_from_the_weights_alone)

    assert sorted(path.name for path in bundle.iterdir()) == ["CV_0.pt", "Config.yml"]
    assert torch.load(bundle / "CV_0.pt", weights_only=True)["loss"] == 0.0


def test_local_fine_tune_copies_subpackage_support_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An app whose code/config lives in a subpackage must be replicated into work_dir at its own path."""
    # Support assets in subpackages (a relative-classpath sub-model + custom code) must survive the copy.
    support = {"models/UNet.yml": "Network:\n  type: UNet\n", "custom/__init__.py": "", "custom/loss.py": "VALUE = 1\n"}
    for name, text in support.items():
        path = tmp_path / "Output" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    seen: list[bool] = []
    _run_local_fine_tune(
        monkeypatch,
        tmp_path,
        lambda *args, **_: seen.extend((Path(args[7]).parent / name).is_file() for name in support),
    )
    assert seen == [True, True, True]


def test_remote_client_fine_tune_sends_lr_in_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dataset_dir = tmp_path / "cohort"
    dataset_dir.mkdir()
    (dataset_dir / "case.txt").write_text("x", encoding="utf-8")

    captured = stub_remote_submission(monkeypatch)
    captured["client"].fine_tune(dataset=dataset_dir, output=tmp_path / "out", lr=0.03)

    assert float(captured["data"]["lr"]) == 0.03  # a form field travels as text


def test_server_fine_tune_cmd_adds_lr_when_provided() -> None:
    cmd = asyncio.run(app_server.fine_tune.__wrapped__(app_name="demo", dataset=None, lr=0.03))
    assert "--lr" in cmd
    assert cmd[cmd.index("--lr") + 1] == "0.03"


def test_server_fine_tune_cmd_omits_lr_by_default() -> None:
    cmd = asyncio.run(app_server.fine_tune.__wrapped__(app_name="demo", dataset=None))
    assert "--lr" not in cmd
