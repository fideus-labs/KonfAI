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
import os
import signal
import subprocess
import sys
import time
import types
from contextlib import nullcontext
from pathlib import Path

import pytest
from multipart_support import decode_multipart

# Before importing anything that pulls in FastAPI (app_server): a module-level import runs at collection,
# so pytestmark would skip too late and collection would error when FastAPI is absent.
pytest.importorskip("fastapi")

import konfai_apps.app as app_module
import konfai_apps.app_server as app_server
import torch
from konfai.utils.runtime import safe_torch_load
from ruamel.yaml import YAML

_MIN_CONFIG = "# modèle\nTrainer:\n  train_name: PLACEHOLDER\n"


def _write_src_checkpoint(path: Path) -> None:
    torch.save({"epoch": 10, "it": 100, "loss": 0.0, "Model": {}}, path)


def _run_local_fine_tune(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    lr: float | None,
    pass_lr: bool,
) -> list[float | None]:
    """Drive ``KonfAIApp.fine_tune`` locally with every heavy step stubbed, capturing the train ``lr``."""
    src_ckpt = tmp_path / "CV_0_src.pt"
    _write_src_checkpoint(src_ckpt)

    dataset_dir = tmp_path / "Dataset"
    dataset_dir.mkdir()

    output_dir = tmp_path / "Output"
    output_dir.mkdir()
    (output_dir / "Config.yml").write_text(_MIN_CONFIG, encoding="utf-8")

    captured: list[float | None] = []

    def fake_train(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured.append(kwargs.get("lr", "MISSING"))  # type: ignore[arg-type]
        model_config = Path(args[7])
        with open(model_config, encoding="utf-8") as file:
            data = YAML().load(file)
        produced_dir = Path(args[8]) / data["Trainer"]["train_name"]
        produced_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 0, "it": 5, "loss": 0.0, "Model": {}}, produced_dir / "out.pt")

    monkeypatch.setattr("konfai.trainer.train", fake_train)
    monkeypatch.setattr(app_module, "symlink", lambda *a, **k: None)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(  # type: ignore[attr-defined]
        held=nullcontext, install_fine_tune=lambda *a, **k: [("CV_0.pt", str(src_ckpt))]
    )

    call_kwargs: dict = {
        "dataset": dataset_dir,
        "name": "Run",
        "output": output_dir,
        "epochs": 1,
        "it_validation": 1,
        "models": ["CV_0"],
        "gpu": [],
        "cpu": 1,
        "quiet": True,
        "config_file": "Config.yml",
        "tmp_dir": output_dir,
    }
    if pass_lr:
        call_kwargs["lr"] = lr

    app.fine_tune(**call_kwargs)
    return captured


def test_local_fine_tune_reads_and_writes_its_config_in_utf_8_whatever_the_locale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ascii_locale
) -> None:
    assert _run_local_fine_tune(monkeypatch, tmp_path, lr=None, pass_lr=True) == [None]


def test_local_fine_tune_forwards_lr_to_train(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured = _run_local_fine_tune(monkeypatch, tmp_path, lr=0.03, pass_lr=True)
    assert captured == [0.03]


# A fine-tuning whose training is killed: every step before it is stubbed.
_KILLED_FINE_TUNE = """
import os, signal, sys, types
from contextlib import nullcontext
import konfai.trainer
import konfai_apps.app as app_module

konfai.trainer.train = lambda *args, **kwargs: os.kill(os.getpid(), signal.SIGKILL)
app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
app.app_repository = types.SimpleNamespace(held=nullcontext, install_fine_tune=lambda *a, **k: [("CV_0.pt", "CV_0.pt")])
app.fine_tune(dataset=sys.argv[1], output=sys.argv[2], tmp_dir=sys.argv[2], gpu=[], cpu=1, quiet=True)
"""


@pytest.mark.skipif(os.name != "posix", reason="the janitor is POSIX only")
def test_a_killed_fine_tune_leaves_no_temporary_folder(tmp_path: Path) -> None:
    scratch, dataset, output = (tmp_path / name for name in ("tmp", "Dataset", "Output"))
    for folder in (scratch, dataset, output):
        folder.mkdir()
    (output / "Config.yml").write_text(_MIN_CONFIG, encoding="utf-8")
    _write_src_checkpoint(output / "CV_0.pt")
    ended = subprocess.run(
        [sys.executable, "-c", _KILLED_FINE_TUNE, str(dataset), str(output)],
        env={**os.environ, "TMPDIR": str(scratch)},
        check=False,
    )
    assert ended.returncode == -signal.SIGKILL
    for _ in range(100):  # removed by another process, a moment later
        if not list(scratch.glob("konfai_finetune_*")):
            return
        time.sleep(0.1)
    pytest.fail("the killed fine-tuning left its temporary folder")


def test_local_fine_tune_forwards_config_overrides_to_install(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``config_overrides`` must reach ``install_fine_tune`` so the tweaks bake into the training config."""
    src_ckpt = tmp_path / "CV_0_src.pt"
    _write_src_checkpoint(src_ckpt)

    dataset_dir = tmp_path / "Dataset"
    dataset_dir.mkdir()
    output_dir = tmp_path / "Output"
    output_dir.mkdir()
    (output_dir / "Config.yml").write_text(_MIN_CONFIG, encoding="utf-8")

    captured: dict = {}

    def fake_install_fine_tune(*args, **kwargs):  # type: ignore[no-untyped-def]
        captured["overrides"] = args[6] if len(args) > 6 else kwargs.get("overrides")
        return [("CV_0.pt", str(src_ckpt))]

    def fake_train(*args, **kwargs):  # type: ignore[no-untyped-def]
        model_config = Path(args[7])
        with open(model_config, encoding="utf-8") as file:
            data = YAML().load(file)
        produced_dir = Path(args[8]) / data["Trainer"]["train_name"]
        produced_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 0, "it": 5, "loss": 0.0, "Model": {}}, produced_dir / "out.pt")

    monkeypatch.setattr("konfai.trainer.train", fake_train)
    monkeypatch.setattr(app_module, "symlink", lambda *a, **k: None)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(  # type: ignore[attr-defined]
        held=nullcontext, install_fine_tune=fake_install_fine_tune
    )

    app.fine_tune(
        dataset=dataset_dir,
        name="Run",
        output=output_dir,
        epochs=1,
        it_validation=1,
        models=["CV_0"],
        gpu=[],
        cpu=1,
        quiet=True,
        config_file="Config.yml",
        config_overrides=["iterations=300"],
        tmp_dir=output_dir,
    )

    assert captured["overrides"] == ["iterations=300"]


def test_local_fine_tune_defaults_lr_to_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured = _run_local_fine_tune(monkeypatch, tmp_path, lr=None, pass_lr=False)
    assert captured == [None]


def test_fine_tune_keeps_the_best_checkpoint_alone(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The bundle receives the run's checkpoint, not ``resume_latest.pt``, and none of the run's folders."""
    src_ckpt = tmp_path / "CV_0_src.pt"
    _write_src_checkpoint(src_ckpt)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "Config.yml").write_text(_MIN_CONFIG, encoding="utf-8")
    monkeypatch.chdir(bundle)

    def fake_train(*args, **kwargs):  # type: ignore[no-untyped-def]
        assert "epoch" not in safe_torch_load(args[2], "cpu"), "the run starts from the weights alone"
        with open(Path(args[7])) as file:
            data = YAML().load(file)
        produced = Path(args[8]) / data["Trainer"]["train_name"]
        produced.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 0, "it": 5, "loss": 0.0, "Model": {}}, produced / "out.pt")
        torch.save({"epoch": 1, "it": 10, "loss": 2.0, "Model": {}}, produced / "resume_latest.pt")

    monkeypatch.setattr("konfai.trainer.train", fake_train)
    monkeypatch.setattr(app_module, "symlink", lambda *a, **k: None)
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(  # type: ignore[attr-defined]
        held=nullcontext, install_fine_tune=lambda *a, **k: [("CV_0.pt", str(src_ckpt))]
    )
    app.fine_tune(
        dataset=tmp_path / "Dataset",
        name="Run",
        output=bundle,
        epochs=1,
        it_validation=1,
        models=["CV_0"],
        gpu=[],
        cpu=1,
        quiet=True,
        config_file="Config.yml",
        tmp_dir=bundle,
    )

    assert sorted(path.name for path in bundle.iterdir()) == ["CV_0.pt", "Config.yml"]
    assert torch.load(bundle / "CV_0.pt", weights_only=True)["loss"] == 0.0


def test_local_fine_tune_copies_subpackage_support_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An app whose code/config lives in a subpackage must be replicated into work_dir at its own path."""
    src_ckpt = tmp_path / "CV_0_src.pt"
    _write_src_checkpoint(src_ckpt)

    dataset_dir = tmp_path / "Dataset"
    dataset_dir.mkdir()

    output_dir = tmp_path / "Output"
    output_dir.mkdir()
    (output_dir / "Config.yml").write_text(_MIN_CONFIG, encoding="utf-8")
    # Support assets in subpackages (a relative-classpath sub-model + custom code) must survive the copy.
    (output_dir / "models").mkdir()
    (output_dir / "models" / "UNet.yml").write_text("Network:\n  type: UNet\n", encoding="utf-8")
    (output_dir / "custom").mkdir()
    (output_dir / "custom" / "__init__.py").write_text("", encoding="utf-8")
    (output_dir / "custom" / "loss.py").write_text("VALUE = 1\n", encoding="utf-8")

    seen: dict[str, bool] = {}

    def fake_train(*args, **kwargs):  # type: ignore[no-untyped-def]
        model_config = Path(args[7])
        work_dir = model_config.parent
        seen["nested_yml"] = (work_dir / "models" / "UNet.yml").is_file()
        seen["nested_py"] = (work_dir / "custom" / "loss.py").is_file()
        with open(model_config, encoding="utf-8") as file:
            data = YAML().load(file)
        produced_dir = Path(args[8]) / data["Trainer"]["train_name"]
        produced_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"epoch": 0, "it": 5, "loss": 0.0, "Model": {}}, produced_dir / "out.pt")

    monkeypatch.setattr("konfai.trainer.train", fake_train)
    monkeypatch.setattr(app_module, "symlink", lambda *a, **k: None)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(  # type: ignore[attr-defined]
        held=nullcontext, install_fine_tune=lambda *a, **k: [("CV_0.pt", str(src_ckpt))]
    )
    app.fine_tune(
        dataset=dataset_dir,
        name="Run",
        output=output_dir,
        epochs=1,
        it_validation=1,
        models=["CV_0"],
        gpu=[],
        cpu=1,
        quiet=True,
        config_file="Config.yml",
        tmp_dir=output_dir,
    )

    assert seen == {"nested_yml": True, "nested_py": True}


class _FakePostResponse:
    def __init__(self, captured: dict, files: list, data: dict) -> None:
        captured["files"] = files
        captured["data"] = data
        self.status_code = 200

    def raise_for_status(self) -> None:
        pass

    def json(self) -> dict:
        return {"job_id": "job-1"}

    def __enter__(self) -> "_FakePostResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def test_remote_client_fine_tune_sends_lr_in_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dataset_dir = tmp_path / "cohort"
    dataset_dir.mkdir()
    (dataset_dir / "case.txt").write_text("x", encoding="utf-8")

    captured: dict = {}

    def fake_post(url, data, headers, timeout, verify=True):  # type: ignore[no-untyped-def]
        files, form = decode_multipart(data)
        return _FakePostResponse(captured, files, form)

    monkeypatch.setattr(app_module.requests, "post", fake_post)
    monkeypatch.setattr(app_module.KonfAIAppClient, "stream_logs", lambda self, job_id: None)
    monkeypatch.setattr(app_module.KonfAIAppClient, "download_result", lambda self, job_id, output: None)

    client = app_module.KonfAIAppClient.__new__(app_module.KonfAIAppClient)
    client.app = "demo"  # type: ignore[attr-defined]
    client.remote_server = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_url=lambda: "http://server",
        get_headers=lambda: {},
        verify=True,
    )

    client.fine_tune(dataset=dataset_dir, output=tmp_path / "out", lr=0.03)

    assert float(captured["data"]["lr"]) == 0.03  # a form field travels as text


def test_server_fine_tune_cmd_adds_lr_when_provided() -> None:
    cmd = asyncio.run(app_server.fine_tune.__wrapped__(app_name="demo", dataset=None, lr=0.03))
    assert "--lr" in cmd
    assert cmd[cmd.index("--lr") + 1] == "0.03"


def test_server_fine_tune_cmd_omits_lr_by_default() -> None:
    cmd = asyncio.run(app_server.fine_tune.__wrapped__(app_name="demo", dataset=None))
    assert "--lr" not in cmd
