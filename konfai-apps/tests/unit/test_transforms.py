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

"""Tests for ``konfai_apps.transforms``: the KonfAIInference chain stage."""

import json
import sys
import types
from pathlib import Path

import konfai_apps
import numpy as np
import pytest
import torch
from konfai.utils.dataset import Attribute
from konfai_apps.transforms import KonfAIInference

_APP = {"repo_id": "Org/Repo", "model_name": "tiny", "checkpoints_name": ["fold_0"]}


@pytest.fixture(autouse=True)
def _ambient_ports_survive(monkeypatch: pytest.MonkeyPatch):
    """infer_entry pops both port vars from the real environment; registering them with monkeypatch
    makes teardown put an ambient value back instead of leaking the deletion into the session."""
    monkeypatch.delenv("KONFAI_MASTER_PORT", raising=False)
    monkeypatch.delenv("KONFAI_TENSORBOARD_PORT", raising=False)


@pytest.mark.parametrize("token", ["mha", "omezarr"])
def test_konfai_inference_reassembles_channels_in_case_order_whatever_the_output_format(tmp_path, token):
    """Per-channel outputs are stacked in case order, read in the format the nested run wrote; its stack is not one."""
    pytest.importorskip("zarr")
    from konfai.utils.dataset import Dataset

    dataset = Dataset(str(tmp_path / "Output" / "Prediction"), token)
    for i in reversed(range(3)):
        dataset.write("Volume", f"P{i:03d}", np.full((1, 2, 2, 2), float(i * 10), dtype=np.float32), Attribute())
    dataset.write("InferenceStack", "P000", np.zeros((2, 2, 2, 2), dtype=np.float32), Attribute())

    result = KonfAIInference._reassemble_output(tmp_path / "Output", 3)

    assert list(result.shape) == [3, 2, 2, 2]
    assert [float(result[i].mean()) for i in range(3)] == [0.0, 10.0, 20.0]


def test_konfai_inference_forwards_configured_repo_and_model(monkeypatch):
    """A custom repo/model is forwarded verbatim to the KonfAIApp spec, not the default."""
    captured = {}

    class _FakeKonfAIApp:
        def __init__(self, spec, *args):
            captured["spec"] = spec

        def infer(self, *args, **kwargs):
            captured["infer"] = (args, kwargs)

    fake_module = types.ModuleType("konfai_apps")
    fake_module.KonfAIApp = _FakeKonfAIApp
    monkeypatch.setitem(sys.modules, "konfai_apps", fake_module)

    transform = KonfAIInference(
        repo_id="acme/Custom-KonfAI",
        model_name="CustomModel",
        checkpoints_name=["fold_1"],
        number_of_mc=3,
    )
    transform.infer_entry(Path("dataset"), Path("output"), [])

    assert captured["spec"] == "acme/Custom-KonfAI:CustomModel"
    assert captured["infer"][1]["mc"] == 3  # refused there, as any run's


def test_konfai_inference_prints_the_refusal_of_an_app_that_is_not_found(tmp_path: Path, monkeypatch, capsys) -> None:
    """The child exits 1 on a printed message, whether the app is refused as it is resolved or as it runs."""
    monkeypatch.delenv("KONFAI_DEBUG", raising=False)
    (tmp_path / "Repo").mkdir()
    stage = KonfAIInference(repo_id=str(tmp_path / "Repo"), model_name="absent", checkpoints_name=[])
    with pytest.raises(SystemExit) as stopped:
        stage.infer_entry(tmp_path, tmp_path, [])
    assert stopped.value.code == 1
    assert "absent" in capsys.readouterr().err


def test_konfai_inference_raises_clear_error_inside_daemon_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    transform = KonfAIInference(**_APP)

    class DaemonProcess:
        daemon = True

    monkeypatch.setattr("konfai_apps.transforms.current_process", lambda: DaemonProcess())

    with pytest.raises(RuntimeError, match=r"Dataset\.num_workers: 0"):
        transform("CASE_000", torch.zeros(1, 4, 4), Attribute())


def test_konfai_inference_forwards_config_overrides_to_the_nested_run(monkeypatch: pytest.MonkeyPatch) -> None:
    # The nested run is tunable from the calling code via the generic --set mechanism (not for shrinking a
    # trained patch_size (that hurts the result), but for any legitimate config knob).
    recorded: dict[str, object] = {}

    class FakeKonfAIApp:
        def __init__(self, ref: str, download: bool, force_update: bool) -> None:
            recorded["ref"] = ref

        def infer(self, *args: object, **kwargs: object) -> None:
            recorded["config_overrides"] = kwargs.get("config_overrides")

    monkeypatch.setattr(konfai_apps, "KonfAIApp", FakeKonfAIApp)
    overrides = ["iterations=300"]
    transform = KonfAIInference(**_APP, config_overrides=overrides)
    transform.infer_entry(Path("/tmp/in"), Path("/tmp/out"), [0])

    assert recorded["ref"] == "Org/Repo:tiny"
    assert recorded["config_overrides"] == overrides


def test_konfai_inference_targets_the_ranks_own_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """A TRANSFORM chain routes its tensors to the rank's device, and the nested inference
    must run there too, not on every device the launch was given (a two-GPU prediction per rank)."""
    import konfai_apps.transforms as transform_module

    pytest.importorskip("SimpleITK")
    launched: dict[str, list[int]] = {}

    class _Process:
        exitcode = 0

        def __init__(self, target, args):
            launched["gpu"] = list(args[2])

        def start(self) -> None:
            pass

        def join(self) -> None:
            pass

    class _Context:
        Process = _Process

    monkeypatch.setattr(transform_module, "get_context", lambda _method: _Context())
    monkeypatch.setattr(transform_module, "cuda_visible_devices", lambda: [4, 7])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)  # local rank 1
    monkeypatch.setattr(
        KonfAIInference, "_reassemble_output", staticmethod(lambda _dir, _cases: torch.zeros(1, 2, 2, 2))
    )
    attributes = Attribute()
    attributes["Origin"] = np.zeros(3)
    attributes["Spacing"] = np.ones(3)
    attributes["Direction"] = np.eye(3).reshape(-1)
    KonfAIInference(**_APP)("case", torch.zeros(1, 2, 2, 2), attributes)
    assert launched["gpu"] == [7], "the rank's own device, in the launch's numbering"


def _chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arguments: dict):
    """The chain of one ``KonfAIInference`` stage a Prediction.yml gives ``arguments``, not bound yet."""
    from konfai.data.data_manager import GroupTransform
    from konfai.data.transform import TransformLoader

    config = tmp_path / "Prediction.yml"
    config.write_text(
        "Predictor:\n  Dataset:\n    groups_src:\n      Volume_0:\n        groups_dest:\n          MASK:\n"
        f"            transforms:\n              konfai_apps.transforms:KonfAIInference: {json.dumps(arguments)}\n"
    )
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setenv("KONFAI_ROOT", "Predictor")
    return GroupTransform(
        transforms={"konfai_apps.transforms:KonfAIInference": TransformLoader()}, patch_transforms=None
    )


def test_a_konfai_inference_stage_that_names_no_app_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from konfai.utils.errors import ConfigError

    with pytest.raises(ConfigError, match=r"missing required key .*repo_id"):
        _chain(tmp_path, monkeypatch, {}).prepare("Volume_0", "MASK")


def test_a_bound_konfai_inference_turns_the_loader_workers_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage spawns the nested run itself, which a daemonic DataLoader worker cannot: bound from
    the bare name a published config spells, it keeps the loader in the main process."""
    from konfai.data.data_manager import DataPrediction, Group

    chain = _chain(tmp_path, monkeypatch, _APP)
    dataset = DataPrediction(
        augmentations=None, num_workers=2, groups_src={"Volume_0": Group(groups_dest={"MASK": chain})}
    )

    chain.prepare("Volume_0", "MASK")
    dataset._configure_data_loading(use_cache=False)

    assert isinstance(chain.transforms[0], KonfAIInference)
    assert dataset.dataLoader_args["num_workers"] == 0
