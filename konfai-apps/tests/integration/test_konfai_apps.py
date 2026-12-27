# Copyright (c) 2025-2026 Valentin Boussot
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

import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
from konfai.utils.runtime import save_weights
from konfai_apps.check import unstated
from safetensors import safe_open

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[3]
KONFAI_APPS_ROOT = REPO_ROOT / "konfai-apps"
#: The apps CLI as a subprocess, importing this checkout's own code ahead of any installed copy.
_APPS = [
    sys.executable,
    "-c",
    f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); sys.path.insert(0, {str(KONFAI_APPS_ROOT)!r}); "
    "from konfai_apps.cli import main_apps; main_apps()",
]
WORKFLOW_ASSETS_DIR = REPO_ROOT / "tests" / "assets" / "Workflows"
SimpleITK = pytest.importorskip("SimpleITK")


@pytest.fixture(autouse=True)
def _own_tiny_synth(monkeypatch: pytest.MonkeyPatch) -> None:
    """An app imports its own ``TinySynth``, not the one a core test left loaded in the same process."""
    monkeypatch.delitem(sys.modules, "TinySynth", raising=False)


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    package_paths = f"{KONFAI_APPS_ROOT}{os.pathsep}{REPO_ROOT}"
    env["PYTHONPATH"] = package_paths if not pythonpath else f"{package_paths}{os.pathsep}{pythonpath}"
    return subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        check=False,
        env=env,
        cwd=cwd,
    )


def _write_image(path: Path, array: np.ndarray, pixel_id: int) -> None:
    image = SimpleITK.GetImageFromArray(array)
    image.SetSpacing((1.0, 1.0, 1.0))
    image = SimpleITK.Cast(image, pixel_id)
    SimpleITK.WriteImage(image, str(path))


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise AssertionError(f"Expected JSON file does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _single_case_metric(path: Path, *, expected_metric_suffix: str) -> float:
    data = _read_json(path)
    assert "case" in data and len(data["case"]) == 1, path
    metric_name, case_values = next(iter(data["case"].items()))
    assert metric_name.endswith(expected_metric_suffix), metric_name
    assert case_values.keys() == {"P000"}
    value = float(case_values["P000"])
    assert np.isfinite(value), metric_name
    return value


def _write_local_synthesis_app(app_dir: Path) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Tiny Synth",
                "description": "Tiny local synthesis app for integration testing",
                "short_description": "Tiny synth",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["tiny_0.safetensors", "tiny_1.safetensors"],
                "inputs": {
                    "Volume_0": {
                        "display_name": "MR",
                        "volume_type": "VOLUME",
                        "required": True,
                    }
                },
                "outputs": {
                    "sCT": {
                        "display_name": "sCT",
                        "volume_type": "VOLUME",
                        "required": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "Prediction.yml").write_text(
        textwrap.dedent(
            """
            Predictor:
              Model:
                classpath: TinySynth:TinySynthNet
                TinySynthNet:
                  outputs_criterions: None
              Dataset:
                groups_src:
                  Volume_0:
                    groups_dest:
                      MR:
                        transforms: None
                        patch_transforms: None
                        is_input: true
                augmentations: None
                Patch:
                  patch_size: [1, 16, 16]
                  overlap: None
                  mask: None
                  pad_value: 0
                  extend_slice: 0
                subset: None
                filter: None
                dataset_filenames:
                  - ./Dataset:a:mha
                use_cache: false
                batch_size: 16
              outputs_dataset:
                Head:Tanh:
                  OutputDataset:
                    name_class: OutputDataset
                    before_reduction_transforms: None
                    after_reduction_transforms:
                      InferenceStack:
                        dataset: Predictions/TinyApp/Output:mha
                        name: InferenceStack
                        mode: mean
                    final_transforms:
                      TensorCast:
                        dtype: float32
                        inverse: false
                    dataset_filename: Dataset:mha
                    group: sCT
                    same_as_group: Volume_0:MR
                    patch_combine: None
                    inverse_transform: false
                    reduction: Mean
                    Mean: {}
              train_name: TinyApp
              manual_seed: 0
              gpu_checkpoints: None
              autocast: false
              combine: Concat
              data_log: None
              Concat: {}
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (app_dir / "Evaluation.yml").write_text(
        textwrap.dedent(
            """
            Evaluator:
              metrics:
                Output:
                  targets_criterions:
                    Reference;Mask:
                      criterions_loader:
                        MAE:
                          reduction: mean
              Dataset:
                groups_src:
                  Mask_0:
                    groups_dest:
                      Mask:
                        transforms: None
                  Volume_0:
                    groups_dest:
                      Output:
                        transforms: None
                  Reference_0:
                    groups_dest:
                      Reference:
                        transforms: None
                subset: None
                dataset_filenames:
                  - ./Dataset:a:mha
                validation: None
              train_name: TinyApp
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (app_dir / "Uncertainty.yml").write_text(
        textwrap.dedent(
            """
            Evaluator:
              metrics:
                Uncertainty:
                  targets_criterions:
                    None:
                      criterions_loader:
                        Mean:
                          name: Uncertainty
              Dataset:
                groups_src:
                  Volume_0:
                    groups_dest:
                      Uncertainty:
                        transforms:
                          Variance: {}
                          Save:
                            dataset: ./Uncertainties/TinyApp/Output:mha
                            group: None
                subset: None
                dataset_filenames:
                  - ./Dataset:mha
                validation: None
              train_name: TinyApp
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    (app_dir / "TinySynth.py").write_text(
        (WORKFLOW_ASSETS_DIR / "TinySynth.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    spec = importlib.util.spec_from_file_location("TinySynth", app_dir / "TinySynth.py")
    if spec is None or spec.loader is None:
        raise AssertionError("Failed to load TinySynth test module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.TinySynthNet()
    with torch.no_grad():
        model.Projection.weight.fill_(1.0)
        model.Projection.bias.zero_()

    checkpoint = {"Model": model.network_states()}
    save_weights(checkpoint, app_dir / "tiny_0.safetensors")
    save_weights(checkpoint, app_dir / "tiny_1.safetensors")


def test_an_app_session_gives_what_infer_writes_for_named_cases_sharing_one_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``KonfAIApp.session``: cases named by the caller, an image held once and shared by the cases naming it without
    a copy, a file named relative to the caller's directory; each case's outputs are what ``infer`` writes for it, the
    caller's console stays its own between two predictions, and the app's modules leave with the session."""
    import dataclasses

    from konfai.utils.dataset.memory_file import held
    from konfai.utils.errors import ConfigError
    from konfai_apps.app import KonfAIApp
    from konfai_apps.errors import AppRepositoryError

    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    first = np.linspace(-0.8, 0.8, 16 * 16, dtype=np.float32).reshape(1, 16, 16)
    _write_image(tmp_path / "a.mha", first, SimpleITK.sitkFloat32)
    _write_image(tmp_path / "b.mha", -0.5 * first, SimpleITK.sitkFloat32)
    monkeypatch.chdir(tmp_path)
    app = KonfAIApp(str(app_dir), False, False)
    app.infer([[tmp_path / "a.mha", tmp_path / "b.mha"]], tmp_path / "out", gpu=[], cpu=1, quiet=True)
    written = [
        SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(next((tmp_path / "out").rglob(f"P00{i}/sCT.mha")))))
        for i in range(2)
    ]

    console = sys.stdout
    with app.session(gpu=[]) as session:
        assert sys.stdout is console, "the caller's console is its own while the session is open"
        image = session.image("a.mha")
        with pytest.raises(dataclasses.FrozenInstanceError):
            image.data = first  # type: ignore[misc]
        with pytest.raises(TypeError):
            image.attributes["Spacing"] = "[2. 2. 2.]"  # type: ignore[index]
        points = np.zeros((2, 3))  # the caller's own array: what the session holds of it is a copy
        assert not np.shares_memory(session.image((points, ["a", "b"])).data, points)
        with pytest.raises(ConfigError, match="session is open"):
            app.infer([[tmp_path / "a.mha"]], tmp_path / "again", gpu=[], cpu=1, quiet=True)
        outputs = session.predict({"first": [image], "second": ["b.mha"], "again": [image]})
        inputs = held(session._core._inputs)
        assert all(np.shares_memory(inputs[f"Volume_0/{case}~1"][0], image.data) for case in ("first", "again"))
    with pytest.raises(AppRepositoryError, match="closed"):
        session.predict({"first": [image]})
    assert sorted(outputs) == ["again", "first", "second"]
    for case, expected in (("first", written[0]), ("second", written[1]), ("again", written[0])):
        np.testing.assert_allclose(
            SimpleITK.GetArrayFromImage(outputs[case]["sCT"]), expected, rtol=0, atol=1e-6, err_msg=case
        )
    assert "TinySynth" not in sys.modules


def test_an_app_session_reads_a_folder_volume_at_the_level_infer_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A volume that is a folder (an OME-Zarr store here, a DICOM series alike) is read as infer reads it: at the
    pyramid level the app's config reads its cases at."""
    pytest.importorskip("ngff_zarr")
    from konfai.utils.ome_zarr import write_ome_zarr
    from konfai_apps.app import KonfAIApp

    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    config = app_dir / "Prediction.yml"
    config.write_text(config.read_text().replace("./Dataset:a:mha", "./Dataset:a:omezarr@1"))
    volume = np.linspace(-0.8, 0.8, 16**3, dtype=np.float32).reshape(1, 16, 16, 16)
    write_ome_zarr(str(tmp_path / "a.ome.zarr"), volume, spacing=[1.0] * 3, origin=[0.0] * 3, scale_factors=[2])
    monkeypatch.chdir(tmp_path)
    with KonfAIApp(str(app_dir), False, False).session(gpu=[]) as session:
        assert session.image("a.ome.zarr").data.shape == (1, 8, 8, 8)


def test_infer_session_takes_events_and_writes_each_prediction_as_infer_writes_it(tmp_path: Path) -> None:
    """``konfai-apps infer <app> --session -o out``: an Image and an Object event make a Prediction, its outputs the
    files ``infer`` writes for the same image; a refused event changes nothing, an event sent again gets its first
    answer; the journal holds the Session, every event taken and every Prediction, in order."""
    from konfai_apps.interactive import JOURNAL, event

    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    first = np.linspace(-0.8, 0.8, 16 * 16, dtype=np.float32).reshape(1, 16, 16)
    _write_image(tmp_path / "a.mha", first, SimpleITK.sitkFloat32)
    _write_image(tmp_path / "b.mha", -0.5 * first, SimpleITK.sitkFloat32)
    for name in ("a", "b"):
        infer = [
            *_APPS,
            "infer",
            str(app_dir),
            "-i",
            str(tmp_path / f"{name}.mha"),
            "-o",
            str(tmp_path / f"infer_{name}"),
        ]
        assert run([*infer, "--cpu", "1", "-q"]).returncode == 0
    a_object = event("Object", "add", "/images/a/objects/o", {"inputs": [{"image": "a"}]})
    events = [
        event("Image", "add", "/images/a", {"uri": "a.mha"}),
        a_object,
        event("Image", "add", "/images/missing", {"uri": "missing.mha"}),
        a_object,  # sent again: its Prediction, not run again
        event("Image", "add", "/images/b", {"uri": "b.mha"}),
        event("Object", "add", "/images/b/objects/o2", {"inputs": [{"image": "b"}]}),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(KONFAI_APPS_ROOT), str(REPO_ROOT), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [*_APPS, "infer", str(app_dir), "--session", "--cpu", "1", "-o", "out"],
        input="".join(json.dumps(sent) + "\n" for sent in events),
        text=True,
        capture_output=True,
        check=False,
        env=env,
        cwd=tmp_path,
    )
    said = [
        json.loads(line.removeprefix("konfai-session:"))
        for line in result.stdout.splitlines()
        if line.startswith("konfai-session:")
    ]
    assert [message.get("type", "refused" if "refused" in message else None) for message in said] == [
        "Session",
        "Image",
        "Object",
        "Prediction",
        "refused",
        "Prediction",
        "Image",
        "Object",
        "Prediction",
    ], result.stdout + result.stderr
    assert said[5] == said[3]  # the Prediction sent again
    journal = [json.loads(line) for line in (tmp_path / "out" / JOURNAL).read_text().splitlines()]
    assert journal == [message for index, message in enumerate(said) if index not in (4, 5)]
    for name, case, prediction in (("a", "O0000", said[3]), ("b", "O0001", said[8])):
        (written,) = prediction["data"]["outputs"].values()
        reference = next((tmp_path / f"infer_{name}").rglob("*/sCT.mha"))
        dataset, _, group = reference.parts[-3:]  # <dataset>/<case>/<group> as infer writes it, each object its case
        assert Path(written["path"]).parts[-3:] == (dataset, case, group)
        np.testing.assert_allclose(
            SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(tmp_path / "out" / written["path"]))),
            SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(reference))),
            rtol=0,
            atol=1e-6,
        )
        assert set(prediction["data"]["records"]) >= {"Prediction.yml", "Weights.json"}
    # A batch infer writes the same journal: its case as the session's Image, Object and Prediction, its files named by
    # their signature (it holds no data); replayed in a session, identical.
    batch = [json.loads(line) for line in (tmp_path / "infer_a" / JOURNAL).read_text().splitlines()]
    assert [entry["type"] for entry in batch] == ["Session", "Image", "Object", "Prediction", "Image"]
    assert batch[0]["data"]["app"]["app"] == said[0]["data"]["app"]["app"]
    assert all("signature" in output for output in batch[3]["data"]["outputs"].values())
    replayed = subprocess.run(
        [*_APPS, "replay", str(tmp_path / "infer_a" / JOURNAL), "--cpu", "1"],
        text=True,
        capture_output=True,
        env=env,
        cwd=tmp_path,
    )
    assert replayed.returncode == 0, replayed.stdout + replayed.stderr
    report = json.loads((tmp_path / "infer_a" / "replay" / "replay.json").read_text())
    assert report["identical"] == 1 and all(report["images"].values())


def test_replay_sends_a_journal_again_identical_and_compares_another_app_on_the_same_interactions(
    tmp_path: Path,
) -> None:
    """``konfai-apps replay``: a session's journal sent again to a new session gives the same predictions (the same
    hashes, the environment the same); sent to another app with the same inputs, each prediction is compared."""
    import shutil

    from konfai_apps.interactive import event

    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    other = tmp_path / "TwiceApp"
    shutil.copytree(app_dir, other)
    spec = importlib.util.spec_from_file_location("TinySynthTwice", other / "TinySynth.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TinySynthNet()
    with torch.no_grad():
        model.Projection.weight.fill_(2.0)
        model.Projection.bias.zero_()
    for name in ("tiny_0.safetensors", "tiny_1.safetensors"):
        save_weights({"Model": model.network_states()}, other / name)
    _write_image(
        tmp_path / "a.mha", np.linspace(-0.8, 0.8, 256, dtype=np.float32).reshape(1, 16, 16), SimpleITK.sitkFloat32
    )
    events = [
        event("Image", "add", "/images/a", {"uri": "a.mha"}),
        event("Object", "add", "/images/a/objects/o", {"inputs": [{"image": "a"}]}),
        event("Object", "update", "/images/a/objects/o", {"inputs": [{"image": "a"}]}),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(KONFAI_APPS_ROOT), str(REPO_ROOT), env.get("PYTHONPATH", "")])
    session = subprocess.run(
        [*_APPS, "infer", str(app_dir), "--session", "--cpu", "1", "-o", "out"],
        input="".join(json.dumps(sent) + "\n" for sent in events),
        text=True,
        capture_output=True,
        check=False,
        env=env,
        cwd=tmp_path,
    )
    assert session.returncode == 0, session.stdout + session.stderr
    journal = tmp_path / "out" / "konfai-session.jsonl"
    same = subprocess.run(
        [*_APPS, "replay", str(journal), "--cpu", "1"], text=True, capture_output=True, env=env, cwd=tmp_path
    )
    assert same.returncode == 0, same.stdout + same.stderr
    report = json.loads((tmp_path / "out" / "replay" / "replay.json").read_text())
    assert report["identical"] == 2 and all(report["images"].values())
    assert all(report["exact_expected"].values())  # the same app, KonfAI, device; manual_seed: 0
    again = subprocess.run(
        [*_APPS, "replay", str(journal), "--cpu", "1"], text=True, capture_output=True, env=env, cwd=tmp_path
    )
    assert again.returncode != 0 and "holds a journal already" in again.stderr  # not compared with the last replay
    twice = subprocess.run(
        [*_APPS, "replay", str(journal), "--app", str(other), "-o", str(tmp_path / "twice"), "--cpu", "1"],
        text=True,
        capture_output=True,
        env=env,
        cwd=tmp_path,
    )
    assert twice.returncode == 0, twice.stdout + twice.stderr
    report = json.loads((tmp_path / "twice" / "replay.json").read_text())
    assert report["identical"] == 0 and len(report["predictions"]) == 2
    assert all(row["outcome"] == "differs" for row in report["predictions"])
    (difference,) = report["predictions"][0]["outputs"].values()
    assert difference["max_difference"] > 0.01


def _write_local_blend_app(app_dir: Path) -> None:
    """The tiny synthesis app with an optional second input, a mask (zeros by default), the output the image where
    the mask is: an output that moves where the mask moves, as an interactive model's."""
    _write_local_synthesis_app(app_dir)
    declared = json.loads((app_dir / "app.json").read_text())
    declared["models"] = ["tiny_0.safetensors"]
    declared["inputs"]["Volume_1"] = {"display_name": "Mask", "volume_type": "VOLUME", "required": False}
    declared["inputs"]["Volume_1"]["default"] = "zeros"
    (app_dir / "app.json").write_text(json.dumps(declared))
    mask_group = "      Volume_1:\n        groups_dest:\n          Mask:\n            transforms: None\n"
    mask_group += "            patch_transforms: None\n            is_input: true\n"
    prediction = (app_dir / "Prediction.yml").read_text()
    assert prediction.count("\n    augmentations: None") == 1
    prediction = prediction.replace("\n    augmentations: None", "\n" + mask_group + "    augmentations: None")
    prediction = prediction.replace("classpath: TinySynth:TinySynthNet", "classpath: TinySynth:BlendNet")
    (app_dir / "Prediction.yml").write_text(
        prediction.replace("TinySynthNet:", "BlendNet:").replace("Head:Tanh:", "Blend:")
    )
    (app_dir / "TinySynth.py").write_text(
        (app_dir / "TinySynth.py").read_text()
        + textwrap.dedent(
            """


            class Blend(torch.nn.Module):
                def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                    return image * mask


            class BlendNet(network.Network):
                def __init__(
                    self,
                    optimizer: network.OptimizerLoader = network.OptimizerLoader(),
                    schedulers: dict[str, network.LRSchedulersLoader] = {
                        "default|ConstantLR": network.LRSchedulersLoader(0)
                    },
                    outputs_criterions: dict[str, network.TargetCriterionsLoader] = {
                        "Blend": network.TargetCriterionsLoader()
                    },
                ) -> None:
                    super().__init__(
                        in_channels=1,
                        optimizer=optimizer,
                        schedulers=schedulers,
                        outputs_criterions=outputs_criterions,
                        dim=2,
                    )
                    self.add_module("Projection", Affine())
                    self.add_module("Blend", Blend(), in_branch=[0, 1])
            """
        )
    )
    spec = importlib.util.spec_from_file_location("TinySynthBlend", app_dir / "TinySynth.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.BlendNet()  # Projection: the identity
    save_weights({"Model": model.network_states()}, app_dir / "tiny_0.safetensors")


def test_an_incremental_session_says_the_boxes_a_client_rebuilds_into_what_a_dense_session_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A real app, the same clicks to a dense session and to an incremental one: the client's copy of each output,
    built from the incremental session's events alone, is the dense output bit for bit after each prediction; a
    prediction that changes nothing says no box; a failed run leaves the session going; a removed object comes back
    with a Revert; a Resync brings a client that missed a prediction level; a replay is identical."""
    from konfai.utils.dataset import image_to_data, write_landmarks
    from konfai_apps.interactive import (
        JOURNAL,
        Events,
        LocalRunner,
        _differ,
        apply,
        content_hash,
        event,
        read_journal,
        rebuild,
        replay,
        tiled_hash,
    )

    app_dir = tmp_path / "BlendApp"
    _write_local_blend_app(app_dir)
    image = np.linspace(-0.8, 0.8, 16 * 16, dtype=np.float32).reshape(1, 16, 16)
    _write_image(tmp_path / "a.mha", image, SimpleITK.sitkFloat32)
    for name, box in (("grown", (slice(2, 9), slice(3, 12))), ("shrunk", (slice(4, 7), slice(5, 8)))):
        mask = np.zeros((1, 16, 16), np.uint8)
        mask[(0, *box)] = 1
        _write_image(tmp_path / f"{name}.mha", mask, SimpleITK.sitkUInt8)
    write_landmarks(np.array([[1.0, 2.0, 0.0]]), tmp_path / "landmarks.fcsv", ["F-1"])  # points, not a mask
    monkeypatch.chdir(tmp_path)

    def obj(kind: str, name: str, *files: str) -> dict:
        inputs = [{"image": "a"}, *({"file": file} for file in files)]
        return event("Object", kind, f"/images/a/objects/{name}", {"inputs": inputs})

    clicks = [
        event("Image", "add", "/images/a", {"uri": "a.mha"}),
        obj("add", "o"),  # the default mask: zeros
        obj("update", "o", "grown.mha"),
        obj("update", "o", "shrunk.mha"),
        obj("update", "o", "shrunk.mha"),  # nothing moves
        obj("update", "o", "landmarks.fcsv"),  # fails
        obj("add", "p", "grown.mha"),
        event("Object", "remove", "/images/a/objects/o", {}),
        event("Revert", "add", "/session", {"to": None}),
        obj("update", "o", "grown.mha"),
        event("Resync", "add", "/session", {"since": None}),
        event("Image", "remove", "/images/a", {}),
    ]
    failed, removed, revert, last, resync = clicks[5], clicks[7], clicks[8], clicks[9], clicks[10]
    dense = Events(LocalRunner(str(app_dir), [], {}, tmp_path / "dense"), Path("dense"))
    dense.start()
    for sent in clicks:
        if sent not in (failed, removed, revert, resync):  # a failure ends a dense session; it reverts nothing
            dense.handle(json.dumps(sent))
    dense.close()
    written = {e["data"]["cause"]: e for e in read_journal(tmp_path / "dense" / JOURNAL) if e["type"] == "Prediction"}
    assert all("outputs" in prediction["data"] for prediction in written.values()), written
    capsys.readouterr()

    session = Events(LocalRunner(str(app_dir), [], {}, tmp_path / "out"), Path("out"))
    session.start(event("Session", "add", "/session", {"incremental": True}))
    answers: dict[str, list[dict]] = {}
    for sent in clicks:
        if sent is revert:
            sent["data"]["to"] = answers[removed["id"]][-1]["data"]["base"]
        if sent is resync:
            sent["data"]["since"] = answers[last["id"]][-1]["data"]["base"]
        session.handle(json.dumps(sent))
        said = [json.loads(line.removeprefix("konfai-session: ")) for line in capsys.readouterr().out.splitlines()]
        if sent["type"] == "Object" and sent["kind"] != "remove":  # said as taken first
            assert said.pop(0)["id"] == sent["id"]
        answers[sent["id"]] = said
    session.close()

    def types(sent: dict) -> list[str]:
        return [message.get("type", "refused") for message in answers[sent["id"]]]

    assert types(clicks[1]) == ["PredictionStarted", "OutputDescription", "OutputUpdate", "Prediction"]
    for sent in clicks[2:4]:
        assert types(sent) == ["PredictionStarted", "OutputUpdate", "Prediction"], answers[sent["id"]]
        assert answers[sent["id"]][1]["data"]["box"] != [[0, 16], [0, 16], [0, 1]]
    assert types(clicks[4]) == ["PredictionStarted", "Prediction"]
    assert answers[failed["id"]][-1]["data"]["status"] == "failed", answers[failed["id"]]
    assert types(clicks[6]) == ["PredictionStarted", "OutputDescription", "OutputUpdate", "Prediction"]
    assert types(removed) == ["OutputRemoved", "Object"]
    assert types(revert) == ["OutputDescription", "OutputUpdate", "Revert"]
    assert types(last) == ["PredictionStarted", "OutputUpdate", "Prediction"]
    assert types(resync) == ["OutputUpdate", "Resync"] and types(clicks[-1])[-1] == "Image"

    journal = read_journal(tmp_path / "out" / JOURNAL)
    predictions = [e for e in journal if e["type"] == "Prediction" and e["data"]["status"] == "completed"]
    built = rebuild(journal, tmp_path / "out", {prediction["data"]["cause"] for prediction in predictions})
    for prediction in predictions:  # the client's copy after each prediction: the dense output, bit for bit
        cause = prediction["data"]["cause"]
        (dense_output,) = written[cause]["data"]["outputs"].values()
        expected = image_to_data(SimpleITK.ReadImage(str(tmp_path / "dense" / dense_output["path"])))
        assert _differ(built[cause]["sCT"], expected) == {"identical": True}, cause
        assert content_hash(*built[cause]["sCT"]) == dense_output["hash"]
        assert tiled_hash(*built[cause]["sCT"]) == prediction["data"]["outputs"]["sCT"]["hash"]
    assert len(predictions) == 6

    missed: dict = {}  # a client that missed the last prediction's events, then asked for a Resync
    for message in journal[: journal.index(next(e for e in journal if e["type"] == "Resync")) - 1]:
        if message.get("data", {}).get("cause") != last["id"]:
            apply(missed, message, tmp_path / "out")
    (dense_output,) = written[last["id"]]["data"]["outputs"].values()
    expected = image_to_data(SimpleITK.ReadImage(str(tmp_path / "dense" / dense_output["path"])))
    assert not _differ(missed["/images/a/objects/o/outputs/sCT"], expected)["identical"]
    for message in answers[resync["id"]]:
        apply(missed, message, tmp_path / "out")
    assert _differ(missed["/images/a/objects/o/outputs/sCT"], expected) == {"identical": True}

    report = replay(tmp_path / "out" / JOURNAL, tmp_path / "replayed", [])
    assert [row["outcome"] for row in report["predictions"]].count("identical") == 6, report


def test_konfai_apps_pipeline_is_local_and_deterministic(tmp_path: Path) -> None:
    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)

    input_array = np.linspace(-0.8, 0.8, 16 * 16, dtype=np.float32).reshape(1, 16, 16)
    expected_output = np.tanh(input_array).astype(np.float32)
    mask_array = np.ones_like(input_array, dtype=np.uint8)

    input_path = tmp_path / "input.mha"
    gt_path = tmp_path / "gt.mha"
    mask_path = tmp_path / "mask.mha"
    _write_image(input_path, input_array, SimpleITK.sitkFloat32)
    _write_image(gt_path, expected_output, SimpleITK.sitkFloat32)
    _write_image(mask_path, mask_array, SimpleITK.sitkUInt8)

    cmd = [
        *_APPS,
        "pipeline",
        str(app_dir),
        "-i",
        str(input_path),
        "-o",
        str(tmp_path),
        "--gt",
        str(gt_path),
        "--mask",
        str(mask_path),
        "--ensemble",
        "2",
        "--tta",
        "0",
        "--mc",
        "0",
        "-uncertainty",
        "--cpu",
        "1",
    ]

    result = run(cmd)
    assert result.returncode == 0, (
        "The local 'konfai-apps pipeline' command failed.\n\n"
        f"CMD: {' '.join(cmd)}\n\n"
        f"STDOUT:\n{result.stdout}\n\n"
        f"STDERR:\n{result.stderr}"
    )

    predicted_path = tmp_path / "Predictions" / "TinyApp" / "Dataset" / "P000" / "sCT.mha"
    inference_stack_path = tmp_path / "Predictions" / "TinyApp" / "Output" / "P000" / "InferenceStack.mha"
    evaluation_path = tmp_path / "Evaluations" / "TinyApp" / "Metric_TRAIN.json"
    uncertainty_path = tmp_path / "Uncertainties" / "TinyApp" / "Metric_TRAIN.json"

    assert predicted_path.exists()
    assert inference_stack_path.exists()
    assert evaluation_path.exists()
    assert uncertainty_path.exists()

    predicted = SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(predicted_path)))
    inference_stack = SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(inference_stack_path)))

    np.testing.assert_allclose(predicted, expected_output, atol=3e-4)
    assert inference_stack.shape == (1, 16, 16, 2)
    np.testing.assert_allclose(inference_stack[0, :, :, 0], expected_output[0], atol=3e-4)
    np.testing.assert_allclose(inference_stack[0, :, :, 1], expected_output[0], atol=3e-4)

    assert _single_case_metric(evaluation_path, expected_metric_suffix="MAE") == pytest.approx(0.0, abs=3e-4)
    assert _single_case_metric(uncertainty_path, expected_metric_suffix="Uncertainty") == pytest.approx(0.0, abs=1e-6)


def _check(tmp_path: Path, app_dir: Path, *arguments: str) -> tuple[subprocess.CompletedProcess[str], dict[str, dict]]:
    """``konfai-apps check`` of ``app_dir``, named from the folder it is in, and the lines of its report by
    capability."""
    result = run([*_APPS, "check", f"./{app_dir.name}", "-o", str(tmp_path / "check"), *arguments], cwd=app_dir.parent)
    report = _read_json(tmp_path / "check" / "check.json")
    assert report["passed"] is (result.returncode == 0), result.stdout + result.stderr
    return result, {line["capability"]: line for line in report["lines"]}


def test_konfai_apps_check_says_what_the_app_supports(tmp_path: Path) -> None:
    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    for name, workflow in (("Prediction", "PREDICTION"), ("Evaluation", "EVALUATION"), ("Uncertainty", "EVALUATION")):
        unstated(app_dir / f"{name}.yml", workflow, tmp_path / "log", timeout=120)  # a published config is complete

    result, lines = _check(tmp_path, app_dir, "--cpu", "1")  # no data: the check makes its case

    assert result.returncode == 0, result.stdout + result.stderr
    assert {name: line["status"] for name, line in lines.items()} == {
        "app.json": "ok",
        "Evaluation.yml": "ok",
        "Prediction.yml": "ok",
        "Uncertainty.yml": "ok",
        "weights": "ok",
        "settings": "ok",
        "infer": "ok",
        "streaming": "ok",
        "eval": "ok",
        "uncertainty": "ok",
        "ensemble": "ok",
        "test-time copies": "n/a",
        "fine-tune": "n/a",
    }
    # A case this light is held whole by choice: made to stream, it does, and writes the same values.
    assert lines["streaming"]["detail"].startswith("streamed"), lines["streaming"]
    assert lines["streaming"]["detail"].endswith("the same values as held whole"), lines["streaming"]
    assert result.stdout.rstrip().endswith("OK")


def test_konfai_apps_check_reads_a_checkpoint_named_without_its_suffix_and_names_a_broken_config(
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    manifest = _read_json(app_dir / "app.json")
    manifest["models"] = [name.removesuffix(".safetensors") for name in manifest["models"]]
    manifest["inputs_evaluations"] = {"Contours": {"a/Contours.conf": {}, "b/Contours.conf": {}, "Lost.yml": {}}}
    (app_dir / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    for folder, text in (("a", "Evaluator: ["), ("b", "")):  # one name in two folders, no .yml suffix
        (app_dir / folder).mkdir()
        (app_dir / folder / "Contours.conf").write_text(text, encoding="utf-8")
    (app_dir / "Evaluation.yml").write_text("Evaluator: [", encoding="utf-8")
    (app_dir / "Uncertainty.yml").write_text("", encoding="utf-8")

    result, lines = _check(tmp_path, app_dir)

    assert result.returncode == 1
    assert lines["weights"]["status"] == "ok", lines["weights"]
    assert lines["Evaluation.yml"]["status"] == "FAILED" and "YAML" in lines["Evaluation.yml"]["detail"]
    for config in ("Uncertainty.yml", "b/Contours.conf"):
        assert lines[config]["status"] == "FAILED" and "at its root" in lines[config]["detail"]
    assert "YAML" in lines["a/Contours.conf"]["detail"]
    assert lines["Lost.yml"] == {"capability": "Lost.yml", "status": "FAILED", "detail": "missing"}
    assert lines["infer"]["status"] == "ok", lines["infer"]


def test_konfai_apps_check_fails_weights_that_do_not_open(tmp_path: Path) -> None:
    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    (app_dir / "tiny_0.safetensors").write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")

    result, lines = _check(tmp_path, app_dir)

    assert result.returncode == 1
    assert lines["weights"]["status"] == "FAILED" and "tiny_0.safetensors" in lines["weights"]["detail"]
    assert lines["infer"]["status"] == "FAILED" and "-i gives a real case" in lines["infer"]["detail"]
    assert {lines[name]["status"] for name in ("streaming", "eval")} == {"n/a"}  # nothing passes for run
    assert result.stdout.rstrip().endswith("FAILED")


@pytest.mark.parametrize("scheme", ["file", "http"])
def test_konfai_apps_infer_reads_an_ome_zarr_store_by_uri_in_place(tmp_path: Path, scheme: str) -> None:
    """An input named by a URI is read where it is, chunk by chunk through fsspec: no copy, no link. The local
    filesystem takes the code path ``s3://`` takes; a server answers no directory listing, so a store there is
    known by its zarr metadata."""
    pytest.importorskip("fsspec")
    pytest.importorskip("ngff_zarr")
    from konfai.utils.ome_zarr import write_ome_zarr

    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)

    input_array = np.linspace(-0.8, 0.8, 16 * 16, dtype=np.float32).reshape(1, 1, 16, 16)
    expected_output = np.tanh(input_array[0]).astype(np.float32)
    store = tmp_path / "input.ome.zarr"
    write_ome_zarr(str(store), input_array, spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
    output = tmp_path / "out"
    location = f"file://{store}"
    if scheme == "http":
        pytest.importorskip("aiohttp")
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        location = f"http://127.0.0.1:{server.server_port}/{store.name}"

    cmd = [
        *_APPS,
        "infer",
        str(app_dir),
        "-i",
        location,
        "-o",
        str(output),
        "--ensemble",
        "2",
        "--cpu",
        "1",
    ]

    result = run(cmd)
    if scheme == "http":
        server.shutdown()
    assert result.returncode == 0, (
        "The local 'konfai-apps infer' command failed on a store named by URI.\n\n"
        f"CMD: {' '.join(cmd)}\n\n"
        f"STDOUT:\n{result.stdout}\n\n"
        f"STDERR:\n{result.stderr}"
    )

    predicted_path = output / "TinyApp" / "Dataset" / "P000" / "sCT.mha"  # infer collects ./Predictions into -o
    assert predicted_path.exists()
    predicted = SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(predicted_path)))
    np.testing.assert_allclose(predicted, expected_output, atol=3e-4)


@pytest.mark.parametrize(("asked", "written"), [(None, "sCT.ome.zarr"), ("nii.gz", "sCT.nii.gz"), ("mha", "sCT.mha")])
def test_konfai_apps_infer_of_a_store_writes_the_format_asked_for(
    tmp_path: Path, asked: str | None, written: str
) -> None:
    """An OME-Zarr input to an app whose output is ``Dataset:mha``, the inputs' own folder: a store as its input is,
    unless ``--output-format`` names another format."""
    pytest.importorskip("ngff_zarr")
    from konfai.utils.ome_zarr import write_ome_zarr

    app_dir, store = tmp_path / "TinySynthesisApp", tmp_path / "input.ome.zarr"
    _write_local_synthesis_app(app_dir)
    write_ome_zarr(str(store), np.zeros((1, 1, 16, 16), dtype=np.float32), spacing=[1.0] * 3, origin=[0.0] * 3)
    cmd = [*_APPS, "infer", str(app_dir), "-i", str(store), "-o", str(tmp_path / "out"), "--cpu", "1"]
    result = run([*cmd, *(["--output-format", asked] if asked else [])])
    assert result.returncode == 0, result.stdout + result.stderr
    assert [path.name for path in (tmp_path / "out" / "TinyApp" / "Dataset" / "P000").iterdir()] == [written]


def test_konfai_apps_infer_of_a_lot_writes_the_cases_it_reads_and_fails_naming_the_others(tmp_path: Path) -> None:
    """Two inputs, the second unreadable: the first is predicted and collected, the run's journal written, and the
    run exits non-zero naming the second, whose output an earlier run left in the same folder is none of this run's."""
    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)
    inputs = [tmp_path / "input_0.mha", tmp_path / "input_1.mha"]
    _write_image(inputs[0], np.zeros((1, 16, 16), dtype=np.float32), SimpleITK.sitkFloat32)
    inputs[1].write_bytes(b"not an image\n")
    earlier = tmp_path / "out" / "Earlier" / "P001" / "sCT.mha"
    earlier.parent.mkdir(parents=True)
    _write_image(earlier, np.ones((1, 16, 16), dtype=np.float32), SimpleITK.sitkFloat32)

    result = run([*_APPS, "infer", str(app_dir), "-i", *map(str, inputs), "-o", str(tmp_path / "out"), "--cpu", "1"])

    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 of 2 case(s) could not be read and have no prediction: P001." in result.stderr
    assert [path.parent.name for path in (tmp_path / "out").rglob("sCT.mha") if path != earlier] == ["P000"]
    assert "P001:" not in result.stdout
    from konfai_apps.interactive import JOURNAL, read_journal

    journal = read_journal(tmp_path / "out" / JOURNAL)
    added = [e for e in journal if e["type"] == "Image" and e["kind"] == "add"]
    assert [e["data"]["uri"] for e in added] == [str(path) for path in inputs]
    assert [bool(e["data"]["outputs"]) for e in journal if e["type"] == "Prediction"] == [True, False]


def test_a_downloaded_app_runs_with_the_hub_offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hub) -> None:
    """`konfai-apps download` takes the app, the apps it needs and the model files its app.json lists, not the graph of
    an export, and installs each app's requirements: an inference then runs with the Hub offline."""
    from huggingface_hub import try_to_load_from_cache
    from konfai.utils.hub import MODELS_REPO, MODELS_REVISION
    from konfai_apps.app_repository import LocalAppRepository
    from konfai_apps.cli import run_download_cli

    _write_local_synthesis_app(hub.root / "org/tiny/needed")
    _write_local_synthesis_app(hub.root / "org/tiny/needing")
    pinned = {"org/models": "a" * 40, MODELS_REPO: None}  # None: the revision a loss or a registration reads it at
    for repo_id in pinned:
        (hub.root / repo_id).mkdir(parents=True)
        (hub.root / repo_id / "net.pt").write_bytes(b"weights")
    manifest = json.loads((hub.root / "org/tiny/needing/app.json").read_text(encoding="utf-8"))
    manifest["needs"] = {"total": "needed"}
    manifest["model_files"] = [
        {"repo_id": repo_id, "filename": "net.pt"} | ({"revision": revision} if revision else {})
        for repo_id, revision in pinned.items()
    ]
    (hub.root / "org/tiny/needing/app.json").write_text(json.dumps(manifest), encoding="utf-8")
    (hub.root / "org/tiny/needing/manifest.json").write_text('{"konfai_edge_manifest": 8, "model": "model.onnx"}')
    (hub.root / "org/tiny/needing/model.onnx").write_bytes(b"graph")
    installed: list[str] = []
    monkeypatch.setattr(
        LocalAppRepository, "_install_requirements", lambda app, files: installed.append(app.get_name())
    )

    run_download_cli({"app": "org/tiny:needing"})

    assert sorted(installed) == ["org/tiny:needed", "org/tiny:needing"]
    assert try_to_load_from_cache("org/tiny", "needing/model.onnx", cache_dir=hub.cache) is None
    for repo_id, revision in pinned.items():
        at = revision or MODELS_REVISION
        assert isinstance(try_to_load_from_cache(repo_id, "net.pt", cache_dir=hub.cache, revision=at), str)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub.cache))
    image = tmp_path / "input.mha"
    _write_image(image, np.zeros((1, 16, 16), dtype=np.float32), SimpleITK.sitkFloat32)
    result = run([*_APPS, "infer", "org/tiny:needing", "-i", str(image), "-o", str(tmp_path / "out"), "--cpu", "1"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "out" / "TinyApp" / "Dataset" / "P000" / "sCT.mha").is_file()


# Counters baked into the fixture checkpoints. They mimic a released model whose `epoch` already
# reaches the fine-tuning target: without the weights-only sanitize step, `range(epoch, epochs)` is
# empty and fine-tuning silently trains for zero steps.
_PRETRAINED_EPOCH = 10
_PRETRAINED_IT = 125134


def _write_local_finetune_app(app_dir: Path) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Tiny Synth",
                "description": "Tiny local synthesis app for fine-tuning integration testing",
                "short_description": "Tiny synth",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["tiny_0.safetensors", "tiny_1.safetensors"],
                "inputs": {"Volume_0": {"display_name": "MR", "volume_type": "VOLUME", "required": True}},
                "outputs": {"sCT": {"display_name": "sCT", "volume_type": "VOLUME", "required": True}},
            }
        ),
        encoding="utf-8",
    )
    # Reuse the core training-config template (TinySynthNet + MR/CT/MASK groups). The dataset is linked
    # into ./Dataset by fine_tune, and train_name is overridden per-model, so only the placeholders
    # need substituting here.
    config = (WORKFLOW_ASSETS_DIR / "Config.yml").read_text(encoding="utf-8")
    config = config.replace("__DATASET_DIR__", "./Dataset").replace("__TRAIN_NAME__", "FT")
    (app_dir / "Config.yml").write_text(config, encoding="utf-8")
    (app_dir / "TinySynth.py").write_text(
        (WORKFLOW_ASSETS_DIR / "TinySynth.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    spec = importlib.util.spec_from_file_location("TinySynth", app_dir / "TinySynth.py")
    if spec is None or spec.loader is None:
        raise AssertionError("Failed to load TinySynth test module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TinySynthNet()
    checkpoint = {
        "epoch": _PRETRAINED_EPOCH,
        "it": _PRETRAINED_IT,
        "loss": 0.0,
        "Model": model.network_states(),
    }
    save_weights(checkpoint, app_dir / "tiny_0.safetensors")
    save_weights(checkpoint, app_dir / "tiny_1.safetensors")


def _build_finetune_dataset(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(4):
        case_dir = dataset_dir / f"CASE_{idx:03d}"
        case_dir.mkdir(parents=True, exist_ok=True)
        zz, yy, xx = np.meshgrid(
            np.linspace(-0.2, 0.2, 3, dtype=np.float32),
            np.linspace(-1.0, 1.0, 16, dtype=np.float32),
            np.linspace(-1.0, 1.0, 16, dtype=np.float32),
            indexing="ij",
        )
        mr = np.clip(0.45 * yy + 0.35 * xx + zz + (idx - 1.5) * 0.05, -0.9, 0.9).astype(np.float32)
        ct = np.tanh(1.25 * mr - 0.15).astype(np.float32)
        mask = np.ones_like(mr, dtype=np.uint8)
        _write_image(case_dir / "MR.mha", mr, SimpleITK.sitkFloat32)
        _write_image(case_dir / "CT.mha", ct, SimpleITK.sitkFloat32)
        _write_image(case_dir / "MASK.mha", mask, SimpleITK.sitkUInt8)


def _run_finetune(
    app_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    *,
    models: list[str] | None = None,
    epochs: int = 2,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        *_APPS,
        "fine-tune",
        str(app_dir),
        "FT",
        "-d",
        str(dataset_dir),
        "--epochs",
        str(epochs),
        "--cpu",
        "1",
        "-o",
        str(output_dir),
    ]
    if models:
        cmd += ["--models", *models]
    return run(cmd)


def _assert_finetuned_from_checkpoint(checkpoint_path: Path) -> None:
    """A fine-tuned checkpoint must start fresh (counters reset) yet have actually trained."""
    assert checkpoint_path.exists(), checkpoint_path
    with safe_open(str(checkpoint_path), "pt") as file:
        epoch, it = int(file.metadata()["epoch"]), int(file.metadata()["it"])
    assert epoch < _PRETRAINED_EPOCH, f"epoch not reset: {epoch}"
    assert 0 < it < _PRETRAINED_IT, f"training did not run from a fresh counter: it={it}"


def test_finetune_single_model_resumes_from_checkpoint_and_trains(tmp_path: Path) -> None:
    app_dir = tmp_path / "TinySynthApp"
    dataset_dir = tmp_path / "Dataset"
    output_dir = tmp_path / "Output"
    _write_local_finetune_app(app_dir)
    _build_finetune_dataset(dataset_dir)

    result = _run_finetune(app_dir, dataset_dir, output_dir, models=["tiny_0"])
    assert result.returncode == 0, f"CMD failed.\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"

    meta = _read_json(output_dir / "app.json")
    assert meta["display_name"] == "FT"
    assert meta["models"] == ["tiny_0.safetensors"]

    _assert_finetuned_from_checkpoint(output_dir / "tiny_0.safetensors")
    # Only the selected checkpoint is packaged, and the bundle is clean (no training artifacts).
    assert not (output_dir / "tiny_1.safetensors").exists()
    for artifact in ("Checkpoints", "Statistics", "Dataset"):
        assert not (output_dir / artifact).exists(), artifact


def test_finetune_defaults_to_first_checkpoint(tmp_path: Path) -> None:
    app_dir = tmp_path / "TinySynthApp"
    dataset_dir = tmp_path / "Dataset"
    output_dir = tmp_path / "Output"
    _write_local_finetune_app(app_dir)
    _build_finetune_dataset(dataset_dir)

    result = _run_finetune(app_dir, dataset_dir, output_dir)  # no --models
    assert result.returncode == 0, f"CMD failed.\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"

    meta = _read_json(output_dir / "app.json")
    assert meta["models"] == ["tiny_0.safetensors"]
    assert (output_dir / "tiny_0.safetensors").exists()
    assert not (output_dir / "tiny_1.safetensors").exists()


def test_finetune_multiple_models_produces_one_checkpoint_each(tmp_path: Path) -> None:
    app_dir = tmp_path / "TinySynthApp"
    dataset_dir = tmp_path / "Dataset"
    output_dir = tmp_path / "Output"
    _write_local_finetune_app(app_dir)
    _build_finetune_dataset(dataset_dir)

    result = _run_finetune(app_dir, dataset_dir, output_dir, models=["tiny_0", "tiny_1"])
    assert result.returncode == 0, f"CMD failed.\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"

    meta = _read_json(output_dir / "app.json")
    assert meta["models"] == ["tiny_0.safetensors", "tiny_1.safetensors"]
    _assert_finetuned_from_checkpoint(output_dir / "tiny_0.safetensors")
    _assert_finetuned_from_checkpoint(output_dir / "tiny_1.safetensors")
