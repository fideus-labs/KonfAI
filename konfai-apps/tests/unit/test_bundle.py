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

"""Tests for the app-bundle assembler."""

import json
import os
import re
import shutil
import sys

import pytest
import torch
from konfai.utils.runtime import safe_torch_load, save_weights
from konfai_apps.bundle import assemble_bundle
from konfai_apps.errors import AppMetadataError

VALID_META = {
    "display_name": "Synthesis: MR",
    "description": "d",
    "short_description": "s",
    "tta": 0,
    "mc_dropout": 0,
}


def _write(path, obj):
    path.write_text(json.dumps(obj))
    return path


def _weights(path, value=0.0):
    save_weights({"Model": {"Net": {"weight": torch.full((1,), value)}}}, path)


def test_assemble_bundle_layout(tmp_path):
    app_json = _write(tmp_path / "app.json", VALID_META)
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor: {}\n")
    checkpoint = tmp_path / "CV_0.safetensors"
    _weights(checkpoint)
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("torch\n")
    model_py = tmp_path / "Model.py"
    model_py.write_text("# custom\n")

    bundle = assemble_bundle(
        "MR",
        tmp_path / "out",
        app_json,
        [str(config)],
        [str(checkpoint)],
        model_py=str(model_py),
        requirements=str(requirements),
    )

    assert bundle == tmp_path / "out" / "MR"
    for expected in ("app.json", "Prediction.yml", "CV_0.safetensors", "Model.py", "requirements.txt"):
        assert (bundle / expected).exists(), expected
    # `models` auto-filled from the provided checkpoints
    assert json.loads((bundle / "app.json").read_text())["models"] == ["CV_0.safetensors"]


def test_a_runs_checkpoint_is_published_as_weights_only(tmp_path):
    app_json = _write(tmp_path / "app.json", {**VALID_META, "models": ["CV_0.pt"]})
    weights = {"conv.weight": torch.randn(2, 3)}
    checkpoint = tmp_path / "CV_0.pt"
    torch.save({"Model": {"Net": weights}, "epoch": 3, "Net_optimizer_state_dict": {"state": {}}}, checkpoint)

    bundle = assemble_bundle("MR", tmp_path / "out", app_json, [], [str(checkpoint)])

    assert not (bundle / "CV_0.pt").exists()
    assert json.loads((bundle / "app.json").read_text())["models"] == ["CV_0.safetensors"]
    published = safe_torch_load(bundle / "CV_0.safetensors", "cpu")
    assert published.keys() == {"Model"} and torch.equal(
        published["Model"]["Net"]["conv.weight"], weights["conv.weight"]
    )


class _Pickled:
    pass


def test_a_checkpoint_of_the_hugging_face_cache_is_packaged(tmp_path):
    # A snapshot of the cache links each file to a blob named by its hash, with no suffix to tell its format by.
    app_json = _write(tmp_path / "app.json", VALID_META)
    _weights(tmp_path / "net.safetensors", 1.0)
    (tmp_path / "net.safetensors").rename(tmp_path / "86b6716598fe")
    (tmp_path / "net.safetensors").symlink_to(tmp_path / "86b6716598fe")

    bundle = assemble_bundle("MR", tmp_path / "out", app_json, [], [str(tmp_path / "net.safetensors")])

    assert not (bundle / "net.safetensors").is_symlink()
    assert safe_torch_load(bundle / "net.safetensors", "cpu")["Model"]["Net"]["weight"].item() == 1.0


def test_a_checkpoint_holding_objects_is_refused_not_unpickled(tmp_path):
    app_json = _write(tmp_path / "app.json", VALID_META)
    checkpoint = tmp_path / "CV_0.pt"
    torch.save({"Model": {"Net": {}}, "object": _Pickled()}, checkpoint)
    with pytest.raises(AppMetadataError, match="does not load as KonfAI weights"):
        assemble_bundle("MR", tmp_path / "out", app_json, [], [str(checkpoint)])


def test_a_runs_own_checkpoint_scalars_are_published(tmp_path):
    """A KonfAI run pickles its epoch as a numpy scalar and config floats as ruamel scalars: weights only, still."""
    import numpy as np
    from ruamel.yaml.scalarfloat import ScalarFloat

    app_json = _write(tmp_path / "app.json", VALID_META)
    checkpoint = tmp_path / "CV_0.pt"
    lr = ScalarFloat(0.1)
    _ = lr.anchor  # a ruamel scalar read from a config carries its Anchor, pickled with it
    torch.save({"Model": {"Net": {"weight": torch.zeros(1)}}, "epoch": np.int64(3), "lr": lr}, checkpoint)
    bundle = assemble_bundle("MR", tmp_path / "out", app_json, [], [str(checkpoint)])
    assert bundle and any((tmp_path / "out").rglob("*.safetensors"))


def test_safetensors_weights_in_another_layout_are_refused(tmp_path):
    from safetensors.torch import save_file

    app_json = _write(tmp_path / "app.json", VALID_META)
    weights = tmp_path / "CV_0.safetensors"
    save_file({"conv.weight": torch.zeros(1)}, str(weights))
    with pytest.raises(AppMetadataError, match="not a KonfAI weight name"):
        assemble_bundle("MR", tmp_path / "out", app_json, [], [str(weights)])


def test_safetensors_weights_are_published_as_they_are(tmp_path):
    app_json = _write(tmp_path / "app.json", VALID_META)
    checkpoint = tmp_path / "CV_0.safetensors"
    save_weights({"Model": {"Net": {"weight": torch.zeros(1)}}, "epoch": 3}, checkpoint)
    bundle = assemble_bundle("MR", tmp_path / "out", app_json, [], [str(checkpoint)])
    assert (bundle / "CV_0.safetensors").read_bytes() == checkpoint.read_bytes()


def test_a_support_file_with_a_weight_suffix_is_refused(tmp_path):
    app_json = _write(tmp_path / "app.json", VALID_META)
    (tmp_path / "lut.safetensors").write_bytes(b"data")
    with pytest.raises(AppMetadataError, match="reserves for its models"):
        assemble_bundle(
            "MR",
            tmp_path / "out",
            app_json,
            [],
            [],
            support_files={"lut.safetensors": "lut.safetensors"},
            support_root=tmp_path,
        )


def test_an_app_without_weights_bundles_its_own_model_file(tmp_path):
    """A wrapped tool has no checkpoint: its ``model.py`` keeps its name, the one ``classpath: model:Net`` imports."""
    app_json = _write(tmp_path / "app.json", {**VALID_META, "models": []})
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor: {}\n")
    (tmp_path / "model.py").write_text("class Net: ...\n")
    bundle = assemble_bundle(
        "Wrapped",
        tmp_path / "dist",
        app_json,
        [str(config)],
        [],
        support_files={"model.py": "model.py"},
        support_root=tmp_path,
    )
    assert json.loads((bundle / "app.json").read_text())["models"] == []
    assert (bundle / "model.py").exists() and (bundle / "Prediction.yml").exists()


def test_missing_required_keys_raises(tmp_path):
    app_json = _write(tmp_path / "app.json", {"display_name": "x"})
    with pytest.raises(AppMetadataError):
        assemble_bundle("MR", tmp_path / "out", app_json, [], [])


def test_models_mismatch_raises(tmp_path):
    app_json = _write(tmp_path / "app.json", {**VALID_META, "models": ["CV_0.safetensors", "CV_1.safetensors"]})
    checkpoint = tmp_path / "CV_0.safetensors"
    checkpoint.write_bytes(b"w")
    with pytest.raises(AppMetadataError):
        assemble_bundle("MR", tmp_path / "out", app_json, [], [str(checkpoint)])


@pytest.mark.parametrize(
    ("names", "refused"),
    [
        (["Helpers/a.py", "helpers/b.py"], True),
        (["Helpers/a.py", "Helpers/b.py"], False),
        (["app.json", "APP.JSON"], True),
        (["model", "model/weights.bin"], True),
        (["Model/a.py", "model"], True),
    ],
)
def test_a_bundle_s_plan_holds_no_two_paths_one_file_system_holds_as_one(names, refused):
    # Every path of the plan and every folder on the way, in any case: a file system may tell no case apart.
    from konfai_apps.bundle import _check_file_layout

    if refused:
        with pytest.raises(AppMetadataError, match="collide"):
            _check_file_layout(dict.fromkeys(names))
    else:
        _check_file_layout(dict.fromkeys(names))


def test_derive_requirements_keeps_only_extra(tmp_path):
    from konfai_apps.bundle import derive_requirements

    model_py = tmp_path / "Model.py"
    model_py.write_text(
        "import os\n"
        "import torch\n"
        "import numpy as np\n"
        "import SimpleITK as sitk\n"
        "from ruamel.yaml import YAML\n"
        "import scipy.ndimage\n"
        "import torchvision\n"
        "import segmentation_models_pytorch as smp\n"
        "from konfai.network import network\n"
        "import skimage\n"
    )
    # stdlib (os), what konfai depends on (torch, numpy, SimpleITK, ruamel), and konfai itself are excluded.
    extra = ["segmentation-models-pytorch", "scipy", "torchvision"]
    assert derive_requirements([model_py]) == sorted(["scikit-image", *extra])
    # A module of the bundle's own is none, by the name it is imported under.
    assert derive_requirements([model_py], local={"skimage"}) == sorted(extra)


def test_colliding_bundle_filenames_are_refused_before_anything_is_written(tmp_path):
    """fold0/best.safetensors and fold1/best.safetensors flattened to one best.safetensors: the second overwrote the first and
    app.json named both."""
    app_json = _write(tmp_path / "app.json", VALID_META)
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor: {}\n")
    (tmp_path / "fold0").mkdir()
    (tmp_path / "fold1").mkdir()
    (tmp_path / "fold0" / "best.safetensors").write_bytes(b"zero")
    (tmp_path / "fold1" / "best.safetensors").write_bytes(b"one")
    with pytest.raises(AppMetadataError, match=r"best\.safetensors"):
        assemble_bundle(
            "MR",
            tmp_path / "out",
            app_json,
            [str(config)],
            [str(tmp_path / "fold0/best.safetensors"), str(tmp_path / "fold1/best.safetensors")],
        )
    assert not (tmp_path / "out" / "MR").exists()
    assert not list((tmp_path / "out").glob(".MR.staging-*")) if (tmp_path / "out").exists() else True


def test_a_pt_name_resolves_to_the_safetensors_the_bundle_publishes(tmp_path):
    from konfai_apps.bundle import _bundle_checkpoint

    (tmp_path / "CV_0.safetensors").write_bytes(b"")
    (tmp_path / "older.pt").write_bytes(b"")
    assert _bundle_checkpoint(tmp_path, "CV_0.pt") == tmp_path / "CV_0.safetensors"
    assert _bundle_checkpoint(tmp_path, "older.pt") == tmp_path / "older.pt"


def test_a_repackaged_bundle_drops_the_previous_checkpoint_and_keeps_user_files(tmp_path):
    """The second export into an existing bundle left the first checkpoint beside the new one, and
    the default inference enumerated the old one. The previous manifest's checkpoints go; a file the
    export does not manage stays."""
    app_json = _write(tmp_path / "app.json", VALID_META)
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor: {}\n")
    first = tmp_path / "first.safetensors"
    _weights(first)
    bundle = assemble_bundle("MR", tmp_path / "out", app_json, [str(config)], [str(first)])
    (bundle / "notes.txt").write_text("mine\n")

    new = tmp_path / "new.safetensors"
    _weights(new)
    assert assemble_bundle("MR", tmp_path / "out", app_json, [str(config)], [str(new)]) == bundle
    assert sorted(path.name for path in bundle.glob("*.safetensors")) == ["new.safetensors"]
    assert json.loads((bundle / "app.json").read_text())["models"] == ["new.safetensors"]
    assert (bundle / "notes.txt").read_text() == "mine\n"
    assert not list((tmp_path / "out").glob(".MR.staging-*"))


@pytest.mark.parametrize("reference_kind", ["parent", "absolute", "symlink"])
def test_repackaging_refuses_previous_checkpoints_outside_the_bundle(tmp_path, reference_kind):
    app_json = _write(tmp_path / "app.json", VALID_META)
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor: {}\n")
    checkpoint = tmp_path / "new.safetensors"
    _weights(checkpoint)
    bundle = tmp_path / "out" / "MR"
    bundle.mkdir(parents=True)
    neighbor = bundle.parent / "neighbor.safetensors"
    neighbor.write_bytes(b"must survive")
    previous = "../neighbor.safetensors" if reference_kind == "parent" else str(neighbor)
    if reference_kind == "symlink":
        (bundle / "old.safetensors").symlink_to(neighbor)
        previous = "old.safetensors"
    manifest = json.dumps({**VALID_META, "models": [previous]})
    (bundle / "app.json").write_text(manifest)
    (bundle / "Prediction.yml").write_text("old config\n")

    with pytest.raises(AppMetadataError, match="outside the bundle"):
        assemble_bundle("MR", bundle.parent, app_json, [str(config)], [str(checkpoint)])

    assert neighbor.read_bytes() == b"must survive"
    assert (bundle / "app.json").read_text() == manifest
    assert (bundle / "Prediction.yml").read_text() == "old config\n"
    assert not (bundle / "new.safetensors").exists()
    assert not list(bundle.parent.glob(".MR.staging-*"))


def test_a_native_run_leaves_the_portable_assets_and_takes_the_app_s_own_graph(tmp_path, monkeypatch):
    from konfai_apps.app_repository import LocalAppRepositoryFromDirectory

    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    bundle = tmp_path / "MR"
    bundle.mkdir()
    roles = ["legacy.onnx.data", "manifest.json", "model.onnx", "model.onnx.data"]
    metadata = {**VALID_META, "models": ["best.safetensors"], "portable_assets": roles}
    (bundle / "app.json").write_text(json.dumps(metadata))
    (bundle / "Prediction.yml").write_text("Predictor: {}\n")
    for name in ("best.safetensors", "native_auxiliary.onnx", *roles):
        (bundle / name).write_bytes(name.encode())

    _, _, assets = LocalAppRepositoryFromDirectory(bundle.parent, bundle.name).download_inference(
        1, [], "Prediction.yml"
    )
    assert "native_auxiliary.onnx" in {name for name, _ in assets}
    assert not set(roles) & {name for name, _ in assets}


#: What the export declares of the classes the config names (konfai.export._declared_classes), stubbed.
DECLARED = {"defaults": {"model:Net": {"depth": 3}}, "schemas": {"model:Net": {"type": "object"}}}


def _stub_export(monkeypatch):
    """A model that holds the checkpoint it loads, and an ONNX export that writes a stub graph (the shape of the
    weight it holds, or what it exports without one) and its manifest."""
    from pathlib import Path
    from types import SimpleNamespace

    import konfai.export as exporter
    import konfai.network.network as network

    held: dict[str, dict] = {}
    model = SimpleNamespace(
        train=lambda mode: None,
        named_forward=None,
        load=lambda state, **kwargs: held.update(state),
        patch=None,
        parameters=lambda: [],
        named_parameters=lambda **kwargs: [],
        named_modules=lambda **kwargs: [],
    )
    monkeypatch.setattr(network, "ModelLoader", lambda _: SimpleNamespace(get_model=lambda **kwargs: model))
    monkeypatch.setattr(exporter, "_declared_classes", lambda *args: DECLARED)

    def export_stub(_model, directory, _example, _head, extra_manifest=None, **kwargs):
        Path(directory).mkdir(parents=True, exist_ok=True)  # as the export does
        path = Path(directory) / "model.onnx"
        weight = held.get("Model", {}).get("Net", {}).get("weight")
        path.write_bytes(b"exported model" if weight is None else str(list(weight.shape)).encode())
        output = {"channels": 1 if weight is None else len(weight)}
        conditions = {"kept": [], "needed": ["'input'[2] >= 2", path.read_text()]}
        manifest = {"konfai_edge_manifest": 1, "model": path.name, "output": output, "conditions": conditions}
        manifest |= extra_manifest or {}
        if kwargs["trained"] is not None:
            path.with_name("model.train.onnx").write_text(str(kwargs["trained"]))
            manifest["trained"] = ["model.train"]
        (Path(directory) / "manifest.json").write_text(json.dumps(manifest))
        return path, manifest

    monkeypatch.setattr(exporter, "export_to_onnx", export_stub)
    monkeypatch.setattr("konfai_apps.bundle._read_weights_beside", lambda graph, checkpoint: None)


@pytest.mark.parametrize("checkpoints", [None, ["fold0.safetensors", "fold1.safetensors"]])
def test_the_graph_export_declares_only_its_own_outputs(tmp_path, monkeypatch, ascii_locale, checkpoints):
    # Every checkpoint of the same shapes shares one graph: model.onnx and its manifest, whatever their count.
    from konfai_apps.bundle import export_graph_into_bundle

    for name in checkpoints or []:
        _weights(tmp_path / name)
    metadata = {**VALID_META, "short_description": "modèle", "portable_assets": ["previous.onnx"]}
    (tmp_path / "app.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    (tmp_path / "native_auxiliary.onnx").write_bytes(b"required by native custom code")
    (tmp_path / "Prediction.yml").write_text(json.dumps({"Predictor": {"Model": {"classpath": "Probe"}}}))
    _stub_export(monkeypatch)
    result = export_graph_into_bundle(
        tmp_path, checkpoints=checkpoints, patch_size=[4, 4], in_channels=1, output_module="Head"
    )
    assert result == tmp_path / "model.onnx"
    declared = set(json.loads((tmp_path / "app.json").read_text())["portable_assets"])
    assert declared == {"model.onnx", "manifest.json", "previous.onnx"}
    # the graph an app's Fold enters a patch by is KonfAI Edge's as well
    import konfai.export as exporter

    def entered(_section, _manifest, out_dir, _rank):
        (out_dir / "model.fusion.Surest.enter.onnx").write_bytes(b"enter")
        return {"patch_combine": {"fusion:Surest": {"enter": "model.fusion.Surest.enter"}}}

    monkeypatch.setattr(exporter, "_export_enters", entered)
    export_graph_into_bundle(tmp_path, checkpoints=checkpoints, patch_size=[4, 4], in_channels=1, output_module="Head")
    declared = set(json.loads((tmp_path / "app.json").read_text())["portable_assets"])
    assert declared == {"model.onnx", "manifest.json", "previous.onnx", "model.fusion.Surest.enter.onnx"}
    # the bundle carries what KonfAI Edge reads of the app's classes in the manifest
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert {key: manifest[key] for key in DECLARED} == DECLARED
    assert (tmp_path / "native_auxiliary.onnx").read_bytes() == b"required by native custom code"


def test_a_graph_reads_its_weights_in_the_checkpoint_beside_it(tmp_path):
    # an app holds its weights once, and its graph still opens in ONNX Runtime from the app's folder
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from konfai_apps.bundle import _read_weights_beside

    torch.manual_seed(0)
    shared, tuned = torch.rand(64, 64), torch.rand(64, 64)
    save_weights({"Model": {"Net": {"other.b": shared, "a": shared, "b": tuned}}}, tmp_path / "fold.safetensors")
    # the checkpoint's `b` is of other values, and a graph names a weight its module does not own as it likes
    held = {"net.a": shared, "net.b": 2 * tuned, "const.lifted_tensor_0": tuned}
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Sum", ["x", *held], ["y"])],
        "net",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [64, 64])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [64, 64])],
        [onnx.numpy_helper.from_array(value.numpy(), name) for name, value in held.items()],
    )
    path = tmp_path / "model.onnx"
    onnx.save(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 18)], ir_version=10), str(path))
    whole = path.read_bytes()

    def answer():
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return session.run(None, {"x": tuned.numpy()})[0]

    expected = answer()
    _read_weights_beside(path, tmp_path / "fold.safetensors")
    stated = onnx.load(str(path), load_external_data=False).graph.initializer
    assert [weight.name for weight in stated if weight.external_data] == ["net.a", "const.lifted_tensor_0"]
    assert path.stat().st_size < len(whole) - 2 * 64 * 64 * 4 + 400
    assert (answer() == expected).all()


def test_a_member_of_other_shapes_is_a_graph_of_its_own_one_per_architecture(tmp_path, monkeypatch):
    # A model whose load builds a layer to the checkpoint's shapes (TotalSegmentator's parts) differs per member.
    from konfai_apps.bundle import export_graph_into_bundle

    own = ["c.onnx", "features.onnx", "model.features.onnx"]  # the app's own stay, whatever they are called
    for name in own:
        (tmp_path / name).write_bytes(b"written earlier")
    (tmp_path / "app.json").write_text(json.dumps(VALID_META | {"portable_assets": own}))
    (tmp_path / "Prediction.yml").write_text(json.dumps({"Predictor": {"Model": {"classpath": "Probe"}}}))
    for name, classes in (("a", 1), ("b", 3), ("c", 1), ("d", 3)):
        save_weights({"Model": {"Net": {"weight": torch.zeros(classes)}}}, tmp_path / f"{name}.safetensors")
    _stub_export(monkeypatch)
    export_graph_into_bundle(
        tmp_path, checkpoints=[f"{name}.safetensors" for name in "abcd"], patch_size=[4, 4], in_channels=1
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["members"] == {"b.safetensors": "model_1", "d.safetensors": "model_1"}
    assert manifest["conditions"] == {"kept": [], "needed": ["'input'[2] >= 2", "[1]", "[3]"]}
    assert {path.name for path in tmp_path.glob("*.onnx")} == {*own, "model.onnx", "model_1.onnx"}
    # each graph holds its architecture's first checkpoint: a's for model.onnx, b's for model_1.onnx
    assert (tmp_path / "model.onnx").read_bytes() == b"[1]"
    assert (tmp_path / "model_1.onnx").read_bytes() == b"[3]"
    declared = set(json.loads((tmp_path / "app.json").read_text())["portable_assets"])
    assert declared == {*own, "model.onnx", "model_1.onnx", "manifest.json"}
    # an export of one architecture leaves the graph of no other behind
    export_graph_into_bundle(tmp_path, checkpoints=["a.safetensors"], patch_size=[4, 4], in_channels=1)
    assert {path.name for path in tmp_path.glob("*.onnx")} == {*own, "model.onnx"}
    declared = json.loads((tmp_path / "app.json").read_text())["portable_assets"]
    assert set(declared) == {*own, "manifest.json", "model.onnx"}


def test_the_model_onnx_of_an_app_exported_as_sub_networks_is_its_own(tmp_path):
    from konfai_apps.bundle import exported_graphs

    (tmp_path / "manifest.json").write_text(
        json.dumps({"konfai_edge_manifest": 1, "forward": {"graphs": {"Net:step": "model.Net.step"}}})
    )
    assert exported_graphs(tmp_path) == {"model.Net.step.onnx"}


def test_the_graph_an_argument_of_a_stage_names_is_the_app_s(tmp_path):
    from konfai_apps.bundle import exported_graphs

    manifest = {
        "konfai_edge_manifest": 1,
        "model": "m.onnx",
        "reads": [{"preprocessing": [{"params": {"model": "own.onnx"}}]}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert exported_graphs(tmp_path) == {"m.onnx"}


def test_checkpoints_of_other_output_channels_share_no_graph_that_enters_a_patch(tmp_path, monkeypatch):
    # The Fold's enter is one graph, traced on the first checkpoint's channels, whatever it makes of them.
    import konfai.export as exporter
    from konfai_apps.bundle import export_graph_into_bundle

    (tmp_path / "app.json").write_text(json.dumps(VALID_META))
    (tmp_path / "Prediction.yml").write_text(json.dumps({"Predictor": {"Model": {"classpath": "Probe"}}}))
    for name, classes in (("a", 2), ("b", 3)):
        save_weights({"Model": {"Net": {"weight": torch.zeros(classes)}}}, tmp_path / f"{name}.safetensors")
    _stub_export(monkeypatch)
    entered = {"patch_combine": {"fusion:Surest": {"enter": "model.fusion.Surest.enter", "channels": 1}}}
    monkeypatch.setattr(exporter, "_export_enters", lambda *args: entered)
    with pytest.raises(AppMetadataError, match=r"'b\.safetensors' has other output channels than the first"):
        export_graph_into_bundle(
            tmp_path, checkpoints=["a.safetensors", "b.safetensors"], patch_size=[4, 4], in_channels=1
        )


@pytest.mark.parametrize("unnamed", [[], ["Net:step"]])
def test_graphs_that_name_no_weight_take_one_checkpoint(tmp_path, monkeypatch, unnamed):
    # A sub-network calling the model's weights from outside: its graph holds them as constants, the first checkpoint's,
    # whatever another sub-network names.
    import konfai.export as exporter
    from konfai_apps.bundle import export_graph_into_bundle

    (tmp_path / "app.json").write_text(json.dumps(VALID_META))
    (tmp_path / "Prediction.yml").write_text("Predictor: {}\n")
    for name in ("a", "b"):
        _weights(tmp_path / f"{name}.safetensors")
    forward = {"graphs": {"Net:step": "model.Net.step"}, "parameters": {"Net:step": False, "Net:body": bool(unnamed)}}

    def export_stub(_config, directory, *_args, **_kwargs):
        for name in ("model.Net.step.onnx", "manifest.json"):
            (directory / name).write_text("{}")
        return directory / "manifest.json", {"parameters": True, "forward": forward, "unnamed": unnamed}

    monkeypatch.setattr(exporter, "export_prediction", export_stub)
    monkeypatch.setattr("konfai_apps.bundle._read_weights_beside", lambda graph, checkpoint: None)
    with pytest.raises(AppMetadataError, match="Net:step hold weights of the model"):
        export_graph_into_bundle(tmp_path, checkpoints=["a.safetensors", "b.safetensors"])
    assert not list(tmp_path.glob("*.onnx")) and not (tmp_path / "manifest.json").exists()
    export_graph_into_bundle(tmp_path, checkpoints=["a.safetensors"])
    assert "model.Net.step.onnx" in json.loads((tmp_path / "app.json").read_text())["portable_assets"]


def test_a_graph_of_its_own_never_replaces_a_file_of_the_app(tmp_path, monkeypatch):
    from konfai_apps.bundle import export_graph_into_bundle

    (tmp_path / "app.json").write_text(json.dumps(VALID_META))
    (tmp_path / "Prediction.yml").write_text(json.dumps({"Predictor": {"Model": {"classpath": "Probe"}}}))
    (tmp_path / "model_1.onnx").write_bytes(b"run natively")
    for name, classes in (("a", 1), ("b", 3)):
        save_weights({"Model": {"Net": {"weight": torch.zeros(classes)}}}, tmp_path / f"{name}.safetensors")
    _stub_export(monkeypatch)
    with pytest.raises(AppMetadataError, match=r"model_1\.onnx"):
        export_graph_into_bundle(tmp_path, checkpoints=["a.safetensors", "b.safetensors"], patch_size=[4, 4])
    assert (tmp_path / "model_1.onnx").read_bytes() == b"run natively"
    assert not (tmp_path / "model.onnx").exists()


def test_repackaging_preserves_a_checkpoint_declared_with_a_relative_prefix(tmp_path):
    app_json = _write(tmp_path / "app.json", VALID_META)
    source = tmp_path / "current.safetensors"
    _weights(source, 1.0)
    bundle = tmp_path / "out" / "MR"
    bundle.mkdir(parents=True)
    (bundle / "app.json").write_text(json.dumps({**VALID_META, "models": ["./current.safetensors"]}))
    (bundle / "current.safetensors").write_bytes(b"old weights")

    assemble_bundle("MR", bundle.parent, app_json, [], [str(source)])

    assert safe_torch_load(bundle / "current.safetensors", "cpu")["Model"]["Net"]["weight"].item() == 1.0
    assert json.loads((bundle / "app.json").read_text())["models"] == ["current.safetensors"]


def _support_workspace(tmp_path):
    root = tmp_path / "workspace"
    (root / "helpers").mkdir(parents=True)
    (root / "helpers" / "__init__.py").write_text("")
    (root / "helpers" / "util.py").write_text("SCALE = 2\n")
    (root / "assets").mkdir()
    (root / "assets" / "table.csv").write_text("a,b\n")
    (root / "Prediction.yml").write_text("Predictor: {}\n")
    _weights(root / "CV_0.safetensors")
    _write(root / "app.json", VALID_META)
    return root


def _assemble_with_support(root, support_files):
    return assemble_bundle(
        "Seg",
        root.parent / "out",
        root / "app.json",
        [str(root / "Prediction.yml")],
        [str(root / "CV_0.safetensors")],
        support_files=support_files,
        support_root=root,
    )


def test_declared_support_files_land_in_the_bundle_and_the_manifest_lists_them(tmp_path):
    root = _support_workspace(tmp_path)

    bundle = _assemble_with_support(root, {"helpers": "helpers", "assets/table.csv": "assets/table.csv"})

    assert (bundle / "helpers" / "util.py").read_text() == "SCALE = 2\n"
    assert (bundle / "assets" / "table.csv").read_text() == "a,b\n"
    meta = json.loads((bundle / "app.json").read_text())
    assert meta["support_files"] == ["assets/table.csv", "helpers/__init__.py", "helpers/util.py"]

    # Repackaging without the helpers removes the files the previous export managed, and keeps the
    # user's own notes beside them.
    (bundle / "NOTES.md").write_text("mine\n")
    _assemble_with_support(root, {"assets/table.csv": "assets/table.csv"})
    assert not (bundle / "helpers").exists() or not any((bundle / "helpers").iterdir())
    assert (bundle / "NOTES.md").read_text() == "mine\n"
    assert (bundle / "assets" / "table.csv").is_file()


def test_two_spellings_of_one_obsolete_file_unlink_it_once(tmp_path):
    root = _support_workspace(tmp_path)
    (root / "helper.py").write_text("SCALE = 1\n")
    bundle = _assemble_with_support(root, {"helpers": "helper.py"})
    meta = json.loads((bundle / "app.json").read_text())
    meta["support_files"] = ["helpers", "assets/../helpers"]
    (bundle / "app.json").write_text(json.dumps(meta))

    _assemble_with_support(root, {"assets/table.csv": "assets/table.csv"})

    assert not (bundle / "helpers").exists()
    assert (bundle / "assets" / "table.csv").is_file()


def test_a_managed_helper_file_can_become_a_support_directory(tmp_path):
    root = _support_workspace(tmp_path)
    (root / "helper.py").write_text("SCALE = 1\n")

    bundle = _assemble_with_support(root, {"helpers": "helper.py"})
    assert (bundle / "helpers").read_text() == "SCALE = 1\n"

    _assemble_with_support(root, {"helpers": "helpers"})
    assert (bundle / "helpers" / "util.py").read_text() == "SCALE = 2\n"


@pytest.mark.parametrize(
    "support_files, support_root, message",
    [
        ({"helpers": "../outside"}, "workspace", "relative path below"),
        ({"helpers": "<anchor>outside"}, "workspace", "relative path below"),
        ({"../up": "helpers"}, "workspace", "relative path below"),
        ({"helpers": "helpers"}, None, "support_root is required"),
        ({"helpers": "missing"}, "workspace", "Cannot read support path"),
    ],
)
def test_support_files_outside_their_root_are_refused_before_anything_is_written(
    tmp_path, support_files, support_root, message
):
    root = _support_workspace(tmp_path)
    out = root.parent / "out"
    # An absolute path of the host: "/x" is relative on Windows, where the anchor is a drive.
    support_files = {k: v.replace("<anchor>", tmp_path.anchor) for k, v in support_files.items()}

    with pytest.raises(AppMetadataError, match=message):
        assemble_bundle(
            "Seg",
            out,
            root / "app.json",
            [str(root / "Prediction.yml")],
            [str(root / "CV_0.safetensors")],
            support_files=support_files,
            support_root=None if support_root is None else root,
        )
    assert not out.exists()


def test_a_symlink_escaping_the_support_root_is_refused(tmp_path):
    root = _support_workspace(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("no\n")
    (root / "helpers" / "leak.txt").symlink_to(secret)

    with pytest.raises(AppMetadataError, match="escapes support_root"):
        _assemble_with_support(root, {"helpers": "helpers"})


def test_bundle_cli_maps_support_files_and_drops_local_packages_from_the_requirements_draft(tmp_path, capsys):
    from konfai_apps.bundle import run_bundle_cli

    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("import einops\nfrom helpers.util import SCALE\n")

    run_bundle_cli(
        {
            "name": "Seg",
            "out": str(root.parent / "out"),
            "app_json": str(root / "app.json"),
            "config": [str(root / "Prediction.yml")],
            "checkpoint": [str(root / "CV_0.safetensors")],
            "model_py": str(root / "Model.py"),
            "support_file": ["helpers=helpers"],
            "support_root": str(root),
        }
    )

    bundle = root.parent / "out" / "Seg"
    assert (bundle / "helpers" / "util.py").is_file()
    drafted = (bundle / "requirements.txt").read_text().split()
    assert "einops" in drafted and "helpers" not in drafted  # a declared local package is not a PyPI dependency

    with pytest.raises(AppMetadataError, match="DESTINATION=SOURCE"):
        run_bundle_cli(
            {
                "name": "Seg",
                "out": str(root.parent / "out"),
                "app_json": str(root / "app.json"),
                "config": [str(root / "Prediction.yml")],
                "checkpoint": [str(root / "CV_0.safetensors")],
                "support_file": ["helpers"],
                "support_root": str(root),
            }
        )


#: The least module KonfAI Edge opens: it starts and calls the interface KonfAI Edge calls.
_MODULE = '(module (memory (export "memory") 1) (func (export "ext_abi") (result i32) (i32.const 1)))'


def _cli(root, **more):
    """``konfai-apps bundle`` of the support workspace's app into ``out/Seg``."""
    from konfai_apps.bundle import run_bundle_cli

    args = {
        "name": "Seg",
        "out": str(root.parent / "out"),
        "app_json": str(root / "app.json"),
        "config": [str(root / "Prediction.yml")],
        "checkpoint": [str(root / "CV_0.safetensors")],
    }
    run_bundle_cli(args | more)
    return root.parent / "out" / "Seg"


def _exporting(tmp_path, transforms: dict | None = None) -> tuple:
    """A workspace whose app the bundle command exports for real: the tests' two-class segmentation network, its
    checkpoint, and the arguments that ship and export it."""
    import importlib.util
    from pathlib import Path

    root = _support_workspace(tmp_path)
    shutil.copy(Path(__file__).resolve().parents[3] / "tests" / "assets" / "Workflows" / "TinySeg.py", root)
    # Under a name of its own: a TinySeg another test imported stays its.
    spec = importlib.util.spec_from_file_location("_exported_tinyseg", root / "TinySeg.py")
    assert spec is not None and spec.loader is not None
    tinyseg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tinyseg)
    torch.save({"Model": tinyseg.TinySegNet().network_states()}, root / "CV_0.pt")
    group = {"transforms": transforms or "None", "patch_transforms": "None", "is_input": True}
    config = {
        "Predictor": {
            "Model": {"classpath": "TinySeg:TinySegNet", "TinySegNet": {"outputs_criterions": "None"}},
            "Dataset": {
                "groups_src": {"MR": {"groups_dest": {"MR": group}}},
                "augmentations": "None",
                "Patch": {"patch_size": [1, 16, 16], "overlap": 0},
            },
            "outputs_dataset": {
                "Head:Softmax": {
                    "OutputDataset": {
                        "final_transforms": {"Argmax": {"dim": 0}},
                        "group": "SEG",
                        "same_as_group": "MR:MR",
                    }
                }
            },
        }
    }
    (root / "Prediction.yml").write_text(json.dumps(config))
    exporting = {
        "checkpoint": [str(root / "CV_0.pt")],
        "support_file": ["TinySeg.py=TinySeg.py"],
        "support_root": str(root),
        "onnx": True,
    }
    return root, config, exporting


def _reordered(content: bytes, pad: int = 0) -> bytes:
    """A ``.safetensors`` with its header in another order, as each write may leave it, and ``pad`` spaces longer."""
    end = 8 + int.from_bytes(content[:8], "little")
    header = json.dumps(dict(reversed(json.loads(content[8:end]).items())), separators=(",", ":"))
    return (end - 8 + pad).to_bytes(8, "little") + header.encode().ljust(end - 8 + pad) + content[end:]


def test_a_graph_reads_its_weights_at_their_place_in_the_file(tmp_path):
    from konfai_apps.bundle import _same_weights

    one, other = tmp_path / "one.safetensors", tmp_path / "other.safetensors"
    save_weights({"Model": {"Net": {"weight": torch.zeros(4)}}, "epoch": 3}, one)
    content = one.read_bytes()
    other.write_bytes(_reordered(content))
    assert other.read_bytes() != content and _same_weights(one, other)
    # The same weights eight bytes further, then no checkpoint: a git-lfs pointer, a file cut short, an empty one.
    for held in (_reordered(content, pad=8), b"version https://git-lfs.github.com/spec/v1\n", content[:20], b""):
        other.write_bytes(held)
        assert not _same_weights(one, other)


def test_an_app_json_lists_the_portable_assets_the_bundle_holds(tmp_path):
    # Packaged again from the same app.json, which names a support file it no longer ships and a graph of other weights.
    app_json = _write(tmp_path / "app.json", VALID_META | {"portable_assets": ["tool.bin", "model.onnx"]})
    (tmp_path / "Prediction.yml").write_text("Predictor: {}")
    (tmp_path / "tool.bin").write_bytes(b"tool")

    def package(value, **options):
        _weights(tmp_path / "a.safetensors", value)
        configs, checkpoints = [tmp_path / "Prediction.yml"], [tmp_path / "a.safetensors"]
        return assemble_bundle("Seg", tmp_path / "out", app_json, configs=configs, checkpoints=checkpoints, **options)

    bundle = package(0.0, support_files={"tool.bin": "tool.bin"}, support_root=tmp_path)
    assert json.loads((bundle / "app.json").read_text())["portable_assets"] == ["tool.bin"]
    _write(bundle / "manifest.json", {"konfai_edge_manifest": 1, "model": "model"})
    (bundle / "model.onnx").write_bytes(b"a graph its app.json does not list")
    assert json.loads((package(0.0) / "app.json").read_text())["portable_assets"] == ["manifest.json", "model.onnx"]
    assert "portable_assets" not in json.loads((package(1.0) / "app.json").read_text())
    assert not {"tool.bin", "model.onnx", "manifest.json"} & {path.name for path in bundle.iterdir()}


def test_an_app_packaged_again_replaces_the_graphs_of_its_last_export(tmp_path, monkeypatch):
    # The app.json is written anew: the graphs the last export wrote stay known as KonfAI Edge's own, so the next one
    # replaces them, and drops the graph of an architecture that left. The training's stays, as the
    # Config.yml the bundle keeps does.
    from konfai_apps.bundle import export_graph_into_bundle

    root = _support_workspace(tmp_path)
    (root / "Prediction.yml").write_text(json.dumps({"Predictor": {"Model": {"classpath": "Probe"}}}))
    training = {"Model": {"classpath": "Probe"}, "Dataset": {"Patch": {"patch_size": [1, 8, 6]}}}
    (root / "Config.yml").write_text(json.dumps({"Trainer": training}))
    for name, classes in (("a", 1), ("b", 3)):
        save_weights({"Model": {"Net": {"weight": torch.zeros(classes)}}, "epoch": 3}, root / f"{name}.safetensors")
    _stub_export(monkeypatch)
    both = ["a.safetensors", "b.safetensors"]
    for named, configs, graphs in (
        (both, ["Prediction.yml"], ["model.onnx", "model_1.onnx"]),
        (both, ["Prediction.yml", "Config.yml"], ["model.onnx", "model.train.onnx", "model_1.onnx"]),
        (both[:1], ["Prediction.yml"], ["model.onnx", "model.train.onnx"]),
    ):

        def finish(update, named=named):
            export_graph_into_bundle(update, checkpoints=named, patch_size=[4, 4], in_channels=1)

        bundle = assemble_bundle(
            "Seg",
            tmp_path / "out",
            root / "app.json",
            configs=[root / name for name in configs],
            checkpoints=[root / name for name in named],
            finish=finish,
        )
        assert sorted(path.name for path in bundle.glob("*.onnx")) == graphs
        assert json.loads((bundle / "app.json").read_text())["portable_assets"] == ["manifest.json", *graphs]
    assert (bundle / "model.train.onnx").read_text() == "[8, 6]"  # the window of its Config.yml, not the prediction's
    # Without an export, the graph stays with the weights it reads and leaves with them, from the bundle's own app.json,
    # which the next one is packaged from too.
    metadata = shutil.copy(bundle / "app.json", root / "own.json")
    for weight, graphs in ((0, graphs), (1, []), (2, [])):
        weights = root / "a.safetensors"
        save_weights({"Model": {"Net": {"weight": torch.full((1,), float(weight))}}, "epoch": 3}, weights)
        weights.write_bytes(_reordered(weights.read_bytes()))
        configs = [root / "Prediction.yml"]
        bundle = assemble_bundle("Seg", tmp_path / "out", metadata, configs=configs, checkpoints=[weights])
        assert sorted(path.name for path in bundle.glob("*.onnx")) == graphs
        assert (bundle / "manifest.json").exists() == bool(graphs)
        assert ("portable_assets" in json.loads((bundle / "app.json").read_text())) == bool(graphs)


def test_a_graph_leaves_with_the_code_it_was_exported_from(tmp_path, monkeypatch):
    # Kept beside another model.py, it would run the former network in the browser, and nothing would say so.
    from konfai_apps.bundle import export_graph_into_bundle

    root = _support_workspace(tmp_path)
    (root / "Prediction.yml").write_text(json.dumps({"Predictor": {"Model": {"classpath": "Probe"}}}))
    save_weights({"Model": {"Net": {"weight": torch.zeros(1)}}, "epoch": 3}, root / "a.safetensors")
    _stub_export(monkeypatch)

    def export(update):
        export_graph_into_bundle(update, checkpoints=["a.safetensors"], patch_size=[4, 4], in_channels=1)

    for code, finish, graphs in (
        ("a = 1", export, ["model.onnx"]),
        ("a = 1", None, ["model.onnx"]),
        ("a = 2", None, []),
    ):
        (root / "model.py").write_text(code)
        bundle = assemble_bundle(
            "Seg",
            tmp_path / "out",
            root / "app.json",
            configs=[root / "Prediction.yml"],
            checkpoints=[root / "a.safetensors"],
            support_files={"model.py": "model.py"},
            support_root=root,
            finish=finish,
        )
        assert sorted(path.name for path in bundle.glob("*.onnx")) == graphs


@pytest.mark.parametrize("named", ["./Dataset/:mha", "default|./Dataset:mha", None])
def test_the_graphs_of_sub_networks_are_called_on_the_cases_of_the_folder_the_command_runs_in(
    tmp_path, monkeypatch, named
):
    # The export runs beside the bundle, which holds no case: ./Dataset is the caller's, as the config's other runs
    # read, and the one KonfAI reads for a config that names none.
    pytest.importorskip("onnxscript")
    sitk = pytest.importorskip("SimpleITK")
    root, config, exporting = _exporting(tmp_path)
    config["Predictor"]["Model"]["graphs"] = ["Logits"]
    config["Predictor"]["Dataset"] |= {"batch_size": 1} | ({"dataset_filenames": [named]} if named else {})
    (root / "Prediction.yml").write_text(json.dumps(config))
    (tmp_path / "Dataset" / "P000").mkdir(parents=True)
    volume = torch.randn(2, 16, 16).numpy()
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / "Dataset" / "P000" / "MR.mha"))
    monkeypatch.chdir(tmp_path)

    bundle = _cli(root, **exporting)

    assert json.loads((bundle / "manifest.json").read_text())["forward"]["graphs"] == {"Logits": "model.Logits"}
    assert (bundle / "model.Logits.onnx").is_file()


def test_a_bundle_takes_an_update_only_once_its_export_and_its_extension_are_checked(tmp_path, capsys):
    # The update is exported and checked on the bundle it makes, beside the bundle: an extension that does not load
    # leaves the bundle the config and the graph it ran before, the manifest the refused export wrote anew included.
    # The graph is told exported once the bundle holds it.
    pytest.importorskip("onnxscript")
    wasmtime = pytest.importorskip("wasmtime")
    root, config, exporting = _exporting(tmp_path)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(_MODULE))
    bundle = _cli(root, extension=str(root / "own.wasm"), **exporting)
    assert f"Model graph exported: {bundle / 'model.onnx'}" in capsys.readouterr().out
    before = {path.name: path.read_bytes() for path in bundle.iterdir() if path.is_file()}
    config["Predictor"]["outputs_dataset"]["Head:Softmax"]["OutputDataset"]["final_transforms"] = "None"
    (root / "Prediction.yml").write_text(json.dumps(config))
    (root / "own.wasm").write_bytes(b"\0asm, and no module")

    with pytest.raises(AppMetadataError, match="is no WebAssembly module"):
        _cli(root, extension=str(root / "own.wasm"), **exporting)
    assert "Model graph exported" not in capsys.readouterr().out
    assert "manifest.json" in before and "model.onnx" in before
    assert {path.name: path.read_bytes() for path in bundle.iterdir() if path.is_file()} == before
    assert not list(bundle.parent.glob(".Seg.*"))


def test_an_update_checks_the_extension_against_the_prediction_config_the_bundle_keeps(tmp_path):
    # The update names its Evaluation.yml alone: the check reads the Prediction.yml the bundle keeps too, whose
    # class the replacement Model.py now scales by 3, which the extension does not: refused.
    from test_extension import DOUBLE, OWN

    pytest.importorskip("onnxscript")
    wasmtime = pytest.importorskip("wasmtime")
    root, _config, exporting = _exporting(tmp_path, {"Model:Scale": {}})
    (root / "Model.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"), **exporting)
    (root / "Model.py").write_text(OWN.replace("scale: float = 2.0", "scale: float = 3.0"))
    (root / "Evaluation.yml").write_text("Evaluator: {}\n")

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not transform a volume"):
        _cli(
            root,
            config=[str(root / "Evaluation.yml")],
            model_py=str(root / "Model.py"),
            extension=str(root / "own.wasm"),
            **exporting,
        )


def test_a_bundle_whose_update_fails_to_take_its_place_is_put_back(tmp_path, monkeypatch):
    # The update checked, the bundle moved aside, and the update refused its place: the bundle is back where it was.
    from pathlib import Path

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(_MODULE))
    bundle = _cli(root, extension=str(root / "own.wasm"))
    before = {path.name: path.read_bytes() for path in bundle.iterdir()}
    rename = Path.rename

    def refused(self, target):
        if self.name.startswith(".Seg.update-") and Path(target) == bundle:
            raise OSError("refused")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", refused)
    with pytest.raises(OSError, match="refused"):
        _cli(root, extension=str(root / "own.wasm"))
    assert {path.name: path.read_bytes() for path in bundle.iterdir()} == before
    assert not list(bundle.parent.glob(".Seg.*"))


def test_a_bundle_whose_previous_copy_stays_is_still_updated(tmp_path, monkeypatch):
    # The update has taken the bundle's place: a copy of the old one that cannot be removed fails nothing, and the
    # next update removes it.
    import konfai_apps.bundle as bundle_module

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(_MODULE))
    bundle = _cli(root, extension=str(root / "own.wasm"))
    (root / "Prediction.yml").write_text("Predictor: {}\n# second\n")
    remove = bundle_module.shutil.rmtree

    def kept(path, *args, **kwargs):
        if not str(path).endswith(".Seg.previous"):
            return remove(path, *args, **kwargs)
        if not kwargs.get("ignore_errors"):
            raise OSError("kept")

    monkeypatch.setattr(bundle_module.shutil, "rmtree", kept)
    _cli(root, extension=str(root / "own.wasm"))
    assert (bundle / "Prediction.yml").read_text().endswith("# second\n")
    # The next update removes it first.
    monkeypatch.setattr(bundle_module.shutil, "rmtree", remove)
    assert (bundle.parent / ".Seg.previous").is_dir()
    _cli(root, extension=str(root / "own.wasm"))
    assert not list(bundle.parent.glob(".Seg.*"))


def test_an_export_does_not_write_through_a_link_beside_the_configs(tmp_path):
    # A manifest the bundle holds as a link elsewhere: the export would write the new one there, so it is refused.
    # A link the export does not write (an icon) is the bundle's own, and the export runs beside it.
    pytest.importorskip("onnxscript")
    root, _config, exporting = _exporting(tmp_path)
    bundle = _cli(root, **{key: value for key, value in exporting.items() if key != "onnx"})
    (tmp_path / "elsewhere.json").write_text("not the bundle's")
    (tmp_path / "icon.png").write_bytes(b"png")
    (bundle / "icon.png").symlink_to(tmp_path / "icon.png")
    assert (_cli(root, **exporting) / "model.onnx").is_file()
    (bundle / "manifest.json").unlink()
    (bundle / "manifest.json").symlink_to(tmp_path / "elsewhere.json")

    with pytest.raises(AppMetadataError, match=r"manifest\.json"):
        _cli(root, **exporting)
    assert (tmp_path / "elsewhere.json").read_text() == "not the bundle's"


def test_an_export_runs_whatever_code_page_its_output_is_in(tmp_path, monkeypatch):
    # The export's interpreter writes to the output it is handed, which on Windows off a console is in the ANSI code
    # page: a ✅ the app prints (torch.onnx printed one) is none of cp1252's characters, and the export died on it.
    pytest.importorskip("onnxscript")
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    root, _config, exporting = _exporting(tmp_path)
    with open(root / "TinySeg.py", "a", encoding="utf-8") as module:
        module.write('\nprint("\u2705")\n')
    assert (_cli(root, **exporting) / "model.onnx").is_file()


def test_an_update_whose_export_stops_short_is_refused(tmp_path):
    # The model's module ends the interpreter cleanly before the export: no graph, so no update.
    root, config, exporting = _exporting(tmp_path)
    (root / "Exits.py").write_text("import sys\n\nsys.exit(0)\n")
    config["Predictor"]["Model"]["classpath"] = "Exits:TinySegNet"
    (root / "Prediction.yml").write_text(json.dumps(config))
    exporting["support_file"].append("Exits.py=Exits.py")

    with pytest.raises(AppMetadataError, match="did not finish"):
        _cli(root, **exporting)
    assert not (tmp_path / "out" / "Seg").exists()


def test_an_update_is_checked_with_a_module_found_on_a_relative_import_path(tmp_path, monkeypatch):
    # The process finds a module through a path relative to where it runs: so does the check, which runs elsewhere.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (tmp_path / "deps").mkdir()
    (tmp_path / "deps" / "relscales.py").write_text(OWN)
    (root / "Model.py").write_text("from relscales import Scale\n")
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend("deps")
    for module in ("Model", "relscales"):
        monkeypatch.delitem(sys.modules, module, raising=False)

    assert (_cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm")) / "own.wasm").is_file()


def test_bytecode_the_bundle_holds_is_none_the_check_reads(tmp_path):
    # An unchecked bytecode of the old Model.py beside it in the bundle: the check reads the new source, which
    # scales by 3, and refuses.
    import py_compile

    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    bundle = _cli(root, model_py=str(root / "Model.py"))
    cache = bundle / "__pycache__" / f"Model.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(
        str(bundle / "Model.py"), cfile=str(cache), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    (root / "Model.py").write_text(OWN.replace("scale: float = 2.0", "scale: float = 3.0"))

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not transform a volume"):
        _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))


@pytest.mark.parametrize(
    "planted",
    [
        "a directory at the manifest",
        "a link at the requirements the bundle holds",
        "a folder at the requirements",
        "a graph kept in another case",
    ],
)
def test_every_file_a_bundle_s_update_writes_lands_on_nothing_but_a_file_of_its_own(tmp_path, planted):
    # What the update writes, beside the configs or once published, it writes whole: into no directory, through no
    # link (konfai.utils.utils.owned_destination).
    pytest.importorskip("onnxscript")
    root, _config, exporting = _exporting(tmp_path)
    bundle = _cli(root, **{key: value for key, value in exporting.items() if key != "onnx"})
    (tmp_path / "elsewhere.txt").write_text("not the bundle's")
    if planted == "a directory at the manifest":
        (bundle / "manifest.json").mkdir()
        with pytest.raises(AppMetadataError, match=r"manifest\.json' is a directory"):
            _cli(root, **exporting)
    elif planted == "a folder at the requirements":
        (root / "Model.py").write_text("import einops\n")
        (bundle / "requirements.txt").mkdir()
        with pytest.raises(AppMetadataError, match=r"requirements\.txt is no file"):
            _cli(root, model_py=str(root / "Model.py"))
    elif planted == "a graph kept in another case":
        (bundle / "MODEL.onnx").write_bytes(b"the bundle's")
        with pytest.raises(AppMetadataError, match=r"model\.onnx' is named 'MODEL\.onnx' in another case"):
            _cli(root, **exporting)
        assert [path.name for path in bundle.iterdir() if path.suffix.lower() == ".onnx"] == ["MODEL.onnx"]
        assert (bundle / "MODEL.onnx").read_bytes() == b"the bundle's"
    else:
        # The requirements the bundle holds are its author's: no draft is written over them, nor through them.
        (root / "Model.py").write_text("import einops\n")
        (bundle / "requirements.txt").symlink_to(tmp_path / "elsewhere.txt")
        _cli(root, model_py=str(root / "Model.py"))
        assert (bundle / "Model.py").is_file() and (bundle / "requirements.txt").is_symlink()
    assert (tmp_path / "elsewhere.txt").read_text() == "not the bundle's"


def test_the_import_path_of_a_bundle_s_check_is_the_update_s(tmp_path, monkeypatch):
    # The empty entry is the caller's folder, an entry inside the bundle its counterpart in the update, every other
    # entry absolute; the update comes first.
    from konfai_apps.bundle import _import_path

    bundle, update = tmp_path / "out" / "Seg", tmp_path / "out" / ".Seg.update-1"
    (bundle / "lib").mkdir(parents=True)
    (tmp_path / "link").symlink_to(bundle / "lib")
    monkeypatch.chdir(tmp_path)
    entries = ["", "deps", str(tmp_path / "abs"), str(bundle), str(bundle / "lib"), str(tmp_path / "link")]
    assert _import_path(entries, bundle, update) == [
        str(update.absolute()),
        str(tmp_path),
        str(tmp_path / "deps"),
        str(tmp_path / "abs"),
        str(update.absolute()),
        str(update.absolute() / "lib"),
        str(update.absolute() / "lib"),
    ]


@pytest.mark.parametrize("naming", ["Prediction.yml", "Evaluation.yml", "Uncertainty.yml", "Evaluation.yaml"])
def test_an_update_checks_its_extension_against_every_config_the_bundle_keeps(tmp_path, naming):
    # The update brings a new Model.py, which scales by 3, and no --onnx: a config KonfAI Edge runs names that class,
    # the Prediction.yml the bundle keeps or the Evaluator's config the update brings, and the extension, which
    # doubles, is refused for it.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    scaled = "  Dataset:\n    transforms:\n      Model:Scale: {}\n"
    (root / "Prediction.yml").write_text("Predictor:\n" + (scaled if naming == "Prediction.yml" else "  {}\n"))
    _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    (root / "Model.py").write_text(OWN.replace("scale: float = 2.0", "scale: float = 3.0"))
    brought = "Evaluation.yml" if naming == "Prediction.yml" else naming
    (root / brought).write_text("Evaluator:\n" + (scaled if brought == naming else "  {}\n"))

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not transform a volume"):
        _cli(root, config=[str(root / brought)], model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))


@pytest.mark.parametrize(
    "kept",
    [
        "Trainer:\n  Dataset:\n    transforms:\n      Model:Scale: {scale: 3.0}\n",
        "Trainer:\n  Dataset:\n    transforms:\n      Model:Boxed: {}\n",
        "- notes of the app's, no config\n",
        "Predictor: [a file that does not parse\n",
        b"Predictor: \xff\n",
        None,
    ],
    ids=[
        "a training class the extension does not stand for",
        "a training class bound by no value",
        "no config",
        "no YAML",
        "no text",
        "a folder named as a config",
    ],
)
def test_an_update_leaves_the_training_config_out_of_its_extension_s_check(tmp_path, kept):
    # KonfAI Edge runs a Predictor's or an Evaluator's config, never a Trainer's: the training config, its classes
    # bound by values only training gives, is the bundle's and no check's, as is a file KonfAI Edge could not read.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text(
        OWN + "\n\nclass Boxed(Scale):\n    def __init__(self, source: str) -> None:\n        super().__init__()\n"
    )
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    held = kept if isinstance(kept, bytes) else (kept or "Trainer: {}\n").encode()
    (root / "Config.yml").write_bytes(held)
    if kept is None:  # a folder the bundle keeps
        (_cli(root) / "notes.yaml").mkdir()

    bundle = _cli(
        root,
        config=[str(root / "Prediction.yml"), str(root / "Config.yml")],
        model_py=str(root / "Model.py"),
        extension=str(root / "own.wasm"),
    )
    assert (bundle / "Config.yml").read_bytes() == held
    assert (bundle / "own.wasm").exists()


@pytest.mark.parametrize(
    "made",
    [
        "a support file's requirements",
        "requirements the bundle holds",
        "a support file's Model.py",
        "a module the update drops",
        "an empty folder of the module's name",
        "a folder of examples of the module's name",
        "a folder named as the module's file",
        "a bundle left aside",
    ],
)
def test_the_requirements_drafted_are_those_of_the_bundle_the_update_makes(tmp_path, made):
    # The draft reads the bundle the update makes, where it holds no requirements (a support file's, or the author's
    # it kept): the Model.py a support file brings is read, an import of a module the update drops is a requirement,
    # and a bundle an earlier update left aside is the one updated.
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("import einops\n")
    (root / "einops.py").write_text("")
    (root / "listed.txt").write_text("numpy-stl\n")
    if made == "a support file's requirements":
        support = {"support_file": ["requirements.txt=listed.txt"], "support_root": str(root)}
        bundle = _cli(root, model_py=str(root / "Model.py"), **support)
        assert (bundle / "requirements.txt").read_text() == "numpy-stl\n"
        return
    if made == "requirements the bundle holds":
        bundle = _cli(root, model_py=str(root / "Model.py"), requirements=str(root / "listed.txt"))
        _cli(root)
        assert (bundle / "requirements.txt").read_text() == "numpy-stl\n"
        return
    if made == "a support file's Model.py":
        bundle = _cli(root, support_file=["./Model.py=Model.py"], support_root=str(root))
        assert (bundle / "requirements.txt").read_text() == "einops\n"
        return
    if made == "a module the update drops":
        bundle = _cli(
            root, model_py=str(root / "Model.py"), support_file=["einops.py=einops.py"], support_root=str(root)
        )
        assert not (bundle / "requirements.txt").exists()  # einops is the bundle's own module
    elif made in ("an empty folder of the module's name", "a folder of examples of the module's name"):
        bundle = _cli(root, model_py=str(root / "Model.py"))
        (bundle / "requirements.txt").unlink()
        # No package (no __init__.py) of the name: what the import resolves to is the installed one.
        (bundle / "einops" / "examples").mkdir(parents=True)
        if made == "a folder of examples of the module's name":
            (bundle / "einops" / "examples" / "example.py").write_text("")
    elif made == "a folder named as the module's file":
        bundle = _cli(root, model_py=str(root / "Model.py"))
        (bundle / "requirements.txt").unlink()
        (bundle / "einops.py").mkdir()  # no module file
    else:
        bundle = _cli(root, model_py=str(root / "Model.py"))
        (bundle / "requirements.txt").unlink()
        bundle.rename(bundle.with_name(".Seg.previous"))
    _cli(root)
    assert (bundle / "requirements.txt").read_text() == "einops\n"


def test_a_bundle_reached_by_a_link_is_updated_where_the_link_leads(tmp_path):
    # The update takes the place of the folder the link names, which the link then names still, as a direct update
    # writes there.
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("import einops\n")
    bundle = _cli(root, model_py=str(root / "Model.py"))
    (bundle / "requirements.txt").unlink()
    (tmp_path / "kept").mkdir()
    bundle.rename(tmp_path / "kept" / "SegV")
    bundle.symlink_to(tmp_path / "kept" / "SegV")
    (root / "Model.py").write_text("import einops\nimport scipy\n")

    _cli(root, model_py=str(root / "Model.py"))
    assert bundle.is_symlink() and (bundle / "Model.py").read_text() == "import einops\nimport scipy\n"
    assert sorted(path.name for path in bundle.parent.iterdir()) == ["Seg"]


def test_a_bundle_s_name_is_none_of_the_command_s_scratch_folders(tmp_path):
    # `.Seg.previous` is the folder an update leaves the bundle in: no bundle takes such a name.
    root = _support_workspace(tmp_path)
    with pytest.raises(AppMetadataError, match=r"starts with '\.'"):
        _cli(root, name=".Seg.previous")


@pytest.mark.parametrize(
    ("system", "read", "named"),
    [
        ("nt", r"\\?\UNC\host\share\Seg\Bridge.py", r"\\host\share\Seg\Bridge.py"),
        ("nt", r"\\?\Volume{0}\Seg\Bridge.py", r"\\?\Volume{0}\Seg\Bridge.py"),
        ("posix", r"\\?\C:\out", r"\\?\C:\out"),  # a name like any other
    ],
)
def test_a_link_windows_reads_back_in_its_extended_form_names_the_path_it_extends(monkeypatch, system, read, named):
    # A share's extended form is \\?\UNC\host\share\..., read as \\host\share\...; a volume's by its GUID extends
    # no such path; on POSIX the name is a name.
    import ntpath
    import types

    import konfai_apps.bundle as bundle_module

    monkeypatch.setattr(
        bundle_module, "os", types.SimpleNamespace(name=system, readlink=lambda link: read, path=ntpath)
    )
    assert bundle_module._read_link("Alias.py") == named


@pytest.mark.parametrize("read_back", ["as written", "as Windows reads it"])
def test_a_link_the_update_re_points_keeps_the_link_it_names(tmp_path, monkeypatch, read_back):
    # Alias.py names Bridge.py by its absolute path, which names Model.py: re-pointed into the update, it names
    # Bridge.py still, and the update keeps the bundle's chain of links. Windows reads an absolute target back as
    # \\?\C:\..., in which no path of the bundle is spelled.
    if read_back == "as Windows reads it":
        import types

        import konfai_apps.bundle as bundle_module

        def extended(link):
            named = os.readlink(link)
            return "\\\\?\\" + named if os.path.isabs(named) and not named.startswith("\\\\?\\") else named

        monkeypatch.setattr(
            bundle_module, "os", types.SimpleNamespace(**{**vars(os), "name": "nt", "readlink": extended})
        )
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("import einops\n")
    bundle = _cli(root, model_py=str(root / "Model.py"))
    (bundle / "requirements.txt").unlink()
    (bundle / "Bridge.py").symlink_to("Model.py")
    (bundle / "Alias.py").symlink_to((bundle / "Bridge.py").absolute())

    _cli(root)
    assert os.readlink(bundle / "Alias.py") == "Bridge.py"


def test_the_check_of_a_bundle_holding_a_module_named_as_python_s_own_runs(tmp_path):
    # A json.py of the bundle's is the app's module, imported once the check is loaded: the check's own json is
    # Python's, as when the app runs.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    bundle = _cli(root, model_py=str(root / "Model.py"))
    (bundle / "json.py").write_text("raise ImportError('the bundle json')\n")

    _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    assert (bundle / "own.wasm").is_file()


@pytest.mark.parametrize("held", ["a support file", "a file the bundle keeps"])
def test_requirements_are_named_requirements_txt(tmp_path, held):
    # konfai-apps installs requirements.txt by that name: a file of another case, brought or kept, would be no
    # requirements on a file system telling case apart, and the same file as a draft on one that does not.
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("import einops\n")
    (root / "listed.txt").write_text("numpy-stl\n")
    given: dict = {"support_file": ["Requirements.txt=listed.txt"], "support_root": str(root)}
    if held == "a file the bundle keeps":
        bundle = _cli(root, model_py=str(root / "Model.py"))
        (bundle / "requirements.txt").rename(bundle / "Requirements.txt")
        given = {}
    with pytest.raises(AppMetadataError, match=r"Requirements\.txt is named apart from requirements\.txt"):
        _cli(root, model_py=str(root / "Model.py"), **given)


@pytest.mark.parametrize("kept", ["docs/notes.txt", "cache/lookup.pt"])
def test_a_file_the_bundle_keeps_is_its_own_while_the_update_is_checked(tmp_path, kept):
    # The app's code the check runs writes a file the bundle keeps, in place, and the update is refused: the bundle's
    # file is as it was, the update holding a copy of every file but the checkpoints app.json declares.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    bundle = _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    (bundle / kept).parent.mkdir()
    (bundle / kept).write_text("the bundle's")
    written = f'with open("{kept}", "r+") as notes:\n    notes.write("in place")\n'
    (root / "Model.py").write_text(written + OWN.replace("scale: float = 2.0", "scale: float = 3.0"))

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not transform a volume"):
        _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    assert (bundle / kept).read_text() == "the bundle's"


def test_a_link_to_itself_the_bundle_keeps_is_no_name_the_update_reads(tmp_path):
    # The names a repack compares are the bundle's entries as named, none followed: a link to itself is one.
    root = _support_workspace(tmp_path)
    bundle = _cli(root)
    (bundle / "loop").symlink_to("loop")
    _cli(root)
    assert (bundle / "loop").is_symlink()


def test_a_config_spelled_as_a_kept_one_in_another_case_is_refused(tmp_path):
    # Prediction.yml kept, prediction.yml brought: one file on a file system telling no case apart, and the one
    # konfai reads by its name is the old one on the others.
    root = _support_workspace(tmp_path)
    bundle = _cli(root)
    (root / "prediction.yml").write_text("Predictor: {}\n")
    with pytest.raises(AppMetadataError, match="one file on a file system telling no case apart"):
        _cli(root, config=[str(root / "prediction.yml")])
    assert sorted(path.name for path in bundle.glob("*.yml")) == ["Prediction.yml"]


@pytest.mark.parametrize(
    ("name", "refusal"),
    [
        ("Manifest.json", "Manifest.json takes the name of a file"),
        ("model.onnx", "model.onnx takes the name of a file"),
        ("Requirements.txt", "Requirements.txt takes the name of a file"),
        ("APP.JSON", "'app.json' and 'APP.JSON' are one file"),
    ],
)
def test_an_extension_named_as_a_file_the_bundle_command_writes_is_refused(tmp_path, name, refusal):
    # The export would write its manifest over the extension, the draft its requirements, the command its app.json,
    # in any case: refused before anything is written, a graph's name with or without an export.
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("import einops\n")
    (root / "built").mkdir()  # apart from the workspace's app.json, which a file system telling no case apart holds
    (root / "built" / name).write_bytes(b"\0asm")

    with pytest.raises(AppMetadataError, match=re.escape(refusal)):
        _cli(root, model_py=str(root / "Model.py"), extension=str(root / "built" / name), onnx=name == "Manifest.json")
    assert not (tmp_path / "out" / "Seg").exists()


@pytest.mark.parametrize("spelled", ["absolute", "relative"])
def test_a_link_into_the_bundle_reads_the_update_s_file(tmp_path, spelled):
    # Alias.py links to the bundle's Model.py, by its absolute path or out of the bundle and back: the check reads
    # the Model.py the update brings, which scales by 3, as the published bundle will.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Alias:Scale: {}\n")
    bundle = _cli(root, model_py=str(root / "Model.py"))
    (bundle / "Alias.py").symlink_to((bundle / "Model.py").resolve() if spelled == "absolute" else "../Seg/Model.py")
    (root / "Model.py").write_text(OWN.replace("scale: float = 2.0", "scale: float = 3.0"))

    with pytest.raises(AppMetadataError, match="'Alias:Scale' does not transform a volume"):
        _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    # A link reaching out of the bundle through another link reads what it read.
    (tmp_path / "out" / "shared" / "sub").mkdir(parents=True)
    (tmp_path / "out" / "shared" / "icon.png").write_bytes(b"shared")
    (bundle / "icon.png").write_bytes(b"the bundle's")
    # It reads what it read, as the system reads '..': past the link on POSIX (shared), off the name on Windows (the
    # bundle's). The targets are in the system's separators: Windows reads no '/' in a link's target.
    (bundle / "pivot").symlink_to(os.path.join("..", "shared", "sub"))
    (bundle / "Alias.png").symlink_to(os.path.join("pivot", "..", "icon.png"))
    read = (bundle / "Alias.png").read_bytes()
    (root / "Model.py").write_text(OWN)
    _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    assert (bundle / "Alias.png").read_bytes() == read


def test_a_copy_an_earlier_update_left_that_cannot_be_removed_is_named(tmp_path, monkeypatch):
    # The bundle is in place and its old copy beside it cannot be removed: the packaging says which, and stops.
    import konfai_apps.bundle as bundle_module

    root = _support_workspace(tmp_path)
    bundle = _cli(root)
    (bundle.parent / ".Seg.previous").mkdir()
    remove = bundle_module.shutil.rmtree

    def locked(path, *args, **kwargs):
        if str(path).endswith(".Seg.previous") and not kwargs.get("ignore_errors"):
            raise PermissionError("locked")
        return remove(path, *args, **kwargs)

    monkeypatch.setattr(bundle_module.shutil, "rmtree", locked)
    with pytest.raises(AppMetadataError, match=r"\.Seg\.previous is left from an earlier update"):
        _cli(root)


def test_a_bundle_left_only_as_its_previous_copy_is_put_back_first(tmp_path):
    # Both renames refused, the bundle stayed only as its copy beside it: the next packaging, in this process or
    # another, puts it back, user files and all, before it clears its scratch folders.
    root = _support_workspace(tmp_path)
    bundle = _cli(root)
    (bundle / "notes.txt").write_text("mine\n")
    bundle.rename(bundle.with_name(".Seg.previous"))

    _cli(root)
    assert (bundle / "notes.txt").read_text() == "mine\n"
    assert not list(bundle.parent.glob(".Seg.*"))


def test_an_export_whose_model_needs_what_is_missing_fails_the_update(tmp_path, capfd):
    # The extension's check alone stands down without wasmtime: an export whose model needs it fails, on that import.
    root, config, exporting = _exporting(tmp_path)
    (root / "Missing.py").write_text("raise ModuleNotFoundError(\"No module named 'wasmtime'\", name='wasmtime')\n")
    config["Predictor"]["Model"]["classpath"] = "Missing:TinySegNet"
    (root / "Prediction.yml").write_text(json.dumps(config))
    (root / "own.wasm").write_bytes(b"\0asm")
    exporting["support_file"].append("Missing.py=Missing.py")

    with pytest.raises(AppMetadataError):
        _cli(root, extension=str(root / "own.wasm"), **exporting)
    assert "Missing.py" in capfd.readouterr().err
    assert not (tmp_path / "out" / "Seg").exists()


def test_an_update_is_checked_with_the_modules_the_bundle_keeps(tmp_path, monkeypatch, capsys):
    # The Model.py a first packaging carried stays in the bundle when the next one names none: the classes the next
    # config names from it are the app's, and the staged update reads them there.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    # It reads a file beside it, which the next packaging ships.
    (root / "Model.py").write_text(
        f"from pathlib import Path\n\nTWICE = Path(__file__).with_name('twice.txt').read_text()\n{OWN}"
    )
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    monkeypatch.delitem(sys.modules, "Model", raising=False)
    (root / "twice.txt").write_text("2")
    support = {"support_file": ["twice.txt=twice.txt"], "support_root": str(root)}
    bundle = _cli(root, model_py=str(root / "Model.py"), **support)
    (root / "Model.py").unlink()
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")

    capsys.readouterr()
    assert (_cli(root, extension=str(root / "own.wasm"), **support) / "own.wasm").is_file()
    assert "Extension checked against: Model:Scale" in capsys.readouterr().out
    assert (bundle / "Model.py").read_text().endswith(OWN)


@pytest.mark.parametrize("out", ["absolute", "relative"])
def test_an_update_is_checked_without_the_support_files_it_drops(tmp_path, monkeypatch, out):
    # The Model.py the bundle keeps imports a support module the update no longer declares, which the update removes:
    # the staged check reads the bundle as the update leaves it, and the import fails there, whatever spells the
    # output folder.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("from scales import Scale\n")
    (root / "scales.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    for module in ("Model", "scales"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    # Checked once with it, which imports it.
    support = {"support_file": ["scales.py=scales.py"], "support_root": str(root)}
    monkeypatch.chdir(tmp_path)
    folder = {"out": "out"} if out == "relative" else {}
    bundle = _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"), **support, **folder)

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not import"):
        _cli(root, extension=str(root / "own.wasm"), **folder)
    assert (bundle / "scales.py").read_text() == OWN


def test_an_update_is_checked_without_a_module_the_process_imported_from_the_bundle(tmp_path, monkeypatch):
    # The process imported the bundle's support module, which the update drops: the check does not take it from there.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "Model.py").write_text("from dropped import Scale\n")
    (root / "dropped.py").write_text(OWN)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    support = {"support_file": ["dropped.py=dropped.py"], "support_root": str(root)}
    bundle = _cli(root, model_py=str(root / "Model.py"), **support)
    for module in ("Model", "dropped"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    sys.path.insert(0, str(bundle))
    try:
        import dropped  # noqa: F401
    finally:
        sys.path.remove(str(bundle))

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not import"):
        _cli(root, extension=str(root / "own.wasm"))
    # Nor from the bundle on the path the process imports from, which it keeps.
    monkeypatch.delitem(sys.modules, "dropped")
    monkeypatch.syspath_prepend(str(bundle))
    with pytest.raises(AppMetadataError, match="'Model:Scale' does not import"):
        _cli(root, extension=str(root / "own.wasm"))
    assert sys.path[0] == str(bundle)


def test_an_update_is_checked_without_a_folder_of_the_bundle_on_the_import_path(tmp_path, monkeypatch):
    # The process imports from a folder inside the bundle, which the update drops: the check does not read it.
    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "lib").mkdir()
    (root / "lib" / "libscales.py").write_text(OWN)
    (root / "Model.py").write_text("from libscales import Scale\n")
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    bundle = _cli(root, model_py=str(root / "Model.py"), support_file=["lib=lib"], support_root=str(root))
    monkeypatch.syspath_prepend(str(bundle / "lib"))
    for module in ("Model", "libscales"):
        monkeypatch.delitem(sys.modules, module, raising=False)

    with pytest.raises(AppMetadataError, match="'Model:Scale' does not import"):
        _cli(root, extension=str(root / "own.wasm"))


def test_a_second_packaging_in_one_process_checks_its_own_modules(tmp_path, monkeypatch, capsys):
    # A Model imported before is not the first packaging's, and the first packaging's is not the second's, which
    # scales by 3: each checks its own, the second is refused, and the Model imported before is the process's again.
    from types import ModuleType

    from test_extension import DOUBLE, OWN

    wasmtime = pytest.importorskip("wasmtime")
    root = _support_workspace(tmp_path)
    (root / "own.wasm").write_bytes(wasmtime.wat2wasm(DOUBLE))
    (root / "Prediction.yml").write_text("Predictor:\n  Dataset:\n    transforms:\n      Model:Scale: {}\n")
    before = ModuleType("Model")
    monkeypatch.setitem(sys.modules, "Model", before)
    for scale in (2.0, 3.0):
        (root / "Model.py").write_text(OWN.replace("scale: float = 2.0", f"scale: float = {scale}"))
        if scale == 2.0:
            _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
            assert "Extension checked against: Model:Scale" in capsys.readouterr().out
            continue
        with pytest.raises(
            AppMetadataError, match="'Model:Scale' does not transform a volume as the Python class does"
        ):
            _cli(root, model_py=str(root / "Model.py"), extension=str(root / "own.wasm"))
    # The process keeps the Model it held, and no check wrote bytecode into the bundle.
    assert sys.modules["Model"] is before
    assert not list((tmp_path / "out" / "Seg").rglob("__pycache__"))


def test_an_extension_is_planned_with_the_bundle_s_other_files(tmp_path):
    # Its name beside a support file of another source is refused before anything is written, a symlink in the
    # bundle under its name is not written through, and an extension of its own name lands.
    module = pytest.importorskip("wasmtime").wat2wasm(_MODULE)
    root = _support_workspace(tmp_path)
    (root / "engine.wasm").write_bytes(b"a support file")
    (tmp_path / "built").mkdir()
    (tmp_path / "built" / "engine.wasm").write_bytes(module)
    support = {"support_file": ["engine.wasm=engine.wasm"], "support_root": str(root)}

    with pytest.raises(AppMetadataError, match=r"Different bundle files would overwrite 'engine\.wasm'"):
        _cli(root, extension=str(tmp_path / "built" / "engine.wasm"), **support)
    assert not (tmp_path / "out").exists()
    bundle = _cli(root)
    (tmp_path / "elsewhere.wasm").write_bytes(b"not the bundle's")
    (bundle / "engine.wasm").symlink_to(tmp_path / "elsewhere.wasm")
    with pytest.raises(AppMetadataError, match="symlink"):
        _cli(root, extension=str(tmp_path / "built" / "engine.wasm"))
    assert (tmp_path / "elsewhere.wasm").read_bytes() == b"not the bundle's"
    (bundle / "engine.wasm").unlink()
    (tmp_path / "built" / "own.wasm").write_bytes(module)
    assert (_cli(root, extension=str(tmp_path / "built" / "own.wasm"), **support) / "own.wasm").read_bytes() == module
