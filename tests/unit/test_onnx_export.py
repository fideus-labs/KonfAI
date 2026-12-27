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

"""ONNX export parity (onnxruntime vs torch) across the whole KonfAI YAML catalog."""

import itertools
import json
import math
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

CATALOG = Path(__file__).resolve().parents[2] / "konfai" / "models" / "yaml"
CATALOG_MODELS = sorted(CATALOG.glob("*.yml"))


def _example_input(params: dict) -> torch.Tensor:
    """A small fixed-shape patch matching the model's declared dim / channels."""
    dim = int(params.get("dim", 2))
    channels = params.get("channels")
    in_channels = params.get("in_channels") or (channels[0] if isinstance(channels, list) and channels else 1)
    patch_size = params.get("patch_size")
    size = patch_size * 2 if patch_size else (64 if dim == 2 else 48)
    return torch.randn(1, int(in_channels), *([size] * dim))


@pytest.fixture(autouse=True)
def _config_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setenv("KONFAI_config_file", str(tmp_path / "config.yml"))


def test_an_export_leaves_onnx_runtime_nothing_to_send(tmp_path):
    # ONNX Runtime 1.32 names the machine (deviceid) and queues what it sends (onnxruntime.db) under the user's home.
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    value = [onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1]) for name in "xy"]
    graph = onnx.helper.make_graph([onnx.helper.make_node("Relu", ["x"], ["y"])], "graph", value[:1], value[1:])
    opset = [onnx.helper.make_opsetid("", 18)]
    onnx.save(onnx.helper.make_model(graph, opset_imports=opset, ir_version=10), tmp_path / "model.onnx")
    code = "import sys; from pathlib import Path; from konfai.export import _session; _session(Path(sys.argv[1]))"
    unset = {"ORT_DISABLE_TELEMETRY", "XDG_CACHE_HOME"}
    env = {key: value for key, value in os.environ.items() if key not in unset} | {"HOME": str(tmp_path / "home")}
    (tmp_path / "home").mkdir()
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "model.onnx")], env=env, check=True)
    assert not [path for path in (tmp_path / "home").rglob("*") if path.name in {"deviceid", "onnxruntime.db"}]


@pytest.mark.slow
@pytest.mark.parametrize("yml", CATALOG_MODELS, ids=lambda p: p.stem)
def test_catalog_model_exports_with_parity(yml, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.export import _NamedHead, export_to_onnx, select_inference_head
    from konfai.utils.model_builder import build_model_from_yaml

    params = yaml.safe_load(yml.read_text()).get("parameters", {}) or {}
    model = build_model_from_yaml(yaml_path=str(yml)).eval()
    example = _example_input(params)

    head = select_inference_head(model, example)
    assert "argmax" not in head.lower(), f"{yml.stem}: exported an integer label head {head!r}"

    onnx_path, _ = export_to_onnx(model, tmp_path, example)  # output_module auto-selected
    assert onnx_path.exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["output_module"] == head
    assert manifest["patch"]["dim"] == int(params.get("dim", 2))

    with torch.no_grad():
        reference = _NamedHead(model, [head])(example).numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    produced = session.run(None, {"input": example.numpy().astype(np.float32)})[0]

    assert produced.shape == reference.shape
    assert float(np.mean(np.abs(produced - reference))) < 1e-4


def test_explicit_head_overrides_auto_selection(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    from konfai.export import export_to_onnx, list_output_modules
    from konfai.models.python.segmentation.UNet import UNet

    model = UNet(dim=2, channels=[1, 8, 16], nb_class=2).eval()
    example = torch.randn(1, 1, 64, 64)

    heads = [name for name, _ in list_output_modules(model, example)]
    head = "UNetBlock_0.Head.Softmax"
    assert head in heads, f"expected full-res head among {heads[-5:]}"

    export_to_onnx(model, tmp_path, example, [head], opset=18)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["output_module"] == head
    assert manifest["patch"]["overlap"] is None
    assert manifest["blend"] == "Overwrite"


def test_the_exported_graph_names_no_path_of_the_machine_that_exported_it(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    import konfai
    from konfai.export import export_to_onnx
    from konfai.models.python.segmentation.UNet import UNet

    model = UNet(dim=2, channels=[1, 8, 16], nb_class=2).eval()
    export_to_onnx(model, tmp_path, torch.randn(1, 1, 64, 64), ["UNetBlock_0.Head.Softmax"], opset=18)
    graph = str(onnx.load(str(tmp_path / "model.onnx")))
    for installed in (konfai, torch):
        assert str(Path(installed.__file__).resolve().parent) not in graph, installed.__name__


def test_any_module_exposing_named_forward_exports(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.export import export_to_onnx

    class Plain(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

        def named_forward(self, x):
            y = self.conv(x)
            yield "conv", y
            yield "act", torch.tanh(y)

    model = Plain().eval()
    example = torch.randn(1, 1, 32, 32)
    onnx_path, manifest = export_to_onnx(model, tmp_path, example)

    assert manifest["output_module"] == "act"
    produced = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
        None, {"input": example.numpy()}
    )[0]
    with torch.no_grad():
        np.testing.assert_allclose(produced, torch.tanh(model.conv(example)).numpy(), atol=1e-5)


def test_a_buffer_no_checkpoint_holds_is_a_constant_named_apart_from_the_weights(tmp_path):
    # A runtime hands a checkpoint's values to the initializers named after the state_dict: one out of it never comes.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    class Shifted(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)
            self.register_buffer("mean", torch.tensor([0.25, 0.5]).view(1, 2, 1, 1), persistent=False)

        def named_forward(self, x):
            yield "shifted", self.conv(x) - self.mean

    model = Shifted().eval()
    export_to_onnx(model, tmp_path, torch.randn(1, 1, 8, 8), ["shifted"])
    names = {tensor.name for tensor in onnx.load(str(tmp_path / "model.onnx")).graph.initializer}
    weights = {f"net.{key}" for key in model.state_dict()}
    assert weights <= names and "net.mean" not in names and "const.net.mean" in names


def test_the_weights_of_a_network_nested_in_another_are_named_after_their_parameter(tmp_path):
    # A KonfAI network's state_dict leaves out the networks nested in it, which a checkpoint holds beside it: their
    # weights are a checkpoint's all the same.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx
    from konfai.network.network import Network

    class Inner(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1, dim=2)
            self.add_module("Conv", torch.nn.Conv2d(1, 2, 3, padding=1))
            self.add_module("Norm", torch.nn.BatchNorm2d(2))

    class Outer(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1, dim=2)
            self.add_module("Seg", Inner())
            self.add_module("Refine", torch.nn.Conv2d(2, 2, 1))

    export_to_onnx(Outer().eval(), tmp_path, torch.zeros(1, 1, 8, 8), ["Refine"])
    names = {tensor.name for tensor in onnx.load(str(tmp_path / "model.onnx")).graph.initializer}
    assert {f"net.Seg.{key}" for key in ("Conv.weight", "Conv.bias", "Norm.weight", "Norm.running_mean")} <= names
    assert "net.Refine.weight" in names and not [name for name in names if name.startswith("const.net")]


@pytest.mark.parametrize("dropped", [0.0, 0.5])
def test_a_training_reads_every_module_of_the_model_from_a_graph_of_its_own(tmp_path, dropped):
    # The prediction's graph ends on its head: a loss on the Softmax past it needs the graph of a training, which drops
    # what the network drops there. A network alike in both states is one graph.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.network.network import NetState, Network

    class Net(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1, dim=2)
            self.add_module("Body", torch.nn.Sequential(torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4)))
            self.add_module("Drop", torch.nn.Dropout(dropped) if dropped else torch.nn.ReLU())
            self.add_module("Head", torch.nn.Conv2d(4, 3, 1))
            self.add_module("Softmax", torch.nn.Softmax(1))

    model = Net()
    _, manifest = export_to_onnx(model, tmp_path, torch.zeros(1, 1, 8, 8), ["Head"], trained=[])
    assert manifest["trained"] == (["model.train", "model.valid"] if dropped else ["model.train"])
    graphs = {name: onnx.load(str(tmp_path / f"{name}.onnx")).graph for name in ("model", *manifest["trained"])}
    assert [output.name for output in graphs["model"].output] == ["output"]
    drops = {name: [node.op_type for node in graph.node].count("Dropout") for name, graph in graphs.items()}
    assert drops == {"model": 0, "model.train": int(dropped > 0)} | ({"model.valid": 0} if dropped else {})
    path = tmp_path / f"{manifest['trained'][-1]}.onnx"
    session, x = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]), torch.randn(3, 1, 12, 6)
    assert not model.training and model._training is NetState.PREDICTION
    with torch.no_grad():
        want = dict(model.named_forward(x))
    assert [output.name for output in session.get_outputs()] == list(want) == ["Body", "Drop", "Head", "Softmax"]
    for value, module in zip(session.run(None, {"input": x.numpy()}), want.values(), strict=True):
        np.testing.assert_allclose(value, module.numpy(), atol=1e-5)


def test_a_network_that_does_not_export_as_it_trains_exports_for_prediction_as_before(tmp_path, caplog):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.network.network import NetState, Network

    class Branches(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2 if self.training and x.sum() > 0 else x + 1

    model = Network(in_channels=1, dim=2)
    model.add_module("Head", torch.nn.Conv2d(1, 3, 1))
    model.add_module("Branches", Branches())
    example, written = torch.zeros(1, 1, 8, 8), []
    for name, trained in (("before", None), ("after", [])):
        assert "fine-tune" not in caplog.text
        _, manifest = export_to_onnx(model, tmp_path / name, example, ["Branches"], trained=trained)
        assert "trained" not in manifest
        assert not model.training and model._training is NetState.PREDICTION
        written.append({path.name: path.read_bytes() for path in (tmp_path / name).iterdir()})
    assert written[0] == written[1] and set(written[0]) == {"model.onnx", "manifest.json"}
    (told,) = [record.getMessage() for record in caplog.records if "fine-tune" in record.getMessage()]
    assert "\n" not in told and len(told) > len(
        "KonfAI Edge will not fine-tune this model: its training graph does not export: "
    )


@pytest.mark.parametrize(("dtype", "constant"), [(torch.float64, np.float64(0.95)), (torch.float32, np.float32(0.95))])
def test_a_python_float_is_a_constant_of_the_graph_s_own_precision(tmp_path, dtype, constant):
    # The exporter's own scalar_tensor makes 0.95 a float32 constant cast to float64: 0.949999988.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx
    from onnx import numpy_helper

    class Scale(torch.nn.Module):
        def named_forward(self, x):
            yield "scaled", x * 0.95

    export_to_onnx(Scale(), tmp_path, torch.rand(1, 1, 8, 8, dtype=dtype), ["scaled"])
    graph = onnx.load(str(tmp_path / "model.onnx")).graph
    assert [node.op_type for node in graph.node] == ["Mul"]
    [initializer] = [numpy_helper.to_array(tensor) for tensor in graph.initializer]
    assert initializer.dtype == constant.dtype and initializer == constant


def test_a_free_axis_s_extent_the_model_reads_as_a_tensor_is_computed_by_the_graph(tmp_path):
    # torch.tensor([width - 1]) hands scalar_tensor a value of the graph where the width is free, no constant.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class PerColumn(torch.nn.Module):
        def named_forward(self, x):
            yield "scaled", x / torch.tensor([x.shape[-1] - 1])

    path, _ = export_to_onnx(PerColumn(), tmp_path, torch.rand(1, 1, 8, 8), ["scaled"], dynamic=True)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    out = session.run(None, {"input": np.ones((1, 1, 5, 11), np.float32)})[0]
    np.testing.assert_allclose(out, np.full((1, 1, 5, 11), 0.1), rtol=1e-6)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("axes", [1, 2, 3])
def test_a_reflected_border_is_read_by_index(tmp_path, axes, dynamic):
    # onnxruntime runs a Pad that reflects a volume on the CPU alone.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Reflected(torch.nn.Module):
        def named_forward(self, x):
            yield "padded", torch.nn.functional.pad(x, (2, 1, 0, 0, 0, 3)[: 2 * axes], mode="reflect")

    path, _ = export_to_onnx(Reflected(), tmp_path, torch.rand(1, 2, *(8, 9, 10)[:axes]), ["padded"], dynamic=dynamic)
    assert "Pad" not in {node.op_type for node in onnx.load(str(path)).graph.node}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for size in [(8, 9, 10), (7, 5, 12)][: 1 + dynamic]:
        x = torch.rand(1, 2, *size[:axes])
        [(_, wanted)] = Reflected().named_forward(x)
        np.testing.assert_array_equal(session.run(None, {"input": x.numpy()})[0], wanted)


def test_an_index_keeps_its_own_type(tmp_path):
    # The exporter's own index_select casts it to int64, which WebGPU has no type for.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Neighbours(torch.nn.Module):
        def named_forward(self, x):
            index = torch.arange(x.shape[3], dtype=torch.int32) - 1
            yield "read", x.index_select(3, index.clamp(min=0))

    path, _ = export_to_onnx(Neighbours(), tmp_path, torch.rand(1, 2, 8, 9), ["read"])
    graph = onnx.shape_inference.infer_shapes(onnx.load(str(path))).graph
    types = {value.name: value.type.tensor_type.elem_type for value in graph.value_info}
    assert {types[node.input[1]] for node in graph.node if node.op_type == "Gather"} == {onnx.TensorProto.INT32}
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.rand(1, 2, 8, 9)
    [(_, wanted)] = Neighbours().named_forward(x)
    np.testing.assert_array_equal(session.run(None, {"input": x.numpy()})[0], wanted)


@pytest.mark.parametrize("dynamic", [False, True])
def test_a_layer_past_reflected_borders_keeps_its_field(tmp_path, dynamic):
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx, receptive_fields

    class Twice(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, (3, 5), padding=(1, 2), padding_mode="reflect")

        def named_forward(self, x):
            yield "twice", self.conv(self.conv(x))

        def downsampling_factor(self):
            return [2, 2]

    path, _ = export_to_onnx(Twice().eval(), tmp_path, torch.rand(1, 1, 16, 16), ["twice"], dynamic=dynamic)
    assert receptive_fields(path, shape=[1, 1, 16, 16]) == {"output": [5, 9]}


def test_a_graph_states_the_opset_of_an_operator_eighteen_lacks(tmp_path):
    # DeformConv came with opset 19: a graph of it stating 18 is loaded by no runtime.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    ops = pytest.importorskip("torchvision").ops
    from konfai.export import export_to_onnx

    class Deformed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.shift = torch.nn.Conv2d(1, 18, 3, padding=1)
            self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

        def named_forward(self, x):
            yield "deformed", ops.deform_conv2d(x, self.shift(x), self.conv.weight, padding=1)

    model, x = Deformed().eval(), torch.rand(1, 1, 8, 8)
    path, manifest = export_to_onnx(model, tmp_path, x, ["deformed"])
    assert manifest["opset"] == 19
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (_, wanted), *_ = model.named_forward(x)
    np.testing.assert_allclose(session.run(None, {"input": x.numpy()})[0], wanted.detach(), atol=1e-5)


def test_the_manifest_says_whether_the_model_holds_parameters(tmp_path):
    # Its buffers (a kernel, a histogram's bins) are part of the graph: a model holding none but them takes no
    # checkpoint, and KonfAI Edge runs it as constructed.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    from konfai.export import MANIFEST_VERSION, export_to_onnx

    class Kernel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("kernel", torch.full((1, 1, 3, 3), 1 / 9))

        def named_forward(self, x):
            yield "head", torch.nn.functional.conv2d(x, self.kernel, padding=1)

    class Learnt(Kernel):
        def __init__(self) -> None:
            super().__init__()
            self.kernel = torch.nn.Parameter(self.kernel.clone())

    for model, held in ((Kernel(), False), (Learnt(), True)):
        _, manifest = export_to_onnx(model, tmp_path / str(held), torch.randn(1, 1, 8, 8), ["head"])
        assert manifest["parameters"] is held and manifest["konfai_edge_manifest"] == MANIFEST_VERSION == 8


class _Head(torch.nn.Module):
    """``forward`` as the one head of a routed graph."""

    def named_forward(self, *inputs):
        yield "head", self.forward(*inputs)


class _Conv(_Head):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv3d(1, 2, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class _Fixed(_Conv):  # reads an axis as a number, which fixes it
    def forward(self, x):
        return self.conv(x)[..., : int(x.shape[-2]) // 2, :]


def test_a_model_exported_whole_keeps_its_axes_free_and_one_that_fixes_them_is_refused(tmp_path):
    # One window per case: the manifest's patch is zeros and the graph runs at any shape; a forward that reads
    # its input's shape as a number answers for the example alone, which the export finds and refuses.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Floored(_Conv):  # pads up to a floor in a branch on the size: the export keeps the example's (SynthSeg v1)
        def forward(self, x):
            width = x.shape[-1]
            if width < 32:
                x = torch.nn.functional.pad(x, (0, 32 - width))
            return self.conv(x)

    class Decided(_Conv):  # a hard decision between two networks, as SynthSeg takes one
        def forward(self, x):
            return self.conv(self.conv(x)[:, :1].tanh() * (self.conv(x).argmax(1, keepdim=True) == 1))

    example = torch.randn(1, 1, 8, 10, 12)
    path, manifest = export_to_onnx(_Conv().eval(), tmp_path / "free", example, ["head"], dynamic=True)
    assert manifest["patch"]["size"] == [0, 0, 0] and manifest["free"] == [1, 1, 1]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert session.run(None, {"input": np.zeros((1, 1, 5, 7, 9), np.float32)})[0].shape == (1, 2, 5, 7, 9)
    with pytest.raises(PredictorError, match="answers for the sizes where"):
        export_to_onnx(_Fixed().eval(), tmp_path / "fixed", example, ["head"], dynamic=True)
    # Traced on 12 voxels along x, under its floor of 32, which torch takes past.
    with pytest.raises(PredictorError, match=r"answers for the sizes where 'input'\[4\] <= 31 alone"):
        export_to_onnx(Floored().eval(), tmp_path / "floored", example, ["head"], dynamic=True)
    # Checked on a smooth input, against the gap at the example's own shape: a hard decision is not a fixed shape.
    export_to_onnx(Decided().eval(), tmp_path / "decided", example, ["head"], dynamic=True)


def test_a_model_that_leaves_torch_is_refused_naming_its_line(tmp_path):
    # A step in NumPy (a wrapped tool's post-processing) is no graph: the refusal names the model's line, not torch's.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    ndimage = pytest.importorskip("scipy.ndimage")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class InNumpy(_Conv):  # SciPy's labelling, which torch cannot translate as it does NumPy's arithmetic
        def forward(self, x):
            return torch.from_numpy(ndimage.label(self.conv(x)[0, 0].numpy() > 0)[0]).float()[None, None]

    with pytest.raises(
        PredictorError, match=r"fails at .*test_onnx_export\.py:\d+ \(return torch\.from_numpy\(ndimage"
    ):
        export_to_onnx(InNumpy().eval(), tmp_path, torch.randn(1, 1, 8, 8, 8), ["head"])


def test_a_bias_of_zeros_stays_an_input_of_its_convolution(tmp_path, caplog):
    # A run hands the graph another checkpoint's weights: no node folds on the values the export held.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    model = _Conv().eval()
    with torch.no_grad():
        model.conv.bias.zero_()
    path, _ = export_to_onnx(model, tmp_path, torch.randn(1, 1, 8, 8, 8), ["head"])
    graph = onnx.load(str(path)).graph
    read = {name for node in graph.node for name in node.input}
    assert [weight.name for weight in graph.initializer if weight.name not in read] == []
    (convolution,) = (node for node in graph.node if node.op_type == "Conv")
    assert set(convolution.input[1:]) == {"net.conv.weight", "net.conv.bias"}
    assert "initializer" not in caplog.text  # nothing told of the weights held back from the optimizer


def test_a_prediction_graph_takes_any_batch(tmp_path):
    # A run batches any number of windows (batch_size, or as many as the device holds).
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    model = _Conv().eval()
    path, _ = export_to_onnx(model, tmp_path, torch.randn(1, 1, 8, 8, 8), ["head"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        x = torch.randn(batch, 1, 8, 8, 8)
        with torch.no_grad():
            np.testing.assert_allclose(session.run(None, {"input": x.numpy()})[0], model(x).numpy(), atol=1e-5)


def test_a_window_the_model_does_not_take_is_told_as_one(tmp_path):
    # A 2D module handed the volume's window, as a config that states neither the patch nor the dimension has it.
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Flat(_Head):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, 3)

        def forward(self, x):
            return self.conv(x)

    with pytest.raises(PredictorError, match=r"fails on a window of \[8, 8, 8\] pixels.*(?s:.*)Pass patch_size"):
        export_to_onnx(Flat(), tmp_path, torch.zeros(1, 1, 8, 8, 8), ["head"])


def test_a_forward_fixing_its_batch_is_refused_by_name(tmp_path):
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class OneWindow(_Head):
        def forward(self, x):
            return x.reshape(1, 1, 8, 8) * 2

    class Token(_Head):  # a token the author did not give each window of the batch
        def __init__(self) -> None:
            super().__init__()
            self.token = torch.nn.Parameter(torch.zeros(1, 1, 8))

        def forward(self, x):
            rows = torch.cat([self.token, x[:, 0]], 1)
            return rows[:, 1:].reshape(x.shape[0], 1, 8, 8)

    for model in (OneWindow(), Token()):
        with pytest.raises(PredictorError, match=r"fixes the batch it takes(?s:.*)Dataset\.batch_size to 1"):
            export_to_onnx(model, tmp_path, torch.randn(1, 1, 8, 8), ["head"])


def test_a_forward_branching_on_its_batch_is_refused(tmp_path):
    # Traced on a batch of two, the graph would answer a batch of one with the branch of two.
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Alone(_Head):
        def forward(self, x):
            return x * 3 if x.shape[0] == 1 else x * 2

    class Pairs(_Head):  # the branch of a batch of two, which a run of three windows would take
        def forward(self, x):
            return x * 2 if x.shape[0] <= 2 else x * 3

    class Centred(_Head):  # centred on the mean of the batch, not of each window
        def forward(self, x):
            return x - x.mean()

    for model in (Alone(), Centred()):
        with pytest.raises(PredictorError, match=r"otherwise alone than in a batch \(.*apart"):
            export_to_onnx(model, tmp_path, torch.randn(1, 1, 8, 8), ["head"])

    class Three(_Head):
        def forward(self, x):
            return x * 2 if x.shape[0] == 3 else x * 3

    class Scaled(_Head):  # by the greatest value of the batch, which windows of one greatest value do not tell
        def forward(self, x):
            return x / x.max()

    with pytest.raises(PredictorError, match="otherwise alone than in a batch"):
        export_to_onnx(Scaled(), tmp_path, torch.randn(1, 1, 8, 8), ["head"])
    for model in (Pairs(), Three()):
        with pytest.raises(PredictorError, match=r"where .*'input'\[0\](?s:.*)Dataset\.batch_size to 1"):
            export_to_onnx(model, tmp_path, torch.randn(1, 1, 8, 8), ["head"])

    class Layered(torch.nn.Module):  # a KonfAI network names the layer that mixes the batch
        def named_forward(self, x):
            yield "scale", x * 2
            yield "head", x * 2 - x.mean()

    with pytest.raises(PredictorError, match="from its layer 'head' on"):
        export_to_onnx(Layered(), tmp_path, torch.randn(1, 1, 8, 8), ["head"])


def test_a_forward_whose_answers_do_not_show_its_batch_takes_one_window_at_a_time(tmp_path, caplog):
    # A label map or a saturated head hides a layer that mixes the batch: nothing shows it, nothing rules it out.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    class Bone(_Head):  # no window of the check reaches the threshold
        def forward(self, x):
            return (x > 300).float()

    class Saturated(torch.nn.Module):
        def named_forward(self, x):
            normal = (x - x.mean()) / x.std()
            yield "normal", normal
            yield "head", torch.sigmoid(1000 * (normal - 5))

    class Background(torch.nn.Module):  # a label map of one class, whose layers answer each window apart
        def named_forward(self, x):
            yield "scale", x * 2
            yield "head", torch.cat([torch.full_like(x, 1e6), x], 1).argmax(1, keepdim=True)

    class Masked(torch.nn.Module):  # beside a head that mixes nothing, zeros on every window, then a layer mixing them
        def named_forward(self, x):
            bone = x * (x > 300)
            yield "head", x * 2
            yield "bone", bone
            yield "centred", bone - bone.mean()
            yield "place", (bone > bone.mean()).float()

    class Counted(torch.nn.Module):  # the statistics of the batch, a layer that keeps no axis for it
        def named_forward(self, x):
            stat = torch.stack([x.mean(), x.std()])[None]
            yield "scale", x * 2
            yield "stat", stat
            yield "head", ((x - stat[0, 0]) / stat[0, 1] > 5).float()

    class Lesion(torch.nn.Module):  # a mask that mixes the batch beside a head that does not
        def named_forward(self, x):
            normal = (x - x.mean()) / x.std()
            yield "head", x * 2
            yield "normal", normal
            yield "place", (normal > 5).float()

    class Encoder(torch.nn.Module):  # a head that hangs on no value beside one that does
        def named_forward(self, x):
            yield "head", x * 2
            yield "place", torch.arange(8.0).expand(x.shape[0], 1, 8, 8)

    class Level(torch.nn.Module):  # a level's own softmax, sure of the background, before the next level
        def __init__(self) -> None:
            super().__init__()
            self.head = torch.nn.Softmax(1)

        def named_forward(self, x):
            yield "scale", x * 2
            yield "head", self.head(torch.cat([x + 100, x], 1))
            yield "place", x * 3

    hiding = (Bone(), 1), (Saturated(), 1), (Masked(), 2), (Counted(), 1), (Lesion(), 2)
    for model, heads in (*hiding, (Background(), 1), (Encoder(), 2), (Level(), 2)):
        alike = (model, heads) in hiding
        caplog.clear()
        with caplog.at_level("WARNING", "konfai.export"):
            path, _ = export_to_onnx(model, tmp_path, torch.randn(2, 1, 8, 8), ["head", "place"][:heads])
        batch = onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[0]
        assert (batch.dim_value == 1) is alike and ("takes one window at a time" in caplog.text) is alike


@pytest.mark.parametrize("greatest", [3, 8])
def test_a_forward_that_ranks_each_window_keeps_its_batch(tmp_path, greatest):
    # torch and ONNX Runtime order equal values each their way: the check hands a topk none.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    class Peaks(_Head):  # the greatest pixels of each window, marked
        def forward(self, x):
            flat = x.flatten(1)
            return torch.zeros_like(flat).scatter(1, flat.topk(greatest).indices, 1.0).view_as(x)

    path, _ = export_to_onnx(Peaks(), tmp_path, torch.empty(1, 1, 16, 16), ["head"])
    assert onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[0].dim_param


def test_a_window_read_with_no_patch_keeps_its_sizes_free(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    path, _ = export_to_onnx(_Conv(), tmp_path, torch.empty(1, 1, 8, 8, 8), ["head"], padded=False)
    assert all(axis.dim_param for axis in onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[2:])


def test_a_graph_gives_up_its_batch_before_an_axis_of_its_window(tmp_path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai import export
    from konfai.utils.errors import PredictorError

    write = export._write_onnx

    def either(*args, **kwargs):  # a forward torch traces with its batch free, or its window, never both
        if kwargs["batch"] and kwargs["dynamic"]:
            raise PredictorError("both")
        return write(*args, **kwargs)

    monkeypatch.setattr(export, "_write_onnx", either)
    path, _ = export.export_to_onnx(_Conv(), tmp_path, torch.empty(1, 1, 8, 8, 8), ["head"], batch=False)
    batch, _, *window = onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim
    assert batch.dim_value == 1 and all(axis.dim_param for axis in window)


@pytest.mark.parametrize("mixes", [True, False])
def test_a_run_of_one_window_at_a_time_fixes_only_a_batch_its_forward_mixes(tmp_path, monkeypatch, mixes):
    # batch_size 1: KonfAI hands the forward one window, whose statistics over its whole input are the window's; the
    # graph keeps the batch at 1. A run batching windows would mix them: refused. A forward answering each window apart
    # keeps its batch free, whatever the config's batch.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.export import export_prediction
    from konfai.utils.errors import PredictorError

    class Whole(torch.nn.Module):  # a statistic of the whole input, a window or a batch of them
        def forward(self, x):
            return x - x.mean() if mixes else 2 * x

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    volume = np.random.default_rng(0).normal(size=(2, 8, 8)).astype(np.float32)
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / "Raw" / "P000" / "CT.mha"))
    model = Whole()
    output = {"dataset_filename": "./Unused:mha", "group": "PRED", "same_as_group": "CT:CT", "reduction": "Mean"}
    with api._registered_live_model(model) as token:
        live = {"token": token, "in_channels": 1, "dim": 2, "outputs_criterions": None, "ModelPatch": None}

        def export(batch_size):
            config = {
                "Predictor": {
                    "Model": {"classpath": "konfai.api:live_model", "live_model": live},
                    "Dataset": {
                        "groups_src": api._group_tree("CT", None, None),
                        "Patch": api._patch_tree([1, 8, 8], None, 0),
                        "dataset_filenames": ["./Raw:mha"],
                        "batch_size": batch_size,
                    },
                    "outputs_dataset": {"Model": {"OutputDataset": output}},
                    "train_name": "WHOLE",
                }
            }
            (tmp_path / "Prediction.yml").write_text(yaml.safe_dump(config))
            return export_prediction("Prediction.yml", tmp_path / f"out{batch_size}")

        path, _ = export(1)
        (handed,) = onnx.load(str(path)).graph.input
        size = handed.type.tensor_type.shape.dim[0]
        if mixes:
            assert size.dim_value == 1
            with pytest.raises(PredictorError, match="otherwise alone than in a batch"):
                export(0)
        else:
            assert size.dim_param
            assert path.read_bytes() == export(0)[0].read_bytes()


class _Down(_Head):  # an encoder-decoder whose skip connection holds where each axis divides by 2
    def __init__(self) -> None:
        super().__init__()
        self.down = torch.nn.Conv3d(1, 2, 3, stride=2, padding=1)
        self.up = torch.nn.ConvTranspose3d(2, 1, 2, stride=2)

    def forward(self, x):
        return torch.cat([x, self.up(self.down(x))], 1)

    def downsampling_factor(self):
        return [2, 2, 2]


class _CroppedBack(_Head):  # padded to a multiple of 32 and to 64 at least, then cropped back
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

    def forward(self, x):
        wanted = [(max(n, 64) + 31) // 32 * 32 for n in x.shape[2:]]
        top, left = ((w - n) // 2 for w, n in zip(wanted, x.shape[2:], strict=True))
        pad = (left, wanted[1] - x.shape[3] - left, top, wanted[0] - x.shape[2] - top)
        return self.conv(torch.nn.functional.pad(x, pad))[:, :, top : top + x.shape[2], left : left + x.shape[3]]


def test_an_output_of_the_input_s_extent_takes_its_names(tmp_path):
    # A runtime that reads another name copies the output to the extent it expects.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    path, _ = export_to_onnx(_CroppedBack().eval(), tmp_path, torch.randn(1, 1, 70, 50), ["head"], dynamic=True)
    graph = onnx.load(path).graph
    given, answer = ([d.dim_param for d in v.type.tensor_type.shape.dim[2:]] for v in (graph.input[0], graph.output[0]))
    assert all(given) and answer == given


class _Capped(_Conv):  # no more than 512 of an axis, which no size tried reaches
    def forward(self, x):
        return self.conv(x[..., :512, :])


def test_an_output_capped_by_the_forward_keeps_its_name(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    path, _ = export_to_onnx(_Capped().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
    assert "512" in onnx.load(path).graph.output[0].type.tensor_type.shape.dim[3].dim_param


class _OnTheSecond(_Head):  # an answer of the second input's extent
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 2, 3, padding=1)

    def forward(self, x, y):
        return self.conv(y) + self.conv(x).mean((2, 3), keepdim=True)


@pytest.mark.parametrize("second", [(18, 22), (12, 14)])
def test_an_output_of_the_second_input_s_extent_keeps_its_names(tmp_path, second):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    given = torch.randn(1, 1, 12, 14), torch.randn(1, 1, *second)
    path, _ = export_to_onnx(
        _OnTheSecond().eval(), tmp_path, given, ["head"], dynamic=True, input_group=["Fixed", "Moving"]
    )
    graph = onnx.load(path).graph
    first, other, answer = (
        [d.dim_param for d in v.type.tensor_type.shape.dim[2:]] for v in (*graph.input, graph.output[0])
    )
    assert all(first) and answer == other != first


def test_a_window_is_left_free_in_the_multiples_its_network_takes(tmp_path):
    # The graph runs at any window whose axes are multiples of the network's downsampling factor, which the returned
    # manifest states beside the window it was traced on; one that fixes an axis keeps the window's size.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    example, model = torch.randn(1, 1, 8, 8, 8), _Down().eval()
    path, manifest = export_to_onnx(model, tmp_path / "free", example, ["head"])
    assert manifest["patch"]["size"] == [8, 8, 8] and manifest["free"] == [2, 2, 2]
    # by the input's axis, not by a symbol of the trace
    needed = " and ".join(manifest["conditions"]["needed"])
    assert "Eq(Mod('input'[2], 2), 0)" in needed and not re.search(r"\bs\d+", needed)
    assert "free" not in json.loads((tmp_path / "free" / "manifest.json").read_text())
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 1, 6, 10, 12)
    with torch.no_grad():
        np.testing.assert_allclose(session.run(None, {"input": x.numpy()})[0], model(x).numpy(), atol=1e-5)
    _, fixed = export_to_onnx(_Fixed().eval(), tmp_path / "fixed", example, ["head"])
    assert "free" not in fixed and fixed["patch"]["size"] == [8, 8, 8]


class _TwoHeads(torch.nn.Module):  # two heads of the window's extent, and one of half of it
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Conv3d(1, 2, 3, padding=1)
        self.b = torch.nn.Conv3d(1, 3, 1)

    def named_forward(self, x):
        yield "a", self.a(x)
        yield "b", self.b(x).tanh()
        yield "low", torch.nn.functional.avg_pool3d(x, 2)


def test_several_heads_export_as_one_graph_that_gives_each(tmp_path):
    # One forward gives every head, each an output of its own, as konfai's prediction takes each of its outputs from one
    # forward; a head off the window's extent is assembled on no window and is refused by name.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    model, example = _TwoHeads().eval(), torch.randn(1, 1, 8, 8, 8)
    path, manifest = export_to_onnx(model, tmp_path / "two", example, ["a", "b"])
    assert [(o["name"], o["module"], o["channels"]) for o in manifest["outputs"]] == [
        ("output_0", "a", 2),
        ("output_1", "b", 3),
    ]
    assert manifest["output"]["channels"] == 2 and manifest["output_module"] == ["a", "b"]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 1, 6, 10, 12)  # another window: each head as torch gives it
    got = session.run(None, {"input": x.numpy()})
    with torch.no_grad():
        want = dict(model.named_forward(x))
    for value, head in zip(got, ["a", "b"], strict=True):
        np.testing.assert_allclose(value, want[head].numpy(), atol=1e-5)
    with pytest.raises(PredictorError, match="extent"):
        export_to_onnx(model, tmp_path / "low", example, ["a", "low"])


class _Pyramid(torch.nn.Module):  # a layer at each of two scales, and one past them
    def __init__(self) -> None:
        super().__init__()
        self.stem = torch.nn.Conv3d(1, 2, 3, padding=1)
        self.down = torch.nn.Conv3d(2, 3, 3, stride=2, padding=1)

    def named_forward(self, x):
        x = self.stem(x)
        yield "stem", x
        x = self.down(x)
        yield "down", x
        yield "tail", torch.sigmoid(x)

    def downsampling_factor(self):
        return [2, 2, 2]


def test_a_graph_of_the_whole_case_names_the_multiples_a_run_pads_it_to(tmp_path):
    # A free patch axis is padded to the network's multiple before it is run, which its graph alone tells a runtime
    # without Python: a skip connection of a network dividing by 4 fails on 43 pixels.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Quarter(_Down):
        def __init__(self) -> None:
            super().__init__()
            self.down = torch.nn.Conv3d(1, 2, 4, stride=4)
            self.up = torch.nn.ConvTranspose3d(2, 1, 4, stride=4)

        def downsampling_factor(self):
            return [4, 4, 4]

    def axes(path):
        shape = onnx.load(path).graph.input[0].type.tensor_type.shape
        return [dim.dim_param for dim in shape.dim[2:]]

    model, example = Quarter().eval(), torch.randn(1, 1, 16, 16, 16)
    path, manifest = export_to_onnx(model, tmp_path / "quarter", example, ["head"], dynamic=True)
    assert axes(path) == ["4*window2", "4*window3", "4*window4"]
    assert manifest["patch"]["size"] == [0, 0, 0] and manifest["free"] == [4, 4, 4]
    case = torch.nn.functional.pad(torch.randn(1, 1, 21, 34, 43), (0, 1, 0, 2, 0, 3))
    (y,) = ort.InferenceSession(str(path)).run(None, {"input": case.numpy()})
    assert torch.allclose(torch.from_numpy(y), model(case), atol=1e-5)

    class Above(Quarter):  # its trace differs from it past the example alone, where a whole case is run
        def forward(self, x):
            past = not torch.compiler.is_compiling() and x.shape[2] > 16
            return super().forward(x) + past

    with pytest.raises(PredictorError, match="answers otherwise than torch"):
        export_to_onnx(Above().eval(), tmp_path / "above", example, ["head"], dynamic=True)

    class Flat(_Head):  # an input of no spatial axis has none to name
        def forward(self, x):
            return x * 2

    _, manifest = export_to_onnx(Flat(), tmp_path / "flat", torch.randn(1, 4), ["head"], dynamic=True)
    assert manifest["free"] == []

    # A network of any size is exported as it was, its axes named by torch.
    path, _ = export_to_onnx(_Conv().eval(), tmp_path / "any", example, ["head"], dynamic=True)
    assert all(name and "window" not in name for name in axes(path))


def test_a_whole_case_graph_of_several_inputs_names_the_multiples_of_each(tmp_path, caplog):
    # Torch takes an input that is pooled at a size of its own: the graph leaves each its own, a multiple too. One of
    # half the size is a multiple of less, which no name says: exported all the same, and a warning says why.
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    class Conditioned(_Head):
        def __init__(self, of) -> None:
            super().__init__()
            self.down = torch.nn.Conv2d(1, 2, 4, stride=4)
            self.up = torch.nn.ConvTranspose2d(2, 1, 4, stride=4)
            self.of = of

        def forward(self, x, y):
            return (x + self.up(self.down(x))) * self.of(y)

        def downsampling_factor(self):
            return [4, 4]

    def export(name, of, side):
        model, examples = Conditioned(of).eval(), (torch.randn(1, 1, 16, 16), torch.randn(1, 1, side, side))
        path, manifest = export_to_onnx(
            model, tmp_path / name, examples, ["head"], input_group=["A", "B"], dynamic=True
        )
        names = [[dim.dim_param for dim in x.type.tensor_type.shape.dim[2:]] for x in onnx.load(path).graph.input]
        return model, path, manifest, names

    model, path, manifest, names = export("pooled", lambda y: y.mean((2, 3), keepdim=True), 16)
    assert names == [["4*window2", "4*window3"], ["4*window2_1", "4*window3_1"]]
    # what the graph holds to alone: it answers one multiple of four too
    assert not [condition for condition in manifest["conditions"]["needed"] if ">" in condition or "<" in condition]
    x, y = torch.randn(3, 1, 4, 24), torch.randn(3, 1, 12, 4)
    (got,) = ort.InferenceSession(str(path)).run(None, {"input": x.numpy(), "input_1": y.numpy()})
    assert torch.allclose(torch.from_numpy(got), model(x, y), atol=1e-5)
    assert "does not name the multiples" not in caplog.text

    model, path, manifest, names = export("half", lambda y: y.repeat_interleave(2, 2).repeat_interleave(2, 3), 8)
    assert "does not name the multiples [4, 4] a run pads to" in caplog.text
    assert manifest["free"] == [4, 4] and all(name and "window" not in name for given in names for name in given)
    x, y = torch.randn(3, 1, 8, 24), torch.randn(3, 1, 4, 12)
    (got,) = ort.InferenceSession(str(path)).run(None, {"input": x.numpy(), "input_1": y.numpy()})
    assert torch.allclose(torch.from_numpy(got), model(x, y), atol=1e-5)


def test_two_heads_of_one_tensor_are_two_outputs_the_manifest_names(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    class Twice(torch.nn.Module):
        def named_forward(self, x):
            yield "one", (y := x * 2)
            yield "two", y

    path, manifest = export_to_onnx(Twice(), tmp_path, torch.zeros(1, 1, 8, 8), ["one", "two"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [given.name for given in session.get_outputs()] == [head["name"] for head in manifest["outputs"]]
    for got in session.run(None, {"input": np.ones((1, 1, 8, 8), np.float32)}):
        np.testing.assert_array_equal(got, np.full((1, 1, 8, 8), 2.0))


def test_a_model_that_hands_its_input_back_exports_as_a_graph_of_that_input(tmp_path):
    # An app whose work is its transforms': torch names the input after the head it is.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Handed(_Head):
        def forward(self, x):
            return x

    path, _ = export_to_onnx(Handed(), tmp_path, torch.zeros(1, 1, 16, 16), dynamic=True)
    graph = onnx.load(str(path)).graph
    assert [end.name for end in [*graph.input, *graph.output]] == ["input", "output"]


def test_layers_export_as_one_graph_named_by_them(tmp_path):
    # Every output of the network from one forward, each named by its layer, on a free window of its multiples.
    pytest.importorskip("onnxscript")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_layers

    model, path = _Pyramid().eval(), tmp_path / "layers.onnx"
    assert export_layers(model, path, torch.randn(1, 1, 8, 8, 8)) == [2, 2, 2]
    graph = onnx.load(str(path)).graph
    assert [i.name for i in graph.input] == ["x"]
    assert [o.name for o in graph.output] == ["stem", "down", "tail"]
    x = torch.randn(1, 1, 6, 10, 12)  # another size, in the network's multiples
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})
    with torch.no_grad():
        want = dict(model.named_forward(x))
    for value, layer in zip(got, ["stem", "down", "tail"], strict=True):
        np.testing.assert_allclose(value, want[layer].numpy(), atol=1e-5)


class _Planes(torch.nn.Module):  # a 2-D network reading a slice and its neighbours as channels
    def __init__(self, slices: int) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(slices, 4, 3, padding=1)
        self.down = torch.nn.Conv2d(4, 2, 3, stride=2, padding=1)

    def named_forward(self, x):
        x = self.conv(x)
        yield "conv", x
        yield "down", self.down(x)

    def downsampling_factor(self):
        return [2, 2]


@pytest.mark.parametrize("extend", [0, 2])
def test_a_network_of_neighbouring_slices_runs_on_every_slice_of_a_volume_as_konfai_reads_them(tmp_path, extend):
    # A patch of one slice, with extend_slice neighbours (2.5D) or none: the graph takes the volume and gives each
    # layer at every slice, from the stack KonfAI's patch reads there, reflected past the first and the last slice.
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.data.patching import DatasetPatch
    from konfai.export import export_layers, receptive_fields

    model, path = _Planes(extend + 1).eval(), tmp_path / "planes.onnx"
    assert export_layers(model, path, torch.randn(1, 1, 6, 8, 8), extend_slice=extend) == [1, 2, 2]
    # its slices are cut at ends computed from x's shape: evaluated on x of that shape
    assert receptive_fields(path, shape=[1, 1, 6, 8, 8]) == {"conv": [extend + 1, 3, 3], "down": [extend + 1, 5, 5]}
    x = torch.randn(1, 1, 5, 8, 12)  # another size
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"x": x.numpy()})
    patch = DatasetPatch([1, 8, 12], extend_slice=extend)
    patch.load([5, 8, 12])
    for index in range(patch.get_size()):
        depth = patch.get_patch_slices()[index][0].start
        with torch.no_grad():
            want = dict(model.named_forward(patch.get_data(x[0], index, 0, True)[None]))
        for value, layer in zip(got, ["conv", "down"], strict=True):
            np.testing.assert_allclose(value[0, :, depth], want[layer][0].numpy(), atol=1e-5)


class _Cascade(torch.nn.Module):  # features computed from its own labels
    def __init__(self) -> None:
        super().__init__()
        self.stem, self.seg = torch.nn.Conv3d(1, 8, 3, padding=1), torch.nn.Conv3d(8, 3, 1)
        self.refine = torch.nn.Conv3d(9, 8, 3, padding=1)

    def named_forward(self, x):
        features = self.stem(x)
        yield "stem", features
        logits = self.seg(features)
        yield "seg", logits
        labels = logits.argmax(1, keepdim=True)
        yield "labels", labels
        yield "refine", self.refine(torch.cat([features, labels.float()], 1))

    def downsampling_factor(self):
        return [1, 1, 1]


def test_features_computed_from_labels_are_held_to_torch_as_features(tmp_path):
    # The labels are held by the share of voxels they differ at; the features a network computes from them by their
    # distance, which a share would refuse for float32's rounding alone.
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_layers

    torch.manual_seed(0)
    assert export_layers(_Cascade().eval(), tmp_path / "cascade.onnx", torch.randn(1, 1, 16, 16, 16)) == [1, 1, 1]


class _Reads(torch.nn.Module):  # a layer reading around it in every way: strides, pools, resamplings, crops, dilations
    def __init__(self) -> None:
        super().__init__()
        self.stem, self.down = torch.nn.Conv2d(1, 3, 3, padding=1), torch.nn.Conv2d(3, 3, 3, stride=(2, 1), padding=1)
        self.up = torch.nn.ConvTranspose2d(3, 3, (3, 2), stride=2, padding=(1, 0), output_padding=(1, 0))
        self.mix = torch.nn.Conv2d(6, 2, (5, 3), padding=(2, 1))
        self.wide = torch.nn.Conv2d(3, 2, 3, padding=2, dilation=2)

    def forward(self, x):
        stem = torch.nn.functional.leaky_relu(self.stem(x), 0.1)
        down = torch.nn.functional.leaky_relu(self.down(stem), 0.1)
        pool = torch.nn.functional.avg_pool2d(down, 2)
        up = torch.nn.functional.leaky_relu(self.up(pool), 0.1)
        nearest = torch.nn.functional.interpolate(up, scale_factor=(2, 1), mode="nearest")
        linear = torch.nn.functional.interpolate(pool, scale_factor=(2, 2), mode="bilinear")
        half = torch.nn.functional.interpolate(stem, scale_factor=(0.5, 0.5), mode="bilinear")
        shifted = (
            torch.nn.functional.pad(down, (-1, 1, 1, -1)).index_select(1, torch.tensor([0, 2])).mean(1, keepdim=True)
        )
        mix, wide = self.mix(torch.cat([nearest, stem], 1)), self.wide(up + down)
        return down, pool, up, nearest, linear, mix, wide, half, shifted, stem[:, :, 1::2]


def test_a_layer_s_receptive_field_is_where_its_gradient_reaches(tmp_path):
    # Each output's field from the graph, against the inputs its values have a gradient on: in float64, on random
    # weights and no flat activation, at every phase of the upsamplings.
    pytest.importorskip("onnxscript")
    from konfai.export import receptive_fields

    torch.manual_seed(0)
    model, x, path = _Reads().eval(), torch.randn(1, 1, 64, 48), tmp_path / "reads.onnx"
    names = ["down", "pool", "up", "nearest", "linear", "mix", "wide", "half", "shifted", "strided"]
    torch.onnx.export(model, (x,), path, dynamo=True, input_names=["x"], output_names=names)
    fields = receptive_fields(path)
    x = x.double().requires_grad_()
    for name, out in zip(names, model.double()(x), strict=True):
        reach = [0.0, 0.0]
        for o in itertools.product(*(range(side // 2 - 4, side // 2 + 4) for side in out.shape[2:])):
            (grad,) = torch.autograd.grad(out[0, :, o[0], o[1]].sum(), x, retain_graph=True)
            for axis in range(2):
                read = (grad[0, 0] != 0).any(1 - axis).nonzero().flatten().tolist()
                place = o[axis] * x.shape[2 + axis] / out.shape[2 + axis]
                assert 0 < read[0] and read[-1] < x.shape[2 + axis] - 1  # the field in the input whole
                reach[axis] = max(reach[axis], place - read[0], read[-1] - place)
        assert fields[name] == [2 * math.ceil(r) + 1 for r in reach], name


class _Norms(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv, self.norm = torch.nn.Conv3d(1, 2, 3, padding=1), torch.nn.InstanceNorm3d(2, affine=True)

    def forward(self, x):
        normed = self.norm(self.conv(x))
        return normed, normed - normed.mean((2, 3, 4), keepdim=True)


def test_an_instance_normalization_is_pointwise_and_a_mean_over_the_volume_reads_all_of_it(tmp_path):
    # The consumer hands an instance normalization the whole case's statistics (the graph's norms).
    pytest.importorskip("onnxscript")
    from konfai.export import receptive_fields

    path = tmp_path / "norms.onnx"
    torch.onnx.export(
        _Norms().eval(), (torch.randn(1, 1, 8, 8, 8),), path, dynamo=True, input_names=["x"], output_names=["n", "c"]
    )
    assert receptive_fields(path) == {"n": [3, 3, 3], "c": None}


def test_a_crop_computed_from_the_input_s_shape_is_followed_on_an_input_of_that_shape():
    # An older exporter's graph: x padded by 4 before, convolved, then cropped by the length the two add, computed
    # from their shapes; taken from 0 the crop would read 4 voxels further back.
    pytest.importorskip("onnxruntime")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    constants = {"pads": [0, 0, 4, 0, 0, 0], "end": [2**62], "axis": [2]}
    graph = helper.make_graph(
        [
            helper.make_node("Pad", ["x", "pads"], ["padded"]),
            helper.make_node("Conv", ["padded", "w"], ["conv"]),
            helper.make_node("Shape", ["conv"], ["long"], start=2),
            helper.make_node("Shape", ["x"], ["short"], start=2),
            helper.make_node("Sub", ["long", "short"], ["start"]),
            helper.make_node("Slice", ["conv", "start", "end", "axis"], ["y"]),
        ],
        "crop",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "n"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.array(v, np.int64), k) for k, v in constants.items()]
        + [numpy_helper.from_array(np.ones((1, 1, 3), np.float32), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    assert receptive_fields(model) == {"y": None}
    assert receptive_fields(model, shape=[1, 1, 10]) == {"y": [5]}


def test_a_broadcast_shape_inference_cannot_size_is_measured_on_an_input_of_that_shape():
    # The halves of a map added: shape inference does not follow the Div that splits it, so the extents the broadcast
    # is checked on come from a run on x of that shape, and without one the field is None.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    constants = {"zero": [0], "two": [2], "axis": [2], "end": [2**62]}
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["conv"], pads=[1, 1]),
            helper.make_node("Shape", ["x"], ["n"], start=2),
            helper.make_node("Div", ["n", "two"], ["half"]),
            helper.make_node("Slice", ["conv", "zero", "half", "axis"], ["first"]),
            helper.make_node("Slice", ["conv", "half", "end", "axis"], ["second"]),
            helper.make_node("Add", ["first", "second"], ["y"]),
        ],
        "halves",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "n"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.array(v, np.int64), k) for k, v in constants.items()]
        + [numpy_helper.from_array(np.ones((1, 1, 3), np.float32), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    assert receptive_fields(model) == {"y": None}
    assert receptive_fields(model, shape=[1, 1, 20]) == {"y": [23]}  # o reads conv at o and o + 10


@pytest.mark.parametrize(
    "nodes, opset",
    [
        ([("Slice", ["x", "five", "six", "two"], ["one"]), ("Add", ["x", "one"], ["y"])], 18),  # one voxel broadcast
        ([("Slice", ["x", "five", "six", "two"], ["one"]), ("Expand", ["one", "extents"], ["y"])], 18),
        ([("If", ["yes"], ["mean"]), ("Add", ["x", "mean"], ["y"])], 18),  # its branches read x
        # an outer product: two axes read along one of x's
        ([("Unsqueeze", ["x", "three"], ["a"]), ("Unsqueeze", ["x", "two"], ["b"]), ("Mul", ["a", "b"], ["y"])], 18),
        ([("Softmax", ["x"], ["y"])], 11),  # over every axis from 1 on
        ([("Pad", ["x", "pads"], ["y"])], 19),  # wrap: a block's border reads the block's other end, not the case's
        ([("Resize", ["x", "", "scales"], ["y"])], 18),  # 0.50001: output 10 reads 19, not 20
        ([("Identity", ["start"], ["offset"]), ("Slice", ["x", "offset", "six", "two"], ["y"])], 18),  # by an input
        # a start that counts x's values: their number, not x's extent
        ([("NonZero", ["x"], ["nz"]), ("Shape", ["nz"], ["many"]), ("Slice", ["x", "many", "six", "two"], ["y"])], 18),
        # sized by another input: an Expand of one voxel to x's extent, a slice of x ending at its first voxel
        (
            [
                ("Slice", ["x", "five", "six", "two"], ["one"]),
                ("Add", ["start", "single"], ["size"]),
                ("Expand", ["one", "size"], ["y"]),
            ],
            18,
        ),
        (
            [
                ("Add", ["start", "twenty"], ["end"]),
                ("Slice", ["x", "zero", "end", "two"], ["head"]),
                ("Add", ["head", "x"], ["y"]),
            ],
            18,
        ),
        # one voxel added to a tensor another input sizes: 1 on a zero run, any extent on a case
        (
            [
                ("Slice", ["x", "five", "six", "two"], ["one"]),
                ("Add", ["start", "single"], ["size"]),
                ("Expand", ["unit", "size"], ["many"]),
                ("Add", ["one", "many"], ["y"]),
            ],
            18,
        ),
        # added to a tensor of a rank inference cannot give: x's axis is the sum's fourth, which the mean reads whole
        (
            [
                ("Expand", ["unit", "extents"], ["ones"]),
                ("Unsqueeze", ["ones", "start"], ["planes"]),
                ("Add", ["x", "planes"], ["sum"]),
                ("ReduceMean", ["sum", "three"], ["y"]),
            ],
            18,
        ),
        # one voxel of x, at a place inference does not follow, scattered into data another input sizes
        (
            [
                ("Shape", ["x"], ["sizes"]),
                ("Div", ["sizes", "twenty"], ["place"]),
                ("Add", ["place", "single"], ["past"]),
                ("Slice", ["x", "place", "past", "both"], ["voxel"]),
                ("Cast", ["voxel"], ["first"]),
                ("Add", ["start", "twenty"], ["extent"]),
                ("Concat", ["single", "single", "extent"], ["extents_of_data"]),
                ("Expand", ["unit", "extents_of_data"], ["data"]),
                ("ScatterElements", ["data", "first", "voxel"], ["scattered"]),
                ("Add", ["scattered", "x"], ["y"]),
            ],
            18,
        ),
        ([("Gather", ["x", "flipped"], ["y"])], 18),
        # in training, the batch's own statistics
        ([("BatchNormalization", ["x", "unit", "unit", "unit", "unit"], ["y"])], 18),
    ],
)
def test_a_value_reading_x_at_any_distance_has_no_field(nodes, opset):
    pytest.importorskip("onnx")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    constants = {"two": [2], "three": [3], "five": [5], "six": [6], "extents": [1, 1, 20], "pads": [0, 0, 1, 0, 0, 1]}
    constants |= {"zero": [0], "single": [1], "twenty": [20], "both": [1, 2], "flipped": [*range(19, -1, -1)]}
    mean = helper.make_tensor_value_info("mean", TensorProto.FLOAT, None)
    branch = helper.make_graph([helper.make_node("ReduceMean", ["x", "two"], ["mean"])], "branch", [], [mean])
    attributes = {
        "BatchNormalization": {"training_mode": 1},
        "Cast": {"to": TensorProto.INT64},
        "Concat": {"axis": 0},
        "Gather": {"axis": 2},
        "ScatterElements": {"axis": 1},
        "If": {"then_branch": branch, "else_branch": branch},
        "Shape": {"start": 1},
        "Pad": {"mode": "wrap"},
        "Resize": {"mode": "nearest", "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor"},
        "Softmax": {"axis": 1},
    }
    graph = helper.make_graph(
        [helper.make_node(op, ins, outs, **attributes.get(op, {})) for op, ins, outs in nodes],
        "reads",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "n"]),
            helper.make_tensor_value_info("start", TensorProto.INT64, [1]),
        ],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.array(v, np.int64), k) for k, v in constants.items()]
        + [numpy_helper.from_array(np.array(True), "yes")]
        + [numpy_helper.from_array(np.array([1, 1, 0.50001], np.float32), "scales")]
        + [numpy_helper.from_array(np.ones(1, np.float32), "unit")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    assert receptive_fields(model, shape=[1, 1, 20]) == receptive_fields(model) == {"y": None}


@pytest.mark.parametrize("op", ["BatchNormalization", "InstanceNormalization"])
def test_a_normalization_scaled_by_x_reads_the_scale_at_every_voxel_of_its_channel(op):
    # Its scale per channel, x's first three voxels of channel 0: channel k is scaled by voxel k wherever it is.
    pytest.importorskip("onnx")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    constants = {"first": 0, "zero": [0], "three": [3]}
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["x", "first"], ["plane"], axis=1),
            helper.make_node("Squeeze", ["plane", "zero"], ["row"]),
            helper.make_node("Slice", ["row", "zero", "three"], ["scale"]),
            helper.make_node(
                op, ["x", "scale", "zeros", "zeros", "ones"][: 5 if op == "BatchNormalization" else 3], ["y"]
            ),
        ],
        "scaled",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, "n"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.array(v, np.int64), k) for k, v in constants.items()]
        + [numpy_helper.from_array(np.full(3, v, np.float32), k) for k, v in {"zeros": 0, "ones": 1}.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    assert receptive_fields(model) == receptive_fields(model, shape=[1, 3, 20]) == {"y": None}


def test_a_graph_onnxruntime_cannot_run_keeps_the_fields_it_does_not_need_to_run_for():
    # An operator onnxruntime lacks, added to x: the run that measures that broadcast fails, so it stays open (None),
    # and the convolution beside it keeps its field.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1]),
            helper.make_node("Op", ["x"], ["foreign"], domain="com.example"),
            helper.make_node("Add", ["foreign", "x"], ["z"]),
        ],
        "foreign",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "n"])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in ("y", "z")],
        [numpy_helper.from_array(np.ones((1, 1, 3), np.float32), "w")],
    )
    opsets = [helper.make_opsetid("", 18), helper.make_opsetid("com.example", 1)]
    model = helper.make_model(graph, opset_imports=opsets)
    assert receptive_fields(model, shape=[1, 1, 20]) == {"y": [3], "z": None}


def test_a_mean_over_the_case_the_consumer_hands_the_graph_reads_nothing_of_x():
    # MIND's bound: a local variance clamped by its mean over the case, which a run in blocks measures first.
    pytest.importorskip("onnx")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["x", "w"], ["local"], pads=[1, 1]),
            helper.make_node("ReduceMean", ["local"], ["mean"], keepdims=0),
            helper.make_node("Div", ["local", "mean"], ["y"]),
        ],
        "bound",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 20])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.ones((1, 1, 3), np.float32), "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    assert receptive_fields(model) == {"y": None}
    assert receptive_fields(model, handed=["mean"]) == {"y": [3]}


def test_a_graph_refused_leaves_the_one_it_would_replace(tmp_path):
    # A graph that fails its check is never written over the bundle's: the manifest beside it still names a graph
    # that passed.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")  # the check of the free axes runs the graph
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    example = torch.randn(1, 1, 8, 10, 12)
    path, _ = export_to_onnx(_Conv().eval(), tmp_path, example, ["head"], dynamic=True)
    kept = path.read_bytes()
    with pytest.raises(PredictorError, match="answers for the sizes where"):
        export_to_onnx(_Fixed().eval(), tmp_path, example, ["head"], dynamic=True)
    assert path.read_bytes() == kept and sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json", "model.onnx"]


def test_an_export_prints_nothing_a_code_page_cannot_hold(tmp_path, monkeypatch):
    # torch.onnx prints its progress with ✅, which no ANSI code page holds: on Windows an export whose output is no
    # console died on it.
    import io

    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx

    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    export_to_onnx(_Conv().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"])


def test_two_exports_to_one_destination_stage_their_graphs_apart(tmp_path, monkeypatch):
    # A second export to the bundle while the first checks its graph stages its own: neither takes the other's.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai import export

    check, nested = export._check_free_sizes, []

    def checked(*args, **kwargs):
        if not nested:
            nested.append(True)
            export.export_to_onnx(_Conv().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
        return check(*args)

    monkeypatch.setattr(export, "_check_free_sizes", checked)
    export.export_to_onnx(_Conv().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "model.onnx"]


def test_the_check_of_the_free_axes_reads_the_trace_through_no_deprecated_name(tmp_path):
    # torch 2.12 renamed the shape environment's var_to_val backed_var_to_val and warns on the old name.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    import warnings

    from konfai.export import export_to_onnx

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        export_to_onnx(_Conv().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
    assert not [str(w.message) for w in caught if "var_to_val" in str(w.message)]


class _Wide(_Conv):  # weights past the 256 bytes torch's exporter keeps inline when it moves the others out
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv3d(1, 8, 3, padding=1)


@pytest.mark.parametrize("dynamic", [False, True])
def test_weights_past_torchs_limit_for_one_file_stay_inline_in_the_one_file_the_bundle_holds(
    tmp_path, monkeypatch, dynamic
):
    # Past 1536 MB (MedicalSAM3's 1.9 GB) torch moves the weights to a file beside the graph, which no consumer of
    # the bundle carries: the export keeps them inline, in a file as readable as any the user makes, twice over.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    import os
    import shutil

    import onnx

    program = pytest.importorskip("torch.onnx._internal.exporter._onnx_program")
    if not hasattr(program, "_LARGE_MODEL_THRESHOLD"):
        pytest.skip("this torch keeps no size limit for one file")
    monkeypatch.setattr(program, "_LARGE_MODEL_THRESHOLD", 0)  # a small conv stands for 1.9 GB of weights
    from konfai.export import export_to_onnx

    example = torch.randn(1, 1, 8, 10, 12)
    bundle = tmp_path / "bundle"
    for _ in range(2):
        export_to_onnx(_Wide().eval(), bundle, example, ["head"], dynamic=dynamic)
    assert sorted(path.name for path in bundle.iterdir()) == ["manifest.json", "model.onnx"]
    graph = onnx.load(str(bundle / "model.onnx"), load_external_data=False)
    assert not [t.name for t in graph.graph.initializer if t.external_data]
    umask = os.umask(0)
    os.umask(umask)
    assert (bundle / "model.onnx").stat().st_mode & 0o777 == 0o666 & ~umask
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.copy2(bundle / "model.onnx", moved / "model.onnx")
    session = ort.InferenceSession(str(moved / "model.onnx"), providers=["CPUExecutionProvider"])
    assert session.run(None, {session.get_inputs()[0].name: example.numpy()})[0].shape == (1, 8, 8, 10, 12)


def test_a_graph_past_what_one_onnx_file_holds_is_refused_and_leaves_the_bundle_as_it_was(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai import export
    from konfai.utils.errors import PredictorError

    example = torch.randn(1, 1, 8, 10, 12)
    export.export_to_onnx(_Conv().eval(), tmp_path, example, ["head"])
    before = (tmp_path / "model.onnx").read_bytes()
    monkeypatch.setattr(export, "ONE_FILE", 1600)  # between the conv's graph (1297 bytes) and the wider one's (1969)
    with pytest.raises(PredictorError, match="past the 2 GiB one ONNX file holds"):
        export.export_to_onnx(_Wide().eval(), tmp_path, example, ["head"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["manifest.json", "model.onnx"]
    assert (tmp_path / "model.onnx").read_bytes() == before


@pytest.mark.parametrize(("eager", "exported"), [(float("nan"), 2.0), (float("-inf"), float("inf"))])
def test_a_nonfinite_value_the_graph_moves_is_refused_and_one_it_keeps_is_not(tmp_path, eager, exported):
    # A NaN torch writes where the graph writes a number, or an infinity of the other sign, is a gap a maximum over
    # the voxels would read as NaN, and pass; both writing the same NaN at the same voxel is no gap.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")  # the check of the free axes runs the graph
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Moved(_Head):  # the smooth input is 1 at its first voxel only
        def forward(self, x):
            value = exported if torch.compiler.is_compiling() else eager
            return torch.where(x > 0.999, value, x * 2)

    class Kept(_Head):
        def forward(self, x):
            return torch.where(x > 0.999, eager, x * 2)

    example = torch.randn(1, 1, 8, 10, 12)
    with pytest.raises(PredictorError, match="nonfinite"):
        export_to_onnx(Moved().eval(), tmp_path / "moved", example, ["head"], dynamic=True)
    export_to_onnx(Kept().eval(), tmp_path / "kept", example, ["head"], dynamic=True)


def test_a_graph_off_torch_at_the_example_s_own_shape_is_refused_before_it_sets_the_tolerance(tmp_path):
    # Off by one everywhere, the graph is off by one at the example's shape too: that gap is no tolerance for the
    # other shapes, which it would pass at ten times its size. A right graph's rounding there grows with its values.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Off(_Conv):
        def forward(self, x):
            return self.conv(x) + 1 if torch.compiler.is_compiling() else self.conv(x)

    class Large(_Conv):  # right, in thousands: its rounding is a thousand times a unit's
        def forward(self, x):
            return self.conv(x) * 3000.0

    with pytest.raises(PredictorError, match=r"on inputs of \[2, 1, 8, 10, 12\]"):
        export_to_onnx(Off().eval(), tmp_path / "off", torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
    export_to_onnx(Large().eval(), tmp_path / "large", torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)


def test_an_answer_is_held_to_torch_s_by_one_rule():
    # Labels, integers everywhere, by the share of pixels they differ at; other values by their root mean square, which
    # the worst pixel of a deep network does not set; another shape or a NaN of one alone, never.
    from konfai.export import _gap

    values = np.cos(np.arange(10_000, dtype=np.float32)).reshape(100, 100)
    labels = np.rint(3 * values)

    def moved(array, pixels, by):
        array = array.copy()
        array.ravel()[:pixels] += by
        return array

    assert _gap(values, values + 1e-6)[0] < 1 < _gap(values, values + 1e-3)[0]
    assert _gap(values, moved(values, 1, 1e-3))[0] < 1 < _gap(values, moved(values, 100, 1e-2))[0]
    assert _gap(labels, moved(labels, 5, 1))[0] < 1 < _gap(labels, moved(labels, 50, 1))[0]
    # Intensities rounded, off by one where one falls on the other side, are as near as the values they round; past a
    # hundredth of the pixels, two classes of near numbers are two classes.
    assert _gap(3e2 * labels, moved(3e2 * labels, 80, 1))[0] < 1 < _gap(1e5 * labels, moved(1e5 * labels, 200, 1))[0]
    assert _gap(values, values[:-1])[0] == _gap(values, moved(values, 1, np.nan))[0] == np.inf
    assert _gap(moved(values, 1, np.nan), moved(values, 1, np.nan))[0] == 0


def test_the_values_of_an_example_decide_no_export(tmp_path):
    # Label maps of near ties: on an example half of ties, a batch rounds them to the other label than a window alone.
    # The checks run on smooth inputs of their own, the same on every export.
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Labelled(_Head):
        def forward(self, x):
            return (x + 1e-6 * (x.mean() - 0.3) > 0.5).float()

    example = torch.zeros(1, 1, 16, 16)
    example[..., :8, :] = 0.5
    export_to_onnx(Labelled(), tmp_path, example, ["head"])


def test_a_branch_on_a_free_size_the_example_never_takes_is_refused(tmp_path):
    # Traced on 12 voxels along x, the graph keeps the branch of 8 or more and would answer it for 7: the trace's
    # own guard says where it holds, and torch taking a size past it is refused, whatever the probes above it say.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")  # the check of the free axes runs the graph
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Below(_Conv):
        def forward(self, x):
            return self.conv(x) if x.shape[-1] >= 8 else self.conv(x) + 1

    with pytest.raises(PredictorError, match=r"where 'input'\[4\] >= 8 alone"):
        export_to_onnx(Below().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)


class _Sized(_Head):  # its input times a number its size gives
    def __init__(self, times) -> None:
        super().__init__()
        self.times = times

    def forward(self, x):
        return x * self.times(*x.shape[-2:])


def _whole(times, multiple):  # ``times`` for a network that takes multiples alone, and says so
    def checked(h, w):
        if h % multiple or w % multiple:
            raise ValueError(f"multiples of {multiple} alone")
        return times(h, w)

    return checked


@pytest.mark.parametrize(
    "times, size",
    [
        (lambda h, w: 2 if h > 100 and w > 100 else 3, (64, 48)),
        (lambda h, w: (5 if h > 200 else 2) if h > 100 else 2, (64, 48)),
        (lambda h, w: 2 if w == 32 else 3, (32, 32)),
        (lambda h, w: 2 if w == 1000 else 3, (64, 48)),
        (lambda h, w: 2 if h <= 5000 else 3, (64, 48)),
        (lambda h, w: 2 if h == 1 else 3, (64, 48)),
        (lambda h, w: 2 if h % 8 or w % 8 else 3, (64, 48)),
        (lambda h, w: 2 if h * w > 2**21 else 3, (64, 48)),
        (_whole(lambda h, w: 2 if h == w else 3, 14), (56, 56)),
    ],
    ids=[
        "two sizes at once",
        "one behind another",
        "the example's size",
        "one far size",
        "past 4096",
        "one pixel",
        "off a multiple",
        "too large to try",
        "tied multiples",
    ],
)
def test_a_graph_follows_no_branch_on_a_size_it_leaves_free(tmp_path, caplog, times, size):
    # Whichever sizes take the branch, and whether or not the ones beside the example answer alike: a graph of the whole
    # case, or of a network's layers, is refused; that of a window or of a sub-network keeps the size it hangs on.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import captured_calls, export_graphs, export_layers, export_to_onnx
    from konfai.utils.errors import PredictorError

    network, example = _Sized(times), torch.zeros(1, 1, *size)
    with pytest.raises(PredictorError, match=r"The graph 'model' answers (for the sizes where|otherwise than torch)"):
        export_to_onnx(network, tmp_path, example, ["head"], dynamic=True)
    with pytest.raises(PredictorError, match=r"The graph 'layers' answers (for the sizes where|otherwise than torch)"):
        export_layers(network, tmp_path / "layers.onnx", example)
    assert not list(tmp_path.iterdir())
    window, _ = export_to_onnx(network, tmp_path / "window", example, ["head"])
    model = _Decoding()
    model.decoder = network
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, *size))
    with caplog.at_level("WARNING", "konfai.export"):
        export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
    assert "takes an image of" in caplog.text
    for path in (window, tmp_path / "model.decoder.onnx"):
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for h, w in ((1, 48), (32, 33), (101, 101), (201, 48), (64, 1000), (56, 112)):
            x = np.random.default_rng(0).random((1, 1, h, w), np.float32)
            try:
                want, (got,) = x * times(h, w), session.run(None, {session.get_inputs()[0].name: x})
            except Exception:  # a size the network or the graph refuses is no wrong answer
                continue
            np.testing.assert_allclose(got, want, rtol=1e-6)


def test_a_graph_off_torch_at_odd_sizes_alone_is_refused(tmp_path):
    # An antialiased half: torch scales by 0.5, the graph by the ratio of the two sizes, and no condition tells them.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Halved(_Head):
        def forward(self, x):
            half = torch.nn.functional.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True)
            return torch.nn.functional.interpolate(half, size=x.shape[2:])

    with pytest.raises(PredictorError, match=r"otherwise than torch .* on inputs of \[2, 1, 65, 49\]"):
        export_to_onnx(Halved(), tmp_path, torch.zeros(1, 1, 64, 48), ["head"], dynamic=True)


def test_a_network_that_takes_the_example_s_size_alone_is_no_graph_of_free_sizes(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    def alone(h, w):
        if (h - 64) ** 2 + (w - 48) ** 2:
            raise ValueError("64 x 48 alone")
        return 2

    with pytest.raises(PredictorError, match=r"torch takes none but the example's \[\d, 1, 64, 48\]"):
        export_to_onnx(_Sized(alone), tmp_path, torch.zeros(1, 1, 64, 48), ["head"], dynamic=True)


def test_a_network_that_says_the_multiples_it_takes_keeps_its_axes_free(tmp_path):
    # Three axes its interpolation ties, each a multiple the run pads it to: nothing the forward says of them is a branch.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Embedded(_Head):
        def __init__(self) -> None:
            super().__init__()
            self.cut, self.head = torch.nn.Conv3d(1, 4, 16, 16), torch.nn.Conv3d(4, 1, 1)

        def forward(self, x):
            if any(size % 16 for size in x.shape[2:]):
                raise ValueError("multiples of 16 alone")
            return torch.nn.functional.interpolate(self.head(self.cut(x)), size=x.shape[2:])

        def downsampling_factor(self):
            return [16, 16, 16]

    _, manifest = export_to_onnx(Embedded().eval(), tmp_path, torch.zeros(1, 1, 32, 32, 32), ["head"], dynamic=True)
    assert manifest["free"] == [16, 16, 16] and manifest["conditions"]["kept"] == []
    assert "Eq(Mod('input'[2], 16), 0)" in manifest["conditions"]["needed"]


def test_a_condition_over_many_sizes_is_turned_without_trying_them_all():
    # Two volumes and a slice in one attention: 21 sizes of each of 8 axes would be 300 GB.
    sympy = pytest.importorskip("sympy")
    from konfai.export import _Free, _turned

    sizes = sympy.symbols("a:h", integer=True, positive=True)
    ones = dict.fromkeys(sizes, 1)
    free = _Free([list(sizes)], dict.fromkeys(sizes, 64), ones, ones, set(), {sum(sizes) < 600: True}, set())
    [turned] = _turned(free).values()
    assert turned and all(sum(moved.values()) >= 600 for _, moved in turned)


def test_a_fast_path_of_torch_the_graph_answers_right_on_fixes_no_size(tmp_path):
    # A max-pool drops the last line of an odd size, attention goes another way over one token: torch's own branches,
    # which the graph gives the values of.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Pooled(_Head):
        def forward(self, x):
            return torch.nn.functional.interpolate(torch.nn.functional.max_pool2d(x, 2), size=x.shape[2:])

    class Attending(_Head):
        def __init__(self) -> None:
            super().__init__()
            self.cut, self.back = torch.nn.Conv2d(1, 8, 8, 8), torch.nn.ConvTranspose2d(8, 1, 8, 8)

        def forward(self, x):
            grid = self.cut(x)
            tokens = grid.flatten(2).mT[:, None]
            tokens = torch.nn.functional.scaled_dot_product_attention(tokens, tokens, tokens)
            return self.back(tokens[:, 0].mT.reshape(grid.shape))

    for network, sizes in ((Pooled(), [(63, 49), (2, 3)]), (Attending().eval(), [(8, 8), (72, 56)])):
        path, _ = export_to_onnx(network, tmp_path, torch.zeros(1, 1, 64, 48), ["head"], dynamic=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for size in sizes:
            x = torch.rand(1, 1, *size)
            (got,) = session.run(None, {"input": x.numpy()})
            np.testing.assert_allclose(got, network(x).detach().numpy(), atol=1e-5)


def test_a_refusal_names_the_setting_that_lets_the_export_pass(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    example, padded, wide = (
        torch.zeros(1, 1, 64, 48),
        _Sized(lambda h, w: 3 if h % 16 else 2),
        _Sized(lambda h, w: 2 if h > 100 else 3),
    )
    with pytest.raises(PredictorError, match=r"patch_size, have downsampling_factor\(\) return 16 on each axis"):
        export_to_onnx(padded, tmp_path, example, ["head"], dynamic=True)
    padded.downsampling_factor = lambda: [16, 16]
    assert export_to_onnx(padded, tmp_path, example, ["head"], dynamic=True)[1]["free"] == [16, 16]
    # none where no multiple lets it pass, as 32 does not a network of patches of 14
    patches = _Sized(_whole(lambda h, w: 3 if h % 32 else 2, 14))
    for network, size in ((wide, (64, 48)), (patches, (224, 224))):
        with pytest.raises(PredictorError, match=r"Dataset\.Patch\.patch_size, or compute"):
            export_to_onnx(network, tmp_path, torch.zeros(1, 1, *size), ["head"], dynamic=True)


def test_a_branch_is_told_behind_the_sizes_the_forward_ties(tmp_path):
    # Called at two sizes, on images of patches of 14 and as many tokens: the branch lies at sizes that keep both.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import PredictorError

    class Decoder(torch.nn.Module):
        def forward(self, image, tokens):
            batch, _, height, width = image.shape
            if height % 14 or width % 14:
                raise ValueError("an image of whole patches")
            grid = tokens.reshape(batch, 1, height // 14, width // 14)
            return torch.nn.functional.interpolate(grid, size=(height, width)) * (2 if height <= 150 else 3)

    model = _Decoding()
    model.decoder = Decoder()
    with captured_calls(model, ["decoder"]) as calls:
        for rows, columns in ((4, 5), (7, 6)):
            model.decoder(torch.rand(1, 1, 14 * rows, 14 * columns), torch.rand(1, rows * columns))
    with pytest.raises(PredictorError, match=r"where '0'\[2\] <= 150 alone"):
        export_graphs(model, calls, tmp_path, "model", "CASE")


def test_the_manifest_says_where_a_graph_s_sizes_hold(tmp_path, caplog):
    # What the graph keeps of its example, and what torch needs of the sizes it leaves free, by the input's axis.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import captured_calls, export_graphs, export_to_onnx

    class Skipped(_Head):
        def forward(self, x):
            return x + torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(x, 2), scale_factor=2.0)

    _, manifest = export_to_onnx(Skipped(), tmp_path / "whole", torch.zeros(1, 1, 64, 48), ["head"], dynamic=True)
    assert "Eq('input'[3], 2*(('input'[3]//2)))" in manifest["conditions"]["needed"]
    assert manifest["conditions"]["kept"] == []
    branched = _Sized(lambda h, w: 2 if h > 100 else 3)
    _, manifest = export_to_onnx(branched, tmp_path / "window", torch.zeros(1, 1, 64, 48), ["head"])
    assert manifest["conditions"] == {"kept": ["'input'[2] <= 100"], "needed": []} and "free" not in manifest
    model = _Decoding()
    model.decoder = branched
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, 64, 48))
    with caplog.at_level("WARNING", "konfai.export"):
        *_, conditions = export_graphs(model, calls, tmp_path, "model", "CASE")
    assert conditions["decoder"]["kept"] == ["'0'[2] <= 100"]
    assert "model.decoder keeps axes as called" in caplog.text and "'0'[2] <= 100" in caplog.text


def test_a_negative_half_is_rounded_down_as_python_rounds_it(tmp_path):
    # ONNX divides towards zero: the -1 // 2 of a decoder cropped to its skip, or of a case larger than its canvas.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    class Cropped(_Head):
        def __init__(self) -> None:
            super().__init__()
            self.down, self.up = torch.nn.Conv2d(1, 2, 3, 2, 1), torch.nn.ConvTranspose2d(2, 1, 2, 2)

        def forward(self, x):
            up = self.up(self.down(x))
            rows, columns = (x.shape[axis] - up.shape[axis] for axis in (2, 3))
            return x + torch.nn.functional.pad(up, [columns // 2, columns - columns // 2, rows // 2, rows - rows // 2])

    class Canvas(_Head):
        def forward(self, x):
            above, left = ((100 - side) // 2 for side in x.shape[2:])
            return torch.nn.functional.pad(x, [left, 100 - x.shape[3] - left, above, 100 - x.shape[2] - above])

    for network in (Cropped().eval(), Canvas()):
        path, _ = export_to_onnx(network, tmp_path, torch.zeros(1, 1, 64, 64), ["head"], dynamic=True)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for h, w in ((64, 64), (63, 64), (99, 101), (100, 103), (111, 131)):
            x = torch.rand(1, 1, h, w)
            (got,) = session.run(None, {"input": x.numpy()})
            np.testing.assert_allclose(got, network(x).detach().numpy(), atol=1e-5)


def test_a_whole_case_graph_is_checked_on_the_multiples_its_network_is_handed(tmp_path):
    # KonfAI pads a case to its network's downsampling factor: what the graph answers of an odd size, where the network
    # pads its upsampled map (MONAI's BasicUNet), no run asks. A network stating no factor is handed any size.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Padded(_Head):
        def forward(self, x):
            up = torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(x, 2), scale_factor=2.0)
            if up.shape[-1] != x.shape[-1]:
                up = torch.nn.functional.pad(up, (0, 1, 0, 1), "replicate")
            return x + up

    class Stated(Padded):
        def downsampling_factor(self):
            return [2, 2]

    example = torch.zeros(1, 1, 64, 64)
    _, manifest = export_to_onnx(Stated(), tmp_path / "stated", example, ["head"], dynamic=True)
    assert manifest["free"] == [2, 2]
    with pytest.raises(PredictorError, match="answers for the sizes where"):
        export_to_onnx(Padded(), tmp_path / "plain", example, ["head"], dynamic=True)


def test_a_branch_on_sizes_the_trace_ties_is_refused_where_torch_takes_them_untied(tmp_path):
    # Traced on a square, the graph keeps the square's branch and ties the two axes to one size: torch takes a
    # rectangle, where the graph would answer with that branch. A tie torch needs itself (two inputs added) holds.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Square(_Conv):
        def forward(self, x):
            return self.conv(x) if x.shape[-1] == x.shape[-2] else self.conv(x) + 1

    with pytest.raises(PredictorError, match="answers for the sizes where"):
        export_to_onnx(Square().eval(), tmp_path, torch.randn(1, 1, 8, 12, 12), ["head"], dynamic=True)


def test_a_branch_on_a_tie_is_refused_on_whichever_tied_axis_torch_takes_moved_alone(tmp_path):
    # Traced on two widths equal, the graph adds z unsliced: torch refuses x alone wider (x + z), and takes z alone
    # wider, which it slices to x's width where the graph does not.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Sliced(torch.nn.Module):
        def named_forward(self, x, z):
            yield "head", x + (z if z.shape[-1] == x.shape[-1] else z[..., : x.shape[-1]])

    examples = (torch.randn(1, 1, 8, 8), torch.randn(1, 1, 8, 8))
    with pytest.raises(PredictorError, match="answers for the sizes where"):
        export_to_onnx(Sliced().eval(), tmp_path, examples, ["head"], input_group=["A", "B"], dynamic=True)


def test_an_example_of_axes_of_one_voxel_is_no_other_shape_to_check_on(tmp_path):
    # A shorter axis of one voxel is that one voxel: the example's own shape checks nothing of another.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class One(_Head):
        def forward(self, x):
            return x.reshape(x.shape[0], 1, 1, 1) * 2

    with pytest.raises(PredictorError, match="torch takes none"):
        export_to_onnx(One().eval(), tmp_path, torch.randn(1, 1, 1, 1), ["head"], dynamic=True)


@pytest.mark.parametrize("example", [(1, 1, 8, 12, 12), (1, 1, 8, 16, 8)], ids=["square", "oblong"])
def test_a_branch_on_the_order_of_two_sizes_is_checked_on_shapes_that_reverse_it(tmp_path, example):
    # Traced taller than wide, or as tall, the graph keeps that branch: it is checked on a case wider than tall, which
    # torch answers otherwise.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Tall(_Conv):
        def forward(self, x):
            return self.conv(x) if x.shape[-2] >= x.shape[-1] else self.conv(x) + 1

    with pytest.raises(PredictorError, match=r"where 'input'\[4\] <= 'input'\[3\] alone"):
        export_to_onnx(Tall().eval(), tmp_path, torch.randn(*example), ["head"], dynamic=True)


def test_the_shapes_a_model_of_many_inputs_is_checked_on_grow_with_the_rank_alone(tmp_path):
    # Each axis of an input is moved by its own multiple of the step, the same for every input: four inputs of three
    # axes are checked on inputs at most four times as long on an axis, not on one 13 times as long.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx

    seen: list[int] = []

    class Means(torch.nn.Module):
        def named_forward(self, *inputs):
            if not torch.compiler.is_compiling():  # the checks' own calls, not the trace's
                seen.extend(x.numel() for x in inputs)
            yield "head", inputs[0] + sum(x.mean(dim=(1, 2, 3, 4), keepdim=True) for x in inputs[1:])

    examples = tuple(torch.randn(1, 1, 8, 8, 8) for _ in range(4))
    export_to_onnx(Means().eval(), tmp_path, examples, ["head"], input_group=["A", "B", "C", "D"], dynamic=True)
    assert max(seen) <= 2 * 4**3 * 8**3, max(seen)  # two windows in a batch


def test_a_model_taking_blocks_of_32_voxels_is_checked_on_shapes_it_takes(tmp_path):
    # Probes keep the powers of two of the example's extents up to 32: a model of 32-voxel blocks takes them, and the
    # graph is checked there. A model torch takes at the example's shape alone has no other shape to be checked on.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Blocks(_Head):  # each 32 x 32 block less its mean
        def forward(self, x):
            n, c, h, w = x.shape
            blocks = x.reshape(n, c, h // 32, 32, w // 32, 32)
            return (blocks - blocks.mean(dim=(3, 5), keepdim=True)).reshape(n, c, h, w)

    class Exact(_Head):
        def forward(self, x):
            return x.reshape(x.shape[0], 1, 64, 64) * 2

    path, _ = export_to_onnx(Blocks().eval(), tmp_path / "blocks", torch.randn(1, 1, 64, 64), ["head"], dynamic=True)
    case = torch.randn(1, 1, 96, 160)
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"input": case.numpy()})[0]
    np.testing.assert_allclose(got, Blocks()(case).numpy(), atol=1e-6)
    with pytest.raises(PredictorError, match="torch takes none"):
        export_to_onnx(Exact().eval(), tmp_path / "exact", torch.randn(1, 1, 64, 64), ["head"], dynamic=True)


def test_a_model_reading_two_groups_at_sizes_it_ties_is_checked_at_sizes_that_keep_the_tie(tmp_path, monkeypatch):
    # The trace keeps the first group twice the second (2*s, s): the shapes it is checked on move s, and keep the tie.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai import export
    from konfai.export import export_to_onnx

    traced, held = export._traced_sizes, []
    monkeypatch.setattr(export, "_traced_sizes", lambda *args: held.append(traced(*args)) or held[-1])

    class Tied(torch.nn.Module):
        def named_forward(self, x, y):
            yield "head", x + torch.nn.functional.interpolate(y, scale_factor=2)

    examples = (torch.randn(1, 1, 64, 64), torch.randn(1, 1, 32, 32))
    export_to_onnx(Tied().eval(), tmp_path, examples, ["head"], input_group=["A", "B"], dynamic=True)
    [free] = held
    moved = free.values.keys() - free.batch
    assert {(free.values[size], free.unit[size]) for size in moved} == {(64, 2)} and not free.fixed
    assert [shape[2:] for shape in free.shapes(dict.fromkeys(moved, 96))] == [(96, 96), (48, 48)]


def test_every_size_asked_free_is_one_the_checks_move_or_one_told_fixed() -> None:
    # An axis an exporter fixed is an int, or a symbol of one value, as torch 2.5 holds it and 2.12 where a branch asks
    # for that size: told, it is neither moved nor stated free. A size held as an expression of a symbol no input holds
    # alone (2*s + 1) moves with that symbol, valued as the trace holds it.
    from types import SimpleNamespace

    import sympy
    from konfai.export import _traced_sizes
    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.sym_node import SymNode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    env = ShapeEnv()
    symbol, held = (
        env.create_symintnode(env.create_symbol(size, ConstantSource(name)), hint=size)
        for name, size in (("s", 32), ("t", 12))
    )
    env.constrain_symbol_range(held.node.expr, 12, 12)
    fixed = torch.SymInt(SymNode(sympy.Integer(10), env, int, 10))
    shape = (1, 1, 10, fixed, held, 2 * symbol + 1)
    node = SimpleNamespace(op="placeholder", name="x", meta={"val": SimpleNamespace(shape=shape)})
    traced = SimpleNamespace(graph_signature=SimpleNamespace(user_inputs=["x"]), graph=SimpleNamespace(nodes=[node]))
    free = _traced_sizes(traced, ["x"], [dict.fromkeys(range(2, 6))], [])
    assert free.sizes[0][:5] == [1, 1, 10, 10, 12] and free.values == {symbol.node.expr: 32}
    assert free.shapes({symbol.node.expr: 5}) == ((1, 1, 10, 10, 12, 11),) and free.fixed == {(0, 2), (0, 3), (0, 4)}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_a_model_on_a_device_is_checked_on_that_device(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")  # the check of the free axes runs the graph
    from konfai.export import export_to_onnx

    example = torch.randn(1, 1, 8, 10, 12, device="cuda")
    export_to_onnx(_Conv().cuda().eval(), tmp_path, example, ["head"], dynamic=True)


def test_torch_answers_a_graph_s_check_without_tf32():
    """A CUDA device's convolutions round to TF32 by default, which a valid graph would be refused for."""
    from konfai.export import _run

    class Told(torch.nn.Module):
        def forward(self, x):
            return x + torch.backends.cudnn.allow_tf32

    assert torch.backends.cudnn.allow_tf32  # torch's default
    assert _run(Told(), [torch.zeros(1)]) == [0]
    assert torch.backends.cudnn.allow_tf32


def test_a_model_reading_two_groups_names_each_in_its_manifest_and_keeps_a_stated_blend(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    from konfai.export import export_to_onnx

    class Masked(torch.nn.Module):
        def named_forward(self, x, mask):
            yield "masked", torch.tanh(x) * mask

    examples = (torch.randn(1, 2, 16, 16), torch.ones(1, 1, 16, 16))
    _, manifest = export_to_onnx(
        Masked(), tmp_path, examples, input_group=["CT", "MASK"], extra_manifest={"blend": "Gaussian"}
    )

    assert manifest["input"]["group"] == "CT" and manifest["input"]["channels"] == 2
    assert manifest["reads"] == [{"group": "MASK", "channels": 1}]
    assert manifest["blend"] == "Gaussian"
    # An input no group binds is refused before anything is written.
    from konfai.utils.errors import PredictorError

    with pytest.raises(PredictorError, match="example inputs"):
        export_to_onnx(Masked(), tmp_path / "refused", examples, input_group=["CT"])
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("stated", [{"pad_value": "unknown"}, {"placement": "centre"}])
def test_export_refuses_a_pad_or_a_placement_the_manifest_schema_rejects(tmp_path, stated):
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    with pytest.raises(PredictorError, match=r"unknown|centre"):
        export_to_onnx(None, tmp_path, torch.zeros(1, 1, 8, 8), **stated)
    assert not list(tmp_path.iterdir())


def test_export_unknown_head_raises(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    from konfai.export import export_to_onnx
    from konfai.models.python.segmentation.UNet import UNet
    from konfai.utils.errors import PredictorError

    model = UNet(dim=2, channels=[1, 8, 16], nb_class=2).eval()
    with pytest.raises(PredictorError):
        export_to_onnx(model, tmp_path, torch.randn(1, 1, 64, 64), ["Does.Not.Exist"])


def test_a_model_patch_cutting_the_example_into_several_patches_is_refused(tmp_path):
    # Each output of a patched pass is yielded once per patch; the export would keep the last patch
    # while the manifest declares the whole example.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.data.patching import ModelPatch
    from konfai.export import export_to_onnx
    from konfai.models.python.segmentation.UNet import UNet
    from konfai.utils.errors import PredictorError

    torch.manual_seed(0)
    plain = UNet(dim=2, channels=[1, 8, 16], nb_class=2).eval()
    patched = UNet(dim=2, channels=[1, 8, 16], nb_class=2, patch=ModelPatch([16, 16], overlap=0)).eval()
    patched.load_state_dict(plain.state_dict())

    with pytest.raises(PredictorError, match="ModelPatch"):
        export_to_onnx(patched, tmp_path / "several", torch.randn(1, 1, 32, 32))

    # One patch covering the example: the export holds the whole pass, as the plain network computes it.
    example = torch.randn(1, 1, 16, 16)
    onnx_path, _ = export_to_onnx(patched, tmp_path / "one", example)
    produced = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
        None, {"input": example.numpy()}
    )[0]
    with torch.no_grad():
        expected = dict(plain.named_forward(example))["UNetBlock_0.Head.Softmax"].numpy()
    np.testing.assert_allclose(produced, expected, atol=1e-5)


def _nested_patch_network(side_branch: bool = False, gated: bool = False):
    """A root network holding ``Inner``, whose ModelPatch cuts a 32x32 example into four 16x16 patches,
    then ``Post``, which reads Inner or, as a side branch Inner writes, the input beside it. The 1x1
    convolutions make the assembled pass equal the unpatched one. ``gated`` skips Act, the module whose
    patches Inner assembles once bound, outside prediction."""
    from konfai.data.patching import ModelPatch
    from konfai.network.network import Network

    class Inner(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1, dim=2, patch=ModelPatch([16, 16], overlap=0))
            self.add_module("Conv", torch.nn.Conv2d(1, 2, 1))
            self.add_module("Act", torch.nn.Tanh(), training=False if gated else None)

    class Outer(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1, dim=2)
            self.add_module("Inner", Inner(), out_branch=["aux"] if side_branch else [0])
            self.add_module("Post", torch.nn.Conv2d(1 if side_branch else 2, 2, 1))

    torch.manual_seed(0)
    return Outer().eval()


def test_a_nested_model_patch_is_refused_only_when_the_head_sees_one_patch(tmp_path, monkeypatch):
    # A nested network assembles its patches once the model is bound (Trainer, Predictor, train_model
    # bind it); unbound, it hands its last patch to what reads it.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.export import export_to_onnx
    from konfai.network.network import NetState
    from konfai.utils.errors import PredictorError
    from konfai.utils.runtime import State

    monkeypatch.setenv("KONFAI_ROOT", "Predictor")
    example = torch.randn(1, 1, 32, 32)

    with pytest.raises(PredictorError, match=r"ModelPatch of Inner .* head 'Post'"):
        export_to_onnx(_nested_patch_network(), tmp_path / "unbound", example)
    assert not (tmp_path / "unbound").exists()

    gated = _nested_patch_network(gated=True)
    gated.bind(False, State.PREDICTION, ["x"])
    gated.set_state(NetState.TRAIN)
    export_to_onnx(gated, tmp_path / "gated", example)  # as a prediction runs it, whatever ran before

    bound = _nested_patch_network()
    bound.bind(False, State.PREDICTION, ["x"])
    for name, model in (("bound", bound), ("side_branch", _nested_patch_network(side_branch=True))):
        onnx_path, manifest = export_to_onnx(model, tmp_path / name, example)
        assert manifest["output_module"] == "Post"
        produced = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
            None, {"input": example.numpy()}
        )[0]
        model.Inner.patch = None
        with torch.no_grad():
            expected = dict(model.named_forward(example))["Post"].numpy()
        np.testing.assert_allclose(produced, expected, atol=1e-5)


@pytest.mark.parametrize("kind, inputs", [("Instance", 3), ("Layer", 3), ("Layer", 2)])
def test_a_graph_is_checked_with_its_normalizations_computed_in_float64(kind, inputs):
    # ONNX Runtime's CPU kernels sum in float32, some releases with less care than others: on an offset activation of a
    # million pixels the rewrite the checks run lands closer to torch than any, within torch's own rounding.
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import _float64_norms
    from onnx import TensorProto, helper, numpy_helper

    shape = (1, 2, 100, 100, 100)
    size = shape[1:2] if kind == "Instance" else shape[1:]
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(shape) * 0.01 + 100).astype(np.float32)
    held = [rng.random(size, np.float32) for _ in range(inputs - 1)]
    axis = {"axis": 1} if kind == "Layer" else {}
    node = helper.make_node(f"{kind}Normalization", ["x", "scale", "bias"][:inputs], ["y"], epsilon=1e-5, **axis)
    graph = helper.make_graph(
        [node],
        "norm",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, None, None, None])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, None, None, None])],
        [numpy_helper.from_array(values, name) for values, name in zip(held, ["scale", "bias"], strict=False)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    given = [torch.from_numpy(values).double() for values in (x, *held)]
    if kind == "Instance":
        want = torch.nn.functional.instance_norm(given[0], weight=given[1], bias=given[2]).numpy()
    else:
        want = torch.nn.functional.layer_norm(given[0], size, *given[1:]).numpy()

    def off(proto):
        session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
        return float(np.abs(session.run(None, {"x": x})[0] - want).max())

    kernel = off(model)
    wide = _float64_norms(model)
    onnx.checker.check_model(wide)
    assert off(wide) < min(1e-5, kernel)


class _Decoding(torch.nn.Module):  # a model whose forward calls its decoder, as Model.graphs names it
    def __init__(self) -> None:
        super().__init__()
        self.decoder = _Doubled()


class _Doubled(torch.nn.Module):
    def forward(self, points):
        return (points[0] if isinstance(points, (list, tuple)) else points) * 2


@pytest.mark.parametrize("second", ["float64", "tuple"])
def test_a_sub_network_called_in_another_dtype_or_container_is_refused_before_its_graph_is_traced(tmp_path, second):
    # One graph holds one dtype per input and rebuilds one container: a second call of another is refused.
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import ConfigError

    model, points = _Decoding(), torch.rand(1, 2, 3)
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder([points])
        model.decoder([points.double()] if second == "float64" else (points,))
    with pytest.raises(ConfigError, match="with arguments of two forms"):
        export_graphs(model, calls, tmp_path, "model", "CASE")
    assert not list(tmp_path.iterdir())


def test_a_bundle_s_graphs_are_all_kept_when_one_of_them_is_refused(tmp_path):
    # A re-exported bundle whose decoder is refused keeps its encoder too: the manifest names the two together.
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnx")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import ConfigError

    model, points = _Decoding(), torch.rand(1, 2, 3)
    model.encoder = _Doubled()
    for path in ("encoder", "decoder"):
        (tmp_path / f"model.{path}.onnx").write_bytes(b"the bundle's own")
    with captured_calls(model, ["encoder", "decoder"]) as calls:
        model.encoder(points)
        model.decoder(points)
        model.decoder(points.double())
    with pytest.raises(ConfigError, match="with arguments of two forms"):
        export_graphs(model, calls, tmp_path, "model", "CASE")
    assert sorted(file.name for file in tmp_path.iterdir()) == ["model.decoder.onnx", "model.encoder.onnx"]
    assert {file.read_bytes() for file in tmp_path.iterdir()} == {b"the bundle's own"}


def test_a_bundle_s_graphs_are_all_kept_when_a_later_destination_is_refused(tmp_path, monkeypatch):
    # The decoder's file shared with another path: the encoder's, checked first, is not replaced either.
    import konfai.export as export
    from konfai.utils.errors import ConfigError

    monkeypatch.setattr(
        export, "_write_onnx", lambda module, examples, path, *_, **__: path.write_bytes(b"new") and ([], [])
    )
    monkeypatch.setattr(export, "_check_calls", lambda *_: [])
    model, points = _Decoding(), torch.rand(1, 2, 3)
    model.encoder = _Doubled()
    (tmp_path / "model.encoder.onnx").write_bytes(b"the bundle's own")
    (tmp_path / "elsewhere.onnx").write_bytes(b"another file")
    (tmp_path / "model.decoder.onnx").hardlink_to(tmp_path / "elsewhere.onnx")
    with export.captured_calls(model, ["encoder", "decoder"]) as calls:
        model.encoder(points)
        model.decoder(points)
    with pytest.raises(ConfigError, match="shared with another path"):
        export.export_graphs(model, calls, tmp_path, "model", "CASE")
    assert (tmp_path / "model.encoder.onnx").read_bytes() == b"the bundle's own"


def test_a_sub_network_is_traced_on_a_call_whose_free_axes_are_not_of_size_1(tmp_path, monkeypatch):
    # Torch before 2.8 fixes an axis its example holds at 1: of 1, 2 and 3 points, the graph is traced on 2, the
    # points' axis kept free and the others left free where the trace takes them.
    import konfai.export as export

    traced: dict = {}
    monkeypatch.setattr(
        export,
        "_write_onnx",
        lambda module, examples, path, *_, axes, **__: traced.update(shapes=examples, axes=axes) or ([], []),
    )
    monkeypatch.setattr(export, "_check_calls", lambda _calls, path, _names: path.touch() or [])
    model = _Decoding()
    with export.captured_calls(model, ["decoder"]) as calls:
        for n in (1, 2, 3):
            model.decoder(torch.rand(1, n, 3))
    export.export_graphs(model, calls, tmp_path, "model", "CASE")
    assert [tuple(example.shape) for example in traced["shapes"]] == [(1, 2, 3)]
    assert traced["axes"][0] == {1: torch.export.Dim.DYNAMIC, 2: torch.export.Dim.AUTO}


def test_a_sub_network_s_graph_keeps_its_free_axes_or_is_refused_before_it_is_written(tmp_path):
    # No call is of size other than 1 on both free axes: torch from 2.8 keeps them free, an older one fixes one. The
    # batch is left free too, a forward answering each of its items apart.
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import ConfigError

    model = _Decoding()
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, 2))
        model.decoder(torch.rand(1, 2, 1))
    try:
        export_graphs(model, calls, tmp_path, "model", "CASE")
    except ConfigError as error:
        assert "fixes '0' axis" in str(error) and not list(tmp_path.iterdir())
    else:
        (handed,) = onnx.load(tmp_path / "model.decoder.onnx").graph.input
        assert [dim.HasField("dim_param") for dim in handed.type.tensor_type.shape.dim] == [True, True, True]


def test_a_gan_is_exported_without_its_discriminator(tmp_path, monkeypatch):
    # As a prediction runs it: a `training: true` module reads the real image, which no prediction holds.
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import export_prediction, export_to_onnx, list_output_modules
    from konfai.utils.model_builder import build_model_from_yaml

    conv = "{name: Conv, type: Conv, args: {dim: 2, in_channels: 1, out_channels: 1, kernel_size: 1}"
    (tmp_path / "Gan.yml").write_text(
        f"network: {{dim: 2}}\nmodules:\n  - {conv}, out_branch: [pB]}}\n"
        f"  - {conv.replace('Conv', 'Real', 1)}, in_branch: [1], out_branch: [-1], training: true}}\n"
    )
    output = {"dataset_filename": "./Unused:mha", "group": "PRED", "same_as_group": "CT:CT", "reduction": "Mean"}
    group = {"transforms": None, "patch_transforms": None, "is_input": True}
    config = {
        "Model": {"classpath": "Gan.yml", "Gan": {}},
        "Dataset": {"groups_src": {"CT": {"groups_dest": {"CT": group}}}, "Patch": {"patch_size": [1, 8, 8]}},
        "outputs_dataset": {"Conv": {"OutputDataset": output}},
    }
    (tmp_path / "Prediction.yml").write_text(yaml.safe_dump({"Predictor": config}))
    monkeypatch.chdir(tmp_path)
    path, _manifest = export_prediction("Prediction.yml", tmp_path / "out", in_channels=1)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    assert [entry.name for entry in session.get_inputs()] == ["input"]
    # The other ways in, handed the model as it was built.
    window = torch.rand(1, 1, 8, 8)
    model = build_model_from_yaml(yaml_path=tmp_path / "Gan.yml")
    assert [name for name, _shape in list_output_modules(model, window)] == ["Conv"]
    model = build_model_from_yaml(yaml_path=tmp_path / "Gan.yml")
    assert export_to_onnx(model, tmp_path / "head", window)[1]["output_module"] == "Conv"


@pytest.mark.parametrize(
    ("patch_size", "overlap"),
    [([128, 64], 16), ([128, 64], 0.25), ([1, 256, 256], "20%"), ([1, 256, 256], [0, 0.2, 0.2])],
)
def test_a_prediction_exports_on_the_window_konfai_tiles_with(tmp_path, monkeypatch, patch_size, overlap):
    # The window, its overlap in the pixels KonfAI's grid steps by, the input groups and the channels, from the config;
    # a 2.5-D patch exports its slice, and the caller's file is read from a copy removed after.
    from types import SimpleNamespace

    import konfai.export as export
    import konfai.network.network as network
    from konfai.utils.utils import get_patch_slices_from_shape

    model = SimpleNamespace(train=lambda mode: None, named_forward=None, patch=None, parameters=list)
    monkeypatch.setattr(network, "ModelLoader", lambda _: SimpleNamespace(get_model=lambda **_: model))
    seen: dict[str, Any] = {}

    def exported(_model, out, examples, heads, **options):
        seen.update(examples=examples, heads=heads, **options)
        (Path(out) / "model.onnx").write_bytes(b"graph")
        return Path(out) / "model.onnx", {}

    monkeypatch.setattr(export, "export_to_onnx", exported)
    monkeypatch.setattr(export, "_declared_classes", lambda classpath, section: {"defaults": {classpath: {}}})
    groups = {
        "CT": {"groups_dest": {"CT": {"is_input": True}, "SEG": {"is_input": False}}},
        "MR": {"groups_dest": {"MR": {}}},
    }
    patch = {"patch_size": patch_size, "overlap": overlap, "placement": "end"}
    config = {
        "Predictor": {
            "Model": {"classpath": "Probe", "Probe": {"in_channels": 2}},
            "Dataset": {"groups_src": groups, "Patch": patch},
        }
    }
    (tmp_path / "Prediction.yml").write_text(json.dumps(config))

    export.export_prediction(tmp_path / "Prediction.yml", tmp_path, output_module="Head")
    window = dict(seen)
    # The heads are the outputs the config writes, named as the routed graph names them; the last floating one for none.
    assert export.export_prediction(tmp_path / "Prediction.yml", tmp_path) and seen["heads"] == []
    config["Predictor"]["outputs_dataset"] = {"Net:Head;accu;": {"OutputDataset": {}}, "Aux": {"OutputDataset": {}}}
    (tmp_path / "Prediction.yml").write_text(json.dumps(config))
    assert export.export_prediction(tmp_path / "Prediction.yml", tmp_path) and seen["heads"] == ["Net.Head", "Aux"]
    # patch_size overrides the config's before the window is checked: a mixed one is refused wherever it comes from.
    mixed = [0, *patch_size[1:]]
    with pytest.raises(export.ConfigError, match="frees some axes"):
        export.export_prediction(tmp_path / "Prediction.yml", tmp_path, patch_size=mixed)
    config["Predictor"]["Dataset"]["Patch"]["patch_size"] = mixed
    (tmp_path / "Prediction.yml").write_text(json.dumps(config))
    with pytest.raises(export.ConfigError, match="frees some axes"):
        export.export_prediction(tmp_path / "Prediction.yml", tmp_path)
    export.export_prediction(tmp_path / "Prediction.yml", tmp_path, patch_size=[64] * len(patch_size))
    assert tuple(seen["examples"][0].shape) == (1, 2, *[64] * len(patch_size))
    # An override's axis of 1 is the slice of a 2.5-D patch, as the config's is, and its overlap leaves with it.
    config["Predictor"]["Dataset"]["Patch"]["patch_size"] = [32] * len(patch_size)
    (tmp_path / "Prediction.yml").write_text(json.dumps(config))
    export.export_prediction(tmp_path / "Prediction.yml", tmp_path, patch_size=[1, *[64] * (len(patch_size) - 1)])
    assert tuple(seen["examples"][0].shape) == (1, 2, *[64] * (len(patch_size) - 1))
    assert len(seen["patch_overlap"]) == len(patch_size) - 1
    # The slice's own axes free: the 2-D network reads each slice whole.
    export.export_prediction(tmp_path / "Prediction.yml", tmp_path, patch_size=[1, 0, 0])
    assert seen["dynamic"] and seen["patch_overlap"] == [0, 0] and seen["examples"][0].shape == (1, 2, 64, 64)
    seen.clear()
    seen.update(window)
    slices = get_patch_slices_from_shape(patch_size, [1000] * len(patch_size), overlap)
    kept = [size for size in patch_size if size > 1]
    steps = [sorted({region[axis].start for region in slices}) for axis, size in enumerate(patch_size) if size > 1]
    assert seen["patch_overlap"] == [size - (starts[1] - starts[0]) for size, starts in zip(kept, steps, strict=True)]
    assert [tuple(example.shape) for example in seen["examples"]] == [(1, 2, *kept), (1, 1, *kept)]
    assert seen["input_group"] == ["CT", "MR"] and seen["heads"] == ["Head"] and seen["placement"] == "end"
    assert seen["extra_manifest"] == {"defaults": {"Probe": {}}, "parameters": False}
    # The files take their places once all are written: a refusal past the graph leaves those of the last export.
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert sorted(before) == ["Prediction.yml", "manifest.json", "model.onnx"]

    def refused(*_: Any) -> Any:
        raise export.ConfigError("the Fold's enter is no graph")

    monkeypatch.setattr(export, "_export_enters", refused)
    (tmp_path / "model.onnx").write_bytes(b"the last export's")
    with pytest.raises(export.ConfigError, match="is no graph"):
        export.export_prediction(tmp_path / "Prediction.yml", tmp_path, output_module="Head")
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before | {
        "model.onnx": b"the last export's"
    }


@pytest.mark.parametrize(
    ("dataset", "side", "factor", "traced"),
    [
        ({"Patch": None}, 0, 1, 64),
        ({"Patch": None}, 0, 64, 128),
        ({"Patch": {"patch_size": None}}, 0, 1, 64),
        ({}, 128, 1, 128),
        ({"Patch": {}}, 128, 1, 128),
    ],
)
def test_a_prediction_exports_the_window_konfai_binds_where_its_config_states_none(
    tmp_path, monkeypatch, dataset, side, factor, traced
):
    # `Patch: None`: KonfAI hands the model the case whole, a patch_size of 0 on every axis of the model's dimension,
    # traced on two pixels at least where the network is coarsest: a normalization takes no single one. A key left out
    # takes KonfAI's own window.
    from types import SimpleNamespace

    import konfai.export as export
    import konfai.network.network as network

    model = SimpleNamespace(
        train=lambda mode: None,
        named_forward=None,
        patch=None,
        dim=3,
        downsampling_factor=lambda: [factor] * 3,
        parameters=list,
    )
    monkeypatch.setattr(network, "ModelLoader", lambda _: SimpleNamespace(get_model=lambda **_: model))
    seen: dict[str, Any] = {}

    def exported(_model, out, examples, heads, **options):
        seen.update(examples=examples, **options)
        return Path(out) / "model.onnx", {}

    monkeypatch.setattr(export, "export_to_onnx", exported)
    monkeypatch.setattr(export, "_declared_classes", lambda classpath, section: {})
    config = {"Predictor": {"Model": {"classpath": "Probe", "Probe": {"in_channels": 1}}, "Dataset": dataset}}
    (tmp_path / "Prediction.yml").write_text(json.dumps(config))

    export.export_prediction(tmp_path / "Prediction.yml", tmp_path, output_module="Head")
    assert [tuple(example.shape) for example in seen["examples"]] == [(1, 1, *[traced] * 3)]
    assert seen["dynamic"] is (side == 0) and seen["patch_overlap"] == (None if side else [0, 0, 0])


def _imported_anew(monkeypatch, name: str) -> None:
    """The module ``name`` imported anew by the test and gone after it, as konfai-apps drops an app's modules: a
    ``delitem`` alone leaves the one the test imports to the next test that imports a module of that name."""
    monkeypatch.setitem(sys.modules, name, None)  # undone last: the name absent again
    monkeypatch.delitem(sys.modules, name)


def test_the_manifest_declares_the_classes_the_config_names_by_a_classpath(tmp_path, monkeypatch):
    # KonfAI Edge imports no class: the model's and each app stage's defaults and schema, keyed by classpath; KonfAI's
    # own stages (Clip) are typed by the config's schema, a repeated stage is declared once.
    from konfai.export import _declared_classes

    (tmp_path / "model.py").write_text(
        "from typing import Annotated, Literal\n"
        "class Net:\n"
        "    def __init__(self, depth: int = 3, mode: Annotated[Literal['fast', 'slow'], 'How it runs.'] = 'fast'):\n"
        "        pass\n"
        "class Crop:\n"
        "    def __init__(self, shape: list[int] = [8, 8]):\n"
        "        pass\n"
        "class Plain:\n"
        "    def __init__(self, gain: float = 2.0):\n"
        "        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _imported_anew(monkeypatch, "model")
    chain = {"Clip": {"min_value": 0}, "model:Crop": {"shape": [4, 4]}, "model:Crop#2": {}}
    section = {
        "Model": {
            "classpath": "model:Net",
            "Net": {"depth": 4, "scale": math.inf, "crop": "None", "optimizer": {"lr": 1}, "outputs_criterions": {}},
        },
        "Dataset": {"groups_src": {"CT": {"groups_dest": {"CT": {"transforms": chain}}}}},
        # a list chain names a stage bound with no argument by its bare name
        "outputs_dataset": {"Net:Head": {"OutputDataset": {"final_transforms": [{"model:Crop": None}, "model:Plain"]}}},
    }
    declared = _declared_classes("model:Net", section)
    assert declared["defaults"] == {
        "model:Net": {"depth": 3, "mode": "fast"},
        "model:Crop": {"shape": [8, 8]},
        "model:Plain": {"gain": 2.0},
    }
    # the arguments the exported graph holds: not what trains the model, nor what measures it
    assert declared["arguments"] == {"depth": 4, "scale": "inf", "crop": None}
    assert set(declared["schemas"]) == {"model:Net", "model:Crop", "model:Plain"}
    mode = declared["schemas"]["model:Net"]["properties"]["mode"]
    assert mode["enum"] == ["fast", "slow"] and mode["description"] == "How it runs."


def test_an_app_fold_s_enter_is_exported_as_a_graph_the_manifest_names(tmp_path, monkeypatch):
    # KonfAI Edge runs an app's own Fold from its extension, all but enter, which is a graph traced on the head's
    # channels with free spatial axes; a Fold that enters a patch as it comes needs none.
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import _export_enters
    from konfai.utils.errors import ConfigError

    (tmp_path / "fusion.py").write_text(
        "import torch\n"
        "from konfai.data.patching import Fold\n"
        "class Surest(Fold):\n"
        "    def __init__(self, ignore: list[int] | None = None):\n"
        "        super().__init__()\n"
        "        self.ignore = list(ignore or [])\n"
        "    def enter(self, patch):\n"
        "        patch = patch.clone()\n"
        "        patch[self.ignore] = 0\n"
        "        confidence, labels = patch.max(0, keepdim=True)\n"
        "        return torch.cat((labels.to(torch.uint8), (confidence * 255).round().to(torch.uint8)))\n"
        "    def fold(self, held, patch):\n"
        "        return patch\n"
        "class Plain(Fold):\n"
        "    def fold(self, held, patch):\n"
        "        return patch\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    _imported_anew(monkeypatch, "fusion")
    manifest = {"output_module": "Head", "output": {"channels": 4}}
    section = {
        "outputs_dataset": {
            "Head": {"OutputDataset": {"patch_combine": "fusion:Surest", "ignore": [1], "group": "SEG"}},
            "Other": {"OutputDataset": {"patch_combine": "fusion:Surest", "ignore": [2]}},
        }
    }
    entered = _export_enters(section, manifest, tmp_path, 3)
    assert entered == {
        "patch_combine": {
            "fusion:Surest": {
                "enter": "model.fusion.Surest.enter",
                "channels": 2,
                "dtype": "uint8",
                "per_model": False,
                "conditions": {"kept": [], "needed": []},
            }
        }
    }
    graph = onnx.load(str(tmp_path / "model.fusion.Surest.enter.onnx"))
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    x = torch.rand(1, 4, 5, 6, 7)
    expected = sys.modules["fusion"].Surest([1]).enter(x[0])[None].float().numpy()
    np.testing.assert_array_equal(session.run(None, {"input": x.numpy()})[0], expected)
    section["outputs_dataset"]["Head"]["OutputDataset"]["patch_combine"] = "fusion:Plain"
    assert _export_enters(section, manifest, tmp_path, 3) == {}
    section["outputs_dataset"]["Other"] = {"OutputDataset": {"patch_combine": "fusion:Surest", "ignore": [2]}}
    section["outputs_dataset"]["Head"]["OutputDataset"] |= {"patch_combine": "fusion:Surest"}
    manifest = {"outputs": [{"module": "Head", "channels": 4}, {"module": "Other", "channels": 4}]}
    with pytest.raises(ConfigError, match="with other arguments"):
        _export_enters(section, manifest, tmp_path, 3)
    # One graph is traced on one channel count: two heads of other channels cannot share it.
    section["outputs_dataset"]["Other"]["OutputDataset"]["ignore"] = [1]
    assert set(_export_enters(section, manifest, tmp_path, 3)["patch_combine"]) == {"fusion:Surest"}
    manifest["outputs"][1]["channels"] = 3
    with pytest.raises(ConfigError, match="on other channels"):
        _export_enters(section, manifest, tmp_path, 3)


def test_a_model_naming_sub_networks_exports_each_as_its_forward_calls_it_on_the_first_case(tmp_path, monkeypatch):
    # Model.graphs: KonfAI predicts the first case, the sub-network is exported as the forward called it, named in the
    # manifest's forward.graphs and holding the checkpoint's weights under its module's names.
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.data.patching import Fold
    from konfai.export import export_prediction
    from konfai.utils.errors import ConfigError

    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1))
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    volume = np.random.default_rng(0).normal(size=(2, 8, 8)).astype(np.float32)
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / "Raw" / "P000" / "CT.mha"))
    output = {"dataset_filename": "./Unused:mha", "group": "PRED", "same_as_group": "CT:CT", "reduction": "Mean"}
    # An app's Fold enters the patch the 2D model returns, without the singleton axis patch_size states.
    fusion = types.ModuleType("fusion")
    enters = {"enter": lambda self, patch: patch.max(0, keepdim=True).values, "fold": torch.maximum}
    fusion.Top = type("Top", (Fold,), enters)
    monkeypatch.setitem(sys.modules, "fusion", fusion)
    output["patch_combine"] = "fusion:Top"
    with api._registered_live_model(model) as token:
        live = {"token": token, "in_channels": 1, "dim": 2, "outputs_criterions": None, "ModelPatch": None}
        config = {
            "Predictor": {
                "Model": {"classpath": "konfai.api:live_model", "live_model": live, "graphs": ["Model:0"]},
                "Dataset": {
                    "groups_src": api._group_tree("CT", None, None),
                    "Patch": api._patch_tree([1, 8, 8], None, 0),
                    "dataset_filenames": ["./Raw:mha"],
                    "batch_size": 1,
                },
                "outputs_dataset": {"Model": {"OutputDataset": output}},
                "train_name": "GRAPHS",
            }
        }
        # The dataset's block in a file of its own, which the config includes.
        (tmp_path / "Dataset.yml").write_text(yaml.safe_dump(config["Predictor"].pop("Dataset")))
        (tmp_path / "Prediction.yml").write_text(yaml.safe_dump(config) + "  Dataset: !include Dataset.yml\n")
        checkpoint = api._live_checkpoint(model, tmp_path)
        # A manifest.json the export would write into or through is refused before any graph is written beside it.
        (tmp_path / "out" / "manifest.json").mkdir(parents=True)
        with pytest.raises(ConfigError, match="is a directory"):
            export_prediction("Prediction.yml", tmp_path / "out", checkpoint)
        assert [file.name for file in (tmp_path / "out").iterdir()] == ["manifest.json"]
        (tmp_path / "out" / "manifest.json").rmdir()
        path, manifest = export_prediction("Prediction.yml", tmp_path / "out", checkpoint)

    assert path == tmp_path / "out" / "manifest.json" and json.loads(path.read_text()) == manifest
    assert manifest["forward"]["graphs"] == {"Model:0": "model.Model.0"}
    assert manifest["parameters"] is True and manifest["forward"]["parameters"] == {"Model:0": True}
    assert manifest["output_module"] == "Model" and manifest["output"]["channels"] == 2
    # the model's arguments as KonfAI bound them, whatever the config leaves out
    assert manifest["arguments"].items() >= {"token": token, "in_channels": 1, "dim": 2, "ModelPatch": None}.items()
    enter = onnx.load(str(tmp_path / "out" / "model.fusion.Top.enter.onnx"))
    assert len(enter.graph.input[0].type.tensor_type.shape.dim) == 4
    graph = onnx.load(str(tmp_path / "out" / "model.Model.0.onnx"))
    assert {init.name for init in graph.graph.initializer} >= {"module.weight", "module.bias"}
    x = np.random.default_rng(1).normal(size=(1, 1, 8, 8)).astype(np.float32)
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    feed = {session.get_inputs()[0].name: x}
    np.testing.assert_allclose(session.run(None, feed)[0], model(torch.from_numpy(x)).detach().numpy(), atol=1e-5)
    assert sorted(file.name for file in tmp_path.iterdir()) == [
        "Dataset.yml",
        "Prediction.yml",
        "Raw",
        "live_model.pt",
        "out",
    ]


def test_the_manifest_of_a_forward_names_each_of_its_outputs(tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.export import export_prediction
    from konfai.network import network

    class Masked(network.Network):
        def __init__(self):
            super().__init__(in_channels=1, dim=2)
            self.add_module("Logits", torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1)))
            self.add_module("Mask", torch.nn.Conv2d(2, 1, 1))

    module = types.ModuleType("masked")
    module.Masked = Masked
    monkeypatch.setitem(sys.modules, "masked", module)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((2, 8, 8), np.float32)), str(tmp_path / "Raw" / "P000" / "CT.mha"))
    output = {"dataset_filename": "./Unused:mha", "same_as_group": "CT:CT", "reduction": "Mean"}
    config = {
        "Predictor": {
            "Model": {"classpath": "masked:Masked", "graphs": ["Logits:0"]},
            "Dataset": {
                "groups_src": api._group_tree("CT", None, None),
                "Patch": api._patch_tree([1, 8, 8], None, 0),
                "dataset_filenames": ["./Raw:mha"],
            },
            "outputs_dataset": {name: {"OutputDataset": output | {"group": name}} for name in ("Logits", "Mask")},
            "train_name": "OUTPUTS",
        }
    }
    (tmp_path / "Prediction.yml").write_text(yaml.safe_dump(config))
    torch.save({"Model": {"Masked": Masked().state_dict()}}, tmp_path / "masked.pt")
    _, manifest = export_prediction("Prediction.yml", tmp_path / "out", tmp_path / "masked.pt")
    assert manifest["output_module"] == ["Logits", "Mask"] and manifest["output"]["channels"] == 2
    assert [(o["name"], o["module"], o["channels"]) for o in manifest["outputs"]] == [
        ("output_0", "Logits", 2),
        ("output_1", "Mask", 1),
    ]


@pytest.mark.parametrize(("patch", "padded"), [({"size": [0, 0, 0]}, True), ({"size": None}, False), (None, False)])
def test_an_export_of_the_whole_case_names_the_multiples_a_run_pads_it_to_and_no_others(
    tmp_path, monkeypatch, patch, padded
):
    # KonfAI pads the case to the model's downsampling_factor() before its forward, which no graph of a sub-network
    # says, and pads nothing without a patch_size: the graph then takes the case at any size.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.export import export_prediction

    class Strided(torch.nn.Module):  # any size, whatever its strides
        def __init__(self):
            super().__init__()
            self.down = torch.nn.Conv3d(1, 2, (2, 4, 4), stride=(2, 4, 4), padding=(0, 2, 2))

        def forward(self, x):
            return torch.nn.functional.interpolate(self.down(x), size=x.shape[2:], mode="nearest")

    monkeypatch.chdir(tmp_path)
    model = Strided()
    seen = []
    model.down.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0].shape[2:]))
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((6, 9, 10), np.float32)), str(tmp_path / "Raw" / "P000" / "CT.mha"))
    output = {"dataset_filename": "./Unused:mha", "group": "PRED", "same_as_group": "CT:CT", "reduction": "Mean"}
    with api._registered_live_model(model) as token:
        live = {"token": token, "in_channels": 1, "dim": 3, "outputs_criterions": None, "ModelPatch": None}
        config = {
            "Predictor": {
                "Model": {"classpath": "konfai.api:live_model", "live_model": live},
                "Dataset": {
                    "groups_src": api._group_tree("CT", None, None),
                    "Patch": patch and api._patch_tree([0, 0, 0], None, 0) | {"patch_size": patch["size"]},
                    "dataset_filenames": ["./Raw:mha"],
                },
                "outputs_dataset": {"Model": {"OutputDataset": output}},
                "train_name": "GRAPHS",
            }
        }
        (tmp_path / "Prediction.yml").write_text(yaml.safe_dump(config))
        path, whole = export_prediction("Prediction.yml", tmp_path / "whole", patch_size=None if padded else [0, 0, 0])
        config["Predictor"]["Model"]["graphs"] = ["Model:down"]
        (tmp_path / "Prediction.yml").write_text(yaml.safe_dump(config))
        monkeypatch.setattr("konfai.network.network.MinimalModel.full_precision_outputs", True, raising=False)
        model.reads_on_host = padded
        seen.clear()
        _, manifest = export_prediction("Prediction.yml", tmp_path / "parts", api._live_checkpoint(model, tmp_path))
    # what a run keeps the outputs in, which no graph says
    assert manifest["full_precision_outputs"] is True and "full_precision_outputs" not in whole
    assert manifest["forward"].get("reads_on_host", False) is padded
    sizes = [axis.dim_param for axis in onnx.load(str(path)).graph.input[0].type.tensor_type.shape.dim[2:]]
    if padded:
        assert sizes == ["2*window2", "4*window3", "4*window4"]
        assert manifest["forward"]["multiples"] == [2, 4, 4] and seen[0] == (6, 12, 12)
    else:
        assert all(sizes) and not any("*" in size for size in sizes)
        assert "multiples" not in manifest["forward"] and seen[0] == (6, 9, 10)


def test_a_sub_network_s_graph_leaves_free_the_axes_its_trace_takes(tmp_path):
    # A convolution takes any batch and any window: its graph does too. A network reading a fixed number of voxels
    # keeps the window's size, which its graph's input states, rather than being refused.
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    def exported(decoder):
        model = _Decoding()
        model.decoder = decoder.eval()
        with captured_calls(model, ["decoder"]) as calls:
            model.decoder(torch.randn(1, 1, 8, 8))
        export_graphs(model, calls, tmp_path, "model", "CASE")
        return onnx.load(tmp_path / "model.decoder.onnx")

    convolution = torch.nn.Conv2d(1, 2, 3, padding=1)
    graph = exported(convolution)
    (handed,) = graph.graph.input
    assert [dim.HasField("dim_param") for dim in handed.type.tensor_type.shape.dim] == [True, False, True, True]
    x = np.random.default_rng(0).normal(size=(3, 1, 5, 7)).astype(np.float32)
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        want = convolution(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(session.run(None, {handed.name: x})[0], want, atol=1e-5)
    (handed,) = exported(torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(64, 2))).graph.input
    dims = handed.type.tensor_type.shape.dim
    assert dims[0].HasField("dim_param") and [dim.dim_value for dim in dims][2:] == [8, 8]


def test_a_sub_network_that_takes_no_other_size_is_exported_as_it_was_called(tmp_path):
    # A size looked up in a table takes no symbol (and the text it goes through none of torch's bytecode tracer, which
    # would fix it), and a statistic of the whole input no batch: every attempt at free axes fails, and the last one
    # must not find the axes torch marked free on the tensors the others were handed.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    class Looked(torch.nn.Module):
        def forward(self, x):
            return (x - x.mean()) * float({8: b"2.0"}[x.shape[-1]].decode().encode().hex()[:1])

    torch.manual_seed(0)  # the windows the check of the batch draws, far apart in their means
    model = _Decoding()
    model.decoder = Looked()
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.randn(1, 1, 8, 8))
    export_graphs(model, calls, tmp_path, "model", "CASE")
    (handed,) = onnx.load(tmp_path / "model.decoder.onnx").graph.input
    assert [dim.dim_value for dim in handed.type.tensor_type.shape.dim] == [1, 1, 8, 8]


def test_the_sub_networks_reading_another_part_s_weight_are_told(tmp_path):
    # Its graph holds that weight as a constant, the checkpoint's it was exported on: the bundle takes no other. A
    # weight of its own is named, and a constant of the code no weight.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    class Reads(torch.nn.Module):
        def __init__(self, weight) -> None:
            super().__init__()
            self.weight = [weight]  # in a list, no parameter of this module

        def forward(self, x):
            return x * self.weight[0]

    class Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((1, 2, 1, 1), 5.0))
            self.register_buffer("bank", torch.full((1, 2, 1, 1), 5.0))  # a moving average, which a checkpoint holds
            self.register_buffer("grid", torch.full((1, 2, 1, 1), 5.0), persistent=False)
            self.own = torch.nn.Conv2d(2, 2, 1)
            self.reads, self.code = Reads(self.weight), Reads(torch.full((1, 2, 1, 1), 5.0))
            self.kept, self.computed = Reads(self.bank), Reads(self.grid)

    model, parts = Model(), ["own", "reads", "code", "kept", "computed"]
    with captured_calls(model, parts) as calls:
        for part in parts:
            getattr(model, part)(torch.rand(1, 2, 8, 8))
    graphs, unnamed, _ = export_graphs(model, calls, tmp_path, "model", "CASE")
    assert list(graphs) == parts and unnamed == ["reads", "kept"]


def test_a_sub_network_reading_what_its_forward_set_on_it_is_refused(tmp_path):
    # Exported on its own, it holds what its __init__ set: the calls' answers tell what the forward left on it.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import PredictorError

    class Scaled(torch.nn.Module):
        scale = 1.0

        def forward(self, x):
            return x * self.scale

    run = _Decoding()
    run.decoder = Scaled()
    with captured_calls(run, ["decoder"]) as calls:
        run.decoder.scale = 3.0
        run.decoder(torch.rand(1, 1, 8, 8))
    model = _Decoding()
    model.decoder = Scaled()
    with pytest.raises(PredictorError, match=r"a call the model's forward made.*(?s:.*)what the forward sets on it"):
        export_graphs(model, calls, tmp_path, "model", "CASE")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("by", ["the forward", "a call before"])
def test_a_sub_network_that_answers_a_later_call_by_what_is_left_on_it_is_refused(by):
    # The first call finds it as it is exported: every other of the run is held to it too, of a form met or not.
    from konfai.export import captured_calls
    from konfai.utils.errors import PredictorError

    class Stepped(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight, self.step = torch.nn.Parameter(torch.ones(1)), 0

        def forward(self, x):
            answer = x * self.weight + self.step
            self.step += by == "a call before"
            return answer

    run, model = _Decoding(), _Decoding()
    run.decoder, model.decoder = Stepped(), Stepped()
    with captured_calls(run, ["decoder"], {"decoder": model.decoder}):
        run.decoder(torch.rand(1, 1, 8, 8))
        if by == "the forward":
            run.decoder.step = 1
        with pytest.raises(PredictorError, match=r"sets something on 'decoder'.*(?s:.*)what the forward sets on it"):
            run.decoder(torch.rand(1, 1, 8, 8))
    assert model.decoder.step == 0


def test_a_sub_network_that_writes_over_its_input_is_held_to_what_it_was_handed(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import captured_calls, export_graphs

    class Centered(torch.nn.Module):
        def forward(self, x):
            x -= x.mean()
            return x.mul_(3)

    run, model = _Decoding(), _Decoding()
    run.decoder, model.decoder = Centered(), Centered()
    handed = torch.rand(1, 1, 16, 16)
    with captured_calls(run, ["decoder"], {"decoder": model.decoder}) as calls:
        run.decoder(given := handed.clone())
        given.zero_()  # the forward's own, once the call is over
    torch.testing.assert_close(calls["decoder"][0]["tensors"][0], handed)
    assert export_graphs(model, calls, tmp_path, "model", "CASE")[0] == {"decoder": "model.decoder"}


@pytest.mark.parametrize("by", ["an attribute", "one more tensor", "noise"])
def test_a_sub_network_no_graph_answers_as_is_refused_by_name(by):
    from konfai.export import captured_calls
    from konfai.utils.errors import PredictorError

    class Told(torch.nn.Module):
        scale = 1

        def forward(self, x):
            if by == "one more tensor":
                return [x] * self.scale
            return x * self.scale if by == "an attribute" else x + torch.rand_like(x)

    run, model = _Decoding(), _Decoding()
    run.decoder, model.decoder = Told(), Told()
    run.decoder.scale = 2
    with captured_calls(run, ["decoder"], {"decoder": model.decoder}):
        with pytest.raises(PredictorError, match=r"sets something on 'decoder' before .* or 'decoder' draws at random"):
            run.decoder(torch.rand(1, 1, 8, 8))


def test_a_sub_network_called_at_two_sizes_a_branch_hangs_on_is_told_no_multiple(tmp_path):
    # KonfAI pads a case to the multiples of the network, never what a forward hands a part of it.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import PredictorError

    model = _Decoding()
    model.decoder = _Sized(lambda h, w: 3 if h % 16 else 2)
    with captured_calls(model, ["decoder"]) as calls:
        for height in (32, 64):
            model.decoder(torch.rand(1, 1, height, 32))
    with pytest.raises(PredictorError, match="answers for the sizes where") as refusal:
        export_graphs(model, calls, tmp_path, "model", "CASE")
    assert "downsampling_factor" not in str(refusal.value)


def test_a_codebook_a_checkpoint_holds_is_a_weight():
    # A persistent buffer with no parameter beside it: another checkpoint sets it, where the run loads one.
    from konfai.export import _holds_weights

    class Codebook(torch.nn.Module):
        def __init__(self, persistent: bool) -> None:
            super().__init__()
            self.register_buffer("codes", torch.rand(8, 4), persistent=persistent)

    assert _holds_weights(Codebook(True), loaded=True) and not _holds_weights(Codebook(True))
    assert not _holds_weights(Codebook(False), loaded=True) and _holds_weights(torch.nn.Conv2d(1, 1, 1))


def test_an_image_beside_channels_last_keeps_its_axes_free(tmp_path):
    # The channels of the tokens, which the trace fixes under a name of their own, are no size to try others of.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    class Prompted(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv, self.mix = torch.nn.Conv2d(1, 8, 3, padding=1), torch.nn.Linear(6, 8)

        def forward(self, x, tokens):  # [B, N, C]
            return self.conv(x) + self.mix(tokens).mean(1)[..., None, None]

    model = _Decoding()
    model.decoder = Prompted().eval()
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, 32, 24), torch.rand(1, 5, 6))
    export_graphs(model, calls, tmp_path, "model", "CASE")
    image, _ = onnx.load(tmp_path / "model.decoder.onnx").graph.input
    assert [dim.HasField("dim_param") for dim in image.type.tensor_type.shape.dim] == [True, False, True, True]


def test_a_graph_off_torch_on_a_call_the_forward_made_is_refused(tmp_path):
    # No axis left free: the calls alone tell the graph is not the sub-network.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import PredictorError

    class Compiled(torch.nn.Module):
        def forward(self, x):
            return x * 3 if torch.compiler.is_compiling() else x * 2

    model = _Decoding()
    model.decoder = Compiled()
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 2, 3))
    with pytest.raises(PredictorError, match=r"a call the model's forward made.*otherwise than torch"):
        export_graphs(model, calls, tmp_path, "model", "CASE")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("handed", [torch.rand, torch.zeros], ids=["values", "zeros"])
@pytest.mark.parametrize("odd", [False, True], ids=["many", "odd"])
def test_a_graph_off_torch_past_the_calls_the_forward_made_is_not_written(tmp_path, odd, handed):
    # The forward called it on 2 and 4 points: a run may hand it any number, and the graph holds the branch these take.
    # Zeros (a condition's first call) hide the other branch, not that the graph is off torch near them.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs
    from konfai.utils.errors import PredictorError

    class Branched(torch.nn.Module):
        def forward(self, x):
            return x * 2 if (x.shape[1] % 2 if odd else x.shape[1] > 10) else x * 3

    model = _Decoding()
    model.decoder = Branched()
    with captured_calls(model, ["decoder"]) as calls:
        for n in (2, 4):
            model.decoder(handed(1, n, 3))
    with pytest.raises(PredictorError, match="answers"):
        export_graphs(model, calls, tmp_path, "model", "CASE")
    assert not list(tmp_path.iterdir())


def test_a_choice_that_falls_on_a_near_tie_of_a_smooth_input_alone_refuses_no_graph(tmp_path):
    # The better of two channels by scores near 1e-9 on the smooth input, which ONNX Runtime's sigmoid rounds to one
    # value: the graph is compared near what the forward hands it, where the best one is clear.
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    class Best(torch.nn.Module):
        def forward(self, x):  # [1, 2, N]
            scores = torch.sigmoid(-20 - 4 * x.mean(2))
            return x.gather(1, scores.argmax(1).view(1, 1, 1).expand(-1, -1, x.shape[2]))

    model = _Decoding()
    model.decoder = Best()
    given = [torch.rand(1, 2, n) - 5 - torch.tensor([0.0, 1.0]).view(1, 2, 1) for n in (3, 5)]
    with captured_calls(model, ["decoder"]) as calls:
        for x in given:
            model.decoder(x)
    export_graphs(model, calls, tmp_path, "model", "CASE")
    session = ort.InferenceSession(str(tmp_path / "model.decoder.onnx"), providers=["CPUExecutionProvider"])
    for x in (*given, given[0][..., :2]):
        np.testing.assert_allclose(session.run(None, {session.get_inputs()[0].name: x.numpy()})[0], Best()(x).numpy())


@pytest.mark.parametrize("batch", [True, False])
def test_a_graph_of_one_size_is_held_to_torch_at_that_size(tmp_path, batch):
    # The trace takes another branch than torch's run: at its own size too the graph is not the forward.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx
    from konfai.utils.errors import PredictorError

    class Compiled(_Head):
        def forward(self, x):
            return x * 3 if torch.compiler.is_compiling() else x * 2

    with pytest.raises(PredictorError, match="it is not the forward"):
        export_to_onnx(Compiled(), tmp_path, torch.zeros(1, 1, 8, 8), ["head"], batch=batch)
    assert not list(tmp_path.iterdir())


class _Padded(torch.nn.Module):  # an odd width padded to even
    def forward(self, x):
        return (torch.nn.functional.pad(x, (0, 1)) if x.shape[-1] % 2 else x) * 2


class _Taller(torch.nn.Module):  # a branch on the order of two extents
    def forward(self, x):
        return x * 2 if x.shape[-2] > x.shape[-1] else x * 3


@pytest.mark.parametrize("network", [_Padded, _Taller])
@pytest.mark.parametrize("size", [(8, 6), (64, 48), (7, 5)])
def test_a_sub_network_branching_on_its_image_s_size_keeps_the_size_it_was_called_with(tmp_path, caplog, network, size):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    model = _Decoding()
    model.decoder = network()
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, *size))
    with caplog.at_level("WARNING", "konfai.export"):
        export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
    height = "any" if network is _Padded else size[0]  # the size the branch hangs on alone
    assert f"takes an image of {height} x {size[1]} alone" in caplog.text
    # the forward may resize each case itself, so neither every case is refused nor a patch asked for
    assert "will be refused. [Predictor] The graph" in caplog.text and "patch_size" not in caplog.text
    graph = onnx.load(tmp_path / "model.decoder.onnx")
    session = ort.InferenceSession(graph.SerializeToString(), providers=["CPUExecutionProvider"])
    for h, w in ((size[0] + 1, size[1] + 1), (size[1], size[0]), (size[0], size[1] + 1)):
        x = np.random.default_rng(0).random((1, 1, h, w), np.float32)
        try:
            (got,) = session.run(None, {session.get_inputs()[0].name: x})
        except Exception:  # a size the graph refuses is no wrong answer
            continue
        np.testing.assert_allclose(got, model.decoder(torch.from_numpy(x)).numpy(), rtol=1e-6)


@pytest.mark.parametrize("handed", [(8, 6), tuple(np.array([8, 6])), torch.Size([8, 6]), True], ids=str)
def test_a_sub_network_handed_what_hangs_on_a_size_keeps_the_size_it_was_called_with(tmp_path, caplog, handed):
    # A size, or a branch on it, is a constant of the graph: on another image it would still be this one's.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    class Resampled(torch.nn.Module):
        def forward(self, x, size):
            if size is True:
                return x * 2
            return torch.nn.functional.interpolate(x, size=[int(side) for side in size])

    model = _Decoding()
    model.decoder = Resampled()
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, 8, 6), handed)
    with caplog.at_level("WARNING", "konfai.export"):
        export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
    (handed,) = onnx.load(tmp_path / "model.decoder.onnx").graph.input
    assert [dim.dim_value for dim in handed.type.tensor_type.shape.dim][2:] == [8, 6]
    assert "takes an image of 8 x 6 alone" in caplog.text


def test_a_size_torch_refuses_does_not_fix_the_axes_of_a_sub_network(tmp_path, caplog):
    # An encoder-decoder whose skip connection holds on even sizes alone: the odd ones it is checked on say nothing of
    # its graph, which stays free.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai.export import captured_calls, export_graphs

    class Skipped(torch.nn.Module):
        def forward(self, x):
            return x + torch.nn.functional.interpolate(torch.nn.functional.avg_pool2d(x, 2), scale_factor=2.0)

    model = _Decoding()
    model.decoder = Skipped()
    with pytest.raises(RuntimeError):
        model.decoder(torch.rand(1, 1, 16, 13))
    with captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, 16, 12))
    with caplog.at_level("WARNING", "konfai.export"):
        export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
    (handed,) = onnx.load(tmp_path / "model.decoder.onnx").graph.input
    assert all(dim.HasField("dim_param") for dim in handed.type.tensor_type.shape.dim[2:])
    assert "takes an image" not in caplog.text


@pytest.mark.parametrize(
    ("answer", "same"),
    [
        ("ties", True),
        ("one", True),
        ("threshold", True),
        ("some", False),
        ("backwards", False),
        ("longer", False),
        ("unpaired", False),
        ("infinite", False),
        ("alone", False),
        ("fixed", False),
        ("raster", False),
        ("quantile", False),
        ("thresholds", False),
        ("centered", False),
    ],
)
def test_a_list_of_points_holds_to_torch_s_in_any_order(tmp_path, caplog, monkeypatch, answer, same):
    # A detector ranks its points by score, and ONNX Runtime and torch order equal scores each its own way. A list a
    # TopK ranks, as long as the values decide, holds to torch's in any order of equal scores, its outputs of one length
    # row by row together, but for one row, which a warning counts. A list a threshold alone keeps holds to torch's
    # order. ``answer``: what the graph gives beside the rows of equal scores reversed.
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai import export
    from konfai.utils.errors import PredictorError

    class Detector(torch.nn.Module):
        def forward(self, x):
            score = x[0, 0].flatten()
            # a ranking's values order nothing
            if answer in ("threshold", "raster", "quantile", "thresholds", "centered"):
                least = {"quantile": score.quantile(0.5), "thresholds": score[:20].topk(1).values / 2}.get(answer, 0.5)
                score = score - score.quantile(0.5) if answer == "centered" else score
                kept = (score > (0 if answer == "centered" else least)).nonzero()[:, 0]
                best = score[kept]
            else:
                best, kept = score.topk(200 if answer == "fixed" else score.shape[0])
                held = best > (0.9 if answer == "alone" else 0.5)
                best, kept = (best, kept) if answer == "fixed" else (best[held], kept[held])
            row = torch.div(kept, x.shape[-1], rounding_mode="floor")
            points = torch.stack([row, kept - row * x.shape[-1]], 1).to(x.dtype)
            return points, best / (best < 0.99) if answer == "infinite" else best

    class Other(ort.InferenceSession):
        def run(self, *args):
            points, scores = super().run(*args)
            order = np.lexsort((-np.arange(len(scores)), -scores))
            order = {"backwards": order[::-1], "threshold": np.delete(np.arange(len(scores)), 7)}.get(answer, order)
            points, scores = points[order], scores[order]
            if answer in ("one", "some", "alone", "infinite"):
                points[: {"some": 3, "infinite": len(points)}.get(answer, 1)] += 40
            elif answer == "longer":
                points, scores = (np.concatenate([side, side[:9]]) for side in (points, scores))
            return [np.roll(points, 50, 0) if answer == "unpaired" else points, scores]

    monkeypatch.setattr(ort, "InferenceSession", Other)
    model = _Decoding()
    model.decoder = Detector()
    order = torch.randperm(800, generator=torch.Generator().manual_seed(0))
    x = ((torch.linspace(0, 1, 800)[order] * 20).round() / 20).reshape(1, 1, 40, 20)
    with export.captured_calls(model, ["decoder"]) as calls:
        model.decoder(x)
    if not same:
        with pytest.raises(PredictorError, match="otherwise than torch"):
            export.export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
        return
    with caplog.at_level("WARNING", "konfai.export"):
        export.export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
    assert f"{int(answer != 'ties')} of the 380 rows of a list differ" in caplog.text


@pytest.mark.parametrize(
    ("want", "got", "apart"),
    [
        ([1, 1, 2, 3, 2], [1, 1, 3, 2, 2], 0),
        ([1, 1, 2, 2, 3], [1, 2, 3, 3, 3], 2),
        ([1, 1, 2, 2], [2, 2, 1, 1], 0),
        ([1, 1, 2, 2], [1, 1, 1, 2, 2], 1),
        ([1, 2, 3], [3, 1], 1),
        ([1], [], 1),
        ([[1, 2], [3, 4], [5, 6]], [[1, 2, 3], [4, 5, 6]], 3),
        (np.zeros((0, 2)), np.zeros((0, 3)), 1),
        ([20000, 7], [7, 20001], 1),
        ([[0.0625] * 256], [[0.0626] * 256], 1),
    ],
)
def test_the_rows_of_a_list_are_matched_once(want, got, apart):
    # Classes repeat: each of the graph's rows answers for one of torch's, and rows of another width for none.
    from konfai.export import _rows_apart

    assert _rows_apart([(np.array(want), np.array(got))]) == apart


@pytest.mark.parametrize(
    ("got", "apart"),
    [
        ([1, 2, 1, 3, 3], 1),
        ([1, 2, 1, 3, 3, 5, 4], 1),
        ([1, 2, 6, 1, 3, 3, 4], 1),
        ([2, 1, 1, 3, 3, 4], 1),
        ([4, 3, 3, 1, 2, 1], 5),
    ],
)
def test_the_rows_a_threshold_keeps_hold_torch_s_order(got, apart):
    from konfai.export import _rows_apart

    assert _rows_apart([(np.array([1, 2, 1, 3, 3, 4]), np.array(got))], ranked=False) == apart


def test_a_detector_that_orders_its_points_apart_keeps_its_axes_free(tmp_path, caplog, monkeypatch):
    # The other sizes the axes are checked on hold the list the same way.
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from konfai import export

    class Detector(torch.nn.Module):
        def forward(self, x):
            score = x[0, 0].flatten()
            order = score.topk(score.shape[0]).indices
            return order[score[order] > 0.5]

    class Reversed(ort.InferenceSession):
        def run(self, *args):
            return [output[::-1] for output in super().run(*args)]

    monkeypatch.setattr(ort, "InferenceSession", Reversed)
    model = _Decoding()
    model.decoder = Detector()
    with export.captured_calls(model, ["decoder"]) as calls:
        model.decoder(torch.rand(1, 1, 20, 14))
    with caplog.at_level("WARNING", "konfai.export"):
        export.export_graphs(model, calls, tmp_path, "model", "CASE", whole=True)
    (handed,) = onnx.load(tmp_path / "model.decoder.onnx").graph.input
    assert all(dim.HasField("dim_param") for dim in handed.type.tensor_type.shape.dim[2:])
    assert "takes an image" not in caplog.text


def test_the_sub_networks_are_exported_on_the_cases_that_call_them(tmp_path, monkeypatch):
    # A branch of the forward a later case takes alone: KonfAI predicts the cases until each sub-network was called,
    # and refuses by name one no case calls.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.export import export_prediction
    from konfai.utils.errors import ConfigError

    class Gated(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head, self.bright, self.never = (torch.nn.Conv2d(c, 2, 1) for c in (1, 2, 2))

        def forward(self, x):
            y = self.head(x)
            return self.bright(y) if x.mean() > 100 else y

    monkeypatch.chdir(tmp_path)
    for case, offset in (("P000", 0.0), ("P001", 1000.0)):
        (tmp_path / "Raw" / case).mkdir(parents=True)
        volume = np.random.default_rng(0).normal(size=(2, 8, 8)).astype(np.float32) + offset
        sitk.WriteImage(sitk.GetImageFromArray(volume), str(tmp_path / "Raw" / case / "CT.mha"))
    model = Gated()
    output = {"dataset_filename": "./Unused:mha", "group": "PRED", "same_as_group": "CT:CT", "reduction": "Mean"}
    with api._registered_live_model(model) as token:
        live = {"token": token, "in_channels": 1, "dim": 2, "outputs_criterions": None, "ModelPatch": None}

        def export(graphs):
            config = {
                "Predictor": {
                    "Model": {"classpath": "konfai.api:live_model", "live_model": live, "graphs": graphs},
                    "Dataset": {
                        "groups_src": api._group_tree("CT", None, None),
                        "Patch": api._patch_tree([1, 8, 8], None, 0),
                        "dataset_filenames": ["./Raw:mha"],
                        "batch_size": 1,
                    },
                    "outputs_dataset": {"Model": {"OutputDataset": output}},
                    "train_name": "GRAPHS",
                }
            }
            (tmp_path / "Prediction.yml").write_text(yaml.safe_dump(config))
            return export_prediction("Prediction.yml", tmp_path / "out", api._live_checkpoint(model, tmp_path))

        _, manifest = export(["Model:bright"])
        assert manifest["forward"]["graphs"] == {"Model:bright": "model.Model.bright"}
        with pytest.raises(
            ConfigError, match=r"'Model:never', which .* none of the cases KonfAI predicted \(P000, P001\)"
        ):
            export(["Model:never"])


def test_every_weight_stays_an_initializer_named_after_its_parameter(tmp_path):
    # A runtime hands another checkpoint's weights to the graph by name (KonfAI Edge's net.<key>): neither a weight read
    # through a view nor a BatchNorm's statistics is folded into an unnamed constant.
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_to_onnx
    from konfai.network.network import Network

    class Scale(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.rand(2))

        def forward(self, x):
            return x * self.weight.view(1, 2, 1, 1)

    class Viewed(Network):
        def __init__(self) -> None:
            super().__init__(in_channels=1, dim=2)
            self.add_module("Conv", torch.nn.Conv2d(1, 2, 3, padding=1))
            self.add_module("Norm", torch.nn.BatchNorm2d(2))
            self.add_module("Scale", Scale())

    model = Viewed().eval()
    onnx_path, _ = export_to_onnx(model, tmp_path, (torch.rand(1, 1, 8, 8),), dynamic=True)
    names = {init.name for init in onnx.load(str(onnx_path)).graph.initializer}
    floats = {f"net.{key}" for key, value in model.state_dict().items() if value.is_floating_point()}
    assert floats <= names, floats - names
