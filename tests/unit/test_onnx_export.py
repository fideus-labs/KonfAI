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


def test_fold_pre_bakes_a_custom_pointwise_op_into_the_graph(tmp_path):
    # A custom pointwise transform the runtime has no primitive for is folded into the ONNX graph.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.export import _NamedHead, export_to_onnx, select_inference_head
    from konfai.models.python.segmentation.UNet import UNet

    model = UNet(dim=2, channels=[1, 8, 16], nb_class=2).eval()
    example = torch.randn(1, 1, 64, 64)

    def custom(t):  # an arbitrary pointwise op, outside the curated op registry
        return torch.clamp(t, -0.5, 0.5) * 2.0 + 1.0

    head = select_inference_head(model, example)
    onnx_path, _ = export_to_onnx(model, tmp_path, example, [head], fold_pre=[custom])

    with torch.no_grad():
        reference = _NamedHead(model, [head], fold_pre=[custom])(example).numpy()  # custom -> model head
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    produced = session.run(None, {"input": example.numpy().astype(np.float32)})[0]

    assert produced.shape == reference.shape
    assert float(np.mean(np.abs(produced - reference))) < 1e-4  # the custom op is baked in the graph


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


@pytest.mark.parametrize(("blend", "version"), [("Gaussian", 5), ("GaussianFloat16", 6), ("fusion:Surest", 6)])
def test_a_float16_blend_is_written_at_the_manifest_version_that_carries_it(tmp_path, blend, version):
    # A runtime reading version 5 alone refuses a GaussianFloat16 blend, or a patch combine of an app's extension,
    # rather than blend it as Cosinus.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")

    from konfai.export import export_to_onnx

    class Head(torch.nn.Module):
        def named_forward(self, x):
            yield "head", torch.tanh(x)

    _, manifest = export_to_onnx(Head(), tmp_path, torch.randn(1, 1, 16, 16), ["head"], extra_manifest={"blend": blend})
    assert manifest["konfai_edge_manifest"] == version


class _Head(torch.nn.Module):
    """``forward`` as the one head of a routed graph."""

    def named_forward(self, x):
        yield "head", self.forward(x)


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
    with pytest.raises(PredictorError, match="answers for the example's shape alone"):
        export_to_onnx(_Fixed().eval(), tmp_path / "fixed", example, ["head"], dynamic=True)
    # Traced on 12 voxels along x, under its floor of 32, which torch takes past.
    with pytest.raises(PredictorError, match=r"at most 31 voxels.*answers for the example's shape alone"):
        export_to_onnx(Floored().eval(), tmp_path / "floored", example, ["head"], dynamic=True)
    # Checked on a smooth input, against the gap at the example's own shape: a hard decision is not a fixed shape.
    export_to_onnx(Decided().eval(), tmp_path / "decided", example, ["head"], dynamic=True)


class _Down(_Head):  # an encoder-decoder whose skip connection holds where each axis divides by 2
    def __init__(self) -> None:
        super().__init__()
        self.down = torch.nn.Conv3d(1, 2, 3, stride=2, padding=1)
        self.up = torch.nn.ConvTranspose3d(2, 1, 2, stride=2)

    def forward(self, x):
        return torch.cat([x, self.up(self.down(x))], 1)

    def downsampling_factor(self):
        return [2, 2, 2]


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


def test_layers_export_as_one_graph_named_by_them_after_the_steps_konfai_runs_before(tmp_path):
    # Every output of the network from one forward, each named by its layer. The graph runs the chain's tail of
    # intensity steps on the [min, max, mean, std] of what it receives; every step before, in KonfAI's order, is the
    # consumer's: a clip before a resample stays before it, and a step measuring the case past another goes first.
    pytest.importorskip("onnxscript")
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import _held_tail, export_layers

    model, example = _Pyramid().eval(), torch.randn(1, 1, 8, 8, 8) * 100 + 40
    steps = [
        {"op": "cast", "dtype": "float32"},
        {"op": "canonical"},
        {"op": "clip", "min_value": -50.0, "max_value": 90.0},
        {"op": "resample"},
        {"op": "standardize"},
        {"op": "clip", "min_value": -1.5, "max_value": 0.5},
    ]
    path = tmp_path / "layers.onnx"
    assert export_layers(model, path, example, preprocessing=steps) == (steps[:4], [2, 2, 2])
    graph = onnx.load(str(path)).graph
    assert [i.name for i in graph.input] == ["x", "stats"]
    assert [o.name for o in graph.output] == ["stem", "down", "tail"]
    x = torch.randn(1, 1, 6, 10, 12) * 100 + 40  # another size, in the network's multiples
    stats = torch.stack([x.min(), x.max(), x.mean(), x.std()])
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"x": x.numpy(), "stats": stats.numpy()}
    )
    with torch.no_grad():
        want = dict(model.named_forward(((x - stats[2]) / stats[3]).clamp(-1.5, 0.5)))
    for value, layer in zip(got, ["stem", "down", "tail"], strict=True):
        np.testing.assert_allclose(value, want[layer].numpy(), atol=1e-5)
    measured_past_a_clip = [{"op": "resample"}, {"op": "clip", "max_value": 90.0}, {"op": "normalize"}]
    assert _held_tail(measured_past_a_clip) == 2
    assert _held_tail([{"op": "standardize", "nonzero": True}]) == 1
    assert _held_tail([{"op": "standardize"}, {"op": "cast", "dtype": "int16"}]) == 2
    assert _held_tail([{"op": "normalize"}, {"op": "cast", "dtype": "float32", "round": True}]) == 2
    half = [{"op": "standardize"}, {"op": "cast", "dtype": "float16"}, {"op": "cast", "dtype": "float32"}]
    assert _held_tail(half) == 2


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
    assert export_layers(model, path, torch.randn(1, 1, 6, 8, 8), extend_slice=extend) == ([], [1, 2, 2])
    # its slices are cut at ends computed from x's shape: evaluated on x of that shape
    assert receptive_fields(path, shape=[1, 1, 6, 8, 8]) == {"conv": [extend + 1, 3, 3], "down": [extend + 1, 5, 5]}
    x = torch.randn(1, 1, 5, 8, 12)  # another size
    stats = torch.stack([x.min(), x.max(), x.mean(), x.std()])
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        None, {"x": x.numpy(), "stats": stats.numpy()}
    )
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
    assert export_layers(_Cascade().eval(), tmp_path / "cascade.onnx", torch.randn(1, 1, 16, 16, 16)) == ([], [1, 1, 1])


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
        # in training, the batch's own statistics
        ([("BatchNormalization", ["x", "unit", "unit", "unit", "unit"], ["y"])], 18),
    ],
)
def test_a_value_reading_x_at_any_distance_has_no_field(nodes, opset):
    pytest.importorskip("onnx")
    from konfai.export import receptive_fields
    from onnx import TensorProto, helper, numpy_helper

    constants = {"two": [2], "three": [3], "five": [5], "six": [6], "extents": [1, 1, 20], "pads": [0, 0, 1, 0, 0, 1]}
    constants |= {"zero": [0], "single": [1], "twenty": [20], "both": [1, 2]}
    mean = helper.make_tensor_value_info("mean", TensorProto.FLOAT, None)
    branch = helper.make_graph([helper.make_node("ReduceMean", ["x", "two"], ["mean"])], "branch", [], [mean])
    attributes = {
        "BatchNormalization": {"training_mode": 1},
        "Cast": {"to": TensorProto.INT64},
        "Concat": {"axis": 0},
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
    with pytest.raises(PredictorError, match="answers for the example's shape alone"):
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

    check, nested = export._check_free_axes, []

    def checked(*args):
        if not nested:
            nested.append(True)
            export.export_to_onnx(_Conv().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
        return check(*args)

    monkeypatch.setattr(export, "_check_free_axes", checked)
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

    with pytest.raises(PredictorError, match="at the example's own shape"):
        export_to_onnx(Off().eval(), tmp_path / "off", torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)
    export_to_onnx(Large().eval(), tmp_path / "large", torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)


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

    with pytest.raises(PredictorError, match=r"8 voxels or more.*answers for the example's shape alone"):
        export_to_onnx(Below().eval(), tmp_path, torch.randn(1, 1, 8, 10, 12), ["head"], dynamic=True)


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

    with pytest.raises(PredictorError, match=r"tied.*answers for the example's shape alone"):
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
    with pytest.raises(PredictorError, match=r"tied.*answers for the example's shape alone"):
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
            return x.reshape(1, 1, 1, 1) * 2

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

    with pytest.raises(PredictorError, match="answers for the example's shape alone"):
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
            yield "head", inputs[0] + sum(x.mean() for x in inputs[1:])

    examples = tuple(torch.randn(1, 1, 8, 8, 8) for _ in range(4))
    export_to_onnx(Means().eval(), tmp_path, examples, ["head"], input_group=["A", "B", "C", "D"], dynamic=True)
    assert max(seen) <= 4**3 * 8**3, max(seen)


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
            return x.reshape(1, 1, 64, 64) * 2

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
    [(sizes, values)] = held
    assert [str(size) for size in sizes[1][2:]] == [str(symbol) for symbol in values] and set(values.values()) == {32}


def test_every_size_the_trace_holds_is_one_the_checks_move() -> None:
    # A free axis an exporter fixed (an int, or a symbol of one value as torch 2.5 holds it, where 2.12 keeps a symbol
    # its guards hold at one value) gets a symbol of its own, so the shapes checked move it and the graph is seen to
    # refuse them. A size held as an expression of a symbol no input holds alone (2*s + 1) moves with that symbol,
    # valued as the trace holds it.
    from types import SimpleNamespace

    import sympy
    from konfai.export import _traced_sizes
    from torch._dynamo.source import ConstantSource
    from torch.fx.experimental.sym_node import SymNode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    env = ShapeEnv()
    symbol = env.create_symintnode(env.create_symbol(32, ConstantSource("s")), hint=32)
    fixed = torch.SymInt(SymNode(sympy.Integer(10), env, int, 10))
    shape = (1, 1, 10, fixed, 2 * symbol + 1)
    node = SimpleNamespace(op="placeholder", name="x", meta={"val": SimpleNamespace(shape=shape)})
    traced = SimpleNamespace(graph_signature=SimpleNamespace(user_inputs=["x"]), graph=SimpleNamespace(nodes=[node]))
    sizes, values = _traced_sizes(traced, [[1, 1, 10, 10, 65]], 2)
    assert sizes[0][:2] == [1, 1] and values == {sizes[0][2]: 10, sizes[0][3]: 10, symbol.node.expr: 32}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_a_model_on_a_device_is_checked_on_that_device(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")  # the check of the free axes runs the graph
    from konfai.export import export_to_onnx

    example = torch.randn(1, 1, 8, 10, 12, device="cuda")
    export_to_onnx(_Conv().cuda().eval(), tmp_path, example, ["head"], dynamic=True)


def test_a_cast_of_floats_to_integers_is_found_in_a_branch_of_the_graph(tmp_path):
    # An If holds its branches as graphs of their own: a cast in one is one of the graph's.
    onnx = pytest.importorskip("onnx")
    from konfai.export import floats_cast_to_integers
    from onnx import TensorProto, helper

    def branch(name: str, op: str) -> Any:
        node = helper.make_node(op, ["x"], [f"{name}_y"], **({"to": TensorProto.INT32} if op == "Cast" else {}))
        dtype = TensorProto.INT32 if op == "Cast" else TensorProto.FLOAT
        return helper.make_graph([node], name, [], [helper.make_tensor_value_info(f"{name}_y", dtype, [1])])

    then, otherwise = branch("then", "Cast"), branch("otherwise", "Identity")
    node = helper.make_node("If", ["cond"], ["y"], then_branch=then, else_branch=otherwise)
    graph = helper.make_graph(
        [node],
        "branched",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
        ],
        [helper.make_tensor_value_info("y", TensorProto.UNDEFINED, None)],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), tmp_path / "branched.onnx")
    assert floats_cast_to_integers(tmp_path / "branched.onnx") == ["int32"]


def test_a_cast_in_a_branch_is_read_in_that_branch_s_names(tmp_path):
    # Two branches name a value v of their own, a float in one and an integer in the other, which is read last: each
    # cast is read in its branch, and the float one is found.
    onnx = pytest.importorskip("onnx")
    from konfai.export import floats_cast_to_integers
    from onnx import TensorProto, helper

    def branch(name: str, source: str, dtype: int) -> Any:
        nodes = [
            helper.make_node("Identity", [source], ["v"]),
            helper.make_node("Cast", ["v"], [f"{name}_y"], to=TensorProto.INT32),
        ]
        values = [helper.make_tensor_value_info("v", dtype, [1])]
        return helper.make_graph(
            nodes, name, [], [helper.make_tensor_value_info(f"{name}_y", TensorProto.INT32, [1])], value_info=values
        )

    node = helper.make_node(
        "If",
        ["cond"],
        ["y"],
        then_branch=branch("then", "n", TensorProto.INT32),
        else_branch=branch("otherwise", "x", TensorProto.FLOAT),
    )
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("n", TensorProto.INT32, [1]),
        helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
    ]
    graph = helper.make_graph([node], "scoped", inputs, [helper.make_tensor_value_info("y", TensorProto.INT32, [1])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)]), tmp_path / "scoped.onnx")
    assert floats_cast_to_integers(tmp_path / "scoped.onnx") == ["int32"]


def test_a_case_statistic_s_graphs_land_in_folders_made_for_both_before_either_is_written(tmp_path):
    # The finish graph's folder does not exist: it is made with the partial's before either graph is written, so the
    # partial replaces the previous one only where the finish lands too.
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    from konfai.export import export_case_statistic

    class Mean:
        halo = 0

        def partial(self, block):
            return torch.stack([block.sum(), torch.ones_like(block).sum()])

        def finish(self, total):
            return total[0] / total[1]

    export_case_statistic(Mean(), tmp_path / "partial.onnx", tmp_path / "graphs" / "finish.onnx", rank=3)
    assert (tmp_path / "partial.onnx").is_file() and (tmp_path / "graphs" / "finish.onnx").is_file()


def test_a_case_statistic_is_traced_past_its_halo_and_checked_on_every_spatial_axis(tmp_path):
    # Its partial takes ``[1, *spatial]``, the region and ``halo`` voxels on both sides: a 9-voxel stencil (halo 4)
    # has a region to trace on, and a partial right on the first spatial axis 48 voxels longer and wrong on it twice as
    # long is refused, on an input that varies along that axis (a mean is the same over a replicated edge otherwise).
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")

    from konfai.export import export_case_statistic
    from konfai.utils.errors import PredictorError

    class Peak:  # the mean of each region voxel's 9-voxel box maximum
        halo = 4

        def partial(self, block):
            peak = torch.nn.functional.max_pool3d(block[None], 9, stride=1)
            return torch.stack([peak.sum(), torch.ones_like(peak).sum()])

        def finish(self, total):
            return total[0] / total[1]

    class Floored(
        Peak
    ):  # replicates the first axis' edge up to 60 voxels in a branch on its size, which the export keeps
        halo = 0

        def partial(self, block):
            if block.shape[1] < 60:
                block = torch.nn.functional.pad(block[None], (0, 0, 0, 0, 0, 60 - block.shape[1]), "replicate")[0]
            return torch.stack([block.mean(), block.new_ones(())])

    partial, finish = tmp_path / "partial.onnx", tmp_path / "finish.onnx"
    export_case_statistic(Peak(), partial, finish, rank=3)
    block = torch.from_numpy(np.random.default_rng(0).random((1, 11, 14, 12)))
    got = ort.InferenceSession(str(partial), providers=["CPUExecutionProvider"]).run(None, {"block": block.numpy()})[0]
    np.testing.assert_allclose(got, Peak().partial(block).numpy(), rtol=1e-12)
    with pytest.raises(PredictorError, match="answers for the example's shape alone"):
        export_case_statistic(Floored(), partial, finish, rank=3)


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
    assert manifest["reads"] == [{"group": "MASK", "channels": 1, "preprocessing": []}]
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
    with pytest.raises(PredictorError, match=r"ModelPatch of Inner .* head 'Post'"):
        export_to_onnx(gated, tmp_path / "gated", example)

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


def test_a_free_graph_is_checked_with_its_normalizations_summed_in_float64():
    # ONNX Runtime's CPU InstanceNormalization sums a channel in float32: on an offset activation of a million voxels it
    # lands far from torch, the rewrite the free-axes check runs lands within torch's own rounding, its values named
    # apart from the graph's own (an input named as its first choice would be).
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from konfai.export import _stable_instance_norms
    from onnx import TensorProto, helper, numpy_helper

    channels = 2
    graph = helper.make_graph(
        [helper.make_node("InstanceNormalization", ["stableflat", "scale", "bias"], ["y"], epsilon=1e-5)],
        "norm",
        [helper.make_tensor_value_info("stableflat", TensorProto.FLOAT, [1, channels, None, None, None])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, channels, None, None, None])],
        [
            numpy_helper.from_array(np.array([1.5, 0.5], dtype=np.float32), "scale"),
            numpy_helper.from_array(np.array([0.1, -0.2], dtype=np.float32), "bias"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    x = (np.random.default_rng(0).standard_normal((1, channels, 100, 100, 100)) * 0.01 + 100).astype(np.float32)
    want = torch.nn.functional.instance_norm(
        torch.from_numpy(x).double(), weight=torch.tensor([1.5, 0.5]).double(), bias=torch.tensor([0.1, -0.2]).double()
    ).numpy()

    def off(proto):
        session = ort.InferenceSession(proto.SerializeToString(), providers=["CPUExecutionProvider"])
        return float(np.abs(session.run(None, {"stableflat": x})[0] - want).max())

    kernel = off(model)
    stable = _stable_instance_norms(model)
    onnx.checker.check_model(stable)
    assert off(stable) < 1e-3 < kernel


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
    # A recompiled bundle whose decoder is refused keeps its encoder too: the program names the two together.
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

    monkeypatch.setattr(export, "_write_onnx", lambda module, examples, path, *_, **__: path.write_bytes(b"new"))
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
    # Torch before 2.8 fixes an axis its example holds at 1: of 1, 2 and 3 points, the graph is traced on 2.
    import konfai.export as export

    traced: dict = {}
    monkeypatch.setattr(
        export,
        "_write_onnx",
        lambda module, examples, path, *_, axes, **__: (traced.update(shapes=examples, axes=axes), path.touch()),
    )
    model = _Decoding()
    with export.captured_calls(model, ["decoder"]) as calls:
        for n in (1, 2, 3):
            model.decoder(torch.rand(1, n, 3))
    export.export_graphs(model, calls, tmp_path, "model", "CASE")
    assert [tuple(example.shape) for example in traced["shapes"]] == [(1, 2, 3)] and list(traced["axes"][0]) == [1]


def test_a_sub_network_s_graph_keeps_its_free_axes_or_is_refused_before_it_is_written(tmp_path):
    # No call is of size other than 1 on both free axes: torch from 2.8 keeps them free, an older one fixes one.
    pytest.importorskip("onnxscript")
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
        assert [dim.HasField("dim_param") for dim in handed.type.tensor_type.shape.dim] == [False, True, True]
