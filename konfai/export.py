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

"""Export a frozen KonfAI ``Network`` to a self-contained ONNX graph + manifest.

A trained model becomes ``model.onnx`` (graph + weights, single file) plus ``manifest.json``
(patch geometry, input/output spec) for a Python-free runtime. The export uses the **dynamo**
exporter, reaches the graph through ``named_forward`` and selects a named head, and inlines the
external weight data so the ``.onnx`` is a single self-contained file.
"""

from __future__ import annotations

import copy
import functools
import inspect
import itertools
import json
import logging
import math
import operator
import os
import re
import shutil
import tempfile
import traceback
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager, suppress
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple, cast, get_args

import numpy as np
import torch

from konfai.utils.errors import ConfigError, KonfAIError, PredictorError
from konfai.utils.utils import Placement, owned_destination

#: ONNX Runtime 1.32 sends usage data to Microsoft unless this is set before its first import, which this module, torch's
#: exporter or onnxscript makes. A value the user set stays.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from konfai.network.network.network import ModuleArgsDict, Network

#: 8: whether the model holds parameters (``parameters``, ``forward.parameters``), a graph per architecture of the
#: checkpoints (``members``), the arguments the model was exported with (``arguments``), the GaussianFloat16 blend and
#: an extension's patch combine.
MANIFEST_VERSION = 8
#: The bytes one ONNX file holds: protobuf's limit for a message, its weights inline.
ONE_FILE = 2**31 - 1


def _require(module: str) -> ModuleType:
    """Import an optional export dependency or raise an actionable error."""
    try:
        return import_module(module)
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise PredictorError(
            f"ONNX export needs the optional dependency '{module}'. Install it with `pip install konfai[export]`.",
        ) from exc


def _routed(model: torch.nn.Module, training: bool = False) -> ModuleArgsDict:
    """``model`` as the routed graph the export walks, put to predict: a ``Network`` without the modules that run in
    training alone (a GAN's discriminator); or put to train. Refused without ``named_forward``."""
    from konfai.network.network import NetState, Network

    if not hasattr(model, "named_forward"):
        raise PredictorError("export expects a KonfAI Network exposing `named_forward`.")
    model.train(training)
    if isinstance(model, Network):
        model.set_state(NetState.TRAIN if training else NetState.PREDICTION)
    return cast("ModuleArgsDict", model)


class _NamedHead(torch.nn.Module):
    """Wrap a routed KonfAI graph to return the tensor of each of its ``heads``, from one forward: the tensor
    itself for one head.

    ``named_forward`` exposes every module output as ``(dotted_name, tensor)``.
    """

    def __init__(self, net: torch.nn.Module, heads: list[str]) -> None:
        super().__init__()
        self.net = _routed(net)
        self.heads = heads

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        outs = [inputs[0]] * len(self.heads)
        for name, tensor in self.net.named_forward(*inputs):
            for at, head in enumerate(self.heads):
                if name == head:
                    outs[at] = tensor
        # An argmax's labels as the float the manifest declares; a float head keeps the graph's precision.
        outs = [out if out.is_floating_point() else out.float() for out in outs]
        return tuple(outs) if len(outs) > 1 else outs[0]


def list_output_modules(model: torch.nn.Module, *example_input: torch.Tensor) -> list[tuple[str, tuple[int, ...]]]:
    """Return ``(dotted_name, shape)`` for every output of the routed graph, to discover the
    inference head to export. One example per group the model reads, in its graph's order."""
    graph = _routed(model)
    outputs: list[tuple[str, tuple[int, ...]]] = []
    with torch.no_grad():
        for name, tensor in graph.named_forward(*example_input):
            outputs.append((name, tuple(tensor.shape)))
    return outputs


def _cut_by(
    graph: ModuleArgsDict, prefix: str, inputs: list[str], counts: Counter[str], runs: int, patched: bool = True
) -> list[tuple[str, str]]:
    """What ``graph.named_forward`` yields, by name relative to ``graph``, each with the network whose
    ModelPatch left that tensor one patch of several ("" when it holds the whole input).

    It follows ``named_forward`` without running it: the patch pass and its assembly, then the branch
    routing, gates included. ``inputs`` holds the same for the inputs, ``counts`` how often the example
    pass yielded each full name (``prefix`` is ``graph``'s), and ``graph`` ran ``runs`` times.
    """
    from konfai.network.network.base import accumulator_owner, mark_accumulated, strip_accumulated
    from konfai.network.network.network import ModuleArgsDict

    if patched and getattr(graph, "patch", None):
        marked = prefix + mark_accumulated("")
        patches = min((n for name, n in counts.items() if name.startswith(marked)), default=runs)
        owner = (accumulator_owner(marked) or "the root network") if patches > runs else ""
        per_patch = _cut_by(graph, marked, inputs, counts, patches, patched=False)
        assembled = {name.split(".")[0]: cut for name, cut in per_patch}
        return [(mark_accumulated(name), cut or owner) for name, cut in per_patch] + [
            (name, cut) for name, cut in assembled.items() if graph._modulesArgs[name]._isEnd
        ]
    if not inputs:
        return []
    branches = {str(i): cut for i, cut in enumerate(inputs)}
    out, yielded = inputs[0], []
    for name, module in graph.items():
        args = graph._modulesArgs[name]
        if module is None or not graph._runs(name):
            continue
        reads = [branches.setdefault(branch, inputs[0]) for branch in args.in_branch]
        if isinstance(module, ModuleArgsDict) and not args.isCheckpoint:
            inner = _cut_by(module, f"{prefix}{name}.", reads, counts, runs)
            written = set()
            for key, out in inner:
                matched = set(args.out_branch) & set(
                    module._modulesArgs[strip_accumulated(key.split(".")[0])].out_branch
                )
                branches.update(dict.fromkeys(matched, out))
                written |= matched
            branches.update(dict.fromkeys(set(args.out_branch) - written, out))
            yielded += [(f"{name}.{key}", cut) for key, cut in inner]
        else:
            out = next((cut for cut in reads if cut), "")
            branches.update(dict.fromkeys(args.out_branch, out))
            yielded.append((name, out))
    return yielded


def _refuse_one_patch_of_several(model: torch.nn.Module, outputs: list[tuple[str, tuple[int, ...]]], head: str) -> None:
    """Refuse an export whose ``head`` would see one patch of several (``outputs`` from
    :func:`list_output_modules`).

    A ModelPatch that cuts the example into several patches yields each per-patch output once per
    patch under one name, and the export keeps the last. A network assembles its patches only once
    the model is bound (as Trainer and Predictor bind it), and the root never does, so the head sees
    the last patch when it is a per-patch output or reads one through the branches.
    """
    from konfai.network.network.network import ModuleArgsDict

    if not isinstance(model, ModuleArgsDict):  # no ModelPatch outside a routed graph
        return
    owner = dict(_cut_by(_routed(model), "", [""], Counter(name for name, _ in outputs), 1)).get(head, "")
    if owner:
        raise PredictorError(
            f"The ModelPatch of {owner} cuts the example input into several patches; "
            f"the exported head '{head}' would see the last patch only.",
            "Export with an example input of one patch, or without the ModelPatch (the runtime tiles the volume).",
        )


def _told(error: Exception) -> str:
    """What ``error`` says, without the advice a KonfAI one closes on; of the exporter's, what stopped it."""
    cause = error.__cause__ if isinstance(error, torch.onnx.OnnxExporterError) else None
    return str(cause or error).split("\n→")[0].strip()


def _multiples(model: torch.nn.Module | None, dim: int) -> list[int]:
    """What each of the ``dim`` spatial axes of ``model`` is handed a multiple of: its :meth:`downsampling_factor`, 1
    for a module that states none, and for no model."""
    factor = getattr(model, "downsampling_factor", lambda: None)() or []
    return [1] * (dim - len(factor)) + [int(k) for k in factor][-dim:]


def _head_shapes(model: torch.nn.Module, examples: tuple[torch.Tensor, ...], heads: list[str]) -> list[tuple[int, ...]]:
    """Each of ``heads``' shape on ``examples``, refused when the routed graph yields no output of that name or it
    would see one patch of several."""
    available = list_output_modules(model, *examples)
    shapes = []
    for head in heads:
        matches = [shape for name, shape in available if name == head]
        if not matches:
            names = [name for name, _ in available]
            raise PredictorError(
                f"output_module '{head}' not found in the graph. Available outputs (last few): {names[-8:]}",
            )
        _refuse_one_patch_of_several(model, available, head)
        shapes.append(matches[-1])
    return shapes


def select_inference_head(model: torch.nn.Module, *example_input: torch.Tensor) -> str:
    """Pick the head to export: the last **floating-point** output in execution order.

    Integer outputs (an ``Argmax`` label map) are skipped. Pass ``output_module`` to target a
    specific head.
    """
    graph = _routed(model)
    head: str | None = None
    with torch.no_grad():
        for name, tensor in graph.named_forward(*example_input):
            if torch.is_floating_point(tensor):
                head = name
    if head is None:
        raise PredictorError("no floating-point output to export; pass an explicit output_module.")
    return head


def _scalar_tensor(s: Any, dtype: int = 1, layout: str = "", device: str = "", pin_memory: bool = False) -> Any:
    """``aten.scalar_tensor``, the Python scalar of an op, as a constant of its own dtype. The exporter's own makes a
    float a float32 constant cast to that dtype: a float64 graph would hold ``x * 0.95`` as 0.949999988. A float32
    graph comes out the same either way. A free axis's extent, no constant, is cast to that dtype."""
    # ponytail: torch.full's fill value takes the same float32 path; translate aten.full too once a graph needs it.
    import onnx_ir as ir
    from onnxscript import opset18 as op

    if isinstance(s, ir.Value):
        return op.Cast(cast(Any, s), to=dtype)
    # The stub names a TensorProto; the exporter's tracer takes an ir tensor.
    return op.Constant(value=ir.tensor(s, dtype=ir.DataType(dtype)))  # type: ignore[arg-type]


def _floordiv(a: Any, b: Any) -> Any:
    """``a // b`` of two sizes, which Python rounds down and ONNX's ``Div`` towards zero: ``-1 // 2`` is -1."""
    from onnxscript import opset18 as op

    return op.Div(op.Sub(a, op.Mod(a, b)), b)


def _pad(x: Any, pad: Sequence[Any], mode: str = "constant", value: float | None = None) -> Any:
    """``aten.pad``, its reflection as torch decomposes it (``reflection_pad3d``): along each axis, an index computed
    from its extent and a ``Gather`` by it. onnxruntime runs a ``Pad`` that reflects a volume on the CPU alone."""
    from onnxscript import opset18 as op
    from onnxscript.function_libs.torch_lib.ops.nn import aten_pad

    if mode != "reflect":
        return aten_pad(x, pad, mode, value)
    rank, extents = len(x.shape), op.Shape(x)
    one: Any = op.Constant(value_int=1)  # the stubs give a Constant every type at once
    for at, (left, right) in enumerate(zip(pad[::2], pad[1::2], strict=True)):
        if left == right == 0:
            continue
        axis = rank - 1 - at
        extent = op.Gather(extents, cast(Any, op.Constant(value_int=axis)))
        last, places = op.Sub(extent, one), op.Range(op.Neg(left), op.Add(extent, right), one)
        x = op.Gather(x, op.Sub(last, op.Abs(op.Sub(last, op.Abs(places)))), axis=axis)
    return x


def _index_select(x: Any, dim: int, index: Any) -> Any:
    """``aten.index_select``, one ``Gather`` by the index in its own type: the exporter's own casts it to int64, which
    WebGPU has no type for."""
    from onnxscript import opset18 as op
    from onnxscript.function_libs.torch_lib.ops.core import aten_index_select

    if len(x.shape) == 0 or len(index.shape) != 1:
        return aten_index_select(x, dim, index)
    return op.Gather(x, index, axis=dim)


@contextmanager
def _left_torch() -> Iterator[None]:
    """The trace's failure in the model's own code (a step in NumPy, ``.item()``, a branch on a value) refused naming
    that line: the graph KonfAI Edge runs holds torch operations alone. A KonfAI error, or a failure with no frame of
    the model's, rises as it is."""
    try:
        yield
    except torch.onnx.OnnxExporterError as error:
        cause = error.__cause__ or error
        outside = (str(Path(torch.__file__).parent), str(Path(__file__).parent), "<")
        frames = [
            frame
            for frame in traceback.extract_tb(cause.__traceback__)
            if not frame.filename.startswith(outside) and "site-packages" not in frame.filename
        ]
        if isinstance(cause, KonfAIError) or not frames:
            raise
        where = frames[-1]
        raise PredictorError(
            f"The trace of the model fails at {where.filename}:{where.lineno} ({(where.line or '').strip()}): {cause}",
            "KonfAI Edge runs the graph torch traces: write this step in torch, or as a stage of the app's"
            " configuration (its extension in KonfAI Edge).",
        ) from error


@contextmanager
def staged_files(out_dir: Path) -> Iterator[Path]:
    """A folder of its own in ``out_dir`` (another export there stages beside it), whose files take their place in
    ``out_dir`` once the block is done, every destination checked before the first is replaced: a failure leaves
    ``out_dir`` as it was."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export.", suffix=".partial", dir=out_dir) as folder:
        yield Path(folder)
        written = {path: owned_destination(out_dir / path.name) for path in Path(folder).iterdir() if path.is_file()}
        for path, target in written.items():
            path.replace(target)


def _write_onnx(
    module: torch.nn.Module,
    examples: tuple[torch.Tensor, ...],
    onnx_path: Path,
    input_names: list[str],
    output_names: list[str],
    opset: int = 18,
    dynamic: bool = False,
    multiples: Sequence[int] = (),
    named: bool = False,
    bounded: bool = False,
    axes: list[dict[int, Any]] | None = None,
    batch: bool = False,
    called: bool = False,
    checked: bool = True,
) -> tuple[list[torch.Tensor], list[str]]:
    """Write ``module``, traced on ``examples``, as one self-contained ONNX file at ``onnx_path``: its weights inline, up
    to :data:`ONE_FILE`, and none of the stacks the exporter records, which hold the paths of the machine that exported.
    The graph is held to torch on the sizes it leaves free (:func:`_check_free_sizes`) before it replaces what
    ``onnx_path`` held. ``dynamic``: the spatial axes of every input (``[N, C, ...]``) are left free; otherwise those of
    ``axes``, by input. ``multiples``: what a run hands each of them a multiple of, as KonfAI pads a case to its
    network's (:func:`_multiples`). ``named``: one size per axis of each input, which the graph names by its multiple, and
    alike where the trace ties two. ``bounded``: a window, one size per axis for every input, which the graph takes no
    larger size of. ``batch``: the first axis of every input is left free too, traced on two copies of the examples
    (torch fixes an axis its example holds at 1); :func:`_check_batch` holds each window to itself. ``called``: the
    caller holds the graph to torch on calls that move every axis of ``axes`` (:func:`_check_calls`). ``checked``: False
    for a forward that may draw at random, which no check runs. Returns the tensors the graph holds as constants, none
    of ``module``'s own, and the conditions it takes for granted of its free sizes."""
    onnx = _require("onnx")
    _require("onnxscript")  # required by the torch dynamo ONNX exporter
    from onnx_ir import serde  # shipped with the dynamo exporter
    from onnx_ir.passes.common import ClearMetadataAndDocStringPass

    # ``module`` takes its inputs as ``*inputs``: one free shape per example, under that one argument.
    size = functools.cache(functools.partial(torch.export.Dim, min=1))
    spatial = [
        {
            axis: int(multiples[axis - 2]) * size(f"window{axis}_{at}" if at and not bounded else f"window{axis}")
            if named
            else torch.export.Dim.AUTO
            for axis in range(2, x.dim())
        }
        for at, x in enumerate(examples)
    ]
    # torch narrows a named size its trace bounds (a batch under 16) where all are named.
    batched = {0: torch.export.Dim("batch", min=1) if named else torch.export.Dim.AUTO} if batch else {}
    asked = [batched | kept for kept in (spatial if dynamic else axes or [{} for _ in examples])]
    # torch marks an axis left free on the tensor it is handed, and leaves the mark when the trace fails: a second
    # attempt on the same tensors would find free the axes it fixes.
    windows = examples = tuple(x.detach() for x in examples)
    if batch:
        examples = tuple(torch.cat([x, x]) for x in examples)
        try:
            with torch.no_grad():
                module(*examples)
        except Exception as error:
            raise PredictorError(
                f"The forward fixes the batch it takes: {error}",
                "Size the forward by x.shape[0], not by a constant, or set Dataset.batch_size to 1.",
            ) from error
    asking: list[list[tuple[Any, bool]]] = []

    def ask(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], _output: Any) -> None:
        if not torch.compiler.is_dynamo_compiling():
            sizes: list[Any] = [size for x in inputs for size in x.shape if isinstance(size, torch.SymInt)]
            asking.extend([*_conditions(size.node.shape_env)] for size in sizes[:1])

    with torch.no_grad(), _left_torch(), module.register_forward_hook(ask):
        program = cast(
            "torch.onnx.ONNXProgram",
            torch.onnx.export(
                module,
                examples,
                opset_version=opset,
                input_names=input_names,
                output_names=output_names,
                dynamo=True,
                optimize=False,
                dynamic_shapes=(tuple(asked),) if any(asked) else None,
                verbose=False,  # its progress, ✅ and ❌ that no code page holds, not one of konfai's lines
                custom_translation_table={
                    torch.ops.aten.scalar_tensor.default: _scalar_tensor,
                    operator.floordiv: _floordiv,
                    torch.ops.aten.pad.default: _pad,
                    torch.ops.aten.index_select.default: _index_select,
                },
            ),
        )
    # A dynamo export always carries the program it traced, conditions and all.
    traced = cast("torch.export.ExportedProgram", program.exported_program)
    free = _traced_sizes(traced, input_names, asked, asking, multiples, batch)
    # an operator the opset lacks (DeformConv, of 19) comes as the first opset that holds it has it
    program.model.opset_imports[""] = max([opset, *(node.version or 0 for node in program.model.graph.all_nodes())])
    # The optimizer folds no node on a value it cannot read (a zero bias it would drop, a batch norm it would fold into
    # a convolution, two equal weights it would merge): the weights, without their values while it runs, stay
    # initializers named after their parameter, which a runtime hands another checkpoint's values (KonfAI Edge's
    # ``net.<parameter>``).
    weights = list(program.model.graph.initializers.values())
    values = [weight.const_value for weight in weights]
    for weight in weights:
        weight.const_value = None
    # It warns of each weight it finds without a value.
    duplicates = logging.getLogger("onnx_ir.passes.common.initializer_deduplication")
    level = duplicates.level
    duplicates.setLevel(logging.ERROR)
    try:
        program.optimize()
    finally:
        duplicates.setLevel(level)
    for weight, value in zip(weights, values, strict=True):
        weight.const_value = value
    # Two heads of one tensor come out named after the second (output_1, output_1_alias_1), and an input the model hands
    # back untouched after its head (output_orig).
    ends = [*program.model.graph.inputs, *program.model.graph.outputs]
    for end, name in zip(ends, [*input_names, *output_names], strict=True):
        end.name = name
    # A tensor no checkpoint holds (a buffer registered ``persistent=False``, computed by its ``__init__``): a constant
    # of the graph, named apart from the weights a runtime hands a checkpoint.
    saved = _saved(module)
    for initializer in list(program.model.graph.initializers.values()):
        if initializer.name not in saved:
            initializer.name = f"const.{initializer.name}"
    ClearMetadataAndDocStringPass()(program.model)
    proto = serde.serialize_model(program.model)  # inline: ``program.save`` moves weights past 1.5 GiB beside it
    if proto.ByteSize() > ONE_FILE:
        raise PredictorError(
            f"The exported graph holds {proto.ByteSize() / 2**30:.2f} GiB, past the 2 GiB one ONNX file holds.",
            "Export a smaller network, or one part of it per head.",
        )
    constants = [constant for constant in traced.constants.values() if isinstance(constant, torch.Tensor)]
    with staged_files(onnx_path.parent) as staging:
        staged = staging / onnx_path.name
        onnx.save(proto, staged)
        if not checked:
            return constants, []
        needed, alike = _check_free_sizes(module, examples, staged, input_names, free, bounded, called, bool(multiples))
        # torch names anew (u0) a size it cannot reduce, a padded volume cropped back; what it reads of the input's stays
        for at, axis in alike:
            extent = proto.graph.output[at].type.tensor_type.shape.dim[axis]
            if re.fullmatch(r"u\d+", extent.dim_param):
                extent.CopyFrom(proto.graph.input[0].type.tensor_type.shape.dim[axis])
        if alike:
            onnx.save(proto, staged)
        if batch:
            _check_batch(module, windows, staged, input_names)
    return constants, needed


def _export_trained(
    model: torch.nn.Module, examples: Sequence[torch.Tensor], out_dir: Path, write: Callable[..., Any]
) -> list[str]:
    """Write in ``out_dir`` the graphs KonfAI Edge trains ``model`` from, ``model.train.onnx`` as its forward runs in
    training (its dropouts, what it answers in training alone) and ``model.valid.onnx`` as it validates, where that is
    another graph; return their names. Each gives every module the routed graph names, as the output of that name, for
    the criteria a config writes on them. A batch normalization stays as it evaluates: KonfAI Edge has it normalize by
    the batch in training."""
    paths = [out_dir / "model.train.onnx", out_dir / "model.valid.onnx"]
    for path in paths:
        wrapper = _NamedHead(model, [])
        _routed(model, training=path is paths[0])
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        with torch.no_grad():
            wrapper.heads = list(dict.fromkeys(module for module, _ in wrapper.net.named_forward(*examples)))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Exporting a model while it is in training mode")
            write(wrapper, examples=examples, onnx_path=path, output_names=wrapper.heads, checked=False)
    if paths[0].read_bytes() == paths[1].read_bytes():
        paths.pop().unlink()
    return [path.stem for path in paths]


def _smooth(shape: Sequence[int], dtype: torch.dtype, at: int = 0) -> torch.Tensor:
    """The input every check of a graph runs on, the ``at``-th of its model: ``shape`` filled with a product of cosines
    along each axis past the batch, whose periods are the axis's and the input's own. No draw decides an export, and a
    model with hard decisions (an argmax between networks) gives ONNX and torch the same answer on it, as on an image."""
    value = torch.ones(())
    for axis, extent in enumerate(shape[1:]):
        line = torch.cos(torch.arange(extent, dtype=torch.float64) / (7.0 + 3.0 * axis + 2.0 * at))
        value = value.unsqueeze(-1) * line
    return value.expand(list(shape)).to(dtype).contiguous()


def _resized_inputs(examples: Sequence[torch.Tensor], shapes: Sequence[Sequence[int]]) -> list[torch.Tensor]:
    """Inputs of ``shapes``: the examples' own values repeated or cut along each axis (zeros for an empty one), a tenth
    of the smooth ones (:func:`_smooth`) added, so that no axis repeats itself."""
    inputs = []
    for index, (x, shape) in enumerate(zip(examples, shapes, strict=True)):
        x = x if x.numel() else x.new_zeros([max(1, size) for size in x.shape])
        for axis, size in enumerate(shape):
            x = x.index_select(axis, torch.arange(size, device=x.device) % x.shape[axis])
        if x.is_floating_point() and x.numel():
            x = x + 0.1 * max(float(x.abs().max()), 1.0) * _smooth(shape, x.dtype, index).to(x.device)
        inputs.append(x)
    return inputs


class _Free(NamedTuple):
    """The sizes a trace holds its inputs at. ``sizes``: each axis of each, its size where it is fixed, or a sympy
    expression of the free ones, each named as the axis that is it; ``values``: theirs at the example; ``step``: what a
    run hands each a multiple of, and ``unit`` what the graph takes; ``batch``: the batch's; ``conditions``: all the trace
    took for granted of them, and whether a line of the forward's own code did (a branch, an assertion), or torch's (a
    fast path, what an operation needs); ``fixed``: each ``(input, axis)`` it was asked to leave free and did not."""

    sizes: list[list[Any]]
    values: dict[Any, int]
    step: dict[Any, int]
    unit: dict[Any, int]
    batch: set[Any]
    conditions: dict[Any, bool]
    fixed: set[tuple[int, int]]

    def shapes(self, moved: dict[Any, int] | None = None) -> tuple[tuple[int, ...], ...]:
        """The inputs' shapes with the symbols of ``moved`` at those values, the others at the example's."""
        return tuple(tuple(int(size.subs(self.values | (moved or {}))) for size in row) for row in self.sizes)


def _conditions(env: Any) -> Iterator[tuple[Any, bool]]:
    """What ``env``, a trace's, took for granted of its sizes, and whether the line that asked for it, the last of its
    stack past torch's own machinery of sizes, is the forward's code (no copy of ``env`` keeps the stacks)."""
    import sympy  # torch's own dependency, which it writes sizes in
    from torch.fx.experimental.symbolic_shapes import uninteresting_files

    def own(*lines: Any) -> bool:
        files = [line.filename for line in lines if isinstance(line, traceback.FrameSummary)]
        asked = next((file for file in reversed(files) if file not in uninteresting_files()), torch.__file__)
        return not Path(asked).is_relative_to(Path(torch.__file__).parent)

    yield from ((guard.expr, own(guard.sloc.framework_loc)) for guard in env.guards)
    for check in itertools.chain(*env.deferred_runtime_asserts.values()):
        yield check.expr, own(*check.stack.summary())
    for symbol, bounds in env.var_to_range.items():
        if bounds.lower > 2:  # the exporter's own floor
            yield symbol >= bounds.lower, own(env.var_to_range_sloc[symbol].lower.framework_loc)
        if isinstance(bounds.upper, sympy.Integer):
            yield symbol <= bounds.upper, own(env.var_to_range_sloc[symbol].upper.framework_loc)


def _traced_sizes(
    traced: torch.export.ExportedProgram,
    names: list[str],
    asked: list[dict[int, Any]],
    asking: Collection[Collection[tuple[Any, bool]]],
    multiples: Sequence[int] = (),
    batch: bool = False,
) -> _Free:
    """The sizes ``traced`` holds its inputs, ``names``, at, the axes of ``asked`` to be free. ``asking``: the conditions
    of its trace while it ran, and whose they are (:func:`_conditions`). ``multiples``: what each axis past the first two
    is handed a multiple of. ``batch``: the first axis is the batch."""
    import sympy
    from torch.utils._sympy.functions import Mod
    from torch.utils._sympy.solve import try_solve

    users = set(traced.graph_signature.user_inputs)
    held = [node.meta["val"].shape for node in traced.graph.nodes if node.op == "placeholder" and node.name in users]
    env: Any = next((size.node.shape_env for shape in held for size in shape if isinstance(size, torch.SymInt)), None)
    # torch 2.5 calls backed_var_to_val var_to_val, later ones deprecate it
    values = getattr(env, "backed_var_to_val", None) or getattr(env, "var_to_val", {})
    sizes = [[n.node.expr if isinstance(n, torch.SymInt) else sympy.Integer(n) for n in row] for row in held]
    # Each size torch follows by the axis that is it, "'input'[2]"; the one its guards hold at a value (torch 2.12), by it.
    given: dict[Any, Any] = {}
    times: dict[Any, int] = {}  # each counts, as torch's, in units of this until the end
    for size, index, axis in ((size, i, axis) for i, row in enumerate(sizes) for axis, size in enumerate(row)):
        for symbol in size.free_symbols:
            if env.var_to_range[symbol].lower == env.var_to_range[symbol].upper:
                given[symbol] = sympy.Integer(int(values[symbol]))
            elif symbol not in given and size.as_coeff_Mul()[1] is symbol:  # one batch for all
                name = names[index if axis or not batch else 0]
                given[symbol] = sympy.Symbol(f"'{name}'[{axis}]", integer=True, positive=True)
                times[given[symbol]] = int(size.as_coeff_Mul()[0])
    values = {given.get(symbol, symbol): int(value) for symbol, value in values.items()}
    # the forward's, where its call was not followed
    asked_of = itertools.chain(*asking, _conditions(env)) if env else ()  # none: every axis is fixed
    taken = [(env.replace(condition).xreplace(given), its or not asking) for condition, its in asked_of]
    # A size the forward holds to others (as many tokens as an image has patches) moves with them.
    tied: dict[Any, Any] = {}
    for condition in [condition for condition, _ in taken if isinstance(condition, sympy.Eq)]:
        for size in sorted(condition.free_symbols & values.keys() - tied.keys(), key=str, reverse=True):
            solved = try_solve(condition.xreplace(tied), size)
            if solved and solved[1].free_symbols and solved[1].is_integer and not solved[1].has(size):
                tied = {held: by.xreplace({size: solved[1]}) for held, by in tied.items()} | {size: solved[1]}
                break
    whole = {size: size / unit for size, unit in times.items() if unit > 1}
    free = _Free([], {}, {}, {}, set(), {}, set())
    for condition, its in taken:
        condition = condition.xreplace(tied).xreplace(whole)
        free.conditions[condition] = free.conditions.get(condition, False) or its
    for index, row in enumerate(sizes):
        free.sizes.append([size.xreplace(given).xreplace(tied).xreplace(whole) for size in row])
        for axis, size in enumerate(free.sizes[-1]):
            free.fixed.update({(index, axis)} if axis in asked[index] and not size.free_symbols else ())
            for symbol in sorted(size.free_symbols, key=str):
                free.values[symbol] = values[symbol] * times.get(symbol, 1)
                step = int(multiples[axis - 2]) if multiples and axis >= 2 else 1
                free.step[symbol] = math.lcm(free.step.get(symbol, 1), step)
                free.unit[symbol] = math.lcm(free.step[symbol], times.get(symbol, 1))
                free.batch.update({symbol} if batch and axis == 0 else ())
    # torch wrote a multiple as such, and what asked for it (a branch of the forward?) went with it
    free.conditions.update({sympy.Eq(Mod(size, times[size]), 0): True for size in free.values if size in whole})
    met = {condition: its for condition, its in free.conditions.items() if condition.free_symbols & free.values.keys()}
    return free._replace(conditions=met)


def _turned(free: _Free) -> dict[Any, list[tuple[int, dict[Any, int]]]]:
    """For each condition of ``free``, true at the example, sizes at which it is false: for each power of two an
    encoder's blocks may ask, 32 to 1, of those it divides the ones that turn the fewest other conditions, the nearest
    to the example's. Looked for on every size of one axis up to 2**20, and on the pairs, the triples or more of those of
    few significant bits; no entry for a condition that cannot be computed."""
    from torch.utils._sympy.interp import sympy_interp
    from torch.utils._sympy.reference import PythonReferenceAnalysis

    def number(c: Any, dtype: Any = None) -> torch.Tensor:
        return torch.tensor(float(c), dtype=torch.float64)  # which overflows nowhere

    # torch's analysis, each size a tensor of all it is tried at
    same = {name: getattr(torch, name) for name in ("minimum", "maximum", "floor", "ceil")}
    logic = {f"{name}_": getattr(torch, f"logical_{name}") for name in ("not", "and", "or")}
    whole = {f"{name}_to_int": lambda x, _, of=getattr(torch, name): of(x) for name in ("floor", "ceil", "trunc")}
    others = {"constant": number, "int_truediv": operator.truediv, "to_dtype": lambda x, _: x}
    analysis = type("OfTensors", (PythonReferenceAnalysis,), same | logic | whole | others)

    found: dict[Any, list[tuple[int, dict[Any, int]]]] = {}
    axes = {condition: tuple(s for s in free.values if s in condition.free_symbols) for condition in free.conditions}
    example = {s: number(value) for s, value in free.values.items()}
    every = torch.arange(1.0, 2.0**20 + 1, dtype=torch.float64)
    for own in set(axes.values()):
        few = every[every % torch.exp2(every.log2().floor() + 1 - {1: 20, 2: 7, 3: 3, 4: 2}.get(len(own), 1)) == 0]
        lines = [few[(few > 1 / free.step[s]) & (few <= 2**20 / free.step[s])] * free.step[s] for s in own]
        # the nearest to the example's, 2**20 in all
        near = [(line / free.values[s]).log2().abs().argsort() for s, line in zip(own, lines, strict=True)]
        lines = [line[order[: int(2 ** (20 / len(own)))]] for line, order in zip(lines, near, strict=True)]
        at = dict(zip(own, torch.meshgrid(*lines, indexing="ij"), strict=True))
        away = torch.stack([(size / free.values[s]).log2().abs() for s, size in at.items()]).amax(0)
        false: dict[Any, torch.Tensor] = {}
        for condition in free.conditions:
            with suppress(Exception):
                if condition.free_symbols.intersection(own):
                    false[condition] = ~sympy_interp(analysis, example | at, condition).bool().expand(away.shape)
        # one condition written twice (under 16, 15 at most) counts once
        cost = away + 64 * sum({hash(turned.numpy().tobytes()): turned.double() for turned in false.values()}.values())
        for condition in (condition for condition in false if axes[condition] == own):
            found[condition] = []
            for power in (32, 16, 8, 4, 2, 1):
                turned = false[condition] & torch.stack([size % power == 0 for size in at.values()]).all(0)
                if turned.any():
                    best = int(torch.where(turned, cost, math.inf).argmin())
                    found[condition].append((power, {s: int(size.flatten()[best]) for s, size in at.items()}))
    return found


class _Alike(PredictorError):
    """A forward's answers show nothing of what it does with a batch."""


class _Branched(PredictorError):
    """A graph would follow one branch of the forward at every size of an axis left free. ``axes``: each ``(input,
    axis)`` that decides it; ``conditions``: where the graph holds; ``multiple``: what the sizes are to be multiples of
    for it to hold at all of them, none past 32."""

    def __init__(self, stem: str, axes: set[tuple[int, int]], conditions: list[str], multiple: int) -> None:
        self.axes, self.conditions = axes, conditions
        remedies = ["Give the model a fixed Dataset.Patch.patch_size, "] * any(axis for _, axis in axes)
        if (0, 0) in axes:
            remedies.append("set Dataset.batch_size to 1, which keeps the batch at 1, ")
        elif multiple < 64:
            remedies.append(f"have downsampling_factor() return {multiple} on each axis, which a case is padded to, ")
        super().__init__(
            f"The graph '{stem}' answers for the sizes where {' and '.join(conditions)} alone: the forward needs them,"
            " or takes another branch at others.",
            "".join(remedies)
            + "or compute what depends on the input's shape with symbolic sizes (torch.sym_max, no int()), and no branch.",
        )


def _holds_weights(module: torch.nn.Module, loaded: bool = False) -> bool:
    """Whether a checkpoint sets tensors of ``module``: its parameters, or a persistent buffer (a codebook, a running
    mean) where one is ``loaded``. A model without parameters needs none: its buffers (a kernel) are its code's."""
    return any(held.numel() for held in (_saved(module).values() if loaded else module.parameters()))


def _saved(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """What a checkpoint sets in ``module``, by name: its parameters and its persistent buffers. Read off every module:
    a KonfAI network's state_dict leaves out the networks nested in it, which a checkpoint holds beside it."""
    saved: dict[str, torch.Tensor] = dict(module.named_parameters(remove_duplicate=False))
    for prefix, part in module.named_modules(remove_duplicate=False):
        for name in part._buffers.keys() - part._non_persistent_buffers_set:
            if (buffer := part._buffers[name]) is not None:
                saved[f"{prefix}.{name}"] = buffer
    return saved


def _heads(outputs: Any) -> list[np.ndarray]:
    """A graph's outputs as arrays: the one it gives, or one per head of several."""
    several = outputs if isinstance(outputs, (tuple, list)) else [outputs]
    return [o.detach().cpu().numpy() if isinstance(o, torch.Tensor) else np.asarray(o) for o in several]


@contextmanager
def _in_float32() -> Iterator[None]:
    """No gradient, and on a CUDA device convolutions in float32: they round to TF32 by default, past what
    :func:`_gap` allows."""
    rounds = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = rounds


def _run(module: torch.nn.Module, inputs: Sequence[torch.Tensor]) -> list[np.ndarray]:
    """What ``module`` answers for ``inputs``, which it may write over, as arrays (:func:`_heads`)."""
    with _in_float32():
        return _heads(module(*(x.clone() for x in inputs)))


def _check_batch(module: torch.nn.Module, window: tuple[torch.Tensor, ...], onnx_path: Path, names: list[str]) -> None:
    """Refuse a forward, or its graph, traced on a batch of two, that answers a window of a batch otherwise than torch
    answers it alone (a reduction across it, a batch of one apart): on two windows of other statistics and scales, alone
    and together. :class:`_Alike` where an answer the two share may hide that they mix and the layers do not rule it out
    (:func:`_mixing_layer`), or, of a model without any, where every answer is such. A mix the one last layer both makes
    and hides, or a model without layers hides behind one of its answers, goes unseen."""
    session = _session(onnx_path)
    windows = (window, tuple(_stretched(x) for x in window))
    alone = [_run(module, each) for each in windows]
    model = getattr(module, "net", getattr(module, "module", module))
    for count in (1, 2):
        handed = [torch.cat([windows[k % 2][at] for k in range(count)]) for at in range(len(window))]
        wanted = [np.concatenate([heads[k % 2] for k in range(count)]) for heads in zip(*alone, strict=True)]
        told = _differ(wanted, _run(module, handed)) or _apart(session, names, handed, wanted)
        if told is None:
            continue
        layer, _ = _mixing_layer(model, windows)
        raise PredictorError(
            f"The forward of {type(model).__name__} answers a window otherwise alone than in a batch ({told} in a batch"
            f" of {count}{f', from its layer {layer!r} on' if layer else ''}): the graph, traced on a batch of two,"
            " would answer any other batch as that one.",
            "A run batches any number of windows: make the forward answer each window apart (no branch on"
            " x.shape[0], no reduction across it).",
        )
    alike = [_gap(*heads)[0] <= 1 for heads in zip(*alone, strict=True)]
    if all(alike) or (any(alike) and hasattr(model, "named_forward")):
        layer, apart = _mixing_layer(model, windows)
        if layer or not apart:
            raise _Alike(
                f"The forward of {type(model).__name__} answers two windows of other values alike, which does not show"
                " whether it answers each window of a batch apart."
            )


def _stretched(x: torch.Tensor) -> torch.Tensor:
    """Another input of the values of ``x``, its start stretched along each axis past the batch, for other statistics.
    Integers stay values the model was handed; the others grow to twice theirs and more, more along each axis than along
    the one before: hardly any two alike, which a ``topk`` orders as it likes."""
    for axis, extent in enumerate(x.shape[1:], 1):
        x = x.index_select(axis, torch.arange(extent, device=x.device) ** 2 // extent)
        if x.is_floating_point():
            grown = torch.linspace(1, 1 + 0.1 * axis, extent, dtype=x.dtype, device=x.device)
            x = x * grown.view(-1, *[1] * (x.dim() - axis - 1))
    return 2 * x if x.is_floating_point() else x


def _gap(want: np.ndarray, got: np.ndarray) -> tuple[float, str]:
    """How far ``got`` lands from ``want``, torch's answer, in units of what rounding explains (past 1, another answer),
    and how a refusal tells it: the one rule every comparison of an export goes by. Values by their root mean square
    distance, 1e-5 and a ten-thousandth of the values' own, as the worst pixel of a deep network lands far past the
    others (SAM2's encoder: 1e-4 of its largest value, 5e-6 of its root mean square). Integers everywhere (labels, a
    mask, intensities rounded) by the share of the pixels they differ at, a thousandth, as a near tie flips one whole; a
    hundredth where their mean distance, which rounding a value keeps, is as small. Another shape, or a NaN or an
    infinity elsewhere, no rounding explains."""
    if got.shape != want.shape:
        return math.inf, f"{list(got.shape)} for {list(want.shape)}"
    want, got = want.astype(np.float32), got.astype(np.float32)
    finite = np.isfinite(want)
    if not np.array_equal(got[~finite], want[~finite], equal_nan=True) or not np.isfinite(got[finite]).all():
        return math.inf, "other nonfinite values"
    if not finite.any():
        return 0.0, ""
    want, got = want[finite], got[finite]
    off, own = (float(np.sqrt(np.mean(np.square(values), dtype=np.float64))) for values in (got - want, want))
    # float32 holds integers alone from 2**23 on
    if np.abs(want).max() < 2**23 and all(np.array_equal(values, np.rint(values)) for values in (want, got)):
        share, off = float(np.mean(want != got)), float(np.mean(np.abs(got - want), dtype=np.float64))
        near = max(off / (1e-4 * own + 1e-5), share / 1e-2)
        return min(share / 1e-3, near), f"other labels at {share:.3g} of the pixels"
    return off / (1e-4 * own + 1e-5), f"{off:.3g} apart where its values reach {own:.3g}, root mean squares"


def _mixing_layer(model: torch.nn.Module, windows: Sequence[tuple[torch.Tensor, ...]]) -> tuple[str | None, bool]:
    """The first layer of a KonfAI network (``named_forward``) whose output for two ``windows`` in one batch is not each's
    alone, and whether, with none, the layers show that no other does: every one before the last answers the two
    otherwise, or is of a kind that mixes none. The three passes are walked side by side, no layer's output kept past
    its own."""
    from konfai.network.blocks import ArgMax

    if not hasattr(model, "named_forward"):
        return None, False
    net, layers = _routed(model), []
    apart = {
        name for name, part in model.named_modules() if isinstance(part, (torch.nn.Softmax, torch.nn.Sigmoid, ArgMax))
    }
    together = tuple(torch.cat(pair) for pair in zip(*windows, strict=True))
    with _in_float32():
        for (name, one), (_, other), (named, both) in zip(
            *(net.named_forward(*each) for each in (*windows, together)),
            strict=False,  # a batch taking another branch yields other layers
        ):
            if named != name:  # the batch took another branch
                return name, False
            tells = name in apart  # a layer that keeps no axis for the batch tells nothing
            tensors = all(isinstance(t, torch.Tensor) and t.dim() for t in (one, other, both))
            if tensors and len(both) == len(one) + len(other):
                alone = [t.float().cpu().numpy() for t in (one, other)]
                if _gap(np.concatenate(alone), both.float().cpu().numpy())[0] > 1:
                    return name, False
                tells = tells or _gap(*alone)[0] > 1
            layers.append(tells)
    return None, any(layers) and all(layers[:-1])


def _check_calls(calls: list[dict[str, Any]], onnx_path: Path, names: list[str]) -> list[list[Any]]:
    """Refuse a graph that answers a call the forward made (one of each form, :func:`captured_calls`) otherwise than the
    sub-network did there: the sizes its calls differ in are the ones it was exported to take, and what the forward set
    on it before the call is in that answer. Returns the shape the graph states for each input, a free axis by its
    name."""
    session = _session(onnx_path)
    for call in calls:
        if "tensors" in call and (told := _apart(session, names, call["tensors"], _heads(call["gave"]))):
            raise PredictorError(
                f"The graph '{onnx_path.stem}' answers a call the model's forward made, on inputs of"
                f" {[list(x.shape) for x in call['tensors']]}, otherwise than torch ({told}).",
                "Compute what depends on the inputs' sizes with symbolic sizes, with no branch on them, and hand the"
                " sub-network as an input what the forward sets on it.",
            )
    return [list(given.shape) for given in session[0].get_inputs()]


def _apart(
    session: tuple[Any, list[tuple[list[int], bool]]],
    names: list[str],
    inputs: Sequence[torch.Tensor],
    wanted: list[np.ndarray],
) -> str | None:
    """How the graph of ``session`` (:func:`_session`) lands from torch's ``wanted`` on ``inputs`` past what rounding
    explains, on the first such head (:func:`_differ`)."""
    graph, lists = session
    try:
        heads = _heads(graph.run(None, {name: x.cpu().numpy() for name, x in zip(names, inputs, strict=True)}))
    except Exception as error:  # a graph that fixed an axis refuses the other shape outright
        return f"it fails, {type(error).__name__}"
    return _differ(wanted, heads, lists)


def _differ(
    wanted: list[np.ndarray], got: list[np.ndarray], lists: Sequence[tuple[list[int], bool]] = ()
) -> str | None:
    """The first of ``got``, one array per head, that rounding does not explain from ``wanted``, told (:func:`_gap`).
    The heads of each of ``lists`` (:func:`_lists`) are taken together where they differ in place: rounding has a row at
    a threshold in or out, and swaps two of a ranking at a near tie. By the rows one side alone holds, in any order for
    a ranking: past a thousandth, or one of a hundred, another answer, as is a list whose scores come in another
    order."""
    if len(got) != len(wanted):
        return f"{len(got)} tensors for {len(wanted)}"
    gaps = [_gap(want, have) for want, have in zip(wanted, got, strict=True)]
    for indices, ranked in lists:
        if all(gaps[index][0] <= 1 for index in indices):
            continue
        scores = [index for index in indices if wanted[index].ndim == 1 and wanted[index].dtype.kind == "f"]
        if ranked and scores and all(gaps[index][0] > 1 and len(wanted[index]) == len(got[index]) for index in scores):
            continue
        rows = max(len(side) for index in indices for side in (wanted[index], got[index]))
        apart = _rows_apart([(wanted[index], got[index]) for index in indices], ranked)
        told = f"{apart} of the {rows} rows of a list differ from torch's"
        near = apart <= max(rows // 1000, rows >= 100)
        if near:
            _log.warning(f"The graph rounds a near tie otherwise than torch: {told}.")
        for index in indices:
            gaps[index] = 0.0 if near else math.inf, told
    return next((told for gap, told in gaps if gap > 1), None)


def _lists(model: Any) -> list[tuple[list[int], bool]]:
    """The outputs of ``model`` that make each list a detector keeps: their first axis as long as the values of the
    inputs decide, those of one length one list. Each with whether a score ranks it: one of them at least is read at the
    places a ``TopK`` gives."""
    ranked: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "TopK":  # the places alone: a threshold its values or a comparison give orders nothing
            ranked.update(node.output[1:])
        elif node.op_type == "NonMaxSuppression" or (
            node.op_type not in ("Greater", "GreaterOrEqual", "Less", "LessOrEqual")
            and ranked.intersection(_read(node))
        ):
            ranked.update(node.output)
    lists: dict[str, list[int]] = {}
    for index, output in enumerate(model.graph.output):
        dims = output.type.tensor_type.shape.dim
        # torch names a size the values decide u0, u1, ..., one of the inputs s0, s1, ...
        if dims and re.search(r"\bu\d+\b", dims[0].dim_param):
            lists.setdefault(dims[0].dim_param, []).append(index)
    return [(heads, any(model.graph.output[index].name in ranked for index in heads)) for heads in lists.values()]


def _rows_apart(pairs: list[tuple[np.ndarray, np.ndarray]], ranked: bool = True) -> int:
    """The rows one side of ``pairs``, the outputs of one length as torch and as the graph give them, holds and the
    other does not, each row its values in every output and matched once, in any order where they are ``ranked`` and in
    torch's otherwise. A value is held by one within 1e-5 and a ten-thousandth of its output's root mean square, an
    integer by itself alone."""
    sides = [side for pair in pairs for side in pair]
    rows = max(len(side) for side in sides)
    lengths = [len(side) for side in pairs[0]]
    if any(want.shape[1:] != got.shape[1:] or [len(want), len(got)] != lengths for want, got in pairs) or not all(
        np.isfinite(side).all() for side in sides
    ):
        return max(rows, 1)
    if 0 in lengths:
        return rows
    units = [
        0.5
        if all(np.array_equal(side, np.rint(side)) for side in pair)
        else 1e-5 + 1e-4 * float(np.sqrt(np.mean(np.square(pair[0], dtype=np.float64))))
        for pair in pairs
    ]
    want, got = (
        torch.cat(
            [
                torch.from_numpy((pair[side] / unit).astype(np.float32)).reshape(lengths[side], -1)
                for pair, unit in zip(pairs, units, strict=True)
            ],
            dim=1,
        )
        for side in (0, 1)
    )
    if len(want) == len(got):
        moved = (want - got).abs().amax(1) > 1
        want, got = want[moved], got[moved]
    if not len(want):
        return 0

    def near(side: torch.Tensor) -> Iterator[torch.Tensor]:
        """Which of torch's rows hold each of ``side``."""
        return (torch.cdist(part, want, p=math.inf) <= 1 for part in side.split(1024))

    if ranked:  # a row goes to the first that holds it
        first = [
            [torch.where(held.any(1), held.int().argmax(1), len(want)) for held in near(side)] for side in (want, got)
        ]
        counts = [torch.cat(at).bincount(minlength=len(want) + 1)[:-1] for at in first]
        matched = int(torch.minimum(*counts).sum())
    else:  # to the first past the last one's
        matched = past = 0
        for held in (row[past:] for part in near(got) for row in part.numpy()):
            if held.any():
                past += int(held.argmax()) + 1
                matched += 1
    return max(len(want), len(got)) - matched


def _session(onnx_path: Path) -> tuple[Any, list[tuple[list[int], bool]]]:
    """The graph at ``onnx_path`` on the host, its normalizations computed in float64 (:func:`_float64_norms`), and its
    :func:`_lists`."""
    model = _require("onnx").load(str(onnx_path))
    lists = _lists(model)
    model = _float64_norms(model)
    session = _require("onnxruntime").InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return session, lists


def _float64_norms(model: Any) -> Any:
    """``model``, an ONNX ``ModelProto``, rewritten in place: each ``InstanceNormalization`` and ``LayerNormalization``
    computed in float64. ONNX Runtime's CPU kernels sum what one normalizes in float32: over a smooth channel, or a whole
    feature map, a 3-D nnU-Net lands 0.57 off torch and a mask decoder 0.05, where in float64 they land 0.01 and 3e-5
    off, so the graph would be refused for the kernel, not for itself."""
    from onnx import helper, parser

    # A function per form: its values are named apart from the graph's own.
    opset = next(held.version for held in model.opset_import if not held.domain)
    header = f'<domain: "float64", opset_import: ["": {opset}]>'
    functions = [
        header
        + """ InstanceNormalization3 <epsilon: float = 1e-5> (x, scale, bias) => (y) {
            lane = Constant <value = int64[3] {0, 0, -1}> ()
            flat = Reshape (x, lane)
            wide = Cast <to = 11> (flat)
            pixels = Shape <start = 2> (wide)
            unit = ConstantOfShape <value = double[1] {1.0}> (pixels)
            normal = LayerNormalization <axis = 2, epsilon: float = @epsilon> (wide, unit)
            narrow = CastLike (normal, x)
            channel = Constant <value = int64[1] {1}> ()
            scales = Unsqueeze (scale, channel)
            shifts = Unsqueeze (bias, channel)
            scaled = Mul (narrow, scales)
            shifted = Add (scaled, shifts)
            shape = Shape (x)
            y = Reshape (shifted, shape)
        }"""
    ]
    for given in (["x", "scale"], ["x", "scale", "bias"]):
        functions.append(
            f"{header} LayerNormalization{len(given)} <axis: int = -1, epsilon: float = 1e-5, stash_type: int = 1>"
            f" ({', '.join(given)}) => (y) {{ {' '.join(f'{name}64 = Cast <to = 11> ({name})' for name in given)}"
            " normal = LayerNormalization <axis: int = @axis, epsilon: float = @epsilon>"
            f" ({', '.join(f'{name}64' for name in given)}) y = CastLike (normal, x) }}"
        )
    model.functions.extend(map(parser.parse_function, functions))
    model.opset_import.append(helper.make_opsetid("float64", 1))
    for node in model.graph.node:
        if node.op_type in ("InstanceNormalization", "LayerNormalization"):
            node.domain, node.op_type = "float64", f"{node.op_type}{len(node.input)}"
    return model


def _check_free_sizes(
    module: torch.nn.Module,
    examples: tuple[torch.Tensor, ...],
    onnx_path: Path,
    names: list[str],
    free: _Free,
    bounded: bool,
    called: bool,
    padded: bool,
) -> tuple[list[str], set[tuple[int, int]]]:
    """Refuse a graph that answers otherwise than torch (:func:`_gap`) at a size it leaves free: it follows the
    example's branch at every size. A condition of the forward's own code is a branch (:class:`_Branched`) where torch
    takes a size that turns it (:func:`_turned`), or where none can be tried; one of torch's, where the graph answers
    otherwise there; sizes the trace ties, where torch takes one moved alone. The graph is then held to torch where no
    condition tells: each size at its smallest, all of them longer by multiples of 32 and by one step (odd), or shorter
    for a window (``bounded``). torch must take one, but for a graph held to its forward's calls too (``called``).
    ``padded``: a run pads a case to the multiples the network states, which a refusal then names. Returns the other
    conditions, but one the graph answers as torch without, and the spatial axes of the outputs (output, axis) that
    keep the first input's extent at every size tried."""
    session = functools.cache(functools.partial(_session, onnx_path))
    most = max(2**20, sum(x.numel() for x in examples))  # as much memory as the examples
    taken: set[tuple[tuple[int, ...], ...]] = set()  # the windows torch took
    alike: list[set[tuple[int, int]]] = []  # at each, the output axes of the first input's extent

    @functools.cache
    def answers(shapes: tuple[tuple[int, ...], ...]) -> str | None:
        """How the graph lands from torch on inputs of ``shapes``, "" where as it does; None where torch refuses them."""
        inputs = _resized_inputs(examples, shapes)
        try:
            want = _run(module, inputs)
        except Exception:
            return None
        taken.add(tuple(shape[1:] for shape in shapes))
        alike.append(
            {
                (at, axis)
                for at, answer in enumerate(want)
                for axis in range(2, len(shapes[0]))
                if answer.ndim == len(shapes[0]) and answer.shape[axis] == shapes[0][axis]
            }
        )
        return _apart(session(), names, inputs, want) or ""

    def holds(shapes: tuple[tuple[int, ...], ...]) -> None:
        """Refuse a graph that answers otherwise than torch on inputs of ``shapes``."""
        if told := answers(shapes):
            raise PredictorError(
                f"The graph '{onnx_path.stem}' answers otherwise than torch ({told}) on inputs of"
                f" {' and '.join(str(list(shape)) for shape in shapes)}: it is not the forward there.",
                "Make the forward the exporter traces the one torch runs (no branch on torch.compiler.is_compiling, nor"
                " on a size of 1), or give the model a fixed patch_size.",
            )

    def turns(moved: dict[Any, int], together: bool, own: bool) -> str | None:
        """:func:`answers` at the sizes ``moved``, the others as at the example or moved ``together`` with them, less
        where too large, cut to a power of two or halved (96 to 64 is still a multiple of 32, 112 to 56 one of 14). A
        doubt where none is small enough: "" of the forward's ``own`` condition, None of torch's."""
        by = next(size - free.values[symbol] for symbol, size in moved.items()) if together else 0
        wanted = {symbol: value + (by if symbol not in free.batch else 0) for symbol, value in free.values.items()}
        tried = []
        for less in (lambda size, k: min(size, 2**20 >> k), operator.rshift):
            for k in range(20):
                others = {s: max(1, less(size, k) // free.unit[s]) * free.unit[s] for s, size in wanted.items()}
                if sum(map(math.prod, shapes := free.shapes(others | moved))) <= most:
                    tried.append(answers(shapes))
                    break
        return next((told for told in tried if told is not None), None if tried or not own else "")

    values = {symbol: value for symbol, value in free.values.items() if symbol not in free.batch}
    at, axes = free.shapes(), set(free.fixed)
    if values or not called:
        holds(at)
    sizes = {(index, axis): size for index, row in enumerate(free.sizes) for axis, size in enumerate(row)}
    named = {(index, axis): f"'{names[index]}'[{axis}]" for index, axis in sizes}
    kept = [f"{named[index, axis]} == {at[index][axis]}" for index, axis in sorted(axes)]
    needed = [f"{named[at]} == {size}" for at, size in sizes.items() if size.free_symbols and str(size) != named[at]]
    for symbol in values:
        tied = {place for place, size in sizes.items() if symbol in size.free_symbols}
        # doubled or halved, a size is still a multiple of what the forward needs
        for (index, axis), by in itertools.product(sorted(tied), (2, 0.5)) if len(tied) > 1 else ():
            untied = [list(shape) for shape in at]
            untied[index][axis] = int(by * at[index][axis])
            if not tied <= axes and untied[index][axis] > 1 and answers(tuple(map(tuple, untied))) is not None:
                axes |= tied
                kept.append(" == ".join(named[place] for place in sorted(tied)))
    multiple, turned = 64 if axes else 1, _turned(free)
    for condition, own in free.conditions.items():
        tries = ((power, turns(moved, by, own)) for power, moved in turned.get(condition, ()) for by in (False, True))
        power, told = next(((power, told) for power, told in tries if told is not None), (0, None))
        doubt = condition not in turned  # one that cannot be computed
        if told or (own and (doubt or told is not None)):
            axes |= {place for place, size in sizes.items() if condition.free_symbols & size.free_symbols}
            multiple = max(multiple, 64 if doubt else 2 * power)
            kept.append(str(condition))
        elif told is None:  # else the graph answers as torch where the condition does not hold
            needed.append(str(condition))
    if axes:
        # the multiples a refusal names are ones torch takes: not 32 for a network of patches of 14
        past = free.shapes({symbol: (value // multiple + 1) * multiple for symbol, value in values.items()})
        advised = padded and multiple < 64 and answers(past) == ""
        raise _Branched(onnx_path.stem, axes, kept, multiple if advised else 64)
    least = {symbol: free.unit[symbol] for symbol in values}
    moved, next_to = {}, {}
    for nth, (symbol, value) in enumerate(values.items()):
        by, unit = 1 + nth % 3, free.unit[symbol]
        moved[symbol] = max(unit, value - by * unit) if bounded else value + by * math.lcm(math.gcd(value, 32), unit)
        next_to[symbol] = moved[symbol] if bounded else value + free.step[symbol]
    for other in (*({symbol: size} for symbol, size in least.items()), least, moved, next_to) if values else ():
        holds(free.shapes(other))
    if values and not called and len(taken) < 2:
        raise PredictorError(
            f"Of the inputs the graph '{onnx_path.stem}' is checked on, torch takes none but the example's"
            f" {list(at[0])}: nothing says the graph holds at another shape.",
            "Give the model a fixed patch_size.",
        )
    if needed:
        print(f"[KonfAI] {onnx_path.name} takes for granted {' and '.join(needed)}")
    return needed, set.intersection(*alike) if len(taken) > 1 else set()


def _output_names(name: str, count: int) -> list[str]:
    """What a graph of ``count`` heads names its outputs."""
    return [f"{name}_{at}" for at in range(count)] if count > 1 else [name]


def model_manifest(
    model: str | None,
    shapes: list[tuple[int, ...]],
    groups: list[str],
    output_channels: list[int],
    output_module: list[str],
    *,
    parameters: bool,
    opset: int = 18,
    input_name: str = "input",
    output_name: str = "output",
    output_group: str = "output",
    patch_overlap: list[int] | None = None,
    extend_slice: int = 0,
    pad_value: float | str | None = None,
    placement: Placement = "pad",
    patch_stride: list[float] | None = None,
    extra_manifest: dict[str, Any] | None = None,
    dynamic: bool = False,
) -> dict[str, Any]:
    """The manifest of the graph file ``model`` (``None``: a forward of the app's extension, which the caller names),
    which reads one input of ``shapes`` per group of ``groups`` and ends on the heads ``output_module``, each of its
    ``output_channels`` (listed under ``outputs`` where there are several), and whose model holds ``parameters`` a
    checkpoint sets; the other keys as :func:`export_to_onnx` takes them."""
    input_shape = shapes[0]
    spatial = list(input_shape[2:])
    dim = len(spatial)
    several = len(output_module) > 1
    outputs = [
        {"name": name, "group": output_group, "channels": count, "dtype": "f32"}
        for name, count in zip(_output_names(output_name, len(output_module)), output_channels, strict=True)
    ]
    manifest: dict[str, Any] = {
        "konfai_edge_manifest": MANIFEST_VERSION,
        **({} if model is None else {"model": model}),
        "parameters": parameters,
        "opset": opset,
        "output_module": output_module if several else output_module[0],
        "input": {"name": input_name, "group": groups[0], "channels": input_shape[1], "dtype": "f32"},
        "output": outputs[0],
        "patch": {
            # Zeros: one window per case, the whole of it.
            "size": [0] * len(spatial) if dynamic else spatial,
            "overlap": patch_overlap,
            "dim": dim,
            "extend_slice": extend_slice,
            # What pads a patch past the volume (after it under placement pad, on both sides otherwise): 0 unless
            # the config pins a value, "edge" for the volume's edge voxel, or "min" for the minimum of the window read.
            "pad_value": pad_value if isinstance(pad_value, str) else float(pad_value or 0.0),
            # Where the windows of an axis sit, konfai's Patch.placement: pad, end or spread
            # (konfai.utils.utils.get_patch_slices_from_shape). Under end a Gaussian blend's weight is floored at
            # its min_weight, 1e-3.
            "placement": placement,
        },
        "geometry": {"mode": "preserve_from_input"},
    }
    if several:
        manifest["outputs"] = [
            {"name": output["name"], "module": head} | output
            for output, head in zip(outputs, output_module, strict=True)
        ]
    if patch_stride is not None:
        manifest["patch"]["stride"] = patch_stride
    if len(shapes) > 1:
        manifest["reads"] = [
            {"group": group, "channels": shape[1]} for group, shape in zip(groups[1:], shapes[1:], strict=True)
        ]
    if extra_manifest:
        manifest.update(extra_manifest)
    if patch_overlap is None:
        manifest.setdefault("blend", "Overwrite")
    return manifest


def export_to_onnx(
    model: Network,
    output_dir: str | Path,
    example_input: torch.Tensor | tuple[torch.Tensor, ...],
    output_module: list[str] | None = None,
    *,
    opset: int = 18,
    input_name: str = "input",
    output_name: str = "output",
    input_group: str | list[str] = "Volume_0",
    output_group: str = "output",
    patch_overlap: list[int] | None = None,
    extend_slice: int = 0,
    pad_value: float | str | None = None,
    placement: Placement = "pad",
    patch_stride: list[float] | None = None,
    extra_manifest: dict[str, Any] | None = None,
    dynamic: bool = False,
    padded: bool = True,
    batch: bool = True,
    trained: Sequence[int] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Export ``model`` to ``output_dir/model.onnx`` (+ ``manifest.json``).

    Parameters
    ----------
    model:
        A frozen KonfAI ``Network`` (or any module exposing ``named_forward``).
    output_dir:
        Directory to write ``model.onnx`` and ``manifest.json`` into.
    example_input:
        A fixed-shape example patch ``[N, C, (Z), Y, X]``, or one per group the model reads, in the
        order its graph takes them; the ONNX is exported at these exact shapes (no dynamic axes). When a
        ModelPatch of the graph cuts it into several patches, an export whose head would see only the last
        one is refused. Its values are not read: every check runs on smooth ones of its own.
    input_group:
        The group the first example holds, or one group per example. The manifest's ``input`` names the first;
        each later one is a ``reads`` entry, in graph order, unless ``extra_manifest`` states its own ``reads``.
    output_module:
        Dotted names of the inference heads to export (see :func:`list_output_modules`). When omitted, :func:`select_inference_head` picks the terminal floating-point head. Several heads
        export as one graph that gives each from one forward, as outputs ``<output_name>_<i>``: each of the window's
        extent, and the manifest's ``outputs`` lists them (``output`` is the first).
    patch_overlap:
        Per-axis voxel overlap. None retains KonfAI's case-dependent fixed-patch
        overlap and last-patch assignment. An explicit zero list means disjoint patches.
    placement:
        The ``Patch.placement`` the config states, written into the manifest's patch.
    patch_stride:
        Per-axis unrounded step between windows under placements ``end`` and ``spread``, which ``patch_overlap``
        rounds; written into the manifest's patch when given.
    opset:
        ONNX opset, 18 or later (the dynamo exporter implements 18).
    dynamic:
        Leave every spatial axis free: the graph takes the whole case as one window, which the manifest's
        ``patch.size`` of zeros says, and is refused where it cannot. Otherwise the window's are left free where the
        graph takes them. The returned manifest's ``free``, which ``manifest.json`` does not hold, states what they
        are multiples of (the network's :meth:`downsampling_factor`), absent where the graph keeps the window's size.
    padded:
        Under ``dynamic``, a run pads the whole case to those multiples. False for one that reads it with no ``Patch``,
        at the size it is of: the graph is then held to torch at every size.
    batch:
        A run batches windows, and hands the graph any number of them: a forward whose answer for a window hangs on
        its batch is refused. A run of one window at a time (``batch_size: 1``) takes that forward too: its graph keeps
        the batch at 1, as does, with a warning, that of a forward whose answers do not show it.
    trained:
        Write the graphs KonfAI Edge trains the model from too (:func:`_export_trained`), the manifest's ``trained``,
        on windows of this size, the example's for an empty one. Where they do not export, a warning says why, and the
        rest is written as without.

    Returns
    -------
    ``(onnx_path, manifest)``: the written ONNX path and the manifest dict (also written
    to ``manifest.json``), whose ``conditions`` say what the graph's sizes hang on: ``kept``, where the
    window it keeps holds, and ``needed``, what it takes for granted of the sizes left free.
    """
    if placement not in get_args(Placement):
        raise PredictorError(f"placement '{placement}' is none of {', '.join(get_args(Placement))}.")
    if isinstance(pad_value, str) and pad_value not in ("edge", "min"):
        raise PredictorError(f"pad_value '{pad_value}' is none of 'edge', 'min' or a number.")
    out_dir = Path(output_dir)
    onnx_path = out_dir / "model.onnx"

    _routed(model)
    given = example_input if isinstance(example_input, tuple) else (example_input,)
    # one window: a graph that fixes its batch takes a single one, and a free batch is traced on two copies
    examples = tuple(_smooth((1, *x.shape[1:]), x.dtype, at).to(x.device) for at, x in enumerate(given))
    groups = [input_group] if isinstance(input_group, str) else list(input_group)
    if len(groups) != len(examples):
        raise PredictorError(
            f"{len(examples)} example inputs, {len(groups)} input group(s): give one group per example."
        )
    try:
        heads = output_module or [select_inference_head(model, *examples)]
        shapes = _head_shapes(model, examples, heads)
    except KonfAIError:
        raise
    except Exception as error:
        raise PredictorError(
            f"The model fails on a window of {list(examples[0].shape[2:])} pixels, {examples[0].shape[1]} channel(s):"
            f" {type(error).__name__}: {error}",
            "Pass patch_size, the window the model reads.",
        ) from error
    several = len(heads) > 1
    for head, shape in zip(heads, shapes, strict=True):
        # Each head is assembled on the input's windows, as konfai's OutputDataset assembles each output.
        if several and tuple(shape[2:]) != tuple(examples[0].shape[2:]):
            raise PredictorError(
                f"The head '{head}' gives an extent of {list(shape[2:])} for windows of {list(examples[0].shape[2:])}:"
                " one pass of the network assembles heads of the window's extent alone.",
                "Export it apart, as its own output.",
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    owned_destination(out_dir / "manifest.json")  # refused before the graph is written over the one beside it

    wrapper = _NamedHead(model, heads).eval()
    names = [input_name] + [f"{input_name}_{at}" for at in range(1, len(examples))]
    outputs = _output_names(output_name, len(heads))
    padded = padded or not dynamic
    multiples = _multiples(model if padded else None, examples[0].dim() - 2)
    free: list[int] | None = multiples  # a graph of the whole case takes a smaller window too
    kept: list[str] = []
    write = functools.partial(
        _write_onnx,
        examples=examples,
        input_names=names,
        opset=opset,
        multiples=multiples if padded else (),
    )
    sizes: list[dict[str, Any]] = [{"dynamic": dynamic}]
    # a run pads a free axis to the multiple the graph names it by (``4*window2``): torch's own names state none
    if not dynamic or any(multiple > 1 for multiple in multiples):
        sizes.insert(0, {"dynamic": True, "named": True, "bounded": not dynamic})
    attempts = [(axes, windows) for axes in sizes for windows in ([True] if batch else [True, False])]
    while True:
        axes, windows = attempts.pop(0)
        try:
            _, needed = write(wrapper, onnx_path=onnx_path, output_names=outputs, **axes, batch=windows)
            break
        except Exception as error:
            told = _told(error)
            if isinstance(error, _Alike):
                _log.warning(f"{onnx_path.name} takes one window at a time: {told}")
                if (axes, False) not in attempts:
                    attempts.insert(0, (axes, False))
            elif not attempts:
                raise
            elif axes is attempts[0][0]:
                _log.info(f"{onnx_path.name} is tried otherwise: {told}")
            elif dynamic:
                _log.warning(f"{onnx_path.name} does not name the multiples {multiples} a run pads to: {told}")
            else:  # a graph that fixes its window is exported at its size
                free = None
                kept = getattr(error, "conditions", [f"'{names[0]}' is of {list(examples[0].shape[2:])} pixels"])
                level = logging.WARNING if isinstance(error, _Branched) else logging.INFO
                _log.log(level, f"{onnx_path.name} keeps the window's size: {told}")
    states = {}
    if trained is not None:
        read = [example.new_empty((*example.shape[:2], *(trained or example.shape[2:]))) for example in examples]
        try:
            with staged_files(out_dir) as staging:  # both graphs or none
                trains = _export_trained(model, read, staging, functools.partial(write, **axes, batch=windows))
            states["trained"] = trains
        except Exception as error:  # a prediction reads neither
            told = next(iter(_told(error).splitlines()), type(error).__name__)
            _log.warning(f"KonfAI Edge will not fine-tune this model: its training graph does not export: {told}")
        finally:
            _routed(model)
    written = _require("onnx").load(str(onnx_path), load_external_data=False)
    manifest = model_manifest(
        onnx_path.name,
        [tuple(int(size) for size in example.shape) for example in examples],
        groups,
        [int(shape[1]) for shape in shapes],
        heads,
        parameters=_holds_weights(model),
        opset=next(held.version for held in written.opset_import if not held.domain),
        input_name=input_name,
        output_name=output_name,
        output_group=output_group,
        patch_overlap=patch_overlap,
        extend_slice=extend_slice,
        pad_value=pad_value,
        placement=placement,
        patch_stride=patch_stride,
        extra_manifest=(extra_manifest or {}) | states | {"conditions": {"kept": kept, "needed": needed}},
        dynamic=dynamic,
    )
    owned_destination(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if free is not None:
        manifest["free"] = free
    return onnx_path, manifest


@contextmanager
def _config_environment(config_file: Path, root: str) -> Iterator[None]:
    """Read ``config_file`` as a PREDICTION under ``root`` would: a private copy beside it (reading rewrites a config,
    and a relative model YAML resolves against its directory) named by ``KONFAI_config_file``, the config's directory
    on ``sys.path`` so a classpath beside it imports. The copy and every ``KONFAI_*`` variable are restored after."""
    import sys

    previous = {key: value for key, value in os.environ.items() if key.startswith("KONFAI_")}
    descriptor, name = tempfile.mkstemp(
        suffix=config_file.suffix, prefix=f".{config_file.stem}.", dir=config_file.parent
    )
    os.close(descriptor)
    private = Path(name)
    shutil.copyfile(config_file, private)
    os.environ.update(
        KONFAI_config_file=str(private), KONFAI_CONFIG_MODE="Done", KONFAI_ROOT=root, KONFAI_STATE="PREDICTION"
    )
    sys.path.insert(0, str(config_file.parent))
    try:
        yield
    finally:
        sys.path.remove(str(config_file.parent))
        for key in [key for key in os.environ if key.startswith("KONFAI_")]:
            del os.environ[key]
        os.environ.update(previous)
        private.unlink(missing_ok=True)


def _clean(value: Any) -> Any:
    """A YAML ``None`` in either spelling, as ``None``."""
    return None if value in (None, "None") else value


def _window(dataset: dict[str, Any]) -> list[int] | None:
    """The ``Patch.patch_size`` of a ``Dataset`` section, KonfAI's own where it is left out; ``None``, the whole case."""
    from konfai.data.patching import DatasetPatch

    patch = _clean(dataset.get("Patch", {}))
    if patch is None:
        return None
    default = inspect.signature(DatasetPatch).parameters["patch_size"].default
    window = _clean((patch if isinstance(patch, dict) else {}).get("patch_size", default))
    return None if window is None else [int(side) for side in window]


def _training_window(config_path: Path, rank: int) -> list[int]:
    """The window of ``rank`` axes the training config reads; empty where it reads a case whole along one."""
    from konfai.utils.config import _inline, _load_tree

    tree = _load_tree(config_path)
    _inline(tree)
    window = _window((tree.get("Trainer") or {}).get("Dataset") or {}) or []
    sides = [side for side in window if side != 1]
    return sides if len(sides) == rank and min(sides) > 0 else []


def _module_path(layer: str) -> str:
    """The module an ``outputs_dataset`` key names, as the routed graph names its outputs (the predictor's own
    reading of the key)."""
    from konfai.network.network.base import strip_accumulated

    return strip_accumulated(layer).replace(":", ".")


def _in_channels(model_section: dict[str, Any]) -> int | None:
    """The model block's ``nb_channel``, else its ``in_channels``, else its first ``channels``."""
    for block in model_section.values():
        if not isinstance(block, dict):
            continue
        channels = block.get("channels")
        first = channels[0] if isinstance(channels, list) and channels else None
        for count in (block.get("nb_channel"), block.get("in_channels"), first):
            if isinstance(count, int):
                return count
    return None


def export_prediction(
    prediction_file: str | Path,
    output_dir: str | Path,
    checkpoint: str | Path | None = None,
    *,
    patch_size: list[int] | None = None,
    in_channels: int | None = None,
    output_module: str | None = None,
    root: str = "Predictor",
    data: str | Path | None = None,
    training_file: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """The model ``prediction_file`` builds, holding ``checkpoint``'s weights (the ones it builds with for ``None``),
    as ``model.onnx`` + ``manifest.json`` in ``output_dir`` (:func:`export_to_onnx`). The window, its overlap,
    placement and padding come from ``Dataset.Patch``, the groups the graph reads from the input groups of
    ``groups_src`` (one channel each past the first), the input channels from the model block, the heads the graph
    ends on from ``outputs_dataset`` (the last floating-point output for none). ``patch_size``, ``in_channels`` and
    ``output_module`` override them. A 2.5-D patch (``[1, H, W]``) exports its 2-D slice, free under ``[1, 0, 0]``; a
    patch of zeros, the whole case. A model naming sub-networks (``Model.graphs``) exports each as a graph of its own
    instead, as its forward calls them on the dataset's cases, which KonfAI predicts here until each was called
    (:func:`export_graphs`), and the manifest's ``forward.graphs`` names them; the path returned is then the
    manifest's, and the manifest returned lists under ``unnamed``, which ``manifest.json`` does not, the sub-networks
    whose graph holds another part's weight, the checkpoint's own. ``data`` is the folder the relative
    ``dataset_filenames`` are read from, KonfAI's own where the config leaves them out, the working one for ``None``.
    ``training_file`` is the config the model trains from, whose window the graphs of a training take: none is written
    for ``None``. Without a checkpoint, the graphs then hold the weights its TRAIN starts from, those of its
    ``pretrained_from`` or a draw, and the manifest says so (``initial``). The caller's file is never written."""
    from konfai.data.data_manager import DataPrediction
    from konfai.data.patching.blend import blend_overlap
    from konfai.network.network import ModelLoader
    from konfai.network.network.model import graph_module
    from konfai.utils.config import _inline, _load_tree, apply_config
    from konfai.utils.runtime import safe_torch_load
    from konfai.utils.uri import is_uri
    from konfai.utils.utils import resolve_overlap

    config_path = Path(prediction_file).resolve()
    if not config_path.is_file():
        raise ConfigError(f"The prediction config '{config_path}' does not exist.")
    tree = _load_tree(config_path)
    _inline(tree)  # a prediction of the first case writes the tree elsewhere, where an include would not resolve
    section = tree.get(root) or {}
    model_section: dict[str, Any] = section["Model"] if isinstance(section.get("Model"), dict) else {}
    if not model_section.get("classpath"):
        raise ConfigError(f"'{config_path}' names no {root}.Model.classpath.")
    dataset = section["Dataset"] = section.get("Dataset") or {}
    given = _clean(dataset.get("Patch", {}))  # left out, it is KonfAI's own; None, the whole case
    patch: dict[str, Any] = given if isinstance(given, dict) else {}
    groups = [
        group_src
        for group_src, src in (dataset.get("groups_src") or {}).items()
        if isinstance(src, dict)
        for group in (src.get("groups_dest") or {}).values()
        if isinstance(group, dict) and group.get("is_input", True)
    ] or ["Volume_0"]

    window = _window(dataset)
    declared = window or []
    asked = list(patch_size or declared)  # none: the model reads the case whole, sized below by its dimension
    size = [max(0, side) for side in asked if side != 1] or asked  # an axis of 1 is not the network's
    whole = not any(size)
    if not whole and 0 in size:
        raise ConfigError(
            f"patch_size {asked} frees some axes and fixes others; the export fixes every axis, or frees them all.",
            "Set every axis of patch_size, or every axis to 0 (but an axis of 1, the slice a 2-D network reads).",
        )
    raw_overlap = _clean(patch.get("overlap"))
    if isinstance(raw_overlap, list) and len(raw_overlap) == len(declared) != len(size):
        sides = asked if len(asked) == len(declared) else declared
        raw_overlap = [value for value, side in zip(raw_overlap, sides, strict=True) if side > 1]
    if isinstance(raw_overlap, bool) or (isinstance(raw_overlap, int) and raw_overlap < 0):
        raw_overlap = None
    placement = _clean(patch.get("placement")) or "pad"
    raw_pad = _clean(patch.get("pad_value"))
    pad_value: float | str = (
        float(raw_pad)
        if isinstance(raw_pad, (int, float)) and not isinstance(raw_pad, bool)
        else "edge"
        if raw_pad == "edge"
        else "min"
    )
    extend = str(patch.get("extend_slice", 0))
    overlap = [0] * len(size) if whole else None if raw_overlap is None else blend_overlap(raw_overlap, size)
    stride = (
        None
        if whole or placement == "pad"
        else resolve_overlap(raw_overlap, size, [side + 1 for side in size], step=True)
    )

    with _config_environment(config_path, root):
        model = ModelLoader(model_section["classpath"]).get_model(train=False)
        if model.patch is not None:
            raise ConfigError(
                "The model tiles its input by a ModelPatch, which the export drops: the graph would run the whole"
                " window through the network in one forward.",
                "Set ModelPatch to None.",
            )
        _routed(model)
        if checkpoint is not None:
            model.load(safe_torch_load(checkpoint, "cpu"), init=False)
        elif training_file is not None:
            with _config_environment(Path(training_file).resolve(), "Trainer"):
                model.pretrained_source = apply_config("Trainer")(ModelLoader)().pretrained_from
                model.load({}, init=True)
        if not size:  # a patch_size of 0 on every axis of the model's
            if not getattr(model, "dim", None):
                raise ConfigError(
                    f"'{config_path}' has its model read each case whole, and the model states no dimension.",
                    "Pass patch_size.",
                )
            size, overlap = [0] * model.dim, [0] * model.dim
        channels = in_channels or _in_channels(model_section) or getattr(model, "in_channels", None)
        if not channels:
            raise ConfigError("The config and the model state no input channel count.", "Pass in_channels.")
        # the whole case, padded to its network's multiples, two of them at least: a normalization takes no single pixel
        multiples = _multiples(model, len(size))
        traced = [max(2, math.ceil(64 / k)) * k for k in multiples] if whole else size
        examples = tuple(torch.empty(1, count, *traced) for count in [channels] + [1] * (len(groups) - 1))
        windows: dict[str, Any] = {
            "patch_overlap": overlap,
            "extend_slice": int(extend) if extend.lstrip("-").isdigit() else 0,
            "pad_value": pad_value,
            "placement": cast(Placement, placement),
            "patch_stride": stride,
            "dynamic": whole,
        }
        padded = window is not None  # KonfAI pads a case where a Patch gives a size, of 0 or not
        graphs = list(_clean(model_section.get("graphs")) or [])
        # the model's section as it was bound: read from the private copy, its defaults written in
        bound = _load_tree(os.environ["KONFAI_config_file"])[root]["Model"]
        classes: dict[str, Any] = _declared_classes(model_section["classpath"], section | {"Model": bound})
        if getattr(model, "full_precision_outputs", False):  # else a run keeps its outputs in float16
            classes["full_precision_outputs"] = True
        if checkpoint is None and training_file is not None:
            classes["initial"] = True
        rank = len(size)
        out_dir = Path(output_dir)
        heads = [output_module] if output_module else list(section.get("outputs_dataset") or {})
        with staged_files(out_dir) as staging:
            if not graphs:
                path, manifest = export_to_onnx(
                    model,
                    staging,
                    examples,
                    [output_module] if output_module else [_module_path(key) for key in heads],
                    input_group=groups,
                    extra_manifest=classes | {"parameters": _holds_weights(model, checkpoint is not None)},
                    # a run of one window at a time needs no other batch (DataPrediction's 0: as many as fit)
                    batch=dataset.get("batch_size", 0) != 1,
                    padded=padded,
                    trained=None if training_file is None else _training_window(Path(training_file), len(size)),
                    **windows,
                )
                told = {"free": manifest.pop("free")} if "free" in manifest else {}
            else:
                if not heads:
                    raise ConfigError(f"'{config_path}' names no outputs_dataset.", "Pass output_module.")
                if data is not None:  # what KonfAI reads for a dataset left out is relative too
                    named = (
                        dataset.get("dataset_filenames")
                        or inspect.signature(DataPrediction).parameters["dataset_filenames"].default
                    )
                    dataset["dataset_filenames"] = [
                        name if is_uri(name) else str(Path(data) / name.removeprefix("default|")) for name in named
                    ]
                loaded, wanted = checkpoint is not None, list(dict.fromkeys([*graphs, *heads]))
                alone = {path: graph_module(model, path) for path in graphs}
                cases, calls = _graph_calls(tree, root, [checkpoint] if checkpoint else [], wanted, alone)
                path = staging / "manifest.json"
                files, unnamed, conditions = export_graphs(
                    model, {path: calls[path] for path in graphs}, staging, "model", cases, whole=whole
                )
                shapes = [tuple(example.shape) for example in examples]
                channels_out = [int(calls[head][0]["answered"][0][1]) for head in heads]
                held = _holds_weights(model, loaded)
                manifest = model_manifest(
                    None, shapes, groups, channels_out, heads, parameters=held, extra_manifest=classes, **windows
                )
                manifest["forward"] = {
                    "class": model_section["classpath"],
                    "graphs": files,
                    "parameters": {path: _holds_weights(module, loaded) for path, module in alone.items()},
                    "conditions": conditions,
                }
                if (
                    whole and padded and max(multiples) > 1
                ):  # what a run pads a case to, which no sub-network's graph names
                    manifest["forward"]["multiples"] = multiples
                if any(getattr(module, "reads_on_host", False) for module in model.modules()):
                    manifest["forward"]["reads_on_host"] = True
                told = {"unnamed": unnamed} if unnamed else {}
            manifest |= _export_enters(section, manifest, staging, rank)
            (staging / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return out_dir / path.name, manifest | told


#: The dtypes a patch an app's ``Fold`` enters may hold: KonfAI Edge holds a patch in float32, which keeps their values.
_EXACT_IN_FLOAT32 = (torch.float32, torch.float16, torch.bfloat16, torch.bool, torch.uint8, torch.int8, torch.int16)


class _Entered(torch.nn.Module):
    """``fold``'s :meth:`~konfai.data.patching.Fold.enter` of ``[1, C, ...]``, as float32."""

    def __init__(self, fold: Any) -> None:
        super().__init__()
        self.fold = fold

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.fold.enter(inputs[0][0])[None].float()  # taken as ``*inputs``, as every graph ``_write_onnx`` frees


def _export_enters(section: dict[str, Any], manifest: dict[str, Any], out_dir: Path, rank: int) -> dict[str, Any]:
    """What KonfAI Edge enters a patch of a head as where the output's ``patch_combine`` is an app's own ``Fold`` that
    overrides :meth:`~konfai.data.patching.Fold.enter`: the graph ``model.<classpath>.enter.onnx`` in ``out_dir``, the
    ``:`` of the classpath written ``.`` as :func:`export_graphs` names a graph, traced on the head's channels with its
    ``rank`` spatial axes free. Under ``patch_combine``, by classpath: the graph, the channels and the dtype ``enter``
    returns, which KonfAI Edge casts the graph's float32 back to, and the class's ``per_model``."""
    from konfai.data.patching import Fold
    from konfai.utils.utils import get_module, module_attribute

    heads = manifest.get("outputs") or [
        {"module": manifest.get("output_module"), "channels": (manifest.get("output") or {}).get("channels")}
    ]
    channels = {_module_path(str(head["module"])): head["channels"] for head in heads}
    entered: dict[str, dict[str, Any]] = {}
    bound_by: dict[str, tuple[dict[str, Any], int]] = {}
    for layer, loaders in (section.get("outputs_dataset") or {}).items():
        for block in (loaders or {}).values():
            block = block if isinstance(block, dict) else {}
            classpath = _clean(block.get("patch_combine"))
            if not isinstance(classpath, str) or ":" not in classpath or _module_path(layer) not in channels:
                continue
            cls = module_attribute(*get_module(classpath, "konfai.data.patching"))
            if not (isinstance(cls, type) and issubclass(cls, Fold)) or cls.enter is Fold.enter:
                continue
            signature = inspect.signature(cls.__init__).parameters
            params = {key: _clean(value) for key, value in block.items() if key in signature}
            bound = (params, int(channels[_module_path(layer)]))
            if bound_by.setdefault(classpath, bound) != bound:
                raise ConfigError(
                    f"Two outputs bind the patch_combine '{classpath}' with other arguments or on other channels, and"
                    " the export enters a patch by one graph per class, traced on its channels.",
                    "Bind it with the same arguments, on heads of the same channels, in every output.",
                )
            if classpath in entered:
                continue
            fold = cls(**params)
            name = f"model.{classpath.replace(':', '.')}.enter"
            example = _smooth([1, bound[1], *[8] * rank], torch.float32)
            with torch.no_grad():
                out = fold.enter(example[0].clone())
            if out.dtype not in _EXACT_IN_FLOAT32:
                raise ConfigError(
                    f"The patch_combine '{classpath}' enters a patch as {str(out.dtype).removeprefix('torch.')}, and"
                    " KonfAI Edge holds a patch in float32, which would round it.",
                    "Enter the patches as float32, or as integers of 16 bits or less.",
                )
            _, needed = _write_onnx(
                _Entered(fold).eval(), (example,), out_dir / f"{name}.onnx", ["input"], ["output"], dynamic=True
            )
            entered[classpath] = {
                "enter": name,
                "channels": int(out.shape[0]),
                "dtype": str(out.dtype).removeprefix("torch."),
                "per_model": bool(cls.per_model),
                "conditions": {"kept": [], "needed": needed},
            }
    return {"patch_combine": entered} if entered else {}


def _declared_classes(classpath: str, section: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What KonfAI Edge, which imports no class, reads of each class the config names by a classpath: under
    ``defaults`` the arguments it declares a default for, under ``schemas`` the schema of the block it binds (types,
    defaults, hints), both keyed by classpath. The model's class (a YAML model, built by no class of its own, has
    none) and each stage of a transform chain named by a classpath (``model:Crop``): KonfAI's own stages are typed by
    the schema of the config itself. Under ``arguments``, what ``section`` hands the model, its training parameters and
    criteria aside: the exported graph holds them, whatever a later run asks."""
    from konfai.config_schema import class_schema, declared_defaults
    from konfai.network.network import ModelLoader
    from konfai.utils.utils import get_module, module_attribute

    loader = ModelLoader(classpath)
    training = inspect.signature(loader.get_model).parameters["konfai_without"].default
    arguments = {
        name: _clean(value)
        for name, value in (section["Model"].get(loader.block_name()) or {}).items()
        if name not in {*training, "outputs_criterions"}
    }
    classes: dict[str, type] = {}
    if not loader._yaml_path():
        # the class the classpath names, not the wrapper a module that is no Network gets
        classes[classpath] = module_attribute(*get_module(classpath, "konfai.models.python"))
    for name in _chain_classpaths(section):
        classes[name] = module_attribute(*get_module(name, "konfai.data.transform"))
    return {
        "defaults": {name: declared_defaults(cls) for name, cls in classes.items()},
        "schemas": {name: class_schema(cls) for name, cls in classes.items()},
        # JSON holds no infinity and no NaN: spelled, as Edge spells them
        "arguments": json.loads(json.dumps(arguments), parse_constant=lambda name: repr(float(name))),
    }


def _chain_classpaths(node: Any) -> list[str]:
    """The stages named by a classpath in every transform chain under ``node`` (a mapping, or a list of one-entry
    mappings and bare names, under a key ending in ``transforms``), their occurrence suffix (``#2``) dropped, in
    order."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and key.endswith("transforms") and isinstance(value, dict | list):
                # A list holds one-entry mappings, or a stage's bare name for one bound with no argument.
                entries = (
                    value
                    if isinstance(value, dict)
                    else [n for e in value for n in (e if isinstance(e, dict) else [e])]
                )
                found += [str(name).split("#", 1)[0] for name in entries if ":" in str(name)]
            found += _chain_classpaths(value)
    elif isinstance(node, list):
        for item in node:
            found += _chain_classpaths(item)
    return list(dict.fromkeys(found))


def _graph_calls(
    tree: dict[str, Any], root: str, checkpoints: list[str | Path], paths: list[str], alone: dict[str, torch.nn.Module]
) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """The cases of ``tree``'s dataset KonfAI predicts, named for a refusal, and what the model's forward calls each
    module of ``paths`` with on them (:func:`captured_calls`, which holds each to ``alone``): one case after the other,
    until each module was called (a branch of the forward a case takes alone), each once, in this process, on the CPU,
    its outputs held in memory, so the run leaves no file."""
    import uuid

    from konfai.api import _workflow_scope
    from konfai.predictor.workflow import build_predict
    from konfai.utils.dataset.memory_file import drop
    from konfai.utils.runtime import execute_distributed_object

    with tempfile.TemporaryDirectory() as scratch, _workflow_scope(1):
        listed = build_predict(models=checkpoints, prediction_file=copy.deepcopy(tree), predictions_dir=scratch)
        listed.dataset.prepare()
        case = listed.dataset.case_names[0]
        for group in listed.dataset.groups_src:
            # a sub-network's axis is left free only where the calls hand it sizes apart, as the number of prompts
            holder = next((d for d in listed.dataset.datasets.values() if d.is_dataset_exist(group, case)), None)
            labels = holder.get_infos(group, case)[1] if holder is not None else {}
            if "Labels" in labels and len(json.loads(labels["Labels"])) < 2:
                raise ConfigError(
                    f"Case '{case}', the one KonfAI predicts to export the sub-networks of Model.graphs, holds"
                    f" fewer than 2 prompts in '{group}': the axis of the prompts would be fixed in their graphs.",
                    "Export on a dataset whose first case holds at least 2 prompts.",
                )
        calls: dict[str, list[dict[str, Any]]] = {path: [] for path in paths}
        walked: list[str] = []
        for case in listed.dataset.case_names:
            if walked and all(calls.values()):
                break
            walked.append(case)
            run = copy.deepcopy(tree)
            predictor = run[root]
            predictor["Dataset"] |= {"subset": [case], "num_workers": 0}
            predictor["torch_compile"] = False  # the hooks run eagerly
            for index, loaders in enumerate((predictor.get("outputs_dataset") or {}).values()):
                for kind in list(loaders or {}):
                    store = f"konfai-export-{uuid.uuid4().hex}/output_{index}"
                    loaders[kind] = {**(loaders[kind] or {}), "dataset_filename": f"{store}:memory"}
            workflow = build_predict(models=checkpoints, prediction_file=run, predictions_dir=scratch)
            try:
                with captured_calls(workflow.model, paths, alone) as seen:
                    execute_distributed_object(workflow, gpu=[], cpu=1, overwrite=True, quiet=True)
            finally:
                for output in workflow.outputs_dataset.values():
                    drop(output.filename)
            for path, made in seen.items():
                for call in made:  # one example of each form over the cases, as over one case's calls
                    if any(kept["form"] == call["form"] for kept in calls[path] if "tensors" in kept):
                        call.pop("tensors", None)
                calls[path] += made
    return ", ".join(walked), calls


def _neighbours(x: torch.Tensor, extend: int) -> torch.Tensor:
    """Each slice of ``x`` ``[1, C, D, H, W]`` with the ``extend`` around it (``extend // 2`` before), as a patch's
    ``extend_slice`` stacks them: ``[D, (extend + 1) * C, H, W]``, each slice's channels in turn, the slices past the
    first and the last reflected."""
    depth = x.shape[2]
    padded = torch.nn.functional.pad(x, (0, 0, 0, 0, extend // 2, -(-extend // 2)), mode="reflect")[0]
    return torch.cat([padded[:, at : at + depth] for at in range(extend + 1)]).transpose(0, 1)


class _Slices(torch.nn.Module):
    """``head``, a 2-D network reading neighbouring slices as channels (:func:`_neighbours`), on every slice of a 3-D
    ``x`` at once: each output ``[D, C, h, w]`` back as ``[1, C, D, h, w]``."""

    def __init__(self, head: torch.nn.Module, extend: int) -> None:
        super().__init__()
        self.head, self.extend = head, extend

    def forward(self, *inputs: torch.Tensor) -> Any:
        (x,) = inputs  # taken as ``*inputs``, as every graph ``_write_onnx`` frees the axes of
        out = self.head(_neighbours(x, self.extend))
        layers = [layer.transpose(0, 1)[None] for layer in (out if isinstance(out, tuple) else (out,))]
        return tuple(layers) if isinstance(out, tuple) else layers[0]


def export_layers(
    model: torch.nn.Module,
    onnx_path: str | Path,
    example: torch.Tensor,
    *,
    extend_slice: int | None = None,
    opset: int = 18,
) -> list[int]:
    """Export every output of ``model``'s routed graph (:func:`list_output_modules`), each named by its dotted path
    as ``outputs_criterions`` names it, as the outputs of one graph at ``onnx_path``, from one forward: a network's
    features at every scale for a consumer that weighs them at run time (a registration's loss), and computes the
    ones it reads alone. :func:`export_to_onnx` gives KonfAI Edge heads of the window's extent.

    The graph takes ``x`` ``[1, C, *spatial]``, its spatial axes free in the network's :meth:`downsampling_factor`
    multiples, larger than the example's too: a network whose forward branches on them is refused. With
    ``extend_slice`` (``0`` included), ``model`` is a 2-D network reading a slice and that many neighbouring slices as
    more channels: the graph takes ``x`` ``[1, C, D, H, W]``, the case, and runs it on every slice (:class:`_Slices`).
    Returns the multiple each spatial axis of ``x`` takes."""
    if example.dtype != torch.float32:
        raise PredictorError(
            f"export_layers takes a float32 example, not {example.dtype}: the graph holds x in float32.",
            "Pass example.float().",
        )
    probe = example if extend_slice is None else _neighbours(example, extend_slice)
    outputs = list_output_modules(model, probe)
    layers = list(dict.fromkeys(name for name, _ in outputs))
    for layer in layers:
        _refuse_one_patch_of_several(model, outputs, layer)
    head: torch.nn.Module = _NamedHead(model, layers)
    graph = (head if extend_slice is None else _Slices(head, extend_slice)).eval()
    multiples = _multiples(model, example.dim() - 2)
    path = Path(onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_onnx(graph, (example,), path, ["x"], layers, opset, True, multiples=multiples)
    return multiples


class _Reach:
    """What a tensor's index along one of its axes reads of ``x``'s spatial axis ``axis``: index ``period * t + r``
    reads ``x`` within ``[step * t + lo[r], step * t + hi[r]]``, nothing where ``lo[r] > hi[r]``."""

    def __init__(self, axis: int, period: int, step: int, lo: list[float], hi: list[float]) -> None:
        self.axis, self.period, self.step, self.lo, self.hi = axis, period, step, lo, hi

    def at(self, u: int) -> tuple[float, float]:
        t, r = divmod(u, self.period)
        return self.step * t + self.lo[r], self.step * t + self.hi[r]

    def through(self, reads: Callable[[int], list[int]], outputs: int, inputs: int) -> _Reach:
        """The reach of an operator's output whose index ``o`` reads the indices ``reads(o)`` of this tensor,
        ``outputs`` indices further reading ``inputs`` further."""
        period = outputs * self.period // math.gcd(inputs, self.period)
        spans = [[self.at(u) for u in reads(r)] for r in range(period)]
        lo = [min((low for low, _ in span), default=math.inf) for span in spans]
        hi = [max((high for _, high in span), default=-math.inf) for span in spans]
        return _Reach(self.axis, period, self.step * math.lcm(inputs, self.period) // self.period, lo, hi)

    def window(self, kernel: int, stride: int, pad: int, dilation: int) -> _Reach:
        """Through a convolution or a pooling: ``o`` reads ``stride * o - pad + j * dilation``, ``j < kernel``."""
        return self.through(lambda o: [stride * o - pad + j * dilation for j in range(kernel)], 1, stride)

    def transposed(self, kernel: int, stride: int, pad: int, dilation: int) -> _Reach:
        """Through a transposed convolution: ``i`` writes ``stride * i - pad + j * dilation``, ``j < kernel``."""
        taps = [pad - j * dilation for j in range(kernel)]
        return self.through(lambda o: [(o + tap) // stride for tap in taps if (o + tap) % stride == 0], stride, 1)

    def union(self, other: _Reach) -> _Reach | None:
        """Both reaches at once, None when they read two axes of ``x`` or move at two strides."""
        if self.axis != other.axis or self.step * other.period != other.step * self.period:
            return None
        period = math.lcm(self.period, other.period)
        spans = [(self.at(r), other.at(r)) for r in range(period)]
        lo, hi = [min(a[0], b[0]) for a, b in spans], [max(a[1], b[1]) for a, b in spans]
        return _Reach(self.axis, period, self.step * period // self.period, lo, hi)

    def field(self) -> int:
        """``2 h + 1``, ``h`` the farthest an index ``o`` reads from its place in ``x``, ``o * step / period``."""
        reach = [
            max(self.step * r - self.period * lo, self.period * hi - self.step * r)
            for r, (lo, hi) in enumerate(zip(self.lo, self.hi, strict=True))
            if lo <= hi
        ]
        return int(2 * -(-max(reach, default=0) // self.period) + 1)


_WHOLE = "whole"  # a tensor each of whose values reads the whole of x
_POINTWISE = {
    "Abs", "Add", "BatchNormalization", "Cast", "Ceil", "Clip", "Div", "Dropout", "Elu", "Equal", "Erf", "Exp",
    "Expand", "Floor", "Greater", "Identity", "InstanceNormalization", "LeakyRelu", "Less", "Log", "Max", "Min",
    "Mul", "Neg", "Not", "Pow", "PRelu", "Reciprocal", "Relu", "Round", "Selu", "Sigmoid", "Sign", "Softplus",
    "Sqrt", "Sub", "Tanh", "Where",
}  # fmt: skip
_BROADCASTING = {
    "Add", "Div", "Equal", "Expand", "Greater", "Less", "Max", "Min", "Mul", "Pow", "PRelu", "Sub", "Where",
}  # fmt: skip


def receptive_fields(
    model: Any, shape: Sequence[int] | None = None, handed: Collection[str] = ()
) -> dict[str, list[int] | None]:
    """The receptive field of each output of ``model`` (an ONNX graph, or its path) on its input ``x``
    ``[N, C, *spatial]``, followed through the graph's kernels, strides, pads, crops and resamplings: per spatial axis
    ``2 h + 1``, ``h`` the farthest a value at index ``o`` of a layer at stride ``S`` reads from ``o * S``, over every
    phase of its upsamplings. A consumer computing a layer on a block of ``x`` reads ``h`` voxels around it. An
    ``InstanceNormalization`` counts as pointwise: its statistics are the consumer's, measured on the whole case (the
    graph's norms). A tensor ``handed`` names, which the consumer measures on the whole case and hands the graph as it
    does those statistics (a mean over the case), reads nothing of ``x``. The field is that of a value away from
    ``x``'s borders: a block reaching a border is padded there by the graph as the case is. None: the output reads the
    whole of ``x`` (a reduction over a spatial axis, attention, a value of one voxel broadcast along the axis it reads,
    a subgraph reading it), or goes through an operator this does not follow. A crop or a pad computed from ``x``'s
    shape is evaluated on a zero ``x`` of ``shape``; without one, what follows it is None. Extents are shape
    inference's, with ``x`` of ``shape`` when given. One it gives neither as a number nor as one of ``x``'s names may
    follow ``x``'s values (a NonZero's count), so a Shape of it reads them. A broadcast's operand it leaves open is
    measured on a zero ``x`` of ``shape``; without ``shape``, it may be a single voxel, as may a name other than the
    output's, and the broadcast is None. A single voxel broadcasts unless inference gives the output one: measured,
    the output's extent may follow another input."""
    import onnx
    from onnx import numpy_helper

    proto = model if isinstance(model, onnx.ModelProto) else onnx.load(str(model), load_external_data=False)
    graph = proto.graph
    dims = {t.name: list(t.dims) for t in graph.initializer}
    x = next(v.name for v in graph.input if v.name not in dims)
    sized = onnx.ModelProto()
    sized.CopyFrom(proto)
    source = next(v for v in sized.graph.input if v.name == x)
    if shape is not None:  # x's extents, for shape inference to give those a broadcast is checked on
        for dim, extent in zip(source.type.tensor_type.shape.dim, shape, strict=True):
            dim.dim_value = extent
    inferred = onnx.shape_inference.infer_shapes(sized, data_prop=True)
    entry = next(v for v in graph.input if v.name == x)

    def names(d: Any) -> set[str]:  # window2, of 4*window2 + 2
        return set(re.findall(r"[^\W\d]\w*", d.dim_param))

    named = set().union(*map(names, entry.type.tensor_type.shape.dim))

    def known(d: Any) -> int | str | None:  # a number, or what x's names make: not a name inference makes up (unk__0)
        return d.dim_value if d.HasField("dim_value") else d.dim_param if names(d) and names(d) <= named else None

    shapes = {
        v.name: [known(d) for d in v.type.tensor_type.shape.dim]
        for v in [*inferred.graph.value_info, *inferred.graph.input, *inferred.graph.output]
        if v.type.tensor_type.HasField("shape")
    }
    values = {
        t.name: numpy_helper.to_array(t)
        for t in graph.initializer
        if math.prod(t.dims) <= 64 and t.data_location != onnx.TensorProto.EXTERNAL
    }
    for node in graph.node:
        if node.op_type == "Constant":  # value, value_float, value_ints...
            constant = onnx.helper.get_attribute_value(node.attribute[0])
            is_tensor = isinstance(constant, onnx.TensorProto)
            values[node.output[0]] = numpy_helper.to_array(constant) if is_tensor else np.asarray(constant)

    def reach(sources: set[str]) -> set[str]:  # the tensors the values of ``sources`` reach, not their shapes alone
        reached = set(sources)
        for node in graph.node:
            if not _extents_only(node, shapes.get) and reached.intersection(_read(node)):
                reached.update(set(node.output) - given)
        return reached

    given = set(handed)
    valued, others = reach({x}), reach({v.name for v in graph.input if v.name not in dims} - {x} | given)
    computed = {  # the parameters of x's operators computed from its shape alone (a crop's start)
        name
        for node in graph.node
        if valued.intersection(node.input[:1])
        for name in node.input[1:]
        if name and name not in valued and name not in others and name not in values and name not in dims
    }
    measured: dict[str, list[int | str | None]] = {}
    if shape is not None:
        # A broadcast's operands whose extents inference leaves open, measured on x: an operator sizing its output by
        # x's values leaves it no field, so those that matter follow x's shape alone. Not one a Shape reads, which
        # _extents_only judges by inference alone.
        read_as_shape = {node.input[0] for node in graph.node if node.op_type in ("Shape", "Size")}
        doubtful = {
            name
            for node in graph.node
            if node.op_type in _BROADCASTING
            for name in node.input
            if name
            and name not in dims
            and name not in read_as_shape
            and not all(isinstance(extent, int) for extent in shapes.get(name, [None]))
        }
        if computed or doubtful:
            full = model if isinstance(model, onnx.ModelProto) else onnx.load(str(model))
            found, measured = _evaluated(full, inferred, x, computed, shape, doubtful)
            values |= found
    opset = next((o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")), 1)
    return _fields(graph, x, shapes, measured, dims, values, opset, given)


def _extents_only(node: Any, shape: Callable[[str], list[int | str | None] | None]) -> bool:
    """Whether ``node`` is a Shape or Size of a tensor whose extents shape inference gives, as numbers or names: it
    reads those alone."""
    extents = shape(node.input[0]) if node.op_type in ("Shape", "Size") else None
    return extents is not None and None not in extents


def _read(node: Any) -> list[str]:
    """``node``'s inputs, then the names its subgraphs (an ``If``'s branches, a ``Loop``'s body) read."""
    bodies = (body for a in node.attribute for body in (a.g, *a.graphs))
    return [*node.input, *(name for body in bodies for inner in body.node for name in _read(inner))]


def _fields(
    graph: Any,
    x: str,
    shapes: dict[str, list[int | str | None]],
    measured: dict[str, list[int | str | None]],
    dims: dict[str, list[int]],
    values: dict[str, np.ndarray],
    opset: int,
    handed: set[str],
) -> dict[str, list[int] | None]:
    """:func:`receptive_fields` with the parameters ``values`` holds."""
    rank = len(shapes[x])
    state: dict[str, Any] = {x: [None, None, *(_Reach(axis, 1, 1, [0], [0]) for axis in range(2, rank))]}
    for node in graph.node:
        read = [state.get(name) for name in _read(node)]
        if any(s is not None for s in read):  # a subgraph reading x is followed no further
            out = (
                _WHOLE
                if len(read) > len(node.input)
                else _reached(node, read, values.get, shapes.get, measured.get, dims, opset)
            )
            state.update(dict.fromkeys(set(node.output) - handed, out))
    fields: dict[str, list[int] | None] = {}
    for output in graph.output:
        s = state.get(output.name)
        reaches = {r.axis: r for r in s if r is not None} if isinstance(s, list) else {}
        if not isinstance(s, list) or len(reaches) < sum(r is not None for r in s):  # two axes along one of x's
            fields[output.name] = None
            continue
        fields[output.name] = [reaches[a].field() if a in reaches else 1 for a in range(2, rank)]
    return fields


def _evaluated(
    model: Any, inferred: Any, x: str, names: set[str], shape: Sequence[int], extents: set[str]
) -> tuple[dict[str, np.ndarray], dict[str, list[int | str | None]]]:
    """The values of ``names`` and the extents of ``extents`` with ``x`` a zero tensor of ``shape``, the graph's other
    inputs zero."""
    import onnxruntime as ort
    from onnx import TensorProto, helper

    typed = {v.name: v for v in inferred.graph.value_info}
    known, measured = sorted(name for name in names if name in typed), sorted(extents)
    if not known and not measured:  # nothing shape inference could type: what follows stays None
        return {}, {}
    probe = type(model)()
    probe.CopyFrom(model)
    del probe.graph.output[:]
    probe.graph.output.extend(typed[name] for name in known)
    # a Shape of each, not the tensor: one map at a time is held, not all of them
    probe.graph.node.extend(helper.make_node("Shape", [name], [f"{name}:extents"]) for name in measured)
    probe.graph.output.extend(helper.make_tensor_value_info(f"{n}:extents", TensorProto.INT64, None) for n in measured)
    initializers = {t.name for t in model.graph.initializer}
    feeds = {
        v.name: np.zeros(
            list(shape) if v.name == x else [d.dim_value for d in v.type.tensor_type.shape.dim],
            dtype=helper.tensor_dtype_to_np_dtype(v.type.tensor_type.elem_type),
        )
        for v in model.graph.input
        if v.name not in initializers
    }
    try:
        session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
        run = session.run([*known, *(f"{name}:extents" for name in measured)], feeds)
    except Exception:  # a graph onnxruntime cannot run on that x (an operator it lacks): all of it stays open
        return {}, {}
    return dict(zip(known, run[: len(known)], strict=True)), {
        n: e.tolist() for n, e in zip(measured, run[len(known) :], strict=True)
    }


def _reached(
    node: Any,
    ins: list[Any],
    value: Callable[[str], np.ndarray | None],
    shape: Callable[[str], list[int | str | None] | None],
    measured: Callable[[str], list[int | str | None] | None],
    dims: dict[str, list[int]],
    opset: int,
) -> Any:
    """What each axis of ``node``'s outputs reads of ``x``, from what its inputs ``ins`` read (None: an input that
    reads none of it), ``shape`` a tensor's extents as far as shape inference gives them, ``measured`` those of a
    broadcast's operands it leaves open, on ``x`` of the consumer's shape."""
    from onnx import helper

    op, attrs = node.op_type, {a.name: helper.get_attribute_value(a) for a in node.attribute}
    live = [s for s in ins if s is not None]
    if _extents_only(node, shape):  # x's extent, not its values
        return None
    if any(s == _WHOLE for s in live):
        return _WHOLE

    def given(at: int, default: Any = None) -> list[Any] | None:
        if len(node.input) <= at or not node.input[at]:
            return default
        found = value(node.input[at])
        return None if found is None else np.atleast_1d(found).tolist()

    def pointwise() -> Any:
        extents = shape(node.output[0])
        if extents is None and op in _BROADCASTING:  # its rank, the largest operand's, may be one reading no x
            return _WHOLE
        width = len(extents) if extents is not None else max(len(s) for s in live)
        out: list[Any] = [None] * width
        for name, s in zip(node.input, ins, strict=False):
            if s is None:
                continue
            if len(s) > width:
                return _WHOLE
            # an operand carrying a field follows x's shape alone, so its measured extents hold; not the output's,
            # which another operand may set (to 1 on the zero run)
            known = measured(name) or shape(name) or [None] * len(s)
            for at, (reach, extent) in enumerate(zip(s, known, strict=True), width - len(s)):
                if reach is not None:
                    output = None if extents is None else extents[at]
                    # one place broadcast to every index: an extent of 1, or in a broadcast one shape inference gives
                    # neither as a number nor as the output's name
                    unsure = extent is None or (isinstance(extent, str) and extent != output)
                    if (extent == 1 or (unsure and op in _BROADCASTING)) and output != 1:
                        return _WHOLE
                    out[at] = reach if out[at] is None else out[at].union(reach)
                    if out[at] is None:
                        return _WHOLE
        return out

    def free(axes: list[int]) -> bool:  # no axis of ``axes`` reads along a spatial axis of x
        return all(s[axis % len(s)] is None for s in live for axis in axes)

    # the batch's statistics, or a parameter per channel read from x: spread over every voxel of the channel
    if op in ("BatchNormalization", "InstanceNormalization") and (
        attrs.get("training_mode") or any(s is not None for s in ins[1:])
    ):
        return _WHOLE
    if op == "Expand" and given(1) is None:  # a size x's values or another input set: one voxel to any extent
        return _WHOLE
    if op in _POINTWISE:
        return pointwise()
    if op == "LayerNormalization" or (op in ("Softmax", "LogSoftmax") and opset < 13):  # every axis from ``axis`` on
        axis = attrs.get("axis", -1 if op == "LayerNormalization" else 1) % len(live[0])
        return pointwise() if free(list(range(axis, len(live[0])))) else _WHOLE
    # its extents are its data's: one inference leaves open may follow another input
    if op == "ScatterElements" and ins[0] is None and None in (shape(node.input[0]) or [None]):
        return _WHOLE
    if op in ("Softmax", "LogSoftmax", "Split", "ScatterElements", "Concat"):
        return pointwise() if free([attrs.get("axis", 0 if op in ("Split", "ScatterElements") else -1)]) else _WHOLE
    x = ins[0]
    if x is None or any(s is not None for s in ins[1:]):  # x reaches a weight or a parameter of the operator
        return _WHOLE
    if op in ("Conv", "ConvTranspose", "MaxPool", "AveragePool"):
        kernel = attrs.get("kernel_shape") or dims.get(node.input[1], [0, 0])[2:]
        if not kernel or x[1] is not None or attrs.get("auto_pad", b"NOTSET") != b"NOTSET" or "output_shape" in attrs:
            return _WHOLE
        n = len(kernel)
        strides, pads, dilations = (
            attrs.get("strides", [1] * n),
            attrs.get("pads", [0] * 2 * n),
            attrs.get("dilations", [1] * n),
        )
        out = list(x)
        for i, reach in enumerate(x[2:]):
            if reach is not None:
                through = reach.transposed if op == "ConvTranspose" else reach.window
                out[2 + i] = through(kernel[i], strides[i], pads[i], dilations[i])
        return out
    if op == "Transpose":
        return [x[axis] for axis in attrs.get("perm", range(len(x) - 1, -1, -1))]
    if op in ("Squeeze", "Unsqueeze"):
        axes = given(1, attrs.get("axes"))
        if axes is None:
            return _WHOLE
        if op == "Squeeze":
            axes = [axis % len(x) for axis in axes]
            return [r for at, r in enumerate(x) if at not in axes] if free(axes) else _WHOLE
        out = list(x)
        for axis in sorted(axis % (len(x) + len(axes)) for axis in axes):
            out.insert(axis, None)
        return out
    if op == "Gather":
        axis = attrs.get("axis", 0) % len(x)
        indices = value(node.input[1])
        if indices is None or not np.size(indices):
            return _WHOLE
        if (reach := x[axis]) is None:
            return [*x[:axis], *[None] * np.ndim(indices), *x[axis + 1 :]]
        last, left = np.max(indices), int(np.argmin(indices))  # a reflecting pad's (_pad), the axis whole past its left
        reflected = last - np.abs(last - np.abs(np.arange(np.size(indices)) - left))
        if np.size(indices) <= left + last or not np.array_equal(indices, reflected):
            return _WHOLE
        return [*x[:axis], reach.window(1, 1, left, 1), *x[axis + 1 :]]
    if op == "OneHot":
        axis = attrs.get("axis", -1) % (len(x) + 1)
        return [*x[:axis], None, *x[axis:]]
    if op == "ArgMax" or op.startswith("Reduce"):
        axes = [attrs.get("axis", 0)] if op == "ArgMax" else given(1, attrs.get("axes"))
        if axes is None or (not axes and not attrs.get("noop_with_empty_axes")) or not free(axes):  # none: all
            return _WHOLE
        reduced = {axis % len(x) for axis in axes}
        return list(x) if attrs.get("keepdims", 1) else [r for at, r in enumerate(x) if at not in reduced]
    if op == "Pad":
        pads, axes = given(1, attrs.get("pads")), given(3, list(range(len(x))))
        if pads is None or axes is None or attrs.get("mode") == b"wrap":  # wrap: a block's border reads its other end
            return _WHOLE
        out = list(x)
        for at, axis in enumerate(axes):
            if (reach := out[axis % len(x)]) is not None:
                out[axis % len(x)] = reach.window(1, 1, int(pads[at]), 1)
            elif pads[at] or pads[at + len(axes)]:
                return _WHOLE
        return out
    if op == "Slice":  # its ends too, which set the extent a broadcast is checked on
        starts = given(1)
        axes, steps = given(3, list(range(len(starts or [])))), given(4, [1] * len(starts or []))
        if starts is None or given(2) is None or axes is None or steps is None:
            return _WHOLE
        out = list(x)
        for start, axis, step in zip(starts, axes, steps, strict=True):
            if (reach := out[axis % len(x)]) is not None:
                if start < 0 or step < 1:  # counted from the end, which depends on x's extent
                    return _WHOLE
                out[axis % len(x)] = reach.window(1, int(step), -int(start), 1)
        return out
    if op == "Resize":
        return _resized(x, attrs, given(2))
    return _WHOLE


def _resized(x: list[Any], attrs: dict[str, Any], scales: list[float] | None) -> Any:
    """Through a ``Resize`` by constant ``scales``, nearest or linear, its coordinates half-pixel or asymmetric."""
    from fractions import Fraction

    mode = attrs.get("mode", b"nearest").decode()
    transform = attrs.get("coordinate_transformation_mode", b"half_pixel").decode()
    rounding = attrs.get("nearest_mode", b"round_prefer_floor").decode()
    if (
        not scales
        or (attrs.get("antialias") and min(scales) < 1)  # a filter as wide as the scale shrinks
        or mode not in ("nearest", "linear")
        or transform not in ("half_pixel", "pytorch_half_pixel", "asymmetric")
    ):
        return _WHOLE
    half, shift = Fraction(1, 2), Fraction(0 if transform == "asymmetric" else 1, 2)
    out = list(x)
    for at, axis in enumerate(attrs.get("axes", range(len(x)))):
        if (reach := x[axis % len(x)]) is None:
            continue
        scale = Fraction(scales[at])  # the float's own value: a ratio of small integers, or phases this does not follow
        if scale.denominator > 1024:
            return _WHOLE

        def reads(o: int, scale: Fraction = scale) -> list[int]:
            place = (o + shift) / scale - shift  # where o falls in the input
            if mode == "linear":
                return [math.floor(place)] if place.denominator == 1 else [math.floor(place), math.floor(place) + 1]
            nearest = {"floor": math.floor(place), "ceil": math.ceil(place)}
            nearest |= {"round_prefer_floor": math.ceil(place - half), "round_prefer_ceil": math.floor(place + half)}
            return [nearest[rounding]]

        out[axis % len(x)] = reach.through(reads, scale.numerator, scale.denominator)
    return out


@contextmanager
def captured_calls(
    model: torch.nn.Module, paths: list[str], alone: dict[str, torch.nn.Module] | None = None
) -> Iterator[dict[str, list[dict[str, Any]]]]:
    """The calls of each sub-network ``paths`` names (``Model.graphs``) while the block runs, in order. Each is its
    arguments ``(args, kwargs)`` flattened: ``names``, each leaf by its place (``0``, ``image_embeddings``,
    ``points.0``), ``form``, a tensor's shape or the value of any other leaf, its tensors' ``dtypes`` and the
    ``spec`` that rebuilds its containers; a call of a form no call before had keeps its ``tensors`` on the host, the
    first the names of the tensors it answered (``outputs``: ``output``, ``output.0``), whose shapes each call keeps
    (``answered``). ``alone``: sub-networks as they are exported, of another copy of the model, a fresh copy of which
    must answer every call as the one called does: what the forward, or a call before, left on it no graph holds. The
    hooks sit on ``model``'s modules, and on a copy of it made in the block."""
    from torch.utils._pytree import tree_flatten_with_path, tree_leaves, tree_map_only

    from konfai.network.network.model import graph_module

    copied = functools.partial(tree_map_only, torch.Tensor, lambda x: x.detach().clone())

    def named(keys: tuple[Any, ...]) -> str:
        return ".".join(str(getattr(key, "key", getattr(key, "idx", key))) for key in keys)

    def tensors_of(answer: Any) -> list[torch.Tensor]:
        return [leaf for leaf in tree_leaves(answer) if isinstance(leaf, torch.Tensor)]

    calls: dict[str, list[dict[str, Any]]] = {path: [] for path in paths}
    handed: list[Any] = []  # what each call under way was, which a sub-network may write over
    alone = copy.deepcopy(alone or {})  # before the hooks, which a copy would carry

    def hook(path: str) -> Callable[..., None]:
        def record(_module: torch.nn.Module, _args: tuple, _kwargs: dict, output: Any) -> None:
            args, kwargs = handed.pop()
            flat, spec = tree_flatten_with_path((args, kwargs))
            tensors = [leaf for _, leaf in flat if isinstance(leaf, torch.Tensor)]
            call = {
                "names": [named(keys[1:]) for keys, _ in flat],
                "form": [tuple(leaf.shape) if isinstance(leaf, torch.Tensor) else leaf for _, leaf in flat],
                "dtypes": [leaf.dtype for leaf in tensors],
                "spec": spec,
                "answered": [tuple(leaf.shape) for leaf in tensors_of(output)],
            }
            try:
                again, options = copied((args, kwargs))
                own = copy.deepcopy(alone[path])(*again, **options) if path in alone else output
                told = _differ(_heads(tensors_of(output)), _heads(tensors_of(own)))
            except Exception as error:
                told = f"it fails, {type(error).__name__}: {error}"
            if told:
                raise PredictorError(
                    f"The model's forward sets something on '{path}' before it calls it, or '{path}' draws at random:"
                    f" alone, as its graph holds it, it answers a call otherwise ({told}).",
                    "Hand the sub-network as an input what the forward sets on it, or draws.",
                )
            # one example of each form: the graph is traced on one whose free axes are not of size 1
            # ponytail: one copy per form, as many as the case's prompts; keep the forms' sizes alone if that weighs
            if all(kept["form"] != call["form"] for kept in calls[path] if "tensors" in kept):
                call["tensors"] = [leaf.cpu() for leaf in tensors]
                call["gave"] = [leaf.detach().cpu().clone() for leaf in tensors_of(output)]
            if not calls[path]:
                call["outputs"] = [
                    f"output.{named(keys)}" if keys else "output"
                    for keys, leaf in tree_flatten_with_path(output)[0]
                    if isinstance(leaf, torch.Tensor)
                ]
            calls[path].append(call)

        return record

    handles = []
    for path, module in ((path, graph_module(model, path)) for path in paths):
        handles.append(module.register_forward_pre_hook(lambda _, *call: handed.append(copied(call)), with_kwargs=True))
        handles.append(module.register_forward_hook(hook(path), with_kwargs=True))
    try:
        yield calls
    finally:
        for handle in handles:
            handle.remove()


class _Called(torch.nn.Module):
    """A sub-network called as its first call called it (:func:`captured_calls`), handed that call's tensors in
    order, answering the tensors it answered."""

    def __init__(self, module: torch.nn.Module, call: dict[str, Any]) -> None:
        super().__init__()
        self.module, self.spec, self.form = module, call["spec"], call["form"]

    def forward(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        from torch.utils._pytree import tree_leaves, tree_unflatten

        handed = iter(tensors)
        leaves = [next(handed) if isinstance(value, tuple) else value for value in self.form]
        args, kwargs = tree_unflatten(leaves, self.spec)
        return tuple(leaf for leaf in tree_leaves(self.module(*args, **kwargs)) if isinstance(leaf, torch.Tensor))


def export_graphs(
    model: torch.nn.Module,
    calls: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    stem: str,
    cases: str,
    opset: int = 18,
    whole: bool = False,
) -> tuple[dict[str, str], list[str], dict[str, dict[str, list[str]]]]:
    """Each sub-network of ``model`` the forward called on ``cases`` (``calls``, :func:`captured_calls`) as a graph
    of its own, ``<stem>.<path>.onnx`` in ``out_dir`` with the ``:`` of the path written ``.``, which no module's name
    holds. The calls must agree on all but their tensors' sizes (names, containers, dtypes, other values). An axis
    the calls handed sizes apart is left free, and a graph that fixes one is refused: it is traced on the first call of
    size other than 1 on each such axis (torch before 2.8 fixes an axis its example holds at 1). The batch and the
    spatial axes of an image's tensor (``[N, C, ...]``) are left free where the graph holds on them
    (:func:`_check_free_sizes`), and as traced otherwise, the sizes the graph's inputs state. A graph that answers
    otherwise than torch with those axes kept too is refused. ``whole``: the forward reads each case whole, so an image
    whose graph takes one size alone is a warning. Returns each path's graph by its file's stem, the manifest's name for
    it (``forward.graphs``), the paths whose graph holds a weight or a buffer of ``model`` that is none of the
    sub-network's own (a constant, which no other checkpoint sets), and the ``conditions`` of each, by path, as
    :func:`export_to_onnx` tells them."""
    from konfai.network.network.model import graph_module

    def but_sizes(call: dict[str, Any]) -> list[Any]:
        """All of ``call`` but its tensors' sizes, each by its rank."""
        ranks = [(len(value),) if isinstance(value, tuple) else value for value in call["form"]]
        return [call["names"], call["spec"], call["dtypes"], ranks]

    graphs: dict[str, str] = {}
    unnamed: list[str] = []
    conditions: dict[str, dict[str, list[str]]] = {}
    weights = {held.data_ptr() for held in _saved(model).values() if held.numel()}
    with staged_files(out_dir) as staging:
        for path, seen in calls.items():
            if not seen:
                raise ConfigError(
                    f"Model.graphs names '{path}', which the model's forward calls on none of the cases KonfAI predicted"
                    f" ({cases}).",
                    "Name in Model.graphs the sub-networks the forward calls.",
                )
            first = seen[0]
            if odd := next((call for call in seen if but_sizes(call) != but_sizes(first)), None):
                raise ConfigError(
                    f"The model's forward calls '{path}' on the cases KonfAI predicted ({cases}) with arguments of two"
                    f" forms ({', '.join(first['names'])} then {', '.join(odd['names'])}, or other containers, dtypes or"
                    " values than tensors), and one graph takes one form.",
                    "Call each sub-network Model.graphs names with the same arguments, tensors whose sizes alone change.",
                )
            at = [index for index, value in enumerate(first["form"]) if isinstance(value, tuple)]
            free = [
                {
                    axis: torch.export.Dim.DYNAMIC
                    for axis in range(len(first["form"][index]))
                    if len({call["form"][index][axis] for call in seen}) > 1
                }
                for index in at
            ]
            example = next(
                (
                    call
                    for call in seen
                    if "tensors" in call
                    and all(
                        call["form"][index][axis] != 1 for index, axes in zip(at, free, strict=True) for axis in axes
                    )
                ),
                first,
            )
            name = f"{stem}.{path.replace(':', '.')}"
            args = (
                _Called(graph_module(model, path), example).eval(),
                tuple(example["tensors"]),
                staging / f"{name}.onnx",
                [first["names"][index] for index in at],
                first["outputs"],
                opset,
            )
            # The spatial axes of an image's tensor ([N, C, ...]) left free too, and its batch, where the trace takes
            # them and they hold on other sizes; an axis it fixes stays as traced, its size the graph's input states.
            # Any other value the call hands beside its tensors (the size to resample to, a branch on it) is a
            # constant of the graph, which may hang on the image's size: they stay as called.
            counted = any(
                value is not None and not isinstance(value, (tuple, str, torch.dtype, torch.device))
                for value in first["form"]
            )
            loose = [
                dict.fromkeys(() if counted else range(2, len(first["form"][index])), torch.export.Dim.AUTO) | axes
                for index, axes in zip(at, free, strict=True)
            ]
            attempts = [(axes, batch) for axes in [loose, free][loose == free :] for batch in (True, False)]
            kept: list[str] = []
            error: Exception | None = None
            while True:
                axes, batch = attempts.pop(0)
                try:
                    constants, needed = _write_onnx(*args, axes=axes, batch=batch, called=axes == free)
                    stated = _check_calls(seen, args[2], args[3])
                    break
                except Exception as failed:
                    # What keeps an image's size, and not the batch.
                    if not batch or (isinstance(failed, _Branched) and any(axis for _, axis in failed.axes)):
                        error = error or failed
                    level = logging.WARNING if isinstance(failed, _Alike) else logging.INFO
                    if isinstance(failed, _Branched):
                        # What a branch hangs on keeps the call's size, but for an axis its calls handed sizes apart.
                        hung = failed.axes - {(i, axis) for i, by in enumerate(free) for axis in by}
                        fixed = [{a: kind for a, kind in by.items() if (i, a) not in hung} for i, by in enumerate(axes)]
                        fewer = (fixed, batch and all(axis for _, axis in failed.axes))
                        attempts = [fewer, *attempts] if fewer != (axes, batch) else []
                        kept += failed.conditions
                        level = logging.WARNING if any(len(first["form"][at[i]]) > 3 for i, _ in hung) else logging.INFO
                    if not attempts:
                        raise
                    _log.log(level, f"{name} keeps axes as called: {_told(failed)}")
            conditions[path] = {"kept": list(dict.fromkeys(kept)), "needed": needed}
            # an image, [N, C, H, W] or more: the last axis of a list of points is no size of the case's
            if whole and (
                images := [shape for shape in stated if len(shape) > 3 and any(isinstance(n, int) for n in shape[2:])]
            ):
                reason = _told(error) if error else "It is handed a number or a flag, which may hang on that size."
                _log.warning(
                    f"{name}.onnx takes an image of {' and '.join(' x '.join(str(n) if isinstance(n, int) else 'any' for n in shape[2:]) for shape in images)}"
                    f" alone: a case the forward hands it at another size will be refused. {reason}"
                )
            graphs[path] = name
            if weights.intersection(constant.data_ptr() for constant in constants):
                unnamed.append(path)
        names = list(graphs.values())
        if len({name.lower() for name in names}) < len(names):  # one file where a file system tells no case apart
            raise ConfigError(
                f"Two of the graphs Model.graphs names differ only in case: {', '.join(names)}.",
                "Name each sub-network so that its path differs from the others' in more than case.",
            )
    return graphs, unnamed, conditions
