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

import inspect
import json
import logging
import math
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast, get_args

import numpy as np
import torch

from konfai.utils.errors import ConfigError, PredictorError
from konfai.utils.utils import Placement, owned_destination

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from konfai.network.network.network import ModuleArgsDict, Network

MANIFEST_VERSION = 5  # 5: patch.stride under the end and spread placements
#: A manifest blending by GaussianFloat16 or by a patch combine of the app's extension: a runtime reading version 5
#: alone refuses it rather than blend it as Cosinus.
FLOAT16_BLEND_VERSION = 6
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


def _routed(model: torch.nn.Module) -> ModuleArgsDict:
    """``model`` as the routed graph the export walks; refused without ``named_forward``."""
    if not hasattr(model, "named_forward"):
        raise PredictorError("export expects a KonfAI Network exposing `named_forward`.")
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
    model.eval()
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
    model.eval()
    head: str | None = None
    with torch.no_grad():
        for name, tensor in graph.named_forward(*example_input):
            if torch.is_floating_point(tensor):
                head = name
    if head is None:
        raise PredictorError("no floating-point output to export; pass an explicit output_module.")
    return head


def _scalar_tensor(s: float, dtype: int = 1, layout: str = "", device: str = "", pin_memory: bool = False) -> Any:
    """``aten.scalar_tensor``, the Python scalar of an op, as a constant of its own dtype. The exporter's own makes a
    float a float32 constant cast to that dtype: a float64 graph would hold ``x * 0.95`` as 0.949999988. A float32
    graph comes out the same either way."""
    # ponytail: torch.full's fill value takes the same float32 path; translate aten.full too once a graph needs it.
    import onnx_ir as ir
    from onnxscript import opset18 as op

    # The stub names a TensorProto; the exporter's tracer takes an ir tensor.
    return op.Constant(value=ir.tensor(s, dtype=ir.DataType(dtype)))  # type: ignore[arg-type]


def _write_onnx(
    module: torch.nn.Module,
    examples: tuple[torch.Tensor, ...],
    onnx_path: Path,
    input_names: list[str],
    output_names: list[str],
    opset: int = 18,
    dynamic: bool = False,
    free_from: int = 2,
    multiples: Sequence[int] | None = None,
    axes: list[dict[int, Any]] | None = None,
    relative: bool = False,
) -> None:
    """Write ``module``, traced on ``examples``, as one self-contained ONNX file at ``onnx_path``: the weights go
    inline, also past the 1.5 GiB torch moves to a file beside the graph, up to :data:`ONE_FILE`, past which the
    export is refused. The exporter records every node's Python stack, and with it the paths of the machine that
    exported, which a model handed to others does not carry. ``dynamic``: every axis of every input from
    ``free_from`` on (the spatial axes of ``[N, C, ...]``) is left free, and the graph is checked on other sizes of
    those axes (:func:`_check_free_axes`) before it replaces what ``onnx_path`` held: a graph refused leaves it as it
    was. ``multiples``: each of those axes, in order, takes the sizes its multiple of them alone (a network's
    :meth:`downsampling_factor`), one size per axis for every input.
    ``axes``: for each input, the axes left free beside the others, which the trace must keep free
    (``Dim.DYNAMIC``): a graph that fixes one is refused before it is written. ``relative``: the check holds each
    output to torch by its relative distance (:func:`_check_free_axes`)."""
    onnx = _require("onnx")
    _require("onnxscript")  # required by the torch dynamo ONNX exporter
    from onnx_ir import serde  # shipped with the dynamo exporter
    from onnx_ir.passes.common import ClearMetadataAndDocStringPass

    # ``module`` takes its inputs as ``*inputs``: one free shape per example, under that one argument.
    window = {axis: torch.export.Dim(f"window{axis}", min=1) for axis in range(free_from, examples[0].dim())}

    def free_axis(axis: int) -> Any:
        return torch.export.Dim.AUTO if multiples is None else int(multiples[axis - free_from]) * window[axis]

    free = (tuple({axis: free_axis(axis) for axis in range(free_from, x.dim())} for x in examples),)
    with torch.no_grad():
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
                dynamic_shapes=free if dynamic else (tuple(axes),) if axes and any(axes) else None,
                verbose=False,  # its progress, ✅ and ❌ that no code page holds, not one of konfai's lines
                custom_translation_table={torch.ops.aten.scalar_tensor.default: _scalar_tensor},
            ),
        )
    # The optimizer folds no node reading a graph input: the weights, inputs while it runs, stay initializers named
    # after their parameter, which a runtime hands another checkpoint's values (KonfAI Edge's ``net.<parameter>``).
    graph = program.model.graph
    weights = list(graph.initializers.values())
    graph.inputs.extend(weights)
    program.optimize()
    del graph.inputs[len(graph.inputs) - len(weights) :]
    ClearMetadataAndDocStringPass()(program.model)
    proto = serde.serialize_model(program.model)  # inline: ``program.save`` moves weights past 1.5 GiB beside it
    if proto.ByteSize() > ONE_FILE:
        raise PredictorError(
            f"The exported graph holds {proto.ByteSize() / 2**30:.2f} GiB, past the 2 GiB one ONNX file holds.",
            "Export a smaller network, or one part of it per head.",
        )
    if axes and not dynamic:
        # torch before 2.8 fixes an axis its example holds at 1, ``Dim.DYNAMIC`` or not
        dims = {value.name: value.type.tensor_type.shape.dim for value in proto.graph.input}
        if fixed := [
            f"'{name}' axis {axis}"
            for name, free in zip(input_names, axes, strict=True)
            for axis in free
            if dims[name][axis].HasField("dim_value")
        ]:
            raise ConfigError(
                f"The graph traced for {onnx_path.name} fixes {', '.join(fixed)}, which its calls handed sizes apart.",
                "Export with torch 2.8 or later, or hand that axis a size other than 1 in one of the calls.",
            )
    # A folder of its own (another export to the destination stages beside it), the file made as any the user makes.
    staging = Path(tempfile.mkdtemp(prefix=f".{onnx_path.name}.", suffix=".partial", dir=onnx_path.parent))
    staged = staging / onnx_path.name
    try:
        onnx.save(proto, staged)
        if dynamic:
            # A dynamo export always carries the program it traced, guards and all.
            traced = cast("torch.export.ExportedProgram", program.exported_program)
            _check_free_axes(module, examples, staged, input_names, free_from, traced, multiples is not None, relative)
        staged.replace(owned_destination(onnx_path))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _smooth(shape: list[int], dtype: torch.dtype, free_from: int) -> torch.Tensor:
    """An input of ``shape`` that varies slowly: a product of cosines along the axes from ``free_from`` on, the same
    on the axes before. A model with hard decisions (an argmax between networks) gives ONNX and torch the same answer
    on it, as on an image."""
    value = torch.ones(())
    for axis, extent in enumerate(shape[free_from:]):
        line = torch.cos(torch.arange(extent, dtype=torch.float64) / (7.0 + 3.0 * axis))
        value = value.unsqueeze(-1) * line
    return value.expand(shape).to(dtype).contiguous()


def _traced_sizes(
    traced: torch.export.ExportedProgram, shapes: list[list[int]], free_from: int
) -> tuple[list[list[Any]], dict[Any, int]]:
    """Each axis of the inputs of ``shapes`` as the trace holds it, an expression of its own size symbols (a size of one
    input tied to another's is one symbol in both, ``2*s`` and ``s``), a free axis it fixed as a symbol of its own;
    and the value of each symbol at the example, as the trace holds it."""
    import sympy  # torch's own dependency, which it writes sizes in

    users = set(traced.graph_signature.user_inputs)
    held = [node.meta["val"].shape for node in traced.graph.nodes if node.op == "placeholder" and node.name in users]
    sizes: list[list[Any]] = []
    values: dict[Any, int] = {}
    for index, (shape, symbolic) in enumerate(zip(shapes, held, strict=True)):
        sizes.append([])
        for axis, (extent, size) in enumerate(zip(shape, symbolic, strict=True)):
            if axis < free_from:
                expr = sympy.Integer(extent)
            elif isinstance(size, torch.SymInt) and size.node.expr.free_symbols:
                expr = size.node.expr
                env: Any = size.node.shape_env  # torch 2.5 calls backed_var_to_val var_to_val, later ones deprecate it
                traced_values = env.backed_var_to_val if hasattr(env, "backed_var_to_val") else env.var_to_val
                values.update({symbol: int(traced_values[symbol]) for symbol in sorted(expr.free_symbols, key=str)})
            else:  # an int or a symbol of one value (torch 2.5): an axis the trace fixed
                expr = sympy.Symbol(f"fixed_{index}_{axis}")
                values[expr] = extent
            sizes[-1].append(expr)
    return sizes, values


def _heads(outputs: Any) -> list[np.ndarray]:
    """A graph's outputs as arrays: the one it gives, or one per head of several."""
    several = outputs if isinstance(outputs, (tuple, list)) else [outputs]
    return [o.cpu().numpy() if isinstance(o, torch.Tensor) else np.asarray(o) for o in several]


def _stable_instance_norms(model: Any) -> Any:
    """``model``, an ONNX ``ModelProto``, rewritten in place: each ``InstanceNormalization`` as the same normalization
    whose mean and variance are summed in float64, the rest in float32, as KonfAI Edge loads a graph into ONNX Runtime. ONNX
    Runtime's CPU kernel sums a channel in float32: on a smooth input of the example's shape it lands a 3-D nnU-Net 0.57
    off torch, where the float64 sums land it 0.01 off, so the free graph would be refused for the kernel, not for the
    graph. A graph holding float16 values, which the float32 statistics would mix types with, is left as it is."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    values = [*graph.input, *graph.output, *graph.value_info]
    half = any(t.data_type == TensorProto.FLOAT16 for t in graph.initializer) or any(
        v.type.tensor_type.elem_type == TensorProto.FLOAT16 for v in values
    )
    if half or not any(node.op_type == "InstanceNormalization" for node in graph.node):
        return model
    # A prefix no value of the graph starts with.
    names = {v.name for v in values} | {t.name for t in graph.initializer}
    names |= {name for node in graph.node for name in [*node.input, *node.output]}
    prefix = "stable"
    while any(name.startswith(prefix) for name in names):
        prefix += "_"
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.array([0, 0, -1], dtype=np.int64), f"{prefix}flat"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), f"{prefix}lane"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), f"{prefix}channel"),
        ]
    )

    nodes = []
    for at, node in enumerate(graph.node):
        if node.op_type != "InstanceNormalization" or node.domain not in ("", "ai.onnx") or len(node.input) != 3:
            nodes.append(node)
            continue
        epsilon = next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5)
        x, scale, bias = node.input

        def v(what: str, at: int = at) -> str:
            return f"{prefix}{at}_{what}"

        graph.initializer.append(numpy_helper.from_array(np.array(epsilon, dtype=np.float64), v("epsilon")))
        nodes += [
            helper.make_node("Shape", [x], [v("shape")]),
            helper.make_node("Reshape", [x, f"{prefix}flat"], [v("flat")]),
            helper.make_node("Cast", [v("flat")], [v("flat64")], to=TensorProto.DOUBLE),
            helper.make_node("ReduceMean", [v("flat64"), f"{prefix}lane"], [v("mean64")], keepdims=1),
            helper.make_node("Cast", [v("mean64")], [v("mean")], to=TensorProto.FLOAT),
            helper.make_node("Sub", [v("flat"), v("mean")], [v("centred")]),
            helper.make_node("Mul", [v("centred"), v("centred")], [v("squared")]),
            helper.make_node("Cast", [v("squared")], [v("squared64")], to=TensorProto.DOUBLE),
            helper.make_node("ReduceMean", [v("squared64"), f"{prefix}lane"], [v("variance64")], keepdims=1),
            helper.make_node("Add", [v("variance64"), v("epsilon")], [v("held64")]),
            helper.make_node("Sqrt", [v("held64")], [v("deviation64")]),
            helper.make_node("Cast", [v("deviation64")], [v("deviation")], to=TensorProto.FLOAT),
            helper.make_node("Div", [v("centred"), v("deviation")], [v("normal")]),
            helper.make_node("Unsqueeze", [scale, f"{prefix}channel"], [v("scale")]),
            helper.make_node("Unsqueeze", [bias, f"{prefix}channel"], [v("bias")]),
            helper.make_node("Mul", [v("normal"), v("scale")], [v("scaled")]),
            helper.make_node("Add", [v("scaled"), v("bias")], [v("shifted")]),
            helper.make_node("Reshape", [v("shifted"), v("shape")], list(node.output), name=node.name),
        ]
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def _check_free_axes(
    module: torch.nn.Module,
    examples: tuple[torch.Tensor, ...],
    onnx_path: Path,
    names: list[str],
    free_from: int,
    traced: torch.export.ExportedProgram,
    bounded: bool = False,
    relative: bool = False,
) -> None:
    """Refuse a graph exported with the axes from ``free_from`` on free that answers for the example's shape alone.

    The shapes it is checked on set the sizes ``traced`` holds (:func:`_traced_sizes`), so a size tied to another
    stays tied. A size its guards keep out (a branch on the size, which the example took one way), or sizes it ties
    moved apart (a branch on two sizes equal), are refused where torch takes them: the graph would answer there with
    the branch it traced. Then, on a smooth input whose sizes are
    each shorter by the largest power of two up to 32 they hold, on one whose sizes are each longer by another
    multiple of it (a model of 32-voxel blocks takes both), and on two that reverse the order of every two sizes (a
    branch on which is the taller), the graph must give torch's shape, and torch's values as closely as on a smooth
    input of the example's own shape. An input torch refuses checks nothing, and torch must take one of them. The inputs are on the examples' device, the graph's on the host.
    ``bounded``: each size is a multiple of a free window's (:func:`_write_onnx`'s ``multiples``), each symbol one
    multiple, and the graph is checked on windows no larger than the example's along any axis (one multiple shorter,
    then shorter by each axis's place, then mirrored where that fits), which a window as large as the network's
    holds. ``relative``: an output's distance to torch is relative, its L2 over torch's, as a loss reads a layer as a
    whole: a softmax moves its largest voxel at a near tie; an ArgMax's labels, moved or cast, by the share of voxels
    they differ at, a tie flipping one label."""
    import sympy

    ort = _require("onnxruntime")
    onnx = _require("onnx")
    # Run as KonfAI Edge runs it, its normalizations summed in float64 (:func:`_stable_instance_norms`).
    model = _stable_instance_norms(onnx.load(str(onnx_path)))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    # The labels an ArgMax computes, and the same values moved or cast (a float computed from them is no label).
    moves = {"Cast", "Identity", "Reshape", "Squeeze", "Unsqueeze", "Transpose", "Slice", "Gather", "Flatten", "Expand"}
    labels: set[str] = set()
    for node in model.graph.node:
        if node.op_type == "ArgMax" or (node.op_type in moves and labels.intersection(node.input[:1])):
            labels.update(node.output)
    counted = [relative and output.name in labels for output in model.graph.output]
    hint = (
        "Compute what depends on the input's shape with symbolic sizes (torch.sym_max, no int()), or give the model a"
        " fixed patch_size."
    )

    def smooth(shapes: list[list[int]]) -> list[torch.Tensor]:
        return [_smooth(shape, x.dtype, free_from).to(x.device) for shape, x in zip(shapes, examples, strict=True)]

    def reference(inputs: list[torch.Tensor]) -> list[np.ndarray] | None:
        """torch's answer on ``inputs``, one array per head, ``None`` where it refuses them (a size its blocks or its
        poolings do not take), which says nothing of the graph."""
        try:
            with torch.no_grad():
                return _heads(module(*inputs))
        except Exception:
            return None

    def gap(inputs: list[torch.Tensor], wanted: list[np.ndarray]) -> tuple[list[float] | None, str]:
        """How far the graph lands from torch's ``wanted`` on ``inputs``, head by head, over their finite values
        once both hold the same nonfinite values at the same voxels (a maximum over a NaN is NaN, which no bound
        refuses); ``None`` and what differs otherwise: another count of heads or another shape of one."""
        try:
            heads = _heads(session.run(None, {name: x.cpu().numpy() for name, x in zip(names, inputs, strict=True)}))
        except Exception as error:  # a graph that fixed an axis refuses the other shape outright
            return None, f"fails ({type(error).__name__})"
        if [head.shape for head in heads] != [head.shape for head in wanted]:
            return None, f"gives {[list(h.shape) for h in heads]}"
        gaps = []
        for got, want, count in zip(heads, wanted, counted, strict=True):
            finite = np.isfinite(want)
            if not np.array_equal(np.isfinite(got), finite) or not np.array_equal(
                got[~finite], want[~finite], equal_nan=True
            ):
                return None, "gives other nonfinite values"
            held = want[finite].astype(np.float64)
            off = got[finite].astype(np.float64) - held
            if count:
                gaps.append(float(np.count_nonzero(off) / max(off.size, 1)))
            elif relative:
                gaps.append(float(np.linalg.norm(off) / max(float(np.linalg.norm(held)), 1e-30)))
            else:
                gaps.append(float(np.abs(off).max(initial=0.0)))
        return gaps, ""

    shapes = [list(example.shape) for example in examples]
    sizes, values = _traced_sizes(traced, shapes, free_from)

    def at(moved: dict[Any, int]) -> list[list[int]]:
        """The input shapes with the symbols of ``moved`` at those values, the others at the example's."""
        assigned = values | moved
        return [
            [
                int(size) if (size := expr.subs(assigned)).is_Integer else extent
                for expr, extent in zip(row, shape, strict=True)
            ]
            for row, shape in zip(sizes, shapes, strict=True)
        ]

    for symbol, bounds in traced.range_constraints.items():
        if symbol not in values:  # an expression of the symbols (2*s), which moves with them
            continue
        low = int(bounds.lower) if isinstance(bounds.lower, sympy.Integer) and bounds.lower > 2 else None
        high = int(bounds.upper) if isinstance(bounds.upper, sympy.Integer) else None
        if high is None:
            span = f"{low} voxels or more"
        else:
            span = f"at most {high} voxels" if low is None else f"{low} to {high} voxels"
        # A least size of 2 or less is the exporter's own floor, no branch.
        for size in ([low - 1] if low is not None else []) + ([high + 1] if high is not None else []):
            moved = at({symbol: size})
            if moved != shapes and reference(smooth(moved)) is not None:
                raise PredictorError(
                    f"The model exported with free spatial axes was traced for an axis of {span} alone, and torch"
                    f" takes inputs of {moved[0]} too: the forward answers for the example's shape alone.",
                    hint,
                )
    for symbol in values:
        # A size the trace holds on several axes (a branch on two sizes equal, or a tie torch needs itself): one of
        # them alone moved, each in turn: where torch takes it the graph would answer with the branch the tie traced.
        tied = [
            (index, axis)
            for index, row in enumerate(sizes)
            for axis, expr in enumerate(row)
            if symbol in expr.free_symbols
        ]
        if len(tied) < 2:
            continue
        for index, axis in tied:
            untied = [list(shape) for shape in shapes]
            untied[index][axis] += math.gcd(untied[index][axis], 32)
            if reference(smooth(untied)) is not None:
                raise PredictorError(
                    f"The model exported with free spatial axes was traced with sizes tied to one another, and torch"
                    f" takes inputs of {untied[index]} too, where they are not: the forward answers for the example's"
                    " shape alone.",
                    hint,
                )
    inputs = smooth(shapes)
    want = reference(inputs)
    own, answer = gap(inputs, want) if want is not None else ([], "")
    # Off torch at the example's own shape by more than its rounding is no tolerance for the others, each head held
    # to its own values.
    if want is not None and (
        own is None
        or any(
            off > 1e-4 * (1.0 if relative else max(1.0, float(np.abs(head[np.isfinite(head)]).max(initial=0.0))))
            for off, head in zip(own, want, strict=True)
        )
    ):
        answer = answer or f"lands {max(own or [0.0]):.3g} from torch"
        raise PredictorError(
            f"The model exported with free spatial axes {answer} at the example's own shape {shapes[0]}: the graph is"
            " not the forward.",
            "Make the forward the exporter traces the one torch runs (a branch on torch.compiler.is_compiling, an op"
            " the exporter translates otherwise).",
        )
    own = own or []
    checked = False
    # Each size moved by a multiple its first axis's place in its input sets, so that no input grows with the others.
    spread = len(shapes[0]) - free_from
    place = {}
    for row in sizes:
        for axis, expr in enumerate(row[free_from:]):
            place.update({symbol: axis for symbol in sorted(expr.free_symbols, key=str) if symbol not in place})
    least, greatest = min(values.values(), default=0), max(values.values(), default=0)
    mirrored = {symbol: least + greatest - value for symbol, value in values.items()}
    if bounded:
        # A window free in its network's multiples, each symbol one multiple: checked on windows no larger than the
        # example's, one multiple shorter, then shorter by each axis's place, so no probe holds more than the window.
        # ponytail: a branch on a size past the window is caught by torch's guards alone (the bounds above).
        shorter = {symbol: max(1, value - 1) for symbol, value in values.items()}
        descending = {symbol: max(1, value - place[symbol] - 1) for symbol, value in values.items()}
        probes = tuple(
            probe
            for probe in (at(shorter), at(descending), at(mirrored))
            if all(
                size <= bound
                for shape, held in zip(probe, shapes, strict=True)
                for size, bound in zip(shape, held, strict=True)
            )
        )
    else:
        shorter = {symbol: max(1, value - math.gcd(value, 32)) for symbol, value in values.items()}
        longer = {symbol: value + math.gcd(value, 32) * (spread - place[symbol]) for symbol, value in values.items()}
        # The order of every two sizes reversed: those of one size at the example lengthened the other way round,
        # the others mirrored between the example's least and greatest.
        ascending = {symbol: value + math.gcd(value, 32) * (place[symbol] + 1) for symbol, value in values.items()}
        probes = (at(shorter), at(longer), at(ascending), at(mirrored))
    # An axis of one voxel is no shorter: the example's own shape checks nothing of another.
    for other in (shape for shape in probes if shape != shapes):
        inputs = smooth(other)
        want = reference(inputs)
        if want is None:
            continue
        checked = True
        there, answer = gap(inputs, want)
        # each head against the gap it lands at the example's shape
        if there is None or any(
            off > max(1e-4, 10.0 * (own[at] if at < len(own) else 0.0)) for at, off in enumerate(there)
        ):
            answer = answer or (
                f"lands {max(there or [0.0]):.3g} from torch where it lands {max(own or [0.0]):.3g} at the example's shape"
            )
            raise PredictorError(
                f"The model exported with free spatial axes {answer} on inputs of {other[0]}, where torch gives"
                f" {[list(h.shape) for h in want]}: the forward answers for the example's shape alone.",
                hint,
            )
    if not checked:
        raise PredictorError(
            "Of the inputs the model exported with free spatial axes is checked on, torch takes none but the"
            f" example's {shapes[0]}: nothing says the graph holds at another shape.",
            "Give the model a fixed patch_size.",
        )


def model_manifest(
    model: str | None,
    shapes: list[tuple[int, ...]],
    groups: list[str],
    output_channels: int,
    output_module: str | list[str],
    *,
    opset: int = 18,
    input_name: str = "input",
    output_name: str = "output",
    output_group: str = "output",
    outputs: list[dict[str, Any]] | None = None,
    patch_overlap: list[int] | None = None,
    extend_slice: int = 0,
    pad_value: float | str | None = None,
    placement: Placement = "pad",
    patch_stride: list[float] | None = None,
    extra_manifest: dict[str, Any] | None = None,
    dynamic: bool = False,
) -> dict[str, Any]:
    """The manifest of the graph file ``model`` (``None``: a forward of the app's extension, which the caller names),
    which reads one input of ``shapes`` per group of ``groups`` and ends on ``output_module``'s ``output_channels``
    (each head's, ``outputs``, for a graph giving several); the other keys as :func:`export_to_onnx` takes them."""
    input_shape = shapes[0]
    spatial = list(input_shape[2:])
    dim = len(spatial)
    manifest: dict[str, Any] = {
        "konfai_edge_manifest": MANIFEST_VERSION,
        **({} if model is None else {"model": model}),
        "opset": opset,
        "output_module": output_module,
        "input": {"name": input_name, "group": groups[0], "channels": input_shape[1], "dtype": "f32"},
        "output": {"name": output_name, "group": output_group, "channels": output_channels, "dtype": "f32"},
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
    if outputs is not None:
        manifest["outputs"] = outputs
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
    # A patch combine of the app's extension is named by its classpath.
    if manifest.get("blend") == "GaussianFloat16" or ":" in manifest.get("blend", ""):
        manifest["konfai_edge_manifest"] = FLOAT16_BLEND_VERSION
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
        one is refused.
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
        ``patch.size`` of zeros says, or a smaller one of the network's :meth:`downsampling_factor` multiples, which
        the returned manifest's ``free`` states. The graph is checked on inputs of another shape before it is kept.
        Otherwise each spatial axis of the window is left free, each a multiple of the network's
        :meth:`downsampling_factor`, where the graph takes them (checked on inputs of another shape): the
        returned manifest's ``free`` states those multiples, absent where the graph keeps the window's size,
        exported as it is otherwise. ``manifest.json`` does not hold it.

    Returns
    -------
    ``(onnx_path, manifest)``: the written ONNX path and the manifest dict (also written
    to ``manifest.json``).
    """
    if placement not in get_args(Placement):
        raise PredictorError(f"placement '{placement}' is none of {', '.join(get_args(Placement))}.")
    if isinstance(pad_value, str) and pad_value not in ("edge", "min"):
        raise PredictorError(f"pad_value '{pad_value}' is none of 'edge', 'min' or a number.")
    out_dir = Path(output_dir)
    onnx_path = out_dir / "model.onnx"

    model.eval()
    examples = example_input if isinstance(example_input, tuple) else (example_input,)
    groups = [input_group] if isinstance(input_group, str) else list(input_group)
    if len(groups) != len(examples):
        raise PredictorError(
            f"{len(examples)} example inputs, {len(groups)} input group(s): give one group per example."
        )
    heads = output_module or [select_inference_head(model, *examples)]
    several = len(heads) > 1
    output_shapes = []
    for head, shape in zip(heads, _head_shapes(model, examples, heads), strict=True):
        # Each head is assembled on the input's windows, as konfai's OutputDataset assembles each output.
        if several and tuple(shape[2:]) != tuple(examples[0].shape[2:]):
            raise PredictorError(
                f"The head '{head}' gives an extent of {list(shape[2:])} for windows of {list(examples[0].shape[2:])}:"
                " one pass of the network assembles heads of the window's extent alone.",
                "Export it apart, as its own output.",
            )
        output_shapes.append(shape)
    output_shape = output_shapes[0]
    out_dir.mkdir(parents=True, exist_ok=True)
    owned_destination(out_dir / "manifest.json")  # refused before the graph is written over the one beside it

    wrapper = _NamedHead(model, heads).eval()
    names = [input_name] + [f"{input_name}_{at}" for at in range(1, len(examples))]
    outputs = [f"{output_name}_{at}" for at in range(len(heads))] if several else [output_name]
    dim = examples[0].dim() - 2
    factor = getattr(model, "downsampling_factor", lambda: None)() or [1] * dim  # a plain module never downsamples
    multiples = [1] * (dim - len(factor)) + [int(k) for k in factor][-dim:]
    free: list[int] | None = None
    if not dynamic:
        try:
            _write_onnx(wrapper, examples, onnx_path, names, outputs, opset, True, multiples=multiples)
            free = multiples
        except Exception as error:  # a graph that fixes its window is exported at its size
            _log.info(f"{onnx_path.name} keeps the window's size: {type(error).__name__}: {error}")
    if free is None:
        _write_onnx(wrapper, examples, onnx_path, names, outputs, opset, dynamic)
        # a graph of the whole case takes a smaller window too, of the network's multiples
        free = multiples if dynamic else None
    manifest = model_manifest(
        onnx_path.name,
        [tuple(int(size) for size in example.shape) for example in examples],
        groups,
        int(output_shape[1]),
        heads if several else heads[0],
        opset=opset,
        input_name=input_name,
        output_name=outputs[0],
        output_group=output_group,
        outputs=[
            {"name": name, "module": head, "group": output_group, "channels": int(shape[1]), "dtype": "f32"}
            for name, head, shape in zip(outputs, heads, output_shapes, strict=True)
        ]
        if several
        else None,
        patch_overlap=patch_overlap,
        extend_slice=extend_slice,
        pad_value=pad_value,
        placement=placement,
        patch_stride=patch_stride,
        extra_manifest=extra_manifest,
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
    import os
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


def _module_path(layer: str) -> str:
    """The module an ``outputs_dataset`` key names, as the routed graph names its outputs (the predictor's own
    reading of the key)."""
    return layer.replace(";accu;", "").replace(":", ".")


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
) -> tuple[Path, dict[str, Any]]:
    """The model ``prediction_file`` builds, holding ``checkpoint``'s weights (the ones it builds with for ``None``),
    as ``model.onnx`` + ``manifest.json`` in ``output_dir`` (:func:`export_to_onnx`). The window, its overlap,
    placement and padding come from ``Dataset.Patch``, the groups the graph reads from the input groups of
    ``groups_src`` (one channel each past the first), the input channels from the model block, the heads the graph
    ends on from ``outputs_dataset`` (the last floating-point output for none). ``patch_size``, ``in_channels`` and
    ``output_module`` override them. A 2.5-D patch (``[1, H, W]``) exports its 2-D slice; a patch
    of zeros, the whole case. A model naming sub-networks (``Model.graphs``) exports each as a graph of its own
    instead, as its forward calls them on the dataset's first case, which KonfAI predicts here
    (:func:`export_graphs`), and the manifest's ``forward.graphs`` names them; the path returned is then the
    manifest's. The caller's file is never written."""
    from konfai.data.patching.blend import blend_overlap
    from konfai.network.network import ModelLoader
    from konfai.utils.config import _inline, _load_tree
    from konfai.utils.runtime import safe_torch_load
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
    dataset = section.get("Dataset") or {}
    patch: dict[str, Any] = dataset["Patch"] if isinstance(dataset.get("Patch"), dict) else {}
    groups = [
        group_src
        for group_src, src in (dataset.get("groups_src") or {}).items()
        if isinstance(src, dict)
        for group in (src.get("groups_dest") or {}).values()
        if isinstance(group, dict) and group.get("is_input", True)
    ] or ["Volume_0"]

    declared = [int(side) for side in patch["patch_size"]] if isinstance(patch.get("patch_size"), list) else []
    asked = list(patch_size or declared)
    if not asked:
        raise ConfigError(f"'{config_path}' states no Dataset.Patch.patch_size.", "Pass patch_size.")
    whole = all(side <= 0 for side in asked)
    if not whole and any(side <= 0 for side in asked):
        raise ConfigError(
            f"patch_size {asked} frees some axes and fixes others; the export fixes every axis, or frees them all.",
            "Set every axis of patch_size, or every axis to 0.",
        )
    size = [0] * len(asked) if whole else [side for side in asked if side > 1] or asked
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
        model.eval()
        if checkpoint is not None:
            model.load(safe_torch_load(checkpoint, "cpu"), init=False)
        channels = in_channels or _in_channels(model_section) or getattr(model, "in_channels", None)
        if not channels:
            raise ConfigError("The config and the model state no input channel count.", "Pass in_channels.")
        traced = [64] * len(size) if whole else size
        examples = tuple(torch.randn(1, count, *traced) for count in [channels] + [1] * (len(groups) - 1))
        window: dict[str, Any] = {
            "patch_overlap": overlap,
            "extend_slice": int(extend) if extend.lstrip("-").isdigit() else 0,
            "pad_value": pad_value,
            "placement": cast(Placement, placement),
            "patch_stride": stride,
            "dynamic": whole,
        }
        graphs = list(_clean(model_section.get("graphs")) or [])
        classes = _declared_classes(model_section["classpath"], section)
        rank = len(declared) or len(asked)
        if not graphs:
            path, manifest = export_to_onnx(
                model,
                output_dir,
                examples,
                [output_module]
                if output_module
                else [_module_path(key) for key in section.get("outputs_dataset") or {}],
                input_group=groups,
                extra_manifest=classes,
                **window,
            )
            if entered := _export_enters(section, manifest, Path(output_dir), rank):
                manifest |= entered
                written = {key: value for key, value in manifest.items() if key != "free"}  # free is the caller's
                owned_destination(Path(output_dir) / "manifest.json").write_text(json.dumps(written, indent=2))
            return path, manifest
        head = output_module or next(iter(section.get("outputs_dataset") or {}), None)
        if head is None:
            raise ConfigError(f"'{config_path}' names no outputs_dataset.", "Pass output_module.")
        case, calls = _graph_calls(tree, root, [checkpoint] if checkpoint else [], list(dict.fromkeys([*graphs, head])))
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = owned_destination(out_dir / "manifest.json")  # refused before a graph is written beside it
        files = export_graphs(model, {path: calls[path] for path in graphs}, out_dir, "model", case)
        shapes = [tuple(example.shape) for example in examples]
        channels_out = int(calls[head][0]["answered"][0][1])
        manifest = model_manifest(None, shapes, groups, channels_out, head, extra_manifest=classes, **window)
        manifest["forward"] = {"class": model_section["classpath"], "graphs": files}
        manifest |= _export_enters(section, manifest, out_dir, rank)
        path.write_text(json.dumps(manifest, indent=2))
        return path, manifest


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
            example = torch.rand(1, bound[1], *[8] * rank)
            with torch.no_grad():
                out = fold.enter(example[0].clone())
            if out.dtype not in _EXACT_IN_FLOAT32:
                raise ConfigError(
                    f"The patch_combine '{classpath}' enters a patch as {str(out.dtype).removeprefix('torch.')}, and"
                    " KonfAI Edge holds a patch in float32, which would round it.",
                    "Enter the patches as float32, or as integers of 16 bits or less.",
                )
            _write_onnx(
                _Entered(fold).eval(), (example,), out_dir / f"{name}.onnx", ["input"], ["output"], dynamic=True
            )
            entered[classpath] = {
                "enter": name,
                "channels": int(out.shape[0]),
                "dtype": str(out.dtype).removeprefix("torch."),
                "per_model": bool(cls.per_model),
            }
    return {"patch_combine": entered} if entered else {}


def _declared_classes(classpath: str, section: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What KonfAI Edge, which imports no class, reads of each class the config names by a classpath: under
    ``defaults`` the arguments it declares a default for, under ``schemas`` the schema of the block it binds (types,
    defaults, hints), both keyed by classpath. The model's class (a YAML model, built by no class of its own, has
    none) and each stage of a transform chain named by a classpath (``model:Crop``): KonfAI's own stages are typed by
    the schema of the config itself."""
    from konfai.config_schema import class_schema, declared_defaults
    from konfai.network.network import ModelLoader
    from konfai.utils.utils import get_module, module_attribute

    classes: dict[str, type] = {}
    if not ModelLoader(classpath)._yaml_path():
        # the class the classpath names, not the wrapper a module that is no Network gets
        classes[classpath] = module_attribute(*get_module(classpath, "konfai.models.python"))
    for name in _chain_classpaths(section):
        classes[name] = module_attribute(*get_module(name, "konfai.data.transform"))
    return {
        "defaults": {name: declared_defaults(cls) for name, cls in classes.items()},
        "schemas": {name: class_schema(cls) for name, cls in classes.items()},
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
    tree: dict[str, Any], root: str, checkpoints: list[str | Path], paths: list[str]
) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """The first case of ``tree``'s dataset and what the model's forward calls each module of ``paths`` with on it
    (:func:`captured_calls`): KonfAI predicts the case once, in this process, on the CPU, its outputs held in memory,
    so the run leaves no file."""
    import copy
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
        tree = copy.deepcopy(tree)
        predictor = tree[root]
        predictor["Dataset"] |= {"subset": [case], "num_workers": 0}
        predictor["torch_compile"] = False  # the hooks run eagerly
        for index, loaders in enumerate((predictor.get("outputs_dataset") or {}).values()):
            for kind in list(loaders or {}):
                store = f"konfai-export-{uuid.uuid4().hex}/output_{index}"
                loaders[kind] = {**(loaders[kind] or {}), "dataset_filename": f"{store}:memory"}
        workflow = build_predict(models=checkpoints, prediction_file=tree, predictions_dir=scratch)
        try:
            with captured_calls(workflow.model, paths) as calls:
                execute_distributed_object(workflow, gpu=[], cpu=1, overwrite=True, quiet=True)
        finally:
            for output in workflow.outputs_dataset.values():
                drop(output.filename)
    return case, calls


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
    multiples; it is checked on other sizes as :func:`export_to_onnx` checks a graph, each output held to torch by its
    relative distance. With ``extend_slice`` (``0`` included), ``model`` is a 2-D network reading a slice and that many
    neighbouring slices as more channels: the graph takes ``x`` ``[1, C, D, H, W]``, the case, and runs it on every
    slice (:class:`_Slices`). Returns the multiple each spatial axis of ``x`` takes."""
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
    dim = example.dim() - 2
    factor = getattr(model, "downsampling_factor", lambda: None)() or [1] * dim
    multiples = [1] * (dim - len(factor)) + [int(k) for k in factor][-dim:]
    path = Path(onnx_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_onnx(graph, (example,), path, ["x"], layers, opset, True, multiples=multiples, relative=True)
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
    named = {d.dim_param for d in source.type.tensor_type.shape.dim} - {""}

    def known(d: Any) -> int | str | None:  # a number, or a name of x's: not one inference makes up (unk__0)
        return d.dim_value if d.HasField("dim_value") else d.dim_param if d.dim_param in named else None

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
            if name and name not in dims and name not in read_as_shape and None in shapes.get(name, [None])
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
        return (
            _WHOLE
            if indices is None or x[axis] is not None
            else [*x[:axis], *[None] * np.ndim(indices), *x[axis + 1 :]]
        )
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
def captured_calls(model: torch.nn.Module, paths: list[str]) -> Iterator[dict[str, list[dict[str, Any]]]]:
    """The calls of each sub-network ``paths`` names (``Model.graphs``) while the block runs, in order. Each is its
    arguments ``(args, kwargs)`` flattened: ``names``, each leaf by its place (``0``, ``image_embeddings``,
    ``points.0``), ``form``, a tensor's shape or the value of any other leaf, its tensors' ``dtypes`` and the
    ``spec`` that rebuilds its containers; a call of a form no call before had keeps its ``tensors`` on the host, the
    first the names of the tensors it answered (``outputs``: ``output``, ``output.0``), whose shapes each call keeps
    (``answered``). The hooks sit on ``model``'s modules, and on a copy of it made in the block."""
    from torch.utils._pytree import tree_flatten_with_path, tree_leaves

    from konfai.network.network.model import graph_module

    def named(keys: tuple[Any, ...]) -> str:
        return ".".join(str(getattr(key, "key", getattr(key, "idx", key))) for key in keys)

    calls: dict[str, list[dict[str, Any]]] = {path: [] for path in paths}

    def hook(path: str) -> Callable[..., None]:
        def record(_module: torch.nn.Module, args: tuple, kwargs: dict, output: Any) -> None:
            flat, spec = tree_flatten_with_path((args, kwargs))
            tensors = [leaf for _, leaf in flat if isinstance(leaf, torch.Tensor)]
            call = {
                "names": [named(keys[1:]) for keys, _ in flat],
                "form": [tuple(leaf.shape) if isinstance(leaf, torch.Tensor) else leaf for _, leaf in flat],
                "dtypes": [leaf.dtype for leaf in tensors],
                "spec": spec,
                "answered": [tuple(leaf.shape) for leaf in tree_leaves(output) if isinstance(leaf, torch.Tensor)],
            }
            # one example of each form: the graph is traced on one whose free axes are not of size 1
            # ponytail: one copy per form, as many as the case's prompts; keep the forms' sizes alone if that weighs
            if all(kept["form"] != call["form"] for kept in calls[path] if "tensors" in kept):
                call["tensors"] = [leaf.detach().cpu() for leaf in tensors]
            if not calls[path]:
                call["outputs"] = [
                    f"output.{named(keys)}" if keys else "output"
                    for keys, leaf in tree_flatten_with_path(output)[0]
                    if isinstance(leaf, torch.Tensor)
                ]
            calls[path].append(call)

        return record

    handles = [graph_module(model, path).register_forward_hook(hook(path), with_kwargs=True) for path in paths]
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
    case: str,
    opset: int = 18,
) -> dict[str, str]:
    """Each sub-network of ``model`` the forward called on ``case`` (``calls``, :func:`captured_calls`) as a graph of
    its own, ``<stem>.<path>.onnx`` in ``out_dir`` with the ``:`` of the path written ``.``, which no module's name
    holds. The calls must agree on all but their tensors' sizes (names, containers, dtypes, other values). An axis
    the calls handed sizes apart is left free, which the trace must keep: it is traced on the first call of size
    other than 1 on each such axis (torch before 2.8 fixes an axis its example holds at 1), and a graph that fixes
    one anyway is refused. The others are as traced. Returns each path's graph by its file's stem, the manifest's
    name for it (``forward.graphs``)."""
    from konfai.network.network.model import graph_module

    def same_form(first: list[Any], other: list[Any]) -> bool:
        """A tensor of the same rank where ``first`` has one, the same value anywhere else."""
        return all(
            len(a) == len(b) if isinstance(a, tuple) and isinstance(b, tuple) else a == b
            for a, b in zip(first, other, strict=True)
        )

    graphs: dict[str, str] = {}
    # Every graph exported and checked before one replaces what out_dir held: a refused one leaves the bundle whole
    staging = Path(tempfile.mkdtemp(prefix=f".{stem}.", suffix=".partial", dir=out_dir))
    try:
        for path, seen in calls.items():
            if not seen:
                raise ConfigError(
                    f"Model.graphs names '{path}', which the model's forward never calls on case '{case}'.",
                    "Name in Model.graphs the sub-networks the forward calls.",
                )
            first = seen[0]
            if odd := next(
                (
                    call
                    for call in seen
                    if any(call[key] != first[key] for key in ("names", "spec", "dtypes"))
                    or not same_form(first["form"], call["form"])
                ),
                None,
            ):
                raise ConfigError(
                    f"The model's forward calls '{path}' on case '{case}' with arguments of two forms ({', '.join(first['names'])}"
                    f" then {', '.join(odd['names'])}, or other containers, dtypes or values than tensors), and one graph"
                    " takes one form.",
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
            _write_onnx(
                _Called(graph_module(model, path), example).eval(),
                tuple(example["tensors"]),
                staging / f"{name}.onnx",
                [first["names"][index] for index in at],
                first["outputs"],
                opset,
                axes=free,
            )
            graphs[path] = name
        names = list(graphs.values())
        if len({name.lower() for name in names}) < len(names):  # one file where a file system tells no case apart
            raise ConfigError(
                f"Two of the graphs Model.graphs names differ only in case: {', '.join(names)}.",
                "Name each sub-network so that its path differs from the others' in more than case.",
            )
        # every destination checked before the first is replaced: a refusal leaves the bundle as it was
        targets = [owned_destination(out_dir / f"{name}.onnx") for name in names]
        for name, target in zip(names, targets, strict=True):
            (staging / f"{name}.onnx").replace(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return graphs
