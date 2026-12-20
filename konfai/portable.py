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

"""The portable-runtime contract: which KonfAI stages a Python-free runtime can execute, and what
each one carries.

Two registries, read by both compilers, the PREDICTION one (:func:`compile_prediction`, which the
``konfai_apps`` bundle export goes through) and the TRANSFORM one (:func:`compile_transform`): ``OP_MAP``
holds the ops a buffer runs, ``_CHAIN_OPS`` adds the ones a TRANSFORM chain runs on its own, and
``PROGRAM_TRANSFORMS`` names the stages a prediction program builds a step for instead. A stage outside them
has no portable form, and is refused by name rather than approximated, because a chain the two engines read
differently is wrong data and not an error. Each compiler builds the workflow first, so every refusal KonfAI
itself makes (an unbound key, a chain with no ``Write``) comes before a program is emitted.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import random
import re
import shutil
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from itertools import chain, combinations, islice, repeat, takewhile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args

from ruamel.yaml import YAML

from konfai.utils.errors import ConfigError, KonfAIError, KonfAIWarning, PredictorError, TransformError

#: The interpolations a program's own ``resample_<interpolation>`` op, which puts one buffer on another's grid, carries.
BODY_INTERPOLATIONS = ("linear", "nearest", "cubic")

if TYPE_CHECKING:
    from konfai.utils.utils import Placement

#: The program format the portable runtime parses. Raised when a field's meaning changes.
TRANSFORM_PROGRAM_VERSION = 4

#: The prediction program format the portable runtime parses. Raised when a field's meaning changes.
PREDICTION_PROGRAM_VERSION = 3
#: The version of the networks file KonfAI Edge reads a config with (`networks_of`), and its name beside the program.
NETWORKS_VERSION = 1
NETWORKS_FILE = "networks.json"
#: The arguments of konfai's ``Network`` that training reads and the export does not: no part of a graph.
TRAINING_ARGUMENTS = (
    "optimizer",
    "schedulers",
    "outputs_criterions",
    "nb_batch_per_step",
    "init_type",
    "init_gain",
    "allow_head_resize",
)
#: What the export says of a model's graph, the keys of its manifest KonfAI Edge takes from the networks file.
GRAPH_KEYS = (
    "konfai_edge_manifest",
    "model",
    "opset",
    "output_module",
    "input",
    "output",
    "outputs",
    "accumulation_dtype",
)
# The steps a compile makes by running the app's code, as it makes them (`_publish`), and the arguments each published
# stage's class declares a default for, by class: open while one compiles.
_published: ContextVar[tuple[list[dict[str, Any]], dict[str, dict[str, Any]]] | None] = ContextVar(
    "published", default=None
)


def clean(value: Any) -> Any:
    """A YAML ``None`` in either spelling, as ``None``."""
    return None if value in (None, "None") else value


def _mapping(value: Any) -> dict[str, Any]:
    """``value`` when it is a mapping, else ``{}``: a key written with nothing under it."""
    return value if isinstance(value, dict) else {}


#: How a refusal's hint names the run konfai itself makes of what the program cannot carry.
_RUN, _PREPARE, _PREDICT = "run this config", "prepare this dataset", "predict this config"


def _or_konfai(advice: str, run: str = _RUN) -> str:
    """A refusal's hint: ``advice``, or the same run made by konfai itself."""
    return f"{advice}, or {run} with konfai itself."


def _op_cast(p: dict[str, Any]) -> dict[str, Any]:
    import torch

    # konfai's TensorCast resolves the name through torch, so an alias ("float", "long") is spelled the
    # way the runtime names the dtype.
    dtype = getattr(torch, str(p.get("dtype", "float32")))
    # round: a float rounded half to even before the cast.
    return {
        "op": "cast",
        "dtype": str(dtype).removeprefix("torch."),
        **({"round": True} if clean(p.get("round")) else {}),
    }


def _op_resample(
    p: dict[str, Any], datasets: list[str] | None = None, roots: list[str] | None = None
) -> dict[str, Any]:
    # A spacing, a shape or a reference image is portable: the runtime derives the first two from the volume
    # in hand and reads the third's header. So is a displacement field, read beside the case, and a transform
    # stored beside it, looked up in the run's datasets (`roots`).
    field = _field(p, datasets)
    stored = _stored(p, roots)
    reference = clean(p.get("reference"))
    step: dict[str, Any]
    if reference is not None:
        # konfai places a reference by its own header and ignores align.
        step = {"op": "resample", "reference": _reference(p, str(reference), datasets)}
    else:
        if clean(p.get("scale")) is not None:
            raise TransformError(
                "'Resample' names its grid by a scale, which the portable runtime has no form for.",
                _or_konfai("Name the spacing or the shape the scale gives"),
            )
        spacing, shape = clean(p.get("spacing")), clean(p.get("shape"))
        # A map alone moves the case on its own grid (konfai's `_OwnGrid`), which ignores align.
        # konfai's own refuses a spacing and a shape (_built_as_konfai).
        if spacing is None and shape is None and not (field or stored):
            raise TransformError(
                "'Resample' names neither a spacing nor a shape.",
                "A portable Resample names a 'spacing', a 'shape' or a 'reference', exactly one, or a map alone"
                " (a field or stored transforms).",
            )
        # konfai reads a shape in array order and a component <= 0 as its axis kept.
        step = {"op": "resample"}
        if spacing is not None:
            step["spacing"] = [float(s) for s in spacing]
        elif shape is not None:
            step["shape"] = [max(0, int(s)) for s in shape]
        # Written off konfai's default only, so a grid placed by extent compiles as it always has.
        align = str(clean(p.get("align")) or "extent")
        # Another library's grid rule (konfai's `Resample.grid`) counts and places the pixels itself, align aside.
        grid = str(clean(p.get("grid")) or "konfai")
        if grid != "konfai":
            step["grid"] = grid
        elif align != "extent" and (spacing is not None or shape is not None):
            step["align"] = align
    step.update(field)
    step.update(stored)
    # `edge` reads the source's edge pixel past it, a number fills with it, NaN spelled "nan" (JSON has no NaN).
    fill = clean(p.get("fill"))
    if fill == "edge":
        step["fill"] = fill
    elif float(fill or 0.0):
        step["fill"] = _number(float(fill))
    if (antialias := clean(p.get("antialias"))) is not None:
        step["antialias"] = str(antialias)
    if (border := str(clean(p.get("antialias_border")) or "mirror")) != "mirror":
        step["antialias_border"] = border
    for key in ("antialias_sigma", "tolerance"):  # konfai's 0 leaves either out
        if value := float(clean(p.get(key)) or 0.0):
            step[key] = value
    interpolation = clean(p.get("interpolation"))
    if interpolation is not None:
        step["interpolation"] = interpolation
    # Left unset, konfai picks from the dtype the volume arrives in: resolve_interpolation decides it.
    return step


def _number(value: float) -> float | str:
    """A fill as the program writes it: the number, NaN spelled ``"nan"``, which JSON has no number for."""
    return "nan" if math.isnan(value) else value


def _fill(stated: Any, forward: Any) -> Any:
    """The fill an inverse writes: ``stated`` (``edge`` or a number) when given, else the forward's; ``None`` for
    konfai's 0, which the program leaves unsaid."""
    if stated is None:
        return forward
    return stated if stated == "edge" else (_number(float(stated)) or None)


def _field(p: dict[str, Any], datasets: list[str] | None) -> dict[str, Any]:
    """Where konfai reads a Resample's displacement field, the case's entry of its group
    (``_DisplacementSource``): ``field_group`` beside the case, or the group of the store ``field`` names, its
    only one when ``field_group`` names none, which only a TRANSFORM or an evaluation program looks up. ``{}`` for
    no field."""
    field, group = clean(p.get("field")), clean(p.get("field_group"))
    if field is not None and not str(field).strip():
        field = None
    if field is None:
        return {} if group is None else {"field_group": _literal_group(str(group), TransformError)}
    if datasets is None:
        raise TransformError(
            f"'Resample' reads its fields from the store '{field}', which only a TRANSFORM or an evaluation program"
            " looks up.",
            _or_konfai("Store the fields beside the cases and name their group alone (field_group)", _PREDICT),
        )
    from konfai.data.transform.resample import _DisplacementSource

    group = _DisplacementSource(str(field), group).group_for(None)
    return {"field_group": _literal_group(group, TransformError), "field_dataset": source_of(str(field))}


def _stored(p: dict[str, Any], roots: list[str] | None) -> dict[str, Any]:
    """Where konfai reads a Resample's stored transforms (``Resample._decode_stored``): each group, in the order the
    stage declares it with whether to invert it, looked up in the run's ``dataset_filenames`` in order, which is
    what both workflows hand their stages. ``{}`` for none."""
    transforms = clean(p.get("transforms"))
    if transforms is None:
        return {}
    if roots is None:
        raise TransformError(
            "'Resample' reads stored transforms, which the program looks up in the run's datasets, and this chain"
            " names none.",
            _or_konfai("Apply them in the model's own input chain", _PREDICT),
        )
    groups = [
        {"group": _literal_group(str(group), TransformError), "invert": bool(invert)}
        for group, invert in dict(transforms).items()
    ]
    return {"transforms": {"groups": groups, "datasets": [source_of(str(root)) for root in roots]}}


def _reference(p: dict[str, Any], entry: str, datasets: list[str] | None) -> dict[str, Any]:
    """Where konfai looks a Resample's reference image up: ``reference_dataset``, else the run's roots in order,
    each with the group holding the image. The entry keeps ``{case}``, which the runtime resolves per case."""
    if datasets is None:
        raise TransformError(
            f"'Resample' adopts the grid of the reference '{entry}', which only a TRANSFORM or an evaluation"
            " program looks up.",
            _or_konfai("Resample onto a spacing or a shape"),
        )
    from konfai.data.transform.resample import _ReferenceGrid
    from konfai.utils.dataset import Dataset

    stated = clean(p.get("reference_dataset"))
    grid = _ReferenceGrid(entry, clean(p.get("reference_group")), stated)
    found = []
    for spec in [str(stated)] if grid.dataset is not None else datasets:
        source = source_of(spec)
        dataset = grid.dataset if grid.dataset is not None else Dataset(source["root"], source["format"])
        found.append({**source, "group": grid._group_in(dataset)})
    return {"entry": grid.entry, "datasets": found}


def _one_per_channel(value: Any, name: str) -> float:
    """A statistic konfai states per channel, as the single number the runtime applies to every channel."""
    if isinstance(value, list):
        if len(value) != 1:
            raise TransformError(
                f"'Standardize' states {len(value)} values for '{name}', one per channel, and the"
                " portable runtime applies a single one to every channel.",
                _or_konfai("State one value", _PREPARE),
            )
        return float(value[0])
    return float(value)


def _refuse_lazy(stage: str, p: dict[str, Any]) -> None:
    """A lazy ``Standardize`` or ``Normalize`` records its statistic for a later stage and hands its input back:
    as an op it would rewrite every voxel, as no step it would leave that statistic unrecorded."""
    if clean(p.get("lazy")):
        raise TransformError(
            f"'{stage}' is lazy: it records a statistic for a later stage to apply, and the portable runtime"
            " carries no recorded statistic.",
            "Run this config with konfai itself.",
        )


def _op_canonical(p: dict[str, Any]) -> dict[str, Any]:
    from konfai.data.transform import Canonical

    orientation = str(clean(p.get("orientation", "RAS"))).upper()  # konfai reads the letters in any case
    Canonical(orientation=orientation)  # refuses a code that names no orientation
    return {
        "op": "canonical",
        # resample: false permutes and flips an oblique case onto its nearest axes rather than resample it.
        **({"resample": False} if clean(p.get("resample", True)) is False else {}),
        "orientation": orientation,
    }


def _op_crop(p: dict[str, Any]) -> dict[str, Any]:
    """konfai's ``Crop``, each parameter written off its default: the box of the group ``source_group`` read
    beside the case or of the volume in hand, its ``labels`` or ``nonzero`` voxels, grown by ``margin_mm``; the
    inverse pads back with ``fill``, over the whole grid for a case with no foreground under ``empty: fill``; or the
    volume in hand made exactly ``shape`` voxels per axis, cropped to its centre or padded with ``fill``."""
    step: dict[str, Any] = {"op": "crop"}
    if (shape := clean(p.get("shape"))) is not None:
        step["shape"] = [int(extent) for extent in shape]
    if (source := clean(p.get("source"))) is not None:
        step["source_group"] = _literal_group(str(source), TransformError)
    if (labels := clean(p.get("labels"))) is not None:
        step["labels"] = [int(label) for label in labels]
    if margin := float(clean(p.get("margin_mm")) or 0.0):
        step["margin_mm"] = margin
    if (fill := clean(p.get("fill"))) is not None:
        step["fill"] = _number(float(fill))
    if clean(p.get("empty")) == "fill":
        step["empty"] = "fill"
    if clean(p.get("nonzero")):
        step["nonzero"] = True
    if (points := clean(p.get("points"))) is not None:
        step["points_group"] = _literal_group(str(points), TransformError)
    if (onto := clean(p.get("onto"))) is not None:
        step["onto_group"] = _literal_group(str(onto), TransformError)
    return step


def _op_points_on_grid(p: dict[str, Any]) -> dict[str, Any]:
    """konfai's ``PointsOnGrid``: the points of the group in hand on the voxels of the group ``reference``."""
    from konfai.data.transform import PointsOnGrid

    stage = PointsOnGrid(**{key: clean(value) for key, value in p.items() if clean(value) is not None})
    return {
        "op": "points_on_grid",
        "reference_group": _literal_group(stage.reference, TransformError),
        "rounding": stage.rounding,
    }


def _op_draw_prompts(p: dict[str, Any]) -> dict[str, Any]:
    """konfai's ``DrawPrompts``, as konfai binds it: the prompts of ``points_group`` drawn after the volume's channels,
    the last mask ``previous_group`` first when it names one. The ball's values are the runtime's to compute from its
    radius (``prompts.distance_ball``): square roots of whole numbers over the largest, the same bits there."""
    from konfai.data.transform import DrawPrompts

    stage = DrawPrompts(**{key: clean(value) for key, value in p.items() if clean(value) is not None})
    return {
        "op": "draw_prompts",
        "points_group": _literal_group(stage.points, TransformError),
        **({"previous_group": _literal_group(stage.previous, TransformError)} if stage.previous is not None else {}),
        "kinds": stage.channels,
        "radius": stage.radius,
        **({"growth": True} if stage.growth else {}),
    }


def _op_standardize(p: dict[str, Any]) -> dict[str, Any]:
    _refuse_lazy("Standardize", p)
    step: dict[str, Any] = {"op": "standardize"}
    for name in ("mean", "std"):
        if clean(p.get(name)) is not None:
            step[name] = _one_per_channel(p[name], name)
    if clean(p.get("nonzero")):
        step["nonzero"] = True
    return _masked(step, p, measures="mean" not in step or "std" not in step)


def _masked(step: dict[str, Any], p: dict[str, Any], *, measures: bool) -> dict[str, Any]:
    """``step`` reading the group its stage's ``mask`` names beside the case, when the stage measures: konfai
    measures over the mask, and never reads the mask of a stage that states its numbers."""
    mask = clean(p.get("mask"))
    if mask is not None and measures:
        step["mask_group"] = _literal_group(str(mask), TransformError)
    return step


def _op_mask(p: dict[str, Any]) -> dict[str, Any]:
    # konfai's Mask reads a path ending in .mha as a file of its own, anything else as a group of the case.
    path = str(p.get("path", "./default.mha"))
    if path.endswith(".mha"):
        raise TransformError(
            f"'Mask' reads the file '{path}', and the portable runtime reads a mask stored as a group of the case.",
            _or_konfai("Store the mask beside each case and name its group in path", _PREPARE),
        )
    return {
        "op": "mask",
        "mask_group": _literal_group(path, TransformError),
        "value_outside": float(p.get("value_outside", 0)),
    }


def _op_normalize(p: dict[str, Any]) -> dict[str, Any]:
    _refuse_lazy("Normalize", p)
    if clean(p.get("channels")):
        raise TransformError(
            f"'Normalize' rescales the channels {p['channels']} by their own extrema, and the portable runtime"
            " rescales every channel by the volume's.",
            _or_konfai("Drop channels"),
        )
    percentiles = clean(p.get("percentiles"))
    return {
        "op": "normalize",
        **_bounds("Normalize", p),
        **({"percentiles": [float(q) for q in percentiles]} if percentiles else {}),
    }


def _bounds(stage: str, p: dict[str, Any]) -> dict[str, float]:
    """The ``min_value`` and ``max_value`` a ``Normalize`` or an ``UnNormalize`` rescales to."""
    return {name: float(p.get(name, _default(stage, name))) for name in ("min_value", "max_value")}


def _default(stage: str, name: str) -> Any:
    """konfai's own default for parameter ``name`` of the transform ``stage``, read off its signature: what a
    config that leaves the key out binds."""
    import inspect

    from konfai.data import transform as stages

    return inspect.signature(getattr(stages, stage)).parameters[name].default


def _op_pad(p: dict[str, Any]) -> dict[str, Any]:
    # Only a constant border is portable: a reflected one would need the runtime to mirror rows it does
    # not hold when the pad is wider than the axis.
    mode = str(p.get("mode", "constant"))
    if mode.split(":")[0] != "constant":
        raise TransformError(
            f"'Padding' fills its border with mode '{mode}', which has no portable runtime op.",
            "A portable Padding uses mode 'constant' or 'constant:<value>'.",
        )
    padding = p.get("padding", _default("Padding", "padding"))
    return {"op": "pad", "padding": [int(x) for x in padding], "mode": mode}


def _op_clip(p: dict[str, Any]) -> dict[str, Any]:
    # A bound is a fixed number or a data-dependent spec ("min"/"max"/"percentile:<q>") the runtime
    # resolves against the volume in hand.
    def bound(value: Any) -> Any:
        return value if isinstance(value, str) else float(value)

    saved = [key for key in ("save_clip_min", "save_clip_max") if clean(p.get(key))]
    if saved:
        # A saved bound becomes the volume's Min or Max, which a later Normalize takes over measuring its own.
        raise TransformError(
            f"'Clip' with {' and '.join(saved)} records its bound as the volume's statistic, which a later"
            " 'Normalize' reads in place of the volume's own extrema, and the portable runtime measures the extrema.",
            _or_konfai("Set save_clip_min and save_clip_max to false and give Normalize its bounds"),
        )
    step = {"op": "clip", "min_value": bound(p.get("min_value", -1024)), "max_value": bound(p.get("max_value", 1024))}
    return _masked(step, p, measures=isinstance(step["min_value"], str) or isinstance(step["max_value"], str))


def _op_axes(stage: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``Flip`` or ``Permute``: ``dims`` names spatial axes in array order, ``|``-separated, which konfai
    reads as tensor dims ``d + 1``. The runtime refuses the axes torch refuses."""

    def compile_stage(p: dict[str, Any]) -> dict[str, Any]:
        # konfai's own stage has read them (_built_as_konfai).
        return {"op": stage.lower(), "axes": [int(d) for d in str(p.get("dims", "1|0|2")).split("|")]}

    return compile_stage


def _op_select_label(p: dict[str, Any]) -> dict[str, Any]:
    from konfai.data.transform import SelectLabel

    # konfai's own reading of the "(old,new)" strings, which refuses what it cannot read.
    return {"op": "relabel", "pairs": [list(pair) for pair in SelectLabel(clean(p.get("labels")) or []).labels]}


def _op_flat_label(p: dict[str, Any]) -> dict[str, Any]:
    # konfai's FlatLabel writes 1 where the voxel equals a label it lists, and above 0 when it lists none.
    labels = clean(p.get("labels"))
    if not labels:
        return {"op": "relabel", "positive": 1}
    return {"op": "relabel", "pairs": [[int(label), 1] for label in labels]}


def _op_threshold_labels(p: dict[str, Any]) -> dict[str, Any]:
    from konfai.data.transform import ThresholdLabels

    # konfai's own reading, which refuses a label outside uint8 and a priority that is no order of the channels.
    stated = {key: clean(p.get(key)) for key in ("threshold", "priority", "sigmoid")}
    stage = ThresholdLabels(clean(p.get("labels")) or [], **{k: v for k, v in stated.items() if v is not None})
    return {
        "op": "threshold_labels",
        "threshold": stage.threshold,
        "labels": stage.labels,
        "priority": stage.priority,
        "sigmoid": stage.sigmoid,
    }


def _op_keep_largest_component(p: dict[str, Any]) -> dict[str, Any]:
    # The largest component of the foreground (of each label, per_label), the rest set to 0; the foreground is the
    # channel `mask` names, which the output drops, else any channel's non-zero voxels.
    connectivity = int(clean(p.get("connectivity", 6)))
    return {
        "op": "keep_largest_component",
        **({"mask": int(p["mask"])} if clean(p.get("mask")) is not None else {}),
        **({"per_label": True} if p.get("per_label") else {}),
        **({"connectivity": connectivity} if connectivity != 6 else {}),
        **({"min_size": int(p["min_size"])} if clean(p.get("min_size")) else {}),
    }


def _op_brightness(p: dict[str, Any]) -> dict[str, Any]:
    # konfai draws the groups the draw names and leaves the others as they are; the runtime draws the chain
    # it is written in.
    if clean(p.get("groups")) is not None:
        raise TransformError(
            f"'Brightness' names the groups {p['groups']} it draws, and the portable runtime draws every copy of"
            " the chain it is written in.",
            _or_konfai("Drop groups", _PREPARE),
        )
    return {"op": "brightness", "b_std": float(p["b_std"])}


def _op_over_channels(stage: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``Softmax`` or ``Argmax``: the runtime reads across the channel axis, konfai's ``dim: 0``, and has
    no kernel for another axis, so any other is refused by name rather than run on the channels."""

    def compile_stage(p: dict[str, Any]) -> dict[str, Any]:
        dim = int(p.get("dim", 0))
        if dim != 0:
            raise TransformError(
                f"'{stage}' reads across dim {dim}, and the portable runtime reads across the channel axis (dim 0) only.",
                _or_konfai("Set dim: 0"),
            )
        return {"op": stage.lower(), "dim": 0}

    return compile_stage


def _admitted(step: dict[str, Any]) -> dict[str, Any]:
    """``step`` as an op emitted it, its keys checked against the contract's table (``portable_schema.CHAIN_OPS``):
    a key the table does not admit, or one it requires and the op left out, is an error of this compiler."""
    from konfai.portable_schema import CHAIN_OPS

    admitted, required = CHAIN_OPS[step["op"]]
    unknown = sorted(set(step) - {"op"} - set(admitted))
    missing = sorted(set(required) - set(step))
    if unknown or missing:
        raise AssertionError(
            f"the compiler emitted '{step['op']}' with keys {unknown} outside the contract, missing {missing}"
        )
    return step


#: Exports a run of pointwise output transforms, handed the post steps before it, as one graph: the step that runs it.
FoldOut = Callable[[list[Callable[[Any], Any]], list[dict[str, Any]]], dict[str, Any]]
#: A ``FoldOut`` handed, past the steps, the dtype konfai hands the run.
TypedFoldOut = Callable[[list[Callable[[Any], Any]], list[tuple[dict[str, Any], str | None]], str], dict[str, Any]]
#: Exports the two graphs of a ``CaseStatistic``, handed its parameters: the step that runs them.
StatisticOut = Callable[[dict[str, Any]], dict[str, Any]]
#: The volume an app's own class is probed on past the steps of its chain before it: the channels they leave, at the
#: rank of the case.
Probe = Callable[[list[dict[str, Any]], str | None], tuple[int, ...]]


def _built_as_konfai(stage: str, op: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """``op`` past konfai's own ``stage`` (a transform, else a draw) built from the step's params, each the argument
    of the same name: a key or a value the class refuses is refused at compile as konfai's run refuses it, by the
    class's own refusal, a key it does not take by the keys it does."""

    def compile_step(p: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        from konfai.data import augmentation

        built = _stage_class(stage) or getattr(augmentation, stage)
        # Every key, a draw's prob too: konfai binds a chain's draw by its constructor keys alone and refuses a prob
        # nothing reads there (a test-time draw's is read apart, through Prob, and reaches no op).
        params = {key: clean(value) for key, value in _mapping(p).items()}
        try:
            built(**params)
        except TypeError as error:  # a key it does not take, or one it needs left out
            raise TransformError(
                f"'{stage}' was given {sorted(params)}, which konfai's {stage} refuses: {error}.",
                f"Give it the keys konfai's {stage} takes: {', '.join(inspect.signature(built).parameters)}.",
            ) from None
        return op(p, *args, **kwargs)

    return compile_step


#: KonfAI transform name -> the runtime op it compiles to, past konfai's own refusals (:func:`_built_as_konfai`). A
#: stage outside this map has no portable form; each compiler refuses it by name. Either workflow's program reads the
#: companion group a stage names beside its case, into a buffer of its own.
_OPS: dict[str, Callable[..., dict[str, Any]]] = {
    "TensorCast": _op_cast,
    "Clip": _op_clip,
    "Resample": _op_resample,
    "Padding": _op_pad,
    "Dilate": lambda p: {"op": "dilate", "radius": int(p.get("dilate", _default("Dilate", "dilate")))},
    "Fill": lambda p: {"op": "fill", "fill": _number(float(p.get("value", _default("Fill", "value"))))},
    "WorldCoordinates": lambda _p: {"op": "world_coordinates"},
    # Canonical reorients from the volume's own direction cosines at runtime, onto RAS or the orientation it names.
    "Canonical": _op_canonical,
    # Flip and Permute move the voxels and, as konfai's do, leave the geometry untouched.
    "Flip": _op_axes("Flip"),
    "Permute": _op_axes("Permute"),
    "Standardize": _op_standardize,
    "Normalize": _op_normalize,
    "UnNormalize": lambda p: {"op": "unnormalize", **_bounds("UnNormalize", p)},
    "Softmax": _op_over_channels("Softmax"),
    "Argmax": _op_over_channels("Argmax"),
    # SelectLabel and FlatLabel are one relabel. OneHot's inverse, an argmax, has no runtime op (INVERTIBLE_OPS);
    # a cast's puts the volume back in the dtype it was stored in, which the runtime's reader recorded.
    "SelectLabel": _op_select_label,
    "FlatLabel": _op_flat_label,
    # A sigmoid head's label rule, one uint8 channel.
    "ThresholdLabels": _op_threshold_labels,
    "OneHot": lambda p: {"op": "one_hot", "num_classes": int(p["num_classes"])},
    "Crop": _op_crop,
    # The prompts of a fiducial group, on a volume's voxels or drawn as its channels.
    "PointsOnGrid": _op_points_on_grid,
    "DrawPrompts": _op_draw_prompts,
    # konfai's Gradient: the first difference along each spatial axis, per axis or folded into the norm
    # of their sigmoids.
    "Gradient": lambda p: {"op": "gradient", "per_dim": bool(clean(p.get("per_dim", False)))},
    # konfai's Norm folds the volume's trailing axis into the magnitude of what it holds; its
    # channel-first sibling Magnitude folds the channel axis and leaves the grid.
    "Norm": lambda _p: {"op": "norm"},
    "Magnitude": lambda _p: {"op": "magnitude"},
    # ITK's HistogramMatchingImageFilter at konfai's settings, onto a group read as stored beside the case.
    "HistogramMatching": lambda p: {"op": "histogram_match", "reference_group": str(p["reference_group"])},
    "Percentage": lambda p: {"op": "percentage", "baseline": float(p["baseline"])},
    "KeepLargestComponent": _op_keep_largest_component,
}
OP_MAP = {stage: _built_as_konfai(stage, op) for stage, op in _OPS.items()}
# A prediction's Mask is a program step over a nested model's buffer (PROGRAM_TRANSFORMS). A Crop finds its box
# at run time (`compile_chain` says where it may); a prediction refuses it, konfai undoing it by a replicate pad.
# Brightness is a draw, compiled only past an Expand marker (`_compile_group`): konfai refuses one anywhere else.
_CHAIN_OPS = {
    **OP_MAP,
    "Mask": _built_as_konfai("Mask", _op_mask),
    "Brightness": _built_as_konfai("Brightness", _op_brightness),
}


def _chain_step(stage: str, params: Any, datasets: list[str] | None) -> dict[str, Any]:
    """The op of a chain stage; a ``Resample`` looks its field, its reference and its stored transforms up in
    ``datasets``."""
    return _CHAIN_OPS[stage](params, datasets, datasets) if stage == "Resample" else _CHAIN_OPS[stage](params)


def moves_the_volume(step: dict[str, Any]) -> bool:
    """Whether a step can move the grid or the values the foreground box is found in. A cast to float32 or float64
    cannot: the runtime holds every value as float32 either way, and konfai's box is the same in either. One to half
    rounds them, as one that rounds first does (0.4 rounds to 0)."""
    return not (step["op"] == "cast" and step.get("dtype") in ("float32", "float64") and not step.get("round"))


def refuse_a_late_crop(
    name: str, moved: str | None, error: type[KonfAIError], run: str = _PREDICT, params: Any = None
) -> None:
    """konfai's ``Crop`` keeps the box of the group as stored and the runtime the box of the volume it is
    handed: one box only while no stage before it moved the grid or the values. A crop to a ``shape`` finds
    no box: both take the centre of the volume handed; a ``handed`` one measures its box there too."""
    stated = _mapping(params)
    if (
        base_name(name) != "Crop"
        or moved is None
        or clean(stated.get("shape")) is not None
        or clean(stated.get("handed"))
    ):
        return
    raise error(
        f"'{name}' follows '{moved}', and konfai crops to the box it finds in the group as stored, whatever"
        f" '{moved}' did to the volume, where the portable runtime finds the box in the volume it is handed.",
        _or_konfai(
            "Give the Crop handed: true, put it first in the chain, or run what precedes it as a chain of its own", run
        ),
    )


def _restored(manifest: dict[str, Any]) -> set[str]:
    """The casts of a model's input chain that its output chain undoes, back to the stored dtype."""
    return {step["id"] for step in manifest.get("preprocessing", []) if step["op"] == "cast" and "id" in step}


def _blended(manifest: dict[str, Any]) -> tuple[int, str]:
    """What a model's chain starts from: what its app's own Fold leaves, else its head's float32 channels."""
    blended = manifest.get("blended") or {}
    return int(blended.get("channels") or manifest["output"]["channels"]), str(blended.get("dtype") or "float32")


#: The evaluation's folds of a stack of members, each a float32 map.
_MEMBER_FOLD_OPS = ("variance", "standard_deviation", "segmentation_disagreement")


def _floating(dtype: str) -> bool:
    """Whether ``dtype`` is a floating one, bfloat16 among them, as torch tells it."""
    import torch

    return bool(getattr(torch, dtype).is_floating_point)


def settles_its_grid(step: dict[str, Any]) -> bool:
    """Whether a step leaves a grid that only the case's values settle: a crop to the box it measures, or an app's own
    class handed the whole volume, which may write another grid than the one it states."""
    return (step["op"] == "crop" and "shape" not in step) or (step["op"] == "extension" and bool(step.get("whole")))


def refuse_a_prompt_after_a_measured_crop(
    name: str, measured: str | None, error: type[KonfAIError], params: Any, invertible: bool = False
) -> None:
    """A stage that puts the case's prompts on the grid it is handed (a ``DrawPrompts``, a ``Crop`` around ``points``),
    or is pasted back onto a group that lies on that grid (a ``Crop`` with ``onto`` the predictor undoes, in an
    ``invertible`` chain), after ``measured``, the first stage of its chain whose grid the case's values settle
    (:func:`settles_its_grid`): the portable runtime plans a chain from the headers, which hold the grid such a stage
    starts from, where the run takes the one it leaves."""
    if measured is None:
        return
    stage, stated = base_name(name), _mapping(params)
    prompted = stage == "DrawPrompts" or (stage == "Crop" and clean(stated.get("points")) is not None)
    onto = clean(stated.get("onto")) if stage == "Crop" else None
    if not prompted and not (invertible and onto is not None and declares_inverse(name, params)):
        return
    does = (
        "puts the prompts on the grid it leaves" if prompted else f"is pasted back onto '{onto}' on the grid it leaves"
    )
    raise error(
        f"'{name}' follows '{measured}' and {does}, which '{measured}' settles on the"
        " case's values, where the portable runtime plans a chain before it reads the case.",
        _or_konfai(f"Put '{name}' before '{measured}', or run '{measured}' as a chain of its own", _PREDICT),
    )


def _result_dtype(step: dict[str, Any], dtype: str | None) -> str | None:
    """The dtype konfai's stage returns for an input of ``dtype`` (``None``: the stored one, known at run time),
    as the runtime's ``output_dtype`` settles it."""
    if "manifest" in step:  # a nested model: what its own chain leaves of what it blends, and of what it is handed
        manifest = step["manifest"]
        return _dtype_after(manifest.get("postprocessing", []), _blended(manifest)[1], _restored(manifest), dtype)
    op = step["op"]
    if op in ("cast", "onnx"):
        return str(step["dtype"])
    if op in ("extension", "extension_reduce"):
        return str(step["dtype"]) if "dtype" in step else dtype
    if op == "argmax":
        return "int64"
    if op == "threshold_labels":
        return "uint8"
    if op == "points_on_grid":
        return "float64"
    if op == "transform_to_field":  # a stored field keeps its dtype, a transform is sampled in float32
        return dtype if "reference" not in step else None
    if op in (
        "one_hot",
        "brightness",
        "norm",
        "magnitude",
        "case_statistic",
        "std",
        "draw_prompts",
        "fill",
        "world_coordinates",
        *_MEMBER_FOLD_OPS,
    ):
        return "float32"
    if op == "standardize":
        return "float32" if step.get("nonzero") or dtype not in (None, "float64") else dtype
    if op == "histogram_match":
        return "float32" if dtype == "float16" else dtype
    # On an integer volume float32, a floating one kept.
    # A median_lower, an InferenceStack's median, selects a member: it keeps their dtype.
    over_integers = ("percentage", "mean", "median", "normalize", "unnormalize", "softmax")
    if (op in over_integers or (op == "gradient" and not step.get("per_dim"))) and dtype is not None:
        return dtype if _floating(dtype) else "float32"
    return dtype


def _default_interpolation(dtype: str) -> str:
    """konfai's ``Resample._mode`` with no interpolation stated, for a volume of ``dtype``."""
    import torch

    from konfai.data.sampling import default_interpolation

    return default_interpolation(torch.empty(0, dtype=getattr(torch, dtype)))


def resolve_interpolation(
    steps: list[dict[str, Any]],
    dtype: str | None,
    undone: dict[str, str | None] | None = None,
    restored: Collection[str] = (),
) -> str | None:
    """Write on every ``resample`` step, and on every ``inverse`` of one, the interpolation konfai reads it with:
    the one its stage states, else the one the dtype at that point picks; return the dtype the steps leave.
    ``dtype`` ``None`` is the stored one, which only the runtime knows, and leaves an unstated interpolation
    unset. ``undone`` maps each resample a post chain undoes to the interpolation its stage states;
    ``restored`` names the casts it undoes, past which the volume is back in its stored dtype."""
    undone = undone or {}
    for step in steps:
        if step["op"] == "resample" or (step["op"] == "inverse" and step.get("of") in undone):
            stated = step.get("interpolation") if step["op"] == "resample" else undone[step["of"]]
            if stated is not None:
                step["interpolation"] = stated
            elif dtype is not None:
                step["interpolation"] = _default_interpolation(dtype)
        dtype = None if step["op"] == "inverse" and step.get("of") in restored else _result_dtype(step, dtype)
    return dtype


def _dtype_after(
    steps: list[dict[str, Any]], dtype: str | None, restored: Collection[str] = (), stored: str | None = None
) -> str | None:
    """The dtype konfai's stages of ``steps`` leave of ``dtype``: past the inverse of a cast ``restored`` names, the
    one the chain was handed, ``stored`` (``None``: the stored one, known at run time)."""
    for step in steps:
        dtype = stored if step.get("op") == "inverse" and step.get("of") in restored else _result_dtype(step, dtype)
    return dtype


def _reduced_dtype(dtype: str, reduction: str) -> str:
    """The dtype konfai's reduction of the test-time copies returns: ``Mean`` and ``Median`` average an
    integer copy into float32, ``Vote`` and ``Concat`` keep the copies' dtype, as the runtime's do."""
    if own_class(reduction):
        return str(_reduce_step(reduction).get("dtype", dtype))
    name = _class_name(reduction)
    if name in ("Vote", "Concat"):
        return dtype
    if name in ("Mean", "Median"):
        return dtype if _floating(dtype) else "float32"
    raise ConfigError(
        f"The test-time copies fold by '{reduction}', and the portable runtime folds by Mean, Median, Vote or Concat.",
        _or_konfai("Use one of those reductions", _PREDICT),
    )


#: The packages a chain key may name a konfai stage through, bare or module-qualified, ``konfai_apps.transforms``
#: among them for ``KonfAIInference``, the spelling the guide gives. A classpath into any other module is the
#: caller's own class: a ``Clip`` of their own is not konfai's, and compiling it as one would run another
#: operation entirely.
KONFAI_STAGE_MODULES = ("konfai.data.transform", "konfai.data.augmentation", "konfai_apps.transforms")


def base_name(name: str) -> str:
    """A chain key as the stage it names, without a repeat's suffix (``Clip#2``) or the konfai package a
    repeat is spelled through (``konfai.data.transform:Clip``)."""
    name = name.split("#", 1)[0].split("/", 1)[0]
    module, _, stage = name.rpartition(":")
    module = module.replace(":", ".")
    konfai = module in KONFAI_STAGE_MODULES or module.startswith(tuple(f"{m}." for m in KONFAI_STAGE_MODULES))
    return stage if konfai else name


def _class_name(classpath: str) -> str:
    """The class a classpath names, in either spelling (``konfai.data.reduction:Median`` -> ``Median``)."""
    return classpath.rsplit(":", 1)[-1].rsplit(".", 1)[-1]


def own_class(classpath: str) -> bool:
    """Whether a classpath names a class of the caller's own, in a module outside konfai: what an app's extension
    of KonfAI Edge implements under the same name."""
    module = classpath.split("#", 1)[0].rpartition(":")[0]
    return bool(module) and module.replace(":", ".").split(".")[0] not in ("konfai", "konfai_apps")


def _own_dtype(
    classpath: str, returned: Callable[[Any], Any], probe: tuple[int, ...] = (1, 1, 1, 1), handed: str | None = None
) -> dict[str, str]:
    """The ``dtype`` the step of an app's own class states: the one the class returns whatever it reads, nothing
    for a class that returns the dtype it reads, which is all a step of the runtime writes. ``returned`` is the
    class on a volume of the shape ``probe``, one voxel unless the class reads past it, in the dtype its chain hands
    it where that is known (``handed``), in a few where only the run knows it."""
    import torch

    got = {}
    for dtype in (handed,) if handed else _STORED_DTYPES:
        try:
            got[dtype] = str(returned(torch.zeros(probe, dtype=getattr(torch, dtype))).dtype).split(".")[-1]
        except Exception:  # nosec B112 - a dtype the class refuses is none its chain hands it
            continue
    if not got:
        raise ConfigError(
            f"'{classpath}' takes no volume of {list(probe)}, so the dtype its step writes cannot be read from it.",
            _or_konfai("Take the channels its place in the chain hands it", _RUN),
        )
    if all(given == returned_dtype for given, returned_dtype in got.items()):
        return {}
    if len(set(got.values())) > 1:
        raise ConfigError(
            f"'{classpath}' returns {got} for these dtypes, and a step of the app's extension writes one dtype, or"
            " the one it reads.",
            _or_konfai("Cast in the class to one dtype", _RUN),
        )
    return {"dtype": next(iter(got.values()))}


class _GroupsRead:
    """The run's datasets as a probed class sees them: every group of the case it reads beside its volume
    (``read_companion``), recorded in order, held as zeros of ``shape`` on the grid it is probed on (``placed``:
    :func:`_probe_attribute`)."""

    def __init__(self, shape: tuple[int, ...], placed: bool = False) -> None:
        self.shape, self.placed = shape, placed
        self.read: list[str] = []
        #: What a class memoizes per case, as on a dataset (konfai's ``Dataset.case_facts``).
        self.case_facts: dict[Any, Any] = {}

    def get_infos(self, group: str, name: str) -> tuple[list[int], Any]:
        return list(self.shape), _probe_attribute(len(self.shape) - 1, self.placed)

    def is_dataset_exist(self, group: str, name: str) -> bool:
        # The probe's own group is the volume the class is handed, as stored: no other group of the case.
        if group != "probe" and group not in self.read:
            self.read.append(group)
        return True

    def read_data(self, group: str, name: str) -> tuple[Any, None]:
        import numpy as np

        return np.zeros(self.shape, np.float32), None


def _own_stage(classpath: str, params: dict[str, Any], rank: int, placed: bool = False) -> Any:
    """The app's own transform a chain names, built as konfai binds it, the groups it reads at ``rank`` recorded
    (:class:`_GroupsRead`, on the grid ``placed`` names)."""
    from konfai.utils.utils import get_module

    module, name = get_module(classpath, "konfai.data.transform")
    stage = getattr(module, name)(**params)
    stage.set_datasets([_GroupsRead((1, *_probe_extents(rank)), placed)])
    return stage


#: The extent of the volume a class that reads past the voxel is probed on along its first axis, twice it along the
#: next, and so on: wider than a neighbourhood, a multiple of 8 along each axis (a class folding blocks of voxels
#: takes it), and other along each axis, so a class that swaps two is seen to.
_PROBE_EXTENT = 8


def _probe_extents(rank: int) -> tuple[int, ...]:
    """The extents of the volume of ``rank`` axes a class is probed on."""
    return tuple(_PROBE_EXTENT * (axis + 1) for axis in range(rank))


#: What a class is probed on where its chain is not known: one channel of a 3D volume.
_VOLUME_PROBE = (1, *_probe_extents(3))


def _probe_attribute(rank: int, placed: bool = False) -> Any:
    """The geometry a probed class may read: the identity grid of ``rank`` axes, or, ``placed``, one with an origin
    and a spacing of its own along each axis and its axes in the other order."""
    import numpy as np

    from konfai.utils.dataset import Attribute

    attribute = Attribute()
    if placed:
        attribute["Origin"], attribute["Spacing"] = np.array([3.0, -2.0, 7.0][:rank]), np.array([1.5, 0.75, 2.5][:rank])
        attribute["Direction"] = np.eye(rank)[::-1].flatten()
    else:
        attribute["Origin"], attribute["Spacing"] = np.zeros(rank), np.ones(rank)
        attribute["Direction"] = np.eye(rank).flatten()
    return attribute


def _probed(stage: Any, volume: Any, attribute: Any) -> Any:
    """An app's own ``stage`` on ``volume``, its plan-time facts first, as konfai settles them (``transform_shape``)."""
    stage.transform_shape("probe", "probe", list(volume.shape[1:]), attribute)
    return stage("probe", volume, attribute)


#: The dtypes a case may be stored in: where only the run knows the one a class is handed, it is probed in each.
_STORED_DTYPES = ("uint8", "int16", "float32")


def _probed_in(
    classpath: str, params: dict[str, Any], probe: tuple[int, ...], handed: str | None, placed: bool = False
) -> list[tuple[Any, Any]]:
    """An app's own class on zeros of ``probe`` in the dtype ``handed``, or, where only the run knows it, in each
    stored dtype it takes, each run a case of its own (a fresh instance, :func:`_own_stage`) with the geometry it was
    run on (:func:`_probe_attribute`). Refused where the shape it returns is not one whatever it takes."""
    import torch

    ran: list[tuple[Any, Any]] = []
    took: list[str] = []
    failure: Exception | None = None
    for dtype in (handed,) if handed else _STORED_DTYPES:
        attribute = _probe_attribute(len(probe) - 1, placed)
        stage = _own_stage(classpath, params, len(probe) - 1, placed)
        try:
            ran.append((_probed(stage, torch.zeros(probe, dtype=getattr(torch, dtype)), attribute), attribute))
            took.append(dtype)
        except Exception as error:  # nosec B112 - a dtype the class refuses is none its chain hands it
            failure = error
    if not ran and failure is not None:
        raise failure
    if len(shapes := {tuple(returned.shape) for returned, _ in ran}) > 1:
        raise ConfigError(
            f"transform '{classpath}' returns {sorted(list(shape) for shape in shapes)} for the stored dtypes it takes"
            f" ({', '.join(took)}), and only the run knows which a case holds.",
            _or_konfai("Return one shape whatever the dtype, or cast the volume before the class", _RUN),
        )
    return ran


def _probe_after(
    rank: int,
    start: Callable[[], int],
    before: Callable[[], list[tuple[dict[str, Any], str | None]]] = list,
    members: int | None = 1,
) -> Probe:
    """The ``Probe`` of a chain at ``rank`` that ``start`` gives the channels of, a stack of ``members`` (``None``: one
    a channel of what a fold of them is handed), past what
    ``before`` lists, each step with the dtype konfai hands it (:func:`_handed`), then the chain's steps, the first
    handed the dtype the probe is asked with (``None``: the stored one): a class of the app's own among them is run
    again in its own."""

    def probe(steps: list[dict[str, Any]], dtype: str | None) -> tuple[int, ...]:
        held, stacked = start(), members
        for step, handed in [*before(), *_handed(steps, dtype)]:
            held = _channels_after(step, held, rank, handed, stacked)
            # A fold of the members leaves no stack: a later one counts each channel a member.
            stacked = None if step.get("op") in _MEMBER_FOLD_OPS else stacked
        return (held, *_probe_extents(rank))

    return probe


def _handed(
    steps: list[dict[str, Any]], dtype: str | None, restored: Collection[str] = (), stored: str | None = None
) -> list[tuple[dict[str, Any], str | None]]:
    """Each of ``steps`` with the dtype konfai hands it, the first one handed ``dtype`` (:func:`_dtype_after`)."""
    return [(step, _dtype_after(steps[:at], dtype, restored, stored)) for at, step in enumerate(steps)]


def _extension_step(
    name: str,
    params: Any,
    probe: tuple[int, ...] = _VOLUME_PROBE,
    groups: bool = False,
    on_grid: bool = False,
    handed: str | None = None,
) -> dict[str, Any]:
    """An app's own transform as the step its extension of KonfAI Edge runs, under the classpath the config names
    it by and with the keys konfai binds it with. A ``POINTWISE`` class is handed a volume voxel by voxel; a
    ``HALO`` one a block with the ``halo`` it declares, whose grid and channels it keeps; any other (``WHOLE_VOLUME``,
    ``REGRID``, ...) the case (``whole``), which may leave another grid and be undone, or other channels and not be.
    The class is run on ``probe``, the channels and rank its place in the chain hands it, in the dtype ``handed`` (the
    stored one, the first it takes where only the run knows it). With ``groups`` (an input group's chain, or the final
    chain), a whole class may read groups of the case beside its volume, which the step names."""
    import numpy as np

    from konfai.data.transform import LocalityKind, TransformInverse

    classpath = base_name(name)
    kwargs = {key: clean(value) for key, value in _mapping(params).items()}
    rank = len(probe) - 1
    stage = _own_stage(classpath, kwargs, rank)

    # Asked with a grid: a halo in millimetres needs the spacing. The runtime asks the extension again for each
    # case's grid (its `halo`), the halo written here standing where the extension says none.
    locality = stage.patch_locality(_probe_attribute(rank))
    reads: dict[str, Any] = {}
    if locality.kind is LocalityKind.HALO and locality.halo:
        reads = {"halo": max(locality.halo)}
    elif locality.kind is not LocalityKind.POINTWISE:
        # Any other locality (a grid it moves, a statistic, the whole volume) is served the whole volume.
        reads = {"whole": True}
    if reads:
        try:
            ran = _probed_in(classpath, kwargs, probe, handed)
        except ConfigError:
            raise
        except Exception as error:
            raise ConfigError(
                f"transform '{name}' takes no volume of {list(probe)} ({error}), so what it returns cannot be read.",
                _or_konfai("Take the channels its place in the chain hands it", _RUN),
            ) from error
        undone = isinstance(stage, TransformInverse) and stage.apply_inverse

        # A HALO class keeps the grid: the extents, and the geometry it could record without changing them.
        def moves(returned: Any, attribute: Any, placed: Any) -> bool:
            return tuple(returned.shape[1:]) != probe[1:] or any(
                not np.array_equal(attribute.get_np_array(key), placed.get_np_array(key))
                for key in ("Origin", "Spacing", "Direction")
            )

        returned = ran[0][0]
        regridded = any(moves(*run, _probe_attribute(rank)) for run in ran)
        if on_grid and not regridded:
            # A grid of unit spacing hides a move by what the spacing is: the group's grid is asked of another one.
            placed = _probe_attribute(rank, placed=True)
            regridded = any(moves(*run, placed) for run in _probed_in(classpath, kwargs, probe, handed, placed=True))
        if on_grid and regridded:
            raise ConfigError(
                f"transform '{name}' returns {list(returned.shape)} for {list(probe)}, which moves its group off the"
                " grid the model's first input lands on, and konfai patches every group of a case on one grid.",
                _or_konfai("Drop the stage, put the same one on the first input group", _PREDICT),
            )
        moved = regridded or returned.shape[0] != probe[0] or undone
        if ("halo" in reads and moved) or (returned.shape[0] != probe[0] and undone):
            raise ConfigError(
                f"transform '{name}' returns {list(returned.shape)} for {list(probe)}: an app's extension runs a"
                " HALO class that keeps the grid and the channels and is not undone, and undoes a WHOLE_VOLUME one"
                " that keeps the channels.",
                _or_konfai(
                    "Declare WHOLE_VOLUME for a class that moves the grid, and undo none that folds channels", _RUN
                ),
            )
    voxels = probe if reads else (probe[0], *[1] * (len(probe) - 1))
    read: list[str] = []

    def on_a_case(volume: Any) -> Any:
        """The class on ``volume``, a case of its own (a fresh instance), the groups it reads recorded."""
        fresh = _own_stage(classpath, kwargs, rank)
        try:
            return _probed(fresh, volume, _probe_attribute(rank))
        finally:
            read.extend(group for group in fresh.datasets[0].read if group not in read)

    dtype = _own_dtype(classpath, on_a_case, voxels, handed)
    step = _admitted({"op": "extension", "class": classpath, "params": kwargs, **reads, **dtype})
    if read:
        if not groups or "whole" not in reads:
            raise ConfigError(
                f"transform '{name}' reads the case's groups {read}, which KonfAI Edge hands a WHOLE_VOLUME class of"
                " the app's in an input group's chain or at the end of the final_transforms.",
                _or_konfai("Read the groups in a WHOLE_VOLUME class of one of those chains", _RUN),
            )
        step["groups"] = read
    _publish(classpath, kwargs, step, declared_defaults(type(stage)))
    return step


def _reduce_step(reduce: str) -> dict[str, Any]:
    """The program step folding the copies by ``reduce``: an op of the runtime's, or the app's own reduction as its
    extension of KonfAI Edge runs it, voxel by voxel."""
    from konfai.utils.utils import get_module

    if not own_class(reduce):
        return {"op": reduce}
    module, name = get_module(reduce, "konfai.data.reduction")
    fold = getattr(module, name)()
    if not fold.voxel_local:
        raise ConfigError(
            f"The copies fold by '{reduce}', which reads past the voxel it writes, and an app's extension is"
            " handed the copies voxel by voxel.",
            _or_konfai("Declare voxel_local where each voxel is folded from the same voxel of each copy", _PREDICT),
        )
    # Two copies of one voxel, each under the leading axis a reduction is handed them with.
    dtype = _own_dtype(reduce, lambda voxel: fold([voxel[None], voxel[None]]))
    return {"op": "extension_reduce", "class": reduce, **dtype}


def bound_chain(chain: Any) -> dict[str, Any]:
    """A chain as the core binds it: a mapping keyed by class name, the list spelling under its occurrence
    keys (``Clip``, ``Clip#2``), ``{}`` for a chain that prepares nothing."""
    from konfai.utils.config import _occurrence_mapping

    return _occurrence_mapping(chain, "chain") if isinstance(chain, list) else _mapping(chain)


def chain_items(chain: Any) -> list[tuple[str, dict[str, Any]]]:
    """A ``transforms:`` block as ordered ``(stage name, params)``, in either spelling."""
    return [(name, _mapping(params)) for name, params in bound_chain(chain).items()]


def _write_target(name: str, params: dict[str, Any], group_dest: str) -> dict[str, Any]:
    """The destination a ``Write`` or a ``Save`` names, split into what the runtime needs to open it."""
    dataset = clean(params.get("dataset"))
    if dataset is None:
        raise TransformError(
            f"The chain writing '{group_dest}' has a '{name}' that names no dataset.",
            "Spell it Write: {dataset: <path>[:format]}.",
        )
    if clean(params.get("scale_factors")):
        raise TransformError(
            f"'{name}' in the chain writing '{group_dest}' asks for a pyramid (scale_factors), and the portable"
            " runtime writes the full resolution only.",
            _or_konfai("Drop scale_factors", _PREPARE),
        )
    from konfai.utils.utils import split_path_spec

    # Split as konfai's own Save splits it, so a drive letter or a URI keeps its colon.
    root, _flag, fmt = split_path_spec(str(dataset), default_format="mha")
    return _destination(root, fmt, clean(params.get("group")) or group_dest)


def _opened_as(root: str, file_format: str) -> str:
    """The format konfai opens the dataset ``root`` in: a directory whose first case holds a DICOM series or an
    OME-Zarr store is read and written as one, whatever token names it."""
    from konfai.utils.dataset import Dataset

    return Dataset(root, file_format).file_format


def _destination(root: str, file_format: str, group: str) -> dict[str, Any]:
    """A write target as the runtime opens it and asks whether a case is already written there."""
    file_format = _opened_as(root, file_format)
    return {
        "root": root,
        "format": file_format,
        "group": group,
        "entry_suffixes": _entry_suffixes(file_format),
    } | _store_of(root, file_format)


def _entry_suffixes(file_format: str) -> list[str]:
    """Every suffix konfai counts ``<group>`` under when it asks whether a case is written (``""``: the bare
    name). A store's entries are datasets inside it, named by no suffix."""
    from konfai.utils.dataset import Dataset
    from konfai.utils.dataset.backend import backend_for
    from konfai.utils.utils import STORE_FORMS, SUPPORTED_EXTENSIONS

    backend = backend_for(file_format)
    if backend.single_store:
        return []
    if backend is Dataset.OmeZarrFile:  # every store spelling, then the bare directory
        return [*STORE_FORMS, ""]
    if backend is Dataset.ItkTransformFile:
        return [".h5", ".tfm"]
    if backend is Dataset.DicomFile:  # the series directory
        return [""]
    return [f".{extension}" for extension in SUPPORTED_EXTENSIONS]


def _store_of(root: str, file_format: str) -> dict[str, str]:
    """The ``store`` a program names for a format that keeps every case in one file (``h5``), whose
    entries the runtime addresses inside it; nothing for a format with a file per case."""
    from konfai.utils.dataset import Dataset
    from konfai.utils.dataset.backend import backend_for

    return {"store": Dataset(root, file_format).store_root} if backend_for(file_format).single_store else {}


def _literal_group(group: str, error: type[KonfAIError]) -> str:
    """``group``, refused when konfai would resolve it by listing the dataset (a ``*`` component):
    the runtime reads the one entry the program names and never lists a dataset."""
    if "*" in group.split("/"):
        raise error(
            f"Group '{group}' holds a '*', which konfai resolves by listing the dataset, and the portable"
            " runtime reads only the entry a program names.",
            _or_konfai("Name the group in full"),
        )
    return group


def _warn(message: str) -> None:
    warnings.warn(message, KonfAIWarning, stacklevel=4)


def _stages_named(node: Any, stage: str, path: tuple[str, ...] = ()) -> Iterator[tuple[str, dict[str, Any]]]:
    """Every chain entry naming ``stage`` anywhere under ``node``, with the dotted path it sits at."""
    if isinstance(node, dict):
        for key, value in node.items():
            if base_name(str(key)) == stage:
                yield ".".join((*path, str(key))), _mapping(value)
            else:
                yield from _stages_named(value, stage, (*path, str(key)))
    elif isinstance(node, list):
        for item in node:
            yield from _stages_named(item, stage, path)


#: Keys of a prediction that change how konfai runs and not what it writes: the program has no counterpart,
#: and the run's values do not depend on them. Each names the class whose constructor states its default.
_NO_EFFECT_KEYS = {
    ("konfai.predictor.workflow", "Predictor", ""): (
        "channels_last",
        "cudnn_benchmark",
        "torch_compile",
        "gpu_checkpoints",
        "data_log",
        "checkpoint_cache_gib",
    ),
    ("konfai.data.data_manager.sources", "DataPrediction", "Dataset"): (
        "num_workers",
        "pin_memory",
        "prefetch_factor",
        "persistent_workers",
    ),
}


def warn_unportable_keys(config: dict[str, Any], root: str) -> None:
    """Warn, key by key, about what the config asks of konfai that the program does not carry, where the
    difference is known and the author may want it: a chain the two engines would read differently is refused."""
    import inspect
    from importlib import import_module

    section = config.get(root) or {}
    for path, params in _stages_named(section, "Resample"):
        if clean(params.get("precision")) == "fast":
            _warn(
                f"{root}.{path}.precision: fast computes the sampling coordinates in float32 where the portable"
                " runtime computes them in float64, so a voxel at a rounding boundary can read its neighbour."
            )
    for path, params in _stages_named(section, "Reduce"):
        if clean(params.get("provenance", True)) is not False:
            _warn(
                f"{root}.{path}.provenance: konfai records the operator and the cases folded in the output's header,"
                " and the portable runtime writes the geometry alone."
            )
    for output, spec in (section.get("outputs_dataset") or {}).items():
        attributes = clean(((spec or {}).get("OutputDataset") or {}).get("attributes"))
        if attributes:
            _warn(
                f"{root}.outputs_dataset.{output}.OutputDataset.attributes: konfai writes {attributes} into the"
                " output's header, and the portable runtime writes the geometry alone."
            )
    changed = []
    for (module, cls, sub), keys in _NO_EFFECT_KEYS.items():
        node = section.get(sub) if sub else section
        if not isinstance(node, dict) or not any(key in node for key in keys):
            continue
        defaults = inspect.signature(getattr(import_module(module), cls).__init__).parameters
        prefix = f"{root}.{sub}." if sub else f"{root}."
        changed += [prefix + key for key in keys if key in node and clean(node[key]) != defaults[key].default]
    if changed:
        _warn(
            f"{', '.join(changed)}: these keys change how konfai runs and nothing it writes; the program has no"
            " counterpart for them."
        )


@contextmanager
def _built(config_file: str | Path, build: Callable[[Path], Any]) -> Iterator[tuple[Any, dict[str, Any]]]:
    """The workflow ``build`` makes of ``config_file``, inside the environment its builders need, so KonfAI's own
    refusals run first, and the file as the build left it: every default the build bound is written in it. A
    TRANSFORM binds its stages as it builds; a PREDICTION binds them only when its dataset is prepared, so the
    stages of a prediction's file hold the parameters their author spelled and each op supplies the rest. The
    caller's file is never written (:func:`config_environment`)."""
    config_file = Path(config_file).resolve()
    with config_environment(config_file) as working:
        workflow = build(working)
        yield workflow, YAML(typ="safe").load(working.read_text())


@contextmanager
def _sources_staged_at_run_time() -> Iterator[None]:
    """A ``Crop`` measuring its box on a group no dataset of the build holds plans no box: that group is a needed
    app's output (app.json ``needs``), staged beside the case at run time, where the runtime measures the box."""
    from konfai.data.transform import Crop

    previous, Crop.plan_without_source = Crop.plan_without_source, True
    try:
        yield
    finally:
        Crop.plan_without_source = previous


def _planned(items: list[tuple[str, Any]], rank: int | None) -> Iterator[tuple[str, Any]]:
    """The entries of a group's chain (:func:`chain_items`); then, once the caller has compiled each, the chain planned
    as konfai plans it on a case of ``rank`` (``None``: not planned), after its build refused what it refuses. Each
    stage of konfai's own is built from the keys it takes and bound with the stages before it, as a group binds its
    chain (``GroupTransform.prepare``), and the probe's shape is folded through their ``transform_shape``. A stage
    that refuses there but plans alone on the same input refuses because of the stages before it, a rule konfai makes
    on the chain's order (a second Crop): refused at compile, by konfai's own refusal. What the case alone decides
    (its data, its rank, a Crop's source group) is the run's to say; a stage konfai cannot build is refused by its op
    (:func:`_built_as_konfai`) or by name."""
    from konfai.utils.dataset import Attribute

    yield from items
    if rank is None:
        return
    stages: list[Any] = []
    for name, params in items:
        cls = _stage_class(name)
        if cls is None or not cls.__module__.startswith("konfai."):
            continue  # an app's own class is its extension's to plan
        taken = inspect.signature(cls).parameters
        try:
            stage = cls(**{key: clean(value) for key, value in _mapping(params).items() if key in taken})
        except Exception:  # nosec B112 - refused by its op or by name, where the compiler reaches it
            continue
        stage.preceding = list(stages)
        stages.append(stage)
    shape, attribute = list(_probe_extents(rank)), _probe_attribute(rank)
    for stage in stages:
        bound, stage.preceding = stage.preceding, []
        try:
            stage.transform_shape("probe", "probe", list(shape), Attribute(attribute))
        except Exception:  # nosec B112 - the case decides (its data, its rank): no rule of the chain's
            continue
        finally:
            stage.preceding = bound
        shape = stage.transform_shape("probe", "probe", shape, attribute)


@contextmanager
def config_environment(config_file: Path, *, root: str | None = None, state: str | None = None) -> Iterator[Path]:
    """Read a KonfAI config with the environment its builders need, the config's directory on ``sys.path`` so
    a classpath beside it resolves, and restore every ``KONFAI_*`` variable afterwards. Reading rewrites a config,
    so the block is handed a private copy beside the file (a relative model YAML resolves against that directory),
    removed afterwards: the caller's file is never written. The copy is a name this call creates, so a file
    already beside the config and a copy an overlapping call holds are left alone. A missing config is left to the
    builders, which refuse it; a private copy that cannot be made is refused here. ``root`` and ``state`` serve a
    caller that builds no workflow."""
    import os
    import shutil
    import sys
    import tempfile

    previous = {key: value for key, value in os.environ.items() if key.startswith("KONFAI_")}
    private: Path | None = None
    if config_file.exists():
        try:
            descriptor, name = tempfile.mkstemp(
                suffix=config_file.suffix, prefix=f".{config_file.stem}.", dir=config_file.parent
            )
            os.close(descriptor)
            private = Path(name)
            shutil.copyfile(config_file, private)
        except OSError as error:
            if private is not None:
                private.unlink(missing_ok=True)
            raise ConfigError(
                f"Cannot make a private copy of '{config_file}' to compile from ({error}).",
                "Make the config's folder writable: the caller's file is never compiled in place.",
            ) from error
    working = private or config_file
    os.environ["KONFAI_config_file"] = str(working)
    os.environ["KONFAI_CONFIG_MODE"] = "Done"
    if root is not None:
        os.environ["KONFAI_ROOT"] = root
    if state is not None:
        os.environ["KONFAI_STATE"] = state
    sys.path.insert(0, str(config_file.parent))
    try:
        yield working
    finally:
        sys.path.remove(str(config_file.parent))
        for key in [key for key in os.environ if key.startswith("KONFAI_")]:
            if key not in previous:
                del os.environ[key]
        os.environ.update(previous)
        if private is not None:
            private.unlink(missing_ok=True)


def compile_chain(
    chain: Any, group_dest: str, datasets: list[str] | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A chain as portable steps plus its write target, the terminal ``Write``. A ``Save`` before it is a
    ``save`` step naming its own destination: konfai writes what reaches it, and a later run reads the last
    write already there in place of the stages before it. ``datasets`` are the run's ``dataset_filenames``,
    where a ``Resample`` naming no ``reference_dataset`` looks its reference image up."""
    items = chain_items(chain)
    if not items:
        raise TransformError(f"The chain writing '{group_dest}' is empty.", "A chain ends with a Write.")
    head, (last_name, last_params) = items[:-1], items[-1]
    if base_name(last_name) not in ("Write", "Save"):
        raise TransformError(
            f"The chain writing '{group_dest}' does not end with a Write, so it has no destination.",
            "End every chain with Write: {dataset: <path>[:format]}.",
        )
    steps: list[dict[str, Any]] = []
    moved = None  # the first stage that may move the grid or the values
    measured = None  # the first stage whose grid the case's values settle
    for name, params in _planned(head, 3):
        stage = base_name(name)
        if is_save(name):
            steps.append({"op": "save", "destination": _write_target(name, params, group_dest)})
            continue
        if _class_name(stage) == "Expand":
            # Where the copies start: `_compile_expand` splits the steps here.
            steps.append({"op": "expand"})
            continue
        if records_only(name):
            continue
        refuse_a_stage_konfai_does_not_carry(name, TransformError)
        if stage not in _CHAIN_OPS:
            raise TransformError(
                f"Transform '{name}' has no portable runtime op, so this chain cannot run outside Python.",
                f"Portable stages are: {', '.join(sorted(_CHAIN_OPS))}.",
            )
        refuse_a_late_crop(name, moved, TransformError, params=params)
        refuse_a_prompt_after_a_measured_crop(name, measured, TransformError, params)
        step = _chain_step(stage, params, datasets)
        moved = moved or (name if moves_the_volume(step) else None)
        measured = measured or (name if settles_its_grid(step) else None)
        steps.append(step)
    resolve_interpolation(steps, None)
    return steps, _write_target(last_name, last_params, group_dest)


def _compile_group(
    chain: Any, stages: list[Any], group_dest: str, datasets: list[str], cases: list[str]
) -> dict[str, Any]:
    """One ``groups_dest`` chain as the runtime runs it: its steps and its Write and, when it carries a
    ``Reduce``, the fold between the steps each case runs and the steps run once on the result. ``stages``
    are the chain as konfai bound it, which say where the ``Reduce`` sits and which operator it resolved."""
    from konfai.data import reduction
    from konfai.data.case_reduction import check_post_stages, split_chain
    from konfai.utils.dataset import Dataset
    from konfai.utils.dataset.backend import backend_for

    _pre, reduce, post = split_chain(stages)
    if reduce is None:
        return _compile_expand(chain, stages, group_dest, datasets, cases)
    items = chain_items(chain)
    if any(is_save(name) for name, _ in items[:-1]):
        raise TransformError(
            f"The chain reducing into '{reduce.output}' holds a Save, and the portable runtime writes no member"
            " of a reduction.",
            _or_konfai("Drop the Save", _PREPARE),
        )
    # konfai checks the stages after a Reduce only when it plans the run.
    check_post_stages(post[:-1], reduce.output)
    if type(reduce.operator) not in (reduction.Mean, reduction.Std, reduction.Median, reduction.Vote, reduction.Concat):
        raise TransformError(
            f"The chain reducing into '{reduce.output}' folds by '{reduce.operator_classpath}', and the portable"
            " runtime folds by Mean, Std, Median, Vote or Concat.",
            _or_konfai("Use one of those operators", _PREPARE),
        )
    at = next(index for index, (name, _) in enumerate(items) if _class_name(base_name(name)) == "Reduce")

    def listed(part: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        return [{name: params} for name, params in part]

    steps, write = compile_chain(listed(items[:at] + items[-1:]), group_dest, datasets)
    post_steps, _ = compile_chain(listed(items[at + 1 :]), group_dest, datasets)
    # konfai folds a reduction one region at a time, into a store or an uncompressed MetaImage or NIfTI.
    token = write["format"]
    backend = backend_for(token)
    if not (backend.single_store or backend is Dataset.OmeZarrFile or token in ("mha", "nii")):
        raise TransformError(
            f"The chain reducing into '{reduce.output}' writes '{write['format']}', which konfai cannot write"
            " region by region, and konfai folds a reduction one region at a time.",
            "Write the reduction to mha, nii, omezarr or h5.",
        )
    fold = {
        "operator": type(reduce.operator).__name__.lower(),
        "output": reduce.output,
        "grid": reduce.grid,
        "grid_tolerance": reduce.grid_tolerance,
        "post": post_steps,
    }
    return {"steps": steps, "reduce": fold, "write": write}


def _compile_expand(
    chain: Any, stages: list[Any], group_dest: str, datasets: list[str], cases: list[str]
) -> dict[str, Any]:
    """A chain with no ``Reduce``: its steps and its Write, split at an ``Expand`` marker into the steps each
    case runs and ``expand``, what each copy runs, the copies' entry names and the seed they draw from. One
    pass compiles both sides, so the dtype and the stage that moved the values carry across the marker."""
    from konfai.data.augmentation import Brightness, DataAugmentation
    from konfai.data.transform import split_expand

    _pre, expand, _post = split_expand(stages)
    named = []
    # The stages as bound say which entries are draws: past the marker, a name both packages define is the draw.
    for (name, params), stage in zip(chain_items(chain), stages, strict=True):
        if isinstance(stage, DataAugmentation):
            if type(stage) is not Brightness:
                raise TransformError(
                    f"'{name}' draws a {type(stage).__name__} for each copy, and the portable runtime draws"
                    " Brightness only.",
                    _or_konfai("Drop the draw", _PREPARE),
                )
            name = "Brightness"
        named.append({name: params})
    steps, write = compile_chain(named, group_dest, datasets)
    if expand is None:
        return {"steps": steps, "write": write}
    at = next(index for index, step in enumerate(steps) if step["op"] == "expand")
    entries = {case: [expand.entry(case, a) for a in range(1, expand.nb + 1)] for case in cases}
    return {
        "steps": steps[:at],
        "expand": {"seed": expand.draw_seed, "entries": entries, "post": steps[at + 1 :]},
        "write": write,
    }


def _budget_bytes(budget: Any) -> int | None:
    """A ``memory_budget`` in bytes, read by konfai's own grammar (a bare number is GiB, ``"24GB"`` decimal,
    ``"32GiB"`` binary), or ``None`` when the config leaves it to the machine."""
    from konfai.utils.budget import parse_memory_budget_bytes

    budget = clean(budget)
    if budget is None or str(budget).strip().lower() == "auto":
        return None
    return parse_memory_budget_bytes(budget)


def source_of(spec: str) -> dict[str, str]:
    """A ``path[:flag]:format`` dataset spec as the root and format the runtime opens, split by konfai's own
    grammar: a flag such as ``a`` sits between the path and the format."""
    from konfai.utils.utils import DATASET_FLAGS, SUPPORTED_FORMATS, split_path_spec

    root, _flag, file_format = split_path_spec(
        str(spec), default_format="mha", allowed_flags=DATASET_FLAGS, supported_formats=SUPPORTED_FORMATS
    )
    base, _, level = file_format.partition("@")
    if level not in ("", "0"):
        raise TransformError(
            f"Dataset '{spec}' reads resolution level {level}, and the portable runtime reads the full resolution only.",
            _or_konfai(f"Name the store without a level ({root}:{base})", _PREPARE),
        )
    base = _opened_as(root, base)
    return {"root": root, "format": base} | _store_of(root, base)


def compile_transform(
    transform_file: str | Path = Path("./Transform.yml"),
    transforms_dir: str | Path = Path("./Transforms"),
    output: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a ``Transform.yml`` into the program the portable runtime executes, written to ``output`` when
    given. The workflow binds every stage as it builds, so each op carries the parameters the run would use."""
    from konfai.transformer import Transformer, build_transform

    with _built(
        transform_file, lambda file: build_transform(transform_file=file, transforms_dir=Path(transforms_dir))
    ) as (built, resolved):
        workflow = cast(Transformer, built)
    warn_unportable_keys(resolved, "Transformer")
    dataset = workflow.dataset
    section = (resolved.get("Transformer") or {}).get("Dataset") or {}
    roots = [str(entry) for entry in section.get("dataset_filenames") or []]

    chains = []
    for group_src, group in (section.get("groups_src") or {}).items():
        _literal_group(group_src, TransformError)
        for group_dest, spec in ((group or {}).get("groups_dest") or {}).items():
            stages = dataset.groups_src[group_src][group_dest].transforms
            chain = _compile_group((spec or {}).get("transforms"), stages, group_dest, roots, list(dataset.case_names))
            chains.append({"group_src": group_src, "group_dest": group_dest, **chain})

    program = {
        "konfai_edge_transform": TRANSFORM_PROGRAM_VERSION,
        "name": workflow.name,
        # What the run may hold per case, and what it does when a chain cannot stream: the portable
        # runtime plans against the same two numbers konfai plans against.
        "memory_budget": _budget_bytes(section.get("memory_budget")),
        "on_fallback": str((resolved.get("Transformer") or {}).get("on_fallback", "warn")),
        "sources": [source_of(root) for root in roots],
        "cases": list(dataset.case_names),
        "chains": chains,
    }
    if output is not None:
        from konfai.utils.utils import owned_destination

        owned_destination(Path(output)).write_text(json.dumps(program, indent=2))
    return program


# The PREDICTION half: what a prediction config's transforms, patch and outputs compile to. Read by
# `compile_prediction` below and by the konfai-apps bundle export, so the two cannot drift.


def inference_patch(config: dict[str, Any], root: str) -> dict[str, Any]:
    """The ``Dataset.Patch`` section, the sliding window the run tiles a case with; ``{}`` when the config
    states none. The model's own ``ModelPatch`` is another key, which the export refuses."""
    return _mapping((config.get(root) or {}).get("Dataset", {}).get("Patch"))


def _overlap_spec(patch: dict[str, Any], patch_size: list[int]) -> Any:
    """The ``Patch.overlap`` on the exported axes, retaining its 2.5-D axes; ``None`` when the config states none."""
    raw = clean(patch.get("overlap"))
    if isinstance(raw, bool) or (isinstance(raw, int) and raw < 0):
        return None
    if isinstance(raw, list) and len(raw) != len(patch_size):
        declared = [int(size) for size in patch.get("patch_size", [])]
        if len(raw) == len(declared):
            raw = [value for value, size in zip(raw, declared, strict=True) if size > 1]
    return raw


def derive_overlap(patch: dict[str, Any], patch_size: list[int]) -> list[int] | None:
    """Resolve KonfAI's overlap forms on the exported patch, retaining its 2.5-D axes."""
    from konfai.data.patching.blend import blend_overlap

    raw = _overlap_spec(patch, patch_size)
    return None if raw is None else blend_overlap(raw, patch_size)


def derive_stride(patch: dict[str, Any], patch_size: list[int]) -> list[float]:
    """The unrounded step between windows on each exported axis, which placements ``end`` and ``spread`` walk
    (``get_patch_slices_from_shape``): a fraction's ``patch * (1 - fraction)``, which the integer overlap rounds."""
    from konfai.utils.utils import resolve_overlap

    return resolve_overlap(_overlap_spec(patch, patch_size), patch_size, [size + 1 for size in patch_size], step=True)


def _file_stem(name: str) -> str:
    """A named module output as a file name: its path separators are not a file system's."""
    return re.sub(r"\W+", "_", name).strip("_")


def output_spec(config: dict[str, Any], root: str, output: str | None = None) -> dict[str, Any]:
    """The ``OutputDataset`` section of the output ``output`` names, or of the first declared when ``None``:
    the chains, the reduction and the blend that output runs. ``{}`` when the config declares none."""
    outputs = config.get(root, {}).get("outputs_dataset")
    if not isinstance(outputs, dict):
        return {}
    if output is not None:
        # A head is one module path; the config writes its separators as ':' and the predictor reads them as '.'.
        named = {_file_stem(key): key for key in outputs}
        if (wanted := named.get(_file_stem(output))) is None:
            raise ConfigError(
                f"the config declares no output '{output}' (it declares {', '.join(outputs) or 'none'}).",
            )
        outputs = {wanted: outputs[wanted]}
    first = next(iter(outputs.values()), None)
    return _mapping((first or {}).get("OutputDataset"))


def derive_blend(config: dict[str, Any], root: str, output: str | None = None) -> str | None:
    """The output's ``patch_combine`` window (Gaussian/Cosinus/Mean) -> the manifest ``blend``; ``None`` when
    the config states none, which leaves the window to the export."""
    spec = output_spec(config, root, output)
    return str(clean(spec["patch_combine"]) or "Overwrite") if "patch_combine" in spec else None


def app_fold(config: dict[str, Any], root: str, output: str | None = None) -> Any | None:
    """The app's own ``Fold`` the output's ``patch_combine`` names by classpath, built with the keys konfai binds
    it by; ``None`` for a blend of konfai's, or a class that is no ``Fold``."""
    from konfai.data.patching import Fold
    from konfai.utils.utils import get_module

    spec = output_spec(config, root, output)
    name = clean(spec.get("patch_combine"))
    if not isinstance(name, str) or ":" not in name:
        return None
    try:
        module, class_name = get_module(name, "konfai.data.patching")
        cls = getattr(module, class_name)
    except Exception:
        return None
    if not (isinstance(cls, type) and issubclass(cls, Fold)):
        return None
    bound = inspect.signature(cls.__init__).parameters
    return cls(**{key: clean(value) for key, value in spec.items() if key in bound})


#: The manifest ``blend`` values the runtime runs.
RUNTIME_BLENDS = ("Cosinus", "Mean", "Gaussian", "GaussianFloat16", "Overwrite", "Trim")


def check_blend(overlap: list[int] | None, blend: str | None) -> str | None:
    """The blend the output's windows are assembled by, as ``OutputDataset.set_patch_config`` sets it: where the
    config states no ``overlap`` (the case spreads one), none, each window written over the ones before
    (``Overwrite``); otherwise ``blend``, or ``Trim`` where an overlap has no ``patch_combine`` to own it (each voxel
    from the patch holding it most centrally), where the runtime would blend a manifest naming none by ``Cosinus``.
    A ``patch_combine`` the runtime has no blend for is refused."""
    if blend is not None and blend not in RUNTIME_BLENDS:
        raise ConfigError(
            f"the output's patch_combine '{blend}' is no blend the portable runtime runs.",
            _or_konfai(f"Use one of {', '.join(RUNTIME_BLENDS)}", _PREDICT),
        )
    if overlap is None:
        return "Overwrite"
    if overlap and any(int(o) > 0 for o in overlap) and blend in (None, "Overwrite"):
        return "Trim"
    return blend


def derive_placement(patch: dict[str, Any]) -> Placement:
    """The ``placement`` of a ``Dataset.Patch`` section (``pad`` when unstated), refused when konfai knows no such
    placement: the runtime would place the windows otherwise."""
    from konfai.utils.utils import Placement

    placement = clean(patch.get("placement")) or "pad"
    if placement not in get_args(Placement):
        raise ConfigError(f"Patch.placement '{placement}' is none of {', '.join(get_args(Placement))}.")
    return cast(Placement, placement)


def derive_onnx_params(config: dict[str, Any], root: str) -> tuple[list[int] | None, int | None, int, float | str]:
    """Best-effort ``(patch_size, in_channels, extend_slice, pad_value)`` from a prediction config, ``None`` for
    what it does not state. ``patch_size`` drops a singleton slice dim (2.5D); ``in_channels`` reads the
    model's ``nb_channel``, else its ``in_channels``, else its first ``channels``. ``pad_value`` left null pads with
    the minimum of the window konfai reads (`Patch._pad_constant`)."""
    patch_size: list[int] | None = None
    extend_slice = 0
    pad_value: float | str = "min"
    patch = inference_patch(config, root)
    if patch:
        raw = patch.get("patch_size")
        if isinstance(raw, list):
            dims = [int(d) for d in raw]
            if all(d <= 0 for d in dims):
                # Every axis free: the whole case is one window, which the graph takes at any shape.
                return [0] * len(dims), _in_channels(config, root), 0, _pad_value(patch)
            if any(d <= 0 for d in dims):
                raise ConfigError(
                    f"patch_size {dims} frees some axes and fixes others; the export fixes every axis, or frees"
                    " them all (one window per case).",
                    "Set every axis of patch_size, or every axis to 0.",
                )
            patch_size = [d for d in dims if d > 1] or dims
        raw_extend = patch.get("extend_slice", 0)
        if isinstance(raw_extend, int):
            extend_slice = raw_extend
        elif isinstance(raw_extend, str) and raw_extend.lstrip("-").isdigit():
            extend_slice = int(raw_extend)
        pad_value = _pad_value(patch)
    return patch_size, _in_channels(config, root), extend_slice, pad_value


def _pad_value(patch: dict[str, Any]) -> float | str:
    """What pads a patch past the volume: the number or ``edge`` the config pins, else ``min``."""
    raw_pad = clean(patch.get("pad_value"))
    if isinstance(raw_pad, (int, float)) and not isinstance(raw_pad, bool):
        return float(raw_pad)
    return "edge" if raw_pad == "edge" else "min"


def _in_channels(config: dict[str, Any], root: str) -> int | None:
    """The model's ``nb_channel``, else its ``in_channels``, else its first ``channels``; ``None`` when unstated."""
    for model in map(_mapping, _mapping(_mapping(config.get(root)).get("Model")).values()):
        channels = model.get("channels")
        first = channels[0] if isinstance(channels, list) and channels else None
        in_channels = next(
            (n for n in (model.get("nb_channel"), model.get("in_channels"), first) if isinstance(n, int)), None
        )
        if in_channels is not None:
            return in_channels
    return None


# Transforms compiled into PROGRAM steps (cross-buffer, or a buffer produced by a nested model), never
# per-buffer manifest pipeline ops. `compile_pipeline` leaves one to its caller only where the caller
# builds that step, and refuses it anywhere else: the program would run without it.
PROGRAM_TRANSFORMS = {"Mask", "KonfAIInference", "Dilate", "InferenceStack", "MergeLabels"}

#: A stacked group's leading axis read as the members to spread, which a workflow folds with a Reduce instead.
_SPREAD = (
    "the stage reads the leading axis of a stacked group as the members to spread, which a TRANSFORM or"
    " a PREDICTION folds with a Reduce or a reduction instead",
    _or_konfai("Fold the members with Reduce: Std"),
)

#: Stages whose portable form would not be konfai's, and what konfai does with them instead. Measured on
#: konfai 1.9: a Squeeze writes the entry back on the grid it kept, extent-1 axis included, and a Flatten
#: reaches the writer as one long axis, which ITK refuses ("The maximum supported Image dimension is 5").
REFUSED = {
    "Squeeze": (
        "konfai keeps the grid of the axis it drops and writes the entry back on it, so the stage changes"
        " nothing a run writes, where the portable runtime would write the volume it left",
        _or_konfai("Drop the Squeeze", _PREPARE),
    ),
    "Flatten": (
        "konfai hands the writer one long axis, which ITK refuses past five dimensions, so no run writes"
        " what this stage leaves",
        _or_konfai("Drop the Flatten", _PREPARE),
    ),
    "Variance": _SPREAD,
    "StandardDeviation": _SPREAD,
    "SegmentationDisagreement": (
        "the stage reads the leading axis of a stacked group as the members to disagree over, which a"
        " TRANSFORM or a PREDICTION folds with a Reduce or a reduction instead",
        "Run this config with konfai itself.",
    ),
    "Sum": (
        "konfai reads the axis it sums as the models' channel counts when the case carries them, and as a"
        " plain axis otherwise, so the same chain sums two different things",
        _or_konfai("Spell the label merge as MergeLabels"),
    ),
    "Foreign": (
        "the stage runs a callable from another framework, which only Python runs",
        _or_konfai("Replace it with the konfai stage that does the same"),
    ),
}


def refuse_a_stage_konfai_does_not_carry(name: str, error: type[KonfAIError]) -> None:
    """Refuse a stage whose portable form would not be konfai's, by name and with konfai's own behaviour."""
    if (refusal := REFUSED.get(base_name(name))) is not None:
        raise error(f"'{name}': {refusal[0]}.", refusal[1])


def input_groups(config: dict[str, Any], root: str) -> list[tuple[str, dict[str, Any]]]:
    """Every input group (``is_input``, true when unset as in the core), as ``(group_src, the group's spec)``,
    in the order konfai hands them to the model: its first input is branch ``'0'``, the next ``'1'``, and so on."""
    return [(group_src, group) for group_src, _dest, group in _groups(config, root) if group.get("is_input", True)]


def input_group_transforms(config: dict[str, Any], root: str, *, key: str = "transforms") -> dict[str, Any] | None:
    """The case or patch chain of the model's first input group, ``None`` when it states none: another group's
    chain never stands in."""
    groups = input_groups(config, root)
    chain = groups[0][1].get(key) if groups else None
    return bound_chain(chain) if isinstance(chain, (dict, list)) else None


def _groups(config: dict[str, Any], root: str) -> list[tuple[str, str, dict[str, Any]]]:
    """Every destination group of the dataset, as ``(group_src, group_dest, its spec)``, in the config's order."""
    dataset = config.get(root, {}).get("Dataset", {})
    return [
        (group_src, group_dest, group)
        for group_src, src in (dataset.get("groups_src") or {}).items()
        if isinstance(src, dict)
        for group_dest, group in (src.get("groups_dest") or {}).items()
        if isinstance(group, dict)
    ]


def _stage_class(name: str) -> type[Any] | None:
    """The konfai ``Transform`` class a chain entry names, ``None`` when it names none."""
    from konfai.data.transform import Transform
    from konfai.utils.utils import get_module

    try:
        module, cls_name = get_module(base_name(name), "konfai.data.transform")
        cls = getattr(module, cls_name)
    except Exception:
        return None
    return cls if isinstance(cls, type) and issubclass(cls, Transform) else None


def try_fold(name: str, params: Any) -> Callable[[Any], Any] | None:
    """A tensor->tensor callable for the exporter's ``fold_pre`` if ``name`` is a POINTWISE,
    torch-instantiable transform (bakeable into the ONNX graph), else ``None``."""
    from konfai.data.transform import LocalityKind
    from konfai.utils.dataset import Attribute

    cls = _stage_class(name)
    if cls is None:
        return None
    try:
        inst = cls(**{key: clean(value) for key, value in _mapping(params).items()})
        if inst.patch_locality(Attribute()).kind is not LocalityKind.POINTWISE:
            return None
    except Exception:
        return None
    return lambda tensor: inst("fold", tensor, Attribute())


def _traces(folds: list[Callable[[Any], Any]], probe: tuple[int, ...], dtype: str = "float32") -> bool:
    """Whether pointwise ``folds`` export to one ONNX graph on a volume of ``probe``'s channels and axes, in ``dtype``:
    what a class of the app's own must do to be folded rather than run by its extension."""
    import contextlib
    import io
    import tempfile

    try:
        from konfai.export import export_folds

        # The exporter prints each attempt; a class that does not trace is an answer here, not news.
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            export_folds(folds, Path(directory) / "folds.onnx", probe[0], len(probe) - 1, dtype)
    except Exception:  # nosec B110 - a class no graph carries is its extension's to run
        return False
    return True


def declares_inverse(name: str, params: Any) -> bool:
    """Whether the predictor undoes this chain entry after the forward: a ``TransformInverse`` whose
    ``apply_inverse`` is set, read from the class so a user's transform is treated like a shipped one."""
    from konfai.data.transform import TransformInverse

    kwargs = {key: clean(value) for key, value in _mapping(params).items()}
    cls = _stage_class(name)
    if cls is None:  # a stage konfai cannot import: the config's own word
        return bool(kwargs.get("inverse"))
    if not issubclass(cls, TransformInverse):
        return False
    try:
        return bool(cls(**kwargs).apply_inverse)
    except Exception:
        return bool(kwargs.get("inverse"))


def records_only(name: str) -> bool:
    """Whether a chain entry hands its input back untouched (``alters_values``) and is no ``Save``: it compiles
    to no step, and what it records on the case is an attribute sidecar the runtime never writes."""
    from konfai.data.transform import Save

    cls = _stage_class(name)
    if cls is None or cls.alters_values or issubclass(cls, Save):
        return False
    # A subclass that overrides __call__ inherits the declaration of code it replaced: it must restate it.
    declaring = next(base for base in cls.__mro__ if {"__call__", "alters_values"} & vars(base).keys())
    return "alters_values" in vars(declaring)


def is_save(name: str) -> bool:
    """Whether a chain entry is a ``Save``, a ``Write`` included: it writes what reaches it."""
    from konfai.data.transform import Save

    cls = _stage_class(name)
    return cls is not None and issubclass(cls, Save)


def compile_pipeline(
    transforms: dict[str, Any] | None,
    *,
    fold: bool = False,
    invertible: bool = False,
    consumed: Collection[str] = (),
    roots: list[str] | None = None,
    fold_out: FoldOut | None = None,
    case_statistic: StatisticOut | None = None,
    extension: bool = False,
    probe: Probe | None = None,
    groups: bool = False,
    planned: int | None = None,
    on_grid: bool = False,
    dtype: str | None = "float32",
) -> tuple[list[dict[str, Any]], list[Callable[[Any], Any]], list[str]]:
    """Map an ordered KonfAI transform chain to runtime ops. With ``extension`` (the app carries its extension of
    KonfAI Edge), a transform of the app's own is the step its extension runs. With ``fold``, a POINTWISE transform with no op is
    baked into the ONNX graph, and the folds must end the chain. With ``invertible`` (the input chain, the only
    one the predictor undoes) a step the chain undoes is named, and its name returned, for the post chain to
    place its inverse. ``consumed`` names the program stages the caller builds a step for; any other is refused.
    ``roots`` are the run's ``dataset_filenames``, where a ``Resample`` looks its stored transforms up. With
    ``fold_out`` (an output chain), each run of POINTWISE transforms with no op is one step, which ``fold_out``
    makes of them and the steps before them, where it stands in the chain. With ``case_statistic`` (the chain of a
    group the model reads past its first), a ``CaseStatistic`` is the step it makes. ``probe`` says what an app's own
    class is run on to compile it, past the steps before it; one channel of a 3D volume without it. With ``groups``
    (the final chain), a stage reading a group of the case (a ``Mask``, a class of the app's) is a step naming the
    group, which the program runs with the rest of the chain (:func:`_split_group_tail`). With ``planned`` (a group's
    chain, which konfai binds and plans as an output chain it does not), the chain is planned as konfai plans it on a
    case of that rank first (:func:`_planned`). With ``on_grid`` (a group read beside the first, on its grid), a class
    of the app's own that moves the grid is refused. ``dtype`` is the one konfai hands the chain (``None``: the stored
    one, which only the run knows), which a class of the app's own is folded and probed in past the steps before it."""
    steps: list[dict[str, Any]] = []
    folds: list[Callable[[Any], Any]] = []
    inverted: list[str] = []
    moved: str | None = None
    measured: str | None = None
    pending: list[Callable[[Any], Any]] = []
    # The stages of the run pending, as the config binds them: one is published with the graph it folds into.
    run: list[tuple[str, Any]] = []

    def flush() -> None:
        if pending:
            step = cast(FoldOut, fold_out)(list(pending), list(steps))
            # A run of one stage is published under it; one of several under the list of them, which KonfAI Edge reads
            # once it folds several, and which names the graph it writes.
            classes = [name for name, _ in run]
            defaults = [declared_defaults(cast(type, _stage_class(name))) for name in classes]
            if len(run) == 1:
                _publish(classes[0], run[0][1], step, defaults[0])
            else:
                _publish(classes, [params for _, params in run], step, defaults)
            steps.append(step)
            pending.clear()
            run.clear()

    # A chain is a mapping (konfai rewrites the list spelling into one under occurrence keys as it binds)
    # or konfai's `None`, in either spelling, for a group that prepares nothing.
    for name, params in _planned(chain_items(clean(transforms)), planned):
        base = base_name(name)
        # A stage that alters no value is no step, and neither is a Save: the program writes no cache and runs
        # the stages before it again, and an output chain's Save hands its input back.
        if records_only(name) or is_save(name):
            continue
        refuse_a_stage_konfai_does_not_carry(name, ConfigError)
        if base == "Mask" and groups:
            path = str(_mapping(params).get("path", "./default.mha"))
            if path.endswith(".mha"):
                raise ConfigError(
                    f"transform '{name}' masks by the file '{path}', and a program masks by a group of the case.",
                    _or_konfai("Name the mask's group (path: <group>)", _PREDICT),
                )
            path = _literal_group(path, ConfigError)
            flush()
            value_outside = float(clean(_mapping(params).get("value_outside", 0)))
            steps.append(_admitted({"op": "mask", "mask_group": path, "value_outside": value_outside}))
            continue
        if base in PROGRAM_TRANSFORMS:
            if base in consumed:
                continue
            raise ConfigError(
                f"transform '{name}' compiles to a program step, and nothing builds one where this chain places"
                " it, so the program would run without it.",
                "An InferenceStack or a MergeLabels folds concatenated copies as the first"
                " after_reduction_transforms stage; a Mask over a nested model's group is applied by the konfai-apps"
                " bundle export. Otherwise predict this config with konfai itself.",
            )
        if base == "CaseStatistic" and case_statistic is not None:
            held = (probe(steps, dtype) if probe else _VOLUME_PROBE)[0]
            if held != 1:
                raise ConfigError(
                    f"transform '{name}' is handed {held} channels, and its class is exported on one, a scalar"
                    " volume: its graphs would refuse the group's blocks at run time.",
                    _or_konfai("Give the stage a group of one channel", _PREDICT),
                )
            steps.append(_admitted(case_statistic(params)))
            continue
        own = extension and ":" in base
        if own and fold_out is not None:
            # A class of the app's own that a graph carries is folded into one, as without an extension; one the chain
            # undoes stays its extension's, which undoes it. ponytail: output chains only; before the model the folds
            # run after the test-time draws the program appends, so folding there would reorder an intensity draw.
            # A class folds only where the dtype it reads is known, traced on it.
            read = _dtype_after(steps, dtype)
            folded = None if declares_inverse(name, params) or read is None else try_fold(name, params)
            traced = (
                folded is not None
                and read is not None
                and _traces([*pending, folded], probe(steps, dtype) if probe else _VOLUME_PROBE, read)
            )
            own = not traced
        if base in OP_MAP or own:
            flush()
            refuse_a_late_crop(name, moved, ConfigError, params=params)
            refuse_a_prompt_after_a_measured_crop(name, measured, ConfigError, params, invertible)
            if folds:
                raise ConfigError(
                    f"transform '{name}' is a runtime op but follows a folded transform; move folded "
                    "(pointwise custom) transforms to the end of the inference pipeline."
                )
            if own:
                probed = probe(steps, dtype) if probe else _VOLUME_PROBE
                # An input group's chain is handed the groups its stages read beside the case (`_named_beside`).
                beside = groups or invertible or on_grid
                step = _extension_step(name, params, probed, beside, on_grid, _dtype_after(steps, dtype))
            else:
                step = _admitted(OP_MAP[base](params, roots=roots) if base == "Resample" else OP_MAP[base](params))
            # A Crop past the app's own transform finds its box in the values it changed.
            moved = moved or (name if own or moves_the_volume(step) else None)
            measured = measured or (name if settles_its_grid(step) else None)
            if invertible and declares_inverse(name, params):
                step["id"] = name
                inverted.append(name)
            steps.append(step)
            continue
        folded = try_fold(name, params) if fold or fold_out is not None else None
        if folded is None:
            raise ConfigError(
                f"transform '{name}' has no portable runtime op and is not a foldable pointwise transform; "
                "the ONNX bundle is not deployable in a Python-free runtime. Remove it from the inference "
                "config, or implement it in the app's extension of KonfAI Edge and pass that (extension=...)."
            )
        if fold_out is not None:
            moved = moved or name  # a Crop past it finds its box in the values this one changed
            pending.append(folded)
            run.append((base, params))
            continue
        folds.append(folded)
    flush()
    return steps, folds, inverted


def _split_stack(
    config: dict[str, Any], root: str, spec: dict[str, Any]
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The params of the ``InferenceStack`` that opens the after-reduction chain of the output ``spec``, ``None``
    when none does, and the stages that follow; an opening ``MergeLabels`` is split off too, the program's
    ``merge_labels`` op applying it. konfai's stack folds the first axis of what the reduction hands it, which
    holds every copy only when the models, and the test-time copies if any, combine by ``Concat``."""
    items = list(bound_chain(spec.get("after_reduction_transforms")).items())
    if items and base_name(items[0][0]) == "MergeLabels":
        return None, dict(items[1:])
    if not items or base_name(items[0][0]) != "InferenceStack":
        return None, dict(items)
    combine = str(clean(config.get(root, {}).get("combine")) or "Mean")
    copies = str(clean(spec.get("reduction")) or "Mean")
    # Only the count of copies is read here: an app's own draw is one, with or without an extension.
    stacked = [combine, copies] if len(tta_passes(config, root, True)) > 1 else [combine]
    if any(_class_name(value) != "Concat" for value in stacked):
        raise ConfigError(
            f"transform '{items[0][0]}' folds the first axis of what the reduction hands it, which holds every"
            " copy only when the models and the test-time copies are concatenated; this config combines the"
            f" models by '{combine}' and the copies by '{copies}'.",
            _or_konfai(
                "Set combine: Concat, and reduction: Concat on the output when the config has test-time augmentation",
                _PREDICT,
            ),
        )
    return _mapping(items[0][1]), dict(items[1:])


# The ops that put a volume on another grid. A group past the first that runs one lands off the grid the
# model's first input lands on, which konfai's patching does not allow.
REGRIDS = ("resample", "pad", "crop", "canonical", "permute")


def _group_chain(
    group_src: str,
    group: dict[str, Any],
    channels: int,
    case_statistic: StatisticOut | None = None,
    extension: bool = False,
    rank: int = 3,
) -> dict[str, Any]:
    """One more group the model reads: its name on disk, what it holds per voxel, and the chain that
    prepares it. konfai patches every group of a case on the first one's grid, so a chain moving this
    group off that grid is refused by name rather than discovered as a shape mismatch at run time."""
    steps, _folds, _inverted = compile_pipeline(
        group.get("transforms"),
        case_statistic=case_statistic,
        extension=extension,
        probe=_probe_after(rank, lambda: channels),
        planned=rank,
        on_grid=True,
        dtype=None,
    )
    if (moved := next((step for step in steps if step["op"] in REGRIDS), None)) is not None:
        raise ConfigError(
            f"the chain of group '{group_src}' runs a '{moved['op']}', which moves it off the grid the"
            " model's first input lands on, and konfai patches every group of a case on one grid.",
            _or_konfai("Drop the stage, put the same one on the first input group", _PREDICT),
        )
    if (handed := _probe_after(rank, lambda: channels)(steps, None)[0]) != channels:
        raise ConfigError(
            f"the chain of group '{group_src}' hands the model {handed} channels of the {channels} the group holds,"
            " and the model's graph takes the group as it holds them.",
            _or_konfai("Keep the group's channels in its chain", _PREDICT),
        )
    if clean(group.get("patch_transforms")):
        raise ConfigError(
            f"the group '{group_src}' carries patch_transforms, which the portable runtime runs on the"
            " model's first input alone.",
            _or_konfai("Move them to the first input group", _PREDICT),
        )
    return {"group": _literal_group(group_src, ConfigError), "channels": channels, "preprocessing": steps}


def transform_manifest(
    config: dict[str, Any],
    root: str,
    *,
    masked: bool = False,
    output: str | None = None,
    others: list[int] | None = None,
    fold_out: TypedFoldOut | None = None,
    case_statistic: StatisticOut | None = None,
    blended: str | None = None,
    extension: bool = False,
    heads: tuple[int, Callable[[], int]] | None = None,
) -> tuple[dict[str, Any], list[Callable[[Any], Any]], int]:
    """The pre/post op pipeline the portable runtime applies around the tiled forward, the ``fold_pre``
    callables (POINTWISE preprocessing transforms baked into the ONNX graph), and how many post ops the
    predictor runs per copy, before any reduction. ``masked``: the caller applies the before-reduction
    ``Mask`` stages as program steps of its own. ``others`` is what each group past the first holds per
    voxel, in the order the model reads them. ``fold_out`` exports a run of pointwise output transforms with no op
    to one graph, handed the transforms and the post steps before them; without it they are refused. ``case_statistic``
    exports a ``CaseStatistic`` of a group past the first; without it, it is refused. ``heads`` are the channels of
    the first group the model reads and those the output chain starts from, which an app's own class is run on;
    one channel of each without them."""
    _refuse_another_sink(config, root, output)
    _refuse_another_mirror(config, root, output)
    rank = _spatial_rank(config, root)
    first, head = heads or (1, lambda: 1)
    pre, folds, inverted = _input_chain(config, root, extension, first)
    post, per_copy = _post_chain(
        config,
        root,
        output_spec(config, root, output),
        pre,
        inverted,
        masked,
        fold_out,
        blended,
        extension,
        (rank, head),
    )
    manifest = {"preprocessing": pre, "postprocessing": post}
    reads = _reads_of(config, root, pre, others, case_statistic, extension)
    if reads:
        manifest["reads"] = reads
    return manifest, folds, per_copy


def _input_chain(
    config: dict[str, Any], root: str, extension: bool = False, channels: int = 1
) -> tuple[list[dict[str, Any]], list[Callable[[Any], Any]], list[str]]:
    """The first input group's chain as the portable runtime applies it (:func:`compile_pipeline`): its steps, the
    ``fold_pre`` callables (its pointwise steps, then the group's ``patch_transforms``) and the steps it inverts.
    ``channels``: what the group holds per voxel."""
    rank = _spatial_rank(config, root)
    roots = [str(entry) for entry in ((config.get(root) or {}).get("Dataset") or {}).get("dataset_filenames") or []]
    pre, folds, inverted = compile_pipeline(
        input_group_transforms(config, root),
        fold=True,
        invertible=True,
        roots=roots,
        extension=extension,
        probe=_probe_after(rank, lambda: channels),
        planned=rank,
        dtype=None,
    )
    return pre, folds + _patch_folds(config, root), inverted


def _refuse_another_sink(config: dict[str, Any], root: str, output: str | None) -> None:
    """The program assembles and writes an output as ``OutputDataset`` does: another sink (``OutputLayerDataset``,
    a class of the app's own) blends its patches or places its grid its own way, which the runtime would not."""
    sink = clean(output_spec(config, root, output).get("name_class"))
    if sink not in (None, "OutputDataset", "konfai.predictor:OutputDataset"):
        raise ConfigError(
            f"the output is written by '{sink}', a sink with no portable form: the runtime assembles its patches"
            " and writes them as OutputDataset does.",
            _or_konfai("Write the output with name_class: OutputDataset", _PREDICT),
        )


def _refuse_another_mirror(config: dict[str, Any], root: str, output: str | None) -> None:
    """konfai undoes the chain of the group the output mirrors (``same_as_group``), and the compiler the first
    input group's, the only one it reads: another group's inverses would be wrong without a word."""
    mirrored = clean(output_spec(config, root, output).get("same_as_group"))
    first = next(iter(input_groups(config, root)), None)
    if mirrored in (None, "default") or first is None:
        return
    src, _, dest = str(mirrored).partition(":")
    groups = (config.get(root) or {}).get("Dataset", {}).get("groups_src") or {}
    if ((groups.get(src) or {}).get("groups_dest") or {}).get(dest) is not first[1]:
        raise ConfigError(
            f"the output mirrors the group '{mirrored}' and the compiler undoes the chain of the first input"
            f" group '{first[0]}': the inverses written would be another group's.",
            _or_konfai("Let the output mirror the first input group", _PREDICT),
        )


def _patch_folds(config: dict[str, Any], root: str) -> list[Callable[[Any], Any]]:
    """The input group's ``patch_transforms``, as ``fold_pre`` callables baked after the case chain's."""
    folds = []
    for name, params in chain_items(input_group_transforms(config, root, key="patch_transforms")):
        if records_only(name):
            continue
        fold = None if declares_inverse(name, params) else try_fold(name, params)
        if fold is None:
            raise ConfigError(
                f"Input patch_transforms contains '{name}', whose patch state or inverse the portable"
                " runtime cannot represent.",
                _or_konfai(
                    "Use a pointwise patch transform with inverse: false, move the stage to transforms", _PREDICT
                ),
            )
        folds.append(fold)
    return folds


def _post_chain(
    config: dict[str, Any],
    root: str,
    spec: dict[str, Any],
    pre: list[dict[str, Any]],
    inverted: list[str],
    masked: bool,
    fold_out: TypedFoldOut | None = None,
    blended: str | None = None,
    extension: bool = False,
    head: tuple[int, Callable[[], int]] = (3, lambda: 1),
) -> tuple[list[dict[str, Any]], int]:
    """The post chain in the predictor's own order, and how many of its ops run per copy: the per-copy
    transforms, then the ones that follow the reduction, then the inverses of the input chain in reverse, then
    the final transforms. Softmax and argmax after the inverses decide a class on the output grid; before them,
    a resample of a label map would move every class boundary by a voxel. A run of pointwise transforms with no op is
    one graph ``fold_out`` exports, while the copies hold what the model gives each voxel: not past a concatenation of
    models or copies, which changes what a voxel holds. ``head`` is the rank of the case and the channels the chain
    starts from, which an app's own class is run on past the steps before it."""
    done: list[dict[str, Any]] = []
    # The phases compiled, each with the dtype konfai hands it: a class of the app's own in one is run again in it.
    phases: list[tuple[list[dict[str, Any]], str | None]] = []

    def replayed() -> list[tuple[dict[str, Any], str | None]]:
        return [pair for steps, dtype in phases for pair in _handed(steps, dtype)]

    probe = _probe_after(*head, before=replayed)

    def folding(concatenated: bool, dtype: str | None) -> FoldOut | None:
        """``fold_out`` in a phase konfai hands ``dtype`` (``None``: the stored one)."""
        if fold_out is None or concatenated:
            return None

        def fold(folds: list[Callable[[Any], Any]], steps: list[dict[str, Any]]) -> dict[str, Any]:
            held = _dtype_after(steps, dtype)
            if held is None:
                raise ConfigError(
                    "An output transform folded into a graph past the inverse of a cast reads the stored dtype,"
                    " which only the run knows.",
                    "Move the transform before the inverses, or set inverse: false on the cast.",
                )
            return fold_out(folds, [*replayed(), *_handed(steps, dtype)], held)

        return fold

    copies = str(clean(spec.get("reduction")) or "Mean")
    # ponytail: a fold step carries no parameters; add `params` to it when an app's reduction binds some.
    if own_class(copies) and clean(spec.get(copies)):
        raise ConfigError(
            f"The test-time copies fold by '{copies}', bound with {clean(spec.get(copies))}, and a program's fold"
            " carries no parameter.",
            _or_konfai("Give the reduction no parameter", _PREDICT),
        )
    if own_class(copies) and not extension:
        raise ConfigError(
            f"The test-time copies fold by '{copies}', a class of the app's own, which KonfAI Edge runs from the"
            " app's extension, and none is given.",
            _or_konfai("Pass the extension that implements it (extension=...)", _PREDICT),
        )
    # What the blend hands the chain: the model's floating output, or what the app's own Fold leaves (``blended``).
    blended = blended or "float32"
    concat = "Concat" in (_class_name(str(clean(config.get(root, {}).get("combine")) or "Mean")), _class_name(copies))
    before, _, _ = compile_pipeline(
        bound_chain(spec.get("before_reduction_transforms")),
        consumed=("Mask",) if masked else (),
        fold_out=folding(False, blended),
        extension=extension,
        probe=probe,
        dtype=blended,
    )
    done += before
    phases.append((before, blended))
    # The reduction between the per-copy ops and the rest settles the dtype the rest reads.
    dtype = resolve_interpolation(before, blended) or blended
    folded = _reduced_dtype(dtype, copies)
    restored = [step["id"] for step in pre if step["op"] == "cast" and "id" in step]
    # The stack or the label merge that opens the chain is the reduce op `derive_reduction` names.
    stack, after_stack = _split_stack(config, root, spec)
    after, _, _ = compile_pipeline(
        after_stack, fold_out=folding(concat, folded), extension=extension, probe=probe, dtype=folded
    )
    done += after
    phases.append((after, folded))
    undone_cast = set(inverted) & set(restored)
    held = None if undone_cast else _dtype_after(after, folded)
    final, _, _ = compile_pipeline(
        bound_chain(spec.get("final_transforms")),
        fold_out=folding(concat, held),
        extension=extension,
        probe=probe,
        groups=True,
        dtype=held,
    )
    # A group the chain reads beside the case is handed to the input group's chains alone; after the forward the
    # program hands a stage a mask or a class's groups only, from the final_transforms' end (`_split_group_tail`).
    beside = ("points_group", "previous_group", "onto_group", "reference_group", "source_group", "field_group")
    if reader := next((step for step in [*before, *after, *final] if step.keys() & beside), None):
        group = next(reader[key] for key in beside if key in reader)
        raise ConfigError(
            f"the '{reader['op']}' after the forward reads the case's group '{group}' beside it, which the program hands"
            " the input group's chains alone.",
            _or_konfai("Move the stage to the input group's transforms", _PREDICT),
        )
    nested = aux_mask_groups(config, root)
    if group := next(
        (step["mask_group"] for step in [*before, *after, *final] if step.get("mask_group") in nested), None
    ):
        raise ConfigError(
            f"a step past the forward reads '{group}', which a nested model builds, and the program reads such a group"
            " in a Mask before the reduction only.",
            _or_konfai("Move the Mask to the before_reduction_transforms", _PREDICT),
        )
    op_of = _op_of(pre)
    for name in inverted:
        if op_of[name] not in INVERTIBLE_OPS:
            raise ConfigError(
                f"transform '{name}' is undone after the forward and the portable runtime has no inverse "
                f"for its '{op_of[name]}' op; set inverse: false on it, or extend the runtime.",
            )
    for step in pre:
        mapped = "a field" if "field_group" in step else "stored transforms" if "transforms" in step else None
        if "id" in step and mapped and not {"spacing", "shape", "reference"} & step.keys():
            raise ConfigError(
                f"transform '{step['id']}' is undone after the forward, and konfai has no inverse for a Resample"
                f" through {mapped} that changes no grid: undoing it is applying another map, not this one"
                " backwards.",
                "Set inverse: false on it.",
            )
    # The interpolations each resample states for its inverse (its inverse_interpolation, else its own), before
    # the input chain's own are resolved.
    stated = {name: _mapping(params) for name, params in chain_items(clean(input_group_transforms(config, root)))}
    resamples = [step for step in pre if step["op"] == "resample" and "id" in step]
    undone = {
        step["id"]: clean(stated[step["id"]].get("inverse_interpolation")) or step.get("interpolation")
        for step in resamples
    }
    resolve_interpolation(pre, None)
    # konfai undoes a resample with the fill its stage states, or its inverse_fill.
    fills = {
        step["id"]: fill
        for step in resamples
        if (fill := _fill(clean(stated[step["id"]].get("inverse_fill")), step.get("fill"))) is not None
    }
    # A resample placed by another library's rule is undone by that library's resampling, which reads the rule and
    # the spacing it asked for (the faces rule decides its axis apart from them), and how close to it a case kept
    # its grid.
    rules = {
        step["id"]: {key: step[key] for key in ("grid", "spacing", "tolerance") if key in step}
        for step in resamples
        if "grid" in step
    }
    inverses = [
        {"op": "inverse", "of": name, **rules.get(name, {}), **({"fill": fills[name]} if name in fills else {})}
        for name in reversed(inverted)
    ]
    rest = after + inverses + final
    resolve_interpolation(rest, folded, undone, restored)
    post = before + rest
    # konfai folds integer copies into `folded`, and a mean stack casts its average back to it. The runtime
    # does neither, so the cast is written where the copies fold, past the index selections left per copy.
    mean_stack = stack is not None and stack.get("mode") != "median"
    if not _floating(dtype) and (folded != dtype or mean_stack):
        post.insert(split_post(post, pre, len(before)), {"op": "cast", "dtype": folded})
    elif mean_stack and dtype != "float32":
        # A mean stack of floating members averages them in float32 and rounds the mean back to theirs: each copy is
        # widened before they fold.
        post.insert(len(before), {"op": "cast", "dtype": "float32"})
        post.insert(split_post(post, pre, len(before) + 1), {"op": "cast", "dtype": dtype})
        return post, len(before) + 1
    return post, len(before)


def _named_beside(steps: Iterable[dict[str, Any]]) -> Iterator[tuple[str, str]]:
    """Each group a stage of ``steps`` reads beside the case, under the key that names it, in the order they name
    them."""
    keys = ("mask_group", "reference_group", "source_group", "points_group", "previous_group", "onto_group")
    for step in steps:
        for key in (*keys, "field_group"):
            if group := step.get(key):
                yield key, group
        # The groups a class of the app's reads, handed it whole.
        yield from (("groups", group) for group in step.get("groups", []))


def _a_stages_alone(read: dict[str, Any], named: Collection[str]) -> bool:
    """Whether an entry of ``reads`` is a stage's alone, ``named`` being the groups the chains' stages read beside the
    case (:func:`_named_beside`): one a stage names and no chain prepares, which konfai hands the stage as stored.
    Every other entry feeds the graph, through its chain."""
    return read["group"] in named and not read.get("preprocessing")


def _reads_of(
    config: dict[str, Any],
    root: str,
    pre: list[dict[str, Any]],
    others: list[int] | None,
    case_statistic: StatisticOut | None = None,
    extension: bool = False,
) -> list[dict[str, Any]]:
    """Every group the model reads past the first, with the chain that prepares it, in the order konfai hands
    them to the network; then the groups the stages of those chains and the first one's read beside the case (a
    masked bound or statistic, a histogram reference, a crop's box and the group it pastes onto, a displacement
    field, a prompt's points and its last mask), which konfai hands them as stored, so the program runs nothing on
    them: the first group too, where another's chain reads it. A group of both lists is read by the model through
    its chain and by the stages as stored."""
    reads = [
        _group_chain(group_src, group, channels, case_statistic, extension, _spatial_rank(config, root))
        for (group_src, group), channels in zip(
            input_groups(config, root)[1:], chain(others or [], repeat(1)), strict=False
        )
    ]
    named = {read["group"] for read in reads}
    companions: dict[str, int] = {}
    for key, beside in _named_beside(chain(pre, *(read["preprocessing"] for read in reads))):
        if key != "field_group":
            companions.setdefault(beside, 1)
        else:
            # A displacement field holds one component per spatial axis of the case the patch cuts.
            companions.setdefault(beside, len(inference_patch(config, root).get("patch_size") or [0, 0, 0]))
    # The program lists a group once: one the model reads through no chain could not be told from one a stage alone
    # reads, which is listed the same way, and a test-time copy draws the first and not the second.
    if group := next((read["group"] for read in reads if _a_stages_alone(read, companions)), None):
        raise ConfigError(
            f"the model reads the group '{group}' as stored and a stage reads it beside the case too, which the program"
            " lists the same way.",
            _or_konfai("Give the stage a group of its own", _PREDICT),
        )
    return reads + [
        {"group": group, "channels": channels, "preprocessing": []}
        for group, channels in companions.items()
        if group not in named
    ]


# The preprocessing ops the runtime knows how to undo. A chain that asks for any other inverse is
# refused by name at export, rather than shipped and discovered at run time.
INVERTIBLE_OPS = (
    "cast",
    "resample",
    "pad",
    "canonical",
    "flip",
    "permute",
    "crop",
    "standardize",
    "normalize",
    "extension",
)

# Preprocessing ops whose inverse only picks and moves rows. An index selection commutes with an
# elementwise reduction, so it may stay per copy, where each buffer is still on the smaller grid.
INDEX_SELECTIONS = ("pad", "canonical", "flip", "permute", "crop")
#: The prefix of an evaluation's nested graphs, written beside the prediction's: no prediction graph takes it.
EVALUATION_GRAPHS = "evaluation_"
# Preprocessing ops whose inverse past the reduction no buffer op performs: the program replays it, and every other
# inverse past it, from what the models' input chain recorded on the case. An app's own class lands each step on
# the grid it read, which past the class is not the caller's; a reorientation's axes have no buffer op.
REPLAYED_INVERSES = ("extension", "canonical")


def _op_of(preprocessing: list[dict[str, Any]]) -> dict[Any, Any]:
    """The op of every preprocessing step a post chain may undo, by the name its ``inverse`` gives."""
    return {step["id"]: step["op"] for step in preprocessing if "id" in step}


def split_post(post: list[dict[str, Any]], preprocessing: list[dict[str, Any]], per_copy: int) -> int:
    """Where a post chain stops being per copy: past the first ``per_copy`` ops, which the predictor runs on
    every copy, an op stays per copy only while it commutes with the reduction."""
    op_of = _op_of(preprocessing)
    split = per_copy
    while split < len(post) and post[split]["op"] == "inverse" and op_of.get(post[split].get("of")) in INDEX_SELECTIONS:
        split += 1
    return split


def _body_resample(interpolation: str, resampled: str) -> str:
    """The program op that resamples a buffer by ``interpolation``; ``resampled`` names the stage in a refusal."""
    if interpolation not in BODY_INTERPOLATIONS:
        raise ConfigError(
            f"assemble_program: {resampled} interpolates '{interpolation}', and a program resamples a buffer"
            f" onto another's grid by {', '.join(map(repr, BODY_INTERPOLATIONS))} only.",
            _or_konfai("Use one of those on that Resample", _PREDICT),
        )
    return f"resample_{interpolation}"


def hoist_ensemble_tail(
    manifests: list[dict[str, Any]], per_copy: int, stacked: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(stripped_manifests, tail_ops)``: a same-class ensemble reduces raw logits, so everything the predictor
    runs once moves past the reduction as program ops, in the chain's order, and each fold keeps the rest.
    ``stacked``: konfai's ``InferenceStack`` takes each copy before the case's inverses, so an undone ``Padding``
    moves past the reduction too, as the ``pad`` of the margins it added taken back."""
    from konfai.portable_schema import CHAIN_OPS

    post, preprocessing = manifests[0].get("postprocessing", []), manifests[0].get("preprocessing", [])
    op_of = _op_of(preprocessing)
    undone = {step["id"]: step for step in preprocessing if "id" in step}
    split = per_copy if stacked else split_post(post, preprocessing, per_copy)
    replayed = any(step["op"] == "inverse" and op_of.get(step.get("of")) in REPLAYED_INVERSES for step in post[split:])

    tail: list[dict[str, Any]] = []
    for step in post[split:]:
        op = step["op"]
        if op == "cast":
            # A cast sets the dtype the rest of the tail reads and the output is written in.
            tail.append({k: step[k] for k in ("op", "dtype", "round") if k in step})
            continue
        if op == "inverse" and replayed:
            # A program's own inverse is handed no group of the case: the model that read one pastes onto it.
            if onto := undone.get(step.get("of"), {}).get("onto_group"):
                raise ConfigError(
                    f"assemble_program: the inverse of '{step['of']}' pastes its crop back onto the case's group"
                    f" '{onto}', which the model that read the group replays, and past the reduction a program is"
                    " handed no group of the case.",
                    _or_konfai("Undo that Crop in each model (no ensemble)", _PREDICT),
                )
            tail.append({key: value for key, value in step.items() if key == "op" or key in CHAIN_OPS["inverse"][0]})
            continue
        if op == "inverse":
            of = step.get("of")
            kind = op_of.get(of)
            if stacked and kind in INDEX_SELECTIONS:
                if kind != "pad":
                    raise ConfigError(
                        f"assemble_program: the InferenceStack takes each copy before the inverse of '{of}'"
                        f" ({kind}), which a program undoes on each copy only.",
                        _or_konfai("Drop the InferenceStack", _PREDICT),
                    )
                padding = [-margin for margin in undone[of]["padding"]]
                tail.append({"op": "pad", "padding": padding, "mode": "constant"})
                continue
            if kind != "resample":
                raise ConfigError(
                    f"assemble_program: cannot hoist the inverse of '{of}' ({kind}) past the reduction; "
                    "only a resample back onto the caller's grid is a buffer op."
                )
            if any(t["op"].startswith("resample_") for t in tail):
                raise ConfigError(
                    "assemble_program: two resamples to undo past the reduction; only the outermost "
                    "lands on the grid the caller gave."
                )
            # The resample undone placed the buffer's grid against the input's: off the default align, the
            # op carries that align and the spacing it named, which an extent alone does not give back. It carries
            # the fill konfai's inverse gives what it reads outside what it holds, wherever it can: a grid placed on
            # the input's extent by a spacing or a shape covers every input voxel, any other placement (a
            # reference, an origin alignment, a map) may not.
            forward = undone[of]
            if "grid" in forward:
                raise ConfigError(
                    f"assemble_program: the inverse of '{of}' places its grid by the {forward['grid']} rule, and a"
                    " resample hoisted past the reduction lands on the caller's grid by konfai's.",
                    _or_konfai("Undo that Resample in each model (no ensemble), or use grid: konfai", _PREDICT),
                )
            placed = {key: forward[key] for key in ("align", "spacing") if "align" in forward and key in forward}
            off_extent = {"align", "field_group", "transforms"}  # what places the grid elsewhere
            on_extent = bool({"spacing", "shape"} & forward.keys()) and not off_extent & forward.keys()
            if "fill" in step and not on_extent:
                placed["fill"] = step["fill"]
            resample = _body_resample(step["interpolation"], f"the inverse of '{of}'")
            tail.append({"op": resample, **placed, "extra": ["input"]})
            continue
        if op not in ("softmax", "argmax"):
            raise ConfigError(
                f"assemble_program: cannot hoist post op '{op}' across the reduction (only softmax/argmax "
                "are channel-axis buffer ops; a per-voxel intensity op belongs in each fold's manifest)."
            )
        if int(step.get("dim", 0)) != 0:
            raise ConfigError(
                f"assemble_program: ensemble post op '{op}' has dim={step['dim']}; the program reduction "
                "runs on the channel axis (dim 0), so it cannot be hoisted across the reduction."
            )
        tail.append({"op": op})

    stripped = [{**mf, "postprocessing": mf.get("postprocessing", [])[:split]} for mf in manifests]
    return stripped, tail


def _refuse_values_past_the_merge(manifest: dict[str, Any], per_copy: int) -> None:
    """konfai merges the models' label maps before it runs the rest of the post chain once; the program
    merges each model's finished map. Both give the same map only while every op past the per-copy
    prefix undoes an index selection or a nearest resample, which picks the same voxels in every model."""
    from konfai.data.sampling import PICKS

    op_of = _op_of(manifest.get("preprocessing", []))
    for step in manifest.get("postprocessing", [])[per_copy:]:
        undone = op_of.get(step.get("of")) if step["op"] == "inverse" else None
        if undone in INDEX_SELECTIONS or (undone == "resample" and step.get("interpolation") in PICKS):
            continue
        name = step.get("of") if step["op"] == "inverse" else step["op"]
        raise ConfigError(
            f"'{name}' runs once on konfai's merged label map, and a program merges each model's finished map:"
            " only undoing an index selection or a nearest resample gives the same map either way.",
            _or_konfai(
                "Decide each model's class before the reduction and undo only such stages after the merge", _PREDICT
            ),
        )


def assemble_program(
    models: list[dict[str, Any]],
    *,
    reduce: str,
    passes: list[list[dict[str, Any]]] | None = None,
    aux: dict[str, dict[str, Any]] | None = None,
    masks: list[dict[str, Any]] | None = None,
    classes: list[int] | None = None,
    per_copy: int = 0,
    fold_models: bool = False,
    stack: str | None = None,
    checkpoints: list[str] | None = None,
    group_tail: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The program: every model (``{"id", "manifest"}``) on every test-time pass, each into a buffer of its own,
    reduced once, then the tail the predictor runs once. A pass is the ops that make a copy from the input
    (``[[]]``, the identity alone, by default), undone on each output before the reduction; a permuted copy is
    resampled back onto the input's grid there, where konfai reduces on the working grid and resamples once,
    the same value up to the rounding of a linear read. ``fold_models`` averages each pass's models first and
    runs the ``per_copy`` ops on that average (:func:`models_fold_first`). ``aux`` names the nested models a ``Mask`` reads, each
    ``{"id", "manifest", "ops"}``; ``masks`` are ``{"group", "value_outside"}``, applied to the reduced volume.

    ``mean`` hoists the run-once tail past the reduction (:func:`hoist_ensemble_tail`); ``merge_labels`` keeps
    each model's post and merges the classes its head outputs, unless ``classes`` states them. One model on one
    pass, with nothing to mask, is one step: konfai's reduction of a single copy hands it back.

    ``stack`` is the mode of the ``InferenceStack`` the reduction stands for: the program then also writes the
    buffer ``stack``, one float32 channel per copy, each the copy as konfai stacks it (its label for ``Seg``) after
    the masks, its row taken as soon as the copy is written. ``checkpoints`` names each model's checkpoint, and
    the program's ``members`` maps each copy's buffer to its checkpoint and its pass, the runtime's selection.
    ``group_tail`` closes the program: the end of the final chain, from its first stage reading a group of the case
    (:func:`_split_group_tail`).
    """
    if not models:
        raise ConfigError("assemble_program: at least one model is required")
    if reduce not in ("mean", "median", "median_lower", "vote", "concat", "merge_labels") and not own_class(reduce):
        raise ConfigError(
            f"assemble_program: unknown reduction '{reduce}' (expected 'mean', 'median', 'median_lower', 'vote',"
            " 'concat' or 'merge_labels'",
        )
    passes = passes or [[]]
    masks = masks or []
    # A nested model no mask of this output reads builds nothing: its inference would run on every case for
    # nothing, and its ops, ending the steps, would stand in for the output the one-model return below names.
    read = {spec["group"] for spec in masks}
    aux = {name: nested for name, nested in (aux or {}).items() if name in read}
    if len(passes) > 1 and reduce == "merge_labels":
        raise ConfigError(
            "test-time passes reduce by 'merge_labels', and a label merge has no meaning across flips.",
            "A label merge combines models with disjoint classes; fold flipped copies by Mean, Median, Vote or Concat.",
        )

    manifests = [model["manifest"] for model in models]
    folded: list[dict[str, Any]] = []
    if fold_models and len(models) > 1:
        post = manifests[0].get("postprocessing", [])
        moves = [step["op"] for step in post[:per_copy] if step["op"] in ("resample", *INDEX_SELECTIONS)]
        if moves and split_post(post, manifests[0].get("preprocessing", []), per_copy) > per_copy:
            raise ConfigError(
                f"assemble_program: the per-copy '{moves[0]}' runs on the models' average, past the inverses each"
                " model keeps, which konfai runs after it.",
                _or_konfai("Combine the models by Concat", _PREDICT),
            )
        _refuse_a_fold_onto_a_crop_border(post, manifests[0].get("preprocessing", []), per_copy)
        folded = [_fold_op(step) for step in post[:per_copy]]
        manifests = [{**mf, "postprocessing": mf.get("postprocessing", [])[per_copy:]} for mf in manifests]
        per_copy = 0
    tail: list[dict[str, Any]] = []
    copies_of = len(models) * len(passes)
    stacked = bool(stack) and copies_of > 1
    if reduce == "merge_labels" and copies_of > 1:
        _refuse_values_past_the_merge(manifests[0], per_copy)
    elif copies_of > 1 or masks:
        manifests, tail = hoist_ensemble_tail(manifests, per_copy, stacked)
    if masks and len(manifests[0].get("postprocessing", [])) > per_copy:
        raise ConfigError(
            "assemble_program: konfai masks each copy before it undoes the input chain, and the copies here undo its"
            " index selections before the Mask would run.",
            _or_konfai("Set inverse: false on those stages", _PREDICT),
        )

    steps, copies = _model_steps(models, manifests, passes, aux)
    members = (
        {
            copy: {"checkpoint": checkpoints[at % len(models)], "pass": at // len(models)}
            for at, copy in enumerate(copies)
        }
        if checkpoints
        else {}
    )
    # Every copy sits on the same grid, the one each mask's buffer is resampled onto.
    mask_buffers = _mask_buffers(aux, copies[0], steps)
    rows = _stack_rows(steps, copies, len(aux), stack, masks, mask_buffers) if stacked else []
    if folded:
        copies = _fold_models(steps, copies, len(models), folded)
    group_tail = group_tail or []
    if len(copies) == 1 and not tail and not masks and not group_tail:
        if copies[0] in members:  # the one copy's buffer is the output; folded models keep their own
            members = {"output": members[copies[0]]}
        return {"steps": [*steps[:-1], {**steps[-1], "out": "output"}], "output": "output"} | (
            {"members": members} if members else {}
        )

    # A cast opening the tail is the dtype konfai folds the copies into, so it runs before the masks.
    casts = len(list(takewhile(lambda step: step["op"] == "cast", tail)))
    ordered = [*tail[:casts], *({"mask": spec} for spec in masks), *tail[casts:], *group_tail]
    cursor = copies[0]
    if len(copies) > 1:
        cursor = "r" if ordered else "output"
        op: dict[str, Any] = {**_reduce_step(reduce), "in": copies, "out": cursor}
        if reduce == "merge_labels":
            op["classes"] = classes if classes is not None else [int(mf["output"]["channels"]) for mf in manifests]
        steps.append(op)
    _append_tail(steps, ordered, cursor, mask_buffers, "t", "output")
    made = {step["out"] for step in steps} | ({"stack"} if rows else set())
    if clash := next((group for step in group_tail for group in step.get("extra", []) if group in made), None):
        raise ConfigError(
            f"the final_transforms read the case's group '{clash}', which is the name of a buffer the program writes.",
            _or_konfai("Rename the group", _PREDICT),
        )
    program: dict[str, Any] = {"steps": steps, "output": "output"}
    if rows:
        steps.append({"op": "concat", "in": rows, "out": "stack"})
        program["stack"] = "stack"
    return program | ({"members": members} if members else {})


def _stack_rows(
    steps: list[dict[str, Any]],
    copies: list[str],
    nested: int,
    mode: str | None,
    masks: list[dict[str, Any]],
    mask_buffers: dict[str, str],
) -> list[str]:
    """Reorder ``steps`` (the ``nested`` models, the copies, then the ops building the masks' buffers on the first
    copy's grid) so each copy's stack row follows the copy, the masks' buffers built after the first, and name the
    rows: the copy, each mask (konfai's ``Mask`` runs on every logit before the stack), then its label for ``Seg`` in
    uint8, as konfai's stack keeps a label map, nothing for ``labels`` (copies that are label maps already), or the copy
    in float32. A copy is then held until its row is taken, not until the stack is."""
    models, built = steps[nested : nested + len(copies)], steps[nested + len(copies) :]
    del steps[nested:]
    rows = []
    for at, step in enumerate(models):
        steps.append(step)
        if at == 0:
            steps.extend(built)
        ops: list[dict[str, Any]] = [{"mask": spec} for spec in masks]
        ops += [{"op": "argmax"}] if mode == "Seg" else []
        ops += [{"op": "cast", "dtype": "uint8" if mode == "Seg" else "float32"}] if mode != "labels" else []
        rows.append(_append_tail(steps, ops, step["out"], mask_buffers, f"{step['out']}__s", None))
    return rows


def _model_steps(
    models: list[dict[str, Any]],
    manifests: list[dict[str, Any]],
    passes: list[list[dict[str, Any]]],
    aux: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """The nested models first, each on the input, then every model on every pass, each into a buffer of its
    own; and the names of those copies' buffers."""
    steps = [
        {"model": nested["id"], "in": _model_inputs(nested["manifest"]), "out": name, "manifest": nested["manifest"]}
        for name, nested in aux.items()
    ]
    copies: list[str] = []
    for index, ops in enumerate(passes):
        for model, manifest in zip(models, manifests, strict=True):
            out = f"{model['id']}__p{index}" if len(passes) > 1 else str(model["id"])
            copy = _copy_manifest(manifest, ops)
            steps.append({"model": model["id"], "in": _model_inputs(copy), "out": out, "manifest": copy})
            copies.append(out)
    return steps, copies


def _refuse_a_fold_onto_a_crop_border(
    post: list[dict[str, Any]], preprocessing: list[dict[str, Any]], per_copy: int
) -> None:
    """konfai runs the per-copy ops on the models' average and only then undoes a Crop, writing its border; each
    model here undoes it first, so the ops run on that border too. A cast leaves it as konfai does, and an argmax a
    border of zeros pasted onto nothing; any other op is refused."""
    undone = {step["id"]: step for step in preprocessing if "id" in step}
    kept = post[per_copy : split_post(post, preprocessing, per_copy)]
    crops = [undone[step["of"]] for step in kept if undone.get(step.get("of"), {}).get("op") == "crop"]
    for step in post[:per_copy]:
        for crop in crops:
            zeros = "onto_group" not in crop and not crop.get("fill", 0)
            if step["op"] != "cast" and not (step["op"] == "argmax" and zeros):
                raise ConfigError(
                    f"assemble_program: the per-copy '{step['op']}' runs on the models' average before konfai undoes"
                    f" the Crop '{crop['id']}', and each model here undoes it first, so it would run on the border"
                    " that Crop writes.",
                    _or_konfai("Combine the models by Concat", _PREDICT),
                )


def _fold_op(step: dict[str, Any]) -> dict[str, Any]:
    """A per-copy chain op as the program step running it on the models' average: a cast keeps its dtype, an
    unnormalize its bounds, a softmax or an argmax runs on the channel axis the body op implies. No other chain op
    has a body form, and konfai runs the stage on the average, so the models cannot each run it in their own
    manifest."""
    op = step["op"]
    if op == "cast":
        return {k: step[k] for k in ("op", "dtype", "round") if k in step}
    if op == "unnormalize":
        return dict(step)
    if op in ("softmax", "argmax") and int(step.get("dim", 0)) == 0:
        return {"op": op}
    raise ConfigError(
        f"assemble_program: '{op}' runs on the models' average before the copies fold, and a program runs a cast,"
        " an unnormalize, a softmax or an argmax alone on a buffer.",
        _or_konfai("Combine the models by Concat", _PREDICT),
    )


def _fold_models(steps: list[dict[str, Any]], copies: list[str], models: int, ops: list[dict[str, Any]]) -> list[str]:
    """Append, per test-time pass, the mean of its ``models`` buffers and ``ops`` on that mean; the passes'
    buffers."""
    folded = []
    for start in range(0, len(copies), models):
        mean = cursor = f"mean__p{start // models}"
        steps.append({"op": "mean", "in": copies[start : start + models], "out": mean})
        for index, op in enumerate(ops):
            out = f"{mean}__{index}"
            steps.append({**op, "in": [cursor], "out": out})
            cursor = out
        folded.append(cursor)
    return folded


def _append_tail(
    steps: list[dict[str, Any]],
    ordered: list[dict[str, Any]],
    cursor: str,
    mask_buffers: dict[str, str],
    prefix: str,
    last: str | None,
) -> str:
    """Append the run-once ops and the masks, in order, each reading the buffer ``cursor`` the one before
    wrote and writing ``<prefix><index>``, the last ``last`` when given; the buffer the last wrote. A tail op
    reads its ``extra`` buffers too."""
    for i, entry in enumerate(ordered):
        out = last if last and i == len(ordered) - 1 else f"{prefix}{i}"
        if "mask" in entry:
            spec = entry["mask"]
            mask = mask_buffers[spec["group"]]
            steps.append({"op": "mask", "in": [cursor, mask], "out": out, "value_outside": spec["value_outside"]})
        else:
            args = {key: value for key, value in entry.items() if key != "extra"}
            steps.append({**args, "in": [cursor, *entry.get("extra", [])], "out": out})
        cursor = out
    return cursor


def _model_inputs(manifest: dict[str, Any]) -> str | list[str]:
    """The buffers a model step reads: the case's input group, then the buffer each further group of the
    case is read into, in the order the model's graph takes them."""
    reads = [read["group"] for read in manifest.get("reads") or []]
    if "input" in reads and manifest["input"]["group"] != "input":
        raise ConfigError(
            "the model reads a group of the case named 'input' past its first, the name of the program's first buffer.",
            _or_konfai("Rename the group", _PREDICT),
        )
    return ["input", *reads] if reads else "input"


def _copy_manifest(manifest: dict[str, Any], ops: list[dict[str, Any]]) -> dict[str, Any]:
    """The manifest of one test-time copy: the draw's ops close its preprocessing and their inverses open
    its postprocessing, where konfai makes its copies from the case its chain prepared and puts each one
    back as it assembles it."""
    if not ops:
        return manifest
    drawn = [{**op, "id": f"__tta_{index}"} for index, op in enumerate(ops)]
    # konfai shares one draw across every group of a case, so a copy flips every group the graph takes; only the
    # first group's is undone, since the output chain undoes that one alone. A group a stage alone reads is handed
    # to it as stored, before the draw: the copy runs nothing on it.
    reads = manifest.get("reads") or []
    chains = chain(manifest.get("preprocessing", []), *(read.get("preprocessing", []) for read in reads))
    named = {group for _key, group in _named_beside(chains)}
    reads = [
        read if _a_stages_alone(read, named) else {**read, "preprocessing": [*read.get("preprocessing", []), *ops]}
        for read in reads
    ]
    return {
        **manifest,
        "preprocessing": [*manifest.get("preprocessing", []), *drawn],
        "postprocessing": [
            *(
                {"op": "inverse", "of": op["id"], **({"vector_field": True} if op.get("vector_field") else {})}
                for op in reversed(drawn)
            ),
            *manifest.get("postprocessing", []),
        ],
        **({"reads": reads} if reads else {}),
    }


def _mask_buffers(aux: dict[str, dict[str, Any]], grid: str, steps: list[dict[str, Any]]) -> dict[str, str]:
    """Append the ops that put each nested model's volume on ``grid``, and name the buffer each mask reads."""
    buffers: dict[str, str] = {}
    for name, nested in aux.items():
        cursor = name
        # konfai reads the file the nested app wrote, in the dtype its chain ends on when that is a cast.
        post = nested["manifest"].get("postprocessing") or []
        written = str(post[-1]["dtype"]) if post and post[-1]["op"] == "cast" else None
        ops = deepcopy(nested.get("ops") or [])
        resolve_interpolation(ops, written)
        for index, step in enumerate(ops):
            out = f"{name}__{index}"
            if step["op"] == "resample":
                if "field_group" in step:
                    raise ConfigError(
                        f"'Resample' on group '{name}' warps through the field in '{step['field_group']}', and the"
                        " program puts a nested model's volume on the copies' grid by the two extents alone.",
                        _or_konfai("Drop the field from that Resample", _PREDICT),
                    )
                if placed := [f"{key}: {step[key]}" for key in ("align", "grid", "antialias", "shape") if key in step]:
                    raise ConfigError(
                        f"'Resample' on group '{name}' sets {', '.join(placed)}, and the program puts a nested"
                        " model's volume on the copies' grid the way konfai's own grid aligned on extent places it,"
                        " with no antialias.",
                        _or_konfai("Drop that from the Resample", _PREDICT),
                    )
                if "interpolation" not in step:
                    raise ConfigError(
                        f"'Resample' on group '{name}' states no interpolation, and konfai picks one from the"
                        " dtype the nested app writes, which the program reads only from a cast its chain ends on.",
                        "State interpolation on that Resample.",
                    )
                op = _body_resample(step["interpolation"], f"'Resample' on group '{name}'")
                steps.append({"op": op, "in": [cursor, grid], "out": out})
            else:
                steps.append({**step, "in": [cursor], "out": out})
            cursor = out
        buffers[name] = cursor
    return buffers


def derive_reduction(config: dict[str, Any], root: str, output: str | None = None) -> str | None:
    """The reduction the output's after-reduction chain opens with, ``None`` for none: ``merge_labels`` for a
    ``MergeLabels``, ``mean`` for an ``InferenceStack``, ``median_lower`` for one of ``mode: median``, which
    takes torch's lower middle where the ``Median`` reduction averages the middle pair."""
    spec = output_spec(config, root, output)
    after = list(bound_chain(spec.get("after_reduction_transforms")))
    if after and base_name(after[0]) == "MergeLabels":
        return "merge_labels"
    stack, _ = _split_stack(config, root, spec)
    if stack is not None:
        return "median_lower" if stack.get("mode") == "median" else "mean"
    return None


def tta_passes(config: dict[str, Any], root: str, extension: bool = False) -> list[list[dict[str, Any]]]:
    """The identity and every test-time copy, each as the ops that make it from the input: flips, permutations
    and quarter turns of the spatial axes, which the runtime undoes exactly, and, with ``extension`` (the app
    carries its extension of KonfAI Edge), a voxel-local draw of the app's own, which the extension draws from
    the ``seed`` its step hands it and undoes; any other draw is refused. A flip copy takes konfai's mirror, the
    distinct mirrors in turn; any other share between 0 and 1 is drawn by Python's generator from
    ``manual_seed``, so those copies are reproducible and not torch's."""
    from konfai.data.augmentation import Flip, Permute, Rotate
    from konfai.data.transform import LocalityKind
    from konfai.utils.utils import get_module

    predictor = config.get(root, {})
    augmentations = predictor.get("Dataset", {}).get("augmentations")
    if not isinstance(augmentations, dict) or not augmentations:
        return [[]]
    rng = random.Random(int(clean(predictor.get("manual_seed")) or 0))  # nosec B311 - TTA sampling, not security
    passes: list[list[dict[str, Any]]] = [[]]
    for group, aug in augmentations.items():
        draws: list[tuple[float, Any]] = []
        for name, params in chain_items(clean(aug.get("data_augmentations") if isinstance(aug, dict) else None)):
            try:
                module, class_name = get_module(name, "konfai.data.augmentation")
                drawn = getattr(module, class_name, None)
            except ImportError:
                drawn = None
            # The binder reads `prob` through Prob, separately from the draw's constructor.
            kept = {key: value for key, value in params.items() if key != "prob"}
            if drawn in (Flip, Permute) or (drawn is Rotate and bool(clean(kept.get("is_quarter", False)))):
                draws.append((float(params.get("prob", 1.0)), drawn(**kept)))
            elif extension and own_class(name) and getattr(drawn, "locality", None) is LocalityKind.POINTWISE:
                own = {key: clean(value) for key, value in kept.items()}
                if own.get("groups") is not None:
                    raise ConfigError(
                        f"Test-time augmentation '{group}' draws '{name}' on the groups {own['groups']}, and the"
                        " portable runtime draws every group of a copy.",
                        _or_konfai("Drop groups", _PREDICT),
                    )
                step = {"op": "extension", "class": name.split("#", 1)[0], "params": own}
                draws.append((float(params.get("prob", 1.0)), step))
            else:
                detail = " on free angles, which resamples" if drawn is Rotate else ""
                raise ConfigError(
                    f"Test-time augmentation '{group}' contains '{name}'{detail}, which the portable runtime"
                    " cannot represent as a flip or a permutation of the spatial axes.",
                    _or_konfai("Use scalar Flip or Permute draws, or a Rotate with is_quarter: true", _PREDICT),
                )
        _warn_fractional_shares(group, draws)
        copies = int(aug.get("nb", 0))
        selected = [0] * len(draws)
        for copy in range(copies):
            passes.append(_drawn_pass(draws, rng, _spatial_rank(config, root), copy, copies, selected))
    return passes


def _warn_fractional_shares(group: str, draws: list[tuple[float, Any]]) -> None:
    """A share strictly between 0 and 1 is a draw: konfai makes it with torch's generator, the program with
    Python's from the same seed, so the copies are reproducible and not the ones konfai draws."""
    from konfai.data.augmentation import Permute

    shares = []
    for prob, draw in draws:
        name = type(draw).__name__
        shares.append((f"{name}.prob", [prob]))
        if isinstance(draw, Permute) and draw.prob_permute:
            shares.append((f"{name}.prob_permute", list(draw.prob_permute)))
    fractional = [key for key, values in shares if any(0 < float(value) < 1 for value in values)]
    if fractional:
        _warn(
            f"Test-time augmentation '{group}' draws {', '.join(fractional)} at a share between 0 and 1: the program's"
            " copies are reproducible, drawn by Python's generator from manual_seed, not torch's, so they are not the"
            " copies konfai draws."
        )


def _spatial_rank(config: dict[str, Any], root: str) -> int:
    """How many spatial axes the model's patch names, which is what a draw permutes."""
    return len(inference_patch(config, root).get("patch_size") or []) or 3


def _drawn_pass(
    draws: list[tuple[float, Any]], rng: random.Random, rank: int, copy: int, copies: int, selected: list[int]
) -> list[dict[str, Any]]:
    """One test-time copy, the ``copy``-th of ``copies``: each draw of the chain, in order, as the op it makes.
    ``selected`` counts, per draw, the earlier copies its gate let through."""
    from konfai.data.augmentation import Flip, Rotate

    ops: list[dict[str, Any]] = []
    for at, (prob, draw) in enumerate(draws):
        if prob <= 0 or (prob < 1 and rng.random() >= prob):
            continue
        slot, selected[at] = selected[at], selected[at] + 1
        if isinstance(draw, dict):
            # The app's own draw: its extension draws the copy from the seed, where konfai draws from torch's.
            ops.append({**draw, "params": {**draw["params"], "seed": rng.getrandbits(32)}})
            continue
        if isinstance(draw, Flip):
            # As konfai's Flip in prediction: the copies its gate selects take, in turn, the distinct mirrors of
            # the axes f_prob allows.
            allowed = [axis for axis, share in enumerate(draw.f_prob) if float(share) > 0]
            mirrors = [list(axes) for size in range(1, len(allowed) + 1) for axes in combinations(allowed, size)]
            axes = mirrors[slot % len(mirrors)] if mirrors else []
            if axes:
                # A vector-field draw also negates the component channel of every mirrored axis, which
                # the runtime does where the volume holds one component per spatial axis, as konfai does.
                field = {"vector_field": True} if draw.vector_field else {}
                ops.append({"op": "flip", "axes": axes, **field})
            continue
        if isinstance(draw, Rotate):
            ops.extend(_quarter_turn(rng, rank, draw.in_plane))
            continue
        # konfai's Permute composes the fixed permutations it drew, each naming the source axis of every
        # output axis; prob_permute states each one's share.
        if rank != 3:
            raise ConfigError(
                f"a Permute draw permutes the three spatial axes; this patch has rank {rank}, which konfai refuses too.",
                _or_konfai("Draw with Flip or Rotate on a 2-D patch", _PREDICT),
            )
        orders = [[2, 1, 3], [3, 1, 2]]
        axes = list(range(3))
        if draw.prob_permute:
            for order, share in zip(orders, draw.prob_permute, strict=False):
                if rng.random() < float(share):
                    axes = [axes[dim - 1] for dim in order]
        else:
            # No shares: konfai draws exactly two copies, the first permuted by the first order alone and the
            # second by the second.
            if copies != 2:
                raise ConfigError(
                    f"Test-time augmentation 'Permute' with no prob_permute draws two copies, one per order,"
                    f" and this augmentation asks for {copies}.",
                    "Set nb: 2, or give prob_permute its two shares.",
                )
            axes = [axes[dim - 1] for dim in orders[copy]]
        if axes != [0, 1, 2]:
            ops.append({"op": "permute", "axes": axes})
    return ops


def _quarter_turn(rng: random.Random, rank: int, in_plane: bool = False) -> list[dict[str, Any]]:
    """A quarter-turn ``Rotate`` as the ops it is: konfai reads its matrix as a signed permutation of the axes
    and reorders then mirrors them, a ``permute`` then a ``flip``. An ``in_plane`` draw of a 3-D case turns
    about the slice axis alone."""
    import torch

    from konfai.data.augmentation.spatial import (
        SIGNED_PERMUTATION_ATOL_FLOAT32,
        _rotation_2d_matrix,
        _rotation_3d_matrix,
    )
    from konfai.data.geometry import signed_permutation

    turns = [rng.choice([90.0, 180.0, 270.0]) for _ in range(rank)]  # nosec B311 - a test-time copy
    if in_plane and rank == 3:
        turns[:2] = [0.0, 0.0]
    rotation = _rotation_3d_matrix if rank == 3 else _rotation_2d_matrix
    matrix = rotation(torch.deg2rad(torch.tensor(turns)))
    remap = signed_permutation(matrix[:-1, :-1], SIGNED_PERMUTATION_ATOL_FLOAT32)
    if remap is None:
        raise ConfigError(f"a quarter turn of {turns} degrees is no permutation of the axes")
    ops: list[dict[str, Any]] = []
    axes = [source for source, _ in remap]
    if axes != list(range(rank)):
        ops.append({"op": "permute", "axes": axes})
    mirrored = [axis for axis, (_, flip) in enumerate(remap) if flip]
    if mirrored:
        ops.append({"op": "flip", "axes": mirrored})
    return ops


def export_checkpoints(
    config: dict[str, Any],
    root: str,
    checkpoints: list[Path | None],
    out_dir: Path,
    ids: list[str],
    *,
    heads: list[str] | None = None,
    patch_size: list[int] | None = None,
    in_channels: int | list[int] | None = None,
    write_manifest: bool = False,
    masked: bool = False,
    output: str | None = None,
    extension: bool = False,
    calls: tuple[str, dict[str, list[dict[str, Any]]]] | None = None,
) -> tuple[list[dict[str, Any]], list[Path], int]:
    """Export the config's model once per checkpoint to ``<out_dir>/<id>.onnx``, in the ``KONFAI_*`` environment
    the caller set; return each model as ``{id, manifest}``, the files written and how many post ops run per
    copy. ``patch_size`` and ``in_channels`` (one count per group the model reads) override the config; a
    ``None`` checkpoint is the weights the model builds with; ``masked``: the caller applies the Masks.

    A model naming sub-networks (``Model.graphs``) exports each as a graph of its own instead, from ``calls``: the
    case KonfAI predicted and what its forward called them and the head with (:func:`_graph_calls`). Its manifest's
    ``forward`` names them and the forward the app's extension runs, the Model's classpath, and the output's
    ``box_fill`` as ``fill``."""
    import torch

    from konfai.export import FORWARD_VERSION, export_graphs, export_to_onnx, model_manifest, select_inference_head

    derived_patch, derived_channels, extend_slice, pad_value = derive_onnx_params(config, root)
    patch_size = patch_size or derived_patch
    if not patch_size:
        raise ConfigError("could not derive patch_size from the config; pass --patch-size")
    # Every axis free: the graph is traced on a 64-voxel cube and keeps its spatial axes free.
    whole = all(size <= 0 for size in patch_size)
    # One count per group the model reads, in the order its graph takes them. A group past the first
    # holds one value per voxel unless the caller states otherwise.
    stated = [in_channels] if isinstance(in_channels, int) else list(in_channels or [])
    inputs = input_groups(config, root)
    channels = stated[0] if stated else derived_channels
    others = list(islice(chain(stated[1:], repeat(1)), max(len(inputs), 1) - 1))
    patch = inference_patch(config, root)
    overlap = [0] * len(patch_size) if whole else derive_overlap(patch, patch_size) if patch else None
    placement = derive_placement(patch)
    stride = None if placement == "pad" or whole else derive_stride(patch, patch_size)
    classpath = config[root]["Model"]["classpath"]
    graphs = list(clean(config[root]["Model"].get("graphs")) or [])
    head = heads[0] if heads else None  # the head a forward of the app's own answers
    if graphs and (calls is None or head is None):
        raise ConfigError(
            "Model.graphs names sub-networks, which are exported as the model's forward calls them on a case.",
            "Compile the prediction with compile_prediction, which predicts the first case of its dataset.",
        )
    # The input channel count is intrinsic to the architecture when the config does not state it: the chain is
    # probed with it as the model is exported with it.
    channels = channels or getattr(_loaded_model(classpath, None), "in_channels", None)
    traced = [64] * len(patch_size) if whole else patch_size
    folded = statistics = 0
    blend = derive_blend(config, root, output)
    fold = app_fold(config, root, output)

    def head_channels() -> int:
        """The channels of the head the graph ends on, as the forward answered on the case under ``graphs``."""
        from konfai.export import list_output_modules

        if calls is not None and head is not None:
            return int(calls[1][head][0]["answered"][0][1])
        model = _loaded_model(classpath, checkpoints[0])
        count = channels or getattr(model, "in_channels", None) or 1
        examples = tuple(torch.randn(1, n, *traced) for n in [count, *others])
        name = heads[0] if heads else select_inference_head(model, *examples)
        return int(dict(list_output_modules(model, *examples))[name][1])

    if fold is not None and not extension:
        raise ConfigError(
            f"the output's patch_combine '{blend}' is the app's own, which KonfAI Edge runs from the app's"
            " extension, and none is given.",
            _or_konfai("Pass the extension that implements it (extension=...)", _PREDICT),
        )
    # The output chain runs on the case's axes, which a patch with a singleton axis traced without has one more of.
    rank = _spatial_rank(config, root)
    # What the app's own Fold leaves of one voxel of the head: the channels and the dtype the output chain reads.
    blended_channels, blended_dtype = 0, None
    if fold is not None:
        entered = fold.enter(torch.rand(head_channels(), *[1] * rank))
        # The runtime holds a Fold's patches in float32, which keeps every value of these types only.
        exact = (torch.float32, torch.float16, torch.bfloat16, torch.bool, torch.uint8, torch.int8, torch.int16)
        if entered.dtype not in exact:
            raise ConfigError(
                f"the output's patch_combine '{blend}' holds its patches in {str(entered.dtype).split('.')[-1]},"
                " and KonfAI Edge holds them in float32, which would round them.",
                _or_konfai("Enter the patches as float32, or as integers of 16 bits or less", _PREDICT),
            )
        left = fold.leave(entered)
        blended_channels, blended_dtype = int(left.shape[0]), str(left.dtype).split(".")[-1]

    def fold_out(
        steps: list[Callable[[Any], Any]], before: list[tuple[dict[str, Any], str | None]], dtype: str
    ) -> dict[str, Any]:
        """A run of pointwise output transforms as one graph beside the model's, on what the post steps before it
        leave of the head's channels, each handed its dtype, in the ``dtype`` konfai hands it."""
        nonlocal folded
        from konfai.export import export_folds

        # The app's own Fold hands the chain what it leaves.
        held = blended_channels or head_channels()
        for step, handed in before:
            held = _channels_after(step, held, rank, handed)
        filename = f"{ids[0]}_post_{folded}.onnx"
        folded += 1
        out_channels, out_dtype = export_folds(steps, out_dir / filename, held, rank, dtype)
        return {"op": "onnx", "model": filename, "channels": out_channels, "dtype": out_dtype}

    def case_statistic(params: dict[str, Any]) -> dict[str, Any]:
        """A ``CaseStatistic`` of a group the model reads, as its two float64 graphs beside the model's."""
        nonlocal statistics
        from konfai.data.transform import CaseStatistic
        from konfai.export import export_case_statistic

        # Built with the mapping's other keys, as konfai binds them.
        arguments = {key: clean(value) for key, value in params.items() if key != "statistic"}
        statistic = CaseStatistic(str(clean(params["statistic"]))).factory(**arguments)
        stem = f"{ids[0]}_statistic_{statistics}"
        statistics += 1
        partial, finish = f"{stem}_partial.onnx", f"{stem}_finish.onnx"
        export_case_statistic(statistic, out_dir / partial, out_dir / finish, _spatial_rank(config, root))
        step = {"op": "case_statistic", "halo": int(statistic.halo), "partial": partial, "finish": finish}
        _publish("CaseStatistic", params, step)
        return step

    extra, folds, per_copy = transform_manifest(
        config,
        root,
        masked=masked,
        output=output,
        others=others,
        fold_out=fold_out,
        case_statistic=case_statistic,
        blended=blended_dtype,
        extension=extension,
        heads=(channels or 1, lambda: blended_channels or head_channels()),
    )
    if fold is None:  # the app's own is its extension's to run
        blend = check_blend(overlap, blend)
    if blend is not None:
        extra["blend"] = blend
    if blended_dtype is not None:
        # The arguments konfai binds the Fold with are what the extension builds its own from.
        bound = inspect.signature(type(fold)).parameters
        spec = output_spec(config, root, output)
        params = declared_defaults(type(fold)) | {key: clean(value) for key, value in spec.items() if key in bound}
        extra["blended"] = {"channels": blended_channels, "dtype": blended_dtype, "params": params}
    fold_post: list[list[Callable[[Any], Any]]] | None = None
    if fold is not None and list(checkpoints) == [None]:
        # The app's Fold enters each patch in the graph: voxel by voxel, so the batch is one more axis to it. The
        # runtime's buffers are float32. What checkpoints name is entered by a graph of its own (`compile_output`).
        fold_post = [[lambda tensor: fold.enter(tensor.transpose(0, 1)).transpose(0, 1).float()]]
    if graphs and (folds or fold_post):
        raise ConfigError(
            "a stage of the chain folds into the model's graph, and a model naming its sub-networks (Model.graphs) has"
            " none: its forward is the app's extension's.",
            _or_konfai("Run the stage in the forward, or leave out Model.graphs", _PREDICT),
        )
    # The stages the compiler folds into the model's graph before the network are traced alone first: a cast of
    # floats to integers is no fold of a graph (`export_folds`). The app's Fold enters each patch as it states.
    if folds:
        import tempfile

        from konfai.export import export_folds

        with tempfile.TemporaryDirectory() as scratch:
            # On the shape the model's graph is traced on, its axes free where the export frees them.
            export_folds(folds, Path(scratch) / "pre.onnx", channels or 1, rank, extents=None if whole else traced)
    # konfai runs `batch_size` patches through each forward; the runtime batches them alike where the
    # device holds them.
    batch = int(clean((config.get(root, {}).get("Dataset") or {}).get("batch_size")) or 1)

    models: list[dict[str, Any]] = []
    written: list[Path] = []
    for checkpoint, model_id in zip(checkpoints, ids, strict=True):
        model = _loaded_model(classpath, checkpoint)
        # The input channel count is intrinsic to the architecture when the config does not state it.
        channels = channels or getattr(model, "in_channels", None)
        if not channels:
            raise ConfigError("could not derive in_channels from the config or model; pass --in-channels")
        examples = tuple(torch.randn(1, count, *traced) for count in [channels, *others])
        # konfai blends a float32 output in float16 unless the model keeps it full (`full_precision_outputs`).
        precision = "float32" if getattr(model, "full_precision_outputs", False) else "float16"
        if calls is not None and head is not None:
            case, called = calls
            files = export_graphs(model, {path: called[path] for path in graphs}, out_dir, model_id, case)
            manifest = model_manifest(
                None,
                [tuple(example.shape) for example in examples],
                [group for group, _ in inputs] or ["Volume_0"],
                head_channels(),
                head,
                patch_overlap=overlap,
                extend_slice=extend_slice,
                pad_value=pad_value,
                placement=placement,
                patch_stride=stride,
                extra_manifest=extra | {"accumulation_dtype": precision},
                dynamic=whole,
            )
            # The output the forward writes a box of, allocated at that value on the grid it is handed (box_fill).
            fill = clean(output_spec(config, root, output).get("box_fill"))
            params = model_block(config, root)[1]
            # The run's seed, which the runtime draws each case's from and hands the forward (konfai's case_seed).
            seed = int(clean(config[root].get("manual_seed")) or 0)
            forward = {"class": classpath, "params": params, "graphs": files, "manual_seed": seed} | (
                {} if fill is None else {"fill": float(fill)}
            )
            manifest |= {"konfai_edge_manifest": FORWARD_VERSION, "forward": forward}
            manifest["patch"]["batch"] = batch
            models.append({"id": model_id, "manifest": manifest})
            written += [out_dir / f"{name}.onnx" for name in files.values()]
            continue
        path, manifest = export_to_onnx(
            model,
            out_dir,
            examples,
            heads,
            input_group=[group for group, _ in inputs] or "Volume_0",
            patch_overlap=overlap,
            extend_slice=extend_slice,
            pad_value=pad_value,
            placement=placement,
            patch_stride=stride,
            extra_manifest=extra | {"accumulation_dtype": precision},
            fold_pre=folds,
            fold_post=fold_post,
            model_filename=f"{model_id}.onnx",
            write_manifest=write_manifest,
            dynamic=whole,
        )
        manifest["patch"]["batch"] = batch
        # the multiples a free window's axes take: the networks file says them, the program runs its window
        models.append({"id": model_id, "manifest": manifest, "free": manifest.pop("free", None)})
        written.append(path)
    return models, written, per_copy


def _channels_after(
    step: dict[str, Any], held: int, rank: int, dtype: str | None = None, members: int | None = 1
) -> int:
    """The channels a step hands on of the ``held`` it is handed: an argmax one, a one-hot its classes, a mask
    channel taken off by ``keep_largest_component`` one fewer, a gradient per axis one each per spatial axis of the
    ``rank`` the chain runs on, a folded graph its own, a nested model what its own chain leaves of its head, for each
    channel where it runs on each, a class of the app's own what it returns of ``held`` in ``dtype`` (the first stored
    dtype it takes where only the run knows it), a spread of a stack of ``members`` one member's (each channel one
    where ``None``), a disagreement of them one, ``draw_prompts`` one more per kind it draws and for the last mask."""
    if "manifest" in step:
        made, blended = _blended(step["manifest"])
        posts = step["manifest"].get("postprocessing", [])
        for post, handed in _handed(posts, blended, _restored(step["manifest"]), dtype):
            made = _channels_after(post, made, rank, handed)
        return held * made if step.get("per_channel") else made
    if step["op"] in ("argmax", "magnitude", "threshold_labels", "segmentation_disagreement"):
        return 1
    if step["op"] in ("transform_to_field", "world_coordinates"):  # one per spatial axis
        return rank
    if step["op"] in ("variance", "standard_deviation"):
        return held // members if members else 1
    if step["op"] == "gradient" and step["per_dim"]:
        return held * rank
    if step["op"] == "keep_largest_component" and "mask" in step:
        return held - 1
    if step["op"] == "draw_prompts":
        return held + ("previous_group" in step) + len(step["kinds"])
    if step["op"] == "extension":
        extents = _probe_extents(rank) if "halo" in step or "whole" in step else (1,) * rank
        return int(_probed_in(step["class"], step["params"], (held, *extents), dtype)[0][0].shape[0])
    return int(step.get("num_classes", step.get("channels", held)))


def compile_layers(
    prediction_file: str | Path,
    checkpoint: str | Path | None,
    onnx_path: str | Path,
    size: list[int] | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """The model of ``prediction_file``, holding ``checkpoint``'s weights, as one graph of every output of its routed
    graph at ``onnx_path`` (:func:`konfai.export.export_layers`), its input chain compiled as for KonfAI Edge
    (:func:`_input_chain`): its tail of intensity steps in the graph, reading the statistics of what the graph
    receives from its ``stats`` input, and the steps before it returned, in order, for the consumer to run first. A
    2-D network reading a volume's slices (a patch of one slice, ``extend_slice`` neighbours with it) is taken from a
    3-D ``x``, the case, the graph stacking every slice's neighbours itself. Traced on ``size`` (``[D, H, W]`` for
    slices), the config's patch otherwise: on a free axis 64 voxels, or their least common multiple with the network's
    downsampling factor, and on the slices' axis twice the slices a patch reads. The output chain is not read.
    Returns the consumer's steps and the multiple each spatial axis of ``x`` takes."""
    import torch

    from konfai.export import export_layers

    root = "Predictor"
    config_path = Path(prediction_file).resolve()
    config = YAML(typ="safe").load(config_path.read_text(encoding="utf-8"))
    weights = Path(checkpoint).resolve() if checkpoint is not None else None
    with config_environment(config_path, root=root, state="PREDICTION"):
        steps, folds, _ = _input_chain(config, root)
        model = _loaded_model(config[root]["Model"]["classpath"], weights)
        # The patch as it is, free axes beside fixed ones included: the graph is free on every axis.
        patch = inference_patch(config, root)
        raw = [int(side) for side in patch["patch_size"]] if isinstance(patch.get("patch_size"), list) else []
        if size is None and not raw:
            raise ConfigError("The prediction gives no patch to trace the graph on.", "Give compile_layers a size.")
        extend = int(patch["extend_slice"]) if str(patch.get("extend_slice")).isdigit() else 0
        # A patch of one slice is read by a 2-D network on each slice of the case.
        slices = 1 in raw
        if slices and raw[0] != 1:
            raise ConfigError(
                f"patch_size {raw} is one voxel thick on another axis than the first, the one the graph reads slices"
                " along.",
                "Put the slices' axis first: patch_size [1, H, W].",
            )
        if slices and size is not None and len(size) != 3:
            raise ConfigError(
                f"The network reads slices of a volume, and size {list(size)} is not a volume's.",
                "Give compile_layers a size [D, H, W], or none.",
            )
        factor = getattr(model, "downsampling_factor", lambda: None)() or []
        free = math.lcm(64, *(int(k) for k in factor))
        shape = list(size or [side if side > 0 else free for side in raw if not slices or side != 1])
        if slices and size is None:  # twice the slices a patch reads
            shape = [2 * (extend + 1), *shape]
        channels = (_in_channels(config, root) or getattr(model, "in_channels", None) or 1) // (extend + 1)
        example = torch.randn(1, channels, *shape)
        return export_layers(
            model, onnx_path, example, preprocessing=steps, fold_pre=folds, extend_slice=extend if slices else None
        )


def _loaded_model(classpath: str, checkpoint: Path | None) -> Any:
    """The per-patch network the runtime tiles a case with, in eval mode, holding ``checkpoint``'s weights or,
    for ``None``, the ones it builds with."""
    from konfai.network.network import ModelLoader
    from konfai.utils.runtime import safe_torch_load

    model = ModelLoader(classpath).get_model(train=False)
    # A ModelPatch tiles inside the network, which the export would drop.
    if model.patch is not None:
        raise ConfigError(
            "the model tiles its input by a ModelPatch, which the export drops: the exported graph would"
            " run the whole inference patch through the network in one forward.",
            _or_konfai("Set ModelPatch to None", _PREDICT),
        )
    model.eval()
    if checkpoint is not None:
        model.load(safe_torch_load(checkpoint, "cpu"), init=False)
    return model


def aux_mask_groups(config: dict[str, Any], root: str) -> dict[str, dict[str, Any]]:
    """Every group a nested model builds (``KonfAIInference`` on the group as stored, then one resample and dilates),
    as ``{group: {"inference": <its params>, "ops": [<steps>], "source": <the group it runs on>}}``. Any other stage
    altering the group's values, one before the nested model and a second resample among them, is refused by name:
    the program would build the mask without it."""
    groups: dict[str, dict[str, Any]] = {}
    for src, name, group in _groups(config, root):
        if group.get("is_input", True):
            continue
        inference, unbuilt = None, []
        ops: list[dict[str, Any]] = []
        for tname, params in chain_items(group.get("transforms")):
            base = base_name(tname)
            if base == "KonfAIInference":
                if inference is not None:  # the program runs one nested model on the group
                    unbuilt.append(tname)
                else:
                    inference = params
                if clean(params.get("per_channel")):
                    raise ConfigError(
                        f"the nested model of group '{name}' runs per_channel, and the masked program runs it once on"
                        " the whole input.",
                        _or_konfai("Drop per_channel from the nested KonfAIInference", _PREDICT),
                    )
            elif base in ("Resample", "Dilate") and inference is not None:
                # A resample puts the volume on the copies' grid: a second one would be that grid again.
                if base == "Resample" and any(op["op"] == "resample" for op in ops):
                    unbuilt.append(tname)
                ops.append(_admitted(OP_MAP[base](params)))
            elif not (records_only(tname) or is_save(tname)):
                unbuilt.append(tname)
        if inference is None:
            continue
        if unbuilt:
            raise ConfigError(
                f"transform '{unbuilt[0]}' on the nested model's group '{name}' has no step in the masked"
                " program, which runs the nested model on the group as stored, then resamples it once and dilates it.",
                _or_konfai("Remove it from the group's transforms", _PREDICT),
            )
        groups[name] = {"inference": inference, "ops": ops, "source": src}
    return groups


def read_nested_groups(config: dict[str, Any], root: str, outputs: list[str]) -> dict[str, dict[str, Any]]:
    """The nested models' groups (:func:`aux_mask_groups`) a ``Mask`` of one of ``outputs`` reads: a nested
    model no output reads would be exported, and loaded by the runtime, for nothing."""
    read = {spec["group"] for output in outputs for spec in mask_specs(config, root, output)}
    return {name: group for name, group in aux_mask_groups(config, root).items() if name in read}


def mask_specs(config: dict[str, Any], root: str, output: str | None = None) -> list[dict[str, Any]]:
    """``Mask`` ops in ``before_reduction`` (masking the primary output by an auxiliary group's buffer):
    ``[{"group": <aux group name>, "value_outside": float}]``. A Mask reading a group no nested model builds
    is refused by name: the program holds no buffer for it."""
    before = bound_chain(output_spec(config, root, output).get("before_reduction_transforms"))
    built = aux_mask_groups(config, root)
    specs: list[dict[str, Any]] = []
    for name, params in before.items():
        if base_name(name) != "Mask":
            if specs and not (records_only(name) or is_save(name)):
                raise ConfigError(
                    f"transform '{name}' follows a Mask before the reduction, and the program masks the folded copies:"
                    " it would run before the mask.",
                    _or_konfai("End the before_reduction_transforms with the Mask", _PREDICT),
                )
            continue
        params = _mapping(params)
        path = str(params.get("path", "./default.mha"))  # konfai's Mask default
        if path not in built:
            raise ConfigError(
                f"transform '{name}' masks by '{path}', which no nested model on the config builds, and the masked"
                " program holds a buffer for those groups only.",
                _or_konfai("Name a group a KonfAIInference produces", _PREDICT),
            )
        specs.append({"group": path, "value_outside": float(params.get("value_outside", 0))})
    return specs


def averaged_per_patch(
    config: dict[str, Any], root: str, models: int, passes: list[list[dict[str, Any]]], output: str | None = None
) -> bool:
    """Whether a program runs the ``models`` as one, their outputs averaged patch by patch as konfai's ``combine:
    Mean`` averages them, into the one accumulator konfai holds: the case then streams as one model's does, where
    a model each would hold a result each. An app's own ``Fold``, which no mean of each model's own output commutes
    with, enters that average."""
    spec = output_spec(config, root, output)
    combine = _class_name(str(clean(config.get(root, {}).get("combine")) or "Mean"))
    stack, _ = _split_stack(config, root, spec)
    # ponytail: one pass and no stack; the copies of a pass and a stack's rows need a member each, add them when an
    # app folds test-time copies. A derived reduction (a MergeLabels) folds each model's own output: no average is it.
    derived = derive_reduction(config, root, output)
    return models > 1 and combine == "Mean" and len(passes) == 1 and stack is None and derived is None


def program_reduction(
    config: dict[str, Any], root: str, models: int, passes: list[list[dict[str, Any]]], output: str | None = None
) -> str:
    """The op a prediction program folds its copies with: the reduction :func:`derive_reduction` reads,
    else the models' ``combine``, which the test-time copies must fold by too. The program folds each
    model's blended, transformed output, and anything konfai folds elsewhere is refused by name."""
    spec = output_spec(config, root, output)
    combine = _class_name(str(clean(config.get(root, {}).get("combine")) or "Mean"))
    derived = derive_reduction(config, root, output)
    blend = clean(spec.get("patch_combine"))
    own = app_fold(config, root, output)
    if models > 1 and own is not None and not (own.per_model and combine == "Concat"):
        # konfai combines the models before a Fold enters each patch: no fold of each model's own output is that, but for
        # a Fold that says it folds concatenated models apart. `averaged_per_patch` hands them to the runtime as one.
        raise ConfigError(
            f"{models} models combine by '{combine}' before '{blend}' folds, and the runtime averages such"
            " models patch by patch under combine: Mean alone, on one pass, with no InferenceStack.",
            _or_konfai(
                "Combine by Mean, with no test-time copy and no stack, or by Concat under a Fold that declares per_model",
                _PREDICT,
            ),
        )
    if models > 1 and combine != "Concat":
        # konfai combines the models inside the forward, on each batch of patches: before the overlap
        # blend, before the before-reduction transforms, and without the per-model layout MergeLabels
        # reads. Of those folds only a mean commutes with the blend, up to konfai's float16 rounding.
        if combine != "Mean" or derived is not None:
            raise ConfigError(
                f"{models} models combine by '{combine}', which konfai applies to each batch of patches before"
                " the overlap blend and the before-reduction transforms, and a program folds each model's"
                " blended output.",
                _or_konfai(
                    "Combine by Concat (with an InferenceStack or MergeLabels after the reduction), or by Mean",
                    _PREDICT,
                ),
            )
    stated = str(clean(spec.get("reduction")) or "Mean")
    # An app's own reduction keeps the classpath its extension implements it under.
    copies = stated if own_class(stated) else _class_name(stated).lower()
    if models_fold_first(config, root, models, output):
        return copies
    # One model's combine hands its output back, so the program's only fold is the copies' own.
    reduction = derived or (copies if models == 1 and len(passes) > 1 else combine.lower())
    # A derived reduction folds every copy at once: `_split_stack` refuses a stack they do not reach stacked.
    if len(passes) > 1 and derived is None and copies != reduction:
        raise ConfigError(
            f"The models combine by '{combine}' and the test-time copies by '{stated}', and a program"
            " folds all copies with one reduction.",
            _or_konfai("Use the same reduction for both", _PREDICT),
        )
    return reduction


def models_fold_first(config: dict[str, Any], root: str, models: int, output: str | None = None) -> bool:
    """Whether a program averages each test-time copy's models before that copy's before-reduction chain, as
    konfai's ``combine: Mean`` does: the chain (a cast that truncates, a softmax) does not commute with the
    mean, so it runs once per copy, on the average, and the copies then fold by the output's ``reduction``."""
    combine = _class_name(str(clean(config.get(root, {}).get("combine")) or "Mean"))
    spec = output_spec(config, root, output)
    # Only whether the chain holds a step is read here: an app's own transform is one, with or without an extension,
    # and is not run.
    chain = bound_chain(spec.get("before_reduction_transforms"))
    own = any(own_class(name) and not (records_only(name) or is_save(name)) for name in chain)
    before, _, _ = compile_pipeline(
        {name: params for name, params in chain.items() if not own_class(name)}, consumed=("Mask",)
    )
    steps = own or bool(before)
    return models > 1 and combine == "Mean" and steps and derive_reduction(config, root, output) is None


def compile_output(
    config: dict[str, Any],
    root: str,
    checkpoints: list[Path | None],
    out_dir: Path,
    ids: list[str],
    *,
    passes: list[list[dict[str, Any]]],
    aux: dict[str, dict[str, Any]],
    head: str | None = None,
    output: str | None = None,
    patch_size: list[int] | None = None,
    in_channels: int | None = None,
    write_manifest: bool = False,
    extension: bool = False,
    calls: tuple[str, dict[str, list[dict[str, Any]]]] | None = None,
) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    """One output of the config, compiled: its checkpoints exported to ``<out_dir>/<id>.onnx`` and the program
    that runs them with the nested models of ``aux``. ``head`` is the module output the graph ends on and
    ``output`` the config output whose chains the program runs (``None``: the default, the only one). The
    konfai-apps bundle export reads it too, so a bundle carries the program a PREDICTION program does. ``calls``:
    what the forward called its sub-networks with (:func:`export_checkpoints`)."""
    masks = mask_specs(config, root, output) if aux else []
    models, written, per_copy = export_checkpoints(
        config,
        root,
        checkpoints,
        out_dir,
        ids,
        heads=None if head is None else [head],
        patch_size=patch_size,
        in_channels=in_channels,
        write_manifest=write_manifest,
        masked=bool(aux),
        output=output,
        extension=extension,
        calls=calls,
    )
    names = [c.name for c in checkpoints if c is not None]
    models, group_tail = _split_group_tail(
        models, lambda: _literal_group(input_groups(config, root)[0][0], ConfigError), per_copy
    )
    own = app_fold(config, root, output)
    # An average names the checkpoint of each of its models, what a run selects them by: models exported from none
    # keep a result each.
    named = len(names) == len(checkpoints)
    several = named and averaged_per_patch(config, root, len(checkpoints), passes, output)
    run: list[dict[str, Any]] = models
    averaged: dict[str, Any] = {}
    if named and (several or own is not None):
        # One model to the program, the mean of the exported ones, its id theirs without the index; or each, under an
        # app's own Fold, the mean of itself: konfai rounds an output before the Fold enters it, as the runtime a mean.
        members = [{"model": model["id"], "checkpoint": name} for model, name in zip(models, names, strict=True)]
        mean = ids[0].removesuffix("_0")
        averaged["averaged"] = {mean: members} if several else {member["model"]: [member] for member in members}
        run = [
            {"id": name, "manifest": model["manifest"]}
            for name, model in zip(averaged["averaged"], models, strict=False)
        ]
        if own is not None:
            # What the app's Fold enters a patch as, a graph run on each mean, which then hands its channels.
            from konfai.export import export_folds

            enter, manifest = f"{mean}_enter", models[0]["manifest"]
            classes, rank = int(manifest["output"]["channels"]), int(manifest["patch"]["dim"])
            entry = [own.enter, lambda tensor: tensor.float()]
            channels, _ = export_folds(entry, out_dir / f"{enter}.onnx", classes, rank, stages=False)
            for model in run:
                model["manifest"] = model["manifest"] | {"output": model["manifest"]["output"] | {"channels": channels}}
            models = [*models, {"id": enter, "manifest": run[0]["manifest"]}]
            written = [*written, out_dir / f"{enter}.onnx"]
            averaged["enter"] = dict.fromkeys(averaged["averaged"], enter)
            stated = {"enter": {"file": f"{enter}.onnx", "channels": channels}, "apart": own.per_model}
            _publish_fold(own, manifest, stated)
    elif own is not None:
        _publish_fold(own, models[0]["manifest"], {})
    reduce = program_reduction(config, root, len(run), passes, output)
    fold = models_fold_first(config, root, len(run), output)
    spec = output_spec(config, root, output)
    stack, _ = _split_stack(config, root, spec)
    mode = None if stack is None else str(stack.get("mode", "mean"))
    if mode == "Seg":
        manifest = run[0]["manifest"]
        copy = {"manifest": manifest | {"postprocessing": manifest.get("postprocessing", [])[:per_copy]}}
        held = _channels_after(copy, 1, int(manifest["patch"]["dim"]))
        left = _result_dtype(copy, None) or _blended(manifest)[1]
        if held == 1 and not _floating(_reduced_dtype(left, str(clean(spec.get("reduction")) or "Mean"))):
            reduce, mode = "vote", "labels"  # label maps already: konfai's stack keeps them as they are and votes
    program = assemble_program(
        run,
        reduce=reduce,
        passes=passes,
        aux=aux,
        masks=masks,
        per_copy=per_copy,
        fold_models=fold,
        stack=mode,
        checkpoints=names if named and not several else None,
        group_tail=group_tail,
    )
    return models, written, program | averaged


def _split_group_tail(
    models: list[dict[str, Any]], first: Callable[[], str], per_copy: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The models with their output chain cut at its first step past the ``per_copy`` ones reading a group of the
    case (a mask's ``mask_group``, an extension's ``groups``), and the rest, which the program runs on the prediction
    with the case's groups as its ``extra`` buffers: the case's ``first`` group (named when there is a tail) is the
    program's ``input``, as stored. A per-copy step reading a group stays in the model's chain, which runs it."""
    post = models[0]["manifest"].get("postprocessing", [])

    def read(step: dict[str, Any]) -> list[str]:
        return [step["mask_group"]] if "mask_group" in step else step.get("groups", [])

    at = next((index for index, step in enumerate(post) if index >= per_copy and read(step)), len(post))
    if at == len(post):
        return models, []
    from konfai.portable_schema import BODY_OPS

    input_group = first()
    if "input" in (group for step in post[at:] for group in read(step) if group != input_group):
        raise ConfigError(
            "the final_transforms read a group of the case named 'input', the name of the program's first buffer.",
            _or_konfai("Rename the group", _PREDICT),
        )
    tail = [
        {key: value for key, value in step.items() if key != "mask_group"}
        | {"extra": ["input" if group == input_group else group for group in read(step)]}
        if read(step)
        # A softmax or an argmax over the channels is the program's own, which names no axis.
        else {key: value for key, value in step.items() if key != "dim"}
        if step["op"] in ("softmax", "argmax") and step.get("dim", 0) == 0
        else step
        for step in post[at:]
    ]
    for step in tail:
        keys, _ = BODY_OPS.get(step["op"], (None, None))
        if keys is None or set(step) - {"op", "extra", *keys} or (step["op"] == "extension" and not step.get("whole")):
            raise ConfigError(
                f"the step '{step['op']}' follows a stage reading a group of the case in the final_transforms, and the"
                " program, which runs that end of the chain on its buffers, runs no such step there.",
                _or_konfai("Move the stage before the one reading the group", _PREDICT),
            )
    cut = [{**model, "manifest": {**model["manifest"], "postprocessing": post[:at]}} for model in models]
    return cut, tail


def _portable_root(path: str | Path) -> str:
    """A path the runtime resolves against its ``--root``: relative to the working directory when it
    sits below it, with slashes whatever the system compiling, absolute otherwise. Only an output is written
    here: a remote root is refused, as konfai refuses to write one."""
    from konfai.utils.uri import refuse_write

    refuse_write(path)
    text = str(path).rstrip("/") or "/"
    absolute, cwd = Path(text).absolute(), Path.cwd()
    return absolute.relative_to(cwd).as_posix() if absolute.is_relative_to(cwd) else text


def _publish(
    classpath: str | list[str],
    params: Any,
    step: dict[str, Any],
    defaults: dict[str, Any] | list[dict[str, Any]] | None = None,
) -> None:
    """Record, while a compile is open (`_published`), a step it made by running the app's code: KonfAI Edge, which
    runs none, reads it from the networks file under the class and the arguments that made it, ``params`` as konfai
    binds them; and ``defaults``, the arguments the stage's class declares a default for (each stage's, for a run of
    several), which a config leaves out and konfai binds. A class of the app's extension's is recorded by its defaults
    alone: the extension describes its step to KonfAI Edge itself (konfai-edge-ext's ``description``)."""
    if (open_ := _published.get()) is None:
        return
    published, declared = open_
    stated = (
        zip(classpath, cast(list, defaults), strict=True) if isinstance(classpath, list) else [(classpath, defaults)]
    )
    for name, given in stated:
        if given:
            declared.setdefault(name, cast(dict[str, Any], given))
    if step.get("op") == "extension":
        return

    def bound(given: Any) -> dict[str, Any]:
        return {key: clean(value) for key, value in _mapping(given).items()}

    frozen = [bound(given) for given in params] if isinstance(classpath, list) else bound(params)
    entry = {"frozen": {"class": classpath, "params": frozen}, "step": deepcopy(step)}
    if entry not in published:
        published.append(entry)


def _publish_nested(params: Any, made: dict[str, Any], step: dict[str, Any]) -> None:
    """Record ``step``, the model step of the nested app's model ``made`` (its exporter's ``{id, manifest,
    checkpoint, defaults}``), under the arguments ``params`` of its ``KonfAIInference``: KonfAI Edge, which resolves
    no app, reads the model from the networks file."""
    published = step | {"file": f"{made['id']}.onnx", "checkpoint": made["checkpoint"]}
    _publish("KonfAIInference", params, published, made["defaults"])


def _publish_fold(fold: Any, manifest: dict[str, Any], entered: dict[str, Any]) -> None:
    """Record the app's own ``fold``, which the output of ``manifest`` blends by: what it leaves of a voxel, and, where
    no model's own graph enters it (``entered``), the graph that does and whether it folds several models apart."""
    blended = manifest["blended"]
    left = {key: blended[key] for key in ("channels", "dtype")}
    _publish(manifest["blend"], blended["params"], left | entered, declared_defaults(type(fold)))


def declared_defaults(cls: type[Any]) -> dict[str, Any]:
    """The arguments ``cls`` declares a default for, each a value a JSON file holds, as konfai binds the ones a config
    leaves out."""
    defaults = {}
    for name, parameter in inspect.signature(cls.__init__).parameters.items():
        if parameter.default is inspect.Parameter.empty:
            continue
        try:
            defaults[name] = json.loads(json.dumps(clean(parameter.default), allow_nan=False))
        except (TypeError, ValueError):
            continue
    return defaults


@contextmanager
def _publishing() -> Iterator[tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]]:
    """The steps a compile makes by running the app's code (`_publish`), and the defaults their classes declare,
    recorded while the block is open."""
    published: list[dict[str, Any]] = []
    declared: dict[str, dict[str, Any]] = {}
    token = _published.set((published, declared))
    try:
        yield published, declared
    finally:
        _published.reset(token)


def model_block(config: dict[str, Any], root: str) -> tuple[str, dict[str, Any]]:
    """The model's classpath and its block as ``config`` binds it, without what training alone reads: the arguments
    konfai builds the model's class with."""
    from konfai.network.network import ModelLoader
    from konfai.utils.config import _unescape_key_component

    model = _mapping((config.get(root) or {}).get("Model"))
    classpath = str(model.get("classpath", ""))
    block = model
    for key in ModelLoader(classpath).block_name().split("."):  # a dotted key names nested blocks, as konfai binds it
        block = _mapping(block.get(_unescape_key_component(key)))
    return classpath, {key: clean(value) for key, value in block.items() if key not in TRAINING_ARGUMENTS}


def networks_of(
    program: dict[str, Any],
    exported: list[dict[str, Any]],
    config: dict[str, Any],
    published: list[dict[str, Any]],
    declared: dict[str, dict[str, Any]],
    root: str = "Predictor",
) -> dict[str, Any]:
    """The networks file of a compiled ``program``, which KonfAI Edge reads its config with in place of the program:
    each network ``exported`` for it, with the values its export froze in its graph (its model's class and block, the
    block with every default, as ``config`` binds it, and without what training alone reads; the window's size,
    unless the graph takes a free window, whose axes' multiples it states (``free``); the module it ends on; the app's
    own ``Fold`` it enters its patches by) and what the export says of the graph; the checkpoint it serves where the
    graphs are each checkpoint's own; the arguments the model's class defaults to, and those each published stage's
    class does (``declared``); and the ``published`` steps a compile made by running the app's code (a nested app's
    model among them)."""
    classpath, block = model_block(config, root)
    inputs = input_groups(config, root)
    # The graph an app's own Fold enters a mean of models by is published with the Fold (`compile_output`), and those
    # models end on their head; a model of no checkpoint enters the Fold itself, which its export froze.
    entering = [output["program"] for output in program["outputs"] if output["program"].get("enter")]
    entered = {enter for made in entering for enter in made["enter"].values()}
    bare = {member["model"] for made in entering for members in made["averaged"].values() for member in members}
    graphs = [graph for graph in exported if graph["id"] not in entered]
    networks: list[dict[str, Any]] = []
    for graph in graphs:
        manifest = graph["manifest"]
        described = {key: deepcopy(manifest[key]) for key in GRAPH_KEYS if key in manifest}
        for entry in [described["input"], *described.get("outputs", [])]:
            entry.pop("group", None)
        if len(inputs) > 1:  # the channels of each group the graph takes past the first
            described["inputs"] = [read["channels"] for read in (manifest.get("reads") or [])[: len(inputs) - 1]]
        # A forward of the app's own is the sub-networks it calls, each a file of its own read from the model's
        # checkpoint; its class's arguments are the block's and its fill the output's box_fill, as the config binds them.
        forward = manifest.get("forward")
        ids = list(forward["graphs"].values()) if forward else [graph["id"]]
        if forward:
            described["forward"] = {"class": forward["class"]}
        files = (
            {"graphs": {path: f"{id}.onnx" for path, id in forward["graphs"].items()}}
            if forward
            else {"file": f"{graph['id']}.onnx"}
        )
        # a graph of several heads, which no program of a head runs, names its checkpoint itself
        checkpoint = graph.get("checkpoint") or program["checkpoints"].get(ids[0])
        # a graph whose window is free takes any size of the multiples it states, which the export does not freeze;
        # a graph of the whole case keeps it frozen, a smaller window asked of it apart
        if graph.get("free"):
            described["free"] = graph["free"]
        size = manifest["patch"]["size"]
        window = {} if graph.get("free") and any(size) else {"patch_size": size}
        blended = manifest.get("blended") if graph["id"] not in bare else None
        fold = {"patch_combine": {"class": manifest["blend"], "params": blended["params"]}} if blended else {}
        networks.append(
            {
                **files,
                **({"checkpoint": checkpoint} if len(graphs) > 1 and checkpoint else {}),
                "frozen": {
                    "model": {"classpath": classpath, "block": block},
                    **window,
                    "output_module": manifest["output_module"],
                    **fold,
                },
                "graph": described,
            }
        )
    return {
        "konfai_edge_networks": NETWORKS_VERSION,
        "defaults": {classpath: block, **declared},
        "networks": networks,
        "stages": published,
    }


def compile_prediction(
    prediction_file: str | Path = Path("./Prediction.yml"),
    models: list[str | Path] | None = None,
    predictions_dir: str | Path = Path("./Predictions"),
    output: str | Path = Path("./prediction.json"),
    nested_exporter: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None = None,
    extension: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a ``Prediction.yml`` and its checkpoints into the program the portable runtime executes, each
    checkpoint exported to ONNX beside ``output`` and each output landing where PREDICTION would write it. A
    nested app (a ``KonfAIInference`` group a ``Mask`` reads) needs ``nested_exporter``, which resolves that
    app and writes its ONNX: only konfai-apps resolves an app. ``extension`` is the app's extension of KonfAI Edge, the
    WebAssembly module that implements each ``patch_combine`` the config names by a classpath of the app's own; it
    is copied beside the program.

    What a prediction session keeps from one run to the next is named for a runtime's session: ``from_output``, each
    input group a case not handed it reads from the session's outputs (``GroupPrediction``'s ``from_output``), and
    ``state`` on an output the session keeps for the case's next run and does not return. A run outside a session
    reads those groups and writes those outputs as any other."""
    from konfai.predictor.workflow import Predictor, build_predict
    from konfai.utils.utils import published_checkpoint

    root = "Predictor"
    output, extension = compile_destinations(output, extension)
    checkpoints = [Path(model).resolve() for model in models or []]
    # The program names each checkpoint as its app publishes it: two of them under one name, it names neither.
    if len({published_checkpoint(checkpoint.name) for checkpoint in checkpoints}) < len(set(checkpoints)):
        raise ConfigError(
            f"Two of the checkpoints {[str(model) for model in models or []]} are published under one name.",
            "Rename them (fold0_best.pt, fold1_best.pt).",
        )

    with (
        _publishing() as (published, declared),
        _sources_staged_at_run_time(),
        _built(
            prediction_file,
            lambda file: build_predict(models=checkpoints, prediction_file=file, predictions_dir=Path(predictions_dir)),
        ) as (built, resolved),
    ):
        predictor = cast(Predictor, built)
        graphs = list(clean(((resolved.get(root) or {}).get("Model") or {}).get("graphs")) or [])
        if graphs and extension is None:
            raise ConfigError(
                "Model.graphs hands the model's forward to the app's extension, and none is given.",
                _or_konfai("Pass the extension that runs it (extension=...)", _PREDICT),
            )
        # A module reading the case's attributes (its geometry) runs Python on the case, which an exported graph,
        # handed tensors alone, cannot carry: refused before anything runs, unless the forward is the extension's.
        reader = next(
            (name for name, module in predictor.model.named_modules() if getattr(module, "accepts_attributes", False)),
            None,
        )
        if reader is not None and not graphs:
            raise ConfigError(
                f"the model's module '{reader}' reads the case's attributes, which an exported graph is never handed:"
                " it runs Python on the case rather than a network the portable runtime carries.",
                "Predict this app with konfai itself (konfai-apps infer).",
            )
        if not checkpoints and any(parameter.numel() for parameter in predictor.model.parameters()):
            raise ConfigError(
                "compile_prediction needs the checkpoints to export: the model has trainable weights.",
                "Pass models=[...], as --models.",
            )
        warn_unportable_keys(resolved, root)
        dataset_section = (resolved.get(root) or {}).get("Dataset") or {}

        # The groups the model reads, in the order it takes them: its first input is branch '0'.
        inputs = [_literal_group(group_src, ConfigError) for group_src, _group in input_groups(resolved, root)]
        if not inputs:
            raise ConfigError(
                "The config feeds the model no input group.",
                "Mark the group the model reads with is_input: true.",
            )
        passes = tta_passes(resolved, root, extension is not None)
        # A model without checkpoints (a parameter-free one) is exported once, as it builds.
        weights: list[Path | None] = [*checkpoints] or [None]
        # every head's buffers, which a nested model's group must not name, refused before its graph is written
        taken = _program_buffers(resolved, root, _head_models(predictor.outputs_dataset, len(weights)), passes)
        aux = _nested_models(resolved, root, list(predictor.outputs_dataset), nested_exporter, output.parent, taken)
        calls = None
        if graphs:
            predictor.dataset.prepare()
            case = predictor.dataset.case_names[0]
            _refuse_one_prompt(predictor, case)
            paths = list(dict.fromkeys([*graphs, *predictor.outputs_dataset]))
            calls = (case, _graph_calls(resolved, root, checkpoints, paths, case))
        exported, written, checkpoints_of = _compile_heads(
            resolved, root, predictor.outputs_dataset, weights, passes, aux, output.parent, extension is not None, calls
        )
        predictor.dataset.prepare()
        # What each case is read from: the model's first input group, then every group the manifest names and
        # every buffer a program reads and no step writes (a group its final chain reads), which is the order the
        # runtime fills the program's buffers in.
        reads = [read["group"] for read in (exported[0]["manifest"].get("reads") or [])] if exported else []
        for program in (head["program"] for head in written):
            made = {"input", *(step["out"] for step in program["steps"])}
            for step in program["steps"]:
                ins = step.get("in", [])
                reads += [group for group in ([ins] if isinstance(ins, str) else ins) if group not in made | {*reads}]
        ids_of = {
            model["id"]: list(model["manifest"]["forward"]["graphs"].values())
            if "forward" in model["manifest"]
            else [model["id"]]
            for model in [*aux.values(), *exported]
            if not isinstance(model["manifest"].get("output_module"), list)
        }
        prediction = {
            "konfai_edge_prediction": PREDICTION_PROGRAM_VERSION,
            "name": predictor.name,
            "memory_budget": _budget_bytes(dataset_section.get("memory_budget")),
            # konfai runs the forward in float16 under autocast; a runtime with float16 runs it there too.
            "autocast": bool(clean((resolved.get(root) or {}).get("autocast"))),
            "sources": [source_of(entry) for entry in dataset_section.get("dataset_filenames") or []],
            "cases": list(predictor.dataset.case_names),
            "input_group": [inputs[0], *reads] if reads else inputs[0],
            # the graph of several heads, which no program runs, is the networks file's alone; a model whose forward is
            # the extension's is the graphs it calls, each read from the model's checkpoint
            "models": {name: f"{name}.onnx" for names in ids_of.values() for name in names},
            "checkpoints": {
                name: checkpoint
                for model_id, checkpoint in (
                    checkpoints_of | {model["id"]: model["checkpoint"] for model in aux.values()}
                ).items()
                for name in ids_of.get(model_id, [model_id])
            },
            "outputs": written,
        }
        from_output = {
            group: source.from_output for group, source in predictor.dataset.groups_src.items() if source.from_output
        }
        if from_output:
            prediction["from_output"] = from_output
        # What KonfAI Edge reads the config with in place of the program: the networks and what the compile ran of
        # the app, the model's block found where the build found the model (its config's directory, a link followed).
        networks = networks_of(prediction, exported, resolved, published, declared, root)

    if extension is not None:
        carry_extension(extension, prediction, output)
    from konfai.utils.utils import owned_destination

    owned_destination(output).write_text(json.dumps(prediction, indent=2))
    write_networks(output, prediction, networks)
    return prediction


def write_networks(output: Path, program: dict[str, Any], update: dict[str, Any]) -> None:
    """Write ``update`` into the app's networks file, beside the ``program`` written at ``output``, with the app's
    extension it carries: one file for the app, whose networks are its prediction's and whose stages are what every
    compile of it published (its prediction's, its evaluation's), each once."""
    from konfai.utils.utils import owned_destination

    if "extension" in program:
        update = update | {"extension": program["extension"]}
    path = output.with_name(NETWORKS_FILE)
    held: dict[str, Any] = (
        json.loads(path.read_text())
        if path.is_file()
        else {"konfai_edge_networks": NETWORKS_VERSION, "defaults": {}, "networks": [], "stages": []}
    )
    # A record naming a file this compile writes again, a stage's or a network's, is replaced by what it writes now,
    # unless that file is the very graph it was made from (another config's arguments to the same network).
    made = update.get("stages", [])
    written = {name for stage in made for name in _artifacts(stage)}
    written |= {file for network in update.get("networks", []) for file in _network_files(network)}
    stages = [
        stage
        for stage in held.get("stages", [])
        if not _artifacts(stage) & written or any(_same_graph(stage, new) for new in made)
    ]
    stages += [stage for stage in made if stage not in stages]
    defaults = {**held.get("defaults", {}), **update.get("defaults", {})}
    # Written beside it, then swapped in: a write cut short leaves the file the last compile wrote.
    staging = owned_destination(path).with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with staging.open("x") as stream:  # created here, never a path already there (a planted link)
            stream.write(json.dumps(held | update | {"stages": stages, "defaults": defaults}, indent=1))
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def _same_graph(held: dict[str, Any], made: dict[str, Any]) -> bool:
    """Whether the record ``held`` names the graph ``made`` names: one class, one pinned checkpoint, the same files,
    the steps apart only in what their arguments set (a SAM_Perceptual's per-layer weights)."""
    if held["frozen"]["class"] != made["frozen"]["class"] or "checkpoint" not in made["step"]:
        return False
    arguments = {key for stage in (held, made) for key in _mapping(stage["frozen"]["params"])}
    return _artifacts(held) == _artifacts(made) and all(
        held["step"].get(key) == made["step"].get(key) for key in {*held["step"], *made["step"]} - arguments
    )


def _network_files(network: dict[str, Any]) -> list[str]:
    """The graph files a network record names: its graph, or a forward's sub-networks."""
    return [network["file"]] if "file" in network else list(network["graphs"].values())


def _artifacts(stage: dict[str, Any]) -> set[str]:
    """The files a published step names: a graph, a statistic's graphs, the graph that enters an app's own ``Fold``."""
    named = stage["step"] | (stage["step"].get("enter") or {})
    return {value for key, value in named.items() if key in ("model", "file", "partial", "finish")}


def _refuse_one_prompt(predictor: Any, case: str) -> None:
    """Refuse ``case`` when a group of prompts it holds (a point set, its kinds under ``Labels``) holds fewer than two:
    a sub-network's axis is left free only where the forward's calls hand it sizes apart, and the number of prompts
    is such an axis."""
    for group in predictor.dataset.groups_src:
        holder = next(
            (dataset for dataset in predictor.dataset.datasets.values() if dataset.is_dataset_exist(group, case)), None
        )
        attribute = holder.get_infos(group, case)[1] if holder is not None else {}
        if "Labels" in attribute and len(json.loads(attribute["Labels"])) < 2:
            raise ConfigError(
                f"Case '{case}', the one the compile predicts to export the sub-networks of Model.graphs, holds"
                f" {len(json.loads(attribute['Labels']))} prompt in '{group}': an axis of a sub-network is left free"
                " where the forward's calls hand it sizes apart, which one prompt never does.",
                "Compile on a dataset whose first case holds at least 2 prompts.",
            )


def _graph_calls(
    config: dict[str, Any], root: str, checkpoints: list[Path], paths: list[str], case: str
) -> dict[str, list[dict[str, Any]]]:
    """What the model's forward calls each module of ``paths`` with on ``case`` (:func:`konfai.export.captured_calls`):
    KonfAI predicts the case once, in this process, on the CPU, its outputs held in memory and its records in a
    folder dropped after, so the run leaves no file."""
    import copy
    import tempfile
    import uuid

    from konfai.api import _workflow_scope
    from konfai.export import captured_calls
    from konfai.predictor.workflow import build_predict
    from konfai.utils.dataset.memory_file import drop
    from konfai.utils.runtime import execute_distributed_object

    tree = copy.deepcopy(config)
    predictor = tree[root]
    predictor["Dataset"] |= {"subset": [case], "num_workers": 0}
    predictor["torch_compile"] = False  # the hooks run eagerly
    for index, loaders in enumerate((predictor.get("outputs_dataset") or {}).values()):
        for kind in list(loaders or {}):
            store = f"konfai-compile-{uuid.uuid4().hex}/output_{index}"
            loaders[kind] = {**(loaders[kind] or {}), "dataset_filename": f"{store}:memory"}
    with tempfile.TemporaryDirectory() as scratch, _workflow_scope(1):
        workflow = build_predict(models=checkpoints, prediction_file=tree, predictions_dir=scratch)
        try:
            with captured_calls(workflow.model, paths) as calls:
                execute_distributed_object(workflow, gpu=[], cpu=1, overwrite=True, quiet=True)
        finally:
            for output in workflow.outputs_dataset.values():
                drop(output.filename)
    return calls


def compile_destinations(output: str | Path, extension: str | Path | None) -> tuple[Path, Path | None]:
    """The program a compile writes and the extension it carries, absolute, refused before a graph is written: the
    program onto nothing or a file of its own (its folder resolved, a link at it refused, not followed), named apart
    from the graphs the export writes beside it, the networks file beside it nothing or a file of its own too, holding
    the JSON object the compile adds to, the extension a file named apart from both (a file system may tell no case
    apart; by name, a graph's names being known once exported)."""
    from konfai.utils.utils import owned_destination

    output = owned_destination(Path(output).absolute().parent.resolve() / Path(output).name)
    if output.name.lower().endswith(".onnx") or output.name.lower() == NETWORKS_FILE:
        raise ConfigError(
            f"The program '{output.name}' is named as a graph or as the networks file the export writes beside it.",
            "Name the program apart from the graphs and the networks file (prediction.json).",
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    networks = owned_destination(output.parent / NETWORKS_FILE)
    try:
        held = json.loads(networks.read_text()) if networks.is_file() else {}
    except ValueError:  # bytes no text decodes too
        held = None
    stages = held.get("stages", []) if isinstance(held, dict) else None
    if not (
        isinstance(held, dict)
        and isinstance(stages, list)
        and all(isinstance(stage, dict) for stage in stages)
        and isinstance(held.get("defaults", {}), dict)
    ):
        raise ConfigError(
            f"The networks file '{networks}' holds no JSON object whose 'stages' is a list of objects and whose"
            " 'defaults' an object, which the compile adds what it publishes to.",
            "Remove it, then compile the app's prediction and its evaluations again: each adds its own.",
        )
    if extension is None:
        return output, None
    extension = Path(extension).resolve()
    if not extension.is_file():
        raise ConfigError(f"The extension '{extension}' is no file.", "Pass the file the app's extension is built to.")
    if extension.name.lower().endswith(".onnx") or extension.name.lower() in (output.name.lower(), NETWORKS_FILE):
        raise ConfigError(
            f"The extension '{extension.name}' is named as a graph, the program or the networks file the export"
            " writes beside it.",
            "Name the extension apart from the program, the networks file and the graphs.",
        )
    if extension.parent != output.parent:  # where it is copied
        owned_destination(output.parent / extension.name)
    return output, extension


def carry_extension(extension: Path, program: dict[str, Any], output: Path) -> None:
    """Name the app's ``extension`` of KonfAI Edge in ``program``, copied beside it where ``output`` is written: the
    file :func:`compile_destinations` admits, under a name neither ``output`` nor a file ``program`` names takes (a
    graph it exports, the only files a program names)."""

    def graphs(node: Any) -> Iterator[str]:
        """The graph files ``node`` names: a ``model``, a ``partial`` or a ``finish`` file, the ``models`` a program
        maps; each in lower case, a file system telling no case apart. A class's own ``params`` name none."""
        for key, value in node.items() if isinstance(node, dict) else ():
            if key in ("model", "partial", "finish") and isinstance(value, str) and value.endswith(".onnx"):
                yield value.lower()
            elif key == "models" and isinstance(value, dict):
                yield from (str(file).lower() for file in value.values())
        for key, value in node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ():
            if key != "params":
                yield from graphs(value)

    if extension.name.lower() == output.name.lower() or extension.name.lower() in graphs(program):
        raise ConfigError(
            f"The extension '{extension.name}' takes the name of a file the program writes beside it.",
            "Name the extension apart from the program and the graphs it names.",
        )
    if extension.parent != output.parent:
        from konfai.utils.utils import owned_destination

        shutil.copyfile(extension, owned_destination(output.parent / extension.name))
    program["extension"] = extension.name


def _nested_models(
    config: dict[str, Any],
    root: str,
    outputs: list[str],
    nested_exporter: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None,
    out_dir: Path,
    taken: set[str],
) -> dict[str, dict[str, Any]]:
    """The nested models a ``Mask`` of one of ``outputs`` reads, exported into ``out_dir``, each with the ops
    that build its buffer. They are read before anything is exported, so a chain the program cannot run is
    refused first, and a group named as a buffer the program writes (``taken``)."""
    groups = read_nested_groups(config, root, outputs)
    if not groups:
        return {}
    if nested_exporter is None:
        raise ConfigError(
            f"the group '{next(iter(groups))}' is produced by a nested app, which this compiler does not resolve.",
            "Pass nested_exporter=konfai_apps.bundle.export_nested_model, which resolves an app reference.",
        )
    first = _literal_group(input_groups(config, root)[0][0], ConfigError)
    if other := next((name for name, group in groups.items() if group["source"] != first), None):
        raise ConfigError(
            f"the nested model of group '{other}' runs on '{groups[other]['source']}', and the program hands a nested"
            f" model its input buffer, the case's group '{first}'.",
            _or_konfai("Build the group from the input group", _PREDICT),
        )
    _refuse_a_group_named_as_a_buffer(groups, taken)
    nested = {}
    for name, group in groups.items():
        made = nested_exporter(name, group["inference"], out_dir)
        _publish_nested(group["inference"], made, {"model": made["id"], "manifest": made["manifest"]})
        nested[name] = {**made, "ops": group["ops"]}
    return nested


def refuse_groups_named_as_buffers(
    config: dict[str, Any], root: str, groups: Iterable[str], ids: list[str], passes: list[list[dict[str, Any]]]
) -> None:
    """The bundle export's check, before it writes a graph: its models are named by their checkpoints ``ids``, and a
    nested model's group, which names its graph and its buffer, must name none of the program's."""
    _refuse_a_group_named_as_a_buffer(groups, _program_buffers(config, root, {None: ids}, passes))


def _refuse_a_group_named_as_a_buffer(aux: Iterable[str], taken: set[str]) -> None:
    """A nested model's buffer is named by its group, which a buffer the program ``taken`` names must not be, nor
    the tail's (``t0``) or one the program derives (``<buffer>__<n>``)."""
    if clash := next(
        (
            name
            for name in aux
            if name in taken or "__" in name or re.fullmatch(r"t\d+", name) or name.startswith(EVALUATION_GRAPHS)
        ),
        None,
    ):
        raise ConfigError(
            f"the group '{clash}' a nested model builds is named as a buffer of the program, or as an evaluation's"
            f" graph ({EVALUATION_GRAPHS}...).",
            _or_konfai("Rename the group", _PREDICT),
        )


def _numbered(stem: str, count: int) -> list[str]:
    """One model id per checkpoint of ``count``: the stem alone for one."""
    return [stem] if count == 1 else [f"{stem}_{at}" for at in range(count)]


def _head_models(heads: Collection[str], count: int) -> dict[str | None, list[str]]:
    """The model ids of each of ``heads``, one per checkpoint of ``count``: ``model`` for one head of one."""
    return {head: _numbered("model" if len(heads) == 1 else f"{_file_stem(head)}_model", count) for head in heads}


def _program_buffers(
    config: dict[str, Any], root: str, named: dict[str | None, list[str]], passes: list[list[dict[str, Any]]]
) -> set[str]:
    """The buffers the programs of the heads ``named`` (each head's model ids) write under a name: every model's, the
    case's, the fold's, the stack's, the one model several run as where they are averaged on each patch
    (:func:`averaged_per_patch`), named as theirs without the index, and the graph an app's own Fold enters a patch
    by, that name and ``_enter``."""
    taken = {model_id for ids in named.values() for model_id in ids} | {"input", "output", "r", "stack"}
    for head, ids in named.items():
        mean = ids[0].removesuffix("_0")
        if averaged_per_patch(config, root, len(ids), passes, head):
            taken.add(mean)
        if app_fold(config, root, head) is not None:
            taken.add(f"{mean}_enter")
    return taken


def _compile_heads(
    config: dict[str, Any],
    root: str,
    heads: dict[str, Any],
    checkpoints: list[Path | None],
    passes: list[list[dict[str, Any]]],
    aux: dict[str, dict[str, Any]],
    out_dir: Path,
    extension: bool = False,
    calls: tuple[str, dict[str, list[dict[str, Any]]]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """One program per output sink of ``heads``: each names the head it reads, its own models and its own
    destination. Returns every model exported, every output as its program and its write target, and the checkpoint
    each model's weights are read from, as the app publishes it beside its app.json: its ``.safetensors`` (a run's
    ``.pt`` is published as one)."""
    from konfai.utils.utils import owned_destination, published_checkpoint

    exported: list[dict[str, Any]] = []
    written: list[dict[str, Any]] = []
    checkpoints_of: dict[str, str] = {}
    named = _head_models(heads, len(checkpoints))
    # Several heads of one network: besides each head's graph, which its program runs, one graph gives them all from
    # one forward, as konfai's prediction does, which KonfAI Edge runs where its config writes them (networks.json).
    # ponytail: none where a head's patch_combine is the app's own Fold, which its graph enters; add it with a reader
    # that runs such a Fold on one head of several.
    shared = (
        _numbered("model-heads", len(checkpoints))
        if len(heads) > 1 and calls is None and all(app_fold(config, root, head) is None for head in heads)
        else []
    )
    # Every model's graph is checked before the first is written over the one a previous compile left.
    for model_id in [*(model_id for ids in named.values() for model_id in ids), *shared]:
        owned_destination(out_dir / f"{model_id}.onnx")
    for head, sink in heads.items():
        ids = named[head]
        models, _files, program = compile_output(
            config,
            root,
            checkpoints,
            out_dir,
            ids,
            passes=passes,
            aux=aux,
            head=head,
            output=head,
            extension=extension,
            calls=calls,
        )
        exported += models
        checkpoints_of |= {
            model_id: published_checkpoint(Path(checkpoint).name)
            for model_id, checkpoint in zip(ids, checkpoints, strict=True)
            if checkpoint is not None
        }
        destination = _destination(_portable_root(sink.filename), sink.file_format, sink.group)
        written.append(
            {"program": program, "write": destination}
            | _stack_write(config, root, head, sink)
            | ({"state": True} if sink.state else {})
        )
    if shared:
        try:
            models, _files, _ = export_checkpoints(
                config,
                root,
                checkpoints,
                out_dir,
                shared,
                heads=list(heads),
                output=next(iter(heads)),
                masked=bool(aux),
                extension=extension,
            )
        except PredictorError:  # a head off the window's extent: each head runs its own graph alone
            models = []
        for model, checkpoint in zip(models, checkpoints, strict=False):
            served = published_checkpoint(Path(checkpoint).name) if checkpoint is not None else None
            exported.append(model | {"checkpoint": served})
    return exported, written, checkpoints_of


def _stack_write(config: dict[str, Any], root: str, head: str, sink: Any) -> dict[str, Any]:
    """Where the output's ``InferenceStack`` writes the copies, as konfai names it: its ``dataset``, else the
    output's, under the group ``InferenceStack``; nothing for an output that stacks none."""
    from konfai.utils.utils import split_path_spec

    stack, _ = _split_stack(config, root, output_spec(config, root, head))
    if stack is None:
        return {}
    dataset = clean(stack.get("dataset"))
    if dataset:
        filename, _flag, file_format = split_path_spec(str(dataset), default_format="mha")
    else:
        filename, file_format = sink.filename, sink.file_format
    return {"stack": _destination(_portable_root(filename), file_format, "InferenceStack")}
