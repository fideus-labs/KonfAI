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

"""The portable program contract, as a JSON Schema (draft 2020-12) written once and checked on both sides.

A document is a TRANSFORM program, a PREDICTION program, an EVALUATION program, a bundle's assembled
``program.json`` or a single model's ``manifest.json``. Every op a step may name, the keys it may carry and the ones it must, sit in
:data:`CHAIN_OPS` and :data:`BODY_OPS`: a key outside them is one no compiler writes, and the runtime
refuses it by name rather than reading around it. The Python tests validate every program the compilers
emit against :func:`program_schema`; the runtime's tests validate their fixtures against the copy committed
beside them, which ``python -m konfai.portable_schema <path>`` writes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from konfai.data.transform.antialias import BORDERS
from konfai.data.transform.prompts import KINDS, MAX_RADIUS, ROUNDINGS
from konfai.data.transform.resample import GRID_RULES, INTERPOLATIONS
from konfai.data.transform.shape import ORIENTATIONS
from konfai.export import FLOAT16_BLEND_VERSION, FORWARD_VERSION, MANIFEST_VERSION
from konfai.portable import PREDICTION_PROGRAM_VERSION, TRANSFORM_PROGRAM_VERSION
from konfai.portable_evaluation import EVALUATION_PROGRAM_VERSION

_STRING: dict[str, Any] = {"type": "string"}
_INTEGER: dict[str, Any] = {"type": "integer"}
_NUMBER: dict[str, Any] = {"type": "number"}
_BOOLEAN: dict[str, Any] = {"type": "boolean"}
#: A fill or a pad value: a number, or "edge" for the volume's edge pixel.
#: A constant: a number, or "nan", which JSON has no number for.
_CONSTANT: dict[str, Any] = {"oneOf": [_NUMBER, {"const": "nan"}]}
_FILL: dict[str, Any] = {"oneOf": [_NUMBER, {"enum": ["edge", "nan"]}]}
#: A pad value: a fill, or "min" for the minimum of the window a patch reads.
_PAD: dict[str, Any] = {"oneOf": [_NUMBER, {"enum": ["edge", "min"]}]}
#: A clip bound: a number, or "min", "max" or "percentile:<q>", resolved against the volume in hand.
_BOUND: dict[str, Any] = {"type": ["number", "string"]}
_INTERPOLATION: dict[str, Any] = {"enum": list(INTERPOLATIONS)}
_ALIGN: dict[str, Any] = {"enum": ["extent", "origin"]}
_AXES: dict[str, Any] = {"type": "array", "items": {"type": "integer", "minimum": 0}}
#: The name a post chain undoes the step by; written on the ops konfai's predictor can undo.
_ID: dict[str, Any] = {"id": _STRING}


def _array(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": items}


def _object(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def _ref(name: str) -> dict[str, Any]:
    return {"$ref": f"#/$defs/{name}"}


#: Op name -> (the keys a chain step of it may carry, the ones it must). A chain is a manifest's preprocessing,
#: postprocessing or reads, a TRANSFORM chain's steps, a Reduce's or an Expand's post.
CHAIN_OPS: dict[str, tuple[dict[str, Any], list[str]]] = {
    "cast": ({"dtype": _STRING, "round": _BOOLEAN, **_ID}, ["dtype"]),
    "clip": ({"min_value": _BOUND, "max_value": _BOUND, "mask_group": _STRING}, ["min_value", "max_value"]),
    "resample": (
        {
            "spacing": _array(_NUMBER),
            "shape": _array(_INTEGER),
            # How many times the case's density, per axis in array order.
            "scale": _array(_NUMBER),
            "reference": _ref("reference"),
            "align": _ALIGN,
            "fill": _FILL,
            "interpolation": _INTERPOLATION,
            # Another library's grid rule, under a spacing: it counts and places the pixels, align aside.
            "grid": {"enum": list(GRID_RULES)},
            # A Gaussian before the read (scikit-image's), or torchvision's triangle.
            "antialias": {"enum": ["triangle", "gaussian"]},
            "antialias_border": {"enum": list(BORDERS)},
            "antialias_sigma": _NUMBER,
            # How far from the spacing asked for a case keeps its grid.
            "tolerance": _NUMBER,
            # The group holding the displacement field, one entry per case; beside the case, or in the store
            # field_dataset names.
            "field_group": _STRING,
            "field_dataset": _ref("source"),
            # The transforms stored beside each case, by group in the order the stage declares them, and the
            # run's datasets each is looked up in.
            "transforms": _ref("stored_transforms"),
            **_ID,
        },
        [],
    ),
    "pad": ({"padding": _array(_INTEGER), "mode": _STRING, **_ID}, ["padding", "mode"]),
    "dilate": ({"radius": _INTEGER}, ["radius"]),
    # Every voxel set to `fill`, in float32.
    "fill": ({"fill": _CONSTANT}, ["fill"]),
    # Every voxel's world coordinates (x, y, z), in float32.
    "world_coordinates": ({}, []),
    # An evaluation's points (a fiducial file's) pushed through the case's stored transforms.
    "transform_points": ({"transforms": _ref("stored_transforms")}, ["transforms"]),
    # An evaluation's case transform as a displacement field: a stored field as it is, any other transform sampled on
    # the reference's grid, refused by the run without one.
    "transform_to_field": (
        {"transforms": _ref("stored_transforms"), "reference": _ref("reference")},
        ["transforms"],
    ),
    # resample false: permuted and flipped onto the nearest axes, an oblique case left oblique. orientation: where
    # each array axis points, in x, y, z order; RAS when absent.
    "canonical": ({"resample": _BOOLEAN, "orientation": {"enum": list(ORIENTATIONS)}, **_ID}, []),
    "flip": ({"axes": _AXES, "vector_field": _BOOLEAN, **_ID}, ["axes"]),
    "permute": ({"axes": _AXES, **_ID}, ["axes"]),
    "standardize": ({"mean": _NUMBER, "std": _NUMBER, "mask_group": _STRING, "nonzero": _BOOLEAN, **_ID}, []),
    "normalize": (
        {"min_value": _NUMBER, "max_value": _NUMBER, "percentiles": _array(_NUMBER), **_ID},
        ["min_value", "max_value"],
    ),
    "unnormalize": ({"min_value": _NUMBER, "max_value": _NUMBER}, ["min_value", "max_value"]),
    "softmax": ({"dim": {"const": 0}}, ["dim"]),
    "argmax": ({"dim": {"const": 0}}, ["dim"]),
    "relabel": (
        {"pairs": _array({"type": "array", "items": _INTEGER, "minItems": 2, "maxItems": 2}), "positive": _INTEGER},
        [],
    ),
    "threshold_labels": (
        {"threshold": _NUMBER, "labels": _array(_INTEGER), "priority": _array(_INTEGER), "sigmoid": _BOOLEAN},
        ["labels"],
    ),
    "one_hot": ({"num_classes": _INTEGER, **_ID}, ["num_classes"]),
    "crop": (
        {
            # The group whose box the volume is cropped to, read beside the case; absent, the volume's own.
            "source_group": _STRING,
            "labels": _array(_INTEGER),
            # The volume made exactly this many pixels per axis in array order (an axis at 0 or below whole): its
            # centre where it is larger, padded with fill (the edge without) where it is smaller.
            "shape": _array(_INTEGER),
            "nonzero": _BOOLEAN,
            "margin_mm": _NUMBER,
            # What the inverse pads the dropped pixels back with; absent, the nearest pixel.
            "fill": _CONSTANT,
            # A case with no foreground keeps its near corner pixel, and the inverse writes fill everywhere.
            "empty": {"const": "fill"},
            # With shape: the window centred on the last interaction of the prompts this group holds.
            "points_group": _STRING,
            # What the inverse pastes the window onto, read beside the case, in place of fill.
            "onto_group": _STRING,
            **_ID,
        },
        [],
    ),
    # The points of the group in hand on the voxels of another group's grid, rounded (absent, rint).
    "points_on_grid": (
        {"reference_group": _STRING, "rounding": {"enum": list(ROUNDINGS), "default": "rint"}},
        ["reference_group"],
    ),
    # The prompts of a group drawn as channels after the volume's own: a ball of radius pixels per click (absent, 0),
    # the box filled, one channel per kind of kinds, each kind once ("" for none, as often as wanted), the last mask
    # first; growth weighs each interaction 1/0.98 the one before, in float16.
    "draw_prompts": (
        {
            "points_group": _STRING,
            "previous_group": _STRING,
            "kinds": {
                **_array({"enum": [*KINDS, ""]}),
                "allOf": [{"contains": {"const": kind}, "minContains": 0, "maxContains": 1} for kind in KINDS],
            },
            "radius": {"type": "integer", "minimum": 0, "maximum": MAX_RADIUS, "default": 0},
            "growth": _BOOLEAN,
        },
        ["points_group", "kinds"],
    ),
    "gradient": ({"per_dim": _BOOLEAN}, ["per_dim"]),
    "norm": ({}, []),
    "magnitude": ({}, []),
    "histogram_match": ({"reference_group": _STRING}, ["reference_group"]),
    "percentage": ({"baseline": _NUMBER}, ["baseline"]),
    "keep_largest_component": (
        {"mask": _INTEGER, "per_label": _BOOLEAN, "connectivity": {"enum": [4, 6, 8, 26]}, "min_size": _INTEGER},
        [],
    ),
    "variance": ({}, []),
    "standard_deviation": ({}, []),
    "segmentation_disagreement": ({}, []),
    "mask": ({"mask_group": _STRING, "value_outside": _NUMBER}, ["mask_group", "value_outside"]),
    "brightness": ({"b_std": _NUMBER}, ["b_std"]),
    "save": ({"destination": _ref("destination")}, ["destination"]),
    # Pointwise transforms of an output chain, exported as one graph beside the model's: its file, the channels it
    # hands back, and the dtype konfai's transforms do (the program holds it as float32).
    "onnx": ({"model": _STRING, "channels": _INTEGER, "dtype": _STRING}, ["model", "channels", "dtype"]),
    # A transform of the app's own, run by its extension: the classpath the config names the class by, the keys
    # konfai binds it with (a test-time draw's `seed` among them), and the dtype it writes where that is not the one
    # it reads. It reads the voxel it writes, or, keeping the channels, the voxels `halo` away (konfai's HALO) or
    # the `whole` volume, which it may leave on another grid or other channels, beside the `groups` of the case it
    # reads as stored (konfai's `read_companion`).
    "extension": (
        {
            "class": _STRING,
            "params": {"type": "object"},
            "dtype": _STRING,
            "halo": _INTEGER,
            "whole": _BOOLEAN,
            "groups": {"type": "array", "items": _STRING},
            **_ID,
        },
        ["class", "params"],
    ),
    # A whole-volume statistic as one float32 channel: `partial` (float64 `block` [C, *spatial], the region plus `halo`
    # edge-replicated pixels per side of every spatial axis, to `partial` [K]) summed over the regions in float64, then
    # `finish` (`total` [K] to the 0-d `statistic`), two graphs beside the program.
    "case_statistic": (
        {"halo": {"type": "integer", "minimum": 0}, "partial": _STRING, "finish": _STRING},
        ["halo", "partial", "finish"],
    ),
    "inverse": (
        {
            "of": _STRING,
            "interpolation": _INTERPOLATION,
            "vector_field": _BOOLEAN,
            "fill": _FILL,
            # The grid rule of the resample undone and the spacing it asked for.
            "grid": {"enum": list(GRID_RULES)},
            "spacing": _array(_NUMBER),
        },
        ["of"],
    ),
}

#: Op name -> (the keys a program step of it carries beside ``in`` and ``out``, the ones it must). A program
#: step reads buffers and writes one: the copies' fold, a mask, a hoisted tail op.
BODY_OPS: dict[str, tuple[dict[str, Any], list[str]]] = {
    "mean": ({}, []),
    "median": ({}, []),
    "median_lower": ({}, []),
    "vote": ({}, []),
    "concat": ({}, []),
    "merge_labels": ({"classes": _array(_INTEGER)}, ["classes"]),
    # A voxel-local reduction of the app's own, run by its extension.
    "extension_reduce": ({"class": _STRING, "dtype": _STRING}, ["class"]),
    # A class of the app's own reading the whole volume, run by its extension on the program's first buffer with the
    # case's groups it reads as the others: the end of an output chain from its first stage reading one.
    "extension": (
        {
            "class": _STRING,
            "params": {"type": "object"},
            "dtype": _STRING,
            "whole": _BOOLEAN,
            "groups": _array(_STRING),
        },
        ["class", "params", "whole"],
    ),
    # Aligned on the origin, the align, the spacing and the fill of the resample undone onto the reference buffer.
    "resample_linear": ({"align": _ALIGN, "spacing": _array(_NUMBER), "fill": _FILL}, []),
    "resample_nearest": ({"align": _ALIGN, "spacing": _array(_NUMBER), "fill": _FILL}, []),
    "resample_cubic": ({"align": _ALIGN, "spacing": _array(_NUMBER), "fill": _FILL}, []),
    "softmax": ({}, []),
    "argmax": ({}, []),
    "cast": ({"dtype": _STRING, "round": _BOOLEAN}, ["dtype"]),
    # A copy's models' average put back in its range, before the cast konfai runs on that average.
    "unnormalize": CHAIN_OPS["unnormalize"],
    "mask": ({"value_outside": _NUMBER}, ["value_outside"]),
    "dilate": ({"radius": _INTEGER}, ["radius"]),
    # A copy's Padding undone past the reduction, its margins taken back.
    "pad": ({"padding": _array(_INTEGER), "mode": _STRING}, ["padding", "mode"]),
    # A step of the models' input chain undone past the reduction, replaying what it recorded on the case (an app's
    # own class with what it measured), onto the grid it read.
    "inverse": CHAIN_OPS["inverse"],
}


_LABELS = {"type": ["array", "null"], "items": _INTEGER}

#: Criterion name -> (the keys an evaluation's criterion of it carries beside its ``key``, ``maximize`` and
#: ``metric``, the ones it must): the criteria ``konfai.portable_evaluation.CRITERIA`` compiles.
CRITERIA: dict[str, tuple[dict[str, Any], list[str]]] = {
    "dice": (
        {"labels": _LABELS, "map": {"$ref": "#/$defs/destination"}},
        ["labels"],
    ),
    "mae": ({"reduction": {"enum": ["mean", "sum"]}, "map": {"$ref": "#/$defs/destination"}}, ["reduction"]),
    "psnr": ({"dynamic_range": _NUMBER}, ["dynamic_range"]),
    "mean": ({}, []),
    # A label map's per-label scores against the reference's: overlap from Dice's sums, surfaces in mm.
    **{metric: ({"labels": _LABELS}, ["labels"]) for metric in ("jaccard", "volume_difference", "hd95", "assd")},
    "surface_dice": ({"labels": _LABELS, "tolerance": _NUMBER}, ["labels", "tolerance"]),
    # Two images' agreement: mutual information over a joint histogram, global and local correlation.
    "nmi": ({"bins": _INTEGER, "output_range": _array(_NUMBER), "target_range": _array(_NUMBER)}, ["bins"]),
    "ncc": ({}, []),
    "lncc": ({"kernel": _INTEGER}, ["kernel"]),
    # A displacement field's own statistics, read with its geometry.
    **{metric: ({}, []) for metric in ("jacobian_folding", "jacobian_min", "jacobian_log_std", "bending_energy")},
    "displacement": ({"statistic": {"enum": ["mean", "p95", "max"]}}, ["statistic"]),
    # The distance between paired landmarks: each landmark's, and their mean, or a percentile of them.
    "tre": ({"percentile": _NUMBER}, []),
    # The q quantile of the output's finite values.
    "quantile": ({"q": _NUMBER}, ["q"]),
    # How far an ensemble's members put each landmark from each other, and whether that spread ranks its error.
    "point_spread": ({}, []),
    "spread_calibration": ({}, []),
    # The distance between the output's and the target's vectors, where both are finite.
    "point_distance": ({"statistic": {"enum": ["mean", "p95", "max"]}}, ["statistic"]),
    # A criterion of the app's own, measured by its extension voxel by voxel.
    "extension": ({"class": _STRING, "params": {"type": "object"}}, ["class", "params"]),
    "ssim": ({"dynamic_range": _NUMBER}, ["dynamic_range"]),
    "sam_perceptual": (
        {
            "model": _STRING,
            "tile": _array(_INTEGER),
            "layers": _array({"type": "array", "items": _INTEGER, "minItems": 2, "maxItems": 2}),
            "weights": _array(_NUMBER),
        },
        ["model", "tile", "layers", "weights"],
    ),
    # konfai-impact's configuration, as the compiler writes it: one model and the layers it weighs.
    "impact_reg": (
        {
            "impact": _object(
                {
                    "models": {
                        "type": "object",
                        "additionalProperties": _object(
                            {
                                "ref": _STRING,
                                "layers_mask": {"type": "string", "pattern": "^[01]+$"},
                                "layers_weight": _array(_NUMBER),
                                "distance": {"enum": ["L1", "L2"]},
                                "direction": {"type": "boolean"},
                            },
                            ["ref", "layers_mask", "layers_weight", "distance", "direction"],
                        ),
                    },
                    "mode": {"const": "Jacobian"},
                    "normalize": {"type": "boolean"},
                },
                ["models", "mode", "normalize"],
            ),
            "activations": _NUMBER,
        },
        ["impact", "activations"],
    ),
}


def _step(op: str, spec: tuple[dict[str, Any], list[str]], fixed: dict[str, Any]) -> dict[str, Any]:
    properties, required = spec
    step = _object({"op": {"const": op}, **fixed, **properties}, ["op", *fixed, *required])
    if op == "crop":  # a window around the prompts names its shape
        step["dependentRequired"] = {"points_group": ["shape"]}
    return step


def program_schema() -> dict[str, Any]:
    """The contract, as a JSON Schema whose ``$defs`` name every part a test may validate on its own."""
    location = {"root": _STRING, "format": _STRING, "store": _STRING}
    criterion = {"key": _STRING, "maximize": _BOOLEAN}
    buffers = {"in": _array(_STRING), "out": _STRING}
    model_step = _object(
        {
            "model": _STRING,
            "in": {"type": ["string", "array"], "items": _STRING},
            "out": _STRING,
            "manifest": _ref("manifest"),
        },
        ["model", "in", "out", "manifest"],
    )
    chain_object = _object(
        {
            "group_src": _STRING,
            "group_dest": _STRING,
            "steps": _ref("chain"),
            "write": _ref("destination"),
            "reduce": _object(
                {
                    "operator": {"enum": ["mean", "std", "median", "vote", "concat"]},
                    "output": _STRING,
                    "grid": _STRING,
                    "grid_tolerance": _NUMBER,
                    "post": _ref("chain"),
                },
                ["operator", "output", "grid", "grid_tolerance", "post"],
            ),
            "expand": _object(
                {
                    "seed": _INTEGER,
                    "entries": {"type": "object", "additionalProperties": _array(_STRING)},
                    "post": _ref("chain"),
                },
                ["seed", "entries", "post"],
            ),
        },
        ["group_src", "group_dest", "steps", "write"],
    )
    defs: dict[str, Any] = {
        "source": _object(location, ["root", "format"]),
        "destination": _object(
            {**location, "group": _STRING, "entry_suffixes": _array(_STRING)},
            ["root", "format", "group", "entry_suffixes"],
        ),
        "reference": _object(
            {
                "entry": _STRING,
                "datasets": _array(_object({**location, "group": _STRING}, ["root", "format", "group"])),
            },
            ["entry", "datasets"],
        ),
        "stored_transforms": _object(
            {
                "groups": _array(_object({"group": _STRING, "invert": _BOOLEAN}, ["group", "invert"])),
                "datasets": _array(_ref("source")),
            },
            ["groups", "datasets"],
        ),
        "chain_step": {"oneOf": [_step(op, spec, {}) for op, spec in CHAIN_OPS.items()]},
        "chain": _array(_ref("chain_step")),
        "channels": _object(
            {"name": _STRING, "group": _STRING, "channels": _INTEGER, "dtype": {"const": "f32"}},
            ["name", "group", "channels", "dtype"],
        ),
        "patch": _object(
            {
                "size": _array(_INTEGER),
                # null keeps konfai's own case-dependent overlap and last-patch assignment.
                "overlap": {"type": ["array", "null"], "items": _INTEGER},
                "dim": _INTEGER,
                "extend_slice": _INTEGER,
                "pad_value": _PAD,
                # Where the windows of an axis sit (konfai's Patch.placement).
                "placement": {"enum": ["pad", "end", "spread"]},
                # The unrounded step between windows, per axis, that placements end and spread walk
                # (`resolve_overlap(step=True)`); absent under pad, whose step is `size - overlap`.
                "stride": _array(_NUMBER),
                "batch": _INTEGER,
            },
            ["size", "overlap", "dim", "extend_slice", "pad_value", "placement"],
        ),
        "read": _object(
            {"group": _STRING, "channels": _INTEGER, "preprocessing": _ref("chain")},
            ["group", "channels", "preprocessing"],
        ),
        "manifest": _object(
            {
                "konfai_edge_manifest": {"enum": [MANIFEST_VERSION, FLOAT16_BLEND_VERSION, FORWARD_VERSION]},
                "model": _STRING,
                # A forward of the app's extension, by the Model's classpath, in place of one graph: the graphs it
                # calls, by module path, and the value the output it writes a box of is allocated at.
                # The forward of the app's own: its class, the arguments konfai binds it with, the sub-network each
                # module path it calls names, the value its output is allocated at.
                "forward": _object(
                    {
                        "class": _STRING,
                        "params": {"type": "object"},
                        "graphs": {"type": "object", "additionalProperties": _STRING},
                        "fill": _NUMBER,
                        "manual_seed": _INTEGER,
                    },
                    ["class", "params", "graphs", "manual_seed"],
                ),
                "opset": _INTEGER,
                "output_module": _STRING,
                "input": _ref("channels"),
                "output": _ref("channels"),
                "patch": _ref("patch"),
                "geometry": _object({"mode": {"const": "preserve_from_input"}}, ["mode"]),
                "preprocessing": _ref("chain"),
                "postprocessing": _ref("chain"),
                # A blend of the runtime's, or a patch combine of the app's extension by its classpath.
                "blend": _STRING,
                "accumulation_dtype": {"enum": ["float32", "float16"]},
                # What an extension's patch combine hands the output chain.
                "blended": _object(
                    {"channels": _INTEGER, "dtype": _STRING, "params": {"type": "object"}}, ["channels", "dtype"]
                ),
                "reads": _array(_ref("read")),
            },
            ["konfai_edge_manifest", "opset", "output_module", "input", "output", "patch", "geometry"],
        )
        | {"anyOf": [{"required": ["model"]}, {"required": ["forward"]}]},
        "program_step": {"oneOf": [model_step, *(_step(op, spec, buffers) for op, spec in BODY_OPS.items())]},
        "program": _object(
            {
                "steps": _array(_ref("program_step")),
                "output": _STRING,
                # The buffer of one float32 channel per copy, konfai's InferenceStack.
                "stack": _STRING,
                # Each copy's buffer -> its checkpoint and its test-time pass, what a run selects by.
                "members": {
                    "type": "object",
                    "additionalProperties": _object({"checkpoint": _STRING, "pass": _INTEGER}, ["checkpoint", "pass"]),
                },
                # A model a step names -> the models it is the average of, patch by patch, each with its checkpoint.
                "averaged": {
                    "type": "object",
                    "additionalProperties": _array(
                        _object({"model": _STRING, "checkpoint": _STRING}, ["model", "checkpoint"])
                    ),
                },
                # An averaged model -> the model its mean goes through before the blend: what a Fold enters a patch as.
                "enter": {"type": "object", "additionalProperties": _STRING},
            },
            ["steps", "output"],
        ),
        "transform": _object(
            {
                "konfai_edge_transform": {"const": TRANSFORM_PROGRAM_VERSION},
                "name": _STRING,
                "memory_budget": {"type": ["integer", "null"]},
                "on_fallback": {"enum": ["allow", "warn", "error"]},
                "sources": _array(_ref("source")),
                "cases": _array(_STRING),
                "chains": _array(chain_object),
            },
            ["konfai_edge_transform", "name", "memory_budget", "on_fallback", "sources", "cases", "chains"],
        ),
        "criterion": {
            "oneOf": [
                _object({**criterion, "metric": {"const": metric}, **fields}, ["key", "maximize", "metric", *required])
                for metric, (fields, required) in CRITERIA.items()
            ]
        },
        "evaluation": _object(
            {
                "konfai_edge_evaluation": {"const": EVALUATION_PROGRAM_VERSION},
                "name": _STRING,
                "memory_budget": {"type": ["integer", "null"]},
                "sources": _array(_ref("source")),
                "cases": _array(_STRING),
                "evaluations": _STRING,
                "groups": _array(
                    _object(
                        {
                            "group_src": _STRING,
                            "group_dest": _STRING,
                            "steps": _array(
                                {
                                    "oneOf": [
                                        _ref("chain_step"),
                                        # Where konfai's Statistics records the volume's minimum and maximum.
                                        _object({"op": {"const": "statistics"}}, ["op"]),
                                        # A KonfAIInference: the nested app's model on the whole volume, or on
                                        # each channel as a case of its own.
                                        _object(
                                            {"model": _STRING, "manifest": _ref("manifest"), "per_channel": _BOOLEAN},
                                            ["model", "manifest"],
                                        ),
                                    ]
                                }
                            ),
                        },
                        ["group_src", "group_dest", "steps"],
                    )
                ),
                "models": {"type": "object", "additionalProperties": _STRING},
                # The checkpoint each model's weights are read from, by its id: a file beside the app's app.json, or
                # `<repo>@<commit>:<path>`, a file of another Hugging Face repository at the commit compiled against.
                "checkpoints": {"type": "object", "additionalProperties": _STRING},
                # The app's extension of KonfAI Edge, a WebAssembly module beside the program.
                "extension": _STRING,
                "metrics": _array(
                    _object(
                        {"output": _STRING, "targets": _array(_STRING), "criteria": _array(_ref("criterion"))},
                        ["output", "targets", "criteria"],
                    )
                ),
            },
            [
                "konfai_edge_evaluation",
                "name",
                "memory_budget",
                "sources",
                "cases",
                "evaluations",
                "groups",
                "models",
                "checkpoints",
                "metrics",
            ],
        ),
        "prediction": _object(
            {
                "konfai_edge_prediction": {"const": PREDICTION_PROGRAM_VERSION},
                "name": _STRING,
                "memory_budget": {"type": ["integer", "null"]},
                "autocast": {"type": "boolean"},
                "sources": _array(_ref("source")),
                "cases": _array(_STRING),
                "input_group": {"type": ["string", "array"], "items": _STRING},
                "models": {"type": "object", "additionalProperties": _STRING},
                # The checkpoint each model's weights are read from, by its id: a file beside the app's app.json, or
                # `<repo>@<commit>:<path>`, a file of another Hugging Face repository at the commit compiled against.
                "checkpoints": {"type": "object", "additionalProperties": _STRING},
                # The app's extension of KonfAI Edge, a WebAssembly module beside the program.
                "extension": _STRING,
                # A session's: each input group a case not handed it reads from the outputs the session keeps.
                "from_output": {"type": "object", "additionalProperties": _STRING},
                "outputs": _array(
                    _object(
                        {
                            "program": _ref("program"),
                            "write": _ref("destination"),
                            "stack": _ref("destination"),
                            # A session keeps it for the case's next run and does not return it.
                            "state": {"const": True},
                        },
                        ["program", "write"],
                    )
                ),
            },
            [
                "konfai_edge_prediction",
                "name",
                "memory_budget",
                "sources",
                "cases",
                "input_group",
                "models",
                "checkpoints",
                "outputs",
            ],
        ),
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "KonfAI portable programs",
        "description": "A TRANSFORM program, a PREDICTION program, an EVALUATION program, a bundle's assembled program"
        " or one model's manifest, as konfai.portable emits them and the portable runtime reads them.",
        "oneOf": [_ref("transform"), _ref("prediction"), _ref("evaluation"), _ref("program"), _ref("manifest")],
        "$defs": defs,
    }


def write_program_schema(path: str | Path) -> Path:
    """Write the schema to ``path``, the runtime's committed copy, and return it."""
    target = Path(path)
    target.write_text(json.dumps(program_schema(), indent=2) + "\n")
    return target


if __name__ == "__main__":
    print(write_program_schema(sys.argv[1]))
