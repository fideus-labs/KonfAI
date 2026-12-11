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

"""The EVALUATION half of the portable-runtime contract: an ``Evaluation.yml`` compiled into the program the
portable runtime runs, the groups each case is read into, the chains they run and the metrics scored between
them, keyed and written as :class:`konfai.evaluator.Statistics` writes them.

A metric outside :data:`CRITERIA` has no portable form and is refused by name. ``SAM_Perceptual`` carries its
network as an ONNX graph written beside the program, ``IMPACTReg`` the configuration of konfai-impact, the IMPACT
loss of the Rust engines, which bakes its networks; a ``KonfAIInference`` stage runs the nested app's model, which
``nested_exporter`` resolves (konfai-apps).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from konfai.portable import (
    _CHAIN_OPS,
    EVALUATION_GRAPHS,
    _admitted,
    _budget_bytes,
    _built,
    _chain_step,
    _destination,
    _dtype_after,
    _extension_step,
    _file_stem,
    _literal_group,
    _or_konfai,
    _portable_root,
    _probe_after,
    _publish,
    _publish_nested,
    _publishing,
    _reference,
    _stored,
    _write_target,
    base_name,
    carry_extension,
    chain_items,
    clean,
    compile_destinations,
    declared_defaults,
    is_save,
    moves_the_volume,
    own_class,
    records_only,
    refuse_a_late_crop,
    refuse_a_stage_konfai_does_not_carry,
    source_of,
    warn_unportable_keys,
    write_networks,
)
from konfai.utils.errors import ConfigError, EvaluatorError

#: The evaluation program format the portable runtime parses. Raised when a field's meaning changes.
EVALUATION_PROGRAM_VERSION = 2

_EVALUATE = "konfai EVALUATION"


def _saved(criterion: Any, output_group: str) -> dict[str, Any]:
    """Where a ``*SaveMap`` writes its per-pixel map, as konfai's ``Evaluator._write_map`` names it: the dataset the
    criterion states, the group it states or the output group; nothing for a criterion that writes none."""
    from konfai.utils.utils import split_path_spec

    spec = getattr(criterion, "dataset", None)
    if not spec:
        return {}
    root, _flag, file_format = split_path_spec(str(spec), default_format="mha")
    return {"map": _destination(_portable_root(root), file_format, criterion.group or output_group)}


def _dice(criterion: Any, output_group: str, out: Path) -> dict[str, Any]:
    return _labelled("dice")(criterion, output_group, out) | _saved(criterion, output_group)


def _labelled(metric: str) -> Callable[[Any, str, Path], dict[str, Any]]:
    """A per-label score of a label map against the reference's (``Jaccard``, ``VolumeDifference``, ``HD95``,
    ``ASSD``, ``SurfaceDice``): the metric and the labels it scores (``None``: every label the reference holds but
    the background)."""

    def compiled(criterion: Any, _output_group: str, _out: Path) -> dict[str, Any]:
        labels = criterion.labels
        return {"metric": metric, "labels": None if labels is None else [int(label) for label in labels]}

    return compiled


def _surface_dice(criterion: Any, output_group: str, out: Path) -> dict[str, Any]:
    """``SurfaceDice``: its labels and its tolerance in mm."""
    return _labelled("surface_dice")(criterion, output_group, out) | {"tolerance": float(criterion.tolerance)}


def _nmi(criterion: Any, _output_group: str, _out: Path) -> dict[str, Any]:
    """``NMI``: its bins and each range it states, which its image's bins span in place of the image's own."""
    ranges = {"output_range": criterion.output_range, "target_range": criterion.target_range}
    stated = {key: [float(bound) for bound in value] for key, value in ranges.items() if value is not None}
    return {"metric": "nmi", "bins": criterion.bins} | stated


def _plain(metric: str) -> Callable[[Any, str, Path], dict[str, Any]]:
    """A criterion with nothing to set (a displacement field's statistic among them): the metric alone."""
    return lambda _criterion, _output_group, _out: {"metric": metric}


def _jacobian_log_std(criterion: Any, _output_group: str, _out: Path) -> dict[str, Any]:
    """``JacobianLogStd`` over the whole field: the portable runtime adds no offset and leaves no margin out."""
    if criterion.offset or criterion.margin:
        raise EvaluatorError(
            f"JacobianLogStd with offset {criterion.offset} and margin {criterion.margin}: the portable runtime takes"
            " the log of the determinant itself, over the whole field.",
            _or_konfai("Drop offset and margin", _EVALUATE),
        )
    return {"metric": "jacobian_log_std"}


def _transform_to_field(_group_dest: str, params: dict[str, Any], datasets: list[str] | None) -> dict[str, Any]:
    """konfai's ``TransformToField``: the case's transform of ``group`` as a displacement field, a stored field as it
    is, any other transform sampled on the grid of ``reference_group``, both looked up in the evaluation's datasets as
    a ``Resample`` looks its stored transforms and its reference up."""
    from konfai.data.transform import TransformToField

    stage = TransformToField(**{key: clean(value) for key, value in (params or {}).items()})
    stored = _stored({"transforms": {stage.group: False}}, datasets)
    if stage.reference_group is None:  # a stored field needs none; a transform without a grid is refused by the run
        return {"op": "transform_to_field", **stored}
    reference = _reference({"reference_group": stage.reference_group}, "{case}", datasets)
    return {"op": "transform_to_field", **stored, "reference": reference}


def _transform_points(group_dest: str, params: dict[str, Any], datasets: list[str] | None) -> dict[str, Any]:
    """konfai's ``TransformPoints``: the case's points pushed through its stored transforms, looked up in the
    evaluation's datasets as a ``Resample`` looks them up, the last declared applied first."""
    transforms = clean((params or {}).get("transforms"))
    if not transforms or datasets is None:
        raise EvaluatorError(
            f"'TransformPoints' of group '{group_dest}' names no transform, or this evaluation names no dataset.",
            _or_konfai("Name a group and whether to invert it: transforms: {Volume_0: false}", _EVALUATE),
        )
    return {"op": "transform_points", **_stored({"transforms": transforms}, datasets)}


def _tre(criterion: Any, _output_group: str, _out: Path) -> dict[str, Any]:
    """``TRE``: each landmark's distance and their mean, or the percentile it states of them."""
    percentile = criterion.percentile
    return {"metric": "tre"} | ({"percentile": float(percentile)} if percentile is not None else {})


def _mae(criterion: Any, output_group: str, _out: Path) -> dict[str, Any]:
    if criterion._reduction not in ("mean", "sum"):
        raise EvaluatorError(
            f"MAE with reduction '{criterion._reduction}' reports a map, not a value, and the portable runtime"
            " scores 'mean' and 'sum'.",
            _or_konfai("Use reduction: mean", _EVALUATE),
        )
    return {"metric": "mae", "reduction": criterion._reduction} | _saved(criterion, output_group)


def _ranged(metric: str) -> Callable[[Any, str, Path], dict[str, Any]]:
    """``PSNR`` and ``SSIM``: the metric and the dynamic range it is scored over."""
    return lambda criterion, _output_group, _out: {"metric": metric, "dynamic_range": float(criterion._dynamic_range)}


def _sam_perceptual(criterion: Any, _output_group: str, out: Path) -> dict[str, Any]:
    import torch

    feature = criterion.model
    if not isinstance(criterion.loss, torch.nn.L1Loss) or feature.denormalize or feature.in_channels != 3:
        raise EvaluatorError(
            "SAM_Perceptual with another distance, a denormalized input or another channel count than konfai's own"
            " has no portable graph.",
            _or_konfai("Use SAM_Perceptual as konfai builds it", _EVALUATE),
        )
    if feature.tuned is None:
        raise EvaluatorError(
            "SAM_Perceptual with train: true scores with the raw extractor, whose repository publishes no"
            " .safetensors for a portable program to read.",
            _or_konfai("Score with train: false, the metric-tuned weights", _EVALUATE),
        )
    tile = [int(size) for size in feature.shape]
    model = _file_stem(f"sam_perceptual_{Path(criterion.model_ref).with_suffix('')}")
    layers = export_sam_perceptual(feature, tile, out / f"{model}.onnx")
    return {
        "metric": "sam_perceptual",
        "model": model,
        # the weights its graph is made of, at the commit read: the program's checkpoints take it
        "checkpoint": criterion.checkpoint,
        "tile": tile,
        "layers": layers,
        "weights": [float(w) for w in feature.weights],
    }


def _impact_reg(criterion: Any, _output_group: str, _out: Path) -> dict[str, Any]:
    """``IMPACTReg`` as konfai-impact's configuration: its model and the layers it weighs, compared by its loss's
    distance on each layer's own grid (mode Jacobian), the network handed no direction, as konfai runs it."""
    import torch

    from konfai.metric.measure.impact import MODELS_REPO

    feature = criterion.model
    distance = {torch.nn.MSELoss: "L2", torch.nn.L1Loss: "L1"}.get(type(criterion.loss))
    if (
        distance is None
        or criterion.loss.reduction != "mean"
        or criterion.pca
        or feature.shape is not None
        or feature.dim != 3
        or feature.in_channels != 1
        or feature.denormalize
    ):
        raise EvaluatorError(
            "IMPACTReg with a distance, a PCA, a tile, a 2-D or multi-channel network, or a loss other than an L1 or"
            " MSE mean has no portable form.",
            _or_konfai("Score the whole volume with loss torch:nn:MSELoss or torch:nn:L1Loss", _EVALUATE),
        )
    weights = [float(weight) for weight in feature.weights]
    model = {
        "ref": f"{MODELS_REPO}:{criterion.model_name}",
        "layers_mask": "".join("1" if weight else "0" for weight in weights).rstrip("0"),
        "layers_weight": [weight for weight in weights if weight],
        "distance": distance,
        "direction": False,
    }
    return {
        "metric": "impact_reg",
        "impact": {"models": {"0": model}, "mode": "Jacobian", "normalize": False},
        "activations": impact_reg_activations(feature.model_path, weights),
    }


#: Criterion class -> the step it compiles to. A subclass compiles as the class it extends (``DiceSaveMap`` is a
#: ``Dice`` that writes its map), matched exactly so a criterion of the caller's own is refused, not approximated.
CRITERIA: dict[str, Callable[[Any, str, Path], dict[str, Any]]] = {
    "Dice": _dice,
    "DiceSaveMap": _dice,
    "MAE": _mae,
    "MAESaveMap": _mae,
    "PSNR": _ranged("psnr"),
    "SSIM": _ranged("ssim"),
    "SAM_Perceptual": _sam_perceptual,
    "IMPACTReg": _impact_reg,
    "Mean": _plain("mean"),
    "Jaccard": _labelled("jaccard"),
    "VolumeDifference": _labelled("volume_difference"),
    "HD95": _labelled("hd95"),
    "ASSD": _labelled("assd"),
    "SurfaceDice": _surface_dice,
    "NMI": _nmi,
    "NCC": _plain("ncc"),
    "JacobianFolding": _plain("jacobian_folding"),
    "JacobianMin": _plain("jacobian_min"),
    "JacobianLogStd": _jacobian_log_std,
    "BendingEnergy": _plain("bending_energy"),
    "Displacement": lambda criterion, _output_group, _out: {
        "metric": "displacement",
        "statistic": criterion.statistic.removeprefix("displacement_"),
    },
    "PointDistance": lambda criterion, _output_group, _out: {
        "metric": "point_distance",
        "statistic": criterion.statistic,
    },
    "TRE": _tre,
    "Quantile": lambda criterion, _output_group, _out: {"metric": "quantile", "q": criterion.q},
    "PointSpread": _plain("point_spread"),
    "SpreadCalibration": _plain("spread_calibration"),
    "LNCC": lambda criterion, _output_group, _out: {"metric": "lncc", "kernel": criterion.kernel},
}
#: What a criterion's portable form carries when it is made by running the criterion (a network exported, its
#: activations counted): KonfAI Edge, which runs none, reads that form from the app's networks file.
_MADE_BY_RUNNING = {"model", "activations"}

#: The stages an evaluation chain reads a case's stored transforms through, by the compiler of each.
_TRANSFORM_STAGES: dict[str, Callable[[str, dict[str, Any], list[str] | None], dict[str, Any]]] = {
    "TransformToField": _transform_to_field,
    "TransformPoints": _transform_points,
}

#: The folds over a stack's members (``konfai.data.transform.ensemble``) an uncertainty chain runs, by the op each
#: compiles to: the stack's member count read off its header at run time (``konfai_members``, one channel a member
#: without it), one member's channels out.
_MEMBER_FOLDS: dict[str, str] = {
    "Variance": "variance",
    "StandardDeviation": "standard_deviation",
    "SegmentationDisagreement": "segmentation_disagreement",
}


def _criterion(
    criterion: Any, key: str, output_group: str, out: Path, own: tuple[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """One criterion as the runtime scores it, under the key konfai records it by. ``own`` is the classpath and the
    keys the config binds a criterion of the app's own with, where the app carries its extension of KonfAI Edge:
    the extension measures it."""
    name = type(criterion).__name__
    recorded = {"key": key, "maximize": bool(getattr(criterion, "maximize", False))}
    if own is not None:
        return recorded | {"metric": "extension", "class": own[0], "params": own[1]}
    if type(criterion).__module__.split(".")[0] != "konfai" or name not in CRITERIA:
        raise EvaluatorError(
            f"Criterion '{name}' has no portable form, so this evaluation cannot run outside Python.",
            f"Portable criteria are: {', '.join(sorted(CRITERIA))}, and a criterion of the app's own with its"
            f" extension of KonfAI Edge (extension=...). {_or_konfai('Score it', _EVALUATE)}",
        )
    return recorded | CRITERIA[name](criterion, output_group, out)


def _refuse_a_prompt_stage(name: str, group_dest: str, step: dict[str, Any]) -> None:
    """A stage of the prompts (a ``PointsOnGrid``, a ``DrawPrompts``, a ``Crop`` around ``points`` or pasted ``onto``
    a group) reads groups beside the case, and the runtime hands an evaluation chain the group it prepares, with
    only what a ``Resample`` reads beside it: its reference's grid and its stored transforms."""
    if step["op"] != "points_on_grid" and not step.keys() & {"points_group", "onto_group"}:
        return
    keys = ("reference_group", "points_group", "previous_group", "onto_group")
    groups = " and ".join(f"'{step[key]}'" for key in keys if key in step)
    raise EvaluatorError(
        f"Transform '{name}' of group '{group_dest}' reads {groups} beside the case, and the portable runtime hands"
        " an evaluation chain no group but the one it prepares.",
        _or_konfai("Prepare the group with a TRANSFORM first", _EVALUATE),
    )


def _group_steps(
    group_dest: str,
    chain: Any,
    out: Path,
    nested: dict[str, dict[str, Any]],
    nested_exporter: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None,
    extension: bool = False,
    held: tuple[int, int, int | None] = (1, 3, None),
    datasets: list[str] | None = None,
) -> list[dict[str, Any]]:
    """A ``groups_dest`` chain as the steps the runtime runs on the case it reads: the chain ops, a ``statistics``
    where konfai's ``Statistics`` records the volume's on the case, a model step for a ``KonfAIInference``, the
    nested app's model exported once however many groups run it, and a ``save`` where a ``Save`` writes what
    reaches it (konfai reads that entry back on a later run in place of the stages before it; the runtime runs
    them again). A class of the app's own is probed on what the steps before it make of ``held``, the case's
    channels, spatial rank and stacked members. ``datasets`` are the evaluation's ``dataset_filenames``, where a
    ``Resample`` looks its reference image and its stored transforms up (a registration's moving image, pulled onto
    the fixed one through the transform it is scored by)."""
    steps: list[dict[str, Any]] = []
    moved = None  # the first stage that may move the grid or the values a Crop finds its box in
    for name, params in chain_items(chain):
        stage = base_name(name)
        if stage == "Statistics":
            steps.append({"op": "statistics"})
        elif stage == "KonfAIInference":
            steps.append(_inference(group_dest, params, out, nested, nested_exporter))
            moved = moved or name
        elif is_save(name):
            steps.append(_admitted({"op": "save", "destination": _write_target(name, params, group_dest)}))
        elif stage in _TRANSFORM_STAGES:
            steps.append(_admitted(_TRANSFORM_STAGES[stage](group_dest, params, datasets)))
            moved = moved or name
        elif stage in _MEMBER_FOLDS:
            if stage == "SegmentationDisagreement" and clean((params or {}).get("ignore_background")):
                raise EvaluatorError(
                    f"SegmentationDisagreement of group '{group_dest}' ignores the background, and the portable"
                    " runtime counts every label.",
                    _or_konfai("Drop ignore_background", _EVALUATE),
                )
            steps.append(_admitted({"op": _MEMBER_FOLDS[stage]}))
        elif extension and ":" in stage and not records_only(name):
            probe = _probe_after(held[1], lambda: held[0], members=held[2])(steps, None)
            # The dtype the steps before it set, or the stored one, which only the run knows.
            steps.append(_extension_step(name, params, probe, handed=_dtype_after(steps, None)))
            moved = moved or name
        elif not records_only(name):
            refuse_a_stage_konfai_does_not_carry(name, EvaluatorError)
            if stage not in _CHAIN_OPS:
                raise EvaluatorError(
                    f"Transform '{name}' of group '{group_dest}' has no portable runtime op.",
                    f"Portable stages are: {', '.join(sorted(_CHAIN_OPS))}. {_or_konfai('Run it', _EVALUATE)}",
                )
            refuse_a_late_crop(name, moved, EvaluatorError, _EVALUATE, params)
            step = _admitted(_chain_step(stage, params, datasets))
            _refuse_a_prompt_stage(name, group_dest, step)
            moved = moved or (name if moves_the_volume(step) else None)
            steps.append(step)
    return steps


def _inference(
    group_dest: str,
    params: dict[str, Any],
    out: Path,
    nested: dict[str, dict[str, Any]],
    nested_exporter: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None,
) -> dict[str, Any]:
    """A ``KonfAIInference`` as one model step: its app's model, exported on its first use, run on each channel
    as a case of its own when it runs ``per_channel``, the outputs stacked as channels."""
    if clean(params.get("number_of_tta")) or clean(params.get("config_overrides")):
        raise EvaluatorError(
            f"The KonfAIInference of group '{group_dest}' runs with test-time copies or with config overrides, and"
            " the portable runtime nests one plain model.",
            _or_konfai("Drop number_of_tta and config_overrides", _EVALUATE),
        )
    key = json.dumps({k: clean(v) for k, v in params.items()}, sort_keys=True)
    if key not in nested:
        if nested_exporter is None:
            raise ConfigError(
                f"Group '{group_dest}' is produced by a nested app, which this compiler does not resolve.",
                "Pass nested_exporter=konfai_apps.bundle.export_nested_model, which resolves an app reference.",
            )
        # One artifact per nested configuration: a group whose chain runs two apps names the second after the first.
        taken = {entry["id"] for entry in nested.values()}
        # Its graph lands beside the prediction's, none of which takes this prefix.
        prefix = f"{EVALUATION_GRAPHS}{group_dest}"
        names = (prefix, *(f"{prefix}_{i}" for i in range(2, len(taken) + 2)))
        nested[key] = nested_exporter(next(name for name in names if name not in taken), params, out)
    step = {"model": nested[key]["id"], "manifest": nested[key]["manifest"]}
    step |= {"per_channel": True} if clean(params.get("per_channel")) else {}
    _publish_nested(params, nested[key], step)
    return step


def _first_case(dataset: Any, group: str) -> tuple[int, int, int | None]:
    """What the first case holds in ``group``, read off its header: its channels, spatial rank and the members its
    header counts in its stack (``None``: konfai counts one a channel of what a fold of them is handed); one channel
    of a 3D volume where no dataset of the run holds it (a group a nested model makes)."""
    from konfai.data.transform.ensemble import MEMBERS_ATTRIBUTE

    entry = _first_entry(dataset, group)
    if entry is None:
        return 1, 3, None
    shape, attribute = entry
    members = int(float(attribute[MEMBERS_ATTRIBUTE])) if MEMBERS_ATTRIBUTE in attribute else None
    return int(shape[0]), len(shape) - 1, members


def _first_entry(dataset: Any, group: str) -> tuple[list[int], Any] | None:
    """The first case's ``(shape, header)`` in ``group``; ``None`` where no dataset of the run holds it."""
    name = next(iter(dataset.case_names), None)
    holder = next((held for held in dataset.datasets.values() if held.is_dataset_exist(group, name)), None)
    return None if name is None or holder is None else holder.get_infos(group, name)


def _held(dataset: Any, group: str, chain: Any) -> tuple[int, int, int | None]:
    """What ``chain`` is handed of ``group`` (:func:`_first_case`), at the rank of the grid its ``TransformToField``
    samples the case's transform on (a transform stored as text reads as its parameters, of no spatial rank), a
    stored field, passed on as it is, or one without a reference at its own."""
    from konfai.data.transform import TransformToField
    from konfai.utils.dataset.attribute import is_displacement_entry

    channels, rank, members = _first_case(dataset, group)
    for name, params in chain_items(chain):
        if base_name(name) == "TransformToField":
            stage = TransformToField(**{key: clean(value) for key, value in (params or {}).items()})
            grid = stage.reference_group
            if grid is None or ((entry := _first_entry(dataset, stage.group)) and is_displacement_entry(*entry)):
                grid = stage.group
            return channels, _first_case(dataset, grid)[1], members
    return channels, rank, members


def compile_evaluation(
    evaluation_file: str | Path = Path("./Evaluation.yml"),
    evaluations_dir: str | Path = Path("./Evaluations"),
    output: str | Path = Path("./evaluation.json"),
    nested_exporter: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None = None,
    extension: str | Path | None = None,
) -> dict[str, Any]:
    """Compile an ``Evaluation.yml`` into the program the portable runtime executes, written to ``output`` with
    the ONNX of every network it runs beside it. The workflow is built first, so KonfAI's own refusals come
    before a program is written, and the criteria are read as it binds them. ``extension`` is the app's extension
    of KonfAI Edge, the WebAssembly module that measures a criterion and runs a voxel-local transform of the app's
    own; it is copied beside the program."""
    from konfai.evaluator import Evaluator, build_evaluate
    from konfai.metric.measure.regression import _JacobianStatistic
    from konfai.network.network.measure import criterion_keys

    output, extension = compile_destinations(output, extension)
    root = "Evaluator"
    with (
        _publishing() as (published, declared),
        _built(
            evaluation_file, lambda file: build_evaluate(evaluations_file=file, evaluations_dir=Path(evaluations_dir))
        ) as (built, resolved),
    ):
        evaluator = cast(Evaluator, built)
        warn_unportable_keys(resolved, root)
        section = (resolved.get(root) or {}).get("Dataset") or {}
        if clean(section.get("validation")) is not None:
            raise EvaluatorError(
                "The evaluation splits its cases into TRAIN and VALIDATION, and the portable runtime scores one split.",
                _or_konfai("Set validation: None", _EVALUATE),
            )
        read = {
            group
            for output_group, targets in evaluator.metrics.items()
            for target_group in (output_group, *targets)
            for group in target_group.split(";")
        }
        groups: list[dict[str, Any]] = []
        nested: dict[str, dict[str, Any]] = {}
        for group_src, node in (section.get("groups_src") or {}).items():
            _literal_group(group_src, EvaluatorError)
            for group_dest, spec in ((node or {}).get("groups_dest") or {}).items():
                if group_dest in read:
                    steps = _group_steps(
                        group_dest,
                        (spec or {}).get("transforms"),
                        output.parent,
                        nested,
                        nested_exporter,
                        extension is not None,
                        _held(evaluator.dataset, group_src, (spec or {}).get("transforms")),
                        [str(spec) for spec in section.get("dataset_filenames") or []],
                    )
                    groups.append({"group_src": group_src, "group_dest": group_dest, "steps": steps})
        dests = {group["group_dest"] for group in groups}
        metrics = []
        for output_group, targets in evaluator.metrics.items():
            for target_group, criteria in targets.items():
                keys = criterion_keys(output_group, target_group, (criterion.get_name() for criterion in criteria))
                # The classpath and the keys the config binds each criterion with, in the order konfai binds them.
                bound = (resolved[root]["metrics"][output_group]["targets_criterions"][target_group])[
                    "criterions_loader"
                ]
                owned = [
                    (name.split("#", 1)[0], {key: clean(value) for key, value in (params or {}).items()})
                    if extension is not None and own_class(name)
                    else None
                    for name, params in bound.items()
                ]
                compiled = [
                    _criterion(criterion, key, output_group, output.parent, own)
                    for criterion, key, own in zip(criteria, keys, owned, strict=True)
                ]
                # the runtime's own statistics: the app's extension measures a class of its own with its targets
                if target_group != "None" and any(
                    isinstance(criterion, _JacobianStatistic) and own is None
                    for criterion, own in zip(criteria, owned, strict=True)
                ):
                    raise EvaluatorError(
                        f"The Jacobian statistics of '{output_group}' are counted within the mask '{target_group}',"
                        " and the portable runtime counts them over the whole field.",
                        _or_konfai("Name the target None", _EVALUATE),
                    )
                for criterion, entry, (name, params) in zip(criteria, compiled, bound.items(), strict=True):
                    if entry.keys() & _MADE_BY_RUNNING:
                        step = {k: v for k, v in entry.items() if k != "key"} | {"name": criterion.get_name()}
                        step |= {"file": f"{entry['model']}.onnx"} if "model" in entry else {}
                        _publish(base_name(name), params, step, declared_defaults(type(criterion)))
                metrics.append(
                    {
                        "output": output_group,
                        "targets": [group for group in target_group.split(";") if group in dests],
                        "criteria": compiled,
                    }
                )
        networks = [
            criterion
            for metric in metrics
            for criterion in cast(list[dict[str, Any]], metric["criteria"])
            if "model" in criterion
        ]
        checkpoints = {model["id"]: model["checkpoint"] for model in nested.values()}
        checkpoints |= {criterion["model"]: criterion.pop("checkpoint") for criterion in networks}
        models = {model: f"{model}.onnx" for model in checkpoints}
        program = {
            "konfai_edge_evaluation": EVALUATION_PROGRAM_VERSION,
            "name": evaluator.name,
            "memory_budget": _budget_bytes(section.get("memory_budget")),
            "sources": [source_of(entry) for entry in section.get("dataset_filenames") or []],
            "cases": list(evaluator.dataset.case_names),
            "evaluations": _portable_root(evaluator.metric_path),
            "groups": groups,
            "models": models,
            "checkpoints": checkpoints,
            "metrics": metrics,
        }
    if extension is not None:
        carry_extension(extension, program, output)
    from konfai.utils.utils import owned_destination

    owned_destination(output).write_text(json.dumps(program, indent=2))
    if published or declared:
        write_networks(output, program, {"stages": published, "defaults": declared})
    return program


def compile_uncertainty(
    uncertainty_file: str | Path = Path("./Uncertainty.yml"),
    uncertainties_dir: str | Path = Path("./Uncertainties"),
    output: str | Path = Path("./uncertainty.json"),
    nested_exporter: Callable[[str, dict[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compile an app's ``Uncertainty.yml``, the EVALUATION konfai-apps runs on an inference stack (one channel per
    member), into the program the portable runtime executes: :func:`compile_evaluation` writing under
    ``Uncertainties``, as ``konfai-apps uncertainty`` does."""
    return compile_evaluation(uncertainty_file, uncertainties_dir, output, nested_exporter)


def _sam_trunk(trunk: Any, scales: list[Any], tile: list[int]) -> Any:
    """The Hiera trunk of a SAM2 TorchScript feature extractor as plain torch modules carrying its weights, each
    layer it outputs weighted channel by channel by ``scales`` (a metric-tuned checkpoint's, ``_MetricTuned``): the
    graph the network computes, bit for bit on the CPU, without its control flow."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    def linear(module: Any) -> nn.Linear:
        out_features, in_features = module.weight.shape
        layer = nn.Linear(in_features, out_features)
        layer.load_state_dict(module.state_dict())
        return layer

    def norm(module: Any) -> nn.LayerNorm:
        layer = nn.LayerNorm(module.normalized_shape, eps=module.eps)
        layer.load_state_dict(module.state_dict())
        return layer

    def partition(x: torch.Tensor, window: int) -> torch.Tensor:
        b, h, w, c = x.shape
        pad_h, pad_w = (window - h % window) % window, (window - w % window) % window
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        x = x.view(b, (h + pad_h) // window, window, (w + pad_w) // window, window, c)
        return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, window, window, c)

    def unpartition(x: torch.Tensor, window: int, padded: tuple[int, ...], hw: tuple[int, ...]) -> torch.Tensor:
        (hp, wp), (h, w) = padded, hw
        x = x.view(-1, hp // window, wp // window, window, window, x.shape[-1])
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, hp, wp, x.shape[-1])
        return x[:, :h, :w, :]

    class Block(nn.Module):
        def __init__(self, scripted: Any) -> None:
            super().__init__()
            self.norm1, self.norm2 = norm(scripted.norm1), norm(scripted.norm2)
            self.qkv, self.attn_proj = linear(scripted.attn.qkv), linear(scripted.attn.proj)
            first, second = (module for _, module in scripted.mlp.layers.named_children())
            self.mlp = nn.Sequential(linear(first), nn.GELU(), linear(second))
            self.heads, self.window = int(scripted.attn.num_heads), int(scripted.window_size)
            # A pooled block widens the channels: its shortcut is projected, then pooled.
            self.pooled = bool(scripted.pooled)
            self.stride = int(scripted.q_stride) if self.pooled else 1
            self.proj = linear(scripted.proj) if self.pooled else None

        def pool(self, x: torch.Tensor) -> torch.Tensor:
            # The trunk's q_pool, a max_pool2d(stride, stride), of the channels-last map.
            return F.max_pool2d(x.permute(0, 3, 1, 2), self.stride, self.stride).permute(0, 2, 3, 1)

        def attention(self, x: torch.Tensor) -> torch.Tensor:
            b, h, w, _ = x.shape
            q, k, v = torch.unbind(self.qkv(x).reshape(b, h * w, 3, self.heads, -1), 2)
            if self.pooled:
                q = self.pool(q.reshape(b, h, w, -1))
                h, w = q.shape[1:3]
                q = q.reshape(b, h * w, self.heads, -1)
            x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return self.attn_proj(x.transpose(1, 2).reshape(b, h, w, -1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            normed = self.norm1(x)
            shortcut = x if self.proj is None else self.pool(self.proj(normed))
            if self.window > 0:
                y = self.attention(partition(normed, self.window))
                window = self.window // self.stride
                hw = tuple(shortcut.shape[1:3])
                padded = tuple(side + (window - side % window) % window for side in hw)
                y = unpartition(y, window, padded, hw)
            else:
                y = self.attention(normed)
            x = shortcut + y
            return x + self.mlp(self.norm2(x))

    class Trunk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            embed = trunk.patch_embed.proj
            self.embed = nn.Conv2d(
                embed.in_channels, embed.out_channels, embed.kernel_size, embed.stride, embed.padding
            )
            self.embed.load_state_dict(embed.state_dict())
            grid = [side // embed.stride[0] for side in tile]
            with torch.no_grad():
                self.register_buffer("pos", trunk._get_pos_embed(*grid).detach().clone())
            self.blocks = nn.ModuleList(Block(block) for _, block in trunk.blocks.named_children())
            self.ends = [index for index, kept in enumerate(trunk.outputs) if kept]
            for i, scale in enumerate(scales):
                self.register_buffer(f"weights_{i}", scale.detach().clone())

        def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
            y = self.embed(x).permute(0, 2, 3, 1) + self.pos
            layers: list[torch.Tensor] = []
            for index, block in enumerate(self.blocks):
                y = block(y)
                if index in self.ends:
                    weights = getattr(self, f"weights_{len(layers)}")
                    layers.append(y.permute(0, 3, 1, 2) * weights.view(1, -1, 1, 1))
            return layers

    return Trunk().eval()


def sam_perceptual_graph(script: Any, scales: list[Any], tile: list[int]) -> Any:
    """The per-tile half of ``SAM_Perceptual``, whose ``script`` is the extractor and ``scales`` the channel scales of
    its metric-tuned weights (``ImpactFeatureModel.extractor``), as one torch module: the output's and the target's
    tiles, already min-max normalized by the target's statistics (``standardizeImageNet``'s first step, which the
    runtime takes in float32 as torch does), run through the trunk together, and each layer's L1 distance over the
    pixels the mask keeps at that layer's size (``_feature_mask``: nearest, an integer ratio). It returns, layer after
    layer, the distance summed along each row of each channel (``[C, H]``), then the kept pixels of each row
    (``[H]``): the runtime adds them in float64, where a float32 sum over a whole layer loses four digits (ONNX
    Runtime's ReduceSum, measured 4e-4 off the mean)."""
    import torch
    from torch import nn

    trunk = _sam_trunk(script, scales, tile)
    mean, std = (script.standardizeImageNet.mean.detach().clone(), script.standardizeImageNet.std.detach().clone())

    class Graph(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = trunk

        def forward(self, output: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            x = (torch.cat([output, target]) - mean) / std
            sums = []
            for layer in self.trunk(x):
                h, w = layer.shape[2:]
                cut = mask.reshape(1, 1, h, tile[0] // h, w, tile[1] // w)[:, :, :, :1, :, :1]
                keep = (cut.reshape(1, 1, h, w) != 0).float()
                sums += [((layer[:1] - layer[1:]).abs() * keep).sum(3).reshape(-1), keep.sum(3).reshape(-1)]
            return torch.cat(sums)

    return Graph().eval()


def export_sam_perceptual(feature: Any, tile: list[int], path: Path) -> list[list[int]]:
    """Write :func:`sam_perceptual_graph` of the network ``SAM_Perceptual``'s feature model runs as a self-contained
    ONNX file at ``path``, and return ``[channels, rows]`` of each layer it sums, in order."""
    import torch

    from konfai.export import _write_onnx

    script, scales = feature.extractor(torch.device("cpu"))
    graph = sam_perceptual_graph(script, scales, tile)
    with torch.no_grad():
        layers = [[int(layer.shape[1]), int(layer.shape[2])] for layer in graph.trunk(torch.zeros(1, 3, *tile))]
    _write_onnx(graph, tuple(torch.rand(1, 1, *tile) for _ in range(3)), path, ["output", "target", "mask"], ["layers"])
    return layers


def impact_reg_activations(model_path: str | Path, weights: list[float]) -> float:
    """The float32 values ``IMPACTReg``'s network holds per pixel of the volume at its peak, which the runtime's plan
    prices: four of its widest layer, the weighted layers of the output it keeps while it runs the target, the two
    inputs. The network is a TotalSegmentator encoder normalized by fixed CT statistics, which konfai-impact runs on
    the volume as konfai does: a network normalized by the image's own statistics would read the ones konfai records
    in the case's attributes."""
    import torch

    script = torch.jit.load(str(model_path), map_location="cpu").eval()  # nosec B614
    kept = [index for index, weight in enumerate(weights) if weight]
    normalize = getattr(script, "normalize", None)
    buffers = {} if normalize is None else dict(normalize.named_buffers())
    down = getattr(script, "down", None)
    names = [str(index) for index in range(max(kept, default=0) + 1)]
    if not kept or "mean" not in buffers or down is None or not all(hasattr(down, name) for name in names):
        raise EvaluatorError(
            f"IMPACTReg's portable form runs a TotalSegmentator encoder normalized by fixed CT statistics, and"
            f" '{model_path}' with the weights {weights} is not one.",
            _or_konfai("Use a TS/ model of VBoussot/impact-torchscript-models", _EVALUATE),
        )
    stride = [1, 1, 1]
    widest = held = 0.0
    for index, name in enumerate(names):
        block = getattr(down, name)
        for convolution in (block.Conv_0, block.Conv_1):
            stride = [a * int(b) for a, b in zip(stride, convolution.stride, strict=True)]
        per_pixel = int(block.Conv_1.weight.shape[0]) / math.prod(stride)
        widest = max(widest, per_pixel)
        if index in kept:
            held += per_pixel
    return 4 * widest + held + 2
