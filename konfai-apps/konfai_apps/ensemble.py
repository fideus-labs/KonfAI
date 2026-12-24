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

"""Ensembles of app references, ``konfai-apps infer APP#a APP#b ...``.

A member of an ensemble is one run of a model, whatever tells it from the others: a preset, a checkpoint, a TTA copy.
A reference's own checkpoints and TTA copies stay in its predictor run, which hands over its stack when it holds
several members and its output when one; each reference is a run of its own. The output is every member of every run
reduced by the combine operator (label maps, integer pixels, are voted whatever it is: a mean of labels is no label);
with ``-uncertainty`` the stack of them all is kept beside it, in the output's form where that form keeps the member
count, the members named in its journal's Session event in its order.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from konfai.data import reduction
from konfai.data.transform.ensemble import MEMBERS_ATTRIBUTE, holds_stack, member_count
from konfai.utils.dataset import DENSE_TRANSFORMS_ENV, Attribute, Dataset, entry_backend
from konfai.utils.dataset.backend import backend_for
from konfai.utils.dataset.staging import staged_entry
from konfai.utils.errors import CaseReadError
from konfai.utils.utils import environment_variable, format_token, storage_form

from .errors import AppRepositoryError

STACK = "InferenceStack"
#: The operators a reference ensemble reduces its members with.
OPERATORS: dict[str, Callable[[], reduction.Reduction]] = {
    "Mean": reduction.Mean,
    "Median": reduction.Median,
    "Vote": reduction.Vote,
}
# ponytail: a fixed slab height along the first spatial axis; size it from the memory budget if members get wide.
SLAB_PLANES = 16


def stack_file(form: str) -> str:
    """The stack's file name beside an output of ``form`` (``.ome.zarr``, ``.nii.gz``): in that form where its header
    keeps the member count (:func:`~konfai.data.transform.ensemble.holds_stack`), as MetaImage otherwise. A case's
    ``.h5`` is a transform file."""
    token = "itktransform" if form == ".h5" else format_token(form, directory=not form)
    return f"{STACK}{form if holds_stack(token) else '.mha'}"


def token_of(path: Path) -> str:
    """The format token a member file is read and written through: its own form (``nii.gz``, ``mha``), a store's
    or a transform file's backend; ``h5`` for the entry of an HDF5 store (:func:`members_of`), no file of its own."""
    if path.suffix == ".h5" and not path.exists():
        return "h5"
    backend = entry_backend(path)
    return backend if backend != "mha" else format_token(storage_form(path))


def group_of(path: Path) -> str:
    """The group a file or store holds: its name without its form (``InferenceStack`` of ``InferenceStack.ome.zarr``)."""
    form = storage_form(path)
    return path.name.removesuffix(form) if form else path.stem


def is_stack(path: Path) -> bool:
    """Whether ``path`` is an ensemble's stack, in whatever form."""
    return group_of(path) == STACK


def entry_of(path: Path, token: str | None = None) -> tuple[Dataset, str, str]:
    """``path`` (``<root>/<case>/<group>.<ext>``, a file or a store) as the dataset that holds it, its group and its
    case: ``dataset.read_image(group, case)`` reads it in whatever format it was written, whatever lies beside it."""
    dataset = Dataset(str(path.parent.parent), token or token_of(path), detect=False)
    return dataset, group_of(path), path.parent.name


def _geometry(header: Attribute) -> np.ndarray | None:
    """A member's grid as one vector (origin, spacing, direction), None for a header that has none."""
    if not all(key in header for key in ("Origin", "Spacing", "Direction")):
        return None
    return np.concatenate(
        [header.get_np_array(key).astype(float).ravel() for key in ("Origin", "Spacing", "Direction")]
    )


def members_of(run: Path) -> dict[tuple[str, str, str], tuple[Path, Path]]:
    """The members one run hands over, by (output folder, case, output name): the output's file, and where its
    members are read, its stack where the run wrote one, the output itself otherwise. ``run`` is an ``infer`` output,
    ``<run>/<train name>/<output folder>/<case>/<name>.<ext>``. An HDF5 output is one store of every case,
    ``<output folder>.h5``: each of its entries is named as if it were a file, ``<output folder>/<case>/<name>.h5``."""
    from .app import volumes

    cases: dict[Path, list[Path]] = {}
    for name, path in volumes(run).items():
        if name.count("/") == 3:
            cases.setdefault(path.parent, []).append(path)
        elif name.count("/") == 1 and path.suffix == ".h5":
            folder = path.with_suffix("")
            store = Dataset(folder, "h5")
            for group in store.get_group():
                for case in store.get_names(group):
                    cases.setdefault(folder / case, []).append(folder / case / f"{group}.h5")
    found: dict[tuple[str, str, str], tuple[Path, Path]] = {}
    for case_dir, files in cases.items():
        stack = next((path for path in files if is_stack(path)), None)
        if stack is not None and len(files) > 2:
            raise AppRepositoryError(
                f"'{case_dir}' holds {len(files) - 1} outputs and one stack,"
                " which does not say whose members it holds.",
                "Give each output a 'dataset_filename' folder of its own.",
            )
        for path in files:
            if path is stack:
                continue
            found[(case_dir.parent.name, case_dir.name, group_of(path))] = (path, stack or path)
    return found


def combine(
    sources: list[Path], operator: str, output: Path, output_token: str, stack: Path | None = None
) -> list[int]:
    """Reduce every member ``sources`` hold (an output, or a stack of several) into ``output``, written through
    ``output_token``, slab by slab along the first spatial axis; and the stack of them all into ``stack`` (beside
    ``output``) when given, in the form its name asks (:func:`stack_file`), whose header keeps the member count. Label
    maps (integer pixels) are voted whatever ``operator`` says: a mean of labels is no label. The members must share a
    grid and a channel count; the output and the stack take the first member's header. Returns each source's member
    count.

    Both are staged (``staged_entry``): an earlier run's are replaced once both are whole. An entry of an HDF5 store
    (``output_token`` ``h5``) is written into the store, which other cases share."""
    if backend_for(output_token).single_store:
        return _combine_into(sources, operator, output, output_token, stack)
    with staged_entry(output) as staged, staged_entry(stack) if stack else nullcontext() as staged_stack:
        return _combine_into(sources, operator, staged, output_token, staged_stack)


def _combine_into(sources: list[Path], operator: str, output: Path, output_token: str, stack: Path | None) -> list[int]:
    """:func:`combine`, written where it is told."""
    entries = [entry_of(path) for path in sources]
    infos = [dataset.get_infos(group, case) for dataset, group, case in entries]
    # A stack's count is in its header (every channel a member without one); an output is one member.
    counts = [member_count(*info) if group == STACK else 1 for (_, group, _), info in zip(entries, infos, strict=True)]
    channels = infos[0][0][0] // counts[0]
    spatial = list(infos[0][0][1:])
    geometry = [_geometry(header) for _, header in infos]
    for path, (shape, _), count, grid in zip(sources, infos, counts, geometry, strict=True):
        if list(shape[1:]) != spatial or shape[0] != count * channels:
            raise AppRepositoryError(
                f"'{path}' holds {count} member(s) of {shape[0] // max(count, 1)} channel(s) on {list(shape[1:])}; the"
                f" ensemble's members are {channels} channel(s) on {spatial}.",
                "Ensemble apps whose outputs match: the same outputs, on the same grid.",
            )
        if grid is not None and geometry[0] is not None and not np.allclose(grid, geometry[0], atol=1e-5):
            raise AppRepositoryError(
                f"'{path}' lies on another grid than '{sources[0]}' (origin, spacing or direction): its pixels are not"
                " the same points.",
                "Ensemble apps whose outputs match: the same outputs, on the same grid.",
            )
    header = Attribute(infos[0][1])
    if MEMBERS_ATTRIBUTE in header:
        header.pop(MEMBERS_ATTRIBUTE)
    members = sum(counts)
    reduce: reduction.Reduction | None = None
    stack_header = Attribute(header)
    stack_header[MEMBERS_ATTRIBUTE] = members
    targets = [(entry_of(output, output_token), [channels, *spatial], header)]
    if stack is not None:
        targets.append(
            (entry_of(stack, format_token(storage_form(stack))), [members * channels, *spatial], stack_header)
        )
    sinks: list[Any] = [None] * len(targets)
    buffers: list[list[np.ndarray]] = [[] for _ in targets]
    with ExitStack() as opened:  # a stream finalized on success, aborted on an error (DataStream.__exit__)
        for first in range(0, spatial[0], SLAB_PLANES):
            region = (
                slice(None),
                slice(first, min(first + SLAB_PLANES, spatial[0])),
                *(slice(None),) * (len(spatial) - 1),
            )
            rows = torch.cat(
                [
                    torch.from_numpy(np.asarray(dataset.read_data_slice(group, case, region)[0]))
                    for dataset, group, case in entries
                ]
            )
            if reduce is None:  # label maps (integer pixels) vote, whatever the operator: a mean of labels is no label
                reduce = OPERATORS[operator if rows.is_floating_point() else "Vote"]()
            reduced = reduce(list(rows.reshape(members, channels, *rows.shape[1:]))).cpu().numpy()
            for index, ((dataset, group, case), shape, attrs) in enumerate(targets):
                data = reduced if index == 0 else rows.cpu().numpy()
                if first == 0:
                    sink = dataset.open_data_stream(group, case, shape, data.dtype, attrs, list(data.shape))
                    sinks[index] = opened.enter_context(sink) if sink is not None else None
                if sinks[index] is None:
                    buffers[index].append(data)
                else:
                    sinks[index].write_slice(
                        (slice(None), slice(first, first + data.shape[1]), *(slice(None),) * (data.ndim - 2)), data
                    )
    for ((dataset, group, case), _, attrs), sink, buffer in zip(targets, sinks, buffers, strict=True):
        if sink is None:
            dataset.write(group, case, np.concatenate(buffer, axis=1), attrs)
    return counts


def infer_references(
    references: list[str],
    make_app: Callable[[str], Any],
    output: Path,
    operator: str,
    uncertainty: bool,
    overrides_of: Callable[[str], list[str] | None],
    taken: Mapping[str, int] | None = None,
    **infer: Any,
) -> None:
    """``konfai-apps infer`` of several app references as one ensemble: each reference's run (its own checkpoints
    and TTA copies in its stack), then every member reduced by ``operator`` into ``<output>/<output folder>/<case>/``,
    with the stack of them all beside it under ``uncertainty``, and the journal (``konfai-session.jsonl``) whose Session
    names the members and holds each reference's. Each reference is given the first ``taken`` of the inputs, all of them
    without (:func:`~konfai_apps.app_repository.inputs_taken`). A case a member sets aside is left out of every
    member's combination, and once the others are written the run is refused naming it."""
    from .app import checked_output, merged_refusal
    from .interactive import JOURNAL, input_units, journal_run, read_journal

    output, inputs = checked_output(output), infer.pop("inputs")
    units = input_units(inputs)
    beside = output.parent if output.parent.exists() else None
    # Every member is averaged: none keeps a native form (a registration's affine or B-spline), each writes its field.
    with (
        tempfile.TemporaryDirectory(prefix="konfai_ensemble_", dir=beside, ignore_cleanup_errors=True) as scratch,
        environment_variable(DENSE_TRANSFORMS_ENV, "1"),
    ):
        work = Path(scratch)
        runs, refusals = [], []
        for index, reference in enumerate(references):
            run = work / f"member_{index:02d}"
            # Its stack, always: checkpoints its app runs by default are members too (a run of one member writes none).
            try:
                make_app(reference).infer(
                    inputs=inputs[: (taken or {}).get(reference)],
                    output=run,
                    uncertainty=True,
                    config_overrides=overrides_of(reference),
                    **infer,
                )
            except CaseReadError as error:  # raised once every case it could read is written
                refusals.append(error.with_traceback(None))  # its trace holds that run, network included
            runs.append((reference, run, members_of(run)))
        refused = merged_refusal(refusals)
        set_aside = set(refused.cases) if refused is not None else set()
        runs = [
            (reference, run, {key: v for key, v in found.items() if key[1] not in set_aside})
            for reference, run, found in runs
        ]
        keys = set(runs[0][2])
        for reference, _, found in runs[1:]:
            if set(found) != keys:
                raise AppRepositoryError(
                    f"'{reference}' writes {sorted(found)}; '{references[0]}' writes {sorted(keys)}.",
                    "Ensemble apps whose outputs match: the same outputs, for the same cases.",
                )
        if not keys and refused is None:
            raise AppRepositoryError(
                f"'{references[0]}' wrote no output to combine.",
                "An ensemble reads '<output folder>/<case>/<name>', the layout of a 'dataset_filename' of one folder.",
            )
        names: list[str] = []
        for key in sorted(keys):
            folder, case, name = key
            first_output = runs[0][2][key][0]
            target = output / folder / case / f"{name}{storage_form(first_output)}"
            stack = output / folder / case / stack_file(storage_form(first_output)) if uncertainty else None
            token = token_of(first_output)
            counts = combine([found[key][1] for _, _, found in runs], operator, target, token, stack)
            if not names:
                names = [
                    reference if count == 1 else f"{reference} [{member + 1}/{count}]"
                    for (reference, _, _), count in zip(runs, counts, strict=True)
                    for member in range(count)
                ]
            print(f"[KonfAI-Apps] {case}: {f'{output / folder}.h5' if backend_for(token).single_store else target}")
        sessions = [read_journal(run / JOURNAL)[0]["data"] for _, run, _ in runs if (run / JOURNAL).is_file()]
        session = {"ensemble": sessions, "combine": operator, "members": names}
        journal_run(output, session, units, [], set_aside)
        if refused is not None:
            raise refused
