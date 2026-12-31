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


"""The configured prediction workflow and its Python entrypoints."""

import functools
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from multiprocessing.sharedctypes import SynchronizedArray
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np
import torch
from torch.utils.data import DataLoader

from konfai import config_file, cuda_visible_devices, konfai_root, predictions_directory
from konfai.data.data_manager import DataPrediction, GroupTransform, GrowingBatchSampler
from konfai.data.geometry import Grid
from konfai.data.reduction import Concat
from konfai.data.transform import Clip, Normalize, Standardize, Transform, TransformInverse
from konfai.data.transform.resample import CoarseLabelDilate, Resample, coarse_spacing
from konfai.network.network import Model, ModelLoader, Network, place_graph
from konfai.network.network.base import strip_accumulated
from konfai.predictor.ensemble import ModelComposite
from konfai.predictor.loop import _Predictor
from konfai.predictor.output import OutputDatasetLoader, OutputLayerDataset
from konfai.utils import vram
from konfai.utils.budget import node_local_ranks, set_per_rank_budget
from konfai.utils.clock import startup_clock
from konfai.utils.config import _record_tree, apply_config, config, snapshot, strict_config
from konfai.utils.dataset import Attribute, refuse_shared_single_file
from konfai.utils.errors import CaseReadError, ConfigError, PredictorError
from konfai.utils.ome_zarr import bound_chunk_cache
from konfai.utils.runtime import (
    DataLog,
    DistributedObject,
    State,
    checkpoint_source,
    configure_workflow_environment,
    expandable_cuda_segments,
    run_distributed_app,
)
from konfai.utils.utils import concretize_patch_size, get_module, module_attribute

#: The fewest pixels a case runs on in ``mode: resample``: an out-of-memory under it ends the run (exit 75).
RESAMPLE_FLOOR_VOXELS = 32**3
#: The blocks taken in the order they are written: a chain's stages, a case's copies, the model's inputs.
_ORDERED_BLOCKS = ("transforms", "augmentations", "groups_src", "groups_dest")


def _recipe_changes(was: Any, now: Any, path: str = "") -> Iterator[str]:
    """What makes ``now`` another recipe than ``was``, two trees of a ``Prediction.yml``: a key, a value, or the order
    of a block that is taken in order (:data:`_ORDERED_BLOCKS`, or named entries of the model's own); parameters have
    none."""
    if not (isinstance(was, dict) and isinstance(now, dict)):
        if [was] != [now]:  # in a list, a NaN equals itself
            yield f"'{path}' is {now!r}, was {was!r}"
        return
    for key in {**was, **now}:
        where = f"{path}.{key}" if path else str(key)
        if key in was and key in now:
            yield from _recipe_changes(was[key], now[key], where)
        else:
            yield f"'{where}' is {'new' if key in now else 'gone'}"
    named = "Model." in path and all(isinstance(entry, dict) for entry in now.values())
    if (named or path.endswith(_ORDERED_BLOCKS)) and was.keys() == now.keys() and list(was) != list(now):
        yield f"'{path}' is in the order {', '.join(map(str, now))}, was {', '.join(map(str, was))}"


def _refuse_a_grid_half_undone(output: str, chain: Sequence[Transform]) -> None:
    """Refuse an ``output`` whose way back undoes a stage of the grid and not the next: the headers are taken back last
    first, so the stage undone would take the other's, and the output would lie elsewhere."""
    states = Transform.write_stream_cache_attribute  # what a stage that moves the grid overrides
    moving = [
        s for s in chain if isinstance(s, TransformInverse) and type(s).write_stream_cache_attribute is not states
    ]
    for undone, kept in itertools.pairwise(moving):
        if undone.apply_inverse and not kept.apply_inverse:
            raise PredictorError(
                f"Output '{output}' undoes '{type(undone).__name__}' and not '{type(kept).__name__}' after it, which has"
                " 'inverse: false': its header would place it elsewhere.",
                "Undo both, or give 'inverse: false' to the stages of the grid before it too.",
            )


def _count_buried_statistics(group: GroupTransform) -> None:
    """Tell each stage of ``group`` that is undone by its statistics how many records of them the stages after it leave
    on the case's scope that no inverse pops: those of a stage that is not undone, or of a ``Clip`` that saves."""

    def undone(stage: Transform) -> TypeGuard[Normalize | Standardize]:
        return isinstance(stage, (Normalize, Standardize)) and stage.apply_inverse and not stage.lazy

    first = next(filter(undone, group.transforms), None)
    if first is None:
        return
    over: Counter[str] = Counter()
    for stages, recorded in ((group.patch_transforms, False), (group.transforms, True)):  # a patch's reach no case
        for stage in reversed(stages):
            if undone(stage):
                for key in stage._keys:
                    stage.buried[key], over[key] = over[key], -1
            if stage is first:  # nothing before it is undone, and a stage of the user's may ask for a real header
                return
            if recorded and isinstance(stage, (Clip, Normalize, Standardize)):
                over.update(stage.patch_locality(Attribute()).leaves)


@config()
class Predictor(vram.VramAutoPatchMixin, DistributedObject):
    """
    KonfAI's main prediction controller.

    It loads the model weights from checkpoint(s) or URL(s), prepares the datasets and the output
    configurations, runs the inference distributed over the available GPUs, applies the transforms and
    writes the predictions, and optionally logs to TensorBoard.

    Attributes:
        model (Network): The neural network model to use for prediction.
        dataset (konfai.data.data_manager.DataPrediction): Dataset manager for prediction data.
        combine (konfai.data.reduction.Reduction): How the ensemble members' outputs are folded (``Mean`` by default).
        autocast (bool): Whether to enable AMP inference.
        cudnn_benchmark (bool): Let cuDNN benchmark its kernels under ``manual_seed``: faster, no bit-for-bit replay.
        torch_compile (bool): Compile the model's graph walk with torch.compile; the first batches pay the compilation.
        outputs_dataset (dict[str, OutputDataset]): Mapping from layer names to output writers.
        data_log (list[str] | None): List of tensors to log during inference.
    """

    # The ranks share the work list and nothing else: each writes its own cases.
    uses_collectives = False

    def __init__(
        self,
        model: ModelLoader = ModelLoader(),
        dataset: DataPrediction = DataPrediction(),
        combine: str = "Mean",
        train_name: str = "name",
        manual_seed: int | None = None,
        gpu_checkpoints: list[str] | None = None,
        autocast: bool = False,
        channels_last: bool = False,
        cudnn_benchmark: bool = False,
        torch_compile: bool = False,
        outputs_dataset: dict[str, OutputDatasetLoader] | None = {"default|Default": OutputDatasetLoader()},
        data_log: list[str] | None = None,
        checkpoint_cache_gib: float = 1.0,
    ) -> None:
        if os.environ["KONFAI_CONFIG_MODE"] != "Done":
            raise ConfigError("Predictor requires KONFAI_CONFIG_MODE='Done' before initialization.")
        super().__init__(train_name)
        self.manual_seed = manual_seed
        #: The case each name of the next run stands for, where a session stages its cases under names of its own.
        self.case_names: dict[str, str] = {}
        self.dataset = dataset
        self._capture_vram_patch_template(dataset.patch)
        #: The pixel budget every case is coarsened to in ``mode: resample``, None while none is.
        self._resample_voxels: int | None = None
        #: Per OME-Zarr root, the pyramid level its config reads, before ``mode: resample`` read a coarser one.
        self._declared_levels: dict[str, int] = {}
        #: Cases whose every configured output already existed when the run started: frozen at
        #: ``setup`` on the launcher, so every rank (restarts included) shards the same work list.
        self._done_cases: set[str] = set()
        #: One flag per case, set by the rank that predicted it, while the launcher waits for the ranks.
        self._predicted_flags: SynchronizedArray[int] | None = None
        module, name = get_module(combine, "konfai.data.reduction")
        if module.__name__ == "konfai.data.reduction":
            self.combine = module_attribute(module, name)()
        else:
            self.combine = apply_config(f"{konfai_root()}.{combine}")(module_attribute(module, name))()

        self.autocast = autocast
        self.channels_last = channels_last
        self.cudnn_benchmark = cudnn_benchmark
        self.torch_compile = torch_compile
        self.checkpoint_cache_gib = checkpoint_cache_gib
        with startup_clock().phase("model"):
            self.model = model.get_model(train=False)
        self._composite_sources: tuple | None = None  # what its composite was built and loaded from (a session's)
        self._model_loader = model
        self.outputs_dataset = {
            name.replace(":", "."): value.get_output_dataset(name) for name, value in (outputs_dataset or {}).items()
        }

        self.datasets_filename = []
        self.predict_path = predictions_directory() / self.name
        per_rank_budget = self.dataset.resolved_budget().per_rank_bytes(node_local_ranks())
        set_per_rank_budget(per_rank_budget)
        bound_chunk_cache()
        # The outputs hold their cases at once: each is priced against its share of the rank's budget.
        output_budget = per_rank_budget / max(1, len(self.outputs_dataset))
        for output_dataset in self.outputs_dataset.values():
            output_dataset.set_memory_budget(output_budget)
            self.datasets_filename.append(output_dataset.filename)
            # Rebase under the run directory, re-deriving is_directory from the path, not from a trailing "/".
            output_dataset.rebase(self.predict_path)
        self.data_log = data_log
        modules = [name for name, _ in self.model.named_modules()]
        for target in DataLog.parse(self.data_log):
            if target not in self.dataset.get_groups_dest() and target not in modules:
                raise PredictorError(
                    f"Invalid key '{target}' in `data_log`.",
                    f"This key is neither a destination group from the dataset ({self.dataset.get_groups_dest()})",
                    f"nor a valid module name in the model ({modules}).",
                    "Please check your `data_log` configuration,"
                    " it should reference either a model output or a dataset group.",
                )

        self.gpu_checkpoints = gpu_checkpoints
        # Cut the grids with the model's downsampling multiple known, so each case's free axis rounds up
        # to a valid input size.
        self._downsampling_factor = self.model.downsampling_factor()
        self.dataset.set_free_axis_multiple(self._downsampling_factor, self.model.convolved_axes())
        # The TTA draws happen in prepare(), before the run seeds anything: keyed by this seed and the
        # case name, a case's copies depend neither on the cases drawn before it nor on the caller's RNG.
        for augmentations in self.dataset.data_augmentations_list.values():
            augmentations.draw_seed = 0 if manual_seed is None else manual_seed
        self.dataset.prepare()
        self._bind_model()
        output_modules = [name for name, _, _ in self.model.named_module_args_dict()]

        for output_group in self.outputs_dataset.keys():
            if strip_accumulated(output_group) not in output_modules:
                raise PredictorError(
                    f"The output group '{output_group}' under 'outputs_dataset' "
                    "does not correspond to any module in the model.",
                    f"Available modules: {output_modules}",
                    "Please check that the name matches exactly a submodule or output of your model architecture.",
                )

        dataset_groups = {
            group_src: list(groups_dest.keys()) for group_src, groups_dest in self.dataset.groups_src.items()
        }

        for name, output_dataset in self.outputs_dataset.items():
            output_dataset.prepare(name.replace(".", ":"))
            output_dataset.setup(
                list(self.dataset.datasets.values()),
                dataset_groups,
            )
        # A case records one answered box (konfai.network.prompted.boxed: the last answer's), which each output
        # declared a box of the case on its group would put its own answer back by.
        boxed: dict[str, str] = {}
        for name, output_dataset in self.outputs_dataset.items():
            if not isinstance(output_dataset, OutputLayerDataset):  # tied to no input group, a layer undoes nothing
                group = self.dataset.groups_src[output_dataset.group_src][output_dataset.group_dest]
                _refuse_a_grid_half_undone(name, group.transforms)
                _count_buried_statistics(group)
            if output_dataset._placed is not None and boxed.setdefault(output_dataset.group_dest, name) != name:
                raise PredictorError(
                    f"Outputs '{boxed[output_dataset.group_dest]}' and '{name}' are both declared a box of their case"
                    f" (box_fill) on group '{output_dataset.group_dest}', whose case records one box, the last answer's.",
                    "Declare box_fill on one output of the group.",
                )

        if len(self.outputs_dataset) == 0 and not any(
            network.measure is not None for network in self.model.get_networks().values()
        ):
            raise PredictorError(
                "No prediction outputs or runtime measures are configured.",
                "Define at least one outputs_dataset entry or enable a network measure.",
            )

    def outputs(self) -> list[Path]:
        # A dataset_filename may be absolute, so each output dataset is named, not only the run directory.
        roots = [Path(output_dataset.filename) for output_dataset in self.outputs_dataset.values()]
        return list(dict.fromkeys(roots)) or [self.predict_path]

    def setup(self, world_size: int):
        """Set up the predictor for inference: create the output directories, copy the configuration
        file (Prediction.yml) into the output directory, load the pretrained weights from local files or
        remote URLs, wrap the base model into a ``ModelComposite`` for ensemble inference and build the
        prediction dataloader, distributed over the ``world_size`` processes or GPUs.
        """
        self.size = len(self.gpu_checkpoints) + 1 if self.gpu_checkpoints else 1
        refuse_shared_single_file(world_size // self.size, self.outputs_dataset.values(), PredictorError)
        for name, output_dataset in self.outputs_dataset.items():
            # A Concat leaves the copies (reduction) or the members (combine) stacked ahead of the channels: no image
            # holds [K, C, ...], so the first after-reduction stage must take that axis.
            concat = "reduction" if isinstance(output_dataset.reduction, Concat) else None
            if concat is None and isinstance(self.combine, Concat) and len(self.path_to_models) > 1:
                concat = "combine"
            if concat is not None and not output_dataset.after_reduction_transforms:
                raise PredictorError(
                    f"Output '{name}' is folded by {concat} Concat with no after_reduction_transforms: Concat stacks"
                    " the copies ahead of the channels, which no output image holds.",
                    "Give it a first after_reduction_transforms stage that takes the stack: InferenceStack writes it,"
                    " 'Sum: {dim: 0}' folds it; or fold with Mean or Median.",
                )
        for dataset_filename in self.datasets_filename:
            os.makedirs(self.predict_path / dataset_filename, exist_ok=True)

        # Per-case resume, the semantics TRANSFORM documents: a case whose every configured output is
        # already on disk is skipped, and --overwrite recomputes everything. The set is frozen here, on
        # the launcher, so every rank (and every OOM-restart re-plan) shards the same work list.
        if os.environ.get("KONFAI_OVERWRITE") != "True" and self.outputs_dataset:
            self._done_cases = {
                name
                for name in self.dataset.case_names
                if all(output.is_dataset_exist(output.group, name) for output in self.outputs_dataset.values())
            }
            if self._done_cases:
                print(
                    f"[KonfAI] prediction: {len(self._done_cases)}/{len(self.dataset.case_names)}"
                    " case(s) already written -> skipped (--overwrite recomputes)."
                )

        # The kept cases' recipe, config and weights, is the archived one: a changed recipe is not written
        # over it, and the new cases are not computed with it.
        archived, weights = self.predict_path / "Prediction.yml", self.predict_path / "Weights.json"
        checkpoints = checkpoint_sources(self.path_to_models)
        identity = [weights_identity(source) for source in checkpoints]
        if self._done_cases:
            if archived.exists() and weights.exists():
                recipe = config_file()
                changes = list(_recipe_changes(_record_tree(archived, recipe)[0], _record_tree(recipe, recipe)[0]))
                if json.loads(weights.read_text()) != identity:
                    changes.append("the checkpoints")
            else:
                missing = " nor ".join(f"'{path.name}'" for path in (archived, weights) if not path.exists())
                changes = [f"the run that wrote them left no {missing} to compare with"]
            if changes:
                raise PredictorError(
                    f"{len(self._done_cases)} case(s) in '{self.predict_path}' were written by another "
                    "Prediction.yml, model or checkpoints, which this run would no longer describe.",
                    f"What differs: {'; '.join(changes[:5])}{f'; and {len(changes) - 5} more' * (len(changes) > 5)}.",
                    "Run with --overwrite to recompute them with this one, or give this run another train_name.",
                )
        # A predictor run again (a session) recorded its config at its first run.
        if self._composite_sources is None or not archived.exists():
            snapshot(config_file(), archived)
        weights.write_text(json.dumps(identity))

        # the devices are the run's here, set by the launcher after the predictor was built
        sources = (identity, checkpoints, cuda_visible_devices())
        if self._composite_sources != sources:  # else its own, built and loaded by its last run: a session's
            self.model_composite = ModelComposite(
                self.model, self.combine, checkpoint_cache_gib=self.checkpoint_cache_gib
            )
            if not self.path_to_models and any(parameter.numel() for parameter in self.model.parameters()):
                # A model WITH weights but no checkpoint would run with random weights: refuse it. A WEIGHTLESS
                # model (0 parameters, a classical engine such as registration) runs once as constructed.
                raise PredictorError(
                    "No model checkpoint available for prediction.",
                    "This model has trainable weights, so at least one '.pt' checkpoint must be provided (for "
                    "KonfAI Apps, declare it via the 'models' field in app.json).",
                    "Without a checkpoint its weights are random and prediction would silently produce garbage.",
                )
            with startup_clock().phase("checkpoint"):
                self.model_composite.load(checkpoints)
            self._composite_sources = sources

        self.dataset.leave_out(self._done_cases, ())
        self.dataloader, _, _ = self.dataset.get_data(world_size // self.size)

    def _bind_model(self) -> None:
        """Bind the model to the prediction: its measures, the destination groups and the GPU checkpoints."""
        self.model.bind(
            self.autocast, State.PREDICTION, self.dataset.get_groups_dest(), gpu_checkpoints=self.gpu_checkpoints
        )

    def renew(self) -> None:
        """Read the cases again, for a kept predictor's next run (a prediction session): what the last run's presizing
        set for its own cases (the free patch axes' size, a ``resample`` patch's coarsening) goes, and is set again
        for these."""
        if self._vram_patch_template is not None:
            self.dataset.patch.patch_size[:] = self._vram_patch_template
        self._vram_patch_candidate = None
        if self._resample_voxels is not None:
            self._uncoarsen()
            self._resample_voxels = None
            for filename, level in self._declared_levels.items():  # a store read coarser goes back to its own level
                if (store := self.dataset.datasets.get(filename)) is not None:
                    store.level = level
        self.dataset.renew()

    def set_models(self, path_to_models: list[Path | str]) -> None:
        self.path_to_models = path_to_models

    def run_process(
        self,
        world_size: int,
        global_rank: int,
        local_rank: int,
        dataloaders: list[DataLoader],
    ):
        """Launch prediction on the given process rank.

        ``world_size`` is the number of model replicas sharding the data: the spawned process count
        already divided by the model-parallel size (``gpu_checkpoints``), NOT the GPU count.
        """

        model_composite = (
            place_graph(self.model_composite, local_rank * self.size)
            if len(cuda_visible_devices())
            else self.model_composite
        )
        if self.channels_last:
            Network.set_channels_last(model_composite)
        if self.torch_compile:
            # The replicas of an ensemble run in turn through this one model, so one compiled walk
            # serves them all.
            eager = self.model_composite._get_model().compile_walk()
            if eager is not None and global_rank == 0:
                print(f"[KonfAI] torch_compile is set, but the graph walk stays eager: {eager}.", flush=True)
        if len(cuda_visible_devices()):
            # Co-locate the output writers with the model so their reduction/transforms know the GPU.
            for output_dataset in self.outputs_dataset.values():
                output_dataset.to(local_rank * self.size)
        # Before the first forward: a measured batch is measured beside the members kept on the device.
        if self.model_composite.keep_resident() and global_rank == 0:
            print(f"[KonfAI] VRAM: the {len(self.path_to_models)} checkpoints stay on the device.", flush=True)
        model_composite = Model(model_composite)
        device = local_rank * self.size if len(cuda_visible_devices()) else None
        dataloader = dataloaders[0]
        # A whole-axis extent still too large for VRAM OOMs into the shrink loop below, which keeps the
        # size valid too.
        gpu = None if device is None else cuda_visible_devices()[device]
        if self._vram_patch_candidate is None and self._resample_voxels is None and self._presize_patch(gpu):
            dataloader = self._rank_dataloader(world_size, global_rank)
        # The loader grows where the batch is measured: on a GPU, over patches that stack.
        measure_batch_on = device if isinstance(dataloader.batch_sampler, GrowingBatchSampler) else None
        batch_cap: int | None = None
        restarts = 0
        #: The cases on disk in every output, which a restart that cuts the cases as before leaves as they are.
        written: set[str] = set()
        while True:
            predictor = _Predictor(
                global_rank,
                self.autocast,
                self.predict_path,
                self.data_log,
                self.outputs_dataset,
                model_composite,
                dataloader,
                measure_batch_on,
                batch_cap,
                device,
                self.manual_seed or 0,
                self.case_names,
                one_case=bool(self._model_loader.graphs),
            )
            try:
                with predictor:
                    predictor.run()
                self._record_plan(global_rank, predictor.batch, restarts)
                cases = {x for x, _, _ in predictor.dataset.mapping}
                if self._predicted_flags is not None:
                    managers = next(iter(predictor.dataset.data.values()))
                    for x in cases - predictor.set_aside.keys():
                        self._predicted_flags[managers[x].index] = 1
                    for name in written:
                        self._predicted_flags[self.dataset.case_names.index(name)] = 1
                    return
                # A rank no launcher waits for (a cluster job) refuses what it set aside itself; rank 0, the cases
                # whose header no rank could read.
                set_aside = [name for name, _ in predictor.set_aside.values()]
                unread = list(self.dataset.unreadable[0]) if global_rank == 0 else []
                if set_aside or unread:
                    total = len(cases) + len(written) + len(unread)
                    raise CaseReadError.of_prediction(set_aside + unread, total, self.records)
                return
            except torch.cuda.OutOfMemoryError as out_of_memory:
                restarts += 1
                # The restart loop IS the sizing iteration: the run that just OOMed already measured the
                # step's transient. Read it BEFORE the reset, free the in-flight state (open streamed sinks
                # abort and remove their partial entries), then read the honest free VRAM.
                measured = vram.transient_at_oom(device)
                if self.outputs_dataset:
                    written |= set.intersection(*(output.written for output in self.outputs_dataset.values()))
                for output_dataset in self.outputs_dataset.values():
                    output_dataset.reset()
                moved = [output_dataset.finish_on_host() for output_dataset in self.outputs_dataset.values()]
                replan: Callable[[], None] | None = None
                if any(moved):
                    # The error rose after the forward (the blend, the reduction, the inverses back to the case's own
                    # grid): those go to the host, and the forward keeps its batch and its members.
                    change = "finishing on the host, restarting."
                elif self.model_composite.release_resident():
                    # The resident members give their room back before the batch or the patch shrinks.
                    change = "checkpoints reload, restarting."
                elif predictor.batch > 1:
                    # A batch over what the device holds halves before any patch shrinks: the patches stay whole.
                    batch_cap = self.dataset.batch_size = predictor.batch // 2
                    change = f"batch {batch_cap}, restarting."
                elif self._reads_whole_cases():
                    if device is None or self.size > 1:
                        raise
                    raise vram.whole_image_out_of_memory(out_of_memory, device) from out_of_memory
                elif self._vram_patch_template is None:
                    raise  # no free axis declared: not auto-patched
                elif self.dataset.patch.mode == "resample":
                    refusal: torch.cuda.OutOfMemoryError = out_of_memory
                    if device is not None and self.size == 1:
                        refusal = vram.whole_image_out_of_memory(out_of_memory, device, own_size=True)
                    voxels = self._coarser_voxels(measured, vram.usable_after_oom(device))
                    if voxels < RESAMPLE_FLOOR_VOXELS:
                        raise
                    replan = functools.partial(self._coarsen_or_refuse, voxels, refusal)
                    change = f"resampling each case to at most {voxels:,} pixels and restarting this rank's cases."
                else:
                    candidate = self._shrunken_patch(measured, vram.usable_after_oom(device))
                    if candidate is None:
                        raise
                    replan = functools.partial(self._adopt_patch_candidate, candidate)
                    change = f"re-planning the free patch axes to {candidate} and restarting this rank's cases."
                vram.reset_peak(device)
                if replan is not None:
                    vram.replan_after_oom(replan, out_of_memory, global_rank)
                    written.clear()
                print(f"[KonfAI] VRAM: rank {global_rank} ran out of memory -> {change}")
                dataloader = self._rank_dataloader(world_size, global_rank, written)
            except BaseException:
                # Any other failure ends the run: each sink still open aborts here, its partial entry removed, as a
                # restart's does; not through the writer, which skips what is queued behind a failed write.
                for output_dataset in self.outputs_dataset.values():
                    output_dataset.reset()
                raise

    def launch_ranks(self, world_size: int) -> None:
        """Run the ranks, then refuse a run that set a case aside, once every case it could read is written. The
        ranks share no process group, so each flags the cases it predicted in memory this launcher reads."""
        self._predicted_flags = multiprocessing.get_context("spawn").Array("b", len(self.dataset.case_names))
        try:
            super().launch_ranks(world_size)
            flags = self._predicted_flags[:]
        finally:
            self._predicted_flags = None
        run = [
            (name, flag)
            for name, flag in zip(self.dataset.case_names, flags, strict=True)
            if name not in self._done_cases
        ] + [(name, 0) for name in self.dataset.unreadable[0]]
        set_aside = [name for name, flag in run if not flag]
        if set_aside:
            raise CaseReadError.of_prediction(set_aside, len(run), self.records)

    @property
    def records(self) -> list[Path]:
        """What it wrote of its run: ``Prediction.yml`` (the config it ran), ``Weights.json`` and ``Plan.json`` (how it
        cut the cases), those there are."""
        files = (self.predict_path / name for name in ("Prediction.yml", "Weights.json", "Plan.json"))
        return [path for path in files if path.is_file()]

    def _record_plan(self, rank: int, batch: int, restarts: int) -> None:
        """``Plan.json`` beside ``Prediction.yml`` (``Plan_<rank>.json`` past rank 0): the plan this rank finished on,
        which an out-of-memory restart may have coarsened, cut smaller or given a smaller batch. It does not describe
        the cases the rank finished before a restart."""
        patch = self.dataset.patch
        plan = {
            "rank": rank,
            "mode": patch.mode if patch is not None else None,
            "resample_voxels": self._resample_voxels,
            "patch_size": list(self._vram_patch_candidate) if self._vram_patch_candidate is not None else None,
            "batch": batch,
            "out_of_memory_restarts": restarts,
        }
        name = "Plan.json" if rank == 0 else f"Plan_{rank}.json"
        (self.predict_path / name).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    def _rank_dataloader(self, world_size: int, global_rank: int, written: Collection[str] = ()) -> DataLoader:
        """This rank's loader again, over the grids as they are now cut, without the cases an earlier run finished (a
        re-plan rebuilds the mapping from scratch) nor those this rank has ``written``."""
        self.dataset.leave_out(self._done_cases, ())
        return self.dataset.get_data(world_size, written)[0][global_rank][0]

    def _reads_whole_cases(self) -> bool:
        """Whether each case reaches the network whole, with nothing left that a restart may cut or coarsen."""
        patch = self.dataset.patch
        if patch is None or patch.patch_size is None:
            return True
        return patch.mode == "whole" and self._vram_patch_template is not None

    def _presize_patch(self, gpu: int | None) -> bool:
        """Size the free patch axes before the first step: to the patch's pixel budget on ``gpu`` (None: the CPU)
        when the worst case holds more (cut into patches in ``tile`` mode, every case coarsened in ``resample`` mode),
        then rounded up to the model's valid input multiple (``_presize_free_axes``). True when the grids were re-cut."""
        patch, worst = self.dataset.patch, self.dataset.worst_case_shape()
        budget = patch.voxel_budget(gpu) if patch is not None and patch.mode != "whole" else None
        if self._vram_patch_template is not None and worst is not None and budget:
            if patch.mode == "resample":
                # A case taken whole holds its own grid, not the box around every case's: two images of a pair often
                # differ.
                if self.dataset.worst_case_voxels() > budget:
                    self._coarsen(budget)
                    return True
            elif math.prod(worst) > budget:
                candidate = concretize_patch_size(self._vram_patch_template, worst, self._downsampling_factor)
                shrunk = vram.next_patch_candidate(
                    candidate,
                    self._vram_patch_template,
                    worst,
                    math.prod(candidate),
                    budget,
                    self._downsampling_factor,
                    self._vram_patch_overlap,
                    patch.min_size,
                )
                if shrunk is not None:
                    self._adopt_patch_candidate(shrunk)
                    return True
        return self._presize_free_axes()

    def _coarser_voxels(self, measured: int | None, usable: float) -> int:
        """The pixel budget a ``resample`` run takes after running out of memory: at most half the largest case it ran
        at, less when the measured step says the card holds less."""
        current = self.dataset.worst_case_voxels()
        voxels = current // 2
        if measured and usable > 0:
            voxels = min(voxels, int(current * usable / measured))
        return voxels

    def _uncoarsen(self) -> None:
        """Take the coarsening stages :meth:`_coarsen` put at the head of every chain off again."""
        for dests in self.dataset.groups_src.values():
            for chain in dests.values():
                transforms = chain.transforms
                while transforms and (
                    isinstance(transforms[0], CoarseLabelDilate)
                    or (isinstance(transforms[0], Resample) and transforms[0].coarsening is not None)
                ):
                    transforms.pop(0)

    def _coarsen(self, voxels: int) -> None:
        """Run every case whole on its grid coarsened to at most ``voxels`` (``mode: resample``): a coarsening
        resample heads every group's chain, replacing an earlier one, and the outputs, mirrored on a group, go back
        onto the case's own grid through its inverse. The free axes are then sized on the coarse cases."""
        self._resample_voxels = voxels
        natives = self._read_coarse_levels(voxels)
        self._uncoarsen()
        for group_src, dests in self.dataset.groups_src.items():
            for chain in dests.values():
                transforms = chain.transforms
                stage = Resample.coarsened(voxels)
                stage._native = {name: grid for (group, name), grid in natives.items() if group == group_src}
                transforms[0:0] = [CoarseLabelDilate(voxels), stage]
        self._vram_patch_candidate = None
        self.dataset.replan_patch(list(self._vram_patch_template or ()))
        self._presize_free_axes()

    def _coarsen_or_refuse(self, voxels: int, refusal: torch.cuda.OutOfMemoryError) -> None:
        """:meth:`_coarsen`, or ``refusal`` when the largest case holds as much as before: a chain that brings every
        case to one size asks for the same memory at every restart."""
        held = self.dataset.worst_case_voxels()
        self._coarsen(voxels)
        if self.dataset.worst_case_voxels() >= held:
            raise refusal

    def _read_coarse_levels(self, voxels: int) -> dict[tuple[str, str], Grid]:
        """Point every OME-Zarr root read at level 0 to its coarsest pyramid level still at least as fine as the
        coarse grid of each case of the run it holds, so that ``mode: resample`` reads a fraction of the pixels (a
        whole-brain light-sheet store is hundreds of gigabytes at level 0). Returns the level-0 grid of each
        ``(group, case)`` read from a coarser level: the grid its outputs go back onto. A root whose config names a
        level keeps it.
        """
        natives: dict[tuple[str, str], Grid] = {}
        for filename, dataset in self.dataset.datasets.items():
            if dataset.file_format != "omezarr" or self._declared_levels.setdefault(filename, dataset.level):
                continue
            dataset.level = 0
            headers: dict[tuple[str, str], Grid] = {}
            for group in self.dataset.groups_src:
                try:
                    names = dataset.select_names(group, set(self.dataset.case_names))
                except Exception:  # nosec B112 - a group this root does not hold
                    continue
                for name in names:
                    shape, attribute = dataset.get_infos(group, name)
                    rank = len(attribute.get_np_array("Spacing"))
                    headers[(group, name)] = Grid.of([int(extent) for extent in shape[-rank:]], attribute, name)
            goals = {
                key: coarse_spacing(list(grid.size_zyx), [float(step) for step in grid.spacing_xyz], voxels)
                for key, grid in headers.items()
            }
            if not headers or any(goal is None for goal in goals.values()):
                continue  # a case that fits is read whole, at level 0
            chosen = 0
            # A store of one level answers every level with it, and never comes to one too coarse: its count ends this.
            for level in range(1, max(dataset.level_count(*key) for key in goals)):
                dataset.level = level
                try:
                    fine_enough = all(
                        step <= goal * (1 + 1e-6)
                        for (group, name), coarse in goals.items()
                        for step, goal in zip(
                            dataset.get_infos(group, name)[1].get_np_array("Spacing"), coarse or [], strict=True
                        )
                    )
                except Exception:  # nosec B112 - past the last level of a store shorter than another
                    break
                if not fine_enough:
                    break
                chosen = level
            dataset.level = chosen
            if chosen:
                natives.update(headers)
        return natives

    def _presize_free_axes(self) -> bool:
        """The shared pre-sizing, and where a batch takes several patches, every free axis pinned to the largest
        extent among the cases: the patches then share one shape, a smaller case padded up to it, and stack. A
        measured batch takes one off a GPU, and one patch per batch needs no common shape."""
        if super()._presize_free_axes():
            return True
        batched = cuda_visible_devices() if self.dataset.measures_batch else self.dataset.batch_size > 1
        if self._vram_patch_template is None or not batched or self.dataset.patches_stack():
            return False
        worst = self.dataset.worst_case_shape()
        if worst is None:
            return False
        self._adopt_patch_candidate(concretize_patch_size(self._vram_patch_template, worst, self._downsampling_factor))
        return True

    def _shrunken_patch(self, measured: int | None, usable: float) -> list[int] | None:
        """The shared shrink step, with the blend kept on the GPU when it fits: the accumulation
        footprint is RESERVED beside the forward, so the sized patch passes the accumulation gate.
        Only when that reserve fits at no size, or cannot be priced, is the forward sized alone.
        """
        if self._vram_patch_template is None:
            return None
        worst = self.dataset.worst_case_shape()
        if worst is None:
            return None
        candidate = self._vram_patch_candidate or concretize_patch_size(
            self._vram_patch_template, worst, self._downsampling_factor
        )
        reserve = self._accumulation_reserve(candidate, worst)
        if reserve is not None:
            shrunk = super()._shrunken_patch(measured, usable - reserve)
            if shrunk is not None:
                return shrunk
        return super()._shrunken_patch(measured, usable)

    def _accumulation_reserve(self, candidate: list[int], worst: list[int]) -> float | None:
        """Bytes each case keeps resident while its patches accumulate, per output writer: the streamed
        window (one patch extent x the cross-section) when the writer will stream (single augmentation,
        voxel-local reduction), the assembled volume otherwise. ``None`` when a writer's channels cannot
        be read off the model trace.
        """
        trace = {name: args.out_channels for name, _, args in self.model.named_module_args_dict()}
        # ModelComposite accumulates float32 outputs in float16, unless the model keeps them (ModelComposite._accumulated)
        elem = 4 if getattr(self.model, "full_precision_outputs", False) else 2
        reserve = 0.0
        for name, writer in self.outputs_dataset.items():
            out_channels = trace.get(strip_accumulated(name))
            if not out_channels:
                return None
            if isinstance(self.combine, Concat):
                out_channels *= max(1, len(self.path_to_models))
            nb_augmentation = max(1, writer.nb_data_augmentation)
            streams = nb_augmentation == 1 and writer.reduction.voxel_local
            voxels = candidate[0] * np.prod(worst[1:], dtype=np.int64) if streams else np.prod(worst, dtype=np.int64)
            reserve += float((out_channels + 1) * voxels * elem * nb_augmentation)
        return reserve


def checkpoint_sources(path_to_models: Sequence[Path | str]) -> list[Path | str]:
    """Each checkpoint as ``ModelComposite`` loads it. A URL remains a reloadable source: torch.hub keeps
    its download on disk, while the composite's bounded host cache decides which deserialized weights
    stay resident. A local path is kept as a path, its weights streamed into a single model instance
    during prediction. A path that does not exist or is a directory is refused by name
    (:func:`~konfai.utils.runtime.checkpoint_source`)."""
    return [checkpoint_source(path_to_model, PredictorError) for path_to_model in path_to_models]


def weights_identity(source: Path | str) -> str:
    """What a checkpoint holds, read cheaply. A URL is its address. A torch checkpoint is a zip whose
    directory lists each tensor's CRC-32 and size, read without the weights; its top folder is named
    after the file, so a copy under another name holds the same weights. Another file is its SHA-256: the name the
    Hugging Face cache gives it, or computed once in a process while the file keeps its device, inode, size and
    modification time."""
    if isinstance(source, str):
        return source
    return _file_identity(os.path.realpath(source), ModelComposite._source_stamp(source))


@functools.lru_cache(maxsize=64)
def _file_identity(source: str, stamp: tuple[int, int, int, int] | None) -> str:
    try:
        with zipfile.ZipFile(source) as archive:
            members = sorted((info.filename.split("/", 1)[-1], info.CRC, info.file_size) for info in archive.infolist())
        return hashlib.sha256(repr(members).encode()).hexdigest()
    except zipfile.BadZipFile:
        if blob := re.search(r"[/\\]blobs[/\\]([0-9a-f]{64})$", source):
            return blob[1]
        with open(source, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()


def build_predict(
    models: Sequence[Path | str],
    prediction_file: Path | str | dict = Path("./Prediction.yml"),
    predictions_dir: Path | str = Path("./Predictions"),
) -> "Predictor":
    """Build and return the configured prediction workflow without executing it.

    ``models`` are the checkpoint files to load, ``prediction_file`` the prediction configuration and
    ``predictions_dir`` the directory the outputs are written to. The predictor comes back ready to be
    executed by the runtime wrapper.
    """
    # A model that reads the whole case in one window fits the card's live memory, not its fragments.
    expandable_cuda_segments()
    configure_workflow_environment(
        config_path=prediction_file,
        root="Predictor",
        state=State.PREDICTION,
        path_env={"KONFAI_PREDICTIONS_DIRECTORY": predictions_dir},
    )
    os.environ["KONFAI_CONFIG_MODE"] = "Done"
    with strict_config("Predictor", refuse=False):
        predictor = apply_config()(Predictor)()
    predictor.set_models(models)
    return predictor


@run_distributed_app
def predict(
    models: Sequence[Path | str],
    overwrite: bool = False,
    gpu: list[int] | None = None,
    cpu: int = 1,
    quiet: bool = False,
    tensorboard: bool = False,
    prediction_file: Path | str | dict = Path("./Prediction.yml"),
    predictions_dir: Path | str = Path("./Predictions"),
) -> "Predictor":
    """Build and execute the configured prediction workflow.

    ``overwrite``/``gpu``/``cpu``/``quiet``/``tensorboard`` are load-bearing even though the body drops
    them: :func:`run_distributed_app` reads them from the bound signature to drive the launch. The pure
    build step is :func:`build_predict`.
    """
    del overwrite, gpu, cpu, quiet, tensorboard
    checkpoint_sources(models)  # before the build reads the config and lists the dataset
    return build_predict(
        models=models,
        prediction_file=prediction_file,
        predictions_dir=predictions_dir,
    )
