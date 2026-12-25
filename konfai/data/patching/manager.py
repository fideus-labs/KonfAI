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


"""The manager of one case: its chain, its grid, its reads and its writes."""

import contextlib
import copy
import itertools
import queue
import re
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any, cast

import numpy as np
import torch

from konfai.data.augmentation import DataAugmentationsList
from konfai.data.patching.budget import (
    _STREAM_STAT_KEYS,
    _STREAM_STATS,
    _UNRESOLVED,
    CASE_ELEMENT_BYTES,
    SWEEP_SLAB_ROWS,
    RegionGrowth,
    open_held_meter,
)
from konfai.data.patching.grid import DatasetPatch
from konfai.data.patching.sizer import SegmentSizer
from konfai.data.patching.stage import (
    _MAX_HALO_FRACTION,
    AugmentedStage,
    Stage,
    _drawn_from,
    _halo_radii,
    _HaloPull,
    _is_draw,
    _ReadStagePlan,
    _RemapPull,
    _stage_name,
)
from konfai.data.patching.sweep import (
    SWEEP_CLOCK,
    BlockReads,
    RegionWriter,
    SweepSegment,
    _channel_first_block,
    _HostLanding,
    _open_sweep_stream,
    _PatchStreamSource,
    _PendingSweep,
    _ReadAhead,
    _RegionPlan,
    _shares_h5_file,
    _span_voxels,
    _stage_failure,
    _sweep_header,
    _sweep_targets,
    _SweepMember,
    _WriteBehind,
    save_destination,
)
from konfai.data.transform import (
    Crop,
    Expand,
    LocalityKind,
    PatchLocality,
    RegionContext,
    Save,
    Transform,
    split_expand,
    stat_seed_valid,
)
from konfai.data.transform.base import MEASURING_STATISTICS
from konfai.data.transform.resample import _host_array
from konfai.utils.budget import host_out_of_memory, per_rank_budget_bytes, rank_budget_bytes
from konfai.utils.dataset import Attribute, Dataset, decompressed, is_an_image
from konfai.utils.dataset.statistics import (
    asks_nonzero,
    data_quantiles,
    data_statistics,
    needs_moments,
    piece_rows,
)
from konfai.utils.errors import DatasetManagerError, KonfAIWarning, PatchError
from konfai.utils.kept import of_image
from konfai.utils.on_demand import OnDemand
from konfai.utils.runtime import return_freed_heap
from konfai.utils.utils import env_flag
from konfai.utils.vram import out_of_memory_as_torch

#: The most a sequential reader's landed slab holds, whatever its rows.
_SLAB_BYTES = 256 << 20

#: The refusal of a statistic whose input an earlier stage changes: the one a statistic declared on
#: the stage, a reordered chain or a Save cures.
STATISTIC_AFTER_A_VALUE_CHANGE = "needs whole-volume statistics, but an earlier stage changes the values"

#: The statistics one pass gives whatever the order the pixels are met in.
_EXTREMA = frozenset({"Min", "Max", "MinPerChannel", "MaxPerChannel", "NanMinPerChannel", "NanMaxPerChannel"})


def _statistics_over(
    regions: Callable[[], Iterator[tuple[tuple[slice, ...], np.ndarray]]], locality: PatchLocality
) -> dict[str, str]:
    """The ``stat_keys`` of ``locality`` over the volume ``regions`` passes over, as a stage records them: a moment in
    float32, a number a channel, of the channels the stage declares, as the store's statistics are read for it."""
    channels, held = locality.stat_channels, Attribute()

    def blocks() -> Iterator[np.ndarray]:
        return (block for _, block in regions())

    folded = {key: _STREAM_STATS[key] for key in locality.stat_keys if key in _STREAM_STATS}
    statistics = data_statistics(blocks(), channels, folded.values()) if folded else {}
    for key, name in folded.items():
        value = np.asarray(statistics[name], dtype=np.float64)
        held[key] = value if key in _EXTREMA else np.atleast_1d(value).astype(np.float32)
    if percentiles := sorted(locality.stat_keys - folded.keys()):
        found = data_quantiles(blocks, [float(key.partition(":")[2]) / 100 for key in percentiles], channels)
        held.update(zip(percentiles, map(float, found), strict=True))
    return {key: held[key] for key in sorted(locality.stat_keys)}


def _covers(region: tuple[slice, ...], target: tuple[slice, ...]) -> bool:
    """Whether ``region`` holds all of ``target``."""
    return all(r.start <= t.start and t.stop <= r.stop for r, t in zip(region, target, strict=True))


#: The folds a case keeps (:meth:`DatasetManager._stage_out_shape`), of its stages declaring ``memoize_shape`` only: its
#: landing and the plan's walks are a few dozen; training adds the states each epoch's draws hand the stages after
#: them. An entry is a shape and a few attributes' text, so the bound is on count: a case's few kilobytes at most.
FOLDS_KEPT = 256
#: What a stage's shape fold records of the case for its later folds: a ``Crop``'s box, and the mark of an empty one.
_CASE_FACTS = ("box", "boxempty")
#: What a stage records for its inverse alone, beside the geometry.
_INVERSE_RECORDS = ("Size", "dtype", "squeezed")


def _name(key: str) -> str:
    """What a stored ``key`` is recorded under, whatever its place in the stack."""
    return re.sub(r"_\d+$", "", key)


def _is_case_fact(key: str) -> bool:
    return _name(key) in _CASE_FACTS


def _as_stored(header: Attribute, crops: int = 0) -> Attribute:
    """``header`` as a case takes it: without the case facts the run that wrote the entry recorded, which are of the
    volume that run read, but for those of its first ``crops``, which made the pixels of a cache."""
    kept = tuple(f"_{rank}" for rank in range(crops))
    return Attribute({k: v for k, v in dict.items(header) if not _is_case_fact(k) or k.endswith(kept)})


def _stage_identity(stage: Stage) -> int:
    """The object a measurement belongs to: a copy's draw is rebound for every plan, the draw is not."""
    return id(stage.augmentation) if isinstance(stage, AugmentedStage) else id(stage)


class DatasetManager:
    """Cache-backed manager for one dataset case and one source/destination group.

    The read side of a case: the chain planned against the stored volume, patches and regions
    replayed through it, and a pending ``Save`` swept when a streamed read first crosses it. The
    write side (materializing the chain's outputs, pricing the routes) is
    :class:`~konfai.data.materialize.CaseMaterializer`, built over this manager.
    """

    def __init__(
        self,
        index: int,
        group_src: str,
        group_dest: str,
        name: str,
        dataset: Dataset,
        patch: DatasetPatch | None,
        transforms: list[Transform],
        data_augmentations_list: list[DataAugmentationsList],
    ) -> None:
        self.group_src = group_src
        self.group_dest = group_dest
        self.name = name
        self.index = index
        self.dataset = dataset
        self.transforms = transforms
        self.loaded = False
        self.augmentationLoaded = False
        self.cache_attributes: list[Attribute] = []
        #: The folds of this case by the stages declaring ``memoize_shape``, by the state each was handed.
        self._folds: dict[tuple, tuple[list[int], dict[str, Any], tuple[str, ...]]] = {}
        _shape, cache_attribute = self.dataset.get_infos(self.group_src, name)
        self.base_shape = list(_shape)
        self.cache_attributes.append(cache_attribute := _as_stored(cache_attribute))
        _shape = list(_shape[1:])

        self.data: list[torch.Tensor] = []
        self.augmented_data: dict[int, torch.Tensor] = {}
        self.total_augmentations = 0

        # The chain around its Expand: pre runs once per case, post once per copy. Without a marker
        # the split is (everything, None, []) and every fold below reduces to the plain per-case chain.
        self._expand_pre, self._expand, self._expand_post = split_expand(transforms)
        # The landing fold, on a working state: the run re-makes every transition itself, so the
        # case baseline the walks and replays start from must not carry them twice.
        folding = Attribute(cache_attribute)
        for transform_function in self._expand_pre:
            _shape = self._fold_case_state(transform_function, _shape, folding)
        self._adopt_case_facts(folding, cache_attribute)
        # The grid at the Expand point, the case baseline a copy starts from, and the case state the
        # first per-copy stage is handed: the stages before the marker may have moved the grid.
        self._shape_at_expand = list(_shape)
        self._attributes_at_expand = Attribute(cache_attribute)
        self._folding_at_expand = Attribute(folding)
        # The un-augmented landing of the per-copy tail. A draw is the identity here, because copy 0
        # carries none: the real per-copy grids are folded in reset_augmentation, stage by stage.
        for transform_function in self._expand_post:
            if _is_draw(transform_function):
                continue
            _shape = self._fold_case_state(transform_function, _shape, folding)
        self._adopt_case_facts(folding, cache_attribute)
        # The case state the chain lands on, which a training draw is handed: a draw reading the
        # header (the grid an Elastix warp is drawn on) reads the geometry of what it draws from.
        self._landed_folding = Attribute(folding)

        if (
            patch is not None
            and patch.patch_size is not None
            and len(_shape) != len(patch.patch_size)
            and not is_an_image(cache_attribute)
        ):
            # A set of points beside its image: an array with no geometry and not the patch's rank has no grid to
            # cut, and is handed whole. A case cut in several patches is then refused, the counts disagreeing.
            if patch.placement != "pad":
                # A patch keeps its case's origin: padding before the image would move every point by its width. A
                # free axis pads too, up to the model's downsampling multiple.
                raise PatchError(
                    f"Case '{name}' holds points beside an image its patch may pad before it ('{patch.placement}').",
                    "Give the patch placement 'pad': it pads after the image, where no point moves.",
                )
            patch = None
        self.patch = (
            DatasetPatch(
                # Its own list: the grid is cut lazily (``Patch._grid``), so sharing the source's list
                # would let a later mutation of it move a grid already handed out.
                patch_size=list(patch.patch_size) if patch.patch_size is not None else patch.patch_size,
                overlap=patch.overlap,
                pad_value=patch.pad_value,
                extend_slice=patch.extend_slice,
                placement=patch.placement,
            )
            if patch
            else DatasetPatch(_shape)
        )
        if patch is not None:
            # The manager works on its own copy (per-case grids); carry the reduction-vs-model contract
            # with it, or a streamed evaluation would silently get padded border patches back.
            self.patch.pad_to_patch = patch.pad_to_patch
            self.patch.halo = patch.halo
            # Carry the model's downsampling multiple too, so each per-case free axis rounds up to a valid
            # input size on this copy's grid, not just on the up-front worst-case sizing.
            self.patch.free_axis_multiple = patch.free_axis_multiple
            # Carry the DECLARED free-axis flag: after an OOM re-plan the source patch_size is already
            # concrete, so this fresh copy could not re-derive it, and the free axis must keep the
            # fraction overlap default, not fall back to the fixed-patch remainder.
            self.patch._declared_free_axis = patch._declared_free_axis
        self.patch.load(_shape, 0)
        # The spatial grid each copy's patches are cut on: the un-augmented copy's is the source shape
        # folded by the transforms, and a copy whose draw changes shape (Permute, Mask) has its own.
        self.shapes: list[list[int]] = [_shape]
        self.data_augmentations_list = data_augmentations_list
        self._patch_stream_sources: dict[tuple[int, bool], _PatchStreamSource | None] = {}
        self._stream_refusals: dict[tuple[int, bool], str] = {}
        # The copies whose plan resolved and whose every segment fits the budget: the answer the
        # loader asks for every patch, memoized beside the refusals (measured 270-440 us a patch
        # without it, 15 us with: the sizer re-priced the sweep on every read of a cached dataset).
        self._stream_ok: set[tuple[int, bool]] = set()
        self._stream_evolved: dict[tuple[int, bool], Attribute] = {}
        self._stream_attributes_persisted: set[int] = set()
        #: Set by a one-pass reader, whose patches come in grid order: the streamed route then replays a
        #: slab of rows once per copy and cuts the patches that fall in it (:meth:`_slab_target`).
        self.sequential_patches = False
        #: Set by a predictor on CUDA, whose network reads a copy on its device or writes nothing into its input
        #: (``reads_on_host``): a patch no stage runs on is then handed as its store holds it.
        self.hands_held = False
        #: Set by a predictor whose network reads its inputs by parts (``reads_on_host``): a case that is one patch is
        #: then handed unread, its chain run where the network indexes it (:class:`OnDemand`), on this device.
        self.on_demand: torch.device | None = None
        self._landed_slabs: dict[int, tuple[_PatchStreamSource, tuple[slice, ...], torch.Tensor, Attribute]] = {}
        # Whose chain state the stages' per-case records hold: the stream source last re-folded
        # for a patch replay (_refold_copy_records), or None once any fold or whole-volume call
        # moved them.
        self._records_source: _PatchStreamSource | None = None
        # A GLOBAL_STAT stage's whole-volume statistic is read on the process that runs the chain, at
        # first data access, never by a plan probe. ``_statistics_deferred`` remembers that a plan was
        # resolved without its seed, so the run replans before reading.
        self._statistics_seeded = False
        self._statistics_deferred = False
        # Why a Save sweep gave up for this case, or None. One field rather than a flag beside a
        # warning: the flag is what reroutes the case, the sentence is what a caller with no
        # fallback has to raise with, and they must never disagree.
        self._sweep_failure: str | None = None
        # Rewrite mode: every satisfied-Save probe answers "not written yet", so the case recomputes
        # from the source and each stream's finalize renames over the old entry. Never the default --
        # the boundary IS the per-case resume.
        self._rewrite_saves = False
        # The per-rank budget the sweeps size their slabs against (None = the fixed budget.SWEEP_SLAB_ROWS).
        self._sweep_budget_bytes: float | None = None
        # The store's own read granularity, resolved on first use (None is an answer, not a miss).
        self._read_granularity: object = _UNRESOLVED
        # Per-segment store grains, keyed by (store, group, entry): a segment past a Save boundary
        # reads its own store, never the raw source's (SegmentSizer's whole reason to exist).
        self._granularities: dict[tuple[str, str, int | None, str, str], tuple[int, ...] | None] = {}
        #: One walk of a decomposition per (decomposition, plans), shared by every sizer this
        #: manager builds, keyed with the plans held beside the answer so no identity under the
        #: key can be reused (:meth:`SegmentSizer.block_reads`).
        self._block_reads: dict[tuple, tuple[tuple, BlockReads]] = {}
        self._chain_device: torch.device | None = None
        self._disk_statistics: dict[tuple[Any, ...], dict[str, Any]] = {}
        #: What a whole-volume pass measured for a ``GLOBAL_STAT`` stage whose seed the store cannot
        #: give, keyed by (copy, stage object). Taken as the stage records it, before a later stage
        #: records the same keys over it, and kept past the load, which rebuilds the live attribute:
        #: a stage whose statistic is known needs no whole volume to serve a region.
        self._measured_statistics: dict[tuple[int, int], dict[str, str]] = {}
        #: The (copy, stage object) pairs a pass ran without the stage recording the keys it declares
        #: (a Clip bound it does not save, Statistics): no pass can serve them, so none is asked for.
        self._unmeasurable: set[tuple[int, int]] = set()
        #: What the plans wait on a pass for: stage object, then copy, then the stage's declaration.
        self._wanted_measurements: dict[int, dict[int, PatchLocality]] = {}
        #: The copies whose plan refused for want of a statistic no pass had measured yet. A pass may
        #: have measured it since, and the refusal is memoized, so the next load drops the plans.
        self._awaiting_measurement: set[int] = set()
        #: Per copy waiting on a pass: the chain and the source its plan was drawn on, for an extremum a
        #: stage wants of its own input, measured by regions through the stages before it (:meth:`_measure_by_regions`).
        self._waiting_chains: dict[int, tuple[list[Stage], Dataset, str, str, Attribute, list[int]]] = {}

        # Save caches already swept by THIS run, keyed by (store, group, entry): under --overwrite the
        # existence probe answers "not written", and without this ledger every copy of an Expand chain
        # would re-sweep the same shared pre-Expand cache once per copy.
        self._swept_entries: set[tuple[str, str, str]] = set()
        # reset_state=False: the first manager built for a case draws (state_init draws a missing
        # index), and every later group's manager reuses that draw: redrawing here would give each
        # group its own geometry and desynchronize the per-copy patch grids across groups.
        self.reset_augmentation(reset_state=False)
        self.cache_attributes_bak = copy.deepcopy(self.cache_attributes)
        # The case as STORED, untouched forever: a boundary-based plan legitimately rewrites the
        # backup with the cache's header, but a rewrite replan must start from the original source.
        self._cache_attributes_pristine = copy.deepcopy(self.cache_attributes_bak)

    def reset_augmentation(self, reset_state: bool = True):
        self.cache_attributes[:] = self.cache_attributes[:1]
        self.shapes[:] = self.shapes[:1]
        self.augmented_data.clear()
        # An augmented copy's stream source is only as good as the draw it was planned for: a halo is
        # the draw's own, and a re-draw is a new one. Drop every plan, so the next request replans
        # against the draw the copies actually carry.
        self._records_source = None
        self._invalidate_stream_plans()
        # A wait is for the draw the plan saw: a pass under the new draw must not answer it.
        self._wanted_measurements.clear()
        self._awaiting_measurement.clear()
        self.total_augmentations = 0
        if self._expand is not None:
            self._draw_expand_copies(reset_state)
        else:
            self._draw_augmentation_lists(reset_state)
        self.augmentationLoaded = self.total_augmentations == 0

    def _draw_expand_copies(self, reset_state: bool) -> None:
        """Draw the :class:`Expand` copies by walking the per-copy tail stage by stage: each draw is
        parameterized on the grid and case state the stages before it leave. Each draw is seeded from
        ``(Expand.seed, case name, draw class, rank among its class)``, not the draw's position in
        the tail, so an intensity draw one chain lacks does not shift the geometric ones.
        """
        expand = self._expand
        assert expand is not None  # nosec B101 - the caller checked
        shapes = [list(self._shape_at_expand) for _ in range(expand.nb)]
        attributes = [copy.deepcopy(self._attributes_at_expand) for _ in range(expand.nb)]
        # The copies' walk states, apart from the baselines above: the landing fold evolves the
        # geometry, and a streamed replay must start from the case as stored.
        foldings = [Attribute(self._folding_at_expand) for _ in range(expand.nb)]
        drawn: dict[str, int] = {}
        for stage in self._expand_post:
            if _is_draw(stage):
                if reset_state:
                    stage.reset_state(self.index)
                kind = type(stage).__name__
                occurrence = drawn.get(kind, 0)
                drawn[kind] = occurrence + 1
                # One draw, every copy at once: state_init IS the per-copy sampler, and it wants the
                # copies' current grids. Keyed by the case's NAME, not its index: a different
                # `subset` must not hand a case other copies.
                before = [list(shape) for shape in shapes]
                with _drawn_from(expand.draw_seed, self.name, kind, occurrence):
                    # A copy of the walk state: a draw that swaps axes carries the spacing on what it is
                    # handed, and the copy's own header follows the swap below.
                    shapes = stage.state_init(self.index, shapes, [Attribute(folding) for folding in foldings])
                for index in range(expand.nb):
                    AugmentedStage(stage, self.index, index, expanded=True).write_stream_cache_attribute(
                        foldings[index], before[index], self.name
                    )
                continue
            for index in range(expand.nb):
                shapes[index] = self._fold_case_state(stage, shapes[index], foldings[index])
        for index in range(expand.nb):
            # As at the case-level folds: the box a per-copy Crop computed is a case fact, and
            # losing it re-reads the volume once per later fold of that copy.
            self._adopt_case_facts(foldings[index], attributes[index])
            self.cache_attributes.append(attributes[index])
            self.shapes.append(list(shapes[index]))
            self.patch.load(list(shapes[index]), index + 1)
        self.total_augmentations = expand.nb

    def _draw_augmentation_lists(self, reset_state: bool) -> None:
        """The training form: copies declared as ``Dataset.augmentations`` lists, applied after the
        whole chain. A list with a ``draw_seed`` keys each draw as :meth:`_draw_expand_copies` does."""
        i = 1
        drawn: dict[str, int] = {}
        for data_augmentations in self.data_augmentations_list:
            shape = []
            caches_attribute = []
            foldings = []
            for _ in range(data_augmentations.nb):
                shape.append(list(self.shapes[0]))
                caches_attribute.append(copy.deepcopy(self.cache_attributes[0]))
                # The draw is handed the landed walk state, as an Expand copy's draw is; the copy's
                # own attribute stays the case baseline, which the replays and the loads evolve.
                foldings.append(Attribute(self._landed_folding))

            for data_augmentation in data_augmentations.data_augmentations:
                if reset_state:
                    data_augmentation.reset_state(self.index)
                kind = type(data_augmentation).__name__
                occurrence = drawn.get(kind, 0)
                drawn[kind] = occurrence + 1
                seed = data_augmentations.draw_seed
                with contextlib.nullcontext() if seed is None else _drawn_from(seed, self.name, kind, occurrence):
                    shape = data_augmentation.state_init(self.index, shape, foldings)
            for it, s in enumerate(shape):
                self._adopt_case_facts(foldings[it], caches_attribute[it])
                self.cache_attributes.append(caches_attribute[it])
                self.shapes.append(s)
                self.patch.load(s, i)
                i += 1
            self.total_augmentations += data_augmentations.nb

    def load(
        self,
        pre_transform: list[Transform],
        data_augmentations_list: list[DataAugmentationsList],
        load_augmentations: bool = True,
    ) -> None:
        if not self.loaded:
            self._load(pre_transform)
        if load_augmentations and not self.augmentationLoaded:
            self._load_augmentation(data_augmentations_list)

    def landing(self) -> tuple[_PatchStreamSource, list[list[slice]]] | None:
        """How a one-pass reader loads a case whose chain reads less of it than it stores (it lands a ``Crop``'s window):
        the chain's source and the region each stage reads for all it lands (``_region_spans``). ``None`` for a chain
        loaded by its whole-volume pass: any other, one that cannot stream, one with a ``Save`` still to write, or one
        that sizes what it reads from a displacement field (``run_pull``), as asking would read the field."""
        source = self._resolve_patch_stream_source(0, False) if self.sequential_patches else None
        if source is None or source.pending_sweeps or any(plan.run_pull for plan in source.stage_plans):
            return None
        spans = self._region_spans(source, tuple(slice(0, int(extent)) for extent in self.shapes[0]))
        return (source, spans) if _span_voxels(spans[0]) < np.prod(source.shape[1:]) else None

    def _load(self, pre_transform: list[Transform]):
        if self.sequential_patches:
            self._require_statistics()  # before the plan is taken: it drops one resolved without them
        landing = self.landing()
        self.cache_attributes = copy.deepcopy(self.cache_attributes_bak)
        if landing is None:
            self.data.append(self._load_whole(pre_transform))
        else:
            source, spans = landing
            tensor, scope, keys_before = self._apply_streamed_region(
                source,
                spans,
                *self._read_streamed_region(source, spans),
                Attribute(self.cache_attributes_bak[0]),
                self.cache_attributes[0],
            )
            self._persist_stream_attributes(0, scope, keys_before)
            self.data.append(tensor)

        for i in range(len(self.cache_attributes) - 1):
            self.cache_attributes[i + 1].update(self.cache_attributes[0])
        if self._awaiting_measurement:
            # This pass may have measured the statistic a plan refused for. The refusal is memoized,
            # so drop the plans and let the next request find the chain streamable.
            self._awaiting_measurement.clear()
            self._invalidate_stream_plans()
        self.loaded = True

    def _last_written(
        self, stages: Sequence[Stage], entry: str, scope: Attribute
    ) -> tuple[int, torch.Tensor, Attribute] | None:
        """Where a whole-volume pass over ``stages`` resumes: past the last ``Save`` whose ``entry`` exists and holds
        what the stages after it in the chain take, with that cache and the case's ``scope`` behind it, unless the run
        rewrites; ``None`` when it starts from the source."""
        for i in reversed(range(len(stages))):
            stage = stages[i]
            if isinstance(stage, Save):
                dataset, group_dest = save_destination(stage, self.dataset, self.group_dest)
                if not self._rewrite_saves and dataset.is_dataset_exist(group_dest, entry):
                    behind = self.behind_cache(stage, dataset.get_infos(group_dest, entry)[1], scope)
                    after = self.transforms[self.transforms.index(stage) + 1 :]  # past an Expand too
                    if self._lost([s for s in after if isinstance(s, Transform)], behind) is None:
                        data, _header = dataset.read_data(group_dest, entry)
                        return i + 1, self._on_chain_device(torch.from_numpy(data)), behind
        return None

    def behind_cache(self, save: Save, header: Attribute, scope: Attribute) -> Attribute:
        """The case's ``scope`` for the stages reading the cache ``save`` wrote: that cache's ``header`` in its place,
        less the boxes of the crops after it, which the run finds. What the stages before the save record is the
        header's alone: under its name, the file of the case holds another run's."""
        before = list(itertools.takewhile(lambda stage: stage is not save, self.transforms))
        held = _as_stored(header, sum(isinstance(stage, Crop) for stage in before))
        recorded = {_name(key) for key in dict.keys(held) if not _is_case_fact(key)}.union(_INVERSE_RECORDS)
        for stage in before:
            if isinstance(stage, Transform):
                recorded |= stage.patch_locality(Attribute(scope)).leaves
        behind = Attribute({key: value for key, value in dict.items(scope) if _name(key) not in recorded})
        behind.update(held)
        return behind

    @staticmethod
    def _lost(stages: Iterable[Stage], scope: Attribute) -> str | None:
        """The refusal of the first of ``stages`` that takes a statistic neither ``scope`` nor a stage before it
        holds: a cache of a format that keeps no attribute lost it."""
        left: frozenset[str] = frozenset()
        for index, stage in enumerate(stages):
            locality = stage.patch_locality(Attribute(scope))
            if lost := sorted(key for key in locality.takes - left if key not in scope):
                return (
                    f"stage {index} '{_stage_name(stage)}' takes {lost} from a stage before it, and the cache it is"
                    " read from keeps none."
                )
            left |= locality.leaves
        return None

    def _on_chain_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if self._chain_device is None else tensor.to(self._chain_device)

    def _load_whole(self, pre_transform: list[Transform]) -> torch.Tensor:
        resumed = self._last_written(pre_transform, self.name, self.cache_attributes[0])
        if resumed is None:
            # Read in the call: a name here would hold the stored volume while the stages run.
            return self._apply_chain(
                self._on_chain_device(torch.from_numpy(self.dataset.read_data(self.group_src, self.name)[0])),
                pre_transform,
                self.cache_attributes[0],
                self.name,
                record=True,
            )
        i, tensor, self.cache_attributes[0] = resumed
        return self._apply_chain(tensor, pre_transform[i:], self.cache_attributes[0], self.name, record=True)

    def _wait_for_a_pass(self, a: int, stages: Sequence[Stage], localities: Sequence[PatchLocality]) -> None:
        """Ask the next pass for the statistic of every stage of copy ``a``'s chain that declares one: the
        stages waiting on it, and the stages before them, so the regions replay the numbers the pass
        measured with rather than the store's."""
        for stage, locality in zip(stages, localities, strict=True):
            key = (a, _stage_identity(stage))
            if locality.stat_keys and key not in self._measured_statistics and key not in self._unmeasurable:
                self._wanted_measurements.setdefault(key[1], {})[a] = locality
        self._awaiting_measurement.add(a)

    def _measurement_depths(self, stage: object, scopes: dict[int, Attribute]) -> dict[int, dict[str, int]]:
        """How deep each key a plan waits on is stacked in the copies' scopes, before ``stage`` runs whole."""
        wanted = self._wanted_measurements.get(id(stage), {})
        return {
            a: {key: scopes[a]._count_key(key) for key in locality.stat_keys}
            for a, locality in wanted.items()
            if a in scopes
        }

    def _keep_measurements(
        self, stage: object, scopes: dict[int, Attribute], depths: dict[int, dict[str, int]]
    ) -> None:
        """After ``stage`` ran whole: a copy's measurement is what the stage pushed on top of every key it
        was asked for, read now, before a later stage records the same keys over it."""
        wanted = self._wanted_measurements.get(id(stage), {})
        for a, before in depths.items():
            scope = scopes[a]
            if all(scope._count_key(key) > depth for key, depth in before.items()):
                self._measured_statistics[(a, id(stage))] = {key: scope[key] for key in sorted(before)}
            else:
                self._unmeasurable.add((a, id(stage)))
            del wanted[a]

    def _apply_chain(
        self,
        tensor: torch.Tensor,
        transforms: Sequence[Stage],
        attribute: Attribute,
        entry: str,
        record: bool = False,
    ) -> torch.Tensor:
        """Apply stages in order on an assembled tensor, writing each Save's cache under ``entry``.

        The one whole-volume applicator: ``_load`` drives it with the case's own name and ``record``,
        which keeps what a stage measures for the plans waiting on it; the expansion fallback drives it
        with a copy's name.
        """
        self._records_source = None  # a stage re-records the case it is called on
        for transform_function in transforms:
            # The copies share what the transforms produce, so a transform's measurement is every copy's.
            wanted = self._wanted_measurements.get(id(transform_function), {}) if record else {}
            scopes = dict.fromkeys(wanted, attribute)
            depths = self._measurement_depths(transform_function, scopes)
            # What a measurement reads and the stage's whole-volume call does not leave: asked for, then taken back.
            transient = {key for locality in wanted.values() for key in locality.stat_keys - locality.recorded}
            if transient:
                attribute[MEASURING_STATISTICS] = 1.0
            tensor = transform_function(self.name, tensor, attribute)
            self._keep_measurements(transform_function, scopes, depths)
            if transient:
                attribute.pop(MEASURING_STATISTICS)
                before = next(iter(depths.values()), {})
                for key in transient:
                    while attribute._count_key(key) > before.get(key, 0):
                        attribute.pop(key)
            if isinstance(transform_function, Save):
                dataset, group_dest = save_destination(transform_function, self.dataset, self.group_dest)
                dataset.write(group_dest, entry, tensor.cpu().numpy(), attribute)
        return tensor

    def _load_augmentation(self, data_augmentations_list: list[DataAugmentationsList]) -> None:
        start_index = 1
        for data_augmentations in data_augmentations_list:
            self._load_augmentation_group(start_index, data_augmentations)
            start_index += data_augmentations.nb
        self.augmentationLoaded = len(self.augmented_data) == self.total_augmentations

    def _load_augmentation_group(self, start_index: int, data_augmentations: DataAugmentationsList) -> None:
        if data_augmentations.nb == 0:
            return

        indices = range(start_index, start_index + data_augmentations.nb)
        if all(index in self.augmented_data for index in indices):
            return

        # The case tensor itself, once per copy. A draw must not write into the tensor it is handed:
        # it returns a fresh tensor or a view (Foreign clones for a class that might), so a copy a
        # draw did not select IS the case. A clone per copy was 640 MiB and 0.22 s for 10 copies of a
        # 64 MiB case, per group, per case, per epoch under inline augmentation.
        a_data = [self.data[0] for _ in range(data_augmentations.nb)]
        # The copy's own scope, so a draw describing the whole case records there what a streamed
        # region will later be seeded with.
        a_attributes = [self.cache_attributes[index] for index in indices]
        scopes = dict(zip(indices, a_attributes, strict=True))
        for data_augmentation in data_augmentations.data_augmentations:
            if data_augmentation.groups is None or self.group_dest in data_augmentation.groups:
                depths = self._measurement_depths(data_augmentation, scopes)
                a_data = data_augmentation(self.name, self.index, a_data, a_attributes)
                self._keep_measurements(data_augmentation, scopes, depths)

        for index, data in zip(indices, a_data, strict=False):
            self.augmented_data[index] = data
        self.augmentationLoaded = len(self.augmented_data) == self.total_augmentations

    def _augmentation_group(self, a: int) -> tuple[int, DataAugmentationsList]:
        """The augmentation list copy *a* belongs to, and the copy index that list starts at."""
        start_index = 1
        for data_augmentations in self.data_augmentations_list:
            if start_index <= a < start_index + data_augmentations.nb:
                return start_index, data_augmentations
            start_index += data_augmentations.nb
        raise IndexError(f"Augmentation index {a} out of range for dataset '{self.name}'.")

    def _augmentation_stages(self, a: int) -> list[Stage]:
        """The augmentations copy *a* is made of, each bound to it.

        Copy 0 is made of none: it is the tensor the transforms produced, which is why it is the one
        copy with a counterpart on disk to stream from. The rest carry their list's draw, minus
        whatever that draw does not address to this group.
        """
        if a == 0:
            return []
        start_index, data_augmentations = self._augmentation_group(a)
        return [
            AugmentedStage(data_augmentation, self.index, a - start_index)
            for data_augmentation in data_augmentations.data_augmentations
            if data_augmentation.groups is None or self.group_dest in data_augmentation.groups
        ]

    def _expand_tail(self, a: int) -> list[Stage]:
        """The per-copy tail of an :class:`Expand` chain, as copy ``a`` runs it.

        The tail IS the declared order: a transform stays itself, a draw is bound to this copy. The
        two kinds are one species downstream (one contract to plan, one signature to call), so they
        can be written in any order.
        """
        if a == 0:
            # Copy 0 is the case itself: it carries no draw, so the tail is its transforms alone --
            # the same landing __init__ folds, and what a probe or a header asks for by default.
            return [stage for stage in self._expand_post if not _is_draw(stage)]
        return [
            AugmentedStage(stage, self.index, a - 1, expanded=True) if _is_draw(stage) else stage
            for stage in self._expand_post
        ]

    def _get_tensor(self, a: int) -> torch.Tensor:
        if a == 0:
            return self.data[0]
        if a not in self.augmented_data:
            self._load_augmentation_group(*self._augmentation_group(a))
        return self.augmented_data[a]

    def copy_entry(self, a: int) -> str:
        """The entry name copy ``a`` writes (and resumes) under, behind this chain's ``Expand``.

        Copy 0 is the case itself, and so is every copy of a chain with no ``Expand``.
        """
        if self._expand is None or a == 0:
            return self.name
        return self._expand.entry(self.name, a)

    def _read_disk_statistics(
        self,
        source_dataset: Dataset,
        source_group: str,
        source_entry: str,
        channels: list[int] | None,
        keys: Iterable[str] | None = None,
    ) -> dict[str, float]:
        """Read (and memoize) the whole-volume statistics of one on-disk group for this case.

        ``read_data_statistics`` scans the stored volume without materializing it, but it is a full
        pass: memoized per (dataset, group, entry, channels) so a per-patch consumer does not re-scan
        once per patch. ``keys`` is what the stage asked for (``min``, ``max_per_channel``, ...): a
        request without a moment is scanned for its extrema only, in the stored dtype.
        """
        selected = tuple(channels) if channels is not None else None
        # A scan that folded the moments serves every request; an extrema-only one serves only
        # the extrema, and is kept under its own key beside a later full one.
        full = (source_dataset, source_group, source_entry, selected, True)
        key = full if needs_moments(keys) else (*full[:4], "nonzero" if asks_nonzero(keys) else False)
        if full in self._disk_statistics and not asks_nonzero(keys):
            return self._disk_statistics[full]
        return self._scanned(
            key, lambda: source_dataset.read_data_statistics(source_group, source_entry, channels, keys)
        )

    def _scanned(
        self, memo: tuple[Any, ...], scan: Callable[[], dict[str, Any]], shared: bool = True
    ) -> dict[str, Any]:
        """What ``scan`` folds of a stored volume, ``memo`` naming its dataset, group and entry, then the statistic: once
        for the case, and, where its name says all of it (``shared``: not a stage's own, set by the stage), once for every
        prediction on the image a session holds (``of_image``)."""
        if memo not in self._disk_statistics:
            image = shared and memo[:3] == (self.dataset, self.group_src, self.name)
            header = self.stored_attributes if image else Attribute()
            self._disk_statistics[memo] = of_image(header, ("statistics", *memo[3:]), scan)
        return self._disk_statistics[memo]

    def _require_statistics(self) -> None:
        """Run-time entry: from here on the plan seeds the statistics it deferred, and a plan resolved
        without them is resolved again. Called by every path that reads data through the plan."""
        if self._statistics_seeded:
            return
        self._statistics_seeded = True
        if self._statistics_deferred:
            self._statistics_deferred = False
            self._invalidate_stream_plans()

    def warm_stream_statistics(
        self, copies: Sequence[int] = (0,), apply_augmentations: bool = True, fits: bool = True, loads: bool = False
    ) -> bool:
        """Read now the statistics the copies' streamed plans will want, and resolve those plans, in the
        process that forks the workers.

        A disk statistic describes the case as STORED, so it is the same number for every reader and
        for every epoch; but the memo holding it lives on this manager, and a DataLoader worker that
        is not persistent is forked anew for each epoch. Filled before the fork, the scan happens
        once for the run instead of once per worker per epoch. A chain that wants no statistic
        resolves its plan here and reads nothing. ``fits``: the memory budget holds a whole-volume pass over the case.
        ``loads``: a case that waits for a pass is loaded whole by its reader, which measures as it serves, so nothing
        is measured ahead of it. Whether a pass read the whole volume and a copy then streams.
        """
        # A probe resolves the plans with the statistics still deferred, so it reads nothing: a case none of
        # whose copies can stream, and that no pass would change, is left alone rather than scanned.
        streams = [self.can_stream_patch(a, apply_augmentations) for a in copies]
        if not any(streams) and not self._awaiting_measurement.intersection(copies):
            return False
        # The store's statistics reach the plans before any pass, so a pass runs under the seeds the regions
        # replay.
        self._require_statistics()
        answered = -1
        passed = False
        while True:
            refused = [a for a in copies if not self.can_stream_patch(a, apply_augmentations)]
            known = len(self._measured_statistics) + len(self._unmeasurable)
            # A case in hand is served whole, and unloading it would take it from under its buffer; a pass
            # that answered nothing new would answer nothing the next time either.
            waits = self._awaiting_measurement.intersection(refused)
            if not waits or loads or self.loaded or known == answered:
                return passed and len(refused) < len(copies)
            answered = known
            if self._measure_by_regions(refused, fits):
                continue
            # A stage here wants its own input, which the chain has changed, and only a pass over the volume
            # can say it: one pass for every copy and every stage waiting on it. Nothing a selected draw
            # changed precedes the stage (the plan refuses when one does), so the number holds for every
            # epoch.
            self.load(self.transforms, self.data_augmentations_list, load_augmentations=apply_augmentations)
            self.unload()
            self.unload_augmentation()
            passed = True

    def received_blocks(
        self,
        a: int,
        stages: list[Stage],
        dataset: Dataset,
        group: str,
        entry: str,
        attribute: Attribute,
        shape: Sequence[int],
        in_order: bool = False,
    ) -> Callable[[], Iterator[tuple[tuple[slice, ...], np.ndarray]]] | None:
        """The volume copy ``a``'s ``stages`` leave of a stored entry of spatial ``shape``, never held whole: a factory of
        passes over it, each region with its place, or ``None`` where a stage cannot serve a region. The regions are the
        sweep's, read one at a time: priced on this rank's budget, the channels and the windows of the stages, and one
        the budget cannot hold is refused by name. ``in_order``, they are whole planes, by the pieces the statistics of
        a volume in hand are folded in, so that a running mean over them is that volume's to the bit; ``None`` too where
        the budget holds no such piece."""
        self._require_statistics()
        landing, probe = list(shape), Attribute(attribute)
        for stage in stages:
            landing = self._fold_case_state(stage, landing, probe)
        self._adopt_case_facts(probe, attribute := Attribute(attribute))
        streams, plans, _, _ = self._plan_stream_region(
            a, stages, dataset, group, entry, Attribute(attribute), list(shape), landing_shape=landing
        )
        if not streams:
            return None
        source = _PatchStreamSource(dataset, group, entry, [0, *shape], stages, plans)
        channels = int(dataset.get_infos(group, entry)[0][0])
        granularity = self._entry_granularity(dataset, group, entry)
        sizer = self._sizer(landing, channels, plans, stages, granularity)
        # Measured, not written: a unit reads as fast as the growth's tallest region, and holds less.
        sizer.budget_bytes, sizer.growth_units = self._sweep_budget_bytes or rank_budget_bytes(), 1
        if in_order:
            tile = sizer.planes_tile(piece_rows([sizer.chain_channels()[1], *landing]))
        else:
            tile = sizer.sweep_tile(0)
        if tile is None:
            return None
        return lambda: (
            (target, _host_array(self._replay_streamed_region(source, target, Attribute(attribute), None)[0]))
            for target in _sweep_targets(landing, tile)
        )

    def _measure_by_regions(self, copies: Sequence[int], fits: bool) -> bool:
        """Measure the statistics a waiting stage wants of its own input over the regions the stages before it serve,
        none held whole: the extrema always, the others where no whole-volume pass ``fits`` the budget. Whether it
        measured any; a stage's own ``Statistic:``, or a source this run has still to write (a ``Save`` cache), is left
        to the whole-volume pass."""
        measured = False
        for a in copies:
            if a not in self._waiting_chains:
                continue
            stages, dataset, group, entry, attribute, shape = self._waiting_chains[a]
            if not dataset.is_dataset_exist(group, entry):
                continue
            for index, stage in enumerate(stages):
                locality = self._wanted_measurements.get(id(stage), {}).get(a)
                if locality is None or any(key.startswith("Statistic:") for key in locality.stat_keys):
                    continue
                if fits and not locality.stat_keys <= _EXTREMA:
                    continue
                folded = not locality.stat_keys.intersection(_STREAM_STATS) <= _EXTREMA
                source = (a, stages[:index], dataset, group, entry, attribute, shape)
                # Of blocks smaller than a plane, a moment is that of the whole volume but for its last bits.
                regions = (folded and self.received_blocks(*source, in_order=True)) or self.received_blocks(*source)
                if regions is None:
                    break  # a stage before it waits too: the whole-volume pass measures both
                statistics = _statistics_over(regions, locality)
                # No selected draw precedes a waiting stage: it is handed the same volume in every copy of the source.
                wanted = self._wanted_measurements[id(stage)]
                for same in [c for c in wanted if self._waiting_chains[c][1:4] == (dataset, group, entry)]:
                    self._measured_statistics[(same, id(stage))] = statistics
                    del wanted[same]
                measured = True
        if measured:
            self._awaiting_measurement.clear()
            self._invalidate_stream_plans()
        return measured

    def _store_seed(
        self,
        source_dataset: Dataset,
        source_group: str,
        source_entry: str,
        loc: PatchLocality,
    ) -> tuple[tuple[str, str], ...]:
        """The store's statistics a stage is seeded with, as the scope spells them."""
        wanted, seed = sorted(loc.stat_keys), Attribute()
        # A percentile, numpy's to the value, or the stage's own statistic, by bounded passes over the stored volume:
        # of the channels the stage declares, as the moments below.
        channels = tuple(loc.stat_channels) if loc.stat_channels is not None else None
        for key in [key for key in wanted if key.startswith(("Percentile:", "Statistic:"))]:

            def scan(key: str = key) -> dict[str, Any]:
                if key.startswith("Statistic:"):
                    return {key: cast(Callable, loc.measure)(source_dataset, source_group, source_entry)}
                quantile = float(key.partition(":")[2]) / 100
                return {key: source_dataset.read_data_quantile(source_group, source_entry, quantile, loc.stat_channels)}

            memo = (source_dataset, source_group, source_entry, key, channels)
            seed[key] = float(self._scanned(memo, scan, shared=not key.startswith("Statistic:"))[key])
        moments = [key for key in wanted if key not in seed]
        stats = (
            self._read_disk_statistics(
                source_dataset, source_group, source_entry, loc.stat_channels, [_STREAM_STATS[key] for key in moments]
            )
            if moments
            else {}
        )
        for key in moments:
            value = stats.get(_STREAM_STATS[key])
            if value is None:
                continue
            if key.endswith("PerChannel"):
                seed[key] = np.asarray(value, dtype=np.float32)
            elif key in {"Mean", "Std"}:
                seed[key] = np.asarray([value], dtype=np.float32)
            else:
                seed[key] = value
        return tuple((key, seed[key]) for key in wanted if key in seed)

    def _affords_halo(self, a: int, halo: tuple[int, ...]) -> bool:
        """Whether a halo of this radius still buys copy *a* anything over loading the volume.

        Every patch pays the halo on every side and the patches tile the volume, so streaming a case
        reads ``prod(1 + 2 * halo_k / patch_k)`` times its bytes. Half a patch doubles every axis: 8x
        the reads in 3D; a halo of one whole patch is 27x, while the saving is still one volume.
        """
        patch_size = self.patch.patch_size
        extent = (
            self.shapes[a]
            if patch_size is None or all(p == 0 for p in patch_size)
            else [min(p, s) for p, s in zip(patch_size, self.shapes[a], strict=False)]
        )
        return all(
            radius <= _MAX_HALO_FRACTION * size
            for radius, size in zip(_halo_radii(halo, len(extent)), extent, strict=False)
        )

    def _plan_stream_region(
        self,
        a: int,
        stages: list[Stage],
        source_dataset: Dataset,
        source_group: str,
        source_entry: str,
        cache_attribute: Attribute,
        source_spatial_shape: list[int],
        landing_shape: list[int] | None = None,
        seed_statistics: bool = True,
    ) -> tuple[bool, tuple[_ReadStagePlan, ...], Attribute, str | None]:
        """Validate a chain's locality declarations and plan its region stages, which compose.

        Returns ``(streamable, stage_plans, evolved, refusal)``: ``refusal`` names the stage and the
        reason when the chain cannot stream; ``evolved`` is the case state the plan leaves. The chain
        streams when every stage is pointwise, a region kind (``HALO``/``ORIENTATION``/``CROP``/
        ``REGRID``, each pulling through the one before it) or a ``GLOBAL_STAT`` the source can serve;
        each stage declares against the geometry the stages before it left, and a shape fold that does
        not land on ``landing_shape`` refuses. ``seed_statistics=False`` defers a statistic to the
        sweep of a cache not materialized yet. A transform and a draw are planned alike.
        """
        evolved = Attribute(cache_attribute)
        shape = shape0 = [int(extent) for extent in source_spatial_shape]
        localities: list[PatchLocality] = []
        plans: list[_ReadStagePlan] = []

        def refuse(reason: str) -> tuple[bool, tuple[_ReadStagePlan, ...], Attribute, str]:
            """A refusal carries the state folded so far, so the caller can still read the geometry
            the chain reached before the stage that stopped it."""
            return False, (), evolved, reason

        # Behind a cache still to write, its header is not known: asked once it is.
        if seed_statistics and (lost := self._lost(stages, cache_attribute)):
            return refuse(lost)
        waiting: list[str] = []
        for stage_index, stage in enumerate(stages):
            loc = stage.patch_locality(Attribute(evolved))
            localities.append(loc)
            seed: tuple[tuple[str, str], ...] = ()
            kept: frozenset[str] = loc.stat_keys
            label = f"stage {stage_index} '{_stage_name(stage)}'"
            if loc.kind in (LocalityKind.WHOLE_VOLUME, LocalityKind.SLAB):
                # SLAB is a write-side contract: its side effect needs the slab's place in the
                # OUTPUT, which a patch read has no notion of. A stage that is whole-volume only
                # because something was left undeclared says so itself (PatchLocality.reason).
                return refuse(f"{label} declares {loc.kind.name}: {loc.reason or 'it needs the whole volume'}.")
            if loc.kind is LocalityKind.GLOBAL_STAT or loc.stat_keys:
                # A region stage may want a statistic of its input too (a B-spline clipped to its range).
                # The seed is the STORED volume's statistic; otherwise ([Clip(-200, 400), Standardize()])
                # every patch would be standardized by the pre-Clip statistic: fall back to the whole volume.
                identity = (a, _stage_identity(stage))
                measured = self._measured_statistics.get(identity)
                # A stage with no key of its own scans the case as stored (a masked bound), not the cache it reads.
                store_seeds = stat_seed_valid(localities[:-1], loc.stat_keys) and (
                    bool(loc.stat_keys)
                    or (source_dataset, source_group, source_entry) == (self.dataset, self.group_src, self.name)
                )
                if not store_seeds:
                    # The stored volume's statistic describes the wrong tensor, but a whole-volume
                    # pass over this case may already have measured the right one on this stage's own
                    # input. That number is the one the whole-volume route uses, so a region seeded
                    # with it lands on the same values.
                    # A pass measures the stage's input as it was under the draw that ran. A draw
                    # ahead of the statistic is redrawn every epoch, so that number describes the
                    # previous epoch's copy: reusing it would standardize by a stale case. A draw that
                    # did not select the copy is the identity: behind it, the input is the chain's own.
                    drawn_upstream = any(
                        isinstance(earlier, AugmentedStage) and earlier.selected for earlier in stages[:stage_index]
                    )
                    if drawn_upstream:
                        return refuse(
                            f"{label} needs whole-volume statistics of an input a draw ahead of it"
                            " changes: the draw is redrawn every epoch, so no measurement outlives it."
                            " Put the statistic ahead of the draws, or give the stage its numbers."
                        )
                    if measured is None and (not loc.stat_keys or identity in self._unmeasurable):
                        # A stage seeding itself from the stored volume (a masked bound), or one that records
                        # nothing of its own when it runs whole: only the whole-volume route has its number.
                        return refuse(
                            f"{label} {STATISTIC_AFTER_A_VALUE_CHANGE}, and no whole-volume pass records them for it."
                        )
                    elif measured is None:
                        # Planned on without a seed: a stage after it may refuse for a reason no pass settles,
                        # and every stage waiting on a pass is asked for at once.
                        waiting.append(label)
                unknown = sorted(
                    key
                    for key in loc.stat_keys - _STREAM_STAT_KEYS
                    if not key.startswith(("Percentile:", "Statistic:"))
                )
                if unknown:
                    return refuse(f"{label} needs statistics {unknown} that no source can provide.")
                if measured is not None:
                    # On the stage's own plan, pushed right before it runs, and onto the case state a Save
                    # sweep writes as its header where the whole-volume route records it. Taken over the store's
                    # statistic too: the stages after it were measured by a pass that ran with this number.
                    seed = tuple(measured.items())
                    kept = loc.recorded
                    for stat_key, value in seed:
                        if stat_key in kept:
                            evolved[stat_key] = value
                elif store_seeds and seed_statistics and self._statistics_seeded:
                    # The store's numbers, on the stage's own plan and nowhere else: the case attribute,
                    # the backup a whole-volume load starts from and a Save header carry what the stage
                    # records, which is the seed only where that route records it under the same name.
                    seed = self._store_seed(source_dataset, source_group, source_entry, loc)
                    kept = loc.recorded
                    for stat_key, value in seed:
                        if stat_key in kept:
                            evolved[stat_key] = value
                elif store_seeds and seed_statistics:
                    self._statistics_deferred = True
            if loc.kind is LocalityKind.HALO and not self._affords_halo(a, loc.halo):
                return refuse(
                    f"{label} declares a halo of {loc.halo} that is too wide for this grid to be worth"
                    " reading (over half the patch extent per axis)."
                )
            plan = self._plan_read_stage(stage, loc, shape, evolved, seed, kept)
            plans.append(plan)
            shape = list(plan.out_shape)
        expected = landing_shape if landing_shape is not None else self.shapes[a]
        if shape != [int(extent) for extent in expected]:
            return refuse(
                f"the chain's shapes fold to {shape} but the target grid is"
                f" {[int(extent) for extent in expected]}: a stage's shape map is missing or wrong."
            )
        if waiting:
            self._waiting_chains[a] = (
                list(stages),
                source_dataset,
                source_group,
                source_entry,
                Attribute(cache_attribute),
                list(shape0),
            )
            self._wait_for_a_pass(a, stages, localities)
            return refuse(
                f"{waiting[0]} {STATISTIC_AFTER_A_VALUE_CHANGE}: the stored volume's statistic is not this"
                " stage's input."
            )
        return True, tuple(plans), evolved, None

    def _plan_read_stage(
        self,
        stage: Stage,
        loc: PatchLocality,
        shape: list[int],
        evolved: Attribute,
        seed: tuple[tuple[str, str], ...] = (),
        kept: frozenset[str] = frozenset(),
    ) -> "_ReadStagePlan":
        """One stage's slot in the composed plan: its shapes, its pull map, and the case state it
        leaves for the stages after it and for the header the sweep ships
        (``write_stream_cache_attribute``, stated by every stage, region or not)."""
        if not loc.kind.is_region:
            plan = _ReadStagePlan(loc.kind, tuple(shape), tuple(shape), None, measured=seed, kept=kept)
        elif loc.kind is LocalityKind.HALO:
            halo = _HaloPull(_halo_radii(loc.halo, len(shape)), list(shape))
            plan = _ReadStagePlan(loc.kind, tuple(shape), tuple(shape), halo, measured=seed, kept=kept)
        else:
            # ORIENTATION / CROP / REGRID: the stage's own remap, on the state the stages before it left.
            pull = _RemapPull(stage.stream_region_source, list(shape), Attribute(evolved), self.name)
            measured = getattr(stage, "measured_region_source", None)
            run_pull = (
                _RemapPull(measured, list(shape), Attribute(evolved), self.name)
                if measured is not None and getattr(stage, "measures_at_run", False)
                else None
            )
            out = self._stage_out_shape(stage, shape, Attribute(evolved))
            folds_ahead = run_pull is None or not getattr(stage, "measures_from_data", True)
            plan = _ReadStagePlan(loc.kind, tuple(shape), tuple(out), pull, run_pull, folds_ahead, seed, kept)
        stage.write_stream_cache_attribute(evolved, list(shape), self.name)
        return plan

    def _stage_out_shape(self, stage: Stage, shape: list[int], attribute: Attribute) -> list[int]:
        """The spatial shape one stage folds ``shape`` to: a transform's map or a draw's own.

        The one dispatch between the two Stage species: a ``Transform`` restates its fold as
        ``transform_shape``, an :class:`AugmentedStage` as its draw's ``stream_shape``. Shape only:
        the geometry transition is :meth:`_fold_case_state`'s half.
        """
        self._records_source = None  # transform_shape records the case state it is handed
        if not isinstance(stage, Transform):
            return [int(e) for e in cast(AugmentedStage, stage).stream_shape(list(shape))]
        if not stage.memoize_shape:  # it may keep records of its own, which the last fold sets
            return [int(e) for e in stage.transform_shape(self.group_src, self.name, list(shape), attribute)]
        # Less the box the case keeps from its landing fold, which its later folds start with (_adopt_case_facts).
        state = [item for item in dict.items(attribute) if not _is_case_fact(item[0])]
        key = (id(stage), tuple(shape), tuple(sorted(state)))
        try:
            known = self._folds.get(key)
        except TypeError:  # a value set past Attribute's text (dict.update): no state to key the fold on
            warnings.warn(
                f"'{type(stage).__name__}' declares memoize_shape, but the case's attributes hold a value that is not"
                " text: its fold is asked every time.",
                KonfAIWarning,
                stacklevel=2,
            )
            return [int(e) for e in stage.transform_shape(self.group_src, self.name, list(shape), attribute)]
        # Asked again on the same state, the fold answers what the stage gave, and writes again what it wrote there.
        if known is None:
            if len(self._folds) >= FOLDS_KEPT:  # every epoch's draws hand the stages after them new states
                self._folds.clear()
            before = dict(attribute)
            out = [int(e) for e in stage.transform_shape(self.group_src, self.name, list(shape), attribute)]
            after = dict(attribute)
            written = {k: v for k, v in after.items() if k not in before or before[k] != v}
            known = self._folds[key] = (out, written, tuple(k for k in before if k not in after))
        else:
            dict.update(attribute, known[1])
            for removed in known[2]:
                dict.pop(attribute, removed, None)
        return list(known[0])

    def _fold_case_state(self, stage: Stage, shape: list[int], attribute: Attribute) -> list[int]:
        """Fold one stage over the evolving case state: the shape through its map, the geometry
        through its stated transition, the idiom :meth:`_plan_read_stage` runs per region stage.

        Every landing fold goes through here, so a stage is judged on the state the stages before it
        left rather than on the stored header: a second ``Resample`` sees the first one's spacing.
        """
        out = self._stage_out_shape(stage, shape, attribute)
        stage.write_stream_cache_attribute(attribute, list(shape), self.name)
        return out

    @staticmethod
    def _adopt_case_facts(folding: Attribute, case: Attribute) -> None:
        """Keep what a landing fold computed about the CASE (Crop's content-derived box) off its walk
        state. The geometry the fold evolved is the walk's own; the box is expensive, immutable per
        case, and read by every later fold, the streamed replays and the run. An empty box's mark goes with it."""
        for key, value in dict.items(folding):
            if _is_case_fact(key):
                dict.setdefault(case, key, value)

    def header_of_copy(self, a: int, header: Attribute) -> Attribute:
        """The case's ``header`` with the boxes of copy ``a``: a ``Crop`` behind an ``Expand`` finds one per copy."""
        header = _as_stored(header)
        self._adopt_case_facts(self.cache_attributes_bak[a], header)
        return header

    def chain_stages(self, a: int = 0) -> list[Stage]:
        """The ordered stages copy ``a`` is made of: the one definition of what a copy IS.

        Behind an :class:`Expand`, the shared prefix, the copy's own draw at the marker's position,
        then the per-copy tail. Without one, the chain itself with any draw appended last: the
        training order, where an augmentation is a copy of the chain's whole result.
        """
        if self._expand is None:
            return [*self.transforms, *self._augmentation_stages(a)]
        return [*self._expand_pre, *self._expand_tail(a)]

    def _resolve_patch_stream_source(self, a: int, apply_augmentations: bool = True) -> _PatchStreamSource | None:
        key = (a, apply_augmentations)
        if key in self._patch_stream_sources:
            return self._patch_stream_sources[key]

        source_dataset = self.dataset
        source_group = self.group_src
        source_entry = self.name
        source_shape = list(self.base_shape)
        # Plan from the case as STORED (the pristine backup), never from the live attribute: the live
        # one carries what earlier patches or epochs wrote, and planning from it would hand a stage
        # its own output as the description of its input on every epoch after the first.
        stream_cache_attribute = self.header_of_copy(a, self.cache_attributes_bak[0])
        pending: list[_PendingSweep] = []
        trailing_transforms: list[Stage] = []
        sweep_refusal: str | None = None
        # The entry name Saves write under: the case's own before the Expand marker, the copy's own
        # after it. `splice_at` is where the per-copy stages begin WITHIN the current segment (None =
        # the segment is entirely shared), which the expansion engine reads to share one read pass.
        entry = self.name
        splice_at: int | None = None
        past_expand = False
        swept: Save | None = None  # the Save whose cache, still to write, the current segment reads

        walked: list[Stage] = (
            list(self.transforms) if self._expand is None else [*self._expand_pre, self._expand, *self._expand_tail(a)]
        )
        for transform in walked:
            if isinstance(transform, Expand):
                # The marker is replaced by the copy's own draw: everything before it is the case's,
                # everything after it (including every Save destination) is the copy's.
                splice_at = len(trailing_transforms)
                past_expand = True
                entry = self.copy_entry(a)
                continue
            if isinstance(transform, Save):
                dataset, group = save_destination(transform, self.dataset, self.group_dest)
                if not self._rewrite_saves and dataset.is_dataset_exist(group, entry):
                    source_dataset, source_group, source_entry = dataset, group, entry
                    source_shape, boundary_attributes = dataset.get_infos(group, entry)
                    source_shape = list(source_shape)
                    # Streaming from a Save cache: the stored volume is the cache, so the stages after
                    # the boundary read its geometry and what its stages recorded, as a whole-volume resume does.
                    stream_cache_attribute = self.behind_cache(
                        transform, boundary_attributes, self.header_of_copy(a, self.cache_attributes_bak[0])
                    )
                    swept = None
                    pending.clear()
                    trailing_transforms = []
                    # A satisfied per-copy cache already holds the draw: the new segment is entirely
                    # per-copy, which `splice_at = 0` says.
                    splice_at = 0 if past_expand else None
                    sweep_refusal = None
                    continue
                planned, planned_attribute, planned_refusal = self._plan_save_sweep(
                    dataset,
                    group,
                    entry,
                    trailing_transforms,
                    splice_at if splice_at is not None else len(trailing_transforms),
                    source_dataset,
                    source_group,
                    source_entry,
                    source_shape,
                    stream_cache_attribute,
                    swept,
                    seed_statistics=not pending,
                )
                if planned is not None and planned_attribute is not None:
                    stream_cache_attribute = planned_attribute
                    swept = transform
                    source_dataset, source_group, source_entry = dataset, group, entry
                    source_shape = [source_shape[0], *planned.out_spatial]
                    pending.append(planned)
                    trailing_transforms = []
                    splice_at = 0 if past_expand else None
                    continue
                # An unplannable Save stays in the chain, where its WHOLE_VOLUME declaration refuses
                # the whole plan: keep the sweep's own reason, or the chain-level one would only
                # ever say "Save needs the whole volume" and mask the actual cause.
                if sweep_refusal is None:
                    sweep_refusal = planned_refusal
            trailing_transforms.append(transform)

        # What copy `a` is. Without an Expand, the training order: the trailing transforms, then its
        # own draw appended last. With one, the draw was spliced at the marker above. Either way the
        # whole thing is planned as one chain.
        if self._expand is None:
            stages = trailing_transforms + (self._augmentation_stages(a) if apply_augmentations else [])
        else:
            stages = trailing_transforms

        streamable, stage_plans, evolved, chain_refusal = self._plan_stream_region(
            a,
            stages,
            source_dataset,
            source_group,
            source_entry,
            stream_cache_attribute,
            list(source_shape[1:]),
            seed_statistics=not pending,
        )
        if not streamable:
            self._stream_refusals[key] = sweep_refusal or chain_refusal or "the chain cannot stream."
            self._patch_stream_sources[key] = None
        elif pending:
            # The pending source only answers the regime probes: no attribute is persisted and no
            # patch flows from it: the sweeps run at first data access, and the source is then
            # re-resolved from the materialized caches (the satisfied-Save path above).
            self._patch_stream_sources[key] = _PatchStreamSource(
                source_dataset, source_group, source_entry, source_shape, stages, stage_plans, tuple(pending)
            )
        else:
            if not self.loaded:
                # A loaded case keeps what its whole-volume pass recorded: the plan's measured statistics
                # reach the attribute only through a streamed region, and none is read while it is loaded.
                self.cache_attributes[a] = Attribute(stream_cache_attribute)
            self.cache_attributes_bak[a] = Attribute(stream_cache_attribute)
            self._patch_stream_sources[key] = _PatchStreamSource(
                source_dataset, source_group, source_entry, source_shape, stages, stage_plans
            )
        # The state the whole plan lands on, kept for consumers that need the LANDED geometry without
        # re-walking the chain. Recorded only when the plan HOLDS: a refused plan folded as far as the
        # stage that refused, and half a fold is a Spacing from before the resample meant to change
        # it. An unset key is what lets ``landed_attributes`` answer with the stored state.
        if streamable:
            self._stream_evolved[key] = Attribute(evolved)
        return self._patch_stream_sources[key]

    def _plan_save_sweep(
        self,
        destination: Dataset,
        group: str,
        entry: str,
        segment: list[Stage],
        copy_stage_start: int,
        source_dataset: Dataset,
        source_group: str,
        source_entry: str,
        source_shape: list[int],
        base_attributes: Attribute,
        swept: Save | None,
        seed_statistics: bool,
    ) -> tuple[_PendingSweep | None, Attribute | None, str | None]:
        """Plan the materialization of one unsatisfied :class:`Save`, or refuse with the reason and
        leave it on the whole-volume path: the segment feeding it must itself stream, and the
        destination must serve region writes (probed by capability). Returns ``(sweep, evolved,
        None)`` on success and ``(None, None, reason)`` on refusal."""
        if self._sweep_failure is not None:
            return (
                None,
                None,
                f"an earlier sweep failed for this case, so every Save takes the whole-volume"
                f" path. {self._sweep_failure}",
            )
        if not env_flag("KONFAI_STREAMED_WRITES", True):
            return None, None, "KONFAI_STREAMED_WRITES=0 disables streamed writes."
        landing = [int(extent) for extent in source_shape[1:]]
        probe = Attribute(base_attributes)
        for stage in segment:
            landing = self._fold_case_state(stage, landing, probe)
        planning = Attribute(base_attributes)
        streamable, stage_plans, evolved, refusal = self._plan_stream_region(
            0,
            segment,
            source_dataset,
            source_group,
            source_entry,
            planning,
            [int(extent) for extent in source_shape[1:]],
            landing_shape=landing,
            seed_statistics=seed_statistics,
        )
        if not streamable:
            return None, None, refusal
        if not destination.can_stream_data(evolved):
            return (
                None,
                None,
                f"destination '{destination.filename}' cannot serve region writes for this entry"
                " (h5 and omezarr always can; mha, nii, nii.gz and nrrd with image geometry).",
            )
        sweep = _PendingSweep(
            destination,
            group,
            entry,
            list(segment),
            source_dataset,
            source_group,
            source_entry,
            list(source_shape),
            tuple(landing),
            planning,
            min(copy_stage_start, len(segment)),
            stage_plans,
            swept,
        )
        return sweep, evolved, None

    def sweep_segments(self, a: int = 0, apply_augmentations: bool = False) -> list[SweepSegment] | None:
        """Every segment the streamed route sweeps: one per unsatisfied ``Save`` (each sweeps ITS
        source) plus the head past the last boundary, read only if stages follow it. ``None`` when the
        chain cannot stream at all.

        Public because three consumers ask it of one plan: what the run will sweep, what the plan
        prices it at, and whether the budget holds a region of it.
        """
        source = self._resolve_patch_stream_source(a, apply_augmentations)
        if source is None:
            return None
        segments = [
            SweepSegment(
                sweep.source_dataset,
                sweep.source_group,
                sweep.source_entry,
                [int(extent) for extent in sweep.source_shape],
                list(sweep.out_spatial),
                sweep.stage_plans,
                tuple(sweep.stages),
            )
            for sweep in source.pending_sweeps
        ]
        if source.stage_plans:
            segments.append(
                SweepSegment(
                    source.dataset,
                    source.group,
                    source.entry,
                    list(source.shape),
                    list(source.stage_plans[-1].out_shape),
                    source.stage_plans,
                    tuple(source.stages),
                )
            )
        return segments

    def can_stream_patch(self, a: int, apply_augmentations: bool = True) -> bool:
        return self.stream_refusal(a, apply_augmentations) is None

    def stream_refusal(self, a: int = 0, apply_augmentations: bool = True) -> str | None:
        """Why this copy cannot stream (the reified refusal) or ``None`` when it can.

        Resolves the plan (a probe, never a write) and hands back the first stage-level reason, or,
        past that, the budget one: a chain whose smallest region does not fit is not a chain that
        streams. Routing it away here is what lets the whole-volume pass price and refuse it before a
        byte is written. The fallback stays available, but neither refusal is silent."""
        key = (a, apply_augmentations)
        if key in self._stream_ok:
            return None
        segments = self.sweep_segments(a, apply_augmentations)
        if segments is None:
            return self._stream_refusals.get(key, "the chain cannot stream.")
        try:
            for segment in segments:
                self.sizer_for(segment).sweep_tile()
        except DatasetManagerError as refusal:
            return str(refusal.args[0])
        self._stream_ok.add(key)
        return None

    @property
    def spatial_shape(self) -> list[int]:
        """The spatial extent this case's chain lands on: the source folded by every stage."""
        return list(self.shapes[0])

    @property
    def landed_geometry(self) -> Attribute:
        """The case state the chain's landing fold ends on, draws aside: the geometry its patches are cut on.

        Folded from the header at construction, so reading it costs nothing, unlike :meth:`landed_attributes`.
        """
        return Attribute(self._landed_folding)

    @property
    def landed_channels(self) -> int:
        """The channel count the chain lands on: the stored one, folded through every stage."""
        channels = int(self.base_shape[0])
        for stage in self.chain_stages(0):
            channels = stage.output_channels(channels)
        return channels

    @property
    def stored_attributes(self) -> Attribute:
        """The case as STORED: the geometry of the entry on disk, before any stage ran.

        A copy, and pristine on purpose: the live attribute carries what earlier regions or epochs
        wrote into it.
        """
        return Attribute(self.cache_attributes_bak[0])

    def landed_attributes(self, a: int = 0) -> Attribute:
        """The case state the chain LANDS on: stored geometry folded by every stage's rewrite.

        What an output built FROM the chain's result must carry as its header, where
        :attr:`stored_attributes` is the source's own. Resolved from the plan (a probe, never a
        write); a chain that cannot stream answers with the stored state.
        """
        self._resolve_patch_stream_source(a, apply_augmentations=False)
        evolved = self._stream_evolved.get((a, False))
        return Attribute(evolved) if evolved is not None else self.stored_attributes

    def read_region(self, target: tuple[slice, ...], a: int = 0, apply_augmentations: bool = False) -> torch.Tensor:
        """Run this case's chain over one region of its output, reading only what that region pulls
        (``target`` indexes the spatial axes of :attr:`spatial_shape`; every channel is read). Raises
        rather than falling back (:meth:`stream_refusal` says why beforehand); an unwritten ``Save``
        upstream is swept first (:meth:`_stream_ready`), as on the DataLoader path.
        """
        ready = self._stream_ready(a, apply_augmentations)
        source = self._resolve_patch_stream_source(a, apply_augmentations) if ready else None
        if source is None:
            raise PatchError(
                f"Case '{self.name}' cannot stream its chain, so it cannot serve a region.",
                self.stream_refusal(a, apply_augmentations)
                or self._sweep_failure
                or "See stream_refusal() for the refusing stage.",
            )
        tensor, _attribute, _keys = self._replay_streamed_region(source, target, self.stored_attributes, None)
        return tensor

    @contextlib.contextmanager
    def _chain_device_scope(self, device: "torch.device | None") -> Iterator[None]:
        """Route the chain onto ``device`` for one materialization, restored on every exit path:
        a device that outlived the call would move a later ``get_data()`` onto CUDA inside a
        DataLoader worker."""
        previous = self._chain_device
        self.set_chain_device(device)
        try:
            yield
        finally:
            self._chain_device = previous

    def set_memory_budget(self, budget_bytes: float | None) -> None:
        """The per-rank budget this case's streamed sweeps size their slabs against.

        Public because the budget reaches a manager from more than one door:
        :meth:`~konfai.data.materialize.CaseMaterializer.materialize` takes it as an argument, while a
        reduction only calls :meth:`read_region`, which sweeps pending Saves as a side effect and must
        sweep them under the same bound.
        """
        self._sweep_budget_bytes = budget_bytes

    def set_chain_device(self, device: torch.device | None) -> None:
        """The device this case's chain replays on. Public for the same reason as the budget: a
        reduction only calls :meth:`read_region`, and its members must replay where the fold will run.
        CPU collapses to None: opt-in only, because this machinery also loads training cases inside
        DataLoader workers, where a CUDA default is wrong."""
        self._chain_device = device if device is not None and device.type != "cpu" else None

    def _set_rewrite(self, rewrite: bool) -> None:
        """The rewrite knob the materialization engine sets for one call: under it every
        satisfied-Save probe answers "not written yet" (the read path consults it too, which is
        why the flag and the ledger it resets live here and not on the engine)."""
        if rewrite == self._rewrite_saves:
            return
        # The memoized plans were probed under the other boundary answer: replan, and replan from the
        # case as STORED. An earlier boundary-based plan wrote the OUTPUT's header into the backup, and
        # a rewrite planned from that geometry re-writes untransformed data over the deliverable.
        self._rewrite_saves = rewrite
        self._invalidate_stream_plans()
        self._swept_entries.clear()
        self._sweep_failure = None
        self.cache_attributes_bak = copy.deepcopy(self._cache_attributes_pristine)
        self.cache_attributes = copy.deepcopy(self._cache_attributes_pristine)

    def _stream_ready(self, a: int, apply_augmentations: bool = True) -> bool:
        """Whether this copy can stream its patches, materializing what that requires.

        Resolves the source and, the first time a case whose chain reads through unmaterialized Save
        caches is asked for data, sweeps them and re-resolves from disk. The regime probes
        (``can_stream_patch``) answer from the plan alone and never write."""
        self._require_statistics()
        source = self._resolve_patch_stream_source(a, apply_augmentations)
        if source is None:
            return False
        if not source.pending_sweeps:
            return True
        self._sweep_pending(source.pending_sweeps)
        return not self._sweep_failed and self._resolve_patch_stream_source(a, apply_augmentations) is not None

    def _sweep_pending(self, sweeps: Iterable[_PendingSweep]) -> None:
        """Materialize the pending Save caches in order, stopping at the first failure: they are
        chained, so past a failure the next would read a cache nobody wrote and record its own symptom
        over the cause. Every plan is then dropped."""
        for sweep in sweeps:
            if not self._materialize_save(sweep):
                break
        self._invalidate_stream_plans()

    @property
    def _sweep_failed(self) -> bool:
        return self._sweep_failure is not None

    def _invalidate_stream_plans(self) -> None:
        """Drop every plan and what the reads under it left: the next request replans."""
        self._landed_slabs.clear()
        self._block_reads.clear()
        # A replan rebuilds each copy's case attribute, and its first region fills it again.
        self._stream_attributes_persisted.clear()
        self._patch_stream_sources.clear()
        self._stream_refusals.clear()
        self._stream_ok.clear()
        self._stream_evolved.clear()

    def _materialize_save(self, sweep: _PendingSweep) -> bool:
        """Write one Save cache slab by slab through its segment, re-planned against its source as
        it is on disk now; the cache appears only when complete. On failure the partial entry is
        removed, ``_sweep_failure`` keeps the reason and ``False`` is returned: the case falls back
        to the whole-volume path, or a caller without one raises with the reason."""
        ledger_key = (str(sweep.destination.filename), sweep.group, sweep.entry)
        if ledger_key in self._swept_entries:
            # Already swept by THIS run: under --overwrite the existence probe answers "not written",
            # and re-sweeping a cache the copies share would redo the same work once per copy.
            return True
        if not self._rewrite_saves and sweep.destination.is_dataset_exist(sweep.group, sweep.entry):
            return True
        if sweep.swept is not None:  # written since the plan: its header holds what its stages recorded as they ran
            _shape, header = sweep.source_dataset.get_infos(sweep.source_group, sweep.source_entry)
            sweep = replace(sweep, base_attributes=self.behind_cache(sweep.swept, header, sweep.base_attributes))
        source, evolved, refusal = self._replan_sweep(sweep)
        if source is None:
            # The plan probe said yes and the re-plan against the materialized source says no: that
            # is new information, and it is the whole reason this case is about to cost a volume.
            return self._sweep_failed_because(
                sweep, refusal or "the segment feeding it no longer plans against its materialized source."
            )
        _written, failure = self._sweep(source, sweep, evolved, [_SweepMember(None, sweep, evolved)])
        if failure is not None:
            return self._sweep_failed_because(sweep, failure)
        return True

    def _replan_sweep(
        self, sweep: _PendingSweep, stages: list[Stage] | None = None
    ) -> tuple[_PatchStreamSource | None, Attribute, str | None]:
        """Re-plan STAGES (the sweep's own by default) against the sweep's source as it is on disk
        now: the stream source to replay from and the case state the segment lands with, or the
        refusal (``source`` is then ``None``)."""
        stages = sweep.stages if stages is None else stages
        streamable, plans, evolved, refusal = self._plan_stream_region(
            0,
            stages,
            sweep.source_dataset,
            sweep.source_group,
            sweep.source_entry,
            Attribute(sweep.base_attributes),
            [int(extent) for extent in sweep.source_shape[1:]],
            landing_shape=list(sweep.out_spatial),
        )
        if not streamable:
            return None, evolved, refusal
        source = _PatchStreamSource(
            sweep.source_dataset,
            sweep.source_group,
            sweep.source_entry,
            list(sweep.source_shape),
            stages,
            plans,
        )
        return source, evolved, None

    def _sweep(
        self,
        source: _PatchStreamSource,
        reference: _PendingSweep,
        evolved: Attribute,
        members: list[_SweepMember],
    ) -> tuple[set[Any], str | None]:
        """The block loop every sweep runs: each block of REFERENCE's landing is read once through
        SOURCE (its first block against EVOLVED, so a region stage recording geometry nowhere the case
        can read refuses here), then every :class:`_SweepMember` applies its tail to the block and
        region-writes it into its own stream. Returns the keys written and, when the pass failed, why:
        every stream is then aborted; an interrupt is re-raised."""
        spatial = list(reference.out_spatial)
        channels = int(reference.source_shape[0])
        granularity = self._entry_granularity(source.dataset, source.group, source.entry)

        def sizer_through(member: _SweepMember) -> SegmentSizer:
            # a member's tail is pointwise (its pulls are the block's own): only its channels add to the cost
            return self._sizer(spatial, channels, source.stage_plans, (*source.stages, *member.stages), granularity)

        # Keyed to the segment being swept: ITS stages (the re-planned source's, then the widest member's tail)
        # and ITS store.
        sizer = max(map(sizer_through, members), key=lambda candidate: candidate.chain_channels()[2:])
        try:
            tile, growth = sizer.start()
        except DatasetManagerError as refusal:  # no region fits the budget: a refusal the caller routes, as planned
            return set(), str(refusal.args[0])
        if tile[0] != growth.rows:
            # A cube: its bands grow in multiples of the cube's own height, not of the rows the
            # cube was sized from, so every band starts on the output's chunk grid.
            growth = RegionGrowth(tile[0], growth.cap, growth.budget_bytes)
        depth = sizer.sweep_depth(tile)
        if any(_shares_h5_file(source.dataset, member.sweep.destination) for member in members):
            # The h5 backend holds a per-file lock for a stream's whole life, on the thread that
            # opened it: a read of that file from any other thread waits for the close that the
            # read itself stands in the way of. One thread, where the lock re-enters.
            depth = 0
        # The regions in flight at once: what must have run at a height before its cost is known.
        growth.settle = depth + 2
        # Reading ahead means the reading thread must touch no stage of the chain, so the pull maps
        # are folded on this thread, a few regions ahead of the reader. A stage that sizes its window
        # from the data it reads (a displacement field) cannot be folded ahead.
        folds_ahead = all(plan.folds_ahead for plan in source.stage_plans)
        ahead = depth if folds_ahead else 0
        sweeps = {member.key: member.sweep for member in members}
        headers: dict[Any, Attribute] = {}
        writer = RegionWriter(lambda key, block, header: _open_sweep_stream(sweeps[key], block, spatial, tile, header))

        # The regions, cut one at a time as the growth decides their height, and handed to the
        # reader with their pulls already folded: this thread cuts, the reader reads.
        regions_plan = _RegionPlan(spatial, tile, growth)
        # The stores and the stages are told the reads to come only where the decomposition is fixed,
        # a sweep with no budget to grow under: a growing sweep deviates at its second band and the
        # store keeps what it used last from there on.
        if not growth.budget_bytes:
            hinted = list(_sweep_targets(spatial, tile))
            if folds_ahead:
                self._declare_region_reads([(source, self._region_spans(source, target)) for target in hinted])
            for member in members:
                for stage, plan in zip(member.stages, member.stage_plans, strict=True):
                    stage.plan_region_reads(self.name, [plan.region_context(target, target) for target in hinted])
        pending: queue.Queue = queue.Queue()
        exhausted = False

        def cut_next() -> None:
            nonlocal exhausted
            if exhausted:
                return
            target = regions_plan.next_target()
            if target is None:
                exhausted = True
                pending.put(None)
                return
            pending.put((target, self._region_spans(source, target) if folds_ahead else None))

        for _ in range(ahead + 2):
            cut_next()

        def regions() -> Iterator[tuple[tuple[slice, ...], list[list[slice]], torch.Tensor, Attribute]]:
            while True:
                item = pending.get()
                if item is None:
                    return
                target, spans = item
                if spans is None:
                    spans = self._region_spans(source, target)
                with SWEEP_CLOCK.phase("read"):
                    tensor, attributes = self._read_streamed_region(source, spans)
                yield target, spans, tensor, attributes

        # What the regions HOLD, read by the instrument this route has: the allocator on a device,
        # the process's resident peak on the host. The growth reads it after every region.
        meter = open_held_meter(self._chain_device) if growth.budget_bytes else None
        write, landing = _WriteBehind(writer, depth), _HostLanding()
        current: tuple[slice, ...] | None = None

        # A host allocation that fails in a region's chain is an OutOfMemoryError as a device's is
        # (`host_memory_limit`); one in a write is not: it belongs to a region before `current`.
        on_cuda = self._chain_device is not None and self._chain_device.type == "cuda"

        def consume() -> set[Any]:
            nonlocal current
            with SWEEP_CLOCK.phase("sweep"), _ReadAhead(regions(), ahead) as blocks:
                for index, (target, spans, tensor, attributes) in enumerate(SWEEP_CLOCK.waiting("wait(read)", blocks)):
                    current = target
                    with SWEEP_CLOCK.phase("chain"), out_of_memory_as_torch(on_cuda):
                        tensor, region_attribute, keys_before = self._apply_streamed_region(
                            source,
                            spans,
                            tensor,
                            attributes,
                            Attribute(reference.base_attributes),
                            Attribute(evolved) if index == 0 else None,
                        )
                    for position, member in enumerate(members):
                        with SWEEP_CLOCK.phase("chain"), out_of_memory_as_torch(on_cuda):
                            # The clone protects the shared block from a member's in-place tail; the
                            # LAST member is the last reader, so its clone would protect nothing.
                            member_tensor = tensor if position == len(members) - 1 else tensor.clone()
                            scope = Attribute(region_attribute)
                            restated = set(keys_before)
                            # Dispatched exactly as the stages before the marker are, so a tail stage
                            # reading a companion volume (Mask) or drawing from the pixel's place
                            # (Noise, CutOUT) is told where its block sits.
                            member_tensor = self._run_streamed_stages(
                                member.stages,
                                member.stage_plans,
                                member.region_spans(target),
                                member_tensor,
                                scope,
                                None,
                                restated,
                            )
                        # Its own phase, not the chain's: on a device the chain only ENQUEUES,
                        # and this is where the run waits for it as well as for the copy home.
                        with SWEEP_CLOCK.phase("fetch"):
                            block = landing.take(member_tensor)
                        if member.key not in headers:
                            headers[member.key] = _sweep_header(member.evolved, scope, restated)
                        block = _channel_first_block(
                            block,
                            spatial,
                            headers[member.key],
                            f"A stage of the chain writing '{member.sweep.group}/{member.sweep.entry}'",
                        )
                        with SWEEP_CLOCK.phase("wait(write)"):
                            write.write(
                                member.key, (slice(0, int(block.shape[0])), *target), block, headers[member.key]
                            )
                    held = meter.held() if meter is not None else None
                    rows = target[0].stop - target[0].start
                    SWEEP_CLOCK.region(rows, held)
                    growth.after(held, rows)
                    cut_next()
                # The publish is a write too (an OME-Zarr pyramid is derived here), and it is waited for.
                with SWEEP_CLOCK.phase("wait(write)"):
                    return write.close()

        try:
            while True:
                try:
                    written = consume()
                    break
                except torch.cuda.OutOfMemoryError:
                    # A region the device could not hold: cut the rest at half the height and read
                    # again from the one that failed (its writes never happened).
                    pending.put(None)  # the reader is released before the read-ahead drains
                    if current is None or not growth.halve_after_device_oom(
                        self._chain_device, f"[KonfAI] '{self.name}'", current[0].stop - current[0].start
                    ):
                        raise
                    regions_plan.rewind(current[0].start)
                    pending, exhausted = queue.Queue(), False
                    for _ in range(ahead + 2):
                        cut_next()
            for key in written:
                sweep = sweeps[key]
                self._swept_entries.add((str(sweep.destination.filename), sweep.group, sweep.entry))
            return written, None
        except BaseException as exception:
            pending.put(None)  # a reader waiting for a region is released before the queue is drained
            write.abort(exception)
            if not isinstance(exception, Exception):
                raise  # an interrupt is not a sweep failure: no fallback, and no .tmp left behind
            if isinstance(exception, torch.cuda.OutOfMemoryError) or host_out_of_memory(exception):
                # The fallback answers a failed region with the WHOLE case: a larger allocation than
                # the one that just failed, on the same device. Running out of memory is the one
                # failure it cannot repair, so it propagates instead.
                raise
            return set(), _stage_failure(exception)
        finally:
            write.shutdown()

    def _sweep_failed_because(self, sweep: _PendingSweep, reason: str) -> bool:
        """Record why a sweep gave up, warn, and answer ``False``: the one exit for all of them.

        The reason is kept, not only warned: a caller without a whole-volume fallback has to raise,
        and it can only be as specific as what was kept here.
        """
        self._sweep_failure = f"'{sweep.group}/{sweep.entry}' could not be written region by region: {reason}"
        warnings.warn(f"{self._sweep_failure} Falling back to the whole-volume path.", KonfAIWarning, stacklevel=3)
        return False

    def read_granularity(self) -> tuple[int, ...] | None:
        """The stored block this case's source reads are served in, spatial axes only, or ``None``
        when a read costs what it asks for. Read from the store's metadata once per case."""
        if self._read_granularity is _UNRESOLVED:
            granularity = self.dataset.read_granularity(self.group_src, self.name)
            self._read_granularity = None if granularity is None else tuple(granularity[1:])
        return cast(tuple[int, ...] | None, self._read_granularity)

    def region_sizer(self) -> SegmentSizer | None:
        """The pricing view of the regions this chain serves, from the chain's own pull maps and the store's
        metadata: the segment past its last boundary, the stored volume itself when no stage follows the store.
        ``None`` when the chain cannot stream."""
        source = self._resolve_patch_stream_source(0, False)
        if source is None:
            return None
        stored = SweepSegment(
            source.dataset, source.group, source.entry, list(source.shape), list(source.shape[1:]), ()
        )
        return self.sizer_for((self.sweep_segments() or [stored])[-1])

    def working_multiple(self) -> float:
        """What this chain allocates beyond what it is handed, in volumes-worth: the largest a stage
        declares for THIS case (``Transform.case_working_multiple``, whose default is the class's
        own ``working_multiple``)."""
        return max(
            (
                float(stage.case_working_multiple(self.name))
                for stage in self.transforms
                if isinstance(stage, Transform)
            ),
            default=0.0,
        )

    def _sizer(
        self,
        spatial: Sequence[int],
        channels: int,
        plans: Sequence["_ReadStagePlan"],
        stages: Sequence[Stage],
        granularity: tuple[int, ...] | None,
    ) -> SegmentSizer:
        return SegmentSizer(
            spatial=[int(extent) for extent in spatial],
            channels=int(channels),
            plans=tuple(plans),
            stages=tuple(stages),
            granularity=granularity,
            case=self.name,
            group=self.group_src,
            budget_bytes=self._sweep_budget_bytes,
            device=self._chain_device,
            block_reads_memo=self._block_reads,
        )

    def sizer_for(self, segment: SweepSegment) -> SegmentSizer:
        """The pricing view keyed to ``segment``: its own stages, and its OWN store's grain."""
        return self._sizer(
            segment.landing,
            segment.channels,
            segment.plans,
            segment.stages,
            self._entry_granularity(segment.dataset, segment.group, segment.entry),
        )

    def _entry_granularity(self, dataset: Dataset, group: str, entry: str) -> tuple[int, ...] | None:
        # The raw source keeps its own resolved-once slot (read_granularity), which is also the one
        # knob tests and callers already reset; the memo below is for the other segment sources.
        if dataset is self.dataset and group == self.group_src:
            return self.read_granularity()
        key = (str(dataset.filename), dataset.file_format, getattr(dataset, "level", None), group, entry)
        if key not in self._granularities:
            # A cache this run has still to write has no metadata to ask. That answer is not
            # memoized: once the upstream sweep publishes the cache, a re-planned downstream
            # segment must price its reads on the stored chunks, not on a stale exact-read grain.
            if not dataset.is_dataset_exist(group, entry):
                return None
            stored = dataset.read_granularity(group, entry)
            self._granularities[key] = None if stored is None else tuple(stored[1:])
        return self._granularities[key]

    def _get_streamed_data(
        self,
        index: int,
        a: int,
        is_input: bool,
        apply_augmentations: bool = True,
        held: bool = False,
    ) -> tuple[torch.Tensor, Attribute]:
        self._require_statistics()
        stream_source = self._resolve_patch_stream_source(a, apply_augmentations)
        if stream_source is None:
            raise RuntimeError("Patch streaming requested on a dataset manager without a streaming source.")
        if stream_source.pending_sweeps:
            raise PatchError(
                "Streamed read on a source with unmaterialized Save caches.",
                "Report this: _stream_ready() must run the sweeps before any patch flows.",
            )

        if stream_source.region_index is None:
            # POINTWISE / GLOBAL_STAT only: read the exact patch and run the whole chain on it.
            plan = self.patch.get_read_plan(stream_source.shape, index, a, is_input)
            dataset = stream_source.dataset
            read = dataset.held_data_slice if held and not stream_source.stages else dataset.read_data_slice
            data, attributes = read(stream_source.group, stream_source.entry, plan.data_slices)
            with contextlib.nullcontext() if data.flags.writeable else warnings.catch_warnings():
                if not data.flags.writeable:  # held by its store, and nothing writes into this tensor
                    warnings.filterwarnings("ignore", "The given NumPy array is not writable")
                tensor = torch.from_numpy(data)
            if self._chain_device is not None:
                # The same move the region route and the whole-volume load make: a pointwise chain
                # otherwise streamed on the host while its whole-volume twin ran on the GPU, and the
                # two disagreed wherever a kernel's arithmetic differs by device (Softmax, a std).
                tensor = tensor.to(self._chain_device)
            cache_attribute = Attribute(self.cache_attributes_bak[a])
            cache_attribute.update(_as_stored(attributes))
            # Says the Min/Max/Mean/Std here are the planner's DISK seeds, not a mid-chain stage's
            # own bookkeeping (a Normalize pushes 'Min' for its inverse). Set before keys_before,
            # so it never persists past this read.
            cache_attribute["StatisticsSeeded"] = 1.0
            persist = a not in self._stream_attributes_persisted
            if persist:
                self._refill_case_attribute(a)
            keys_before = set(cache_attribute.keys()) if persist else set()
            # Told where the patch sits, like every region: a per-pixel stage reading a companion
            # volume (a mask) reads the part that lines up with it.
            spatial = tuple(int(extent) for extent in stream_source.shape[1:])
            region = tuple(plan.data_slices[len(plan.data_slices) - len(spatial) :])
            context = RegionContext(region, region, spatial)
            for stage, stage_plan in zip(stream_source.stages, stream_source.stage_plans, strict=True):
                pushed = stage_plan.seed(cache_attribute)
                tensor = stage.stream_region(self.name, tensor, context, cache_attribute)
                stage_plan.unseed(cache_attribute, pushed)
            # The read plan is applied AFTER the chain, as the whole-volume path transforms before
            # Patch.get_data cuts: padding first would feed f(pad) to the model on every border patch.
            tensor = self.patch.apply_read_plan(tensor, plan)
            if persist:
                self._persist_stream_attributes(a, cache_attribute, keys_before)
            return tensor, cache_attribute

        return self._get_streamed_region_data(index, a, stream_source, is_input)

    def _region_target(self, index: int, a: int, is_input: bool) -> tuple[slice, ...]:
        """The spatial window the region chain replays for patch ``index`` of copy ``a``: the read
        plan's own slices, which widen the grid slot by the halo AND by the 2.5D slice context
        (``extend_slice``). The context must come from the volume: ``_finalize_stream_patch`` reflects
        and concatenates the plan on what this hands back."""
        plan = self.patch.get_read_plan(self.shapes[a], index, a, is_input)
        spatial = len(self.patch.get_patch_slices(a)[index])
        return tuple(plan.data_slices[len(plan.data_slices) - spatial :])

    def _finalize_stream_patch(self, tensor: torch.Tensor, index: int, a: int, is_input: bool) -> torch.Tensor:
        """Pad a streamed patch to ``patch_size`` through the same read plan the whole-volume path
        applies, so a border patch is byte-identical between the two paths. The plan is built on
        ``self.shapes[a]``, the grid this copy's patches are cut on.
        """
        plan = self.patch.get_read_plan(self.shapes[a], index, a, is_input)
        return self.patch.apply_read_plan(tensor, plan)

    def _refill_case_attribute(self, a: int) -> None:
        """Start copy ``a``'s case attribute again, in place, from the state its regions replay: the first
        region after a replan records the chain's transitions there, and a whole-volume load may already
        have recorded them."""
        live = self.cache_attributes[a]
        dict.clear(live)
        dict.update(live, self.cache_attributes_bak[a])

    def _persist_stream_attributes(self, a: int, cache_attribute: Attribute, keys_before: set[str]) -> None:
        # State a transform records for its own inversion (TensorCast's source dtype) must reach the
        # persistent attribute, as it would on the whole-volume path. Only NEWLY-added keys are copied:
        # a seeded GLOBAL_STAT or a case-level geometry key must not take a patch-local value.
        persistent = self.cache_attributes[a]
        persistent_keys = set(persistent.keys())
        for key, value in cache_attribute.items():
            if key not in keys_before and key not in persistent_keys:
                dict.__setitem__(persistent, key, value)
        self._stream_attributes_persisted.add(a)

    def _get_streamed_region_data(
        self,
        index: int,
        a: int,
        stream_source: _PatchStreamSource,
        is_input: bool,
    ) -> tuple[torch.Tensor, Attribute]:
        """Patch-native region chain: one target patch replayed through the composed region plans,
        padded back to ``patch_size`` like the whole-volume path (see ``_replay_streamed_region``,
        which a Save sweep drives with slab targets instead of patch targets)."""
        if self._expand is not None and self._records_source is not stream_source:
            self._refold_copy_records(a, stream_source)
        target_slices = self._region_target(index, a, is_input)
        held = self._landed_slabs.get(a)
        if held is None or held[0] is not stream_source or not _covers(held[1], target_slices):
            region = self._slab_target(a, target_slices) if self.sequential_patches else target_slices
            held = (stream_source, region, *self._landed_region(stream_source, region, a))
            if self.sequential_patches:
                self._landed_slabs[a] = held
        _, region, landed, cache_attribute = held
        lead = (slice(None),) * (landed.dim() - len(target_slices))
        cut = tuple(slice(t.start - r.start, t.stop - r.start) for t, r in zip(target_slices, region, strict=True))
        # A slab outlives the patch cut from it: the patch is a copy, so nothing done to it reaches the next.
        tensor = landed[(*lead, *cut)].clone() if self.sequential_patches else landed[(*lead, *cut)]
        return self._finalize_stream_patch(tensor, index, a, is_input), cache_attribute

    def _landed_region(
        self, stream_source: _PatchStreamSource, region: tuple[slice, ...], a: int
    ) -> tuple[torch.Tensor, Attribute]:
        """One region of what copy ``a``'s chain lands, and its scope; the first one a plan serves records the
        chain's transitions on the case."""
        # Each region re-runs the chain from the state the whole-volume pass started from: the case
        # as stored (plus planned stats), never the live attribute: that one carries the chain's
        # own output.
        persist = a not in self._stream_attributes_persisted
        if persist:
            self._refill_case_attribute(a)
        landed, cache_attribute, keys_before = self._replay_streamed_region(
            stream_source,
            region,
            Attribute(self.cache_attributes_bak[a]),
            self.cache_attributes[a] if persist else None,
        )
        if persist:
            self._persist_stream_attributes(a, cache_attribute, keys_before)
        return landed, cache_attribute

    def _unread(self, index: int, is_input: bool, apply_augmentations: bool, device: torch.device) -> OnDemand | None:
        """The case as its chain lands it, unread, where the patch is the case: ``None`` where it is a part of it, is
        padded or loses an axis, and where no stage runs on it (it is handed as its store holds it)."""
        source = self._resolve_patch_stream_source(0, apply_augmentations)
        plan = self.patch.get_read_plan(self.shapes[0], index, 0, is_input)
        case = tuple(slice(0, int(extent)) for extent in self.shapes[0])
        if source is None or not source.stages or self._expand is not None or 1 in (self.patch.patch_size or ()):
            return None
        if plan.data_slices != case or any(plan.constant_padding) or plan.concatenate_extend_slice:
            return None

        def read(region: tuple[slice, ...]) -> torch.Tensor:
            # The network indexes it under its own autocast, which is not the chain's.
            with self._chain_device_scope(device), torch.autocast(device.type, enabled=False):
                return self._landed_region(source, region, 0)[0]

        # A first pixel says the type and the channels the chain lands, and records on the case what the network's
        # header and the way back read.
        voxel = read(tuple(slice(0, 1) for _ in case))
        shape = torch.Size([*voxel.shape[: voxel.dim() - len(case)], *(side.stop for side in case)])
        return OnDemand(read, shape, voxel.dtype, voxel.device, len(case))

    def _slab_target(self, a: int, target: tuple[slice, ...]) -> tuple[slice, ...]:
        """The slab a sequential reader replays for ``target``: from its first row along the sweep axis,
        ``SWEEP_SLAB_ROWS`` rows (at least the target's, at most what ``_SLAB_BYTES`` holds, never past
        the volume), whole on every other axis, so the patches that follow in grid order fall in it."""
        spatial = [int(extent) for extent in self.shapes[a]]
        axis = self.patch.get_sweep_axis(a)
        plane = int(np.prod([e for i, e in enumerate(spatial) if i != axis], dtype=np.int64))
        # The slab held is the landed one, which a chain may widen (a one-hot).
        channels = max(int(self.base_shape[0]), self.landed_channels)
        plane_bytes = max(1, plane * max(1, channels) * CASE_ELEMENT_BYTES)
        rows = max(target[axis].stop - target[axis].start, min(SWEEP_SLAB_ROWS, _SLAB_BYTES // plane_bytes))
        start = target[axis].start
        return tuple(
            slice(start, min(extent, start + rows)) if i == axis else slice(0, extent)
            for i, extent in enumerate(spatial)
        )

    def _refold_copy_records(self, a: int, stream_source: _PatchStreamSource) -> None:
        """Re-fold copy ``a``'s chain state before replaying a region of it.

        A stage keys its per-case records by the CASE name, so the copies of an Expand share one key
        and the last WALK's records win. The write sweeps re-plan before sweeping and the whole-volume
        path re-records at call time; the patch replay is the consumer left over, and reading two
        copies interleaved would hand one copy the other's grids. Headers only: no pixel is read.

        Once per change of copy, not per patch: consecutive patches nearly always belong to one copy.
        """
        if not stream_source.stages:
            return
        shape = list(stream_source.stage_plans[0].in_shape)
        state = Attribute(self.cache_attributes_bak[a])
        for stage in stream_source.stages:
            shape = self._fold_case_state(stage, shape, state)
        self._records_source = stream_source

    def _replay_streamed_region(
        self,
        stream_source: _PatchStreamSource,
        target_slices: tuple[slice, ...],
        cache_attribute: Attribute,
        case_attribute: Attribute | None,
    ) -> tuple[torch.Tensor, Attribute, set[str]]:
        """Read the source region a target region pulls and run the chain forward on it.

        Three steps, separable because only the middle one touches the store and only the last one
        touches a stage: :meth:`_region_spans` folds the pull maps back to the stored volume,
        :meth:`_read_streamed_region` reads what they name, :meth:`_apply_streamed_region` runs the
        chain over it. A sweep drives the three on different threads (see :class:`_ReadAhead`).
        """
        spans = self._region_spans(stream_source, target_slices)
        tensor, attributes = self._read_streamed_region(stream_source, spans)
        return self._apply_streamed_region(stream_source, spans, tensor, attributes, cache_attribute, case_attribute)

    def plan_patch_reads(self, entries: Sequence[tuple[int, int]], is_input: bool, apply_augmentations: bool) -> None:
        """Declare the store reads this case's patches will make, in the order one process will make
        them: ``entries`` is its ``(copy, patch)`` sequence, from the loader's own order (see
        :class:`~konfai.data.data_manager.PatchReadOrder`). Called once, as the case is entered.

        The reads are named from the plans alone: nothing is read here. A copy whose Save caches are
        not materialized yet is left out, since the sweep that materializes them declares its own.
        """
        if self.loaded or not entries or not self._stream_ready(entries[0][0], apply_augmentations):
            return
        reads = []
        for a, index in entries:
            source = self._resolve_patch_stream_source(a, apply_augmentations)
            if source is None or source.pending_sweeps:
                continue
            reads.append((source, self._patch_read_spans(source, index, a, is_input)))
        self._declare_region_reads(reads)

    def streamed_read_amplification(self, a: int, is_input: bool, apply_augmentations: bool) -> float | None:
        """How many times one pass over this case's patches reads the pixels it streams from (the case as
        stored, or the last Save's cache), or ``None`` if it does not stream.

        Named from the plans alone: nothing is read. A ``REGRID`` stage pulls a window wider than the
        patch it serves, and the widening compounds with a 2.5D stack, so a patch of one landed slice
        can pull a slab of the stored volume. No refusal hangs off the figure: the alternative is to
        materialize the case, which a shuffled order over a cohort makes more expensive, not less.
        """
        source = self._resolve_patch_stream_source(a, apply_augmentations)
        if source is None or source.pending_sweeps:
            return None
        stored = float(np.prod(source.shape[1:], dtype=np.float64))
        if stored <= 0:
            return None
        read = 0.0
        for index in range(self.patch.get_size(a)):
            spans = self._patch_read_spans(source, index, a, is_input)[0]
            read += float(np.prod([span.stop - span.start for span in spans], dtype=np.float64))
        return read / stored

    def streamed_read_widenings(self, a: int, is_input: bool, apply_augmentations: bool) -> list[str]:
        """What makes the patches of copy ``a`` read more than their slots, named from the grid and
        the plans: overlapping slots, the halo and the 2.5D stack a patch is read with, and each stage
        that pulls a window wider than the region it serves."""
        widenings = []
        slots = self.patch.get_patch_slices(a)
        for axis in range(len(slots[0]) if slots else 0):
            spans = sorted({(slot[axis].start, slot[axis].stop) for slot in slots})
            if any(start < stop for (_, stop), (start, _) in pairwise(spans)):
                widenings.append("overlapping patches")
                break
        if self.patch.halo:
            widenings.append(f"a {self.patch.halo}-pixel halo")
        if is_input and self.patch.extend_slice:
            widenings.append(f"a 2.5D stack (extend_slice: {self.patch.extend_slice})")
        source = self._resolve_patch_stream_source(a, apply_augmentations)
        if source is not None:
            widenings += [
                f"'{_stage_name(stage)}'"
                for stage, plan in zip(source.stages, source.stage_plans, strict=True)
                if plan.kind in (LocalityKind.HALO, LocalityKind.REGRID)
            ]
        return widenings

    def _patch_read_spans(
        self, stream_source: _PatchStreamSource, index: int, a: int, is_input: bool
    ) -> list[list[slice]]:
        """The region each stage reads for patch ``index`` of copy ``a``, the first being the window
        read from the store: what :meth:`_get_streamed_data` reads, without reading it. An exact-patch
        chain hands every stage the patch itself, which is the region it reads."""
        if stream_source.region_index is None:
            plan = self.patch.get_read_plan(stream_source.shape, index, a, is_input)
            region = plan.data_slices[len(plan.data_slices) - (len(stream_source.shape) - 1) :]
            return [list(region) for _ in range(len(stream_source.stage_plans) + 1)]
        return self._region_spans(stream_source, self._region_target(index, a, is_input))

    def _declare_region_reads(self, reads: Sequence[tuple[_PatchStreamSource, list[list[slice]]]]) -> None:
        """Tell the stores, and the stages, the region reads about to happen in the order they will.

        A store that caches decoded blocks then keeps what a later read asks for again and drops what
        none does (:meth:`~konfai.utils.dataset.Dataset.plan_region_reads`), and a stage reading a
        companion volume beside its region (:class:`~konfai.data.transform.Mask`) declares those reads
        too. Grouped by the entry read and by the stage handed the region.
        """
        by_entry: dict[tuple[Dataset, str, str], list[tuple[slice, ...]]] = {}
        by_stage: dict[int, tuple[Stage, list[RegionContext]]] = {}  # by identity: a Stage need not be hashable
        for source, spans in reads:
            lead = [slice(None)] * (len(source.shape) - len(spans[-1]))
            by_entry.setdefault((source.dataset, source.group, source.entry), []).append((*lead, *spans[0]))
            for index, (stage, plan) in enumerate(zip(source.stages, source.stage_plans, strict=True)):
                if plan.kind is LocalityKind.CROP:
                    continue  # handed no region: its remap is its action
                by_stage.setdefault(id(stage), (stage, []))[1].append(
                    plan.region_context(spans[index], spans[index + 1])
                )
        for (dataset, group, entry), windows in by_entry.items():
            dataset.plan_region_reads(group, entry, windows)
        for stage, contexts in by_stage.values():
            stage.plan_region_reads(self.name, contexts)

    def _region_spans(self, stream_source: _PatchStreamSource, target_slices: tuple[slice, ...]) -> list[list[slice]]:
        """The region each stage of the chain reads for ``target_slices``, the last being the target
        itself and the first the window to read from the store.

        Closed form, from the plans' own pull maps, EXCEPT for a stage that sizes its window from the
        data (``run_pull``, a displacement field): its sizing read is also its sampling read, so its
        spans cannot be folded ahead of the chain.
        """
        spans: list[list[slice]] = [list(target_slices)]
        for plan in reversed(stream_source.stage_plans):
            pull = plan.run_pull or plan.pull
            spans.append(pull(tuple(spans[-1])) if pull is not None else list(spans[-1]))
        spans.reverse()
        return spans

    def _read_streamed_region(
        self, stream_source: _PatchStreamSource, spans: list[list[slice]]
    ) -> tuple[torch.Tensor, Attribute]:
        """The stored region ``spans[0]`` names, on the chain's device. The store and nothing else:
        no stage of the chain is touched here, which is what lets a sweep read one block ahead."""
        n_prefix = len(stream_source.shape) - len(spans[-1])
        data_slices = tuple([slice(None)] * n_prefix + spans[0])
        data, attributes = stream_source.dataset.read_data_slice(stream_source.group, stream_source.entry, data_slices)
        tensor = torch.from_numpy(data)
        if self._chain_device is not None:
            tensor = tensor.to(self._chain_device)
        return tensor, attributes

    def _apply_streamed_region(
        self,
        stream_source: _PatchStreamSource,
        spans: list[list[slice]],
        tensor: torch.Tensor,
        attributes: Attribute,
        cache_attribute: Attribute,
        case_attribute: Attribute | None,
    ) -> tuple[torch.Tensor, Attribute, set[str]]:
        """The chain forward over a region already read: the region's scope is seeded from what the
        read returned, then :meth:`_run_streamed_stages` walks the stages over it.

        ``cache_attribute`` is the region's scope, evolved by the chain; ``case_attribute``, when
        given, receives each region stage's case-level geometry. Returns the tensor, the evolved
        scope, and the keys the scope held before or that a region stage restated on it: the case
        state holds those, so none is something the chain added.
        """
        cache_attribute.update(_as_stored(attributes))
        cache_attribute["StatisticsSeeded"] = 1.0  # same contract as the pointwise route above
        keys_before = set(cache_attribute.keys())
        tensor = self._run_streamed_stages(
            stream_source.stages,
            stream_source.stage_plans,
            spans,
            tensor,
            cache_attribute,
            case_attribute,
            keys_before,
        )
        return tensor, cache_attribute, keys_before

    def _run_streamed_stages(
        self,
        stages: Sequence[Stage],
        plans: Sequence["_ReadStagePlan"],
        spans: list[list[slice]],
        tensor: torch.Tensor,
        cache_attribute: Attribute,
        case_attribute: Attribute | None,
        restated: set[str],
    ) -> torch.Tensor:
        """Walk STAGES over a region already read, each on the region pair the fold computed for it:
        HALO reads the enlarged region and is cropped back, ORIENTATION remaps what it read, a CROP's
        remap is its action (not re-applied), REGRID interpolates to its target extent, a per-pixel
        stage is told where its region sits.

        ``restated`` receives the keys a region stage's case-level geometry adds to the scope.

        The one dispatch: a chain read through the store and a member's per-copy tail both come here.
        """
        for stage, plan, source, target in zip(stages, plans, spans[:-1], spans[1:], strict=True):
            pushed = plan.seed(cache_attribute)
            if not plan.kind.is_region:
                # The span is handed over rather than dropped: a stage reading a second aligned
                # volume needs to know WHICH part of it lines up with this region, and the
                # dispatcher is the only thing that knows. The default hook ignores it.
                tensor = stage.stream_region(self.name, tensor, plan.region_context(source, target), cache_attribute)
                plan.unseed(cache_attribute, pushed)
                continue
            # A region stage's geometry writes describe the region's extent, not the volume's: give it
            # a throwaway scope, and write the case-level answer once from the FULL shape below
            # (write_stream_cache_attribute).
            scoped = Attribute(cache_attribute)
            if plan.kind is not LocalityKind.CROP:
                # A HALO stage is handed the ENLARGED region it asked for, and told so: what it
                # returns is cropped back to the target just below.
                tensor = stage.stream_region(self.name, tensor, plan.region_context(source, target), scoped)
                if plan.kind is LocalityKind.HALO:
                    lead = tensor.dim() - len(target)
                    crop = [slice(t.start - s.start, t.stop - s.start) for t, s in zip(target, source, strict=False)]
                    tensor = tensor[(*[slice(None)] * lead, *crop)]
            if case_attribute is not None:
                stage.write_stream_cache_attribute(case_attribute, list(plan.in_shape), self.name)
                self._check_region_geometry_reaches_the_case(stage, scoped, cache_attribute)
            plan.unseed(cache_attribute, pushed)
            # The stages after it read the geometry this one leaves, as they do on the whole volume
            # (a Canonical reorients from the Direction a Permute restated).
            held = set(cache_attribute.keys())
            stage.write_stream_cache_attribute(cache_attribute, list(plan.in_shape), self.name)
            restated.update(set(cache_attribute.keys()) - held)

        return tensor

    def _check_region_geometry_reaches_the_case(
        self, region_stage: Stage, scoped: Attribute, cache_attribute: Attribute
    ) -> None:
        """Refuse a region stage that records geometry nowhere the case can read it.

        A region stage is handed a patch, so what it records about the extent is one patch's answer:
        the scope it records into is thrown away, and ``write_stream_cache_attribute`` is what reaches
        the case. A stage that records in ``__call__`` alone leaves the case the geometry it was
        stored with. The check is on recording in neither.
        """
        recorded = {key for key in scoped.keys() if key not in cache_attribute or scoped[key] != cache_attribute[key]}
        if not recorded:
            return
        if type(region_stage).write_stream_cache_attribute is not Transform.write_stream_cache_attribute:
            return
        raise PatchError(
            f"'{type(region_stage).__name__}' recorded {sorted(recorded)} on the scope a streamed region"
            " is handed, which is dropped, and implements no write_stream_cache_attribute().",
            "Record the case's answer in write_stream_cache_attribute(): it is given the whole volume's"
            " shape, where a patch's extent cannot say it.",
        )

    def release_case(self) -> None:
        """Drop what a one-pass reader holds of this case once it has left it: the slabs its patches
        were cut from, and the uncompressed twins read for it and for its ``Expand`` copies, from any
        root (a mask, a field, a Save cache of the copies)."""
        self._landed_slabs.clear()
        for a in range(1 + (self._expand.nb if self._expand is not None else 0)):
            decompressed.release(self.copy_entry(a))

    def unload(self) -> None:
        self._landed_slabs.clear()
        self.data.clear()
        self.augmented_data.clear()
        self.loaded = False
        self.augmentationLoaded = self.total_augmentations == 0
        # The volume is gone from Python here; this is what gives its bytes back to the kernel. Every
        # route that materializes a case passes through this one.
        return_freed_heap()

    def unload_augmentation(self) -> None:
        self.augmented_data.clear()
        self.augmentationLoaded = self.total_augmentations == 0

    def get_data(
        self,
        index: int,
        a: int,
        patch_transforms: list[Transform],
        is_input: bool,
        apply_augmentations: bool = True,
    ) -> torch.Tensor:
        if not self.loaded and self._stream_ready(a, apply_augmentations):
            if self.on_demand is not None and not a and not patch_transforms:
                unread = self._unread(index, is_input, apply_augmentations, self.on_demand)
                if unread is not None:
                    return unread
            held = self.hands_held and not patch_transforms
            data, _ = self._get_streamed_data(index, a, is_input, apply_augmentations, held)
        else:
            if not self.loaded:
                # A failed Save sweep lands here past the buffered-path guard (which saw a pending
                # plan and skipped the full load): load classically, which writes the caches too,
                # where the rank's budget holds the whole case.
                from konfai.data.materialize import CaseMaterializer  # it imports this module

                CaseMaterializer(self)._enforce_fallback_budget(per_rank_budget_bytes())
                self.load(self.transforms, self.data_augmentations_list, load_augmentations=False)
            data = self.patch.get_data(self._get_tensor(a), index, a, is_input)
            if any(transform.writes_input for transform in patch_transforms):
                data = data.clone()
        if patch_transforms:
            # Per-patch scope: writing to the shared case attribute would freeze the first patch's
            # derived statistic for every other patch. A case-level statistic (`Standardize(lazy=True)`
            # in `transforms`) is inherited through the copy.
            cache_attribute = Attribute(self.cache_attributes[a])
            for transform_function in patch_transforms:
                data = transform_function(self.name, data, cache_attribute)
        return data

    def get_size(self, a: int) -> int:
        return self.patch.get_size(a)
