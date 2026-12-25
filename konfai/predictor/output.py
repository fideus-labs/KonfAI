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


"""The prediction sink: patches blended per case and copy, reduced, written whole or streamed by slabs."""

import copy
import functools
import os
import queue
import threading
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from fractions import Fraction
from types import EllipsisType
from typing import Any, cast

import numpy as np
import torch

from konfai import konfai_root
from konfai.data.augmentation import DataAugmentation
from konfai.data.data_manager import (
    DatasetIter,
)
from konfai.data.patching import (
    Accumulator,
    Fold,
    MostConfident,
    PathCombine,
    SlabAligner,
    SlabRegionStream,
    StreamingAccumulator,
    blend_axes,
    blend_overlap,
)
from konfai.data.patching.accumulate import SLAB_VALUES
from konfai.data.patching.budget import _STREAM_STATS
from konfai.data.patching.stage import _halo_radii, _HaloPull, _RemapPull
from konfai.data.reduction import Concat, Reduction
from konfai.data.spline import SLAB_VOXELS
from konfai.data.transform import (
    Crop,
    InferenceStack,
    LocalityKind,
    PatchLocality,
    RegionContext,
    Transform,
    TransformInverse,
    TransformLoader,
)
from konfai.data.transform.base import STACKED
from konfai.data.transform.resample import RANGE_KEYS, _host_array
from konfai.data.transform.shape import foreground_spans
from konfai.utils.budget import format_bytes, node_local_ranks, resolve_memory_budget
from konfai.utils.clock import SweepClock
from konfai.utils.config import _escape_key_component, apply_config, config
from konfai.utils.dataset import DENSE_TRANSFORMS_ENV, Attribute, Dataset, DataStream, drop_native_form
from konfai.utils.dataset.memory_file import bounding
from konfai.utils.dataset.statistics import data_statistics
from konfai.utils.errors import KonfAIWarning, PredictorError
from konfai.utils.runtime import (
    NeedDevice,
)
from konfai.utils.utils import env_flag, get_module, module_attribute, split_path_spec

#: This rank's prediction loop, phase by phase, summed over the cases it ran (see ``_prediction_report``).
PREDICTION_CLOCK = SweepClock()


def _free_vram(device: torch.device, needed: float) -> int:
    """What ``mem_get_info`` reports free on ``device``, the allocator's reserved-but-unused cache released
    first only when ``needed`` does not fit without it. The release synchronizes and costs ~13 ms per
    call, twice a case; a decision that fits either way does not depend on it."""
    free, _ = torch.cuda.mem_get_info(device)
    if needed < free:
        return int(free)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    return int(free)


class _AsyncWriter:
    """A background thread owning one output dataset's disk writes, in submission order.

    The queue is bounded, so a slow destination back-pressures the loop. The first failure is kept and
    raised once, at the next submission or at ``close``; every later operation drains unexecuted, raised or not: a
    sink's close queued behind its failed block would publish the entry without it.
    """

    _CAPACITY = 4

    def __init__(self) -> None:
        self._queue: queue.Queue[Callable[[], None] | None] = queue.Queue(maxsize=self._CAPACITY)
        self._error: BaseException | None = None
        self._raised = False
        self._thread = threading.Thread(target=self._run, name="konfai-writer", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            operation = self._queue.get()
            try:
                if operation is None:
                    return
                if self._error is None:
                    with PREDICTION_CLOCK.phase("write"):
                        operation()
            except BaseException as error:  # kept and re-raised on the loop thread
                self._error = error
            finally:
                self._queue.task_done()

    def submit(self, operation: Callable[[], None]) -> None:
        self._raise_pending()
        self._queue.put(operation)

    def close(self) -> None:
        """Drain every submitted operation, stop the thread, and surface any failure."""
        self._queue.put(None)
        self._thread.join()
        self._raise_pending()

    def _raise_pending(self) -> None:
        if self._error is not None and not self._raised:
            self._raised = True
            raise self._error


def _corner_context(shape: list[int]) -> RegionContext:
    """The one-pixel corner a pipe's planning probe stands for, as a region of ``shape``."""
    corner = tuple(slice(0, 1) for _ in shape)
    return RegionContext(corner, corner, tuple(int(extent) for extent in shape))


def _slab(region: slice, spatial: list[int], axis: int) -> tuple[slice, ...]:
    """The slab ``region`` of the accumulator grid along ``axis``, whole on every other axis."""
    return tuple(region if dim == axis else slice(0, int(extent)) for dim, extent in enumerate(spatial))


def _slab_context(region: slice, spatial: list[int], axis: int) -> RegionContext:
    """Where one slab of the accumulator grid sits: the same region as source and target."""
    slices = _slab(region, spatial, axis)
    return RegionContext(slices, slices, tuple(int(extent) for extent in spatial))


@contextmanager
def _stacked(attribute: Attribute, stacked: bool) -> Iterator[None]:
    """``attribute`` marked, when ``stacked``, while a stage takes the stack the reduction left, which it folds."""
    if stacked:
        attribute[STACKED] = 1
    try:
        yield
    finally:
        if stacked:
            attribute.pop(STACKED)


@dataclass(frozen=True)
class _FinalizeStage:
    """One step of the finalize chain, bound to how the chain applies it (forward or inverted)."""

    transform: Transform
    inverted: bool

    def locality(self, attribute: Attribute) -> PatchLocality:
        if self.inverted:
            return cast(TransformInverse, self.transform).inverse_patch_locality(attribute)
        return self.transform.patch_locality(attribute)

    def __call__(self, name: str, tensor: torch.Tensor, attribute: Attribute) -> torch.Tensor:
        if self.inverted:
            return cast(TransformInverse, self.transform).inverse(name, tensor, attribute)
        return self.transform(name, tensor, attribute)

    def stream_region(
        self, name: str, tensor: torch.Tensor, context: RegionContext, attribute: Attribute
    ) -> torch.Tensor:
        """The call, told where the region sits (both default to the whole-volume call)."""
        if self.inverted:
            return cast(TransformInverse, self.transform).stream_region_inverse(name, tensor, context, attribute)
        return self.transform.stream_region(name, tensor, context, attribute)


@dataclass(frozen=True)
class _StreamPlan:
    """How one case streams: the post-reduction stages, split into a per-slab pointwise prefix, a
    streamed pipe of region and pointwise stages, and a whole-volume tail.

    ``to_sink`` streams straight into a region-write ``DataStream``; ``pipe_start`` is the first region
    stage (``None`` when the chain is pointwise throughout) and the pipe runs from there to the end.
    Without ``to_sink`` the prefix streams into a post-reduction buffer and ``stages[tail_start:]``
    runs once on it. Invariants: ``to_sink`` implies no tail, a pipe implies ``to_sink``, and the
    buffer sits on the accumulator grid.
    """

    stages: list[_FinalizeStage]
    pipe_start: int | None
    tail_start: int
    to_sink: bool
    # Prefix stages declared SLAB: run through ``Transform.stream_slab`` so they learn where each slab sits.
    slab_stages: frozenset[int] = frozenset()
    #: The spatial axis the slabs are cut along: the one the case's patch grid is swept along.
    axis: int = 0
    #: The reduction leaves a stack, which the first stage folds: on the buffer when the tail starts the chain.
    stacked: bool = False

    @property
    def boundary(self) -> int:
        """Where the per-slab pointwise prefix ends."""
        return self.pipe_start if self.pipe_start is not None else self.tail_start

    @property
    def mode(self) -> str:
        if not self.to_sink:
            return "buffered"
        return "region" if self.pipe_start is not None else "direct"


@dataclass
class _RegionState:
    """One case's region pipe: the two maps its stages declare, the geometry they share, and the slab scheduler
    that drives them when the case streams.

    ``shapes[i]`` is the spatial shape between pipe stage ``i - 1`` and ``i``: ``shapes[0]`` the
    accumulator's, ``shapes[-1]`` the written image's.
    """

    shapes: list[list[int]]
    #: The most values a pixel holds between two stages of the pipe: a block's widest form, channels included.
    widest: int
    #: A region of the written image to the region of each space it is computed from, ``shapes`` for shapes: the
    #: pipe's input first, the region itself last.
    spans: Callable[[tuple[slice, ...]], list[list[slice]]]
    #: The written image on a region, from the pipe's input on the region ``pull`` names.
    produce: Callable[[torch.Tensor, tuple[slice, ...], list[slice]], torch.Tensor]
    #: The case's attributes in each space, as the pipe walks them: before each stage, then as the image is written.
    attributes: list[Attribute] = field(default_factory=list)
    stream: SlabRegionStream | None = None
    # The attribute the latest emission ran the pipe on: what the sink opens with.
    attribute: Attribute | None = None

    def pull(self, target: tuple[slice, ...]) -> list[slice]:
        """The region of the pipe's input a region of the written image is computed from."""
        return self.spans(target)[0]

    def box(self, source: torch.Tensor, target: tuple[slice, ...]) -> torch.Tensor:
        """The written image on ``target``, any box of its grid, from ``source``, the pipe's whole input: what the
        whole-volume chain writes there, the stages run on the region they read, as for a slab, and on a copy of it: a
        stage may write into its input, which the next box reads."""
        region = self.pull(target)
        lead = (slice(None),) * (source.dim() - len(region))
        return self.produce(source[(*lead, *region)].clone(), target, region)

    def support(self, changed: tuple[slice, ...], tile: int, level: int) -> tuple[slice, ...] | None:
        """The box of the written image that reads ``changed``, a box of the space ``level`` (``shapes[level]``, 0 the
        pipe's input), ``None`` when nothing reads it: outside the box, the image is the same whatever
        ``changed`` holds. Each axis is searched alone, in slabs of ``tile`` pixels that span the other axes: a slab
        reads what every region of it reads, so the box holds every reader, and is the smallest on the tiles' grid
        when each stage maps an axis to an axis. The cost follows the axes' lengths, not the volume."""
        whole = [slice(0, extent) for extent in self.shapes[-1]]
        box: list[slice] = []
        for axis, extent in enumerate(self.shapes[-1]):
            slabs = [slice(start, min(start + tile, extent)) for start in range(0, extent, tile)]
            reads = [self.spans((*whole[:axis], slab, *whole[axis + 1 :]))[level] for slab in slabs]
            reached = [
                slab
                for slab, read in zip(slabs, reads, strict=True)
                if all(max(r.start, c.start) < min(r.stop, c.stop) for r, c in zip(read, changed, strict=True))
            ]
            if not reached:
                return None
            box.append(slice(reached[0].start, reached[-1].stop))
        return tuple(box)


@dataclass
class OutputRevision:
    """One case's output in an incremental session (``PredictionSession(incremental=True)``). Handed in: the entry at
    the revision the run starts from, and its support, ``(box, key, window)``: the box of the written image outside
    which it holds what the chain writes around its ``window``, and what that rests on (the window's stage, the grids
    and attributes past it). Handed back: the run's boxes on it, ``(box, values)`` (``[]`` when nothing changed; ``None``
    where the case was written whole, to the dataset), and the new support."""

    base: tuple[np.ndarray, Attribute] | None = None
    base_support: tuple[tuple[slice, ...] | None, tuple, tuple[slice, ...]] | None = None
    writes: list[tuple[tuple[slice, ...], np.ndarray]] | None = None
    support: tuple[tuple[slice, ...] | None, tuple, tuple[slice, ...]] | None = None


#: The rows of the first spatial axis ``_changed`` compares at a time.
_COMPARED_ROWS = 8


def _changed(old: np.ndarray, new: np.ndarray) -> tuple[slice, ...] | None:
    """The box of the spatial axes (all but the first) holding every pixel where ``new`` is not ``old`` bit for bit,
    ``None`` where none differs."""
    boxes = []
    # A few rows at a time: a map of the whole volume takes longer to allocate than its values to compare.
    for start in range(0, new.shape[1], _COMPARED_ROWS):
        was, now = (values[:, start : start + _COMPARED_ROWS] for values in (old, new))
        if new.itemsize in (1, 2, 4, 8):
            moved = was.view(f"u{new.itemsize}") != now.view(f"u{new.itemsize}")
        else:  # a wider element (complex128): byte by byte, so -0 and 0 differ and a NaN is itself
            moved = np.ascontiguousarray(was).view(np.uint8) != np.ascontiguousarray(now).view(np.uint8)
            moved = moved.reshape(*now.shape, -1).any(-1)
        if moved.any():
            rows, *others = (slice(first, last + 1) for first, last in foreground_spans(moved.any(0)))
            boxes.append((slice(start + rows.start, start + rows.stop), *others))
    return bounding(boxes)


# Below this fraction of allocatable memory, the case takes the whole-volume path.
# KONFAI_STREAM_WORTH_THRESHOLD overrides the fraction.
_STREAM_WORTH_MIN_FRACTION = 0.05


def _records_oom(method: Callable[..., Any]) -> Callable[..., Any]:
    """An out-of-memory error raised in an output's own stages (the blend, the reduction, the way back) is recorded
    on the output before it rises: the restart then finishes on the host rather than shrinking the forward."""

    @functools.wraps(method)
    def recording(self: "OutputDataset", *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            self._host_would_help = True
            raise

    return recording


def _oriented(
    stage: _FinalizeStage, name: str, block: torch.Tensor, attribute: Attribute, shape: list[int]
) -> torch.Tensor:
    """An orientation stage (flip, permute) on ``block``, a slab or a probe of the case of ``shape``: the tensor action
    on a throwaway scope, which would record the block's extent, and the case's geometry written from ``shape``."""
    result = stage(name, block, Attribute(attribute))
    cast(TransformInverse, stage.transform).write_stream_cache_attribute(attribute, shape, name)
    return result


@config("OutputDataset")
class OutputDataset(Dataset, NeedDevice):
    """The sink of one model output: accumulates a case's patches across its copies and models,
    mirrors the geometry and transform chain of the input group ``same_as_group``, and writes the
    result, streamed by slabs whenever that is byte-identical to the assembled path."""

    #: Set by the out-of-memory restart (``finish_on_host``) and kept across ``reset``: every case then blends,
    #: reduces and finishes on the host, the GPU running the forwards alone.
    _host_only = False
    #: Set when moving this output's stages to the host frees the device: an out-of-memory error rose in them, or
    #: they held memory on it when the error rose in the forward. ``finish_on_host`` reads and clears it.
    _host_would_help = False
    #: Set by an incremental session for a run, by case name: a case is then written as the boxes where it moved from
    #: its base, where it has one (``_deliver``).
    revisions: dict[str, OutputRevision] | None = None
    #: Set by ``box_fill``: the network answers with a box of its case and not the case. It records the box on the
    #: case (``konfai.network.prompted.boxed``), and the way back starts with this stage, which puts the answer back,
    #: that value around it. The case is then one patch, run once.
    _placed: Crop | None = None

    def __init__(
        self,
        same_as_group: str = "default:default",
        dataset_filename: str = "default|./Dataset:mha",
        group: str = "default",
        before_reduction_transforms: dict[str, TransformLoader] | None = None,
        after_reduction_transforms: dict[str, TransformLoader] | None = None,
        final_transforms: dict[str, TransformLoader] | None = None,
        patch_combine: str | None = None,
        reduction: str = "Mean",
        attributes: list[str] | None = None,
        state: bool = False,
        box_fill: float | None = None,
        exact_format: bool = False,
    ) -> None:
        filename, _, file_format = split_path_spec(dataset_filename)
        # Not rebased yet: an output named as the inputs' folder (``./Dataset``) takes the store form they have.
        super().__init__(filename, file_format, detect=not exact_format)
        # ``Dataset.__init__`` does not forward ``super().__init__()``: initialize ``NeedDevice`` here.
        NeedDevice.__init__(self)
        self.group = group
        #: A state: an output a prediction session keeps for the case's next prediction (``GroupPrediction``'s
        #: ``from_output``) and does not hand its caller. A batch prediction writes it as any other output.
        self.state = state
        if box_fill is not None:
            self._placed = Crop(fill=box_fill)
        self._before_reduction_transforms = before_reduction_transforms
        self._after_reduction_transforms = after_reduction_transforms
        self._final_transforms = final_transforms
        self._patch_combine = patch_combine
        # "key=value" strings: the config layer accepts list[str], not dict[str, str]. Same spelling as --set.
        # An output holds other values than the image a session identifies: never its token.
        self._attributes = {"ImageToken": ""} | dict(entry.split("=", 1) for entry in attributes or [])
        self.reduction_classpath = reduction
        self.reduction: Reduction
        #: The per-rank budget the streamed-vs-assembled route is priced against, pushed by the predictor.
        self._per_rank_budget_bytes: float | None = None

        self.before_reduction_transforms: list[Transform] = []
        self.after_reduction_transforms: list[Transform] = []
        self.final_transforms: list[Transform] = []
        self.patch_combine: PathCombine | None = None
        #: The models the app's own ``Fold`` folds apart (``Fold.per_model``), side by side in what it leaves.
        self._models_apart = 1
        #: The declared window, kept while a single patch needs none: a re-plan may tile the axes later.
        self._window: PathCombine | None = None

        self.output_layer_accumulator: dict[int, dict[int, Accumulator]] = {}
        self.attributes: dict[int, dict[int, dict[int, Attribute]]] = {}
        self.names: dict[int, str] = {}
        self.nb_data_augmentation = 0
        # One reusable page-locked buffer for GPU->CPU offload, consumed synchronously.
        self._pin_buffer: torch.Tensor | None = None
        # Per-CASE blend device, decided once at the case's first patch (see ``_accumulate_device``):
        # CUDA when every augmentation's volume fits VRAM, else CPU. Never per (case, augmentation).
        self._accum_device: dict[int, torch.device] = {}
        # Same single-decision rule for the CPU-blend reduction device (see ``_reduction_device``).
        self._reduce_device: dict[int, torch.device] = {}
        # Disk writes go to a background writer when the destination serves disjoint files per entry
        # (``Dataset.concurrent_write_safe``) AND the output runs on a GPU; anything else stays inline.
        # ``KONFAI_ASYNC_WRITES`` is tri-state: unset = automatic, ``0`` kills, ``1`` forces.
        raw = os.environ.get("KONFAI_ASYNC_WRITES", "").lower()
        self._async_writes: bool | None
        if raw in ("0", "false") or not self.concurrent_write_safe():
            self._async_writes = False
        elif raw in ("1", "true"):
            self._async_writes = True
        else:
            self._async_writes = None  # decided at the first write, once the device is placed
        self._writer: _AsyncWriter | None = None
        if same_as_group.count(":") != 1:
            raise PredictorError(
                f"same_as_group '{same_as_group}' names no input group: it is '<group_src>:<group_dest>'.",
                "Name the input group the output takes its geometry from, e.g. same_as_group: CT:CT.",
            )
        self.group_src, self.group_dest = same_as_group.split(":")
        # Slab streaming has no config knob: applied per case whenever it is byte-identical to the
        # assembled path (``_plan_stream``). ``KONFAI_STREAMED_WRITES=0`` is a global kill-switch.
        self._streaming_enabled = env_flag("KONFAI_STREAMED_WRITES", True)
        self._stream_plans: dict[int, _StreamPlan | None] = {}
        self._stream_sinks: dict[int, DataStream] = {}
        self._region_states: dict[int, _RegionState] = {}
        self._stream_buffers: dict[int, torch.Tensor] = {}
        self._post_prefix_attributes: dict[int, Attribute] = {}
        self._reported_paths: set[str] = set()
        # One aligner per streamed case: the finalize needs every copy's rows together for the cross-copy reduction.
        self._aligners: dict[int, SlabAligner] = {}

    def set_memory_budget(self, budget_bytes: float | None) -> None:
        """This output's share of the per-rank budget, which its routes and guards are priced against."""
        self._per_rank_budget_bytes = budget_bytes

    def _torch_device(self) -> torch.device:
        """The placed device as ``torch.device`` (``NeedDevice`` may hold a bare CUDA ordinal)."""
        return torch.device("cuda", self.device) if isinstance(self.device, int) else self.device

    def _submit_write(self, operation: Callable[[], None]) -> None:
        """Run ``operation`` on the background writer, or inline when the destination must stay serial.

        Charged to ``wait(write)`` either way, and a submission blocks once the queue is full."""
        if self._async_writes is None:
            self._async_writes = self._torch_device().type == "cuda"
        with PREDICTION_CLOCK.phase("wait(write)"):
            if not self._async_writes:
                operation()
                return
            if self._writer is None:
                self._writer = _AsyncWriter()
            self._writer.submit(operation)

    def finalize_writes(self) -> None:
        """Drain and stop the background writer; every submitted write is on disk when this returns."""
        if self._writer is not None:
            writer, self._writer = self._writer, None
            writer.close()

    # Pinned staging pays off only above this size.
    _PINNED_OFFLOAD_MIN_BYTES = 64 * 1024 * 1024

    @contextmanager
    def _borrow_cpu_patch(self, layer: torch.Tensor) -> Iterator[torch.Tensor]:
        """Lend one CPU patch until this context exits, for synchronous accumulation only.

        The caller must finish consuming the patch within the context: the next offload may overwrite
        its storage."""
        detached = layer.detach()
        if (
            detached.device.type != "cuda"
            or detached.numel() * detached.element_size() < self._PINNED_OFFLOAD_MIN_BYTES
        ):
            yield detached.cpu()
            return
        buffer = self._pin_buffer
        if buffer is None or buffer.shape != detached.shape or buffer.dtype != detached.dtype:
            try:
                buffer = torch.empty(detached.shape, dtype=detached.dtype, pin_memory=True)
            except RuntimeError:  # host cannot lock this much memory -> plain pageable copy
                self._pin_buffer = None
                yield detached.cpu()
                return
            self._pin_buffer = buffer
        # Blocking copy: the host data must be complete before the buffer is lent.
        buffer.copy_(detached)
        yield buffer

    def prepare(self, name_layer: str) -> None:
        konfai_args = f"{konfai_root()}.outputs_dataset.{name_layer}.OutputDataset"

        def build(
            name: str, loaders: dict[str, TransformLoader] | None, before: list[Transform] | None = None
        ) -> list[Transform]:
            transforms = [
                loader.get_transform(classpath, konfai_args=f"{konfai_args}.{name}")
                for classpath, loader in (loaders or {}).items()
            ]
            # Nothing inverts an output's stages (`_inverses` reads the input group's), so none may record an inverse
            # the input's own inverse would pop from the case's stack.
            for position, transform in enumerate(transforms):
                if before is not None:  # a statistic is the output's, none the input or its file left in the scope
                    transform.preceding = [*before, *transforms[:position]]
                if isinstance(transform, Crop):
                    raise PredictorError(
                        f"{konfai_args}.{name}: 'Crop' finds its box as an input is planned, and crops no output.",
                        "Crop the input group, with 'inverse: false' to write the output cropped, or crop the written"
                        " output in a TRANSFORM run.",
                    )
                if isinstance(transform, TransformInverse):
                    transform.apply_inverse = False
            return transforms

        self.before_reduction_transforms = build("before_reduction_transforms", self._before_reduction_transforms, [])
        # Ahead of the input's inverses, which pop the scope: a statistic it holds is taken, no other recorded over it.
        self.after_reduction_transforms = build("after_reduction_transforms", self._after_reduction_transforms)
        self.final_transforms = build("final_transforms", self._final_transforms, self.after_reduction_transforms)

        # The overlap needs an owner whether or not a combine is declared: Trim keeps each patch's
        # central band and never averages.
        module, name = get_module(self._patch_combine or "Trim", "konfai.data.patching")
        self.patch_combine = apply_config(konfai_args)(module_attribute(module, name))()

        module, name = get_module(self.reduction_classpath, "konfai.data.reduction")
        # The classpath is one key, dots and all: escaped so the dotted path is not split through it.
        subtree = f"{konfai_args}.{_escape_key_component(self.reduction_classpath)}"
        self.reduction = apply_config(subtree)(module_attribute(module, name))()

    def set_datasets(self, datasets: list[Dataset]) -> None:
        for transform in (
            *self.before_reduction_transforms,
            *self.after_reduction_transforms,
            *self.final_transforms,
        ):
            transform.set_datasets([*datasets, self])

    def set_patch_config(
        self,
        patch_size: list[int] | None,
        overlap: int | float | str | list[int | float | str] | None,
        nb_data_augmentation: int,
    ) -> None:
        # A single patch covering the volume takes no combine. Anything else keeps EVERY axis, the
        # untiled ones as a single broadcast entry.
        if self.patch_combine is not None:
            self._window = self.patch_combine
        self.patch_combine = None
        if patch_size and any(size > 1 for size in patch_size) and overlap is not None:
            self.patch_combine = self._window
            if self.patch_combine is not None:
                axes = blend_axes(patch_size)
                self.patch_combine.set_patch_config(axes, blend_overlap(overlap, axes))
        elif isinstance(self._window, Fold):
            # It stays on any grid: the output is what it leaves.
            self.patch_combine = self._window
        self.nb_data_augmentation = nb_data_augmentation

    def to(self, device: int):
        super().to(device)
        for transform in [*self.before_reduction_transforms, *self.after_reduction_transforms, *self.final_transforms]:
            transform.to(device)

    def is_done(self, index: int) -> bool:
        # ``.get``: a streamed case cleans itself up inside ``add_layer``, so its index may already be gone.
        accumulators = self.output_layer_accumulator.get(index)
        if accumulators is None or len(accumulators) != self.nb_data_augmentation:
            return False
        return all(acc.is_full() for acc in accumulators.values())

    def _submit_final_write(self, index: int, name: str, tensor: torch.Tensor, attribute: Attribute) -> None:
        """Queue one whole-volume entry write (D2H copy included) on the write path, the case's copies released. A
        mean of TTA copies is no copy's transform but the field; a run whose output its caller averages or composes
        (an ensemble's member, a tile) writes the field too: the native form their headers name goes."""
        copies = self.attributes.pop(index)
        if len(copies) > 1 or os.environ.get(DENSE_TRANSFORMS_ENV):
            for header in [*(copy[0] for copy in copies.values()), attribute]:
                drop_native_form(header)
        write = super().write

        def operation() -> None:
            whole = tuple(slice(0, extent) for extent in tensor.shape[1:])
            if self.revisions is None or not self._deliver(name, whole, tensor, attribute, list(tensor.shape[1:])):
                write(self.group, name, tensor.detach().cpu().numpy(), attribute)

        self._submit_write(operation)

    def write_prediction(self, index: int, name: str, layer: torch.Tensor | None) -> None:
        if layer is not None:  # ``None``: written by parts (``_finalize_region``, ``_stream_way_back``)
            self._submit_final_write(index, name, layer, self.attributes[index][0][0])

    def _deliver(
        self,
        name: str,
        target: tuple[slice, ...],
        block: torch.Tensor,
        attribute: Attribute,
        spatial: list[int],
    ) -> bool:
        """Write ``block``, the written image on ``target`` of its ``spatial`` grid, as part of case ``name``'s
        revision: the box where it moved from the base, if it did. Whether it did: not where the case has no base, or
        a grid, dtype, channels or ``attribute`` other than the base's, which the dataset then writes whole."""
        revision = cast(dict[str, OutputRevision], self.revisions)[name]
        values = block.detach().cpu().numpy()
        base = revision.base
        if revision.writes is None:
            if base is None:
                return False
            if base[0].shape != (values.shape[0], *spatial) or base[0].dtype != values.dtype or base[1] != attribute:
                reason = "its grid, dtype, channels or attributes are not its base's"
                self._report_once(reason, f"incremental: case '{name}' is written whole: {reason}.")
                return False
            revision.writes = []
        changed = _changed(cast(tuple, base)[0][(slice(None), *target)], values)
        if changed is not None:
            box = tuple(slice(t.start + c.start, t.start + c.stop) for t, c in zip(target, changed, strict=True))
            revision.writes.append((box, values[(slice(None), *changed)].copy()))  # not a view of the whole block
        return True

    def __str__(self) -> str:
        params = {
            "filename": self.filename,
            "group": self.group,
            "before_reduction_transforms": self.before_reduction_transforms,
            "after_reduction_transforms": self.after_reduction_transforms,
            "final_transforms": self.final_transforms,
            "patch_combine": self.patch_combine,
            "reduction": self.reduction,
        }
        return str(params)

    def __repr__(self) -> str:
        return str(self)

    @_records_oom
    def add_layer(
        self,
        index_dataset: int,
        index_augmentation: int,
        index_patch: int,
        layer: torch.Tensor,
        dataset: DatasetIter,
        attribute: Attribute | None = None,
        number_of_channels_per_model: list[int] | None = None,
    ):
        with PREDICTION_CLOCK.phase("blend"):
            fold = self.patch_combine if isinstance(self.patch_combine, Fold) else None
            if fold is not None:
                models = number_of_channels_per_model or []
                # Several models side by side, not their mean: the Fold leaves as many channels of each.
                apart = len(models) if fold.per_model and layer.shape[0] == sum(models) else 1
                if apart > 1 and len(set(models)) > 1 and isinstance(fold, MostConfident):  # it splits them evenly
                    raise PredictorError(
                        f"'{type(fold).__name__}' folds several models side by side when they have as many classes each:"
                        f" these have {models}.",
                        "Blend their probabilities (Mean, Gaussian) and take each model's Argmax, or predict them apart.",
                    )
                self._models_apart = fold.models = apart
            # The case opens on what the fold holds, on the patch's grid; a patch inverse keeps the patch's shape, so
            # one pixel of the first patch entered as it came sizes it, a copy (an enter may work in place, and the
            # patch enters once) spread over the patch's grid.
            opening = index_augmentation not in self.output_layer_accumulator.get(index_dataset, {})
            self._ensure_case_state(
                index_dataset,
                index_augmentation,
                (
                    fold.enter(layer[(slice(None),) + (slice(0, 1),) * (layer.dim() - 1)].clone()).expand(
                        -1, *layer.shape[1:]
                    )
                    if fold is not None and opening
                    else layer
                ),
                dataset,
                attribute,
                number_of_channels_per_model,
            )
            attributes = self.attributes[index_dataset][index_augmentation]
            for transform in self._inverses(dataset, patch=True):  # the model's output, undone before the fold
                layer = transform.inverse(self.names[index_dataset], layer, attributes[index_patch])
            if fold is not None:
                layer = fold.enter(layer)
            accumulator = self.output_layer_accumulator[index_dataset][index_augmentation]
        streams = bool(self._stream_plans.get(index_dataset))
        if streams:  # the rows the patch finalizes leave before it is blended
            with PREDICTION_CLOCK.phase("finalize(stream)"):
                self._advance_stream(
                    index_dataset, index_augmentation, index_patch, number_of_channels_per_model, dataset
                )
        with PREDICTION_CLOCK.phase("blend"):
            self._blend_patch(index_dataset, index_patch, layer, accumulator)
        if streams and accumulator.is_full():
            with PREDICTION_CLOCK.phase("finalize(stream)"):
                self._advance_stream(index_dataset, index_augmentation, None, number_of_channels_per_model, dataset)

    def _declare_attributes(self, header: Attribute) -> None:
        """Apply the declared attributes over the inherited ones; an empty value drops a key."""
        for key, value in self._attributes.items():
            if value == "":
                while key in header:  # the whole stack: an earlier entry must not resurface
                    header.pop(key)
            else:
                header[key] = value

    def _ensure_case_state(
        self,
        index_dataset: int,
        index_augmentation: int,
        layer: torch.Tensor,
        dataset: DatasetIter,
        attribute: Attribute | None,
        number_of_channels_per_model: list[int] | None,
    ) -> None:
        """First patch of a (case, augmentation): build the inherited-then-declared header, decide
        the stream plan once per case, and open this augmentation's accumulator."""
        if (
            index_dataset in self.output_layer_accumulator
            and index_augmentation in self.output_layer_accumulator[index_dataset]
        ):
            return
        input_dataset = dataset.get_dataset_from_index(self.group_dest, index_dataset)
        source_attribute = (
            Attribute(attribute) if attribute is not None else Attribute(input_dataset.cache_attributes[0])
        )
        self._declare_attributes(source_attribute)
        slots, patch_size = input_dataset.patch.get_patch_slices(index_augmentation), input_dataset.patch.patch_size
        if len(slots) > 1:
            # The first patch's native form: the case assembled from several patches is that transform nowhere.
            drop_native_form(source_attribute)
        if self._placed is not None:
            answer = [int(extent) for extent in layer.shape[1:]]
            box = None
            if Crop.ANSWERED in source_attribute:
                box = source_attribute.pop_np_array(Crop.ANSWERED).astype(int).reshape(-1, 2)
            case = None if box is None or len(box) != len(answer) else (box.sum(1) + answer).tolist()
            held = [side.stop - side.start for side in slots[0]]
            if len(slots) > 1 or self.nb_data_augmentation > 1 or case != held:
                raise PredictorError(
                    f"Output '{self.group}' is declared a box of its case (box_fill), and case '{input_dataset.name}'"
                    f" comes in {len(slots)} patch(es) and {self.nb_data_augmentation} copy(ies); its answer and the"
                    f" box recorded for it make a case of {case}, where the patch handed holds {held} of it.",
                    "A network answers with a box of a case it is handed whole and unpadded, once, and records the"
                    " box on it (konfai.network.prompted.boxed): use one patch per case (patch_size of 0) and no"
                    " test-time copies, or drop box_fill.",
                )
            # The box, on this output's header alone, as Crop records the one it cuts: its inverse puts the answer
            # back in the case, first on the way back. The accumulator is the answer's own.
            source_attribute["box"] = box
            self._placed.write_stream_cache_attribute(source_attribute, held)
            slots, patch_size = [tuple(slice(0, extent) for extent in answer)], [0] * len(answer)
        if index_dataset not in self.output_layer_accumulator:
            self.output_layer_accumulator[index_dataset] = {}
            self.attributes[index_dataset] = {}
            self.names[index_dataset] = input_dataset.name
            # The slabs are cut along the axis the patch grids are swept along, one for every copy: the aligner
            # joins their rows. max(1, ...): the count is set by load().
            axes = {input_dataset.patch.get_sweep_axis(a) for a in range(max(1, self.nb_data_augmentation))}
            axis = min(axes)
            # A revision whose chain has a window is finalized whole-volume, by the boxes the window reaches.
            windowed = self.revisions is not None and self._windowed(dataset, source_attribute)
            plan = (
                self._plan_stream(dataset, index_dataset, source_attribute, layer, number_of_channels_per_model, axis)
                if self._streaming_enabled and len(axes) == 1 and not windowed
                else None
            )
            self._stream_plans[index_dataset] = plan
            if self._streaming_enabled and plan is None and not windowed:
                reason = (
                    self._stream_refusal(dataset, index_dataset, source_attribute, layer, axis)
                    if len(axes) == 1
                    else "its copies' patch grids are swept along different axes, and their slabs are joined along one"
                )
                self._report_once(
                    f"whole-volume: {reason}",
                    f"streaming: case '{input_dataset.name}' takes the whole-volume path: {reason}."
                    " Reported once per reason.",
                )
            elif plan is not None and not plan.to_sink:
                reason = "the prefix streams into a buffer held whole, and the tail runs from it"
                self._report_once(
                    f"buffered: {reason}", f"streaming: case '{input_dataset.name}' takes the buffered path: {reason}."
                )
            elif plan is not None:
                reason = "every stage after the reduction runs slab by slab into the output"
                self._report_once(
                    f"streamed: {reason}", f"streaming: case '{input_dataset.name}' takes the streamed path: {reason}."
                )
        # Everything past this point reads the header at index 0; a patch-level inverse reads one copy
        # per patch, taken before any inverse ran.
        attributes = self.attributes[index_dataset][index_augmentation] = {0: source_attribute}
        if self._inverses(dataset, patch=True):
            for i in range(1, len(slots)):
                attributes[i] = Attribute(source_attribute)

        accumulator_type = StreamingAccumulator if self._stream_plans[index_dataset] else Accumulator
        self.output_layer_accumulator[index_dataset][index_augmentation] = accumulator_type(
            slots,
            patch_size,
            self.patch_combine,
            batch=False,
            sweep_axis=input_dataset.patch.get_sweep_axis(index_augmentation),
            placement=input_dataset.patch.placement,
        )

    def _way_back(self, dataset: DatasetIter) -> list[_FinalizeStage]:
        """The stages that bring a reduced map back to its case: the inverses, then the final transforms."""
        return [
            *(_FinalizeStage(transform, True) for transform in self._inverses(dataset, patch=False)),
            *(_FinalizeStage(transform, False) for transform in self.final_transforms),
        ]

    def _windowed(self, dataset: DatasetIter, attribute: Attribute) -> bool:
        """Whether a stage of the case's way back declares a window (:meth:`TransformInverse.inverse_window`)."""
        inverses = self._inverses(dataset, False)
        return any(transform.inverse_window(Attribute(attribute)) is not None for transform in inverses)

    def _inverses(self, dataset: DatasetIter, patch: bool) -> list[TransformInverse]:
        """The transforms of the mirrored group the output is passed back through, last first: its patch
        transforms for each patch, its case transforms for the reduced volume."""
        group = dataset.groups_src[self.group_src][self.group_dest]
        return [
            *([self._placed] if self._placed is not None and not patch else []),  # a box of what the group leaves
            *(
                transform
                for transform in reversed(group.patch_transforms if patch else group.transforms)
                if isinstance(transform, TransformInverse) and transform.apply_inverse
            ),
        ]

    def _blend_patch(self, index_dataset: int, index_patch: int, layer: torch.Tensor, accumulator: Accumulator) -> None:
        """Blend one patch on the case's accumulate device."""
        if index_dataset not in self._accum_device:
            self._accum_device[index_dataset] = self._accumulate_device(layer, accumulator)
            if layer.device.type != "cpu" and self._accum_device[index_dataset].type == "cpu":
                self._report_once(
                    "host-accumulate",
                    f"case '{self.names[index_dataset]}' accumulates on the host.",
                )
        target = self._accum_device[index_dataset]
        # A GPU accumulator takes the patch straight in; a CPU one takes an offloaded copy, but for the case's only
        # patch, copied straight into the host buffer: staged, the whole case would be held twice.
        if target.type == "cpu":
            accumulator.device = target
            if layer.device.type != "cpu" and len(accumulator.patch_slices) > 1:
                with self._borrow_cpu_patch(layer) as cpu_patch:
                    accumulator.add_layer(index_patch, cpu_patch)
                return
        elif str(layer.device) != str(target):
            layer = layer.to(target)
        try:
            accumulator.add_layer(index_patch, layer)
        except torch.cuda.OutOfMemoryError:
            # Nothing is blended yet, so the rest of the case blends on the CPU; a mid-blend OOM is fatal.
            if layer.device.type == "cpu" or not accumulator.is_empty():
                raise
            self._accum_device[index_dataset] = torch.device("cpu")
            torch.cuda.empty_cache()
            with self._borrow_cpu_patch(layer) as cpu_patch:
                accumulator.add_layer(index_patch, cpu_patch)

    def _advance_stream(
        self,
        index_dataset: int,
        index_augmentation: int,
        index_patch: int | None,
        number_of_channels_per_model: list[int] | None,
        dataset: DatasetIter,
    ) -> None:
        """Push the slabs ``index_patch`` releases, or every one left when None (the copy is whole), through the
        aligner and the finalize chain, one at a time; on any error, abort the sink and every slab stage before
        re-raising."""
        accumulator = cast(StreamingAccumulator, self.output_layer_accumulator[index_dataset][index_augmentation])
        try:
            axis = cast(_StreamPlan, self._stream_plans[index_dataset]).axis
            aligner = self._aligners.setdefault(index_dataset, SlabAligner(self.nb_data_augmentation, axis=axis))

            def joint() -> Iterator[tuple[slice, dict[int, torch.Tensor]]]:
                for slab in accumulator.release(index_patch):
                    yield from aligner.push(index_augmentation, [slab])
                    del slab  # before the next one is cut

            self._consume_slabs(index_dataset, joint(), number_of_channels_per_model, dataset)
            if index_patch is None:
                accumulator.finalize()
                aligner.push(index_augmentation, [], finished=True)
            finished = aligner.complete
            if finished:
                self._finish_stream(index_dataset)
        except BaseException as error:

            def abort(error: BaseException = error, index: int = index_dataset) -> None:
                sink = self._stream_sinks.pop(index, None)
                if sink is not None:
                    sink.abort(error)

            with suppress(Exception):
                self._submit_write(abort)
            self._abort_slab_stages(index_dataset)
            raise
        if finished:
            self._close_stream(index_dataset)

    @staticmethod
    def _voxel_local(locality: PatchLocality, attribute: Attribute) -> bool:
        """POINTWISE, or GLOBAL_STAT whose statistic the case attribute carries once the statistics are seeded
        (``StatisticsSeeded``); a ``Clip`` bound recorded by an earlier stage is otherwise measured again, on what the
        stage is handed."""
        if locality.kind is LocalityKind.POINTWISE:
            return True
        return (
            locality.kind is LocalityKind.GLOBAL_STAT
            and all(key in attribute for key in locality.stat_keys)
            and (not locality.stat_keys or "StatisticsSeeded" in attribute)
        )

    def _report_once(self, key: str, message: str) -> None:
        """One line the first time a distinct non-window-bounded outcome appears; repeats are silent."""
        if key not in self._reported_paths:
            self._reported_paths.add(key)
            print(f"[KonfAI] {message}")

    def _worth_streaming(self, dataset: DatasetIter, index: int, layer: torch.Tensor) -> bool:
        """Whether this case's output is heavy enough for the per-slab machinery to pay: its accumulators, or the output
        they are written back as on the case's own grid, which a resample undone can make many times larger (the
        whole-volume path holds it). The estimate is taken before the patch-level inverses, so a dtype-widening
        inverse under-counts by at most 2x."""
        case = dataset.get_dataset_from_index(self.group_dest, index)
        voxels = max(int(np.prod(case.shapes[0])) * self.nb_data_augmentation, int(np.prod(case.base_shape[1:])))
        assembled = int(layer.shape[0]) * voxels * layer.element_size()
        raw = os.environ.get("KONFAI_STREAM_WORTH_THRESHOLD")
        try:
            fraction = float(raw) if raw is not None else _STREAM_WORTH_MIN_FRACTION
        except ValueError:
            warnings.warn(
                f"KONFAI_STREAM_WORTH_THRESHOLD={raw!r} is not a number; using {_STREAM_WORTH_MIN_FRACTION}.",
                KonfAIWarning,
                stacklevel=2,
            )
            fraction = _STREAM_WORTH_MIN_FRACTION
        return assembled >= fraction * self._budget_bytes()

    def _budget_bytes(self) -> float:
        """This rank's memory budget: the config's, never the machine's free memory."""
        if self._per_rank_budget_bytes is not None:
            return self._per_rank_budget_bytes
        return resolve_memory_budget(None).per_rank_bytes(node_local_ranks())

    def _stream_refusal(
        self, dataset: DatasetIter, index: int, attribute: Attribute, layer: torch.Tensor | None = None, axis: int = 0
    ) -> str | None:
        """Why this case cannot stream at all, or ``None`` when a plan can be drawn for it. ``axis``: the one its
        slabs are cut along."""
        if self.nb_data_augmentation < 1:
            return "no copy of the case is planned"
        if not self.reduction.voxel_local:
            return f"the reduction {type(self.reduction).__name__} is not pixel-local"
        if layer is not None and not self._worth_streaming(dataset, index, layer):
            return (
                "the case is too light for slab streaming to pay, its output being under"
                f" KONFAI_STREAM_WORTH_THRESHOLD (default {_STREAM_WORTH_MIN_FRACTION}) of the per-rank memory budget"
            )
        if self.nb_data_augmentation != 1:
            try:
                streamable = self._tta_streamable(dataset, index, attribute, axis)
            except Exception as error:  # nosec B110 - an unprobeable draw keeps the case on the whole-volume path
                return f"a TTA copy's un-augment could not be probed ({type(error).__name__}: {error})"
            if not streamable:
                return "a TTA copy's un-augment does not act slab by slab (it moves the slab axis)"
        for transform in self.before_reduction_transforms:
            locality = transform.patch_locality(Attribute(attribute))
            # A SLAB before-reduction transform streams through ``stream_slab``, which hands it slabs of the first
            # axis; any other non-voxel-local one refuses outright.
            if locality.kind is LocalityKind.SLAB:
                if axis != 0:
                    return (
                        f"the before-reduction transform {type(transform).__name__} takes slabs of the first axis, and"
                        f" the case's patch grid is swept along axis {axis}"
                    )
            elif not self._voxel_local(locality, attribute):
                return f"the before-reduction transform {type(transform).__name__} is not pixel-local"
        return None

    def _plan_stream(
        self,
        dataset: DatasetIter,
        index: int,
        attribute: Attribute,
        layer: torch.Tensor | None = None,
        number_of_channels_per_model: list[int] | None = None,
        axis: int = 0,
    ) -> _StreamPlan | None:
        """The streaming plan for this case, its slabs cut along ``axis``, or ``None`` for the whole-volume path.

        The streamed part of the finalize chain is ``[pointwise*][region and pointwise stages]``. What
        streaming cannot honor becomes a whole-volume TAIL run once on a post-reduction buffer, as does
        a destination that cannot serve region writes. Refused outright: a reduction that is not
        voxel-local, a non-voxel-local before-reduction transform, a TTA copy whose un-augment does not
        act slab by slab (``_tta_streamable``), or a case too light to pay (``_worth_streaming``): see
        ``_stream_refusal``.
        """
        if self._stream_refusal(dataset, index, attribute, layer, axis) is not None:
            return None
        stages = [
            *(_FinalizeStage(transform, False) for transform in self.after_reduction_transforms),
            *self._way_back(dataset),
        ]
        pipe_start: int | None = None
        tail_start = len(stages)
        slab_stages = set()
        for position, stage in enumerate(stages):
            locality = stage.locality(Attribute(attribute))
            if self._voxel_local(locality, attribute):
                continue
            if locality.kind is LocalityKind.SLAB and not stage.inverted and pipe_start is None and axis == 0:
                # A SLAB stage streams through ``stream_slab``, slabs of the first axis, only on the accumulator grid.
                slab_stages.add(position)
                continue
            # A region stage measuring its own input (a B-spline's range) waits in the tail, seeded from the buffer: a
            # statistic present in the case's attribute describes another tensor.
            if locality.kind.is_region and not locality.stat_keys:
                if pipe_start is None:
                    pipe_start = position
                continue
            tail_start = position
            break
        if tail_start < len(stages) or not self.can_stream_data(attribute):
            # A whole-volume tail swallows the region stages too: the buffer sits on the accumulator grid.
            if pipe_start is not None:
                tail_start = min(tail_start, pipe_start)
            return _StreamPlan(stages, None, tail_start, to_sink=False, slab_stages=frozenset(slab_stages), axis=axis)
        return _StreamPlan(stages, pipe_start, len(stages), to_sink=True, slab_stages=frozenset(slab_stages), axis=axis)

    @staticmethod
    def _copy_draw(dataset: DatasetIter, index_augmentation: int) -> tuple[list[DataAugmentation], int] | None:
        """The augmentations of copy ``index_augmentation`` and its index in their list, ``None`` for copy 0."""
        if index_augmentation == 0:
            return None
        i = index_augmentation - 1
        for data_augmentations in dataset.data_augmentations_list:
            if i < data_augmentations.nb:
                return data_augmentations.data_augmentations, i
            i -= data_augmentations.nb
        return None

    def _unaugment(
        self, dataset: DatasetIter, index: int, index_augmentation: int, tensor: torch.Tensor
    ) -> torch.Tensor:
        """Undo copy ``index_augmentation``'s draw on ``tensor``: the augmentations applied in reverse,
        bound by the case index the draw was made under."""
        draw = self._copy_draw(dataset, index_augmentation)
        if draw is None:
            return tensor
        augmentations, a = draw
        case = dataset.get_dataset_from_index(self.group_dest, index).index
        for data_augmentation in reversed(augmentations):
            tensor = data_augmentation.inverse(case, a, tensor)
        return tensor

    def _tta_streamable(self, dataset: DatasetIter, index: int, attribute: Attribute, axis: int = 0) -> bool:
        """Whether every copy's un-augment acts slab by slab along ``axis``, read from the declarations alone.

        A POINTWISE draw does; an ORIENTATION draw does when its declared region remap fixes the slab
        axis row for row and its shape fold keeps the slab extent. Any other kind refuses outright.
        """
        input_dataset = dataset.get_dataset_from_index(self.group_dest, index)
        case = input_dataset.index
        for index_augmentation in range(1, self.nb_data_augmentation):
            draw = self._copy_draw(dataset, index_augmentation)
            if draw is None:
                continue
            augmentations, a = draw
            shape = [int(extent) for extent in input_dataset.shapes[0]]
            for augmentation in augmentations:
                locality = augmentation.patch_locality(case, a, Attribute(attribute))
                if locality.kind is LocalityKind.POINTWISE:
                    continue
                if locality.kind is not LocalityKind.ORIENTATION:
                    return False
                out_shape = [int(extent) for extent in augmentation.stream_shape(case, a, list(shape))]
                if out_shape[axis] != shape[axis]:
                    return False
                for row in range(out_shape[axis]):
                    target = _slab(slice(row, row + 1), out_shape, axis)
                    source = augmentation.stream_region_source(case, a, target, shape)
                    if (source[axis].start, source[axis].stop) != (row, row + 1):
                        return False
                shape = out_shape
        return True

    def _consume_slabs(
        self,
        index: int,
        slabs: Iterator[tuple[slice, dict[int, torch.Tensor]]],
        number_of_channels_per_model: list[int] | None,
        dataset: DatasetIter,
    ) -> None:
        """Run each jointly finalized slab through the plan's prefix, and hand on what it leaves in blocks of a slab's
        bytes at most: an Argmax leaves one channel of many, and the store takes its chunks from the first block."""
        held: list[tuple[slice, torch.Tensor]] = []
        for region, copies in slabs:
            plan = cast(_StreamPlan, self._stream_plans[index])
            block, attribute, stacked = self._finalize_slab(
                index, copies, number_of_channels_per_model, plan, dataset, region
            )
            held.append((region, block))
            full = (len(held) + 1) * block.nbytes > 2 * SLAB_VALUES
            del copies, block  # before the next slab is cut
            if full:
                self._land_slabs(index, held, attribute, stacked)
        if held:
            self._land_slabs(index, held, attribute, stacked)

    def _land_slabs(
        self, index: int, held: list[tuple[slice, torch.Tensor]], attribute: Attribute, stacked: bool
    ) -> None:
        """Hand the prefix's blocks on as one, to the region stream, the sink or the buffer, and empty ``held``. The
        first fixes the case's state (see ``_init_stream_state``)."""
        plan = cast(_StreamPlan, self._stream_plans[index])
        spatial = self.output_layer_accumulator[index][0].shape
        region = slice(held[0][0].start, held[-1][0].stop)
        lead = held[0][1].dim() - len(spatial)
        block = held[0][1] if len(held) == 1 else torch.cat([block for _, block in held], dim=lead + plan.axis)
        held.clear()
        if index not in self._post_prefix_attributes:
            plan = self._init_stream_state(index, replace(plan, stacked=stacked), block, attribute)
        state = self._region_states.get(index)
        if state is not None:
            for target, emitted in cast(SlabRegionStream, state.stream).push(region, block):
                self._write_stream_block(index, target, emitted, cast(Attribute, state.attribute))
        elif plan.to_sink:
            self._write_stream_block(index, _slab(region, spatial, plan.axis), block, attribute)
        else:
            buffer = self._stream_buffers[index]
            buffer[(*(slice(None),) * lead, *_slab(region, spatial, plan.axis))] = block.to(buffer.device)

    def _init_stream_state(
        self, index: int, plan: _StreamPlan, block: torch.Tensor, attribute: Attribute
    ) -> _StreamPlan:
        """Fix the case's streaming state at its first slab, when the prefix output is known."""
        self._post_prefix_attributes[index] = Attribute(attribute)
        spatial = [int(extent) for extent in self.output_layer_accumulator[index][0].shape]
        if plan.pipe_start is not None:
            state = self._make_pipe_state(index, plan, spatial, block)
            if state is None:
                plan = replace(plan, pipe_start=None, tail_start=plan.pipe_start, to_sink=False)
            else:
                self._region_states[index] = state
        if not plan.to_sink:
            lead = list(block.shape[: block.dim() - len(spatial)])
            try:
                buffer = torch.empty([*lead, *spatial], dtype=block.dtype, device=block.device)
            except torch.cuda.OutOfMemoryError:
                buffer = torch.empty([*lead, *spatial], dtype=block.dtype, device="cpu")
            self._stream_buffers[index] = buffer
        self._stream_plans[index] = plan
        return plan

    def _make_pipe_state(
        self,
        index: int,
        plan: _StreamPlan,
        in_shape: list[int],
        block: torch.Tensor,
        seed: tuple[tuple[str, np.ndarray], ...] = (),
        whole: bool = False,
    ) -> _RegionState | None:
        """Wire the case's streamed pipe into one :class:`SlabRegionStream`, or answer ``None`` for
        the buffered tail where streaming would not be exact or would wait for the whole case (unless its input is
        ``whole`` already: then it only puts the output in blocks)."""
        pipe = plan.stages[cast(int, plan.pipe_start) :]
        state = self._plan_pipe(index, pipe, in_shape, block, self._post_prefix_attributes[index], seed)
        if state is None:
            return None
        state.stream = SlabRegionStream(
            state.pull, state.produce, in_shape, state.shapes[-1], plan.axis, SLAB_VOXELS // max(1, state.widest)
        )
        if not whole and not state.stream.streams:
            # One block of the whole case (the faces grid resampling apart an axis other than the slab axis): the
            # buffered tail streams it along the axis it does stream along (``_stream_tail``).
            reason = "every region of its pipe reads the whole case along the slab axis"
            self._report_once(
                reason, f"streaming: case '{self.names[index]}' takes the buffered path: {reason} ({plan.axis})."
            )
            return None
        return state

    def _plan_pipe(
        self,
        index: int,
        pipe: list[_FinalizeStage],
        in_shape: list[int],
        block: torch.Tensor,
        attr0: Attribute,
        seed: tuple[tuple[str, np.ndarray], ...] = (),
        refused: str = "streaming: case '{name}' takes the buffered path",
    ) -> _RegionState | None:
        """The case's region pipe through ``pipe``, the region and pointwise stages that end the finalize chain, or
        ``None`` where a region of it would not be exact, which ``refused`` says once.

        The pull map folds each stage's declaration backward from the written region down to the
        accumulator; ``produce`` walks the pipe forward over the pulled window. The fold is planned
        by walking a one-pixel corner of ``block`` through the pipe with one evolving attribute (from ``attr0``,
        the case's attributes where the pipe starts),
        and ``produce`` replays the same transitions on a fresh copy per region. ``seed`` is the
        first stage's statistics, pushed right before it runs and taken back after it.
        """
        name = self.names[index]

        corner: tuple[EllipsisType | slice, ...] = (Ellipsis, *([slice(0, 1)] * len(in_shape)))
        probe = block[corner].clone()
        widest = probe.numel()
        walking = Attribute(attr0)
        shapes = [list(in_shape)]
        kinds: list[LocalityKind] = []
        pull_fns: list[Callable[[tuple[slice, ...]], list[slice]]] = []
        walks: list[Attribute] = []
        try:
            for position, stage in enumerate(pipe):
                shape = shapes[-1]
                judged = Attribute(walking)
                for key, value in seed if position == 0 else ():
                    judged[key] = value
                locality = stage.locality(judged)
                if locality.kind.is_region and locality.stat_keys and not (position == 0 and seed):
                    # A statistic of the stage's own input, which no slab holds: only the first stage is seeded.
                    raise PredictorError(f"{type(stage.transform).__name__} needs {sorted(locality.stat_keys)}")
                kinds.append(locality.kind)
                snapshot = Attribute(walking)
                walks.append(snapshot)
                if locality.kind is LocalityKind.HALO:
                    pull_fns.append(_HaloPull(_halo_radii(locality.halo, len(shape)), shape))
                    shapes.append(list(shape))
                    probe = stage.stream_region(name, probe, _corner_context(shape), walking)
                elif locality.kind.is_region:
                    transform = stage.transform
                    if stage.inverted:
                        transform = cast(TransformInverse, transform)
                        pull_fns.append(_RemapPull(transform.stream_region_target, shape, snapshot, name))
                        out = transform.inverse_transform_shape(list(shape), Attribute(walking))
                    else:
                        pull_fns.append(_RemapPull(transform.stream_region_source, shape, snapshot, name))
                        out = transform.transform_shape(self.group_src, name, list(shape), Attribute(walking))
                    shapes.append([int(extent) for extent in out])
                    if locality.kind is LocalityKind.REGRID:
                        # A regrid states its transition instead of performing it: the one-pixel probe
                        # cannot run through its inverse.
                        if stage.inverted:
                            cast(TransformInverse, transform).inverse_stream_cache_attribute(walking, shape)
                        else:
                            transform.write_stream_cache_attribute(walking, shape, name)
                        continue
                    # The stage's attribute transition on the probe: a crop's tensor answer is dropped, its pops kept.
                    result = (
                        _oriented(stage, name, probe, walking, shape)
                        if locality.kind is LocalityKind.ORIENTATION and not stage.inverted
                        else stage(name, probe, walking)
                    )
                    if locality.kind is not LocalityKind.CROP:
                        probe = result
                else:
                    # The plan judged every stage on the case's attribute as it stands; walked through
                    # the stages before it, a stage can turn out to need the whole volume (Canonical's
                    # inverse once a Resample inverse has restored an oblique direction).
                    if not self._voxel_local(locality, walking):
                        raise PredictorError(
                            f"{type(stage.transform).__name__} is {locality.kind.name} on this case:"
                            f" {locality.reason or 'it reads beyond its own pixels'}"
                        )
                    pull_fns.append(lambda target: list(target))
                    shapes.append(list(shape))
                    probe = stage.stream_region(name, probe, _corner_context(shape), walking)
                widest = max(widest, probe.numel())
            walks.append(Attribute(walking))
        except Exception as error:  # nosec B110 - an unplannable pipe keeps the case on the buffered path
            reason = f"its region pipe could not be planned ({type(error).__name__}: {error})"
            self._report_once(refused + reason, f"{refused.format(name=name)}: {reason}.")
            return None

        def spans_for(target: tuple[slice, ...]) -> list[list[slice]]:
            """The region of each inter-stage space behind ``target``, folded back to the accumulator."""
            spans: list[list[slice]] = [list(target)]
            for pull_stage in reversed(pull_fns):
                spans.append(pull_stage(tuple(spans[-1])))
            spans.reverse()
            return spans

        def produce(window: torch.Tensor, target: tuple[slice, ...], source: list[slice]) -> torch.Tensor:
            attribute = Attribute(attr0)
            spans = spans_for(target)
            block = window
            for i, (stage, kind) in enumerate(zip(pipe, kinds, strict=True)):
                for key, value in seed if i == 0 else ():
                    attribute[key] = value
                block = self._apply_pipe_stage(
                    stage, kind, block, tuple(spans[i + 1]), spans[i], shapes[i], shapes[i + 1], attribute, name
                )
                for key, _ in seed if i == 0 else ():
                    attribute.pop(key)
            state.attribute = attribute
            return block

        state = _RegionState(shapes, widest, spans_for, produce, walks)  # named: ``produce`` records its attribute
        return state

    #: The grain of a window's support, in pixels per axis of the written image.
    _SUPPORT_TILE = 64

    def _finalize_region(self, index: int, result: torch.Tensor, dataset: DatasetIter, spatial: list[int]) -> bool:
        """Write case ``index`` of an incremental session from ``result``, its copies reduced and the stages after
        the reduction run (on the accumulator's grid, ``spatial``), as the boxes of the written image that read the
        window of its way back, this run's and its base's: outside them two predictions write the same, since the
        window's stage writes a constant there and the stages after it read their input alone. Whether it did, the
        base's support standing for this window; either way the new support is kept for the next run, and otherwise
        the case is finalized whole and compared."""
        name = self.names[index]
        revision = cast(dict[str, OutputRevision], self.revisions)[name]
        attribute = self.attributes[index][0][0]
        refused = "incremental: case '{name}' is finalized whole"
        reason = "no stage of its way back declares a window"
        if not self._windowed(dataset, attribute):
            self._report_once(reason, f"{refused.format(name=name)}: {reason}.")
            return False
        stages = self._way_back(dataset)
        state = self._plan_pipe(index, stages, spatial, result, Attribute(attribute), refused=refused)
        if state is None:
            return False
        offset: list[int] | None = None
        for position in reversed(range(len(stages))):
            stage = stages[position]
            if stage.inverted:
                offset = cast(TransformInverse, stage.transform).inverse_window(state.attributes[position])
            if offset is not None:
                break
            if not stage.transform.reads_input_only:
                reason = f"{type(stage.transform).__name__}, after its window, reads more than its input"
                break
        if offset is None:
            self._report_once(reason, f"{refused.format(name=name)}: {reason}.")
            return False
        inner, outer = state.shapes[position], state.shapes[position + 1]
        window = tuple(
            slice(min(max(0, at), n), min(n, max(0, at + m))) for at, m, n in zip(offset, inner, outer, strict=True)
        )
        # What the image outside the support rests on: the window's stage, the grids and attributes past the window.
        key = (
            str(result.dtype),
            tuple(result.shape[: result.dim() - len(spatial)]),
            position,
            tuple(tuple(shape) for shape in state.shapes[position + 1 :]),
            tuple(sorted(state.attributes[position + 1].items())),
        )
        base = revision.base_support if revision.base_support is not None and revision.base_support[1] == key else None
        if base is not None and base[2] == window:  # an object corrected in its window: the same support
            support = base[0]
        else:
            support = state.support(window, self._SUPPORT_TILE, position + 1)
        revision.support = (support, key, window)
        if revision.base is None or base is None:
            self._report_once(
                "no base support",
                f"{refused.format(name=name)}: it has no revision written from this window to start from.",
            )
            return False
        # The key pins the dtype, channels and grid: the base was written from it, and nothing since.
        revision.writes = []
        for box in (support,) if support == base[0] else (support, base[0]):
            if box is not None:
                self._deliver(name, box, state.box(result, box), Attribute(), state.shapes[-1])
        self.attributes.pop(index, None)
        return True

    def _apply_pipe_stage(
        self,
        stage: _FinalizeStage,
        kind: LocalityKind,
        block: torch.Tensor,
        target: tuple[slice, ...],
        source: list[slice],
        in_shape: list[int],
        out_shape: list[int],
        attribute: Attribute,
        name: str,
    ) -> torch.Tensor:
        """Run one pipe stage on its pulled block, by declared kind, never by stage name. Every stage that
        runs is told where its block sits, as the read side's dispatcher tells it: a stage reading a
        companion volume (Mask) reads its region, and every other falls back to its whole call."""
        context = RegionContext(tuple(source), tuple(target), tuple(in_shape))
        if kind is LocalityKind.CROP:
            # The pull already translated the region, so the block IS the answer; the stage still
            # runs for its attribute transition.
            stage(name, block, attribute)
            return block
        if kind is LocalityKind.REGRID:
            # Region-aware on both sides; the geometry is written from the FULL shape.
            if stage.inverted:
                remapper = cast(TransformInverse, stage.transform)
                result = remapper.stream_region_inverse(name, block, context, Attribute(attribute))
                remapper.inverse_stream_cache_attribute(attribute, in_shape)
            else:
                result = stage.transform.stream_region(name, block, context, Attribute(attribute))
                stage.transform.write_stream_cache_attribute(attribute, in_shape, name)
            return result
        if kind is LocalityKind.ORIENTATION and not stage.inverted:
            return _oriented(stage, name, block, attribute, in_shape)
        result = stage.stream_region(name, block, context, attribute)
        if kind is LocalityKind.HALO:
            lead = (slice(None),) * (result.dim() - len(target))
            crop = tuple(slice(t.start - s.start, t.stop - s.start) for t, s in zip(target, source, strict=False))
            result = result[(*lead, *crop)]
        return result

    def _write_stream_block(
        self, index: int, target: tuple[slice, ...], block: torch.Tensor, attribute: Attribute
    ) -> None:
        """Write one finalized output block into the case's sink (opened at the first block).

        The whole write is one submitted operation, so ``_stream_sinks`` is only touched in
        submission order; the attribute is snapshotted: the region state's evolves."""
        state = self._region_states.get(index)
        spatial = (
            state.shapes[-1]
            if state is not None
            else [int(extent) for extent in self.output_layer_accumulator[index][0].shape]
        )
        name = self.names[index]
        attribute = Attribute(attribute)

        def operation() -> None:
            array = block.detach().cpu().numpy()
            sink = self._stream_sinks.get(index)
            if sink is None:
                sink = self.open_data_stream(
                    self.group, name, [array.shape[0], *spatial], array.dtype, attribute, list(array.shape)
                )
                if sink is None:
                    raise PredictorError(
                        f"Streamed write refused by the '{self.file_format}' backend for dtype"
                        f" '{array.dtype}' on output '{self.group}': write it to an h5 or omezarr"
                        f" dataset, or set KONFAI_STREAMED_WRITES=0 to force the whole-volume path."
                    )
                self._stream_sinks[index] = sink
            sink.write_slice((slice(0, array.shape[0]), *target), array)

        self._submit_write(operation)

    def _finish_stream(self, index: int) -> None:
        """Complete the case: flush the region scheduler, or run the whole-volume tail on the buffer
        and write it classically."""
        plan = cast(_StreamPlan, self._stream_plans[index])
        state = self._region_states.get(index)
        if state is not None:
            for target, emitted in cast(SlabRegionStream, state.stream).finalize():
                self._write_stream_block(index, target, emitted, cast(Attribute, state.attribute))
            return
        if plan.to_sink:
            return
        result = self._stream_buffers.pop(index)
        attribute = Attribute(self._post_prefix_attributes[index])
        name = self.names[index]
        spatial = [int(extent) for extent in self.output_layer_accumulator[index][0].shape]
        if self._stream_tail(index, plan, result, attribute, spatial):
            return
        self._report_once("tail whole", f"streaming: case '{name}' runs its tail whole-volume on the buffer.")
        for position, stage in enumerate(plan.stages[plan.tail_start :], plan.tail_start):
            with _stacked(attribute, plan.stacked and position == 0):
                result = stage(name, result, attribute)
        self._submit_final_write(index, name, result, attribute)

    def _stream_tail(
        self,
        index: int,
        plan: _StreamPlan,
        buffer: torch.Tensor,
        attribute: Attribute,
        spatial: list[int],
        whole_in_one_block: bool = False,
    ) -> bool:
        """Stream the tail from the buffer, on the accumulator's ``spatial`` grid, into the sink when its stages are region
        or per-pixel ones and all it waited for is the buffer: whole along the slab axis (the faces grid resampling another
        axis apart), or its range per channel, which its first stage clips to (a B-spline), measured on the buffer and
        seeded for that stage alone.
        The tail runs as a region pipe along the first axis it streams along, the slab axis first, and the finalized
        case is never held whole. A later stage wanting a statistic of its own input keeps the tail whole
        (``_make_pipe_state`` refuses it). ``whole_in_one_block``: a tail whose widest grid fits one block is left to
        the whole write. Whether it streamed."""
        localities = [stage.locality(Attribute(attribute)) for stage in plan.stages[plan.tail_start :]]
        if not localities or localities[0].stat_keys not in (frozenset(), frozenset(RANGE_KEYS)):
            return False
        if not all(locality.kind.is_region or self._voxel_local(locality, attribute) for locality in localities):
            return False
        if buffer.dim() != len(spatial) + 1 or not self.can_stream_data(attribute):
            return False
        seed: tuple[tuple[str, np.ndarray], ...] = ()
        if localities[0].stat_keys:
            # Each channel's range, NaN left out, folded slab by slab as the store's statistics are: only the slab in
            # hand is moved to the host or widened.
            extent = spatial[plan.axis]
            rows = max(1, SLAB_VOXELS // max(1, buffer.numel() // extent))
            slabs = (
                _host_array(buffer.narrow(plan.axis + 1, first, min(rows, extent - first)))
                for first in range(0, extent, rows)
            )
            stats = data_statistics(slabs, keys=[_STREAM_STATS[key] for key in RANGE_KEYS])
            seed = tuple((key, np.asarray(stats[_STREAM_STATS[key]], np.float64)) for key in RANGE_KEYS)
        tail = replace(plan, pipe_start=plan.tail_start, tail_start=len(plan.stages), to_sink=True)
        for axis in sorted(range(len(spatial)), key=lambda axis: axis != plan.axis):
            state = self._make_pipe_state(index, replace(tail, axis=axis), spatial, buffer, seed)
            if state is not None:
                break
        if state is None:  # no axis streams (a one-pixel input): the buffer, whole, put back block by block
            axis, state = plan.axis, self._make_pipe_state(index, tail, spatial, buffer, seed, whole=True)
        if state is None:
            return False
        # A slab completes what its rows become through the pipe, which an inverse onto a finer grid makes many times
        # larger: sized on the pipe's largest grid, in every channel of its widest stage.
        widest = state.widest * max(int(np.prod(shape)) for shape in state.shapes)
        if whole_in_one_block and widest <= SLAB_VOXELS:
            return False
        self._report_once(
            f"tail along {axis}",
            f"streaming: case '{self.names[index]}' streams its tail from the buffer along axis {axis}.",
        )
        self._region_states[index] = state
        stream = cast(SlabRegionStream, state.stream)
        extent = spatial[axis]
        rows = max(1, SLAB_VOXELS // max(1, widest // extent))
        for first in range(0, extent, rows):
            region = slice(first, min(first + rows, extent))
            for target, block in stream.push(region, buffer[(slice(None), *_slab(region, spatial, axis))]):
                self._write_stream_block(index, target, block, cast(Attribute, state.attribute))
        for target, block in stream.finalize():
            self._write_stream_block(index, target, block, cast(Attribute, state.attribute))
        return True

    def _stream_way_back(self, index: int, result: torch.Tensor, dataset: DatasetIter, spatial: list[int]) -> bool:
        """Write a case assembled whole, its copies reduced (on the accumulator's grid, ``spatial``), by the blocks
        its way back makes of it: a window put back in its case, or a map brought onto a finer grid, is many times what the
        accumulator held, whatever kept the case off the slabs (a copy mirrored along them). Whether it did: not a
        case whose way back fits one block at its widest, sized on the grids it makes and not the one it is handed, nor
        a session's, which keeps the case written to compare the next one with."""
        if not self._streaming_enabled or self.revisions is not None:
            return False
        stages = self._way_back(dataset)
        attribute = Attribute(self.attributes[index][0][0])
        if self.nb_data_augmentation > 1 or os.environ.get(DENSE_TRANSFORMS_ENV):
            drop_native_form(attribute)  # as a whole write does (``_submit_final_write``)
        self._post_prefix_attributes[index] = attribute
        try:
            plan = _StreamPlan(stages, None, 0, to_sink=False)
            streamed = self._stream_tail(index, plan, result, attribute, spatial, whole_in_one_block=True)
        except BaseException as error:
            with suppress(Exception):
                self._close_stream(index, error)
            raise
        if streamed:
            self._close_stream(index)
        else:
            self._post_prefix_attributes.pop(index)
        return streamed

    def _prepare_copy_slab(
        self,
        index: int,
        index_augmentation: int,
        layer: torch.Tensor,
        number_of_channels_per_model: list[int] | None,
        dataset: DatasetIter,
        region: slice,
        spatial: list[int],
        axis: int,
    ) -> torch.Tensor:
        """One copy's slab through the per-copy head of ``_get_output``: un-augment it, split the model
        chunks, run before_reduction on each, and stack to the copy's ``[1, M, C, ...]`` block. A
        per-pixel before-reduction transform is told where the slab sits (``stream_region``); a SLAB
        one goes through ``stream_slab``."""
        layer = self._unaugment(dataset, index, index_augmentation, layer)
        attribute = Attribute(self.attributes[index][index_augmentation][0])
        chunks = self._split_model_chunks(layer, number_of_channels_per_model, attribute)
        context = _slab_context(region, spatial, axis)
        results = []
        for chunk in chunks:
            scope = Attribute(attribute)  # the chunk's own: what a stage leaves reaches the next one
            for transform in self.before_reduction_transforms:
                if transform.patch_locality(Attribute(scope)).kind is LocalityKind.SLAB:
                    chunk = transform.stream_slab(self.names[index], chunk, region, spatial, scope)
                else:
                    chunk = transform.stream_region(self.names[index], chunk, context, scope)
            results.append(chunk)
        # Chunks no transform touched stack as a view of the slab: torch.stack would copy it once per slab of the case.
        if len(results) == 1:
            return results[0].unsqueeze(0).unsqueeze(0)
        if not self.before_reduction_transforms and len({chunk.shape[0] for chunk in chunks}) == 1:
            return layer.unflatten(0, (len(chunks), -1)).unsqueeze(0)
        return torch.stack(results, dim=0).unsqueeze(0)

    def _finalize_slab(
        self,
        index: int,
        copies: dict[int, torch.Tensor],
        number_of_channels_per_model: list[int] | None,
        plan: _StreamPlan,
        dataset: DatasetIter,
        region: slice,
    ) -> tuple[torch.Tensor, Attribute, bool]:
        """The finalize chain of ``_get_output``/``get_output``, on one slab of every copy, up to
        the plan's prefix boundary, and whether the reduction left a stack.

        Each step is the whole-volume computation restricted to the slab (same ops, same order, same
        reduction call). Each slab gets its own copy of the case attribute.
        """
        spatial = [int(extent) for extent in self.output_layer_accumulator[index][0].shape]
        blocks = [
            self._prepare_copy_slab(
                index, index_augmentation, layer, number_of_channels_per_model, dataset, region, spatial, plan.axis
            )
            for index_augmentation, layer in copies.items()
        ]
        result, stacked = self._reduce_copies(blocks)
        attribute = Attribute(self.attributes[index][0][0])
        self._split_model_chunks(next(iter(copies.values())), number_of_channels_per_model, attribute)
        context = _slab_context(region, spatial, plan.axis)
        for position, stage in enumerate(plan.stages[: plan.boundary]):
            with _stacked(attribute, stacked and position == 0):
                if position in plan.slab_stages:
                    result = stage.transform.stream_slab(self.names[index], result, region, spatial, attribute)
                else:
                    # Told where the slab sits, so a stage reading a companion volume (Mask) reads its slab region.
                    result = stage.stream_region(self.names[index], result, context, attribute)
        return result, attribute, stacked

    def _case_state(self) -> tuple[dict[int, Any], ...]:
        """What is kept of each case until its last write, its name and its open sink apart."""
        return (
            self._stream_plans,
            self._region_states,
            self._stream_buffers,
            self._post_prefix_attributes,
            self._aligners,
            self.output_layer_accumulator,
            self.attributes,
            self._accum_device,
            self._reduce_device,
        )

    def reset(self) -> None:
        """Drop every in-flight accumulation (the OOM-restart path re-runs the rank's cases from scratch)."""
        # A forward that ran out of memory beside this output's blend or reduction on the device (a whole case's
        # accumulator, one window per class) fits once they move to the host.
        held = (*self._accum_device.values(), *self._reduce_device.values())
        self._host_would_help = self._host_would_help or any(device.type == "cuda" for device in held)
        # Abort each open sink so the backend removes the partial entry; the restart rewrites it.
        error = PredictorError("prediction restart: the partial streamed output is discarded")
        for sink in self._stream_sinks.values():
            try:
                sink.abort(error)
            except Exception:  # nosec B110 - one sink failing to abort must not leak the others
                pass
        self._stream_sinks.clear()
        self.names.clear()
        for state in self._case_state():
            state.clear()
        self._pin_buffer = None
        for revision in (self.revisions or {}).values():  # the restart writes them again
            revision.writes = revision.support = None

    def _abort_slab_stages(self, index: int) -> None:
        """Let go of what the case's slab-writing stages opened."""
        plan = self._stream_plans.get(index)
        if plan is not None:
            for position in plan.slab_stages:
                with suppress(Exception):
                    plan.stages[position].transform.stream_abort(self.names[index])

    def discard(self, index: int) -> None:
        """Drop a case set aside before its last patch: its accumulation, and the streamed entry it
        began, which the backend removes, so no partial output is left for a rerun to skip."""
        if index not in self.output_layer_accumulator:
            return
        self._abort_slab_stages(index)
        self._close_stream(index, PredictorError(f"case '{self.names[index]}' set aside"))
        self.names.pop(index, None)

    def _close_stream(self, index: int, error: BaseException | None = None) -> None:
        """Finalize the case's sink, or abort it with ``error``, and drop its bookkeeping (``is_done``
        then reports nothing left)."""

        def operation() -> None:
            sink = self._stream_sinks.pop(index, None)
            if sink is not None and error is None:
                sink.close()
            elif sink is not None:
                sink.abort(error)

        self._submit_write(operation)
        for state in self._case_state():
            state.pop(index, None)

    def setup(self, datasets: list[Dataset], groups: dict[str, list[str]]):
        self.set_datasets(datasets)
        if self.group_src not in groups.keys():
            raise PredictorError(f"Source group '{self.group_src}' not found. Available groups: {list(groups.keys())}.")

        if self.group_dest not in groups[self.group_src]:
            raise PredictorError(
                f"Destination group '{self.group_dest}' not found. Available groups: {groups[self.group_src]}."
            )

    def _split_model_chunks(
        self, layer: torch.Tensor, number_of_channels_per_model: list[int] | None, attribute: Attribute
    ) -> list[torch.Tensor]:
        """Split an ensemble layer into per-model chunk views and tag the attribute with the layout; a
        layer whose channels do not match the ensemble layout stays whole."""
        sizes = number_of_channels_per_model
        if self._models_apart > 1:  # what an app's per-model Fold left of each; the models' classes stay theirs
            sizes = [layer.shape[0] // self._models_apart] * self._models_apart
        if sizes and layer.shape[0] == sum(sizes):
            attribute["number_of_channels_per_model_0"] = torch.tensor(number_of_channels_per_model or sizes)
            return list(torch.split(layer, sizes, dim=0))
        return [layer]

    def _reduce_copies(self, copies: list[torch.Tensor]) -> tuple[torch.Tensor, bool]:
        """The cross-copy reduction of the copies' ``[1, M, ...]`` blocks, identical for a slab and a whole volume, and
        whether it leaves a stack: a ``Concat``'s, or the M models a fold keeps.

        Mixed devices (a mid-case OOM fallback) reconcile on the host. Reduce, then drop the singleton
        stack axis; a fold also drops the singleton model axis, Concat keeps ``[M, C, ...]``."""
        if len({copy.device for copy in copies}) > 1:
            copies = [copy.cpu() if copy.device.type != "cpu" else copy for copy in copies]
        result = self.reduction(copies).squeeze(0)
        stacked = isinstance(self.reduction, Concat) or copies[0].shape[1] > 1
        return (result if stacked else result.squeeze(0)), stacked

    def _get_output(
        self, index: int, index_augmentation: int, number_of_channels_per_model: list[int], dataset: DatasetIter
    ) -> torch.Tensor:
        layer = self.output_layer_accumulator[index][index_augmentation].assemble()  # if concat then [N*C] else [C]
        layer = self._unaugment(dataset, index, index_augmentation, layer)
        base_attr = self.attributes[index][index_augmentation][0]
        chunks = self._split_model_chunks(layer, number_of_channels_per_model, base_attr)

        # The per-model channel reduction materializes a working volume on top of the resident
        # accumulator. Decided once per case whether it fits free VRAM; per augmentation would let the
        # device flip mid-case and hand the reduction a mixed-device list.
        if index not in self._reduce_device:
            self._reduce_device[index] = (
                self._reduction_device(chunks[0], self.names[index], len(chunks)) if chunks else torch.device("cpu")
            )
        reduce_device = self._reduce_device[index]
        results = []
        for layer in chunks:
            scope = Attribute(base_attr)  # the chunk's own, as on a slab
            layer = layer.to(reduce_device)
            for transform in self.before_reduction_transforms:
                layer = transform(self.names[index], layer, scope)
            # The chunk stays on its current device; ``get_output`` runs the finalize where the volume is.
            results.append(layer)

        # Mean, Median -> [1, C, ...] | Concat -> [M, C, ...]. A lone chunk stacks as a view; no
        # reduction writes into what it is handed.
        if len(results) == 1:
            return results[0].unsqueeze(0)
        return torch.stack(results, dim=0)

    def _reduction_device(self, chunk: torch.Tensor, name: str, nb_chunks: int = 1) -> torch.device:
        """Device for the channel-reduction transforms of case ``name``: this dataset's CUDA device when every chunk
        (plus working headroom, what each transform declares for the case) fits free VRAM, else CPU (the
        memory-safe fallback)."""
        device = self._torch_device()
        if device.type != "cuda" or self._host_only:
            return torch.device("cpu")
        # Every copy parks its transformed chunks here until the cross-copy fold, which then holds its
        # own working buffers and output (a Concat's is every copy again), and the after-reduction
        # transforms work on that output: budget the whole case, plus one copy's working temp.
        copies = max(1, self.nb_data_augmentation)
        held = [transform.case_working_multiple(name) for transform in self.after_reduction_transforms]  # for the case
        if self._copy_fold() is not None:
            # The copies are folded as they come: one in flight, the running total, and what the
            # after-reduction transforms that follow the fold work with on it.
            parked, fold = 1, 1.0 + max(held[1:], default=0.0)
        else:
            folded = self.reduction.output_channels(1, copies)
            parked, fold = copies, self.reduction.working_multiple_for(copies) + folded * (1 + max(held, default=0.0))
        needed = chunk.numel() * chunk.element_size() * max(1, nb_chunks) * (parked + 1 + fold)
        try:
            free = _free_vram(device, needed)
        except Exception:  # nosec B110 - any CUDA query failure just keeps the reduction on CPU
            return torch.device("cpu")
        return device if needed < free else torch.device("cpu")

    # The memory queries run before a forward's allocations land: keep ~10 % of free VRAM in reserve
    # for fragmentation and a concurrent process.
    _ACCUMULATE_MARGIN = 0.9

    def finish_on_host(self) -> bool:
        """The out-of-memory restart's step for what the device gates do not price (a ``Resample`` inverse bringing
        every channel back to the case's own grid, a weighted patch beside a resident accumulator): when the error
        rose from this output's own stages on the device, or while they held memory on it, every case blends,
        reduces and finishes on the host from now on. True when this changes where the cases finish; an error in a
        forward beside nothing of this output's on the device changes nothing here."""
        # ponytail: the gates could price the inverses at the case's own grid and keep a case that fits on the GPU.
        changed = self._host_would_help and not self._host_only
        self._host_would_help = False
        self._host_only = self._host_only or changed
        return changed

    def _accumulation_bytes(self, layer: torch.Tensor, accumulator: Accumulator) -> float:
        """What blending a case's patches takes on their device, a forward aside."""
        voxels = int(np.prod(accumulator.footprint_shape))
        # result [C, volume] + weight_sum [volume] at the patch dtype, for EVERY augmentation: all of
        # a case's accumulators are resident simultaneously.
        needed = (layer.shape[0] + 1) * voxels * layer.element_size() * max(1, self.nb_data_augmentation)
        # The channel reduction's working volume is budgeted separately by ``_reduction_device``.
        if not isinstance(accumulator, StreamingAccumulator):
            return needed
        # Beside the window: the weighted patch, the slab in hand, three of its size while the finalize chain turns
        # it, and up to ``_AsyncWriter._CAPACITY`` emitted ones awaiting their copy. Two windows bound the slabs of a
        # window of few rows.
        needed += layer.numel() * layer.element_size()
        rows = accumulator.footprint_shape[accumulator.sweep_axis]
        windows = min(2.0, (4 + _AsyncWriter._CAPACITY) * accumulator.slab_rows(layer.shape[0]) / rows)
        if self.nb_data_augmentation > 1:
            # Slab-aligned TTA holds pending slabs per copy and reduces through a float32
            # accumulate: one window per copy plus one more for the reduction's transients.
            windows = self.nb_data_augmentation + 4
        return needed + windows * layer.shape[0] * voxels * layer.element_size()

    def _accumulate_device(self, layer: torch.Tensor, accumulator: Accumulator) -> torch.device:
        """Device on which to blend a case's patches: the GPU when the accumulator fits alongside the
        memory a forward needs, decided once per case at the first patch; else the CPU."""
        device = self._torch_device()
        if device.type != "cuda" or layer.device.type != "cuda" or self._host_only:
            return torch.device("cpu")
        try:
            # A forward's transient footprint above the resident set, from the batch that just ran;
            # ``max_memory_allocated`` is a high-water mark, so the gate errs toward the CPU.
            transient = torch.cuda.max_memory_allocated(device) - torch.cuda.memory_allocated(device)
            needed = self._accumulation_bytes(layer, accumulator) + transient
            free = _free_vram(device, needed / self._ACCUMULATE_MARGIN)
        except Exception:  # nosec B110 - any CUDA query failure keeps the blend on CPU
            return torch.device("cpu")
        return device if needed < free * self._ACCUMULATE_MARGIN else torch.device("cpu")

    def _copy_fold(self) -> InferenceStack | None:
        """The first after-reduction transform when it folds a Concat's copies one at a time (``fold_copies``)."""
        first = self.after_reduction_transforms[0] if self.after_reduction_transforms else None
        if isinstance(self.reduction, Concat) and isinstance(first, InferenceStack) and first.folds_copies:
            return first
        return None

    @_records_oom
    def get_output(
        self, index: int, number_of_channels_per_model: list[int], dataset: DatasetIter
    ) -> torch.Tensor | None:
        """The case's written image, or ``None`` where it was written by parts: a session's boxes, a way back's blocks."""
        accumulators = self.output_layer_accumulator[index]
        rank = len(accumulators[0].shape)

        def copies() -> Iterator[torch.Tensor]:
            for index_augmentation in list(accumulators):
                yield self._get_output(index, index_augmentation, number_of_channels_per_model, dataset)
                del accumulators[index_augmentation]  # the copy is out: its accumulator is spent

        # The finalize runs where the volume was blended; only the final result returns to the host.
        after_reduction = self.after_reduction_transforms
        fold = self._copy_fold()
        if fold is not None:
            result = fold.fold_copies(self.names[index], copies(), len(accumulators), self.attributes[index][0][0])
            after_reduction, stacked = after_reduction[1:], False
        else:
            result, stacked = self._reduce_copies([copy.unsqueeze(0) for copy in copies()])
        self.output_layer_accumulator.pop(index)
        self._accum_device.pop(index, None)
        self._reduce_device.pop(index, None)
        # combine = aggregation across models (M), reduce = aggregation across TTA copies (T):
        #   Mean/Median at both levels : [M, C, ...] -> [C, ...], then [T, C, ...] -> [C, ...]
        #   combine Concat, reduce Mean : [T, M, C, ...] -> [M, C, ...]
        #   reduce Concat               : [T, C, ...] stays [T, C, ...]
        #   Concat at both levels       : [M * T, C, ...]
        # With a Concat at either level, the first ``after_reduction_transforms`` entry must be
        # ``InferenceStack`` or ``Sum`` so a ``[C, ...]`` follows.
        for position, transform in enumerate(after_reduction):
            with _stacked(self.attributes[index][0][0], stacked and position == 0):
                result = transform(self.names[index], result, self.attributes[index][0][0])

        spatial = [int(extent) for extent in result.shape[result.dim() - rank :]]  # the accumulator's grid
        if self.revisions is not None and self._finalize_region(index, result, dataset, spatial):
            return None
        if self._stream_way_back(index, result, dataset, spatial):
            return None
        for transform in self._inverses(dataset, patch=False):
            result = transform.inverse(self.names[index], result, self.attributes[index][0][0])

        for transform in self.final_transforms:
            result = transform(self.names[index], result, self.attributes[index][0][0])

        return result.cpu() if result.device.type != "cpu" else result


class OutputLayerDataset(OutputDataset):
    """Writes a model output as it comes out, on its own grid: an intermediate layer at another resolution than
    the input (features, a bottleneck) included. It is tied to no input group: no input transform is inverted.
    The output keeps the case's origin, its first pixel on the input's first as a strided convolution places it,
    with the spacing scaled to the layer's size. Overlapping patches are blended by ``patch_combine``, rescaled
    to the layer's grid. The layer is assembled whole, within the memory budget."""

    def __init__(
        self,
        dataset_filename: str = "default|./Dataset:mha",
        group: str = "default",
        before_reduction_transforms: dict[str, TransformLoader] | None = None,
        after_reduction_transforms: dict[str, TransformLoader] | None = None,
        final_transforms: dict[str, TransformLoader] | None = None,
        patch_combine: str | None = None,
        reduction: str = "Mean",
        attributes: list[str] | None = None,
        state: bool = False,
        exact_format: bool = False,
    ) -> None:
        super().__init__(
            dataset_filename=dataset_filename,
            group=group,
            before_reduction_transforms=before_reduction_transforms,
            after_reduction_transforms=after_reduction_transforms,
            final_transforms=final_transforms,
            patch_combine=patch_combine,
            reduction=reduction,
            attributes=attributes,
            state=state,
            exact_format=exact_format,
        )
        self._streaming_enabled = False

    def setup(self, datasets: list[Dataset], groups: dict[str, list[str]]):
        # The case's name and geometry come from the first input group; nothing else is read from it.
        self.group_src = next(iter(groups))
        self.group_dest = groups[self.group_src][0]
        super().setup(datasets, groups)

    def _inverses(self, dataset: DatasetIter, patch: bool) -> list[TransformInverse]:
        return []

    def _ensure_case_state(
        self,
        index_dataset: int,
        index_augmentation: int,
        layer: torch.Tensor,
        dataset: DatasetIter,
        attribute: Attribute | None,
        number_of_channels_per_model: list[int] | None,
    ) -> None:
        if index_augmentation in self.output_layer_accumulator.get(index_dataset, {}):
            return
        input_dataset = dataset.get_dataset_from_index(self.group_dest, index_dataset)
        slots = input_dataset.patch.get_patch_slices(index_augmentation)
        extent = [s.stop - s.start for s in slots[0]]
        ratio = [Fraction(int(size), int(source)) for size, source in zip(layer.shape[1:], extent, strict=True)]
        try:
            scaled = [tuple(_scaled(s, r) for s, r in zip(slot, ratio, strict=True)) for slot in slots]
        except ValueError as error:
            raise PredictorError(
                f"Output '{self.group}' of case '{input_dataset.name}' is {list(layer.shape[1:])} for a patch of"
                f" {extent}: {error}.",
                "A layer at another resolution needs patches whose positions scale to whole pixels: use one"
                " patch per case (patch_size of 0), or patch sizes and overlaps divisible by the scale.",
            ) from None
        header = Attribute(attribute) if attribute is not None else Attribute(input_dataset.cache_attributes[0])
        _scale_geometry(header, ratio)
        self._declare_attributes(header)
        if index_dataset not in self.output_layer_accumulator:
            # Every copy's accumulator is held until the case is written: its result and weight, per copy.
            voxels = int(np.prod([max(slot[axis].stop for slot in scaled) for axis in range(len(scaled[0]))]))
            held = (layer.shape[0] + 1) * voxels * layer.element_size() * max(1, self.nb_data_augmentation)
            if held > self._budget_bytes():
                raise PredictorError(
                    f"Output '{self.group}' of case '{input_dataset.name}' needs {format_bytes(held)} to assemble,"
                    f" over the memory budget of {format_bytes(self._budget_bytes())}.",
                    "A layer is assembled whole: write a coarser layer or fewer channels, or raise memory_budget.",
                )
        self.output_layer_accumulator.setdefault(index_dataset, {})
        self.attributes.setdefault(index_dataset, {})[index_augmentation] = {0: header}
        self.names[index_dataset] = input_dataset.name
        self._stream_plans[index_dataset] = None
        window = self.patch_combine
        # A Fold has no window to bring onto the layer's grid.
        if window is not None and not isinstance(window, Fold) and any(r != 1 for r in ratio):
            window = copy.deepcopy(window)
            window.set_patch_config(
                [int(len(axis) * r) if len(axis) > 1 else 1 for axis, r in zip(window.windows_1d, ratio, strict=True)],
                [int(overlap * r) for overlap, r in zip(window.overlaps, ratio, strict=True)],
            )
        self.output_layer_accumulator[index_dataset][index_augmentation] = Accumulator(
            scaled,
            [int(size) for size in layer.shape[1:]],
            window,
            batch=False,
            sweep_axis=input_dataset.patch.get_sweep_axis(index_augmentation),
            placement=input_dataset.patch.placement,
        )


def _scaled(window: slice, ratio: Fraction) -> slice:
    """``window`` of the input grid on a grid ``ratio`` times as large; refused unless it lands on whole pixels."""
    start, stop = window.start * ratio, window.stop * ratio
    if start.denominator != 1 or stop.denominator != 1:
        raise ValueError(f"the patch at {window.start}:{window.stop} lands at {float(start)}:{float(stop)}")
    return slice(int(start), int(stop))


def _scale_geometry(header: Attribute, ratio: list[Fraction]) -> None:
    """Rescale the case's spacing by ``ratio`` (array order); the origin stays, the layer's first pixel on the
    input's first."""
    if "Spacing" not in header:
        return
    spacing = header.get_np_array("Spacing")
    if len(spacing) == len(ratio) and any(r != 1 for r in ratio):
        header["Spacing"] = spacing / np.array([float(r) for r in reversed(ratio)])


@config("OutputDataset")
class OutputDatasetLoader:
    """Builds one output's sink from ``Predictor.outputs_dataset.<layer>``: ``name_class`` is the
    sink's classpath, a bare name resolving in ``konfai.predictor``."""

    def __init__(self, name_class: str = "OutputDataset") -> None:
        self.name_class = name_class

    def get_output_dataset(self, layer_name: str) -> OutputDataset:
        module, name = get_module(self.name_class, "konfai.predictor")
        return apply_config(f"Predictor.outputs_dataset.{layer_name}")(module_attribute(module, name))()
