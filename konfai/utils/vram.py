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

"""VRAM-driven patch sizing: measure on the real run, shrink one step on OOM, restart.

A model's VRAM footprint cannot be computed from headers (it is its activations), so it is
MEASURED, and measured for free: the real workflow run is the probe. The contract, shared by
prediction and training, is ``transient(step) + resident(patch) <= free_VRAM x margin``, where each
workflow declares its step (a forward; a forward+backward+optimizer step) and its resident set
(accumulators and the streamed assembly window; parameters, gradients and optimizer state). The
provisional grid starts at the worst case's full extent; when a step runs out of memory, the caller
catches it, asks :func:`next_patch_candidate` for one shrink step (more patches along the free axes, as
many as the last measured transient says, one more when the OOM left no number) re-plans the grid and
restarts. When everything fits (the common case) nothing here runs at all.

A prediction's batch is measured the same way (``batch_size: 0``): its first forward runs one patch,
its second two, and :func:`measured_batch` extrapolates the batch the rest run at.
"""

import contextlib
import gc
import math
import re
from bisect import bisect_left
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, TypeVar

import torch

from konfai.utils.budget import (
    AUTO_MEMORY_SAFETY_FRACTION,
    host_limited,
    host_out_of_memory,
    rank_budget_bytes,
    resolve_memory_budget,
)
from konfai.utils.errors import ConfigError, DatasetManagerError
from konfai.utils.utils import (
    OverlapSpec,
    concretize_patch_size,
    free_axis_rounding,
    resolve_overlap,
    size_free_axes,
)

if TYPE_CHECKING:
    from konfai import RemoteServer

#: Fraction of the free VRAM a step may claim; the reserve absorbs allocator fragmentation and
#: transients the measured run did not exercise (mirrors the accumulation gate's margin).
VRAM_BUDGET_SAFETY_FRACTION = 0.8


_T = TypeVar("_T")


def device_out_of_memory(line: str) -> bool:
    """Whether ``line`` reports a device allocation that failed: a device (CUDA, cuBLAS, cuDNN) and ``out of memory``
    or cuBLAS's and cuDNN's ``ALLOC_FAILED``, as itk-impact's ``IsDeviceOutOfMemory`` reads it."""
    lower = line.lower()
    device = any(name in lower for name in ("cuda", "cublas", "cudnn"))
    return device and ("out of memory" in lower or "alloc_failed" in lower)


@contextlib.contextmanager
def out_of_memory_as_torch(on_cuda: bool) -> Iterator[None]:
    """Re-raise a CUDA out-of-memory reported as a plain ``RuntimeError`` (a TorchScript model, libtorch outside
    PyTorch, a subprocess) as ``torch.cuda.OutOfMemoryError``, the class KonfAI shrinks its work on: on CUDA, a line
    naming both the device and the failed allocation. A host allocation that fails is one too inside
    :func:`~konfai.utils.budget.host_memory_limit`, which turns the host's out-of-memory kill into that error;
    elsewhere it is no reason to shrink."""
    try:
        yield
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, MemoryError) as error:
        if host_limited() is not None and host_out_of_memory(error):
            raise torch.cuda.OutOfMemoryError(f"out of the host's memory budget: {error}") from error
        lines = (line.strip() for line in str(error).splitlines())
        line = next((line for line in lines if device_out_of_memory(line)), None)
        if not on_cuda or line is None:
            raise
        raise torch.cuda.OutOfMemoryError(line) from error


def halve_on_oom(run: Callable[[], _T], narrow: Callable[[], bool], on_cuda: bool) -> _T:
    """``run()``, run again after each ``narrow()`` when it runs out of CUDA memory, until it fits; the error propagates
    once ``narrow`` says the work can go no smaller."""
    while True:
        try:
            with out_of_memory_as_torch(on_cuda):
                return run()
        except torch.cuda.OutOfMemoryError:
            if not narrow():
                raise
        # Out of the handler, the traceback and the tensors its frames held are released.
        gc.collect()
        torch.cuda.empty_cache()


def peak_bytes(run: Callable[[], _T], device: torch.device | str) -> tuple[_T, int]:
    """``run()``'s result, and the bytes it took on the CUDA ``device`` at its peak above what was allocated before."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)
    result = run()
    return result, int(torch.cuda.max_memory_allocated(device) - before)


def usable_vram(free_bytes: float) -> float:
    """The VRAM a step's transient may claim: free memory under the safety margin."""
    return free_bytes * VRAM_BUDGET_SAFETY_FRACTION


def max_voxels(
    vram_bytes_per_voxel: float | None,
    ram_bytes_per_voxel: float | None,
    gpu: int | None,
    remote_server: "RemoteServer | None" = None,
) -> int | None:
    """The pixels a pass may hold where it runs, at the peak costs per pixel it declares: the tighter of what the
    free VRAM of GPU ``gpu`` holds (the id ``--gpu`` names, read through NVML so no CUDA context is opened) under
    :func:`usable_vram`'s margin, and what this rank's host budget holds. None when no declared cost bounds it: a
    device whose cost is not declared promises nothing.

    With ``remote_server`` the pass runs there: its GPU and its free RAM, under the automatic budget's share."""
    caps = []
    if gpu is not None and vram_bytes_per_voxel:
        from konfai import get_vram

        used, total = get_vram([gpu], remote_server)
        caps.append(usable_vram((total - used) * 2**30) / vram_bytes_per_voxel)
    if ram_bytes_per_voxel:
        if remote_server is not None:
            from konfai import get_ram

            used, total = get_ram(remote_server)
            host = (total - used) * 2**30 * AUTO_MEMORY_SAFETY_FRACTION
        else:
            host = rank_budget_bytes()
        caps.append(host / ram_bytes_per_voxel)
    return max(1, int(min(caps))) if caps else None


#: The share of the usable VRAM a measured batch's forward may claim. The rest stays free for the convolution
#: workspace and the allocator: at the edge of memory a batch runs slower per patch (64 slices against 32:
#: 5 % slower), and past the half the throughput has nothing left to gain.
BATCH_SHARE = 0.5


def resident_room(device: torch.device, taken: int = 0) -> float:
    """What weights kept resident beside the run may take on ``device``: the usable VRAM a measured batch
    does not claim, the ``taken`` bytes they hold there already counted as free. Nothing off CUDA."""
    if device.type != "cuda":
        return 0.0
    free, _ = torch.cuda.mem_get_info(device)
    return usable_vram(free + taken) * (1 - BATCH_SHARE)


def power_of_two_floor(value: int) -> int:
    """The largest power of two not above ``value`` (1 for anything under 2)."""
    return 1 << (max(1, value).bit_length() - 1)


def measured_batch(spent_one: int, spent_two: int, usable: float) -> int:
    """The largest power of two whose forward fits ``BATCH_SHARE`` of ``usable``, from what the forwards of
    one patch and of two claimed: what the second patch added is what each patch costs, the rest of the
    first what any batch costs."""
    per_patch = max(spent_two - spent_one, 1)
    fits = int((usable * BATCH_SHARE - max(spent_one - per_patch, 0)) // per_patch)
    return power_of_two_floor(fits)


def transient_at_oom(device: int | None) -> int | None:
    """The failed step's transient (CUDA peak over resident), ``None`` off CUDA or when unreadable."""
    if device is None:
        return None
    try:
        transient = int(torch.cuda.max_memory_allocated(device) - torch.cuda.memory_allocated(device))
    except Exception:  # nosec B110 - an unreadable measurement falls back to one split per restart
        return None
    return transient if transient > 0 else None


def reset_peak(device: int | None) -> None:
    """Drop the failed attempt's high-water mark, so the rerun measures its own steps: the mark
    only rises, and the full-extent attempt's would overstate every later transient."""
    if device is None:
        return
    try:
        torch.cuda.reset_peak_memory_stats(device)
    except Exception:  # nosec B110 - stale stats only cost precision, never correctness
        pass


def usable_after_oom(device: int | None) -> float:
    """The VRAM the next attempt's step may claim, read once the failed state is freed; ``0.0``
    (which refuses the restart) off CUDA or when unreadable."""
    if device is None:
        return 0.0
    try:
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info(device)
    except Exception:  # nosec B110
        return 0.0
    return usable_vram(free)


def replan_after_oom(replan: Callable[[], None], out_of_memory: BaseException, rank: int) -> None:
    """Run ``replan``, the re-cut an out-of-memory restart asks of the dataset. A dataset that refuses it (groups
    that do not cut together) ends the run on the memory error, the refusal its cause: no restart follows."""
    try:
        replan()
    except DatasetManagerError as refused:
        print(f"[KonfAI] VRAM: rank {rank} cannot re-plan the free patch axes: {refused}")
        raise out_of_memory from refused


#: What a network holds on the processor per byte it needs on the card, rounded up: 20.5 GiB for 9.7, measured on
#: a 3D U-Net that takes the whole image.
_HOST_BYTES_PER_CARD_BYTE = 2.2


def whole_image_out_of_memory(
    out_of_memory: BaseException, device: int, own_size: bool = False
) -> torch.cuda.OutOfMemoryError:
    """The error of a run whose network takes the whole image as one window, once the card is full: nothing is left to
    shrink, so it says what the image needs and what to do, where PyTorch's own line says neither. What PyTorch held
    and what it then asked for is the least the network needs; the processor is offered when the machine's memory
    holds the run. ``own_size``: the network, or a stage before it, brings every image to one size, which no crop
    lowers. Call it before the failed state is freed."""
    held = torch.cuda.memory_reserved(device)
    free = held + torch.cuda.mem_get_info(device)[0]
    asked = re.search(r"Tried to allocate ([\d.]+) ([KMG])iB", str(out_of_memory))
    needed = held + float(asked[1]) * 2.0 ** {"K": 10, "M": 20, "G": 30}[asked[2]] if asked else free
    room = f"{math.floor(free / 2**30 * 10) / 10:.1f} GiB were free"
    if needed > free:
        least = math.ceil(needed / 2**30 * 10) / 10
        why = f"it needs at least {least:.1f} GiB on the card for this image, where {room}"
    else:  # no size in the error, or one the card held in too many pieces
        why = f"this image does not fit on the card, where {room}"
    on_host = resolve_memory_budget(None).total_bytes >= max(needed, free) * _HOST_BYTES_PER_CARD_BYTE
    read = "the image at a size of its own" if own_size else "the whole image at once"
    remedy = "take a card with more memory." if own_size else "crop the image to the region of interest."
    advice = f"Run it on the processor with --cpu 1, or {remedy}" if on_host else remedy.capitalize()
    return torch.cuda.OutOfMemoryError(f"this network reads {read}, and {why}. {advice}")


def balanced_patch(extent: int, count: int, overlap: OverlapSpec) -> int:
    """The shortest patch that covers ``extent`` in ``count`` patches overlapping as ``overlap`` says (20 % when
    ``None``): the axis cut into equal parts, the fewest pixels that count computes."""

    def covers(size: int) -> bool:
        try:
            voxels = resolve_overlap(overlap, [size], [extent])[0]
        except ConfigError:  # an overlap as long as the patch
            return False
        return size + (count - 1) * (size - voxels) >= extent

    return bisect_left(range(extent + 1), True, key=covers)


def _split(extent: int, size: int, overlap: OverlapSpec, multiple: int, least: int) -> int | None:
    """The patch an axis takes with one more patch along it: the balanced patch of the next count that is shorter
    than ``size``, no shorter than ``least``, rounded up to the model's ``multiple``; ``None`` at the floor."""
    if size <= max(least, multiple):
        return None
    for count in range(max(2, extent // size + 1), extent + 1):
        shorter = -(-max(least, balanced_patch(extent, count, overlap)) // multiple) * multiple
        if shorter < size:
            return shorter
    return None


def next_patch_candidate(
    candidate: list[int],
    patch_size: list[int] | None,
    shape: list[int] | tuple[int, ...],
    measured_bytes: int | None,
    usable_bytes: float,
    snap: list[int] | None = None,
    overlap: OverlapSpec = None,
    min_size: list[int] | None = None,
) -> list[int] | None:
    """One shrink step toward a patch whose step fits ``usable_bytes``; ``None`` = nothing smaller.

    ``candidate`` is the size that just failed; ``patch_size`` is the user's per-axis convention
    (``0`` = free, ``N`` = pinned, ``None`` or empty = all free): only free axes move, and they move by patch
    COUNT. The free axis whose patch is the longest takes one more patch, and each patch of an axis is the
    shortest that covers it in that count with its ``overlap``: the fewest patches, the axis cut into
    equal parts (two patches of 295 pixels cover 531 overlapping by 59, where two of 392 overlap by 253).
    With a measured transient the axes split until the patch's pixels fit ``usable / measured`` of the
    failed one (activations are ~linear in pixels: one restart); without one, or when the measurement
    claims the candidate already fits, one split per restart. Sizes round up to the model's valid
    multiples (``snap``) and stop at the patch's ``min_size``. ``None`` means no smaller candidate exists
    (every free axis at its floor, or ``usable_bytes`` leaves the step no memory at all): the caller owns
    the error message.
    """
    free = [d for d, p in enumerate(patch_size) if p == 0] if patch_size else list(range(len(candidate)))
    if not free or usable_bytes <= 0:
        return None
    fits = None
    if measured_bytes is not None and measured_bytes > usable_bytes:
        fits = math.prod(candidate) * usable_bytes / measured_bytes
    sizes = list(candidate)
    while True:
        splits = {}
        for axis in free:
            axis_overlap = overlap[axis] if isinstance(overlap, list) else overlap
            multiple = free_axis_rounding(snap, axis, len(candidate))
            least = min_size[axis] if min_size else 0
            shorter = _split(int(shape[axis]), sizes[axis], axis_overlap, multiple, least)
            if shorter is not None:
                splits[axis] = shorter
        if not splits:
            break
        longest = max(splits, key=lambda axis: sizes[axis])
        sizes[longest] = splits[longest]
        if fits is None or math.prod(sizes) <= fits:
            break
    return sizes if sizes != list(candidate) else None


class VramAutoPatchMixin:
    """The auto-patch state and shrink policy the training and prediction workflows share.

    The state lives on the workflow object itself: the free-axis template captured from the user's
    patch (a per-axis ``0`` marks a FREE axis and opts into the OOM restart loop), the current
    candidate, and the model's per-axis input multiple. Each workflow keeps only its own injection
    points around this: the trainer its multi-rank shrink rendezvous, the predictor its
    accumulation reserve and output reset.
    """

    #: The workflow's dataset (set by the subclass __init__): the grids re-cut on a re-plan.
    dataset: Any

    def _capture_vram_patch_template(self, patch: Any) -> None:
        """Capture the user's free-axis convention before any re-plan materializes sizes over it."""
        self._vram_patch_template: list[int] | None = (
            [int(size) for size in patch.patch_size]
            if patch is not None
            and patch.patch_size is not None
            and (not patch.patch_size or any(size == 0 for size in patch.patch_size))
            else None
        )
        self._vram_patch_overlap: OverlapSpec = patch.overlap if patch is not None else None
        self._vram_patch_candidate: list[int] | None = None
        #: Per-axis input multiple the model needs (its downsampling factor); a free axis snaps to
        #: it. The subclass sets it once the model graph is final.
        self._downsampling_factor: list[int] | None = None

    def _presize_free_axes(self) -> bool:
        """Round the free patch axes up to the model's valid input multiple before the first step,
        so the network's encoder/decoder skips align instead of crashing on a non-divisible extent.
        Every rank rounds the same worst case to the same size, so no rendezvous is needed here
        (unlike the OOM shrink). True when the grids were re-cut: the caller re-fetches its loaders.
        """
        if self._vram_patch_template is None:
            # No free axis to size; also keeps non-image groups (fiducials, transforms) out of worst_case_shape.
            return False
        sized = size_free_axes(self._vram_patch_template, self.dataset.worst_case_shape(), self._downsampling_factor)
        if sized is None:
            return False
        self._adopt_patch_candidate(sized)
        return True

    def _adopt_patch_candidate(self, candidate: list[int]) -> None:
        """Record ``candidate`` and re-cut every prepared grid to it."""
        self._vram_patch_candidate = candidate
        self.dataset.replan_patch(candidate)

    def _shrunken_patch(self, measured: int | None, usable: float) -> list[int] | None:
        """One shrink step for the free patch axes after a CUDA OOM (``None`` = not auto, or floor).

        The first OOM starts from the worst prepared case at full extent (the size the failed grid
        effectively ran); later ones shrink the current candidate further.
        """
        if self._vram_patch_template is None:
            return None
        worst = self.dataset.worst_case_shape()
        if worst is None:
            return None
        candidate = self._vram_patch_candidate or concretize_patch_size(
            self._vram_patch_template, worst, self._downsampling_factor
        )
        return next_patch_candidate(
            candidate,
            self._vram_patch_template,
            worst,
            measured,
            usable,
            self._downsampling_factor,
            self._vram_patch_overlap,
            self.dataset.patch.min_size,
        )
