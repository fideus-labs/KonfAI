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


"""Reassembly of a case from its patches: whole, or slab by slab as they complete."""

import math
from collections.abc import Callable, Iterator
from functools import reduce
from itertools import pairwise
from typing import cast

import torch

from konfai.data.patching.blend import Fold, GaussianFloat16, PathCombine, outer_product
from konfai.utils.errors import PatchError
from konfai.utils.utils import Placement

# Values a released slab holds: 128 MiB in half precision. A quarter of it made the finalize chain, run once a slab,
# four times as long on 122 channels.
SLAB_VALUES = 1 << 26


class Accumulator:
    """Accumulate patch predictions and reassemble them into a full tensor."""

    def __init__(
        self,
        patch_slices: list[tuple[slice, ...]],
        patch_size: list[int],
        patch_combine: PathCombine | None = None,
        batch: bool = True,
        sweep_axis: int = 0,
        placement: Placement = "pad",
        cuts: list[list[int]] | None = None,
    ) -> None:
        #: The grid's ``Patch.placement``: where a padded patch holds its in-volume pixels (``_inside``), and whether
        #: a floored blend weight applies (``end``).
        self.placement = placement
        #: Per axis, where each cut of the grid the patches were scaled from starts, repeated where two cuts round to
        #: one start (a coarse layer of a tiled network): the blend's totals count each cut. The patches' starts when
        #: None.
        self._cuts = cuts
        # Which spatial axis the window slides along: the patch grid is emitted with this axis outermost.
        self.sweep_axis = sweep_axis
        self.patch_slices: list[tuple[slice, ...]] = []
        self.shape = max([[v.stop for v in patch] for patch in patch_slices])

        if patch_size is not None and not all(p == 0 for p in patch_size):
            # A free axis (0) spans the full extent: concretize it, or ``s.start + 0`` is a zero-width slice.
            concrete = [size if size > 0 else self.shape[dim] for dim, size in enumerate(patch_size)]
            for patch in patch_slices:
                slices = [slice(s.start, s.start + concrete[dim]) for dim, s in enumerate(patch)]
                self.patch_slices.append(tuple(slices))
        else:
            self.patch_slices = patch_slices
        self.patch_size = patch_size
        self.patch_combine = patch_combine
        self.batch = batch
        self._n = 2 if batch else 1
        self._count = len(patch_slices)
        self._filled = 0
        self._done = [False] * self._count
        # Patches are blended into this running buffer as they arrive (add_layer), never kept.
        self._result: torch.Tensor | None = None
        #: Where the running buffers are allocated, the first patch's device when None. A patch on another device is
        #: copied into them as it is written, and moved there first when the blend weighs it.
        self.device: torch.device | None = None
        self._weighted: torch.Tensor | None = None
        #: Under a ``float16_sums`` blend: ``_result`` is the float16 sum, this the float16 sum of the windows.
        self._float16_sums = getattr(patch_combine, "float16_sums", False)
        self._window_sums: torch.Tensor | None = None
        #: A ``Fold``: ``_result`` holds what its ``fold`` returned, and ``leave`` of it is handed back.
        self._fold = patch_combine if isinstance(patch_combine, Fold) else None
        if self._fold is not None and batch:
            raise PatchError("A Fold patch_combine folds one case, [S, ...]: the accumulator is given batch=False.")
        # Blend-weight geometry, fixed for the accumulator's life (it survives _reset), per axis.
        self._geometry: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._grid: list[dict[int, int]] | None = None
        self._shares: dict[tuple[int, int, int, torch.dtype, torch.device], torch.Tensor | None] = {}
        self._kept: dict[tuple[int, int], slice] = {}
        # The rows the last floored patch covers, a patch's floored weight, and the grid's sum over those rows.
        self._floored: tuple[slice, torch.Tensor, torch.Tensor] | None = None

    def add_layer(self, index: int, layer: torch.Tensor) -> list[tuple[slice, torch.Tensor]]:
        """Blend one patch in; returns the slabs this completes (none for the whole-volume base).
        Re-adding an index is a no-op."""
        if self._done[index]:
            return []
        if self._result is None:
            # Allocated to the ACTUAL volume extent (self.shape): each patch is cropped to its in-volume
            # part at blend time.
            self._allocate(layer, list(self.shape))
        self._blend(layer, self.patch_slices[index])
        self._done[index] = True
        self._filled += 1
        return []

    def _allocate(self, layer: torch.Tensor, spatial: list[int]) -> None:
        """The running buffers over ``spatial``."""
        dtype = torch.float16 if self._float16_sums else layer.dtype
        device = self.device or layer.device
        self._result = torch.zeros(list(layer.shape[: self._n]) + spatial, dtype=dtype, device=device)
        if self._float16_sums:
            if not layer.dtype.is_floating_point:
                raise PatchError(
                    f"'{type(self.patch_combine).__name__}' blends floating-point outputs, and this one is {layer.dtype}.",
                    "Blend the logits the labels are taken from, or use 'patch_combine: Trim'.",
                )
            self._window_sums = torch.zeros(spatial, dtype=torch.float16, device=device)

    def _blend(self, layer: torch.Tensor, patch_slice: tuple[slice, ...], row_offset: int = 0) -> None:
        """Blend one patch at its in-volume destination, ``row_offset`` rows down on the first spatial
        axis (the streaming window origin: 0 for the whole-volume base)."""
        n = self._n
        data = layer
        for dim, s in enumerate(patch_slice):
            # The axis a patch of one row left out; a layer that holds every axis keeps its own.
            if s.stop - s.start == 1 and data.dim() < n + len(patch_slice):
                data = data.unsqueeze(dim=dim + n)
        extents = list(data.shape[n:])
        # Clamp each spatial destination to the volume and crop the patch to it, BEFORE weighting.
        dest = [slice(s.start, min(s.stop, self.shape[dim])) for dim, s in enumerate(patch_slice)]
        crop = [self._inside(data.shape[n + dim], d.stop - d.start) for dim, d in enumerate(dest)]
        data = data[tuple([slice(None)] * n + crop)]
        sweep = self.sweep_axis
        dest[sweep] = slice(dest[sweep].start - row_offset, dest[sweep].stop - row_offset)
        slices_dest = tuple([slice(cast(torch.Tensor, self._result).shape[i]) for i in range(n)] + dest)
        result = cast(torch.Tensor, self._result)
        if self.patch_combine is not None and not self.patch_combine.selects:
            data = data.to(result.device)
        lead = slices_dest[:n]
        if self.patch_combine is None:
            result[slices_dest] = data
        elif self._float16_sums:
            # The patch times the window in the output's dtype, added to the float16 sum.
            window = cast(GaussianFloat16, self.patch_combine).weights(extents).to(data.device)[tuple(crop)]
            result[slices_dest] += data * window
            cast(torch.Tensor, self._window_sums)[tuple(dest)] += window
        elif self._fold is not None:
            result[slices_dest] = self._fold.fold(result[slices_dest], data)
        elif self.patch_combine.selects:
            # The kept regions partition the volume: the box this patch owns is written, not summed.
            # Cut to the patch's in-volume part like the data above: the kept run of the last patch
            # of an axis may end in its padding.
            box = [
                slice(min(b.start, d.stop - d.start), min(b.stop, d.stop - d.start))
                for d, b in zip(dest, self._kept_box(patch_slice), strict=True)
            ]
            kept = [slice(d.start + b.start, d.start + b.stop) for d, b in zip(dest, box, strict=True)]
            result[(*lead, *kept)] = data[(*lead, *box)]
        else:
            result[slices_dest] += self._weighted_patch(data, patch_slice)

    def _inside(self, length: int, extent: int) -> slice:
        """Where the ``extent`` in-volume pixels of a patch of ``length`` sit in it (``Patch.get_read_plan``): first
        under ``pad``, else in its middle, the floor of the padding before them."""
        start = 0 if self.placement == "pad" else max(length - extent, 0) // 2
        return slice(start, start + extent)

    def _kept_box(self, patch_slice: tuple[slice, ...]) -> tuple[slice, ...]:
        """The sub-box a selection keeps of this patch: the run of ones in its window, per axis, read
        from the host-side windows and cached per grid position."""
        return tuple(self._kept_span(dim, s.start) for dim, s in enumerate(patch_slice))

    def _kept_span(self, dim: int, start: int) -> slice:
        """The run of the patch at ``start`` that holds pixels nearer its center than any neighbor's: it reaches
        halfway between the two centers, so the runs tile the axis however unevenly the patches sit (the last one
        ends on the volume's end, nearer its neighbor than the stride). On an even grid it is ``Trim``'s band."""
        key = (dim, start)
        if key not in self._kept:
            starts, position = list(self._positions()[dim]), self._position(dim, start)
            length = self.patch_slices[0][dim].stop - self.patch_slices[0][dim].start
            low = (starts[position - 1] + start + length) // 2 - start if position > 0 else 0
            high = (start + starts[position + 1] + length) // 2 - start if position < len(starts) - 1 else length
            self._kept[key] = slice(low, high)
        return self._kept[key]

    def _weight_geometry(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Per axis: the blend window, the same for every patch, and its sum over the patch grid.

        The outer product of those sums is the total weight covering each pixel
        (``sum_p prod_d w_d == prod_d sum_k w_d``), so the total is one vector per axis. The patch
        extent comes from the slices, not from the window: a free axis carries a single broadcast
        entry that must cover the whole extent.
        """
        if self._geometry is None:
            combine = cast(PathCombine, self.patch_combine)
            windows, totals = [], []
            for dim, extent in enumerate(self.shape):
                length = self.patch_slices[0][dim].stop - self.patch_slices[0][dim].start
                window = combine.windows_1d[dim]
                window = window.expand(length) if window.numel() == 1 else window
                total = torch.zeros(extent)
                for start in self._cuts[dim] if self._cuts is not None else self._positions()[dim]:
                    stop = min(start + length, extent)
                    total[start:stop] += window[self._inside(length, stop - start)]
                windows.append(window)
                totals.append(total)
            self._geometry = (windows, totals)
        return self._geometry

    def _positions(self) -> list[dict[int, int]]:
        """Per axis, the patch grid's starts in order, each mapped to its position along the axis.
        One pass over the slices for the accumulator's life."""
        if self._grid is None:
            self._grid = [
                {
                    start: position
                    for position, start in enumerate(sorted({patch[dim].start for patch in self.patch_slices}))
                }
                for dim in range(len(self.shape))
            ]
        return self._grid

    def _position(self, dim: int, start: int) -> int:
        return self._positions()[dim][start]

    def _share(self, dim: int, start: int, data: torch.Tensor) -> torch.Tensor | None:
        """This patch's fraction of the blend weight along one axis, ``w / sum_k w``, cached per axis.

        ``None`` where that fraction is exactly one on every pixel of the axis (an axis holding a
        single grid position): the blend then skips a pass over the patch.
        """
        extent = data.shape[self._n + dim]
        key = (dim, start, extent, data.dtype, data.device)
        if key not in self._shares:
            windows, totals = self._weight_geometry()
            window = windows[dim]
            share = window[self._inside(window.numel(), extent)] / totals[dim][start : start + extent]
            share = self._castable(share, data).to(device=data.device, dtype=data.dtype)
            self._shares[key] = None if torch.equal(share, torch.ones_like(share)) else share
        return self._shares[key]

    def _castable(self, share: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
        """``share``, refused when ``data``'s dtype would truncate a fractional weight to 0. A bool share is True
        wherever the weight is not zero, so a bool layer blends as a union."""
        truncates = not (data.dtype.is_floating_point or data.dtype.is_complex or data.dtype == torch.bool)
        if truncates and not torch.equal(share, share.round()):
            raise PatchError(
                f"'{type(self.patch_combine).__name__}' weights overlapping patches, and this output is "
                f"{data.dtype}: a fractional weight cast to an integer is 0, which would erase the overlap band.",
                "Set 'patch_combine: Trim' (each pixel keeps one patch's value), or blend the "
                "floating-point output the integer one is taken from (the Softmax before the Argmax).",
            )
        return share

    def _weighted_patch(self, data: torch.Tensor, patch_slice: tuple[slice, ...]) -> torch.Tensor:
        """``data`` scaled by its SHARE of the blend weight at each pixel, one axis at a time.

        The shares sum to one per pixel, and each factor lives in [0, 1]. Only the axes whose share
        is not identically one are applied (``_share``). Out of place, into a staging buffer the
        patches share: the caller's tensor is never touched, so the OOM retry never re-weights it.
        """
        if self.placement == "end" and cast(PathCombine, self.patch_combine).min_weight is not None:
            return data * self._castable(self._floored_share(data, patch_slice), data).to(data.dtype)
        shares = []
        for dim, s in enumerate(patch_slice):
            share = self._share(dim, s.start, data)
            if share is not None:
                view = [1] * data.ndim
                view[self._n + dim] = -1
                shares.append(share.view(view))
        if data.requires_grad or not shares:  # autograd takes no ``out=``, and each patch keeps its own product
            return reduce(torch.mul, shares, data)
        if (
            self._weighted is None
            or self._weighted.shape != data.shape
            or self._weighted.dtype != data.dtype
            or self._weighted.device != data.device
        ):
            self._weighted = torch.empty_like(data)
        torch.mul(data, shares[0], out=self._weighted)
        for share in shares[1:]:
            self._weighted.mul_(share)
        return self._weighted

    def _placed(self, patch: tuple[slice, ...]) -> tuple[list[slice], list[slice]]:
        """Where the in-volume pixels of ``patch`` go in the volume, and where they sit in it."""
        dest = [slice(s.start, min(s.stop, extent)) for s, extent in zip(patch, self.shape, strict=True)]
        return dest, [self._inside(s.stop - s.start, d.stop - d.start) for s, d in zip(patch, dest, strict=True)]

    def _floored_share(self, data: torch.Tensor, patch_slice: tuple[slice, ...]) -> torch.Tensor:
        """This patch's share of a floored weight (``PathCombine.min_weight``) at each of its in-volume pixels.

        A patch weighs ``max(prod_d w_d, floor)``, which no longer factorizes into one vector per axis, so its
        share is that over the same sum across every patch covering the pixel. The patches over the same rows of
        the sweep axis share one sum, kept until a patch covers others.
        """
        sweep = self.sweep_axis
        dest, crop = self._placed(patch_slice)
        rows = dest[sweep]
        if self._floored is None or self._floored[0] != rows or self._floored[1].device != data.device:
            windows, _ = self._weight_geometry()
            floor = cast(float, cast(PathCombine, self.patch_combine).min_weight)
            vectors = [window.to(device=data.device, dtype=torch.float32) for window in windows]
            weight = outer_product(vectors).clamp_min(floor)
            total = torch.zeros(self._sweep_shape(rows.stop - rows.start), device=data.device)
            for patch in self.patch_slices:
                start, stop = max(patch[sweep].start, rows.start), min(patch[sweep].stop, rows.stop)
                if start < stop:
                    at, inside = self._placed(patch)
                    first = inside[sweep].start + start - at[sweep].start
                    inside[sweep] = slice(first, first + stop - start)
                    at[sweep] = slice(start - rows.start, stop - rows.start)
                    total[tuple(at)] += weight[tuple(inside)]
            self._floored = (rows, weight, total)
        _, weight, total = self._floored
        dest[sweep] = slice(0, rows.stop - rows.start)
        return weight[tuple(crop)] / total[tuple(dest)]

    def _finished(self, result: torch.Tensor) -> torch.Tensor:
        """What is handed back of ``result``: a ``Fold``'s ``leave`` of it."""
        return result if self._fold is None else self._fold.leave(result)

    def _along_sweep(self, span: slice, lead: int) -> tuple[slice, ...]:
        """Index a result tensor over ``span`` on the sweep axis and whole on every other."""
        spatial = [span if dim == self.sweep_axis else slice(None) for dim in range(len(self.shape))]
        return tuple([slice(None)] * lead + spatial)

    def _sweep_shape(self, extent: int) -> list[int]:
        """The volume's spatial shape with the sweep axis cut down to ``extent``."""
        return [extent if dim == self.sweep_axis else size for dim, size in enumerate(self.shape)]

    def is_empty(self) -> bool:
        """True until the first patch has been blended in (no volume-sized buffer allocated yet)."""
        return self._result is None

    @property
    def footprint_shape(self) -> list[int]:
        """Spatial shape held in memory at once: the whole volume for the base accumulator (overridden
        by StreamingAccumulator, which keeps only a window). Used to size the blend device."""
        return self.shape

    def is_full(self) -> bool:
        return self._filled == self._count

    def assemble(self) -> torch.Tensor:
        if self._result is None:
            raise PatchError(
                "Accumulator.assemble() was called before any patch was added.",
                f"Expected up to {self._count} patch(es) via add_layer() before assembling.",
                "Add at least one patch (and check is_full()) before calling assemble().",
            )
        result = self._finished(self._result)
        if self._float16_sums:
            torch.div(result, cast(torch.Tensor, self._window_sums), out=result)
        # Nothing to normalize or crop: both happened at blend time.
        self._reset()
        return result

    def _reset(self) -> None:
        self._result = None
        self._weighted = None
        self._window_sums = None
        self._floored = None
        self._filled = 0
        self._done = [False] * self._count


class StreamingAccumulator(Accumulator):
    """Accumulator holding only the active window along the sweep axis; it yields each finalized slab
    as its patches complete.

    Patches must arrive with non-decreasing starts along the sweep axis (the order
    ``get_patch_slices_from_shape`` emits): a patch starting at ``z`` finalizes every row before
    ``z``. ``add_layer`` returns those slabs (``assemble()``'s values, slab by slab) and
    ``finalize()`` flushes the tail. ``release`` hands them out one at a time, ahead of either.
    """

    def __init__(
        self,
        patch_slices: list[tuple[slice, ...]],
        patch_size: list[int],
        patch_combine: PathCombine | None = None,
        batch: bool = True,
        sweep_axis: int = 0,
        placement: Placement = "pad",
    ) -> None:
        super().__init__(patch_slices, patch_size, patch_combine, batch, sweep_axis, placement)
        sweep = self.sweep_axis
        self._window = min(
            max(patch[sweep].stop - patch[sweep].start for patch in self.patch_slices), self.shape[sweep]
        )
        starts = [patch[sweep].start for patch in self.patch_slices]
        if (starts and starts[0] != 0) or any(
            0 > current - previous or current - previous > self._window for previous, current in pairwise(starts)
        ):
            raise PatchError(
                "StreamingAccumulator requires patches starting at row 0 and ordered by non-decreasing start on"
                " the first spatial axis, advancing by at most one patch extent per step.",
                "get_patch_slices_from_shape generates this order; a custom patch source must preserve it.",
            )
        self._flushed = 0

    def slab_rows(self, channels: int) -> int:
        """The rows of a released slab, of ``SLAB_VALUES`` values at most, one row at least."""
        plane = math.prod(self.footprint_shape) // self._window
        return min(self._window, max(1, SLAB_VALUES // (channels * plane)))

    def release(self, index: int | None = None) -> Iterator[tuple[slice, torch.Tensor]]:
        """The slabs patch ``index`` finalizes, or every one left when None, each cut as it is asked for: a caller
        that drops one before the next holds one beside the window. To exhaust before the patch is added."""
        if index is None:
            yield from self._advance_to(self.shape[self.sweep_axis])
        elif not self._done[index]:
            yield from self._advance_to(self.patch_slices[index][self.sweep_axis].start)

    def add_layer(self, index: int, layer: torch.Tensor) -> list[tuple[slice, torch.Tensor]]:
        if self._done[index]:
            return []
        patch_slice = self.patch_slices[index]
        # A patch whose start is already flushed would write at a negative window offset, which torch
        # reads from the end without an error.
        if patch_slice[self.sweep_axis].start < self._flushed:
            raise PatchError(
                f"StreamingAccumulator received patch start {patch_slice[self.sweep_axis].start} after flushing to "
                f"{self._flushed}: patches must arrive in non-decreasing first-spatial-axis order.",
                "Add patches in the order get_patch_slices_from_shape generates them (no shuffling).",
            )
        slabs = list(self.release(index))
        if self._result is None:
            self._allocate(layer, self._sweep_shape(self._window))
        self._blend(layer, patch_slice, row_offset=self._flushed)
        self._done[index] = True
        self._filled += 1
        return slabs

    def finalize(self) -> list[tuple[slice, torch.Tensor]]:
        """Flush the remaining window and reset for reuse; call once ``is_full()``."""
        slabs = list(self.release())
        self._reset()
        self._flushed = 0
        return slabs

    @property
    def footprint_shape(self) -> list[int]:
        # Only the window is resident, so the blend-device budget is the window's.
        return self._sweep_shape(self._window)

    def assemble(self) -> torch.Tensor:
        raise PatchError(
            "StreamingAccumulator does not assemble a whole volume.",
            "Consume the slabs returned by add_layer() and finalize() instead.",
        )

    def _advance_to(self, z: int) -> Iterator[tuple[slice, torch.Tensor]]:
        """Finalize the window up to ``z`` (absolute), slab by slab, and shift the window origin there."""
        z = min(z, self.shape[self.sweep_axis])
        if self._result is None or z <= self._flushed:
            return
        n = self._n
        length = z - self._flushed
        if length > self._window:
            raise PatchError(
                f"StreamingAccumulator asked to finalize {length} rows at once with a {self._window}-row window.",
                "Patch starts may advance by at most one patch extent per step (checked at construction).",
            )
        step = self.slab_rows(self._result.shape[0])
        for start in range(0, length, step):
            rows = slice(start, min(start + step, length))
            # Cloned: the window slides over these rows right after, so the slab handed out must not be a view.
            slab = self._finished(self._result[self._along_sweep(rows, n)]).clone()
            if self._window_sums is not None:
                slab.div_(self._window_sums[self._along_sweep(rows, 0)])
            yield slice(self._flushed + rows.start, self._flushed + rows.stop), slab
            del slab  # before the next one is cut
        for buffer, lead in ((self._result, n), (self._window_sums, 0)):
            if buffer is None:
                continue
            # ``length`` rows at a time: a block never lands on rows still to move.
            for start in range(0, self._window - length, length):
                rows = slice(start, min(start + length, self._window - length))
                source = slice(rows.start + length, rows.stop + length)
                buffer[self._along_sweep(rows, lead)] = buffer[self._along_sweep(source, lead)]
            buffer[self._along_sweep(slice(self._window - length, self._window), lead)] = 0
        self._flushed = z


class SlabRegionStream:
    """Slab in, slab out through one region stage, with bounded lookahead.

    Finalized slabs arrive in order along the input's spatial axis ``in_axis`` (the
    :class:`StreamingAccumulator`'s sweep axis), and each output region is emitted as soon as the input
    region it pulls has arrived, so only a sliding window of the input is resident. The stage is two
    callables:

    - ``pull(target_slices) -> source_slices``: the clamped input region an output region is computed
      from.
    - ``produce(window, target_slices, source_slices) -> tensor``: the output block for
      ``target_slices``, given exactly the pulled window.

    The schedule is derived from ``pull`` alone: a probe finds which output axis the input slab axis
    feeds and in which direction. Any per-axis monotone map works.
    """

    def __init__(
        self,
        pull: Callable[[tuple[slice, ...]], list[slice]],
        produce: Callable[[torch.Tensor, tuple[slice, ...], list[slice]], torch.Tensor],
        in_spatial_shape: list[int],
        out_spatial_shape: list[int],
        in_axis: int = 0,
        block_voxels: int | None = None,
    ) -> None:
        self._pull = pull
        self._produce = produce
        #: The most pixels of the output grid a block holds, a row at least: what a slab completes may be many times
        #: the slab (the fill a window is put back in). None: one block.
        self._block_voxels = block_voxels
        self._in_shape = [int(s) for s in in_spatial_shape]
        self._out_shape = [int(s) for s in out_spatial_shape]
        self._in_axis = in_axis
        self._axis, self._ascending = self._probe_axis()
        self._slabs: list[tuple[int, torch.Tensor]] = []
        self._complete_to = 0
        self._emitted = 0

    def _probe_axis(self) -> tuple[int, bool]:
        """Which output axis the input slab axis feeds, and whether in ascending order. A wrong pick
        cannot corrupt the output (emission is gated on the pull of the real regions), it only
        buffers more; a map no probe can tell apart falls back to axis 0 ascending."""
        full = tuple(slice(0, n) for n in self._out_shape)
        baseline = self._pull(full)[self._in_axis]
        for axis, extent in enumerate(self._out_shape):
            probe = list(full)
            probe[axis] = slice(0, 1)
            first = self._pull(tuple(probe))[self._in_axis]
            if (first.start, first.stop) == (baseline.start, baseline.stop):
                continue
            probe[axis] = slice(extent - 1, extent)
            last = self._pull(tuple(probe))[self._in_axis]
            return axis, first.start <= last.start
        return 0, True

    def _prefix_slices(self, m: int) -> tuple[slice, ...]:
        """The first ``m`` output rows in iteration order, as absolute region slices."""
        extent = self._out_shape[self._axis]
        rows = slice(0, m) if self._ascending else slice(extent - m, extent)
        slices = [slice(0, n) for n in self._out_shape]
        slices[self._axis] = rows
        return tuple(slices)

    @property
    def streams(self) -> bool:
        """Whether the first output row comes before the last input row. Where its pull already reads the whole input
        along the slab axis, the stream holds the input whole and emits the output in one block."""
        return self._pull(self._prefix_slices(1))[self._in_axis].stop < self._in_shape[self._in_axis]

    def push(self, region: slice, slab: torch.Tensor) -> Iterator[tuple[tuple[slice, ...], torch.Tensor]]:
        """Take the next finalized slab (rows ``region`` of the input) and emit what it completes, a block made as
        the one before is taken."""
        if region.start != self._complete_to:
            raise PatchError(
                f"SlabRegionStream received rows [{region.start}, {region.stop}) after "
                f"[0, {self._complete_to}): slabs must arrive contiguously from the first row.",
                "Push the slabs exactly as the StreamingAccumulator yields them.",
            )
        self._slabs.append((region.start, slab))
        self._complete_to = region.stop
        return self._emit()

    def finalize(self) -> Iterator[tuple[tuple[slice, ...], torch.Tensor]]:
        """Emit whatever the completed input still allows and verify nothing is left behind."""
        yield from self._emit()
        if self._emitted != self._out_shape[self._axis]:
            raise PatchError(
                f"SlabRegionStream finalized with {self._emitted} of {self._out_shape[self._axis]} "
                f"output rows emitted (input complete to {self._complete_to} of {self._in_shape[self._in_axis]}).",
                "Push every slab of the input before finalizing.",
            )
        self._slabs.clear()

    def _emit(self) -> Iterator[tuple[tuple[slice, ...], torch.Tensor]]:
        extent = self._out_shape[self._axis]
        # The pull of an iteration prefix grows monotonically with it: the furthest emittable row is a
        # binary search.
        low, high = self._emitted, extent
        while low < high:
            middle = (low + high + 1) // 2
            if self._pull(self._prefix_slices(middle))[self._in_axis].stop <= self._complete_to:
                low = middle
            else:
                high = middle - 1
        m = low
        if m == self._emitted:
            return
        row = max(1, math.prod(self._out_shape) // extent)
        step = max(1, self._block_voxels // row) if self._block_voxels else extent
        while self._emitted < m:
            upto = min(m, self._emitted + step)
            rows = slice(self._emitted, upto) if self._ascending else slice(extent - upto, extent - self._emitted)
            target = list(self._prefix_slices(upto))
            target[self._axis] = rows
            source = self._pull(tuple(target))
            result = self._produce(self._window(source), tuple(target), source)
            self._emitted = upto
            yield tuple(target), result
        if m < extent:
            remaining = [slice(0, n) for n in self._out_shape]
            remaining[self._axis] = slice(m, extent) if self._ascending else slice(0, extent - m)
            keep_from = self._pull(tuple(remaining))[self._in_axis].start
            dim = self._in_axis - len(self._in_shape)  # the slab axis, counted from the end
            self._slabs = [(start, slab) for start, slab in self._slabs if start + slab.shape[dim] > keep_from]
        else:
            self._slabs.clear()

    def _window(self, source: list[slice]) -> torch.Tensor:
        """The buffered input restricted to ``source``: rows gathered from the arrived slabs, the
        other axes sliced in place."""
        wanted = source[self._in_axis]
        dim = self._slabs[0][1].dim() - len(self._in_shape) + self._in_axis
        lead = (slice(None),) * dim
        pieces = []
        for start, slab in self._slabs:
            stop = start + slab.shape[dim]
            lo, hi = max(start, wanted.start), min(stop, wanted.stop)
            if lo < hi:
                pieces.append(slab[(*lead, slice(lo - start, hi - start))])
        window = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=dim)
        if window.shape[dim] != wanted.stop - wanted.start:
            raise PatchError(
                f"SlabRegionStream window rows [{wanted.start}, {wanted.stop}) are not fully buffered.",
                "The pull map must never reach below rows already pruned or above rows arrived.",
            )
        others = [slice(None) if axis == self._in_axis else part for axis, part in enumerate(source)]
        window = window[(*(slice(None),) * (dim - self._in_axis), *others)]
        # A stage may write into its input, whose rows the next block reads too.
        return window.clone() if len(pieces) == 1 else window


class SlabAligner:
    """Merge several slab streams over the same axis into jointly finalized intervals.

    Each stream emits finalized slabs in non-decreasing order along the shared spatial axis ``axis``;
    ``push`` takes one stream's new slabs and returns the intervals complete on every stream, each
    carrying every stream's rows. Only the inter-stream skew is buffered.
    """

    def __init__(self, nb_streams: int, lead_dims: int = 1, axis: int = 0) -> None:
        self._nb_streams = nb_streams
        # The tensor dimension the slabs are cut along: past the lead dimensions, the spatial axis.
        self._dim = lead_dims + axis
        self._pending: dict[int, list[tuple[int, torch.Tensor]]] = {}
        self._frontiers: dict[int, int] = {}
        self._consumed = 0
        self._completed: set[int] = set()

    @property
    def complete(self) -> bool:
        """Whether every stream has pushed its last slab."""
        return len(self._completed) == self._nb_streams

    def push(
        self, stream: int, slabs: list[tuple[slice, torch.Tensor]], finished: bool = False
    ) -> list[tuple[slice, dict[int, torch.Tensor]]]:
        """Take ``stream``'s freshly finalized slabs and return the newly joint-final intervals."""
        pending = self._pending.setdefault(stream, [])
        for region, slab in slabs:
            pending.append((region.start, slab))
            self._frontiers[stream] = region.stop
        if finished:
            self._completed.add(stream)
        if len(self._frontiers) < self._nb_streams:
            return []
        joint = min(self._frontiers.values())
        if joint <= self._consumed:
            return []
        lead = (slice(None),) * self._dim
        rows: dict[int, torch.Tensor] = {}
        for key in sorted(self._pending):
            pieces = [
                slab[
                    (
                        *lead,
                        slice(max(start, self._consumed) - start, min(start + slab.shape[self._dim], joint) - start),
                    )
                ]
                for start, slab in self._pending[key]
                if start < joint and start + slab.shape[self._dim] > self._consumed
            ]
            if not pieces:
                raise PatchError(
                    f"SlabAligner stream {key} holds no rows for [{self._consumed}, {joint}).",
                    "Push the slabs exactly as the accumulators finalize them, without skipping a stream.",
                )
            rows[key] = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=self._dim)
            self._pending[key] = [
                (start, slab) for start, slab in self._pending[key] if start + slab.shape[self._dim] > joint
            ]
        interval = slice(self._consumed, joint)
        self._consumed = joint
        return [(interval, rows)]
