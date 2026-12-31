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


"""The patch grid of a case and of a model input."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, NamedTuple, get_args

import numpy as np
import torch
import torch.nn.functional as F

from konfai.data.patching.blend import PathCombine, blend_axes, blend_overlap
from konfai.data.patching.stage import PatchReadPlan, _HaloPull
from konfai.utils.config import apply_config, config
from konfai.utils.errors import ConfigError
from konfai.utils.utils import (
    OverlapSpec,
    Placement,
    best_sweep_axis,
    concretize_patch_size,
    free_axis_extent,
    get_module,
    get_patch_slices_from_shape,
    module_attribute,
)


class _PatchGrid(NamedTuple):
    """One copy's cut: the axis the patches are ordered by, and the patches themselves."""

    sweep_axis: int
    slices: list[tuple[slice, ...]]


class Patch(ABC):
    """Abstract base class for dataset-level and model-level patch definitions."""

    @abstractmethod
    def __init__(
        self,
        patch_size: list[int],
        overlap: OverlapSpec = None,
        pad_value: float | str | None = 0,
        extend_slice: int = 0,
        placement: Placement = "pad",
    ) -> None:
        if isinstance(pad_value, str) and pad_value != "edge":
            raise ConfigError(
                f"Patch has an unknown pad_value '{pad_value}'.",
                "Give a number, 'edge' (the volume's edge pixel), or None (the data's minimum).",
            )
        if placement not in get_args(Placement):
            raise ConfigError(f"Patch has an unknown placement '{placement}'.", f"Give one of {get_args(Placement)}.")
        if extend_slice != 0 and patch_size is not None and 1 not in patch_size[:1]:
            raise ValueError(
                "`extend_slice` can only be used when patch_size[0] == 1 "
                f"(got patch_size={patch_size}, extend_slice={extend_slice})"
            )
        self.patch_size = patch_size
        self.overlap = overlap
        #: The spatial shape each copy's grid is cut on, recorded by ``load``.
        self._shapes: dict[int, list[int]] = {}
        #: The axes each copy's windows are mirrored along (``mirrored``), recorded by ``load``.
        self._mirrored: dict[int, tuple[int, ...]] = {}
        #: The cut itself, made on first use and left out of the pickle (``__getstate__``).
        self._grids: dict[int, _PatchGrid] = {}
        #: What pads a patch past the volume (on both sides of it unless ``placement`` is ``pad``): a value, ``edge``
        #: (the edge pixel), or None (the data's minimum).
        self.pad_value = pad_value
        self.extend_slice = extend_slice
        #: Where the windows of an axis sit (``get_patch_slices_from_shape``): ``pad``, ``end`` or ``spread``.
        self.placement = placement
        # The last patch of an axis is padded up to the patch size for a model. A consumer that REDUCES
        # patches (streamed evaluation) must see only in-volume pixels and turns this off.
        self.pad_to_patch = True
        #: Pixels of context read past each face of a grid patch, clamped to the volume, for a consumer
        #: that reduces patches through a window (a metric's halo). The grid keeps its disjoint slots
        #: (``get_patch_slices``); ``core_in_read`` says where a slot sits in its read.
        #: Unpadded only (``pad_to_patch`` False).
        self.halo = 0
        # The model's per-axis downsampling factor a FREE (``0``) axis rounds up to, set before the grids
        # are cut. ``None`` outside a model or for a network that never downsamples.
        self.free_axis_multiple: list[int] | None = None
        #: The least extent a free axis is given, per axis (``at_least``); None for none.
        self.min_size: list[int] | None = None
        # Whether a free (``0``) axis was DECLARED, captured before the OOM re-plan pins ``patch_size``
        # in place.
        self._declared_free_axis: bool = (
            patch_size is not None and any(p == 0 for p in patch_size) and not all(p == 0 for p in patch_size)
        )

    def at_least(self, shape: Sequence[int]) -> list[int]:
        """The spatial ``shape`` a free axis is sized on: its own, no axis under ``min_size``."""
        return [max(extent, least) for extent, least in zip(shape, self.min_size or shape, strict=True)]

    def load(self, shape: list[int], a: int = 0, mirrored: Iterable[int] = ()) -> None:
        """Record the spatial shape copy ``a``'s grid is cut on, and the axes the copy mirrors; the cut itself waits
        for a consumer."""
        self._shapes[a] = list(shape)
        self._mirrored[a] = tuple(mirrored) if self.placement == "spread" else ()
        self._grids.pop(a, None)

    def mirrored(self, a: int = 0) -> tuple[int, ...]:
        """The axes copy ``a``'s windows are mirrored along: those the copy mirrors, under ``spread``."""
        return self._mirrored.get(a, ())

    def _grid(self, a: int) -> _PatchGrid:
        """Copy ``a``'s cut, made once from the recorded shape (``__getstate__`` drops it)."""
        grid = self._grids.get(a)
        if grid is None:
            if not self.pad_to_patch and self.placement != "pad":
                raise ConfigError(
                    f"A reduction's patches cannot be placed '{self.placement}'.",
                    "Its slots must not overlap, or a pixel reaches its sums twice: give it placement 'pad'.",
                )
            shape = self._shapes[a]
            # The grid decides its own sweep axis and the reassembly reads it back (get_sweep_axis).
            sweep_axis = best_sweep_axis(concretize_patch_size(self.patch_size, shape, self.free_axis_multiple), shape)
            slices = get_patch_slices_from_shape(
                self.patch_size,
                shape,
                self.overlap,
                self.free_axis_multiple,
                self._declared_free_axis,
                sweep_axis,
                placement=self.placement,
                mirrored=self.mirrored(a),
            )
            grid = self._grids[a] = _PatchGrid(sweep_axis, slices)
        return grid

    def __getstate__(self) -> dict[str, Any]:
        """The cuts stay out of the pickle: only the shapes travel, and each rank cuts the same grids
        back from them on first use."""
        return {**self.__dict__, "_grids": {}}

    def get_sweep_axis(self, a: int = 0) -> int:
        """The axis this grid is ordered by, and so the one reassembly must slide along."""
        return self._grid(a).sweep_axis

    def get_patch_slices(self, a: int = 0) -> list[tuple[slice, ...]]:
        return self._grid(a).slices

    def read_slices(self, a: int, index: int, shape: Sequence[int]) -> list[slice]:
        """The region patch ``index`` of copy ``a`` reads: its grid slot, widened by the halo and
        clamped to the volume (``shape`` may carry leading non-spatial axes)."""
        slot = self._grid(a).slices[index]
        if not self.halo:
            return list(slot)
        spatial = [int(extent) for extent in shape[len(shape) - len(slot) :]]
        return _HaloPull([self.halo] * len(slot), spatial)(slot)

    def core_in_read(self, a: int, index: int) -> tuple[slice, ...]:
        """Where patch ``index``'s grid slot sits within its read: the halo in from each face, less
        where the volume's own face cut the halo short. An axis ``apply_read_plan`` drops has no slice."""
        return tuple(
            slice(min(self.halo, s.start), min(self.halo, s.start) + s.stop - s.start)
            for s, size, extent in zip(self._grid(a).slices[index], self.patch_size, self._shapes[a], strict=True)
            if not size == extent == 1
        )

    def get_read_plan(
        self, data_shape: list[int] | tuple[int, ...], index: int, a: int, is_input: bool
    ) -> PatchReadPlan:
        slot = self.read_slices(a, index, data_shape)
        slices_pre = [slice(None) for _ in data_shape[: -len(slot)]]
        extend_slice = self.extend_slice if is_input else 0

        bottom = extend_slice // 2
        top = int(np.ceil(extend_slice / 2))
        s = slice(max(slot[0].start - bottom, 0), min(slot[0].stop + top, data_shape[len(slices_pre)]))
        slices = [s, *slot[1:]]
        reflect_padding = [0 for _ in range((len(slices) - 1) * 2)] + [0, 0]
        if extend_slice > 0 and (s.stop - s.start) < bottom + top + 1:
            if slot[0].start - bottom < 0:
                reflect_padding[-2] = bottom - slot[0].start
            if slot[0].stop + top > data_shape[len(slices_pre)]:
                reflect_padding[-1] = slot[0].stop + top - data_shape[len(slices_pre)]

        constant_padding = []
        if self.pad_to_patch and self.patch_size is not None:
            nspatial = len(slices)
            sized_on = self.at_least(data_shape[-nspatial:])
            for dim_it, _slice in enumerate(reversed(slices)):
                axis = nspatial - 1 - dim_it
                extent = data_shape[-dim_it - 1]
                declared = self.patch_size[axis] if self.patch_size else 0
                if declared != 0:
                    target = declared
                else:
                    # A FREE axis pads up to THIS case's extent (``min_size`` at least) rounded to the model's
                    # downsampling multiple.
                    target = free_axis_extent(sized_on[axis], self.free_axis_multiple, axis, nspatial)
                p = 0 if _slice.start + target <= extent else target - (extent - _slice.start)
                # Placed ``end`` or ``spread``, the volume sits in the middle of its patch: half the padding before
                # it (the floor, the ceiling on a mirrored axis). Placed on the stride, all of it comes after.
                before = 0 if self.placement == "pad" else (p + (axis in self.mirrored(a))) // 2
                constant_padding.append(before)
                constant_padding.append(p - before)

        return PatchReadPlan(
            data_slices=tuple(slices_pre + slices),
            reflect_padding=tuple(reflect_padding),
            constant_padding=tuple(constant_padding),
            concatenate_extend_slice=extend_slice > 0,
        )

    def apply_read_plan(self, data: torch.Tensor, plan: PatchReadPlan) -> torch.Tensor:
        data_sliced = data
        if any(plan.reflect_padding):
            data_sliced = F.pad(data_sliced, plan.reflect_padding, "reflect")
        if any(plan.constant_padding):
            data_sliced = self._pad_constant(data_sliced, plan.constant_padding)
        if self.patch_size is not None and not all(p == 0 for p in self.patch_size):
            # Indexed on the shape as read: squeezing one by one would shift the next index onto another axis.
            singletons = [data_sliced.dim() - d - 1 for d, v in enumerate(reversed(self.patch_size)) if v == 1]
            data_sliced = torch.squeeze(data_sliced, dim=tuple(singletons)) if singletons else data_sliced
        return (
            torch.cat([data_sliced[:, i, ...] for i in range(data_sliced.shape[1])], dim=0)
            if plan.concatenate_extend_slice
            else data_sliced
        )

    def _pad_constant(self, data: torch.Tensor, padding: tuple[int, ...]) -> torch.Tensor:
        """``data`` padded (``F.pad`` pair order) with the configured value, its edge pixel under ``edge``, a uint8
        map with zero, and anything else with its own minimum when no value is configured. The minimum never leaves
        the device."""
        if self.pad_value == "edge":
            return _pad_edge(data, padding)
        if data.dtype == torch.uint8:
            return F.pad(data, padding, "constant", 0)
        if isinstance(self.pad_value, int | float):
            return F.pad(data, padding, "constant", self.pad_value)
        padded = F.pad(data, padding, "constant", 0)
        # torch has no min for uint16/uint32; int64 holds both exactly.
        lowest = (data.to(torch.int64) if data.dtype in (torch.uint16, torch.uint32) else data).min()
        for pair, (before, after) in enumerate(zip(padding[::2], padding[1::2], strict=True)):
            dim = padded.dim() - 1 - pair
            if before:
                padded.narrow(dim, 0, before).copy_(lowest)
            if after:
                padded.narrow(dim, padded.shape[dim] - after, after).copy_(lowest)
        return padded

    def get_data(self, data: torch.Tensor, index: int, a: int, is_input: bool) -> torch.Tensor:
        plan = self.get_read_plan(list(data.shape), index, a, is_input)
        data_sliced = data[plan.data_slices]
        return self.apply_read_plan(data_sliced, plan)

    def get_size(self, a: int = 0) -> int:
        return len(self._grid(a).slices)


def _pad_edge(data: torch.Tensor, padding: tuple[int, ...]) -> torch.Tensor:
    """``data`` padded (``F.pad`` pair order) with its edge pixels, whatever its dtype: ``F.pad``'s ``replicate``
    takes floating point only, an index clamped to the axis takes anything."""
    for pair, (before, after) in enumerate(zip(padding[::2], padding[1::2], strict=True)):
        dim = data.dim() - 1 - pair
        if before or after:
            index = torch.arange(-before, data.shape[dim] + after, device=data.device).clamp_(0, data.shape[dim] - 1)
            data = data.index_select(dim, index)
    return data


@config("Patch")
class DatasetPatch(Patch):
    """Patch definition applied when sampling data from datasets.

    ``mode`` says what a prediction does with a case too large for memory along its free (``0``) axes: ``tile``
    cuts them into patches; ``resample`` never cuts, and runs the case whole on a grid coarsened just enough, its
    outputs resampled back onto the case's grid (linear, nearest for a label dtype; a displacement field keeps its
    values). ``max_voxels`` is the most pixels a patch (``tile``) or a case's coarse grid (``resample``) holds,
    sized before the run. Left unset, it is the tighter of what the GPU holds at ``vram_bytes_per_voxel`` and what the
    rank's host budget holds at ``ram_bytes_per_voxel``, the peak costs per pixel the prediction declares
    (``konfai.utils.vram.max_voxels``); with neither, only an out-of-memory makes either happen.

    ``placement`` says where the patches of an axis sit, so a port reads the windows its source model was run on:
    ``pad`` (the default) every ``patch - overlap`` pixels, the last one cut at the volume's end and padded after it;
    ``end`` every ``patch - overlap`` pixels, a fraction's ``patch * (1 - overlap)`` truncated to a whole pixel (at
    least one), the last one moved back to end on the volume's last pixel (a ``Gaussian`` blend's weight then floored
    at ``1e-3``); ``spread`` the fewest patches that step, unrounded, covers the axis with, spread evenly from its first
    pixel to its last, each start rounded to a pixel and one that rounds onto the previous start placed once. Under
    ``end`` and ``spread`` only an axis shorter than the patch is padded, the floor of half the padding before the
    volume and the rest after. Under ``spread`` a copy ``Flip`` mirrors is cut on the case's own windows, mirrored
    with it: the network reads each window mirrored, whatever the extent.

    ``min_size`` is the least extent a free (``0``) axis is given, one per axis: a shorter case is padded up to it, as a
    patch of that size pads it, for a network that never saw a smaller window.
    """

    def __init__(
        self,
        patch_size: list[int] = [128, 128, 128],
        overlap: OverlapSpec = None,
        pad_value: float | str | None = None,
        extend_slice: int = 0,
        mode: str = "tile",
        max_voxels: int | None = None,
        vram_bytes_per_voxel: float | None = None,
        ram_bytes_per_voxel: float | None = None,
        placement: Placement = "pad",
        min_size: list[int] | None = None,
    ) -> None:
        super().__init__(patch_size, overlap, pad_value, extend_slice, placement)
        if min_size is not None and (
            len(min_size) != len(patch_size or [])
            or any(0 < size < least for size, least in zip(patch_size or [], min_size, strict=True))
        ):
            raise ConfigError(
                f"Patch min_size {min_size} does not fit patch_size {patch_size}.",
                "Give one size per axis, the axis's own where patch_size fixes it: min_size: [1, 288, 288] with"
                " patch_size: [1, 0, 0].",
            )
        if mode not in ("tile", "resample"):
            raise ConfigError(
                f"Patch has an unknown mode '{mode}'.",
                "Use 'tile' to cut a case too large for memory into patches, or 'resample' to run it whole on a"
                " coarser grid.",
            )
        if max_voxels is not None and max_voxels <= 0:
            raise ConfigError(f"Patch max_voxels must be positive, not {max_voxels}.", "Leave it unset for no cap.")
        if max_voxels is not None and patch_size is None:
            raise ConfigError(
                "Patch max_voxels has no axis to cut: patch_size is None.",
                "Write 'patch_size: []' for the whole case, cut or coarsened when it holds more.",
            )
        self.min_size = min_size
        self.mode = mode
        self.max_voxels = max_voxels
        self.vram_bytes_per_voxel = vram_bytes_per_voxel
        self.ram_bytes_per_voxel = ram_bytes_per_voxel

    def voxel_budget(self, gpu: int | None) -> int | None:
        """``max_voxels``, or what the declared costs per pixel let GPU ``gpu`` (None: the CPU) and this rank's host
        budget hold (``konfai.utils.vram.max_voxels``); None when neither is known."""
        if self.max_voxels:
            return self.max_voxels
        from konfai.utils.vram import max_voxels

        return max_voxels(self.vram_bytes_per_voxel, self.ram_bytes_per_voxel, gpu)


@config()
class ModelPatch(Patch):
    """Patch definition applied inside model graphs during prediction or training. ``placement`` is
    ``DatasetPatch``'s."""

    def __init__(
        self,
        patch_size: list[int] = [128, 128, 128],
        overlap: OverlapSpec = None,
        patch_combine: str | None = None,
        pad_value: float | None = None,
        extend_slice: int = 0,
        placement: Placement = "pad",
    ) -> None:
        super().__init__(patch_size, overlap, pad_value, extend_slice, placement)
        self._patch_combine = patch_combine
        self.patch_combine: PathCombine | None = None

    def init(self, key: str):
        if self._patch_combine is not None:
            module, name = get_module(self._patch_combine, "konfai.data.patching")
            self.patch_combine = apply_config(key)(module_attribute(module, name))()
        if self.patch_size is not None and self.overlap is not None:
            if self.patch_combine is not None:
                kept = blend_axes(self.patch_size)
                self.patch_combine.set_patch_config(kept, blend_overlap(self.overlap, kept))
        else:
            self.patch_combine = None

    def disassemble(self, *data_list: torch.Tensor) -> Iterator[list[torch.Tensor]]:
        for i in range(self.get_size()):
            yield [self.get_data(data, i, 0, True) for data in data_list]
