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

"""A tool that segments one object from prompts: clicks, a box, its last mask.

**A prompt is a set of points of the case**, as the interactive tools take it and as 3D Slicer writes it: a fiducial
file (``.fcsv``) in physical space, each point labeled with its kind, ``positive`` or ``negative`` for a click and
``box`` for each of a box's two opposite corners, in the order the user gave them. The last mask is an image, empty
at the first prediction. Both are groups of the case: the points need no chain (a physical point is the same point
whatever grid the image is put on), and the mask comes back on the image's own grid by the chain's inverse. A
correction is one more point in the file and one more prediction, which overwrites the last; several objects are
several cases that share the image. The image is handed whole (``patch_size: [0, 0, 0]``): a patch carries its case's
geometry and not its own place in it, so a case cut in several patches is refused.

``PromptedNet`` runs an engine on one object: the engine gets the case's image, then the prompts as ``Prompts``, in
pixels of the image it is handed, then the CUDA device index, and returns the object's mask on that image's grid,
channel first. An engine that is a module has its weights in the checkpoint, loaded by KonfAI; a function loads its
own. KonfAI builds the workflow again at every prediction and konfai-apps drops an app's modules after each run: what
the engine keeps from one prediction to the next (the image it has encoded, a session) it keeps through ``kept``, for
the life of the process.

NOTE: do NOT add ``from __future__ import annotations``: KonfAI's config engine relies on runtime-evaluated
annotations (``get_origin``); PEP 563 stringized annotations break binding.
"""

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from konfai import cuda_visible_devices
from konfai.data.patching.budget import CASE_ELEMENT_BYTES
from konfai.data.transform import Crop, Transform

# The kinds of point every prompted tool knows (any other label is a kind of the app's own, ``Prompts.of``), and the
# indices of a point on a grid.
from konfai.data.transform.prompts import BOX, NEGATIVE, POSITIVE, on_grid
from konfai.network import network
from konfai.network.external import ExternalNet, ExternalTool
from konfai.utils.dataset import Attribute, is_an_image
from konfai.utils.dataset.statistics import _lerp_like_numpy, _quantile_positions
from konfai.utils.errors import KonfAIError
from konfai.utils.kept import MEMBER
from konfai.utils.kept import kept as kept
from konfai.utils.kept import of_image as of_image
from konfai.utils.runtime.distributed import runs_inline
from konfai.utils.runtime.environment import get_device
from konfai.utils.vram import resident_room

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None  # type: ignore[assignment]

Passes = Callable[[], Iterator[tuple[int, torch.Tensor]]]


def fits(nbytes: int, device: torch.device) -> bool:
    """Whether a tool may hold ``nbytes`` of a case on ``device``: a small share of what a run leaves free there.
    What does not is kept on the host, where the loader holds the case, and read by parts."""
    return device.type == "cuda" and nbytes <= resident_room(device) / 4


#: The unsigned types torch neither compares nor bounds, each read in the next signed one.
_WIDE = {torch.uint16: torch.int32, torch.uint32: torch.int64}


def slabs(volume: torch.Tensor, device: torch.device, voxels: int = 1 << 24) -> Passes:
    """A volume the loader holds, (Z, Y, X), as passes over it on ``device``: slabs of whole slices, about ``voxels``
    each, with the index of their first slice. What a tool folds a fact of the whole image from (a mean, ``box``,
    ``percentiles``) without holding the image. One that ``fits`` the device is moved there once, for every pass. An
    unsigned 16 or 32 bit volume is read in the next signed type: torch neither compares nor bounds those two."""
    wide = _WIDE.get(volume.dtype, volume.dtype)
    rows = max(1, voxels // max(1, volume.shape[1:].numel()))
    starts = range(0, volume.shape[0], rows)
    if fits(volume.numel() * wide.itemsize, device):
        held = [(start, volume[start : start + rows].to(device, wide)) for start in starts]
        return lambda: iter(held)
    return lambda: ((start, volume[start : start + rows].to(device, wide)) for start in starts)


def stored(stage: Transform, group: str, name: str) -> Passes:
    """The image a case stores, its first channel, as passes over its slabs (``slabs``), for a ``stage`` of its chain:
    what it folds a fact of the whole image from as the chain is planned (``transform_shape``). On the run's GPU where
    its one rank runs in this process, else on the host."""
    dataset = stage.dataset_holding(group, name)
    if dataset is None:
        raise KonfAIError("Prompted tool", f"No dataset holds the group '{group}' of case '{name}'.")
    blocks, (shape, _) = dataset.iter_data_blocks(group, name), dataset.get_infos(group, name)
    device = torch.device(get_device(0) if runs_inline(len(cuda_visible_devices())) else "cpu")

    def passes() -> Iterator[tuple[int, torch.Tensor]]:
        start = 0
        for block in blocks():
            slab = torch.from_numpy(block[0])
            yield start, slab.to(device, _WIDE.get(slab.dtype, slab.dtype))
            start += len(slab)

    if fits(CASE_ELEMENT_BYTES * int(np.prod(shape[1:])), device):
        held = list(passes())
        return lambda: iter(held)
    return passes


def box(passes: Passes, select: Callable[[torch.Tensor], torch.Tensor]) -> list[slice] | None:
    """The box of the pixels ``select`` keeps of each slab of ``passes``, a slice per axis; None when it keeps none."""
    along: list[list[torch.Tensor]] = [[], [], []]
    for _, slab in passes():
        chosen = select(slab)
        rows = chosen.any(2)
        for axis, hit in enumerate((rows.any(1), rows.any(0), chosen.any(1).any(0))):
            along[axis].append(hit)
    hits = [torch.nonzero(torch.cat(along[0]))[:, 0], *(torch.nonzero(torch.stack(a).any(0))[:, 0] for a in along[1:])]
    return None if not len(hits[0]) else [slice(int(hit[0]), int(hit[-1]) + 1) for hit in hits]


def boxed(
    answer: torch.Tensor | None, at: Sequence[slice] | None, shape: Sequence[int], header: Attribute
) -> torch.Tensor:
    """A network's answer as a box of its case and not the case: ``answer`` is what it says of the box ``at`` of the
    case of ``shape``, and nothing of the rest; with neither it says nothing, and the answer is the case's first
    pixels, at 0 (two a side where the case has them: a window of one row is put back in one block). The box is
    recorded on the case, ``header`` (``Crop.ANSWERED``: the last answer's, alone): an output declared with
    ``box_fill`` puts the answer back in the case, that value around it. The checkpoints of an ensemble, whose answers
    are combined as they lie, answer with one box or are refused."""
    if answer is None or at is None:
        at = [slice(0, min(2, extent)) for extent in shape]
        answer = torch.zeros([side.stop for side in at], dtype=torch.uint8)
    box = np.array([(side.start, extent - side.stop) for side, extent in zip(at, shape, strict=True)]).ravel()
    if MEMBER.get() and not np.array_equal(header.get_np_array(Crop.ANSWERED), box):
        raise KonfAIError(
            "Prompted tool",
            "The checkpoints answer with boxes that lie at different places in the case, and cannot be combined.",
            "Give one checkpoint.",
        )
    header[Crop.ANSWERED] = box
    return answer


def _ordered(held: torch.Tensor) -> torch.Tensor:
    """Integers in the order of ``held``'s values: an integer's own, a float's bits with its sign folded (infinities at
    the ends)."""
    if not held.is_floating_point():
        return held.long()
    size = held.element_size()
    bits = held.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[size]).long()
    return torch.where(bits < 0, -(bits & ((1 << (8 * size - 1)) - 1)), bits)


def percentiles(
    passes: Passes,
    q: Sequence[float],
    select: Callable[[torch.Tensor], torch.Tensor] | None = None,
    dtype: Any = None,
) -> list[Any]:
    """``numpy.percentile(values, each).astype(dtype)`` for each of ``q``, of the pixels of ``passes``, those
    ``select`` keeps of a slab where given, without holding them: a pass counts and bounds them, one bins them, and one
    takes the distinct values of the bins the ranks fall in. A float is binned by its bits, in the order of the values:
    a bin of a 32-bit type holds at most 65536 distinct values, however far apart the image's values lie (an integer
    of a 16-bit range is a bin of its own). ``dtype`` keeps the values' order (``float32``). NaN, as numpy answers,
    where a value is NaN."""

    def values() -> Iterator[torch.Tensor]:
        for _, slab in passes():
            yield slab.reshape(-1) if select is None else slab[select(slab)]

    count, low, high, kind = 0, None, None, torch.float32
    for held in values():
        kind = held.dtype
        if held.is_floating_point() and held.isnan().any():
            return [np.nan] * len(q)
        if held.numel():
            least, most = (int(each) for each in _ordered(held).aminmax())
            count += held.numel()
            low, high = least if low is None else min(low, least), most if high is None else max(high, most)
    if low is None or high is None:
        raise ValueError("percentiles of no pixel")
    bins = 1 << 16
    width = (high - low) // bins + 1  # keys a bin
    single = width == 1 and not kind.is_floating_point  # a value a bin

    first = low // width

    def binned(held: torch.Tensor) -> torch.Tensor:  # monotone in the value; divided first: a 64-bit span overflows
        return _ordered(held) // width - first

    histogram = torch.stack([torch.bincount(binned(held), minlength=bins + 1) for held in values()]).sum(0)
    cumulative = histogram.cumsum(0)
    positions = [_quantile_positions(count, float(np.true_divide(each, 100))) for each in q]
    ranks = torch.tensor(sorted({rank for first, second, _ in positions for rank in (first, second)}))
    ranks = ranks.to(cumulative.device)
    holding = torch.searchsorted(cumulative, ranks, right=True)  # the bin each rank falls in
    if single:
        at = (holding + low).to(kind).cpu().numpy()
    else:
        wanted = torch.unique(holding)
        distinct = torch.empty(0, dtype=kind, device=histogram.device)
        counts = torch.empty(0, dtype=torch.long, device=histogram.device)
        for held in values():  # merged slab by slab: as many as those bins hold, however many slabs repeat them
            taken = held[torch.isin(binned(held), wanted)]
            distinct, inverse = torch.unique(torch.cat([distinct, taken]), return_inverse=True)
            each = torch.cat([counts, torch.ones_like(taken, dtype=torch.long)])
            counts = torch.zeros(len(distinct), dtype=torch.long, device=distinct.device).index_add_(0, inverse, each)
        upto = counts.cumsum(0)
        # A rank among every value is one among those taken, less the values of the bins left out under its own.
        taken_before = (histogram[wanted].cumsum(0) - histogram[wanted])[torch.searchsorted(wanted, holding)]
        local = ranks - (cumulative[holding] - histogram[holding]) + taken_before
        at = distinct[torch.searchsorted(upto, local, right=True)].cpu().numpy()
    value = dict(zip(ranks.tolist(), at if dtype is None else at.astype(dtype), strict=True))
    return [
        _lerp_like_numpy(value[first], value[second], weight) if weight else value[first]
        for first, second, weight in positions
    ]


@dataclass
class Prompts:
    """One object's prompts on the grid of the image the engine is handed.

    ``voxels`` are the points, ``[N, rank]`` in the array's order, (z, y, x), as continuous indices: a point
    given on a pixel of the stored image is that pixel's index, whole, as long as the chain leaves the image on its
    grid. ``kinds`` names each point's kind, in the order they were given. ``previous`` is the last mask, or None
    before the first prediction."""

    voxels: np.ndarray
    kinds: list[str]
    previous: np.ndarray | None = None

    def of(self, kind: str) -> np.ndarray:
        """The points of one kind, in their order."""
        return self.voxels[[held == kind for held in self.kinds]]

    @property
    def clicks(self) -> list[tuple[np.ndarray, bool]]:
        """The clicks in the order they were given, each with whether it is positive."""
        return [(v, k == POSITIVE) for v, k in zip(self.voxels, self.kinds, strict=True) if k in (POSITIVE, NEGATIVE)]

    @property
    def box(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The box its corners span, as two pixels [low, high), or None without one."""
        corners = np.rint(self.of(BOX)).astype(int)
        return (corners.min(axis=0), corners.max(axis=0) + 1) if len(corners) else None


class PromptedTool(ExternalTool):
    """Graph module: the engine on one object. Its branches are the image, the points and the last mask."""

    def handed(self, data: np.ndarray, attribute: Attribute) -> Any:
        if is_an_image(attribute):
            return super().handed(data, attribute)
        return data, json.loads(attribute["Labels"])

    def call(self, images: list[Any], device_index: int, header: Attribute) -> np.ndarray:
        image, (points, kinds), previous = images
        grid = ("GetSize", "GetOrigin", "GetSpacing", "GetDirection")
        if not all(np.allclose(getattr(image, get)(), getattr(previous, get)(), rtol=0, atol=1e-6) for get in grid):
            raise KonfAIError("Prompted tool", "The last mask is not on the image's grid: resample it onto the image.")
        # The image's grid is the first branch's header; a fiducial file holds 3D points, a 2D image takes their first two.
        voxels = on_grid(points, header, image.GetDimension(), "none")
        mask = sitk.GetArrayViewFromImage(previous) > 0.5
        prompts = Prompts(voxels, kinds, mask if mask.any() else None)
        return self._engine(image, prompts, device_index)


class PromptedNet(ExternalNet):
    """A prompted tool's app as an ``add_module`` graph: its inputs the image, then the points, then the last mask;
    its one output, ``Segmentation``, the object's mask on the image's grid."""

    tool_class = PromptedTool

    def __init__(
        self,
        engine: Callable[..., np.ndarray],
        dim: int = 3,
        optimizer: network.OptimizerLoader | None = None,
        schedulers: dict[str, network.LRSchedulersLoader] | None = None,
        outputs_criterions: dict[str, network.TargetCriterionsLoader] | None = None,
    ) -> None:
        super().__init__(engine, 3, (), "Segmentation", dim, optimizer, schedulers, outputs_criterions)
