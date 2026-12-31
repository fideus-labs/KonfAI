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


"""Resampling onto a target grid: reference grids, stored maps, displacement fields, the SimpleITK host path."""

import functools
import itertools
import math
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch

from konfai.data.geometry import (
    _GEOMETRY_KEYS,
    AffineMap,
    AffineStage,
    DisplacementStage,
    Grid,
    SpatialStages,
    TransformBound,
    WorldBox,
    bound_of,
    pixel_count,
)
from konfai.data.sampling import (
    LABEL_DTYPES,
    blend_order,
    coordinate_precision,
    default_interpolation,
    gather,
    gather_separable,
    region_reach,
    sampling_dtype,
    scanline_index,
    scanline_map,
    separable_source_index,
    source_index,
    source_index_rows,
    walk_rows,
    walked_box,
    walked_window,
)
from konfai.data.spline import SLAB_VOXELS, resample_region, separate_axis, value_range, window_of, zoom_region
from konfai.data.transform.antialias import (
    ANTIALIAS_MODES,
    checked_border,
    gaussian_filter,
    gaussian_radius,
    gaussian_sigmas,
    triangle_resize,
)
from konfai.data.transform.base import (
    MEASURING_STATISTICS,
    LocalityKind,
    PatchLocality,
    RegionContext,
    Transform,
    TransformInverse,
    sitk,
)
from konfai.data.transform.ensemble import MEMBERS_ATTRIBUTE, as_member, stacked_groups
from konfai.data.transform.labels import max_pooled
from konfai.utils.dataset import (
    DISPLACEMENT_FIELD_ATTRIBUTE,
    Attribute,
    Dataset,
    image_to_data,
    is_displacement_entry,
)
from konfai.utils.errors import CaseReadError, DatasetManagerError, TransformError
from konfai.utils.ITK import _require_simpleitk
from konfai.utils.utils import split_path_spec
from konfai.utils.vram import halve_on_oom

# ---------------------------------------------------------------------------------------------
# One resample. Two questions: which grid to write on, and what map to write it through.
# ---------------------------------------------------------------------------------------------


class _TargetGrid(ABC):
    """Which grid a resample writes on: the ``to`` half of the question."""

    #: The geometry keys this target cannot be built without. An extent change needs none; a
    #: density change needs the Spacing; adopting another grid needs a real physical space.
    needs: frozenset[str] = frozenset()

    @abstractmethod
    def of(self, source: Grid, name: str) -> Grid:
        """The grid a case stored on ``source`` is written on."""

    def set_datasets(self, datasets: list[Dataset]) -> None:  # noqa: B027 - only a reference has one
        """The run's roots, for a target that has an image of its own to look up."""

    @abstractmethod
    def describe(self) -> str:
        """The target named as a refusal or a plan line names it."""

    def header(self, source: Grid, name: str) -> Grid:
        """The grid the case's header records once written: the grid sampled, unless a rule writes another."""
        return self.of(source, name)

    def keeps(self, source: Grid, name: str) -> bool:
        """Whether the case is close enough to what is asked for to keep its grid, unfiltered."""
        del source, name
        return False


class _OwnGrid(_TargetGrid):
    """No change of grid: the map moves what the pixels hold, not where they are."""

    def of(self, source: Grid, name: str) -> Grid:
        del name
        return source

    def describe(self) -> str:
        return "the case's own grid"


class _DerivedGrid(_TargetGrid):
    """The case's own grid at another density: a spacing, a scale of the case's, or a count, and where it sits."""

    def __init__(
        self,
        spacing: list[float] | None,
        shape: list[int] | None,
        align: str,
        tolerance: float = 0.0,
        scale: list[float] | None = None,
    ) -> None:
        # A value <= 0 is the KEEP-THIS-AXIS sentinel, normalized to 0 here: that axis takes the
        # source's own density/extent in `of`, so a request rescales only the axes it names.
        self.spacing = None if spacing is None else np.asarray([max(0.0, float(value)) for value in spacing])
        self.shape = None if shape is None else tuple(max(0, int(value)) for value in shape)
        #: How many times finer than the case, ``(x, y, z)``, given in array order as a shape is.
        self.scale = None if scale is None else np.asarray([max(0.0, float(value)) for value in scale])[::-1]
        self.align = align
        self.tolerance = float(tolerance)
        # A density is meaningless without the density it starts from; a count is not.
        self.needs = frozenset({"Spacing"}) if spacing is not None else frozenset()

    def _wanted(self, source: Grid, name: str) -> np.ndarray:
        """The spacing asked for, ``(x, y, z)``, an axis left at 0 keeping the case's: the one given, or the case's
        over the scale."""
        asked = cast("np.ndarray", self.scale if self.spacing is None else self.spacing)
        if asked.size != source.rank:
            where = f"case '{name}'" if name else "the case"
            raise TransformError(
                f"'Resample' was given a {'scale' if self.spacing is None else 'spacing'} of {asked.size} value(s)"
                f" and {where} has {source.rank} spatial axis/axes."
            )
        if self.spacing is None:
            return source.spacing_xyz / np.where(asked > 0, asked, 1.0)
        return np.where(asked > 0, asked, source.spacing_xyz)

    def keeps(self, source: Grid, name: str) -> bool:
        """Whether every axis of the case is within ``tolerance`` of the spacing asked for."""
        if self.spacing is None or self.tolerance <= 0:
            return False
        return bool(np.all(np.abs(source.spacing_xyz - self._wanted(source, name)) <= self.tolerance))

    def of(self, source: Grid, name: str) -> Grid:
        if self.shape is None:
            return source if self.keeps(source, name) else self._placed(source, name)
        shape = self.shape
        if len(shape) != source.rank:
            where = f"case '{name}'" if name else "the case"
            raise TransformError(
                f"'Resample' was given a shape of {len(shape)} value(s) and {where} has"
                f" {source.rank} spatial axis/axes."
            )
        return source.resampled(size_zyx=shape, align=self.align)

    def _placed(self, source: Grid, name: str) -> Grid:
        """The grid at the spacing asked for; a scale over the case's extent counts as torch does."""
        wanted = self._wanted(source, name)
        if self.scale is None or self.align != "extent":
            return source.resampled(spacing_xyz=wanted, align=self.align)
        # floor(n * scale), which n s / s' rounds apart from
        scaled = zip(source.size_zyx, self.scale[::-1], strict=True)
        return source.resampled(size_zyx=tuple(max(1, math.floor(n * k)) if k > 0 else 0 for n, k in scaled))

    def describe(self) -> str:
        if self.spacing is not None:
            return f"a spacing of {[float(value) for value in self.spacing]}"
        if self.scale is not None:
            return f"a scale of {[float(value) for value in self.scale[::-1]]}"
        return f"a shape of {list(cast('tuple[int, ...]', self.shape))}"


#: What ``Resample(interpolation=...)`` takes.
INTERPOLATIONS = ("linear", "nearest", "cubic", "bspline", "nearest_even")
#: The grid rules of ``Resample(grid=...)`` other than KonfAI's own.
GRID_RULES = ("faces", "zoom", "centers", "ceil", "ceil_nifti", "floor")


def _nifti_axes(direction: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """The axes (columns, in mm) a NIfTI holds for a case, to the last bit of its float32. ITK normalizes the ones it
    reads: those are the multiples of the direction's columns, nearest the spacing, whose numbers are all float32. For
    a direction that has none, or whose columns are not orthogonal, the axes ITK writes: the orthogonal matrix nearest
    the direction (``nifti_make_orthog_mat44``), times the spacing."""
    single, double = np.float32, np.float64
    axis = range(len(spacing))
    lead = direction[np.abs(direction).argmax(axis=0), axis]  # the largest number of each column
    near = (lead * spacing).astype(single)
    halves = sorted(range(-8, 9), key=abs)  # of a float32 step: the ones under a power of two are half as long
    leads = (near + np.outer(halves, np.spacing(near)) / 2).astype(single)
    read = direction * (leads.astype(double) / lead)[:, None]
    exact = np.isclose(read, read.astype(single), rtol=1e-14, atol=0).all(axis=1)
    if exact.any(axis=0).all() and np.allclose(direction.T @ direction, np.eye(len(direction)), atol=1e-5):
        return read[exact.argmax(axis=0), :, axis].T.astype(single)
    axes = direction.T.astype(single)
    axes *= (1 / np.sqrt((axes * axes).sum(axis=1).astype(double)))[:, None].astype(single)
    moved, steps = 1.0, 0
    while moved >= 3e-6 and steps < 100:
        back = np.linalg.inv(axes.astype(double)).T.astype(single)
        gain = single(1)
        if moved > 0.3:  # far from orthogonal still: scaled first
            sums = [[single(abs(m.astype(double)).sum(axis=k).max()) for k in (0, 1)] for m in (axes, back)]
            sizes = [single(np.sqrt(double(rows * columns))) for rows, columns in sums]
            gain = single(np.sqrt(double(sizes[1] / sizes[0])))
        last, axes = axes, single(0.5) * (gain * axes + single(1 / double(gain)) * back)
        moved, steps = abs(axes.astype(double) - last).sum(), steps + 1
    return axes.T * spacing.astype(single)


class _RuleGrid(_DerivedGrid):
    """A ``spacing`` or ``scale`` grid placed and counted by a rule of its own (``s`` the case's spacing, ``s'`` the
    one asked for, ``n`` the case's pixels along an axis):

    - ``faces``: ``round(s / s' * n)`` pixels, the outer faces where the case's are;
    - ``zoom`` (``scipy.ndimage.zoom`` with its corners aligned): ``round(n * s / s')`` pixels, the first and
      the last pixel centers where the case's are. The header then records pixel 0 where it was and the spacing
      ``s / (s / s')``, so a grid placed after it counts from that spacing;
    - ``centers``: ``round((n - 1) s / s' + 1)`` pixels, the spacing ``s'`` exactly, pixel 0's center where it was
      when the map between the two grids is a scaling to 1e-8 of a pixel; otherwise (a direction off the axes, whose
      columns a float32 header leaves a little skewed) index ``n / 2`` of the case on index ``m / 2`` of the grid;
    - ``ceil``: ``ceil(n s / s')`` pixels, the spacing ``s'`` exactly, the lower outer faces where the case's are;
    - ``ceil_nifti`` (lab2im's ``resample_volume``): ``ceil``'s with ``s`` the length of the axis in the float32 affine
      of the case's NIfTI, whose rounding gives a tilted case of 192 pixels of 1 mm 193 of them;
    - ``floor`` (torch's ``interpolate(scale_factor=s / s')``): ``floor(n s / s')`` pixels, placed as ``ceil``'s.

    ``ceil`` and ``floor`` count ``n s / s'`` as the integer it is within a millionth of itself; a ``scale`` under
    ``floor`` is counted as torch counts it, to the last bit.
    """

    def __init__(
        self, spacing: list[float] | None, rule: str, tolerance: float = 0.0, scale: list[float] | None = None
    ) -> None:
        super().__init__(spacing, None, "extent", tolerance, scale)
        self.rule = rule

    def _size(self, source: Grid, name: str) -> tuple[int, ...]:
        """The count per axis in array order, each in the library's own arithmetic (Python's ``round``: half to
        even, as numpy's)."""
        wanted = self._wanted(source, name)
        scales = np.zeros(source.rank) if self.scale is None else self.scale
        spacing = source.spacing_xyz
        if self.rule == "ceil_nifti":
            lengths = np.linalg.norm(_nifti_axes(source.direction_xyz, spacing).astype(np.float64), axis=0)
            asked = cast("np.ndarray", self.scale if self.spacing is None else self.spacing)
            spacing = np.where(asked > 0, lengths, spacing)  # an axis left at 0 keeps the case's
        sizes = []
        for n, s, t, scale in zip(source.size_zyx, spacing[::-1], wanted[::-1], scales[::-1], strict=True):
            if self.rule == "faces":
                count = round(float(s) / float(t) * n)
            elif self.rule == "zoom":
                count = round(n * (float(s) / float(t)))
            elif self.rule == "centers":
                count = round((n - 1) * float(s) / float(t) + 1.0)
            elif self.rule == "floor":  # a scale is counted as torch counts it
                count = (
                    math.floor(n * float(scale)) if float(scale) else pixel_count(n * float(s) / float(t), math.floor)
                )
            else:  # the samples np.arange lays from the lower face: ceil(n s / s') of them, to its rounding
                factor = float(scale) or float(s) / float(t)
                start, step = -(factor - 1) / (2 * factor), 1.0 / factor
                held = math.ceil(n * factor) if self.rule == "ceil_nifti" else pixel_count(n * factor, math.ceil)
                count = len(np.arange(start, start + step * held, step))
            sizes.append(max(1, int(count)))
        return tuple(sizes)

    def _placed(self, source: Grid, name: str) -> Grid:
        size = self._size(source, name)
        if self.rule == "faces":
            return source.resampled(size_zyx=size, align="extent")
        if self.rule == "centers":
            wanted = self._wanted(source, name)
            return Grid(size, self._centers_origin(source, size, wanted), wanted, source.direction_xyz)
        if self.rule in ("ceil", "ceil_nifti", "floor"):
            wanted = self._wanted(source, name)
            lower = source.origin_xyz + 0.5 * (source.direction_xyz @ (wanted - source.spacing_xyz))
            return Grid(size, lower, wanted, source.direction_xyz)
        n = np.array(source.size_zyx[::-1], dtype=np.float64)
        m = np.array(size[::-1], dtype=np.float64)
        if np.any((n == 1) & (m > 1)):
            where = f"case '{name}'" if name else "the case"
            raise TransformError(
                f"'Resample' on grid zoom grows a one-pixel axis of {where}: scipy's zoom copies the pixel along it,"
                " on a grid with no extent there, which no inverse can undo.",
                "Keep that axis (a spacing of 0 keeps it), or resample on grid konfai or faces.",
            )
        spacing = np.where(m > 1, source.spacing_xyz * (n - 1) / np.maximum(m - 1, 1), source.spacing_xyz)
        return Grid(size, source.origin_xyz, spacing, source.direction_xyz)

    @staticmethod
    def _centers_origin(source: Grid, size: tuple[int, ...], wanted: np.ndarray) -> np.ndarray:
        """Pixel 0 of the centers grid. The case's matrix is a rotation times ``U``, the upper triangular factor of its
        Gram matrix, so a case index ``i`` lies at ``U i / s'`` on a grid of that rotation. A corner of the case that
        is the least along every axis of that grid, to 1e-8, keeps its place; otherwise the two grids are centered,
        index ``n / 2`` of the case on index ``m / 2`` of the grid, along the case's direction, which the grid keeps
        (that rotation to the skew of its columns, 1e-9 for a float32 header)."""
        matrix = source.direction_xyz @ np.diag(source.spacing_xyz)
        upper = np.linalg.cholesky(matrix.T @ matrix).T
        n = np.array(source.size_zyx[::-1], dtype=np.float64)
        corners = np.array(list(itertools.product(*[(0.0, extent - 1.0) for extent in n]))).T
        reach = upper @ corners / wanted[:, None]
        for i in range(corners.shape[1]):
            if np.all(np.abs(np.min(reach - reach[:, i : i + 1], axis=1)) <= 1e-8):
                return source.origin_xyz + matrix @ corners[:, i]
        m = np.array(size[::-1], dtype=np.float64)
        return source.origin_xyz + source.direction_xyz @ (source.spacing_xyz * n / 2.0 - wanted * m / 2.0)

    def header(self, source: Grid, name: str) -> Grid:
        if self.rule != "zoom" or self.keeps(source, name):
            return self.of(source, name)
        written = source.spacing_xyz / (source.spacing_xyz / self._wanted(source, name))
        return Grid(self._size(source, name), source.origin_xyz, written, source.direction_xyz)

    def describe(self) -> str:
        return f"{super().describe()} on {self.rule}'s grid"


def _own_voxels(tensor: torch.Tensor, target_slices: tuple[slice, ...], region_starts: list[int]) -> torch.Tensor:
    """What a resample onto the case's own grid reads with no map: the pixels of ``tensor``, held from
    ``region_starts``."""
    held = [slice(t.start - start, t.stop - start) for t, start in zip(target_slices, region_starts, strict=True)]
    return tensor[(slice(None),) * (tensor.dim() - len(held)) + tuple(held)]


def coarse_spacing(size_zyx: list[int], spacing_xyz: list[float], max_voxels: int) -> list[float] | None:
    """The spacing, ``(x, y, z)``, at which a grid of ``size_zyx`` holds at most ``max_voxels``; None when it fits.

    Only the axes finer than one common threshold are coarsened: an anisotropic grid loses its finest axes first,
    and the coarse grid is as isotropic as the budget allows.
    """
    extents = [count * step for count, step in zip(reversed(size_zyx), spacing_xyz, strict=True)]

    def voxels(threshold: float) -> int:
        return math.prod(
            max(1, round(extent / max(step, threshold))) for extent, step in zip(extents, spacing_xyz, strict=True)
        )

    if voxels(0.0) <= max_voxels:
        return None
    low, high = min(spacing_xyz), max(extents)
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (low, middle) if voxels(middle) <= max_voxels else (middle, high)
    return [max(step, high) for step in spacing_xyz]


class _VoxelBudgetGrid(_TargetGrid):
    """The case's own grid coarsened just enough to hold ``max_voxels`` (``coarse_spacing``), as it is when it fits:
    what a prediction patch in ``mode: resample`` runs a case too large for memory on (``Resample.coarsened``)."""

    def __init__(self, max_voxels: int) -> None:
        self.max_voxels = int(max_voxels)

    def of(self, source: Grid, name: str) -> Grid:
        del name
        spacing = coarse_spacing(list(source.size_zyx), [float(step) for step in source.spacing_xyz], self.max_voxels)
        return source if spacing is None else source.resampled(spacing_xyz=np.asarray(spacing), align="extent")

    def describe(self) -> str:
        return f"the case's own grid within {self.max_voxels:,} pixels"


class CoarseLabelDilate(Transform):
    """Before a coarsening ``Resample``: a label map (a label dtype) max-pooled by half the coarsening factor on each
    axis, so that no structure thinner than the coarse spacing is missed by every nearest-neighbor sample (an empty
    mask made the registration engines return a zero field). Anything else passes through. No inverse."""

    working_multiple = 15.0

    def __init__(self, max_voxels: int) -> None:
        super().__init__()
        self.max_voxels = int(max_voxels)
        #: Per case, the radius on each axis (z, y, x), recorded from its header in ``transform_shape``.
        self._radius: dict[str, list[int]] = {}

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        del group_src
        grid, _ = Grid.from_header(list(shape), cache_attribute, f"case '{name}'")
        steps = [float(step) for step in grid.spacing_xyz]
        coarse = coarse_spacing(list(grid.size_zyx), steps, self.max_voxels)
        factors = [goal / step for goal, step in zip(reversed(coarse or steps), reversed(steps), strict=True)]
        self._radius[name] = [math.ceil(factor / 2 - 1e-6) if factor > 1 else 0 for factor in factors]
        return shape

    def _widest(self) -> list[int]:
        radii = list(self._radius.values())
        return [max(axis) for axis in zip(*radii, strict=True)] if radii else []

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        widest = self._widest()
        if not any(widest):
            return PatchLocality(LocalityKind.POINTWISE)
        return PatchLocality(LocalityKind.HALO, halo=(max(widest),))

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        radius = self._radius.get(name) or self._widest()
        if tensor.dtype not in LABEL_DTYPES or not any(radius):
            return tensor
        return max_pooled(tensor.to(torch.float32), radius).to(tensor.dtype)


class _ReferenceGrid(_TargetGrid):
    """The grid of a STORED image: extent, spacing, origin and direction, read from its header.

    The target that makes a cohort foldable: one grid adopted whole, which is what ``Reduce``'s
    ``grid: strict`` compares against. The reference is an image, not a list of numbers: the header
    IS the declaration.

    An entry containing ``{case}`` follows the case, so ``reference: '{case}', reference_group: DVF``
    puts every moved image on its own field's grid. Headers only, either way.
    """

    needs = frozenset(_GEOMETRY_KEYS)

    def __init__(self, entry: str, group: str | None, dataset: str | None) -> None:
        self.entry = str(entry).strip()
        self.group = group
        # A root of its own, or the run's: left out, the grid to adopt is one member of the very
        # cohort being brought together.
        self.dataset: Dataset | None = None
        if dataset is not None and str(dataset).strip():
            filename, _flag, file_format = split_path_spec(str(dataset), default_format="mha")
            self.dataset = Dataset(filename, file_format)
        self.roots: list[Dataset] = []
        self._grids: dict[str, Grid] = {}

    def set_datasets(self, datasets: list[Dataset]) -> None:
        self.roots = list(datasets)

    def _roots(self) -> list[Dataset]:
        return [self.dataset] if self.dataset is not None else list(self.roots)

    def _group_in(self, dataset: Dataset) -> str:
        """Which group of ``dataset`` holds the reference: the declared one, or its only one."""
        if self.group is not None:
            return self.group
        groups = [str(group) for group in dataset.get_group()]
        if len(groups) == 1:
            return groups[0]
        raise TransformError(
            f"'Resample' cannot tell which group of '{dataset.filename}' holds reference"
            f" '{self.entry}': it has {len(groups)} ({', '.join(sorted(groups)) or 'none'}).",
            "Name it: Resample: {reference: " + self.entry + ", reference_group: <group>}.",
        )

    def _entry_for(self, name: str) -> str:
        """The entry to adopt for ``name``: literal, or the case's own when it says ``{case}``."""
        if "{case}" not in self.entry:
            return self.entry
        if not name:
            raise TransformError(
                f"'Resample' has a per-case reference ('{self.entry}') and no case to resolve it for.",
                "A per-case reference adopts, for each case, the grid of that case's own entry in"
                " reference_group; it has no single grid to answer a caseless probe with.",
            )
        return self.entry.replace("{case}", name)

    def grid(self, name: str = "") -> Grid:
        """The reference's grid, read from its header once per distinct entry, memoized by entry."""
        entry = self._entry_for(name)
        cached = self._grids.get(entry)
        if cached is not None:
            return cached
        roots = self._roots()
        if not roots:
            raise TransformError(
                f"'Resample' has no dataset to look reference '{entry}' up in.",
                "Give the stage a root of its own. Resample: {reference: "
                + entry
                + ", reference_dataset: ./Reference:omezarr}: or run it in a workflow, which hands"
                " its dataset_filenames to every stage.",
            )
        for dataset in roots:
            group = self._group_in(dataset)
            if dataset.is_dataset_exist(group, entry):
                shape, attribute = dataset.get_infos(group, entry)
                grid = Grid.of([int(extent) for extent in shape[1:]], attribute, f"reference '{entry}'")
                self._grids[entry] = grid
                return grid
        raise TransformError(
            f"'Resample' cannot find reference '{entry}'"
            + (f" in group '{self.group}'" if self.group is not None else "")
            + f" in {', '.join(str(dataset.filename) for dataset in roots)}.",
            "Check the entry name and its group. A literal reference is looked up by entry: one"
            " grid serves the whole cohort; a '{case}' reference expects every case to have its own"
            " entry in that group.",
        )

    def of(self, source: Grid, name: str) -> Grid:
        grid = self.grid(name)
        if grid.rank != source.rank:
            where = f"case '{name}'" if name else "the case"
            raise TransformError(
                f"'Resample' cannot resample {where}, which has {source.rank} spatial axis/axes,"
                f" onto reference '{self._entry_for(name)}', which has {grid.rank}."
            )
        return grid

    def describe(self) -> str:
        return f"reference '{self.entry}'" + (" (per case)" if "{case}" in self.entry else "")


def _optional_image_filler() -> Any:
    """SimpleITK's own in-place array fill (``_SetImageFromArray``), or ``None``.

    Guarded on its own: :class:`_SitkInput` allocates a fresh image instead when it is missing.
    """
    try:
        from SimpleITK.SimpleITK import _SetImageFromArray
    except ImportError:
        return None
    return _SetImageFromArray


_set_image_from_array = _optional_image_filler() if sitk is not None else None


class _SitkInput:
    """ITK's input image for :func:`_resample_with_sitk`, reused across the regions of a sweep.

    ``GetImageFromArray`` allocates and zero-fills a new image per array, several times the cost of
    filling one in place. The image is filled in place while the regions keep one shape
    and dtype and replaced when they do not; only one is ever held, and the whole-volume call drops
    it on its way out. The fill checks the byte length only, so the shape and dtype key is what
    keeps a same-length array from being reinterpreted.
    """

    def __init__(self) -> None:
        self._image: Any = None
        self._key: tuple[tuple[int, ...], str] | None = None

    def filled(self, array: np.ndarray) -> Any:
        key = (tuple(array.shape), array.dtype.str)
        if _set_image_from_array is None or key != self._key:
            self.drop()
            self._image, self._key = sitk.GetImageFromArray(array), key
        else:
            _set_image_from_array(array, self._image)
        return self._image

    def drop(self) -> None:
        self._image = self._key = None


def _warp_field_float32(stages: SpatialStages, region: Grid) -> "Any | None":
    """The one displacement this whole map is, as a float32 vector image on ``region``, or None.

    ``sitk.Warp`` is templated on the field's own type where ``DisplacementFieldTransform`` casts to
    float64, twice the field's bytes and time on a native region.

    Taken only where it changes no value. The field must ALREADY be float32, which is what
    ``precision: fast`` reads: narrowing a genuine float64 field is a different map. Warp evaluates
    the displacement on the OUTPUT grid rather than interpolating it at the target point, so it
    stands in only where the field IS the output grid and is the whole map: one order-1 stage, no
    affine beside it. Anything else keeps the composite path.
    """
    if len(stages) != 1:
        return None
    stage = stages[0]
    if not isinstance(stage, DisplacementStage) or stage.order != 1:
        return None
    if stage.values.dtype != np.float32:
        return None
    grid = stage.grid
    if (
        tuple(grid.size_zyx) != tuple(region.size_zyx)
        or not np.allclose(grid.origin_xyz, region.origin_xyz, rtol=0.0, atol=1e-9)
        or not np.allclose(grid.spacing_xyz, region.spacing_xyz, rtol=0.0, atol=1e-9)
        or not np.allclose(grid.direction_xyz, region.direction_xyz, rtol=0.0, atol=1e-9)
    ):
        return None
    components = [
        sitk.GetImageFromArray(np.ascontiguousarray(stage.values[component])) for component in range(grid.rank)
    ]
    field = sitk.Compose(components)
    origin, spacing, direction = grid.itk_geometry()
    field.SetOrigin(origin)
    field.SetSpacing(spacing)
    field.SetDirection(direction)
    return field


@functools.cache
def _itk_picks_as_the_walk() -> bool:
    """Whether this platform's ITK reads a change of grid at the index the walk reads
    (:func:`~konfai.data.sampling.scanline_index`). ITK's arithmetic is its compiler's, which fuses
    multiply-adds on some platforms and so moves an exact half-pixel tie. Where it does not pick as the
    walk picks, a whole volume is walked as its regions are, so a route or a budget never changes a pixel.
    Probed once per process on a half-spacing resample of a permuted and of an oblique grid."""
    if sitk is None:
        return False
    tilt = np.deg2rad(3.0)
    permuted = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    oblique = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]])
    origin, spacing = np.array([-11.3, 5.9, 3.3]), np.array([0.77, 1.31, 2.05])
    volume = torch.arange(7.0 * 9 * 11, dtype=torch.float64).reshape(1, 7, 9, 11)
    for direction in (permuted, oblique @ permuted):
        source = Grid((7, 9, 11), origin, spacing, direction)
        target = Grid((14, 18, 22), origin, spacing / 2, direction)
        itk = _resample_with_sitk(volume, target, source, (), [0, 0, 0], "nearest", 0.0)
        with coordinate_precision(torch.float64):
            index = scanline_index(target, source, tuple(slice(0, extent) for extent in target.size_zyx), volume.device)
            walked = gather(volume, index, [0, 0, 0], [7, 9, 11], "nearest", 0.0, True)
        if itk is None or not torch.equal(itk, walked):
            return False
    return True


def _resample_with_sitk(
    payload: torch.Tensor,
    region: Grid,
    source: Grid,
    stages: SpatialStages,
    region_starts: list[int],
    mode: str,
    fill: float | str,
    sitk_input: _SitkInput | None = None,
) -> torch.Tensor | None:
    """One region of a resample through ITK's own filter, on the host.

    ``payload`` is the SOURCE window read for this region (``region_starts`` says where it sits in
    the source grid); ``region`` is the target grid of the region. The stages become one composite
    transform (:func:`~konfai.utils.ITK.encode_transform_stages`), applied by ``sitk.Resample`` in
    the direction KonfAI's walk applies it (target point through the stages to the source point).
    Channels are resampled one by one. ``None`` for a payload ITK has no pixel type for (bool, f16,
    bf16).
    """
    from konfai.utils.ITK import encode_transform_stages

    if payload.dtype in (torch.bool, torch.bfloat16, torch.float16) or fill == "edge":
        return None  # ITK has no pixel type for it, or no border extrapolation: the walk takes it
    interpolator = {"nearest": sitk.sitkNearestNeighbor, "linear": sitk.sitkLinear, "cubic": sitk.sitkBSpline}
    if mode in ("cubic", "nearest_even"):
        return None  # ITK's BSpline is not Keys' Catmull-Rom, and its nearest ties go up: the walk keeps its own
    rank = source.rank
    # A map that is one field ON the output grid is applied by the filter templated on the field's
    # own type, never by one that casts it to float64 to hold it (:func:`_warp_field_float32`).
    warp_field = _warp_field_float32(stages, region) if stages else None
    transform = (
        None
        if warp_field is not None
        else (encode_transform_stages(stages) if stages else sitk.Transform(rank, sitk.sitkIdentity))
    )
    # The window's own origin: the source origin moved by the window's start along each axis.
    start_index = np.asarray(list(reversed(region_starts)), dtype=np.float64)  # (x, y, z)
    window_origin = source.index_to_world.apply(start_index)
    # The target grid is given to the filter, not carried by an image standing in for it: a
    # reference image is read for its geometry and never for its pixels.
    size, geometry = [int(e) for e in reversed(region.size_zyx)], region.itk_geometry()
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(size)
    resampler.SetOutputOrigin(geometry[0])
    resampler.SetOutputSpacing(geometry[1])
    resampler.SetOutputDirection(geometry[2])
    if transform is not None:
        resampler.SetTransform(transform)
    resampler.SetInterpolator(interpolator[mode])
    resampler.SetDefaultPixelValue(float(fill))
    # A blend interpolates in the dtype the walk accumulates in, and torch makes the final cast: ITK
    # would otherwise accumulate an integer payload in double and cast inside the filter, where one
    # ulp becomes a whole unit after the truncation. A nearest pick keeps the payload's own dtype.
    # The filter is ASKED for that dtype instead of being handed a region converted into it.
    working_dtype = payload.dtype if mode == "nearest" else sampling_dtype(payload)
    blend_pixel_id = {torch.float32: sitk.sitkFloat32, torch.float64: sitk.sitkFloat64}.get(working_dtype)
    if mode != "nearest" and blend_pixel_id is None:
        return None  # a working dtype with no ITK pixel type of its own: the walk takes it
    # One output, in the payload's dtype, written channel by channel: ITK takes one component at a
    # time, so only one is ever held in the wider dtype, and the cast that lands it is the copy out.
    result = torch.empty((int(payload.shape[0]), *(int(e) for e in region.size_zyx)), dtype=payload.dtype)
    landing = result.numpy()
    _, source_spacing, source_direction = source.itk_geometry()
    for channel in range(int(payload.shape[0])):
        array = np.ascontiguousarray(payload[channel].numpy())
        image = sitk.GetImageFromArray(array) if sitk_input is None else sitk_input.filled(array)
        image.SetOrigin(np.asarray(window_origin, dtype=np.float64).tolist())
        image.SetSpacing(source_spacing)
        image.SetDirection(source_direction)
        pixel_id = image.GetPixelID() if mode == "nearest" else blend_pixel_id
        # Held: a view borrows the image's buffer, and a temporary's is freed under it.
        if warp_field is not None:
            # Warp answers in its INPUT's type where the resampler is asked for an output type, so
            # the blend's dtype is carried in rather than requested (pinned in
            # test_resample_transform.py).
            resampled = sitk.Warp(
                image if image.GetPixelID() == pixel_id else sitk.Cast(image, pixel_id),
                warp_field,
                interpolator[mode],
                size,
                *geometry,
                float(fill),
            )
        else:
            resampler.SetOutputPixelType(pixel_id)
            resampled = resampler.Execute(image)
        np.copyto(landing[channel], sitk.GetArrayViewFromImage(resampled), casting="unsafe")
    return result


@dataclass(frozen=True)
class _StoredMap:
    """What the plan keeps of a case's decoded stored transform: its bound, and whether the map IS
    the bound's affine part (every stage affine, folded exactly as the walk folds them).

    The decoded stages are not kept: a cohort of fields would stay resident and be serialized to
    every rank. They are decoded again where a region of their case is sampled
    (:meth:`Resample._stored_stages`), and a BSpline's for the plan to price a region by where it
    sends that region (:meth:`Resample._region_reach`).
    """

    bound: TransformBound
    affine: bool
    #: Whether a dense field member was priced as the identity rather than bounded. The plan cannot
    #: bound one from headers, so the run measures its window from the values it samples anyway.
    field: bool = False
    #: Whether the map holds a BSpline and no dense field: the plan then prices each region by where
    #: the spline actually sends it (:func:`~konfai.data.sampling.region_reach`), not by its whole range.
    spline: bool = False


#: The range of each channel, least then greatest, NaN left out, a B-spline on the faces grid is clipped to, as
#: scikit-image's resize clips it.
RANGE_KEYS = ("NanMinPerChannel", "NanMaxPerChannel")
#: The order :mod:`konfai.data.spline` reads each interpolation it serves at.
_SPLINE_ORDERS = {"bspline": 3, "linear": 1}
#: Why a resample through :mod:`konfai.data.spline` whose interpolation its input's dtype picks needs the whole volume.
_BY_DTYPE = (
    "the faces grid resamples this anisotropic case slice by slice with the interpolation its dtype picks, so this"
    " resample holds the case whole"
)


def _host_array(tensor: torch.Tensor) -> np.ndarray:
    """``tensor``'s values in NumPy on the host, for the routes that compute in NumPy: bfloat16, which NumPy has no
    type for, is read as float32 and cast back by the caller."""
    host = tensor.detach().cpu()
    return (host.float() if host.dtype == torch.bfloat16 else host).numpy()


def _stages_bytes(stages: SpatialStages) -> int:
    """What decoded stages hold: a dense field's values, an affine map next to nothing."""
    return sum(stage.values.nbytes for stage in stages if isinstance(stage, DisplacementStage))


#: How many times over a region's field window is materialized at once while the region is sampled.
#: Handing the field to ITK costs three: the values the read cached, the rank component images
#: encode_transform_stages builds from them, and the vector image sitk.Compose builds beside those
#: (konfai/utils/ITK.py, all live at the DisplacementFieldTransform call). Priced rather than probed: a run cut in its FIRST region has nothing
#: measured yet. Charged on every route, though only the host one goes through ITK: over-charging
#: costs a shorter region, under-charging costs the run.
_FIELD_WINDOW_COPIES = 3.0


class _DisplacementSource:
    """A displacement field on disk: where it is, how far it reaches, and how to read a region of it.

    :class:`Resample` is its one owner, so every refusal speaks as ``Resample`` and names
    ``field_group``, the argument the user declared.
    """

    def __init__(self, field: str | None, group: str | None) -> None:
        # A root of its own, or none: with no ``field`` path the fields are a GROUP of the run's own
        # dataset_filenames, one entry per case, beside the volumes they were solved on.
        self.dataset: Dataset | None = None
        if field is not None and str(field).strip():
            filename, _flag, file_format = split_path_spec(str(field), default_format="mha")
            self.dataset = Dataset(filename, file_format)
        elif group is None:
            raise TransformError(
                "'Resample' has neither a 'field' path nor a group to find the fields in.",
                "Name the store. Resample: {field: ./DVF:omezarr}: or, for fields stored beside"
                " the cases, the group they are in: Resample: {field_group: DVF}.",
            )
        self.group = group
        #: The run's own roots, handed over by the owner; only consulted when there is no path.
        self.roots: list[Dataset] = []
        self._probed: set[str] = set()

    @functools.cached_property
    def unreadable_header(self) -> str | None:
        """Why a field entry's HEADER does not open, or ``None`` when every one does: the plan's one
        probe of the group.

        An unreadable entry fails both routes on whichever case reaches it, so the group is scanned
        here, one entry at a time, before any case is chosen.
        """
        try:
            group = self.group_for(None)
            roots = [self.dataset] if self.dataset is not None else list(self.roots)
            for root in roots:
                for entry in root.get_names(group):
                    try:
                        root.get_infos(group, entry)
                    except CaseReadError as error:
                        # The dataset's own sentence names the entry, where it is and why.
                        return str(error.args[0])
                    except Exception as error:
                        return f"entry '{entry}' of '{group}': {type(error).__name__}: {error}"
        except Exception as error:  # an unreadable field dataset is a whole-volume answer, not a crash
            return f"{type(error).__name__}: {error}"
        return None

    def group_for(self, name: str | None) -> str:
        if self.group is not None:
            return self.group
        dataset = cast(Dataset, self.dataset)  # a source with no path was given a group to use
        groups = [str(group) for group in dataset.get_group()]
        if len(groups) == 1:
            return groups[0]
        where = f"the field for case '{name}'" if name is not None else "the fields"
        raise TransformError(
            f"'Resample' cannot tell which group of '{dataset.filename}' holds {where}: it has {len(groups)}.",
            "Name it: Resample: {field: ./DVF:omezarr, field_group: DVF}.",
        )

    def _root_for(self, name: str | None) -> Dataset:
        """The store this case's field is in: the declared one, or whichever run root holds it."""
        if self.dataset is not None:
            return self.dataset
        group = self.group_for(name)
        for root in self.roots:
            if name is None or root.is_dataset_exist(group, name):
                return root
        raise TransformError(
            f"'Resample' cannot find a field for case '{name}' in group '{group}' of"
            f" {', '.join(str(root.filename) for root in self.roots) or 'any dataset'}.",
            "A field declared by group alone is looked up beside the cases, one entry per case."
            " Give the store a path of its own instead: Resample: {field: ./DVF:omezarr}.",
        )

    def infos(self, name: str) -> tuple[list[int], Attribute]:
        """The field entry's shape and header, without reading a pixel of it."""
        return self._root_for(name).get_infos(self.group_for(name), name)

    def probe(self, name: str) -> None:
        """The case's own entry, proven present and readable: the per-case half of the scan.

        :meth:`unreadable_header` cannot know which cases the plan will ask for, so a missing entry
        would otherwise surface mid-run, after bytes are written. Memoized: one header read per case.
        """
        if name in self._probed:
            return
        try:
            self.infos(name)
        except TransformError:
            raise
        except Exception as error:
            raise TransformError(
                f"'Resample' cannot read the field header for case '{name}': {type(error).__name__}: {error}.",
                "Repair or re-write that entry, or drop the case with 'subset'.",
            ) from error
        self._probed.add(name)

    def read(self, name: str, region: tuple[slice, ...], channels: int, dtype: type = np.float64) -> torch.Tensor:
        data, _attributes = self._root_for(name).read_data_slice(self.group_for(name), name, (slice(None), *region))
        # ``dtype`` is a CEILING, as for a stored field (konfai.utils.ITK._displacement_stage): a
        # float32 field stays float32 under float64, which widens nothing and lets the region take
        # sitk.Warp; a float64 field narrows only under `precision: fast`.
        data = np.asarray(data)
        ceiling: np.dtype = np.dtype(dtype)
        held = data.dtype if data.dtype.kind == "f" and 4 <= data.dtype.itemsize <= ceiling.itemsize else ceiling
        field = torch.from_numpy(np.ascontiguousarray(data, dtype=held))
        if field.shape[0] != channels:
            raise TransformError(
                f"The field for case '{name}' has {field.shape[0]} component(s) where the case has"
                f" {channels} spatial axis/axes.",
                "A displacement field carries one component per spatial axis, component-first.",
            )
        return field


def _reached(region: Grid, stages: SpatialStages) -> WorldBox:
    """Where ``stages`` send ``region``'s pixels: walked along its faces once a displacement is among
    them (:func:`~konfai.data.sampling.walked_box`), exact through an affine alone."""
    if any(isinstance(stage, DisplacementStage) for stage in stages):
        return walked_box(region, stages)
    return bound_of(stages, region.rank).map_box(region.centres_box())


def _walk(
    sub_tensor: torch.Tensor,
    target: Grid,
    source: Grid,
    stages: SpatialStages,
    target_slices: tuple[slice, ...],
    region_starts: list[int],
    mode: str,
    fill: float | str,
    as_itk: bool = False,
) -> torch.Tensor:
    """One region through the torch walk: the device's route, and the host's where ITK's filter
    cannot answer as it answers for the whole grid. ``as_itk`` walks ITK's own index and blend
    (:func:`~konfai.data.sampling.scanline_index`), ``fill`` outside the source."""
    region = target.sub_grid(target_slices)
    shape = list(source.size_zyx)
    # The walk's coordinate tensor is float64 x rank: on a large region it dwarfs the gathered
    # payload (9 GB beside a 1 GB slab). Walking and gathering slab by slab bounds both under one
    # budget and changes no value: the row indices stay global to the region and the gather's
    # window and starts are the region's own.
    rows_total = int(region.size_zyx[0])
    rows = walk_rows(region, stages, sub_tensor.device)

    def walk(start: int, stop: int) -> torch.Tensor:
        if not as_itk:
            return source_index_rows(region, source, stages, sub_tensor.device, start, stop)
        first = int(target_slices[0].start)
        return scanline_index(
            target, source, (slice(first + start, first + stop), *target_slices[1:]), sub_tensor.device
        )

    if rows >= rows_total:
        coordinates = walk(0, rows_total) if as_itk else source_index(region, source, stages, sub_tensor.device)
        return gather(sub_tensor, coordinates, region_starts, shape, mode, fill, as_itk)
    # Each slab lands in the one output as it is gathered. Slabs held for a cat were a second
    # output resident at the join, on exactly the regions that are large against the budget.
    out = torch.empty(
        (int(sub_tensor.shape[0]), *(int(extent) for extent in region.size_zyx)),
        dtype=sub_tensor.dtype,
        device=sub_tensor.device,
    )
    for start in range(0, rows_total, rows):
        stop = min(rows_total, start + rows)
        coordinates = walk(start, stop)
        out[:, start:stop] = gather(sub_tensor, coordinates, region_starts, shape, mode, fill, as_itk)
        del coordinates
    return out


class Resample(TransformInverse):
    """Resample a case: onto another grid, through a stored map, or both, in one interpolation.

    **Which grid to write on**: at most one of:

    - nothing (the default): the case's own grid. The map moves the anatomy; the pixels stay put.
    - ``spacing``: the same field of view at another density, in physical order ``(x, y, z)``. A
      component left at ``0`` keeps its axis.
    - ``shape``: the same field of view at a given count, in array order ``(Z, Y, X)``. A component
      left at ``0`` keeps its axis. A spacing is geometry and a shape is an array extent, so each is
      written in its own convention.
    - ``reference``: the grid of a stored image, adopted whole: extent, spacing, origin, direction.
      ``'{case}'`` in the entry follows the case, so ``reference: '{case}', reference_group: DVF``
      lands every moved image on its own field's grid.

    **What map to write it through**: any of, composed in this order:

    - ``field``: a displacement field, read in world units at each TARGET pixel, on its own grid and
      spacing: a field solved at 120 um moves a volume stored at 30 um without being upsampled.
    - ``transforms``: transforms stored beside the cases (rigid, affine, BSpline, dense field, or a
      composite of them) mapping GROUP to whether to invert it. The LAST declared is applied first,
      which is SimpleITK's own composite order.

    Left out, the map is the identity and this is a change of grid and nothing else.

    ONE INTERPOLATION, ALWAYS. A grid change and a warp asked for together are composed into a single
    coordinate per target pixel and the source is read once, at the displaced point.

    ``interpolation`` is ``nearest``, ``linear`` (the default; a label dtype, ``uint8``, ``int64`` or
    ``bool``, defaults to ``nearest``) or ``cubic``: Keys' cubic convolution (Catmull-Rom, a = -1/2),
    interpolating and patch-local (four taps per axis, one extra pixel of streamed halo). It is NOT a
    prefiltered B-spline: ``bspline`` is, scipy's ``order=3`` (``mode='nearest'``), for a change of grid alone.
    Its prefilter recurses along whole lines but forgets where it started as ``0.268^n``, so a region reads
    ``konfai.data.spline.HALO`` pixels past its taps, and a value differs from the whole volume's by at most 16
    float64 ulps of the volume's largest magnitude or one float32 ulp of itself (a NaN past the window it does not
    see); clipped to its input's range (the faces grid), it needs that range per channel, which the plan measures
    before the regions are read.
    ``inverse_interpolation`` is the one the inverse reads with when it is not the forward's (an image
    resampled by B-spline whose logits are carried back linearly).
    ``nearest_even`` is a nearest neighbor whose exact half-pixel ties go to the even pixel, as
    torch's ``grid_sample`` picks; ``nearest`` takes ITK's, up.

    ``grid`` places a ``spacing`` grid by a rule (:class:`_RuleGrid`): ``konfai`` (the default, ``align``
    decides), ``faces`` (``round(s / s' * n)`` pixels, extents aligned; ``linear`` and ``bspline`` are
    scikit-image's ``resize`` orders 1 and 3, clipped to the input's range, and an axis whose spacing is over
    three times the finest is resampled apart, by nearest neighbor, judged on the grid read, then on the other;
    ``case_axis_first`` judges the case's first on the way back too), ``zoom`` (``scipy.ndimage.zoom`` with
    its corners aligned, the header's spacing ``s / (s / s')``), ``centers`` (pixel 0
    kept, ``round((n - 1) s / s' + 1)`` pixels), ``ceil`` (``ceil(n s / s')`` pixels of ``s'`` exactly, the lower
    outer faces aligned), ``ceil_nifti`` (the same with ``s`` as the case's NIfTI holds it in float32: lab2im's
    ``resample_volume``; with ``fill: edge``, its clamped samples) or ``floor``
    (``floor(n s / s')`` pixels, placed as ``ceil``'s: torch's ``interpolate(scale_factor=s / s')``, with
    ``fill: edge``). ``scale`` names the density as ``spacing`` does, by how many times the case's it is on each
    axis, in array order as a ``shape``: on grid ``konfai``, torch's ``interpolate(size=floor(n * scale))``.
    ``tolerance`` keeps the grid of a case whose spacing is that close to the one asked for on every axis: it is
    neither resampled nor filtered (``mri_synthseg``'s 0.05 mm).

    IT STREAMS, and what a region reads is known before a pixel of the SOURCE is touched. A rigid or
    affine map is an exact affine. A BSpline and a dense field are values on a grid read through a
    non-negative kernel that sums to one, so the sup-norm of those values bounds the displacement at
    every point. A field on disk is read region by region, and the sup of the values just read bounds
    that region's pull, so each slab pays exactly the halo ITS displacements require. The plan prices
    the reads as if the field were zero, and says so.

    ``align`` decides where a ``spacing`` or a ``shape`` grid SITS: ``extent`` keeps the field of
    view (the outer faces coincide), ``origin`` keeps pixel zero's center where it is. A
    ``reference`` states its own placement and ignores this.

    WHAT IT REFUSES, rather than resample from a window it cannot size or in a space it does not have:

    - a case whose header carries no ``Origin``/``Spacing``/``Direction`` when the answer needs
      physical space (a reference, a stored transform, a field). A plain ``spacing``/``shape``
      resample does not: with no geometry a world coordinate IS an index, and the ratio is the map;
    - a transform type that decomposes into no bounded map, naming the type;
    - ``invert: true`` on anything but a rigid or affine map: inverting a spline or a field is a
      dense solve over the whole grid, and a field solved per region is not the restriction of the
      field solved once. Store the inverse instead;
    - a case that does not meet the target grid anywhere, judged THROUGH the declared map so a
      stored rigid bridging two scanner frames is not mistaken for disjointness.

    A refusal the whole-volume path can serve (a case with no geometry, an unreadable entry in the
    field group) declares ``WHOLE_VOLUME`` with its reason and the run proceeds assembled. One that
    no route can serve refuses as the plan is built, before a byte is written. A case reaching only
    PART of the target grid is legal and common (the rest takes ``fill``), and the plan prints how
    much of the grid it covers. ``fill: edge`` gives it the volume's edge pixel instead, each sample clamped to
    the volume.

    ``antialias`` filters a downsampling as a library does (:mod:`~konfai.data.transform.antialias`):
    ``triangle`` is torchvision's ``Resize(antialias=True)`` and PIL's bilinear resize (a 2D image onto a
    ``shape``, linearly, no map) and reads the whole image, ``gaussian`` is scikit-image's
    ``resize(anti_aliasing=True)``, a Gaussian run before the resample, whose width follows the scale: a region reads that
    much further (a B-spline's, the whole volume), and which reads past the volume what ``antialias_border`` says
    (``mirror`` as scikit-image, ``reflect``, ``nearest`` or ``constant``: zeros). ``antialias_sigma`` sets its width
    as lab2im does, that many pixels of the grid written along each axis the resample does not refine (0.25), in
    place of scikit-image's. The inverse, an enlargement, is not filtered, and reads outside the grid
    ``inverse_fill`` when it is not ``fill``.
    """

    working_multiple = 6.5  # the sampling grid, the taps, and the widening a stored integer forces

    def __init__(
        self,
        spacing: list[float] | None = None,
        shape: list[int] | None = None,
        reference: str | None = None,
        reference_group: str | None = None,
        reference_dataset: str | None = None,
        transforms: dict[str, bool] | None = None,
        field: str | None = None,
        field_group: str | None = None,
        align: str = "extent",
        interpolation: str | None = None,
        fill: float | str = 0.0,
        inverse: bool = True,
        precision: str = "exact",
        grid: str = "konfai",
        inverse_interpolation: str | None = None,
        antialias: str | None = None,
        inverse_fill: float | str | None = None,
        antialias_border: str = "mirror",
        antialias_sigma: float = 0.0,
        tolerance: float = 0.0,
        scale: list[float] | None = None,
        case_axis_first: bool = False,
    ) -> None:
        super().__init__(inverse)
        if case_axis_first and grid != "faces":
            raise TransformError(
                f"'Resample' was given case_axis_first on grid '{grid}'.",
                "Only grid: faces resamples an axis apart: ask for it, or drop case_axis_first.",
            )
        self.case_axis_first = case_axis_first
        self.antialias = _antialias_mode(antialias, interpolation, shape, transforms, field, field_group, align)
        self.antialias_border = checked_border("Resample", antialias_border)
        self.antialias_sigma = float(antialias_sigma)
        if not 0.0 <= self.antialias_sigma < math.inf:
            raise TransformError(
                f"'Resample' was given antialias_sigma={antialias_sigma}.",
                "A width is a finite number of pixels, 0 (the extents' own) or more.",
            )
        if self.antialias != "gaussian" and (self.antialias_sigma or antialias_border != "mirror"):
            raise TransformError(
                "'Resample' was given an antialias_border or an antialias_sigma and no Gaussian to run.",
                "Both describe antialias: gaussian: ask for it, or drop them.",
            )
        if tolerance and spacing is None:
            raise TransformError(
                "'Resample' was given a tolerance and no spacing.",
                "tolerance keeps the grid of a case that close to the spacing asked for: give a spacing, or drop it.",
            )
        for stated in (fill, inverse_fill):
            if isinstance(stated, str) and stated != "edge":
                raise TransformError(
                    f"'Resample' has an unknown fill '{stated}'.",
                    "Give a number, or 'edge' for the volume's edge pixel past it.",
                )
        for stated in (interpolation, inverse_interpolation):
            if stated is not None and stated not in INTERPOLATIONS:
                raise TransformError(
                    f"'Resample' has an unknown interpolation '{stated}'.",
                    "Use 'linear' for an image, 'nearest' for a label map, 'cubic' (Keys/Catmull-Rom)"
                    " for a sharper image blend, 'bspline' for scipy's prefiltered cubic B-spline, or"
                    " 'nearest_even' for a nearest neighbor whose ties go to the even pixel (torch's"
                    " grid_sample). Left unset, uint8, int64 and bool are taken for a label map"
                    " and everything else is interpolated linearly.",
                )
        if precision not in ("exact", "fast"):
            raise TransformError(
                f"'Resample' has an unknown precision '{precision}'.",
                "'exact' (the default) walks coordinates in float64, as sitk.Resample does."
                " 'fast' lets the device walk in float32: half the bytes and about"
                " twice the rows per slab, at ~|world|/2^24 of coordinate error -- for INTENSITY"
                " resamples only. On the host it holds a stored field at float32 and applies it"
                " with sitk.Warp instead of a float64 transform, which for a field STORED in"
                " float32 is the same answer to the bit and half the field's memory."
                " A nearest pick that lands within that band of a pixel boundary picks the other"
                " pixel, so a label map must stay 'exact'.",
            )
        self.precision = precision
        self.interpolation = interpolation
        #: The interpolation the inverse reads with, when it is not the forward's: an image resampled by B-spline
        #: whose logits are carried back linearly.
        self.inverse_interpolation = inverse_interpolation
        self.fill_value = _fill_value(fill)
        #: What the inverse reads outside the grid: ``fill`` unless ``inverse_fill`` says otherwise.
        self.inverse_fill = self.fill_value if inverse_fill is None else _fill_value(inverse_fill)
        self._target = self._target_from(
            spacing, shape, reference, reference_group, reference_dataset, align, grid, float(tolerance), scale
        )
        self.grid = grid
        mapped = transforms is not None or (field is not None and str(field).strip()) or field_group is not None
        self.reads_input_only = not mapped and reference is None and reference_group is None
        if mapped and ("bspline" in (interpolation, inverse_interpolation) or grid == "faces"):
            # Both run through konfai.data.spline (the faces grid resamples an anisotropic axis apart), on the
            # source's own axes: a map there would be dropped without a word.
            raise TransformError(
                "'Resample' resamples through a map with 'bspline' or on the faces grid, whose spline route runs on"
                " the source's own axes.",
                "Use either for a change of grid alone (spacing or shape), or grid konfai through a map.",
            )
        if "bspline" in (interpolation, inverse_interpolation):
            placed_by_zoom = grid in ("faces", "zoom") or (grid == "konfai" and align == "extent")
            if not isinstance(self._target, _DerivedGrid) or not placed_by_zoom:
                raise TransformError(
                    "'Resample' interpolates 'bspline' onto a grid scipy's zoom does not place.",
                    "'bspline' needs a spacing or a shape, with grid konfai (align: extent), faces or zoom.",
                )
        if transforms is not None and not transforms:
            raise TransformError(
                "'Resample' was given an empty 'transforms'.",
                "Name a group and say whether to invert it (transforms: {reg: false}) or drop the"
                " argument: without it the map is the identity and this is a change of grid alone.",
            )
        self.transforms = transforms
        declared = (field is not None and str(field).strip()) or field_group is not None
        self.displacement: _DisplacementSource | None = _DisplacementSource(field, field_group) if declared else None
        #: Per case: the grid its own header describes, recorded where that header is in hand
        #: (transform_shape, called for every case). A region read hands back the REGION's Origin, so
        #: a grid rebuilt from a streamed region would place the case by the corner of a slab.
        self._grids: dict[str, Grid] = {}
        #: Per case: the geometry keys its header did not carry (see :meth:`Grid.from_header`).
        self._assumed: dict[str, frozenset[str]] = {}
        #: Per case: the target grid and the pricing bound, each beside the objects it was built from.
        #: A sizer prices hundreds of windows per case through them; a case recorded again is a new
        #: source grid, which the identity check sees.
        self._targets: dict[str, tuple[Grid, Grid]] = {}
        self._bounds: dict[str, tuple[Grid, _StoredMap | None, TransformBound]] = {}
        #: Per case: the source grid its coverage was last found non-empty on.
        self._covering: dict[str, Grid] = {}
        #: Per case: what the plan keeps of its stored map (see :class:`_StoredMap`).
        self._maps: dict[str, _StoredMap] = {}
        #: The decoded stages of the last cases sampled, most recent last, within
        #: ``stored_stage_bytes``. Not pickled. Keyed on (case, box): a field read for one region
        #: answers for that region alone.
        self._stored: OrderedDict[tuple, SpatialStages] = OrderedDict()
        #: The headers' stages of the last cases priced with a BSpline, most recent last, within
        #: ``priced_stage_slots``. Not pickled: what crosses to a rank does not grow with the cohort.
        self._priced: OrderedDict[str, SpatialStages] = OrderedDict()
        #: The last field window read, kept for the sampler: sizing a region's source window reads
        #: the very field slab the sampler needs next, so one slot makes the two one read.
        self._field_window: tuple[str, object, DisplacementStage] | None = None
        # ITK's input image on the host route, filled in place from one region to the next.
        self._sitk_input = _SitkInput()
        self._refusal: str | None = None
        self._probed = -1  # how many cases the probe judged; none yet, and the group's fields not either
        #: Per case: the grid its outputs go back onto when that is not the grid it was read on (a coarsening
        #: resample reading a store from a coarser pyramid level, see ``coarsened``).
        self._native: dict[str, Grid] = {}

    @classmethod
    def coarsened(cls, max_voxels: int) -> "Resample":
        """A resample onto each case's own grid coarsened to at most ``max_voxels`` (``_VoxelBudgetGrid``), inverted
        back onto the case's grid: linear, or nearest for a label dtype."""
        stage = cls()
        stage._target = _VoxelBudgetGrid(max_voxels)
        return stage

    @property
    def coarsening(self) -> int | None:
        """The pixel budget of a ``coarsened`` resample, None for any other."""
        return self._target.max_voxels if isinstance(self._target, _VoxelBudgetGrid) else None

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_stored"] = OrderedDict()
        state["_priced"] = OrderedDict()
        state["_field_window"] = None
        state["_sitk_input"] = _SitkInput()
        return state

    #: Bytes of decoded stages kept across cases: the affine maps of a whole cohort and the dense
    #: fields of the last two or three, so a fold reading N members per region does not decode one
    #: per region.
    stored_stage_bytes = 512 << 20
    #: Region-keyed entries kept at once: an all-affine map prices zero bytes and would never evict.
    stored_stage_slots = 64
    #: Cases whose headers' stages the plan keeps for pricing regions: a plan prices one case's
    #: windows after another, so a few are enough, and the rest decode again on demand.
    priced_stage_slots = 8

    @staticmethod
    def _target_from(
        spacing: list[float] | None,
        shape: list[int] | None,
        reference: str | None,
        reference_group: str | None,
        reference_dataset: str | None,
        align: str,
        grid: str = "konfai",
        tolerance: float = 0.0,
        scale: list[float] | None = None,
    ) -> _TargetGrid:
        given = (("spacing", spacing), ("scale", scale), ("shape", shape), ("reference", reference))
        named = [name for name, value in given if value]
        if len(named) > 1:
            raise TransformError(
                f"'Resample' was given {' and '.join(named)}, each a way to name the target grid.",
                "A resample writes on one grid: give its density (spacing, or scale: how many times the case's),"
                " its extent (shape) or the image whose grid to adopt (reference): and only one of them.",
            )
        if reference and not str(reference).strip():
            raise TransformError(
                "'Resample' was given a blank reference.",
                "Name the entry whose grid to adopt: Resample: {reference: 822174, reference_group: Volume}.",
            )
        if align not in ("extent", "origin"):
            raise TransformError(
                f"'Resample' has an unknown align '{align}'.",
                "Use align: extent to keep the field of view (the outer faces coincide, which is what"
                " KonfAI has always done) or align: origin to keep pixel zero's center where it is.",
            )
        if grid != "konfai":
            if grid not in GRID_RULES:
                raise TransformError(
                    f"'Resample' has an unknown grid '{grid}'.",
                    "Use grid: konfai (the default: align decides where it sits) or " + ", ".join(GRID_RULES) + ".",
                )
            if spacing is None and (scale is None or grid == "faces"):
                raise TransformError(
                    f"'Resample' places a grid by {grid}'s rule and names no spacing.",
                    f"grid: {grid} counts its pixels from a spacing{'' if grid == 'faces' else ' or a scale'}: give one,"
                    " or leave grid at konfai.",
                )
            return _RuleGrid(spacing, grid, tolerance, scale)
        if reference:
            return _ReferenceGrid(reference, reference_group, reference_dataset)
        if spacing is not None or shape is not None or scale is not None:
            return _DerivedGrid(spacing, shape, align, tolerance, scale)
        if reference_group is not None or reference_dataset is not None:
            raise TransformError(
                "'Resample' was told where to find a reference but not which one.",
                "Name the entry whose grid to adopt: Resample: {reference: 822174, reference_group: Volume}.",
            )
        return _OwnGrid()

    def set_datasets(self, datasets: list[Dataset]) -> None:
        super().set_datasets(datasets)
        self._target.set_datasets(datasets)
        # A field declared by group alone lives beside the cases, so it looks in the same roots.
        if self.displacement is not None:
            self.displacement.roots = list(datasets)

    # ------------------------------------------------------------------ the two grids

    @property
    def _needs(self) -> frozenset[str]:
        """The geometry keys this configuration cannot be answered without.

        A stored map or a reference grid needs all three; a change of density needs the density it
        starts from; a change of extent needs nothing at all.
        """
        if self.transforms is not None or self.displacement is not None:
            return frozenset(_GEOMETRY_KEYS)
        return self._target.needs

    def _record(self, name: str, shape: list[int], cache_attribute: Attribute) -> Grid:
        """The case's own grid, remembered under its name, with what its header left unsaid."""
        where = f"case '{name}'" if name else "the case"
        grid, missing = Grid.from_header(list(shape), cache_attribute, where)
        # Every plan records the case again: the same header keeps its grid, so what was derived from
        # that grid (the target, the bound, the coverage) is not derived again. A header that left a
        # key unsaid is another header, whatever grid it is read as.
        held = self._grids.get(name)
        kept = held is not None and held.same_as(grid) and self._assumed.get(name) == missing
        self._assumed[name] = missing
        if not kept:
            self._grids[name] = grid
        return self._grids[name]

    def _source_grid(self, name: str) -> Grid:
        grid = self._grids.get(name)
        if grid is None:
            raise TransformError(
                f"'Resample' was asked for a region of case '{name}' before its grid was established.",
                "This is a bug if it was reached: transform_shape records the grid of every case as"
                " its manager is built, and a region is only ever streamed afterwards.",
            )
        return grid

    def _target_of(self, name: str) -> tuple[Grid, Grid]:
        """``(source, target)``: needs only what BUILDING the target grid needs.

        Split from :meth:`_grids_of`: the output SHAPE of a warp on the case's own grid is the case's
        own shape, knowable with no geometry, while SAMPLING it is not.
        """
        return self._placed(name, self._target.needs)

    def _placed(self, name: str, needs: frozenset[str]) -> tuple[Grid, Grid]:
        """``(source, target)``, refused when the case's header lacks one of ``needs``."""
        source = self._source_grid(name)
        absent = self._assumed.get(name, frozenset())
        lacking = [key for key in _GEOMETRY_KEYS if key in absent and key in needs]
        if lacking:
            raise TransformError(
                f"'Resample' needs the geometry of case '{name}' to resample it onto"
                f" {self._target.describe()}, and its header carries no {', '.join(lacking)}.",
                "A density is meaningless without the density it starts from, and another grid or a stored map"
                " happens in physical space: without an origin, a spacing and a direction there is no space to do it"
                " in. Use a source whose geometry is readable (mha, nii, h5, or an OME-Zarr written by KonfAI).",
            )
        return source, self._target.of(source, name)

    def slab_height_sensitive(self, name: str) -> bool:
        """Whether this case's streamed values can depend on the slab height: only a map that does
        not factorize (a rotation, a displacement field) interpolates through per-pixel coordinates
        whose float rounding differs with where the region starts, and a change of grid with no map
        factorizes or is walked as ITK walks the whole grid (``scanline_map``). True when the headers
        cannot settle it."""
        try:
            source, target = self._grids_of(name)
            if self.displacement is not None:
                return True
            stages: SpatialStages = ()
            if self.transforms is not None:
                # From the plan's record, no decode: an all-affine map IS the bound's affine part,
                # folded as the walk folds it, so the separable test answers what the run's will.
                stored = self._stored_map(name)
                if not stored.affine:
                    return True
                stages = (AffineStage(stored.bound.affine),)
            walked_as_itk = self.interpolation not in ("cubic", "nearest_even") and scanline_map(target, source, stages)
            return separable_source_index(target, source, stages, torch.device("cpu")) is None and not walked_as_itk
        except Exception:  # nosec B110 - a map this cannot read is priced as the general path
            return True

    def _grids_of(self, name: str) -> tuple[Grid, Grid]:
        source = self._source_grid(name)
        held = self._targets.get(name)
        if held is not None and held[0] is source:
            return held
        grids = self._targets[name] = self._placed(name, self._needs)
        return grids

    # ------------------------------------------------------------------ the map

    def _stored_stages(self, name: str, region: Grid, before: SpatialStages = ()) -> SpatialStages:
        """This case's stored transforms, decoded and composed, in application order.

        The last cases' stages are held, most recent last, within ``stored_stage_bytes``.

        KEYED ON THE REGION: a field read for one region answers for that region and no other, so a
        second region asking with the same case name would sample outside the first one's window and
        take the border value silently. ``before`` is what runs ahead of them, the region's own.
        """
        key = (name, tuple(region.size_zyx), tuple(np.ravel(region.origin_xyz)))
        stages = self._stored.pop(key, None)
        if stages is None:
            stages = self._decode_stored(name, region, before)
        self._stored[key] = stages
        held = sum(_stages_bytes(kept) for kept in self._stored.values())
        while len(self._stored) > 1 and (held > self.stored_stage_bytes or len(self._stored) > self.stored_stage_slots):
            held -= _stages_bytes(self._stored.popitem(last=False)[1])
        return stages

    def _stored_map(self, name: str) -> _StoredMap:
        """The plan's record of this case's stored map, decoded once and kept without its stages."""
        stored = self._maps.get(name)
        if stored is None:
            rank = self._source_grid(name).rank
            # A stack's members are maps of their own: the first stands for them (a member's view, inside one, finds
            # no stack). HEADERS ONLY, always: a cached region's stages are that region's, not the case's.
            # What comes back is the affine part, exact, with any dense field standing as the
            # identity, which is the price the declared route puts on its field.
            stacked, members = stacked_groups(self, cast("dict[str, bool]", self.transforms), name)
            with as_member(self, stacked, 0) if members else nullcontext():
                priced = self._decode_stored(name, headers_only=True)
                # Whether any member of the stored map is a dense field: asked rather than counted, one entry
                # decoding to several stages.
                has_field = bool(self._stored_field_headers(name))
            # A BSpline decodes to an order-3 stage on its coefficients; a dense field read as a
            # transform to an order-1 one, whose windows are measured from its values at run time.
            displacements = [stage for stage in priced if isinstance(stage, DisplacementStage)]
            spline = bool(displacements) and not has_field and all(stage.order == 3 for stage in displacements)
            stored = self._maps[name] = _StoredMap(
                bound_of(priced, rank),
                not has_field and all(isinstance(stage, AffineStage) for stage in priced),
                field=has_field,
                spline=spline,
            )
            if spline:
                self._keep_priced(name, priced)
        return stored

    def _keep_priced(self, name: str, stages: SpatialStages) -> SpatialStages:
        self._priced.pop(name, None)
        self._priced[name] = stages
        while len(self._priced) > self.priced_stage_slots:
            self._priced.popitem(last=False)
        return stages

    def _region_reach(self, name: str, region: Grid) -> WorldBox:
        """Where the PLAN prices one target region's reads: through a map holding a BSpline, the
        region's box carried stage by stage as ngff-zarr bounds a block (:func:`region_reach`), so
        a coefficient far from the region does not widen its window; through any other map, the
        case's bound (:meth:`_pricing_bound`). Both hold every point the run samples there."""
        if self.transforms is None or not self._stored_map(name).spline:
            return self._pricing_bound(name).map_box(region.world_box())
        stages = self._keep_priced(name, self._priced.get(name) or self._decode_stored(name, headers_only=True))
        return region_reach(region, stages)

    def _stored_field_headers(self, name: str) -> list[tuple[list[int], Attribute]]:
        """The shape and header of every dense-field member of this case's stored map."""
        fields = []
        for group in cast("dict[str, bool]", self.transforms or {}):
            for dataset in self.datasets:
                if not dataset.is_dataset_exist(group, name):
                    continue
                if getattr(dataset, "read_data", None) is None:
                    break  # a transform-only store serves no field
                shape, header = dataset.get_infos(group, name)
                if is_displacement_entry(shape, header):
                    fields.append((shape, header))
                break
        return fields

    def _decode_stored(
        self, name: str, region: Grid | None = None, before: SpatialStages = (), headers_only: bool = False
    ) -> SpatialStages:
        """This case's stored transforms read and decoded, application order, nothing kept.

        ``region`` is the target region the map will be evaluated over, sent through ``before`` and
        the members already decoded, so each one is read on the box IT sees: a field applied second
        is evaluated where the first sent the points. Without a region the whole entry is read.
        ``headers_only`` is the plan's read: a dense field member decodes to no stage, the identity,
        and its values are never touched.
        """
        from konfai.utils.ITK import invert_stages, read_transform_stages

        _require_simpleitk()
        rank = self._source_grid(name).rank
        stages: list[AffineStage | DisplacementStage] = []
        # Reversed: a CompositeTransform applies its members last-first, and decoding normalizes
        # each member to application order, so the declared list is reversed here to mean the same.
        for group in reversed(list(cast("dict[str, bool]", self.transforms))):
            invert = self.transforms[group] if self.transforms else False
            dataset = self.dataset_holding(group, name)
            if dataset is None:
                raise TransformError(
                    f"'Resample' found no transform for case '{name}' in group '{group}'.",
                    "Every case needs an entry in every group named under 'transforms:'. Check the"
                    " group name, or drop the cases that have no transform with 'subset'.",
                )
            # A dense field is read where the EFFECTIVE stages so far, after any inversion, send the
            # region; asked only of such a member, since nothing else reads by region.
            box = None if region is None else functools.partial(_reached, region, (*before, *stages))
            decoded = read_transform_stages(dataset, group, name, box, headers_only, self._field_dtype)
            if invert:
                inverted = invert_stages(decoded, rank)
                if inverted is None:
                    raise TransformError(
                        f"'Resample' cannot invert group '{group}' for case '{name}': it is not a rigid or affine map.",
                        "Inverting a spline or a displacement field is a dense solve over the whole"
                        " grid, and a field solved per region is not the restriction of the field"
                        f" solved once. Store the inverse field instead, or set '{group}: false' and"
                        " invert it where it is written.",
                    )
                decoded = inverted
            stages.extend(decoded)
        return tuple(stages)

    def _field_stage(self, name: str, region: Grid) -> DisplacementStage:
        """The declared field over ``region``, read on its own grid and no wider: once.

        The field is evaluated at the TARGET's world points, so the window it needs is that region's
        own world box, no halo whatever the displacement. What the halo sizes is the SOURCE read,
        answered from these very values (:meth:`measured_region_source`): memoized here so sizing
        and sampling share one read.
        """
        key = (tuple(int(extent) for extent in region.size_zyx), tuple(float(v) for v in np.ravel(region.origin_xyz)))
        cached = self._field_window
        if cached is not None and cached[0] == name and cached[1] == key:
            return cached[2]
        source = cast("_DisplacementSource", self.displacement)
        shape, attribute = source.infos(name)
        spatial = [int(extent) for extent in shape[1:]]
        grid = Grid.of(spatial, attribute, f"the field for case '{name}'")
        window = grid.node_window(region.centres_box())
        values = source.read(name, window, len(spatial), self._field_dtype)
        stage = DisplacementStage(grid.sub_grid(window), values.numpy(), order=1)
        self._field_window = (name, key, stage)
        return stage

    def stream_abort(self, name: str) -> None:
        for key in [key for key in self._stored if key[0] == name]:
            self._stored.pop(key, None)
        if self._field_window is not None and self._field_window[0] == name:
            self._field_window = None
        self._sitk_input.drop()

    def _stages(self, name: str, region: Grid) -> SpatialStages:
        """The whole map over one target region, in application order, each stage read on the box
        the stages before it send that region to."""
        stages: list[AffineStage | DisplacementStage] = []
        if self.displacement is not None:
            stages.append(self._field_stage(name, region))
        if self.transforms is not None:
            stages.extend(self._stored_stages(name, region, tuple(stages)))
        return tuple(stages)

    def _pricing_bound(self, name: str) -> TransformBound:
        """The map's bound as the PLAN prices it: headers and declarations, never a pixel.

        A field prices as zero displacement, declared or stored: nothing bounds one from headers.
        The run never trusts this window, since a field's regions are sized from the values it reads
        (:meth:`measured_region_source`), so the optimism costs estimate accuracy, not bytes. What is
        left is the affine part, which is exact.
        """
        source = self._source_grid(name)
        stored = self._stored_map(name) if self.transforms is not None else None
        held = self._bounds.get(name)
        if held is not None and held[0] is source and held[1] is stored:
            return held[2]
        folded = TransformBound.exact(AffineMap.identity(source.rank))
        if stored is not None:
            folded = stored.bound.after(folded)
        self._bounds[name] = (source, stored, folded)
        return folded

    # ------------------------------------------------------------------ the contract

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        del group_src
        self._record(name, [int(extent) for extent in shape], cache_attribute)
        _source, target = self._target_of(name)
        if name:
            self._require_runnable(name)
            self._refuse_if_disjoint(name)
        return [int(extent) for extent in target.size_zyx]

    def _require_runnable(self, name: str) -> None:
        """Refuse AT PLAN TIME a map neither route can apply.

        A refusal the whole-volume path can serve (a case with no geometry) stays a locality answer
        and the run proceeds assembled. A stored transform that cannot be decoded, read or inverted
        fails both paths, so declaring WHOLE_VOLUME for it would print a plan the run contradicts by
        dying per case. ``transform_shape`` runs for every case as the plan is built.
        """
        if self.displacement is not None:
            self.displacement.probe(name)
        if self.transforms is None:
            return
        try:
            self._stored_map(name)
        except TransformError:
            raise
        except Exception as error:  # a corrupt store fails both routes; name the case and the cure
            raise TransformError(
                f"'Resample' cannot read the map for case '{name}', so no route can apply it:"
                f" {type(error).__name__}: {error}.",
                "Check the group names under 'transforms:' and that every case has an entry in each.",
            ) from error

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        if self.antialias == "triangle":
            return PatchLocality(LocalityKind.WHOLE_VOLUME, reason="a triangle antialiasing reads the whole image")
        # The geometry is judged on the attribute in hand, the case's own header: one case of a
        # group may lack an Origin while the rest have one. A config-time probe hands over an empty
        # header, which reads as a case with none.
        lacking = [key for key in _GEOMETRY_KEYS if key in self._needs and key not in cache_attribute]
        if lacking:
            return PatchLocality(
                LocalityKind.WHOLE_VOLUME,
                reason=(
                    f"resampling onto {self._target.describe()} happens in physical space and this"
                    f" case carries no {', '.join(lacking)}. Use a source whose geometry is readable"
                    " (mha, nii, h5, or an OME-Zarr written by KonfAI)"
                ),
            )
        spline = self._spline_locality(cache_attribute)
        if spline is not None and self.antialias is not None:
            return PatchLocality(LocalityKind.WHOLE_VOLUME, reason="a spline reads the antialiased image whole")
        if spline is not None:
            return spline
        if self._refusal is None and self._probed < len(self._grids):
            self._refusal = self._probe_cohort()
            self._probed = len(self._grids)
        if self._refusal is not None:
            return PatchLocality(LocalityKind.WHOLE_VOLUME, reason=self._refusal)
        return PatchLocality(LocalityKind.REGRID)

    def _probe_cohort(self) -> str | None:
        """Whether every case this stage will see is boundable, or the sentence saying which is not.

        The COHORT's answer, not one case's: a locality is declared once for the stage, so a group
        whose entries are not uniformly decodable falls back for all of them. Exceptions become a
        reason: a raise here would take the run down instead of costing it the whole-volume path.
        The GEOMETRY is per case, read by :meth:`patch_locality` off the header it is handed.
        """
        if self.transforms is not None and sitk is None:
            return (
                "SimpleITK is not installed, and a stored transform is applied in physical space by"
                " it. Install it (pip install konfai[itk]) to stream this stage"
            )
        # The field group's HEADERS are the cohort's business here: an unreadable entry anywhere
        # under it fails both routes. A field that merely records no bound streams: its windows are
        # sized from the values the run reads (measured_region_source).
        if self.displacement is not None and self._probed < 0:
            unreadable = self.displacement.unreadable_header
            if unreadable is not None:
                return (
                    f"a field header could not be read ({unreadable.rstrip('.')}), so what any region"
                    " of the field must pull is unknown. Check the field store: one unreadable entry"
                    " anywhere under it falls the whole group back"
                )
        for name in list(self._grids)[max(self._probed, 0) :]:
            try:
                if stacked_groups(self, self.transforms or {}, name)[1]:
                    return (
                        f"case '{name}' is resampled through a stacked transform (an ensemble's members), one member"
                        " at a time over the whole volume"
                    )
                self._pricing_bound(name)
            except TransformError as error:
                # Both halves of the refusal: the first says what is wrong, the second what to
                # change. A plan line carrying only the first tells the reader nothing to do.
                return " ".join(str(part).strip() for part in error.args if part)
            except Exception as error:  # an unreadable transform is a whole-volume answer, not a crash
                return (
                    f"the map for case '{name}' could not be read ({type(error).__name__}: {error}), so"
                    " what it does to a region is unknown. Check the group names under"
                    " 'transforms:'/'field:' and that every case has an entry in each"
                )
        return None

    def stream_region_source(
        self, name: str, target_slices: tuple[slice, ...], source_spatial_shape: list[int], cache_attribute: Attribute
    ) -> list[slice]:
        del source_spatial_shape, cache_attribute
        source, target = self._grids_of(name)
        route = self._spline_route(source, target, name, forward=True)
        if route is not None:
            return window_of(list(source.size_zyx), target.size_zyx, tuple(target_slices), *route)
        return self._filtered_from(
            name, source.index_window(self._region_reach(name, target.sub_grid(tuple(target_slices))), self._tap_margin)
        )

    def _sigmas(self, name: str) -> list[float]:
        """The Gaussian run before the resample, per axis: scikit-image's, of the two extents; with
        ``antialias_sigma``, that many pixels of the grid written along each axis it does not refine (lab2im's), and
        none for a case that keeps its grid."""
        source, target = self._grids_of(name)
        if not self.antialias_sigma:
            return gaussian_sigmas(*([int(extent) for extent in grid.size_zyx] for grid in (source, target)))
        if self._target.keeps(source, name):
            return [0.0] * source.rank
        finer = source.spacing_xyz[::-1] / target.spacing_xyz[::-1]
        return [self.antialias_sigma / float(f) if f <= 1 else 0.0 for f in finer]

    def _filtered_from(self, name: str, window: Sequence[slice]) -> list[slice]:
        """What ``window`` of the case, antialiased, is filtered from."""
        if self.antialias != "gaussian":
            return list(window)
        source, _ = self._grids_of(name)
        reach = [gaussian_radius(sigma) for sigma in self._sigmas(name)]
        return [
            slice(max(0, side.start - r), min(int(extent), side.stop + r))
            for side, r, extent in zip(window, reach, source.size_zyx, strict=True)
        ]

    @property
    def measures_at_run(self) -> bool:
        """Whether the run sizes this stage's windows from the data it reads: any field at all.

        Declared or stored: both are priced as the identity by the plan, so both need the run to say
        where they actually reach. An affine-only ``transforms`` is not one of them: its bound is
        exact from the coefficients. Read off the plan's own records, which ``transform_shape`` fills
        for every case.
        """
        return self.displacement is not None or any(stored.field for stored in self._maps.values())

    def case_working_multiple(self, name: str) -> float:
        """The sampling grid, plus the field windows this case's region holds beside it.

        A region's field window is its own world box on the FIELD's grid, no halo whatever the
        displacement, so its size relative to the region is a ratio of pixel densities and both are
        in the headers. A field solved on the case's own grid costs three volumes-worth beside the
        three the sampling grid costs; one solved four times coarser per axis costs a sixteenth of
        that. A dense field stored under ``transforms`` is read on its region's box and handed to ITK
        as a declared one is, so it costs the same. Answered from headers alone; a case whose grids
        are not both known answers the class's figure.
        """
        base = float(self.working_multiple)
        # NOT the general walk. A map that does not factorize is walked coordinate by coordinate in
        # float64 and holds 21.4 to 21.6 volumes-worth where a separable one holds 0.19 to 2.85, but
        # that walk slabs ITSELF against the declared budget (konfai.data.sampling), so it is bounded
        # whatever the region is.
        if self.displacement is None and self.transforms is None:
            return base
        try:
            _source, target = self._grids_of(name)
            fields = [] if self.displacement is None else [self.displacement.infos(name)]
            if self.transforms is not None:
                fields.extend(self._stored_field_headers(name))
            target_voxel = float(np.prod(np.abs(np.asarray(target.spacing_xyz, dtype=np.float64))))
            # Components times the field's pixels per target pixel, per field.
            windows = []
            for shape, attribute in fields:
                field = Grid.of([int(extent) for extent in shape[1:]], attribute, f"the field for case '{name}'")
                field_voxel = float(np.prod(np.abs(np.asarray(field.spacing_xyz, dtype=np.float64))))
                if field_voxel <= 0.0:
                    return base
                windows.append(max(1, int(shape[0])) * target_voxel / field_voxel)
        except Exception:
            # Headers this stage has not met yet, or a field group it cannot resolve: the class's
            # figure is the honest answer, and the region sizing already treats it as a floor.
            return base
        # In the PLAN'S currency, which counts a volume at CASE_ELEMENT_BYTES: a field window is
        # charged at the ceiling its values are held at (float64 unless precision is fast), so each
        # of its components weighs two of the plan's volumes, not one.
        from konfai.data.patching.budget import CASE_ELEMENT_BYTES

        widening = self._field_element_bytes / CASE_ELEMENT_BYTES
        return base + sum(windows) * widening * _FIELD_WINDOW_COPIES

    @property
    def _field_dtype(self) -> type:
        """The CEILING a field's values are held at, never the width they are widened to.

        float64 is the bit-exact contract with SimpleITK and narrows nothing; a field stored in
        float32 stays float32 under it, losslessly (see
        :func:`~konfai.utils.ITK._displacement_stage`). ``precision: fast`` lowers the ceiling to the
        float32 its coordinate walk runs in.
        """
        return np.float32 if self.precision == "fast" else np.float64

    @property
    def _field_element_bytes(self) -> int:
        """What the PLAN charges a field value, at the ceiling rather than at the width the store
        turns out to hold: the plan reads no field header, and over-charging reserves memory a run
        does not need, which is the safe direction."""
        return int(np.dtype(self._field_dtype).itemsize)

    def measured_region_source(
        self, name: str, target_slices: tuple[slice, ...], source_spatial_shape: list[int], cache_attribute: Attribute
    ) -> list[slice]:
        """The region's source window, walked through the map along the region's faces.

        The field a region needs is read over its own box for sampling regardless, so the walk costs
        no read. See :func:`~konfai.data.sampling.walked_window` for what the faces bound.
        """
        del source_spatial_shape, cache_attribute
        source, target = self._grids_of(name)
        region = target.sub_grid(tuple(target_slices))
        return self._filtered_from(name, walked_window(region, source, self._stages(name, region), self._tap_margin))

    def stream_region(
        self, name: str, tensor: torch.Tensor, context: RegionContext, cache_attribute: Attribute
    ) -> torch.Tensor:
        # The recorded grid, not one read off `cache_attribute`: what arrives here describes the
        # REGION, down to an Origin of its own. See _record().
        source, target = self._grids_of(name)
        route = self._spline_route(source, target, name, forward=True)
        if route is not None:
            return self._spline_region(tensor, context, list(source.size_zyx), target.size_zyx, route, cache_attribute)
        if self.antialias == "gaussian":  # wrong near a side cut from the case, which the samples do not read
            tensor = gaussian_filter(tensor, self._sigmas(name), self.antialias_border)
        return self._sample(name, tensor, tuple(context.target), [part.start for part in context.source])

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        """The case resampled; through a stacked transform (an ensemble's members), once per member, the results
        stacked in the members' order with their count in the header."""
        stacked, members = stacked_groups(self, self.transforms or {}, name)
        if not members:
            return self._resample_whole(name, tensor, cache_attribute)
        # Every member reads the case on its own grid: the header the first leaves is the target's.
        source, results = Attribute(cache_attribute), []
        for member in range(members):
            header = Attribute(source)
            with self._as_member(name, stacked, member):
                results.append(self._resample_whole(name, tensor, header))
        dict.clear(cache_attribute)
        dict.update(cache_attribute, header)
        cache_attribute[MEMBERS_ATTRIBUTE] = members
        return torch.cat(results)

    @contextmanager
    def _as_member(self, name: str, stacked: set[str], member: int) -> Iterator[None]:
        """The stage reading member ``member`` of the stacks under ``stacked`` alone, its maps read afresh and
        forgotten after: the next member's is another map."""
        self._forget_maps(name)
        with as_member(self, stacked, member):
            try:
                yield
            finally:
                self._forget_maps(name)

    def _forget_maps(self, name: str) -> None:
        """Drop what this case's stored map was read and decoded into: the next member's is another map."""
        self._maps.pop(name, None)
        self._bounds.pop(name, None)
        self._covering.pop(name, None)
        for key in [key for key in self._stored if key[0] == name]:
            self._stored.pop(key, None)
        self._field_window = None

    def _resample_whole(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        shape = [int(extent) for extent in tensor.shape[1:]]
        # Re-recorded on every call: the whole-volume path is handed the case's own evolved header,
        # and a grid recorded by an earlier walk may describe the stored volume rather than this
        # stage's true input (a Canonical upstream, a Resample before this one).
        self._record(name, shape, cache_attribute)
        source, target = self._grids_of(name)
        if self.antialias == "gaussian":  # before either route: the spline's samples are filtered too
            tensor = gaussian_filter(tensor, self._sigmas(name), self.antialias_border)
        route = self._spline_route(source, target, name, forward=True, mode=self._mode(tensor))
        if route is not None:
            result = self._spline_resample(tensor, target.size_zyx, route, cache_attribute)
            self.write_stream_cache_attribute(cache_attribute, shape, name)
            return result
        # The same call the streamed path makes, over one region that happens to be the whole grid:
        # equality between the two paths is then a property of the code, not a claim about it.
        whole = tuple(slice(0, extent) for extent in target.size_zyx)
        size = [int(extent) for extent in target.size_zyx]
        if self.antialias == "triangle":
            if len(size) != 2:
                raise TransformError(
                    f"'Resample' antialias: triangle resizes a 2D image, as torchvision does, and case '{name}'"
                    f" has {len(size)} spatial axes.",
                    "Use antialias: gaussian (scikit-image's) on a volume.",
                )
            self.write_stream_cache_attribute(cache_attribute, shape, name)
            return triangle_resize(tensor, size)
        try:
            result = self._sample(name, tensor, whole, [0] * source.rank)
        finally:
            self._sitk_input.drop()  # a whole volume is never held past its call
        self.write_stream_cache_attribute(cache_attribute, shape, name)
        return result

    def _sample(
        self,
        name: str,
        sub_tensor: torch.Tensor,
        target_slices: tuple[slice, ...],
        region_starts: list[int],
    ) -> torch.Tensor:
        # 'fast' walks the coordinates in float32 for the whole sample: an opt-in the stage's
        # declaration made for its own data. The default context is the bit-exact float64 walk.
        with coordinate_precision(torch.float32) if self.precision == "fast" else nullcontext():
            return self._sample_in_context(name, sub_tensor, target_slices, region_starts)

    def _sample_in_context(
        self,
        name: str,
        sub_tensor: torch.Tensor,
        target_slices: tuple[slice, ...],
        region_starts: list[int],
    ) -> torch.Tensor:
        source, target = self._grids_of(name)
        region = target.sub_grid(target_slices)
        stages = self._stages(name, region)
        if not stages and target.same_as(source):
            return _own_voxels(sub_tensor, target_slices, region_starts)
        shape, mode = list(source.size_zyx), self._mode(sub_tensor)
        if self.grid == "zoom" and mode == "linear" and not stages and target.size_zyx != source.size_zyx:
            # scipy's sum to the bit, on float64: its rounding is what a cast to integers then truncates.
            return self._through_spline(
                sub_tensor, lambda c, _: zoom_region(c, region_starts, shape, target.size_zyx, target_slices)
            )
        # A map that factorizes is read one axis at a time, without a coordinate per pixel, and it is
        # most maps: any target that keeps its source's direction. The general form is what a rotation
        # or a displacement needs.
        axes = self._separable_index(target, source, stages, mode, sub_tensor.device, target_slices)
        if axes is not None:
            order = blend_order(target, source)
            return gather_separable(sub_tensor, axes, region_starts, shape, mode, self.fill_value, order)
        # On the HOST, ITK's own resampler is the fastest one there is: sitk.Resample over the same
        # region, through the same stages, is 12x the torch walk per pixel (27 vs 326 ns, 12
        # threads); the walk is written for the GPU, where it is 40x faster again. Same rule, same
        # window, same fill, same working dtype, so the two agree to the ulp of the blend. On an
        # INTEGER payload that ulp can straddle a truncation boundary and become one whole unit
        # (2 pixels in 7560 through a rotation, pinned in test_sampling.py); a nearest pick copies
        # pixels and has no such seam. On the host the exact answer is also the cheapest.
        #
        # A REGION is read by the filter through its own origin and scanline, not the whole grid's,
        # which moves exact half-pixel ties. With no map between the grids, a region is walked on
        # the whole grid's terms instead, as ITK reads the whole grid (scanline_map).
        # Cubic is Keys' kernel, which ITK does not have: it keeps its own walk.
        as_itk = mode not in ("cubic", "nearest_even") and scanline_map(target, source, stages)
        whole = region.size_zyx == target.size_zyx and list(sub_tensor.shape[1:]) == shape
        # The whole grid through the filter only where ITK picks the ties the regions' walk picks.
        itk_whole = whole and _itk_picks_as_the_walk()
        if sub_tensor.device.type == "cpu" and sitk is not None and (itk_whole or not as_itk):
            resampled = _resample_with_sitk(
                sub_tensor, region, source, stages, region_starts, mode, self.fill_value, self._sitk_input
            )
            if resampled is not None:
                return resampled
        if as_itk and sub_tensor.device.type == "cpu":
            # On the host this walk stands in for ITK's filter, so it keeps ITK's float64 whatever
            # the precision: 'fast' is a trade the device walk makes.
            with coordinate_precision(torch.float64):
                return _walk(
                    sub_tensor, target, source, stages, target_slices, region_starts, mode, self.fill_value, True
                )
        return _walk(sub_tensor, target, source, stages, target_slices, region_starts, mode, self.fill_value, as_itk)

    def _separable_index(
        self,
        target: Grid,
        source: Grid,
        stages: SpatialStages,
        mode: str,
        device: torch.device,
        target_slices: tuple[slice, ...],
    ) -> list[torch.Tensor] | None:
        """:func:`~konfai.data.sampling.separable_source_index`; a nearest pick on the zoom grid takes scipy's index
        instead, ``o * ((n_in - 1) / (n_out - 1))``, whose rounding settles the half-pixel ties (an axis going from an
        even to an odd extent has one, at its center)."""
        if self.grid != "zoom" or mode != "nearest" or stages:
            return separable_source_index(target, source, stages, device, target_slices)
        return [
            torch.arange(int(rows.start), int(rows.stop), dtype=torch.float64, device=device)
            * ((held - 1) / max(wanted - 1, 1))
            for rows, held, wanted in zip(target_slices, source.size_zyx, target.size_zyx, strict=True)
        ]

    def _separate_axis(self, case: Grid | np.ndarray, name: str, forward: bool) -> int | None:
        """The axis the faces grid resamples apart (``grid: faces``), from the case's grid (or its spacing
        ``(x, y, z)``): judged forward on the case's spacing then the one asked for, back on the one asked for then
        the case's (``case_axis_first``: as forward)."""
        if self.grid != "faces":
            return None
        spacing = case.spacing_xyz if isinstance(case, Grid) else np.asarray(case, dtype=np.float64)
        asked = cast("np.ndarray", cast("_DerivedGrid", self._target).spacing)
        wanted = np.where(asked > 0, asked, spacing)
        case_zyx, wanted_zyx = [float(v) for v in spacing[::-1]], [float(v) for v in wanted[::-1]]
        case_first = forward or self.case_axis_first
        return separate_axis(case_zyx, wanted_zyx) if case_first else separate_axis(wanted_zyx, case_zyx)

    def _by_spline(self, mode: str, case: Grid, name: str, forward: bool) -> tuple[bool, int | None]:
        """Whether this resample runs through :mod:`konfai.data.spline` (scipy's and scikit-image's arithmetic, on
        the whole volume), and the axis resampled apart: always for ``bspline``, and for ``linear`` on the faces
        grid where it resamples an axis apart (ITK's linear is the order 1 everywhere else)."""
        if mode not in ("bspline", "linear"):
            return False, None
        axis = self._separate_axis(case, name, forward)
        return mode == "bspline" or axis is not None, axis

    def _spline_locality(self, cache_attribute: Attribute) -> PatchLocality | None:
        """How a resample through :mod:`konfai.data.spline` streams, judged from the header's spacing; None where
        it is not one (no spline, or a case already on the spacing asked for). A region reads the window
        :func:`~konfai.data.spline.window_of` gives; a B-spline clipped to its input's range (the faces grid, no axis
        apart) needs that range per channel, a statistic of the whole input."""
        stated = self.interpolation
        mode = stated or "linear"
        if mode not in ("bspline", "linear") or not isinstance(self._target, _DerivedGrid):
            return None
        if "Spacing" not in cache_attribute:
            if mode == "linear":
                return None
            return PatchLocality(
                LocalityKind.WHOLE_VOLUME, reason="a B-spline onto a spacing needs the case's Spacing, and it has none"
            )
        spacing = np.asarray(cache_attribute.get_np_array("Spacing"), dtype=np.float64)
        if self._target.spacing is not None:
            if spacing.size != self._target.spacing.size:
                return None  # refused where the grid is built, with the case named
            wanted = np.where(self._target.spacing > 0, self._target.spacing, spacing)
            if np.array_equal(wanted, spacing):
                return None  # the same grid: nothing is resampled
        axis = self._separate_axis(spacing, "", True)
        if mode == "linear" and axis is None:
            return None
        if stated is None:  # the interpolation is the dtype's, which only the tensor tells
            return PatchLocality(LocalityKind.WHOLE_VOLUME, reason=_BY_DTYPE)
        clipped = self._clips((_SPLINE_ORDERS[mode], False, axis))
        return PatchLocality(
            LocalityKind.REGRID, stat_keys=frozenset(RANGE_KEYS) if clipped else frozenset(), records=frozenset()
        )

    def _spline_route(
        self, source: Grid, target: Grid, name: str, forward: bool, mode: str | None = None
    ) -> tuple[int, bool, int | None] | None:
        """``(order, corners, axis)`` where this resample runs through :mod:`konfai.data.spline`, None elsewhere: by
        ``mode``, the interpolation the whole volume's dtype picks, or by the one stated (a region:
        :meth:`_spline_locality` holds the case whole where none is)."""
        stated = self.inverse_interpolation if not forward and self.inverse_interpolation else self.interpolation
        mode = mode or stated or "nearest"
        by_spline, axis = self._by_spline(mode, source if forward else target, name, forward)
        if not by_spline or source.size_zyx == target.size_zyx:
            return None
        return _SPLINE_ORDERS[mode], self.grid == "zoom", axis

    def _clips(self, route: tuple[int, bool, int | None]) -> bool:
        """Whether ``route`` clips to its input's range per channel: a B-spline on the faces grid, no axis apart."""
        order, _, axis = route
        return order == 3 and self.grid == "faces" and axis is None

    def _spline_region(
        self,
        tensor: torch.Tensor,
        context: RegionContext,
        extents: list[int],
        shape: tuple[int, ...],
        route: tuple[int, bool, int | None],
        cache_attribute: Attribute,
    ) -> torch.Tensor:
        """One region of the resample through :mod:`konfai.data.spline`, read off the window ``context.source``
        holds, cast back to the input's dtype; clipped to the range the plan measured where the faces grid clips."""
        order, corners, axis = route
        bounds: list[tuple[float, float] | None] = [None] * len(tensor)
        if self._clips(route):
            bounds = list(zip(*(cache_attribute.get_np_array(key).tolist() for key in RANGE_KEYS), strict=True))
        starts, target = [part.start for part in context.source], tuple(context.target)
        return self._through_spline(
            tensor,
            lambda channel, index: resample_region(
                channel, starts, extents, shape, target, order, corners, axis, bounds[index]
            ),
        )

    def _through_spline(
        self, tensor: torch.Tensor, zoomed: Callable[[torch.Tensor, int], torch.Tensor]
    ) -> torch.Tensor:
        """``zoomed`` of each channel, by its index, cast back to the input's dtype. It runs where the tensor is or, for
        one on the host, on the card this stage is placed on; on the processor where that card has no room."""
        host, card = torch.device("cpu"), tensor.device if tensor.is_cuda else self.device
        devices = [host, card]

        def run() -> torch.Tensor:
            out = []
            for index, channel in enumerate(tensor.detach()):
                read = zoomed(channel.to(devices[-1]), index)
                if not (tensor.is_floating_point() or tensor.dtype == torch.bool):
                    read = read.long()  # past its range, a small integer type wraps on the processor, not on a card
                out.append(read.to(tensor.dtype).to(tensor.device))
            return torch.stack(out)

        if card == host:
            return run()
        mark = torch.cuda.max_memory_allocated(card)
        written = halve_on_oom(run, lambda: len(devices) > 1 and devices.pop() is not None, on_cuda=True)
        if not tensor.is_cuda and torch.cuda.max_memory_allocated(card) > mark:
            torch.cuda.reset_peak_memory_stats(card)  # a prediction reads its forward's memory off this mark
        return written

    def _spline_resample(
        self,
        tensor: torch.Tensor,
        shape: tuple[int, ...],
        route: tuple[int, bool, int | None],
        cache_attribute: Attribute,
    ) -> torch.Tensor:
        """The whole volume onto ``shape`` through :meth:`_spline_region`, slab by slab along the axis resampled apart
        (the first otherwise), each read off its window: the regions' values without the volume's float64 copies;
        clipped, where the route clips, to the whole input's range, which a pass measuring it
        (:data:`MEASURING_STATISTICS`) finds recorded."""
        extents, shape = list(tensor.shape[1:]), tuple(int(extent) for extent in shape)
        scope = Attribute(cache_attribute)
        if self._clips(route):
            for key, values in zip(RANGE_KEYS, value_range(tensor), strict=True):
                scope[key] = values.double().cpu().numpy()
                if MEASURING_STATISTICS in cache_attribute:
                    cache_attribute[key] = scope[key]
        sweep = 0 if route[2] is None else route[2]
        rows = max(1, SLAB_VOXELS // max(1, math.prod(shape) // shape[sweep]))
        out = torch.empty((tensor.shape[0], *shape), dtype=tensor.dtype, device=tensor.device)
        for first in range(0, shape[sweep], rows):
            region = tuple(
                slice(first, min(first + rows, extent)) if dim == sweep else slice(0, extent)
                for dim, extent in enumerate(shape)
            )
            window = tuple(window_of(extents, shape, region, *route))
            context = RegionContext(window, region, tuple(extents))
            out[(slice(None), *region)] = self._spline_region(
                tensor[(slice(None), *window)], context, extents, shape, route, scope
            )
        return out

    def _mode(self, tensor: torch.Tensor, inverse: bool = False) -> str:
        """``nearest``, ``linear`` or ``cubic``: what a sampler asks before it blends anything.

        A dtype cannot settle this on its own, so the heuristic claims the label dtypes and nothing more
        and ``interpolation`` answers for the rest. Getting it wrong is silent: two blended labels give a
        third that was in no input.
        """
        stated = self.inverse_interpolation if inverse and self.inverse_interpolation else self.interpolation
        return stated or default_interpolation(tensor)

    @property
    def _tap_margin(self) -> int:
        """Cubic reads four taps per axis (floor-1 .. floor+2): one more pixel of window each way."""
        return 2 if {"cubic", "bspline"} & {self.interpolation, self.inverse_interpolation} else 1

    def write_stream_cache_attribute(
        self, cache_attribute: Attribute, source_spatial_shape: list[int], name: str = ""
    ) -> None:
        """Push the target grid over the source's, so the case now IS the grid it was written on.

        Pushed and not replaced: the source geometry stays underneath for :meth:`inverse` to pop
        back to.
        """
        shape = [int(extent) for extent in source_spatial_shape]
        source, missing = Grid.from_header(shape, cache_attribute, f"case '{name}'" if name else "the case")
        target = self._target.header(source, name)
        native = self._native.get(name) if name else None
        if native is not None:
            # Read off a coarser pyramid level: the grid ``inverse`` pops back to is the level-0 one.
            for key, value in (
                ("Spacing", native.spacing_xyz),
                ("Origin", native.origin_xyz),
                ("Direction", native.direction_xyz.ravel()),
            ):
                if key not in missing:
                    cache_attribute[key] = value
            shape = [int(extent) for extent in native.size_zyx]
        written = {
            "Spacing": target.spacing_xyz,
            "Origin": target.origin_xyz,
            "Direction": target.direction_xyz.ravel(),
        }
        for key in _GEOMETRY_KEYS:
            # Only over a geometry that was there: a case stored without an Origin is resampled by
            # ratio. Key by key, and not all-or-nothing, because ``inverse`` pops exactly what is
            # present.
            if key not in missing:
                cache_attribute[key] = written[key]
        # Two entries: the source's extent under the target's. A later stage reads the top one, and
        # the inverse pops both and restores the source's.
        cache_attribute["Size"] = np.asarray(shape)
        cache_attribute["Size"] = np.asarray([int(extent) for extent in target.size_zyx])

    # ------------------------------------------------------------------ the plan

    #: Below this, a case is worth a line in the plan: it reaches only part of the target grid and
    #: the rest of what it writes is fill. Above it the note would round to "100.0%".
    _WORTH_SAYING = 0.999

    #: How many probes per axis the coverage estimate uses. Coverage is a volume ratio between two
    #: boxes that a rotation makes a polytope, so it is counted rather than solved; capped because it
    #: is a plan line, not a result.
    _COVERAGE_PROBES = 24

    def coverage(self, name: str) -> float:
        """The fraction of the target grid that reads from inside the recorded case."""
        source, target = self._target_of(name)
        return self._coverage(source, target, self._map_bound(name))

    def _map_bound(self, name: str) -> TransformBound | None:
        """The declared map's bound, for a coverage judged where the samples actually land.

        ``None`` when there is no map, or when nothing bounds it: a coverage that cannot be judged
        must not refuse. A field prices as zero displacement here (:meth:`_pricing_bound`), so a
        stored affine beside it still places the samples.
        """
        if self.transforms is None and self.displacement is None:
            return None
        try:
            return self._pricing_bound(name)
        except Exception:  # an unreadable or unbounded map answers None, never a crash
            return None

    @classmethod
    def _coverage(cls, source: Grid, target: Grid, bound: TransformBound | None = None) -> float:
        """The fraction of ``target`` that reads from inside ``source``, from geometry alone.

        Judged THROUGH the declared map's affine part: a stored transform is what makes a cross-frame
        pair meet, and a coverage judged before applying it would call every such registration
        disjoint. The interval MOVES the lattice too, and only what varies widens the inside band.
        Counted on a capped lattice rather than solved: the sampled set is a box only while the grids
        are axis-aligned.
        """
        axes = [
            np.linspace(0.0, float(extent) - 1.0, min(cls._COVERAGE_PROBES, int(extent)))
            for extent in reversed(target.size_zyx)
        ]
        lattice = np.stack([axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")], axis=-1)
        to_world = target.index_to_world if bound is None else target.index_to_world.then(bound.affine)
        index = to_world.then(source.world_to_index).apply(lattice)
        low = high = np.zeros((1, source.rank))
        if bound is not None:
            # The interval, folded into index space the way a world box is: its two ends land where
            # the matrix sends them, and a negative entry swaps which end is which. As a radius, a
            # map that sent every sample past the case would reach back over it just as far.
            matrix = source.world_to_index.matrix
            rise, fall = np.maximum(matrix, 0.0), np.minimum(matrix, 0.0)
            low = (rise @ bound.low_xyz + fall @ bound.high_xyz)[None, :]
            high = (rise @ bound.high_xyz + fall @ bound.low_xyz)[None, :]
        inside = np.ones(index.shape[0], dtype=bool)
        for axis in range(source.rank):
            extent = float(source.size_zyx[source.rank - 1 - axis])
            # A probe reaches [index + low, index + high]: inside when that span meets the grid.
            inside &= (index[:, axis] + high[:, axis] >= -0.5) & (index[:, axis] + low[:, axis] < extent - 0.5)
        return float(np.count_nonzero(inside)) / float(inside.size)

    def _refuse_if_disjoint(self, name: str) -> None:
        """Refuse a case that does not meet the target grid anywhere.

        Its output would be ``fill`` from edge to edge, which no arithmetic finds and nothing
        downstream reports: a median over the cohort would simply be pulled toward the background.
        Counted from the headers, before a byte is read.

        Never with a field configured, DECLARED OR STORED: its reach is unknown before its values are
        read, the plan prices both at the identity, and bridging two frames is what a field may be
        for. A cohort registered onto a template it sits 25 mm from covers nothing until its own
        field is applied.
        """
        if self._target_is_own or self._prices_a_field(name):
            return
        source = self._source_grid(name)
        if self._covering.get(name) is source:
            return
        if self.coverage(name) > 0.0:
            self._covering[name] = source
            return
        where = f"case '{name}'" if name else "the case"
        raise TransformError(
            f"'Resample' would write {where} as nothing but 'fill': it does not overlap"
            f" {self._target.describe()} anywhere, so no pixel of the target grid reads from it.",
            "The two are in different places in physical space. Check that they share a frame (an"
            " acquisition's stage coordinates are not an anatomical one), pick a target the cohort"
            " actually surrounds, or drop this case with 'subset'.",
        )

    def _prices_a_field(self, name: str) -> bool:
        """Whether this case's map carries a field the plan prices at the identity.

        A field's reach is known only once its values are read, and the plan reads none. Every
        geometric judgement built on that price is about two grids sitting bare in world space, not
        about where the samples land, so neither the refusal nor the plan's coverage note may speak:
        a member judged bare can cover none of the target while the run reads it in full.
        """
        if self.displacement is not None:
            return True
        return self.transforms is not None and bool(self._stored_map(name).field)

    def plan_note(self, group_dest: str, name: str, shape: list[int], cache_attribute: Attribute) -> str | None:
        """What this case covers of the target grid: measured on the header HANDED OVER.

        Not on the grid recorded for the case: the plan asks a stage about its own input, which the
        stages before it decide. Nothing is recorded here either: a question must not move the state
        a region read depends on.
        """
        del group_dest
        notes: list[str] = []
        if self.displacement is not None:
            # Case-independent on purpose: the plan prints identical notes once, so this is one line
            # for the stage rather than one per case.
            notes.append(
                "each region's source window is sized from the field values read at run; the read"
                " estimate prices the field as zero"
            )
        try:
            source, missing = Grid.from_header([int(extent) for extent in shape], cache_attribute, f"case '{name}'")
            if not missing & self._target.needs and not self._prices_a_field(name):
                covered = self._coverage(source, self._target.of(source, name), self._map_bound(name))
                if covered < self._WORTH_SAYING:
                    notes.append(
                        f"case '{name}' covers {covered * 100:.1f}% of {self._target.describe()};"
                        f" the rest of what it writes is fill ({self.fill_value})"
                    )
        except TransformError:
            pass
        return "; ".join(notes) if notes else None

    # ------------------------------------------------------------------ the inverse

    def _inverse_geometry(self, cache_attribute: Attribute) -> list[int]:
        """Pop the geometry stack the forward pushed and return the size the inverse restores."""
        cache_attribute.pop_np_array("Size")
        size = cache_attribute.pop_np_array("Size")
        for key in _GEOMETRY_KEYS:
            # Present iff the forward pushed it (see write_stream_cache_attribute): popping restores
            # the case's own, and a key the case never had is one this never wrote.
            if key in cache_attribute:
                cache_attribute.pop_np_array(key)
        return [int(extent) for extent in size]

    def _inverse_grids(self, cache_attribute: Attribute, shape: list[int]) -> tuple[Grid, Grid]:
        """``(what the accumulator is on, what to write back onto)``: both off the pushed stack.

        The forward stacked the source geometry under the target's, so the inverse reads the grid it
        is holding, pops, and reads the grid it is restoring. A copy is popped when the caller is
        only asking.
        """
        held, _ = Grid.from_header([int(extent) for extent in shape], cache_attribute, "the case")
        restored, missing = Grid.from_header(self._inverse_geometry(cache_attribute), cache_attribute, "the case")
        if missing or isinstance(self._target, _RuleGrid):
            # The grid the forward SAMPLED, which a rule may record otherwise (zoom) and a header without a full
            # geometry does not record: rebuilt from the grid restored.
            sampled = self._target.of(restored, "")
            if sampled.size_zyx == held.size_zyx:
                held = sampled
        return held, restored

    def inverse_patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        if self.transforms is not None or self.displacement is not None:
            return PatchLocality(
                LocalityKind.WHOLE_VOLUME,
                reason=(
                    "resampling through a map inverts to resampling through its inverse, and that"
                    " inverse is not declared here, so a prediction finalize through this stage"
                    " assembles the volume. The forward direction streams"
                ),
            )
        try:
            # Judged on the grids the inverse samples between, as it reads them: a header without a full geometry
            # is unit spacing there, whatever Spacing it holds.
            size = [int(extent) for extent in cache_attribute.get_np_array("Size")]
            held, restored = self._inverse_grids(Attribute(cache_attribute), size)
        except DatasetManagerError:
            return PatchLocality(
                LocalityKind.WHOLE_VOLUME,
                reason=(
                    "the grid this stage resampled off is not on the attribute it is being asked to"
                    " invert, so the shape it restores is unknown here. The forward direction streams"
                ),
            )
        stated = self.inverse_interpolation or self.interpolation
        route = self._spline_route(held, restored, "", forward=False, mode=stated or "linear")
        if route is None:
            return PatchLocality(LocalityKind.REGRID)
        if stated is None:  # the interpolation is the dtype's, which only the tensor tells
            return PatchLocality(LocalityKind.WHOLE_VOLUME, reason=_BY_DTYPE)
        clipped = frozenset(RANGE_KEYS) if self._clips(route) else frozenset()
        return PatchLocality(LocalityKind.REGRID, stat_keys=clipped, records=frozenset())

    def inverse_transform_shape(self, shape: list[int], cache_attribute: Attribute) -> list[int]:
        try:
            return self._inverse_geometry(Attribute(cache_attribute))
        except DatasetManagerError:
            return shape

    def inverse_stream_cache_attribute(self, cache_attribute: Attribute, source_spatial_shape: list[int]) -> None:
        del source_spatial_shape
        self._inverse_geometry(cache_attribute)

    def inverse(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if self._target_is_own and (self.transforms is not None or self.displacement is not None):
            raise TransformError(
                "'Resample' has no inverse here: it changes no grid, so undoing it is undoing its"
                " map, which is applying a different map, not this one backwards.",
                "Set 'inverse: false' on this stage, or declare a second Resample with the inverse"
                " transforms in the chain that needs it.",
            )
        held, restored = self._inverse_grids(cache_attribute, [int(extent) for extent in tensor.shape[1:]])
        route = self._spline_route(held, restored, name, forward=False, mode=self._mode(tensor, inverse=True))
        if route is not None:
            return self._spline_resample(tensor, restored.size_zyx, route, cache_attribute)
        whole = tuple(slice(0, extent) for extent in restored.size_zyx)
        return self._resample_between(restored, held, tensor, whole, [0] * restored.rank)

    def stream_region_inverse(
        self, name: str, tensor: torch.Tensor, context: RegionContext, cache_attribute: Attribute
    ) -> torch.Tensor:
        held, restored = self._inverse_grids(cache_attribute, [int(extent) for extent in context.source_shape])
        route = self._spline_route(held, restored, name, forward=False)
        if route is not None:
            return self._spline_region(tensor, context, list(held.size_zyx), restored.size_zyx, route, cache_attribute)
        return self._resample_between(
            restored, held, tensor, tuple(context.target), [part.start for part in context.source]
        )

    def stream_region_target(
        self, name: str, target_slices: tuple[slice, ...], source_spatial_shape: list[int], cache_attribute: Attribute
    ) -> list[slice]:
        held, restored = self._inverse_grids(Attribute(cache_attribute), [int(e) for e in source_spatial_shape])
        route = self._spline_route(held, restored, name, forward=False)
        if route is not None:
            return window_of(list(held.size_zyx), restored.size_zyx, tuple(target_slices), *route)
        # Straight from one index space to the other: on a tilted grid, a hull taken in the world grows with the region.
        return list(held.continuous_window(*restored.box_on(held, tuple(target_slices)), self._tap_margin))

    def _resample_between(
        self,
        target: Grid,
        source: Grid,
        tensor: torch.Tensor,
        target_slices: tuple[slice, ...],
        region_starts: list[int],
    ) -> torch.Tensor:
        """One region of ``target``, read off ``source`` with no map between them, ``inverse_fill`` outside it."""
        if target.same_as(source):
            return _own_voxels(tensor, target_slices, region_starts)
        shape, mode = list(source.size_zyx), self._mode(tensor, inverse=True)
        axes = self._separable_index(target, source, (), mode, tensor.device, target_slices)
        if axes is not None:
            order = blend_order(target, source)
            return gather_separable(tensor, axes, region_starts, shape, mode, self.inverse_fill, order)
        # ITK's index and blend on the host, as the forward reads a region: a slab holds what the whole
        # holds. A device keeps its fused gather, twice as fast there. Either walks slab by slab under
        # the budget.
        own_walk = mode in ("cubic", "nearest_even")
        as_itk = not own_walk and tensor.device.type == "cpu" and scanline_map(target, source, ())
        return _walk(tensor, target, source, (), target_slices, region_starts, mode, self.inverse_fill, as_itk)

    @property
    def _target_is_own(self) -> bool:
        return isinstance(self._target, _OwnGrid)


class TransformPoints(Transform):
    """Push a case's points (``[N, 3]`` in LPS, as a ``.fcsv`` reads) through transforms stored beside the cases.

    The map is the one a ``Resample`` with the same ``transforms`` pulls an image back through: a registration that
    moves the moving image onto the fixed grid maps each fixed point to where it lands in the moving image, so the
    TRE of a registration compares the fixed landmarks pushed through it with the moving ones, and no field is
    inverted. ``transforms`` maps each GROUP to whether to invert it (a rigid or affine map only), the LAST declared
    applied first, as in ``Resample``.

    A 3-D displacement field is read around each point alone (:func:`~konfai.utils.ITK.displace_points`) when its
    store reads a region, and whole otherwise. Any other transform is read whole and applied to the axes it has: a
    2-D one moves x and y and leaves z, where a 2-D image's landmarks sit.
    """

    locality = LocalityKind.WHOLE_VOLUME  # a set of points, read whole: there is no region of it to stream

    def __init__(self, transforms: dict[str, bool]) -> None:
        super().__init__()
        if not transforms:
            raise TransformError(
                "'TransformPoints' was given no transform.",
                "Name a group and whether to invert it: transforms: {Volume_0: false}.",
            )
        self.transforms = transforms

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        """The points pushed through the transforms; through a stacked transform (an ensemble's members), once per
        member: ``[M, N, 3]``, the members in their order."""
        stacked, members = stacked_groups(self, self.transforms, name)
        if not members:
            return self._push(name, tensor)
        moved = []
        for member in range(members):
            with as_member(self, stacked, member):
                moved.append(self._push(name, tensor))
        return torch.stack(moved)

    def _push(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        from konfai.utils.ITK import displace_points

        points = tensor.detach().cpu().numpy().astype(np.float64).reshape(-1, 3)
        for group, invert in reversed(list(self.transforms.items())):
            dataset = self.dataset_holding(group, name)
            if dataset is None:
                raise TransformError(
                    f"'TransformPoints' found no transform for case '{name}' in group '{group}'.",
                    "Every case needs an entry in every group named under 'transforms:'.",
                )
            shape, header = dataset.get_infos(group, name)
            if not invert and len(shape) == 4 and is_displacement_entry(shape, header):
                points = displace_points(points, dataset, group, name)
                continue
            transform = dataset.read_transform(group, name)
            if invert:
                try:
                    transform = transform.GetInverse()
                except RuntimeError as error:
                    raise TransformError(
                        f"'TransformPoints' cannot invert group '{group}' for case '{name}': it is not a rigid or"
                        " affine map.",
                        f"Store the inverse instead, or set '{group}: false'.",
                    ) from error
            rank = transform.GetDimension()
            points[:, :rank] = [transform.TransformPoint(point[:rank].tolist()) for point in points]
        return torch.as_tensor(points, dtype=tensor.dtype).reshape(tensor.shape)


class Displace(TransformPoints):
    """Points carried by the case's displacement field ``field_group``: ``TransformPoints`` of it, not inverted."""

    def __init__(self, field_group: str = "DVF") -> None:
        super().__init__({field_group: False})


class TransformToField(Transform):
    """A case's transform as a displacement field: a stored field as it is; any other transform (an affine, a
    B-spline, their composite), which has no grid of its own, sampled on the grid of ``reference_group`` (the fixed
    image), ``T(x) - x`` at each pixel center, in world units, marked a field. The measures of a field (its Jacobian,
    its bending energy, its displacement lengths) then read a native transform as they read a field.

    Applied to the transform's own group, named ``group`` (``Volume_0``): what it reads there is the transform's
    entry, which only a field holds as an image.
    """

    def __init__(self, group: str = "Volume_0", reference_group: str | None = "Reference_0") -> None:
        super().__init__()
        self.group = group
        self.reference_group = reference_group

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        """A stored field its header marks one passes as it is, pixel by pixel. Anything else is sampled whole: a
        transform with no grid of its own, and an image the header alone cannot tell from a field."""
        if DISPLACEMENT_FIELD_ATTRIBUTE in cache_attribute:
            return PatchLocality(LocalityKind.POINTWISE)
        # ponytail: sampled whole; by slab if a case outgrows memory
        return PatchLocality(LocalityKind.WHOLE_VOLUME, reason="a transform with no grid of its own is sampled whole")

    def _entry(self, name: str) -> Any:
        """The dataset holding the case's transform, None when it is a field (measured as it is)."""
        dataset = self.dataset_holding(self.group, name)
        if dataset is None:
            raise TransformError(
                f"'TransformToField' found no transform for case '{name}' in group '{self.group}'.",
                "Name the group the transform is read as: TransformToField: {group: Volume_0}.",
            )
        return None if is_displacement_entry(*dataset.get_infos(self.group, name)) else dataset

    def _grid(self, name: str) -> tuple[list[int], Attribute]:
        group = self.reference_group
        reference = None if group is None else self.dataset_holding(group, name)
        if group is None or reference is None:
            raise TransformError(
                f"The transform of case '{name}' has no grid of its own (an affine, a B-spline): it is measured where"
                f" it applies, and '{self.reference_group}' holds no image for it.",
                "Give the fixed image beside the transform (--gt FIXED).",
            )
        return reference.get_infos(group, name)

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        del group_src, cache_attribute
        if not name or self._entry(name) is None:
            return shape
        return [int(extent) for extent in self._grid(name)[0][1:]]

    def output_channels(self, channels: int) -> int:
        del channels
        return 3

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        dataset = self._entry(name)
        if dataset is None:
            return tensor  # a field already
        transform = dataset.read_transform(self.group, name)
        shape, header = self._grid(name)
        grid = Grid.of([int(extent) for extent in shape[1:]], header, f"the fixed image of case '{name}'")
        field = sitk.TransformToDisplacementField(
            transform,
            sitk.sitkVectorFloat32,
            list(grid.size_zyx[::-1]),
            *grid.itk_geometry(),
        )
        data, geometry = image_to_data(field)
        for key in ("Origin", "Spacing", "Direction"):
            cache_attribute[key] = geometry.get_np_array(key)
        cache_attribute[DISPLACEMENT_FIELD_ATTRIBUTE] = "true"
        return torch.from_numpy(np.ascontiguousarray(data))


class WorldCoordinates(Transform):
    """Replace a case by the world coordinates of its pixel centers: one channel per axis (x, y, z), in the unit of
    its spacing, from its ``Origin``, ``Spacing`` and ``Direction``. A ``Resample`` through a map then reads, at each
    pixel, where the map sends it: through a registration and the one registered back, the distance to the case's
    own coordinates (``PointDistance``) is the round trip's error, its inverse consistency.
    """

    locality = LocalityKind.WHOLE_VOLUME

    def output_channels(self, channels: int) -> int:
        del channels
        return 3  # a 2-D case holds two: three bounds every case

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        spatial = list(tensor.shape[1:])
        rank = len(spatial)
        if not all(key in cache_attribute for key in _GEOMETRY_KEYS):
            raise TransformError(
                "'WorldCoordinates' needs the case's Origin, Spacing and Direction.",
                "Read the case from a store that keeps its geometry (an image file, an OME-Zarr store).",
            )
        Grid.of(spatial, cache_attribute, f"case '{name}'")
        origin = cache_attribute.get_np_array("Origin").astype(np.float64)
        spacing = cache_attribute.get_np_array("Spacing").astype(np.float64)
        direction = cache_attribute.get_np_array("Direction").astype(np.float64).reshape(rank, rank)
        # world_c = origin_c + sum_a direction[c, a] spacing_a index_a, a channel at a time in float64 (the index
        # grids are broadcast views: nothing larger than one channel is held beside the result). Index axis a
        # (x, y, z) is array axis rank - 1 - a.
        step = direction * spacing
        indices = torch.meshgrid(*(torch.arange(n, dtype=torch.float64) for n in spatial), indexing="ij")
        world = torch.empty((rank, *spatial), dtype=torch.float32)
        for c in range(rank):
            world[c] = float(origin[c]) + sum(float(step[c, a]) * indices[rank - 1 - a] for a in range(rank))
        return world


def _fill_value(fill: float | str) -> float | str:
    """A fill as the samplers read it: ``edge``, or a number."""
    return fill if fill == "edge" else float(fill)


def _antialias_mode(
    antialias: str | None,
    interpolation: str | None,
    shape: list[int] | None,
    transforms: dict[str, bool] | None,
    field: str | None,
    field_group: str | None,
    align: str,
) -> str | None:
    """``Resample``'s ``antialias``, refused where it would not be the library's: ``triangle`` IS a linear resize
    onto a shape with the extents aligned (torchvision's), with no map before it."""
    if antialias in (None, "None"):
        return None
    if antialias not in ANTIALIAS_MODES:
        raise TransformError(
            f"'Resample' has an unknown antialias '{antialias}'.",
            "Use 'triangle' (torchvision's Resize(antialias=True), PIL's bilinear) or 'gaussian' (scikit-image's"
            " resize(anti_aliasing=True)).",
        )
    if antialias == "triangle" and (
        shape is None
        or interpolation not in (None, "linear")
        or transforms
        or field
        or field_group
        or align != "extent"
    ):
        raise TransformError(
            "'Resample' antialias: triangle is torchvision's antialiased bilinear resize, which reads a shape,"
            " linearly, with the extents aligned and no map.",
            "Give 'shape', interpolation: linear, align: extent and no transforms or field; or use antialias: gaussian.",
        )
    return antialias
