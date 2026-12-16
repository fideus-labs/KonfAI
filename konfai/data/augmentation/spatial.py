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


"""Draws that move the grid: translation, rotation, scale, flips, permutations, elastic fields."""

import itertools
import os

import numpy as np
import torch
import torch.nn.functional as F

from konfai.data.augmentation.base import (
    DataAugmentation,
    _reflect_interval,
    _rotation_2d_matrix,
    _rotation_3d_matrix,
    _scale_matrix,
    _translate_matrix,
)
from konfai.data.geometry import (
    SIGNED_PERMUTATION_ATOL_FLOAT32,
    AffineMap,
    AxisRemap,
    DisplacementStage,
    Grid,
    WorldBox,
    apply_remap,
    flip,
    remap_region,
    remap_shape,
    signed_permutation,
)
from konfai.data.sampling import _apply, _displacement_at, _to_index, nearest_index, walked_window, window_index
from konfai.data.transform import LocalityKind, PatchLocality, RegionContext
from konfai.data.transform.shape import _has_geometry, _record_remap_geometry
from konfai.utils.dataset import Attribute
from konfai.utils.errors import AugmentationError
from konfai.utils.runtime import State


def _carry_spacing(attribute: Attribute, remap: AxisRemap) -> None:
    """Carry the spacing along the axes a draw reorders, for the draws after it: output axis ``k``
    takes the spacing of the axis it reads. A spacing of another rank is left as it is."""
    if "Spacing" not in attribute:
        return
    spacing = attribute.get_np_array("Spacing")[::-1]  # array order
    if spacing.size != len(remap):
        return
    carried = spacing[[source for source, _mirrored in remap]]
    if not np.array_equal(carried, spacing):
        attribute["Spacing"] = carried[::-1]


def _restate_swapped_header(attribute: Attribute, remap: AxisRemap, source_spatial_shape: list[int]) -> None:
    """The header of a copy an ``Expand`` writes, after a draw that swaps axes: every voxel keeps its
    world point, as the Permute transform records it, or the spacing alone follows the axes when the
    case has no full header of that rank. A draw that swaps no axis keeps the header."""
    if all(source == axis for axis, (source, _mirrored) in enumerate(remap)):
        return
    if _has_geometry(attribute, len(remap)):
        _record_remap_geometry(attribute, remap, source_spatial_shape)
    else:
        _carry_spacing(attribute, remap)


class EulerTransform(DataAugmentation):
    """A draw that resamples the copy through an affine map about the volume's centre.

    The map is stated in the normalised coordinates ``affine_grid`` spans over the whole extent
    (``[-1, 1]`` per axis, ``align_corners=True``), output to source. A REGRID samples the target
    region out of the source box it pulled; any other declared kind is handed the block it asked for.
    """

    # A map about the centre displaces a voxel by an amount that grows with its distance to it.
    locality = LocalityKind.REGRID

    def __init__(self) -> None:
        super().__init__()
        self.matrix: dict[int, list[torch.Tensor]] = {}

    def _grid_matrix(self, index: int, a: int, shape: list[int]) -> torch.Tensor:
        """Copy *a*'s affine, in the normalised coordinates ``affine_grid`` spans over ``shape``."""
        return self.matrix[index][a]

    #: How far inside the grid a mapped box must lie, in voxels, for the float32 coordinates built
    #: from it to lie inside too. The larger of the two margins applies.
    _INTERIOR_MARGIN = 1e-3
    _INTERIOR_MARGIN_RELATIVE = 1e-5

    @staticmethod
    def _mapped_box(
        matrix: torch.Tensor, target: tuple[slice, ...], full: tuple[int, ...]
    ) -> list[tuple[float, float]]:
        """The hull of the affine image of the region's box, per array axis, in source voxel indices."""
        n = len(full)
        affine = matrix[0].to(torch.float64).numpy()

        def normalised(position: int, extent: int) -> float:
            # affine_grid's coordinate of a voxel of the full extent (a singleton axis sits at 0).
            return -1.0 + 2.0 * position / (extent - 1) if extent > 1 else 0.0

        # The region's first and last voxel per axis, in (x, y, z).
        ends = np.array(
            [
                [normalised(part.start, extent), normalised(part.stop - 1, extent)]
                for part, extent in zip(target, full, strict=True)
            ]
        )[::-1]
        box = WorldBox(ends[:, 0], ends[:, 1]).image_under(AffineMap(affine[:n, :n], affine[:n, n]))
        return [
            (
                float((box.low_xyz[n - 1 - axis] + 1.0) / 2.0 * float(extent - 1)),
                float((box.high_xyz[n - 1 - axis] + 1.0) / 2.0 * float(extent - 1)),
            )
            for axis, extent in enumerate(full)
        ]

    @classmethod
    def _interior(cls, box: list[tuple[float, float]], full: tuple[int, ...]) -> bool:
        """Whether every coordinate of a region mapping to ``box`` lies in ``[0, extent - 1]``."""
        for (low, high), extent in zip(box, full, strict=True):
            span = float(extent - 1)
            margin = max(cls._INTERIOR_MARGIN, cls._INTERIOR_MARGIN_RELATIVE * span)
            if extent < 2 or low < margin or high > span - margin:
                return False
        return True

    @staticmethod
    def _source_coordinates(
        matrix: torch.Tensor, target: tuple[slice, ...], full: tuple[int, ...], device: torch.device | None = None
    ) -> torch.Tensor:
        """Where each target voxel samples from, in source voxel indices of the full grid, per axis in
        array order: ``[*region_shape, n]``, on ``device``. Reflected as ``padding_mode='reflection'``
        would and clipped, both skipped for a region whose mapped box is interior."""
        n = len(full)
        # affine_grid's base grid restricted to the region, built on the host so every device meshes
        # the same bits.
        axes = [
            (torch.linspace(-1.0, 1.0, extent, dtype=torch.float32) if extent > 1 else torch.zeros(1))[part].to(device)
            for extent, part in zip(full, target, strict=True)
        ]
        mesh = torch.meshgrid(*axes, indexing="ij")
        # affine_grid orders a coordinate (x, y, z): the last array axis first.
        homogeneous = torch.stack([*reversed(mesh), torch.ones_like(mesh[0])], dim=-1)
        weights = matrix[0, :n, :].T
        if device is None or device.type == "cpu":
            source = homogeneous.reshape(-1, n + 1) @ weights.to(torch.float32)
        else:
            # In float64 on a device: a float32 matmul there follows the process's TF32 setting.
            source = (homogeneous.reshape(-1, n + 1).to(torch.float64) @ weights.to(device, torch.float64)).to(
                torch.float32
            )
        del homogeneous, mesh
        index = source.reshape(*[part.stop - part.start for part in target], n).flip(-1)  # back to array order
        del source
        extents = torch.tensor([float(extent - 1) for extent in full], dtype=torch.float32, device=device)
        index.add_(1.0).div_(2.0).mul_(extents)
        if EulerTransform._interior(EulerTransform._mapped_box(matrix, target, full), full):
            return index
        # reflect_coordinates(in, 0, 2 * (size - 1)) then clip, as torch's kernel does.
        span = extents.clamp(min=1.0)
        magnitude = index.abs_()
        extra = torch.remainder(magnitude, span)
        flips = magnitude.div_(span).floor_()
        mirrored = torch.sub(span, extra)
        reflected = torch.where(flips.remainder_(2) == 0, extra, mirrored, out=extra)
        del flips, mirrored
        reflected.masked_fill_(extents <= 0, 0.0)
        torch.maximum(reflected, torch.zeros((), dtype=torch.float32, device=device), out=reflected)
        return torch.minimum(reflected, extents, out=reflected)

    def _sample_region(
        self,
        matrix: torch.Tensor,
        block: torch.Tensor,
        source: tuple[slice, ...],
        target: tuple[slice, ...],
        full: tuple[int, ...],
    ) -> torch.Tensor:
        """Sample the target region from ``block``, the source region ``source`` of the full grid.

        On the full grid's own indices, corner by corner: the index arithmetic is the same whatever
        region is in hand, so a region lands where the whole volume does, bit for bit (``grid_sample``
        normalises by the extent it is handed, and a region is handed a window). Integer tensors are
        label maps and take the nearest voxel. Walked in slabs of rows, so the temporaries stay under
        a volume's worth.
        """
        coordinates = self._source_coordinates(matrix, target, full, block.device)
        starts = [int(part.start) for part in source]
        windows = [int(part.stop - part.start) for part in source]
        flat = block.reshape(int(block.shape[0]), -1)
        out = torch.empty((int(block.shape[0]), *coordinates.shape[:-1]), dtype=block.dtype, device=block.device)
        rows = int(coordinates.shape[0])
        step = max(1, -(-rows // self._WALK_SLABS))
        for start in range(0, rows, step):
            out[:, start : start + step] = self._walk(flat, coordinates[start : start + step], starts, windows, full)
        return out

    #: How many slabs of rows a region is walked in: the corner temporaries of one slab stay well
    #: under a volume's worth.
    _WALK_SLABS = 16

    @staticmethod
    def _walk(
        flat: torch.Tensor, coordinates: torch.Tensor, starts: list[int], windows: list[int], full: tuple[int, ...]
    ) -> torch.Tensor:
        """The samples at ``coordinates`` (global indices, array order) out of ``flat``, the window
        ``starts``/``windows`` of the full grid flattened per channel; the taps clamp to the volume."""
        n = int(coordinates.shape[-1])
        shape = list(coordinates.shape[:-1])
        channels = int(flat.shape[0])

        def gathered(indices: list[torch.Tensor]) -> torch.Tensor:
            place = torch.zeros(shape, dtype=torch.long, device=flat.device)
            for axis in range(n):
                place = place * windows[axis] + window_index(indices[axis], full[axis], starts[axis], windows[axis])
            return flat[:, place.reshape(-1)].reshape(channels, *shape)

        if not flat.dtype.is_floating_point:
            return gathered([nearest_index(coordinates[..., axis]) for axis in range(n)])
        floors = torch.floor(coordinates)
        fractions = coordinates - floors
        bases = floors.to(torch.long)
        # Per axis, the two taps' places in the window and their weights, once: a corner is a product
        # of them. An axis the map leaves on the grid (the slice axis of a turn in the plane) has one
        # tap, so the walk is four corners rather than eight.
        taps: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        for axis in range(n):
            fraction = fractions[..., axis]
            lower = window_index(bases[..., axis], full[axis], starts[axis], windows[axis])
            axis_taps = [(lower, 1.0 - fraction)]
            if bool(fraction.any()):
                axis_taps.append(
                    (window_index(bases[..., axis] + 1, full[axis], starts[axis], windows[axis]), fraction)
                )
            taps.append(axis_taps)
        # Blended in the block's own precision from float32 up: a float64 volume keeps its digits.
        work_dtype = torch.float64 if flat.dtype == torch.float64 else torch.float32
        work = flat if flat.dtype == work_dtype else flat.to(work_dtype)
        out = torch.zeros((channels, *shape), dtype=work_dtype, device=flat.device)
        for corner in itertools.product(*taps):
            place, weight = corner[0]
            for axis in range(1, n):
                local, fraction = corner[axis]
                place = place * windows[axis] + local
                weight = weight * fraction
            out += work[:, place.reshape(-1)].reshape(channels, *shape) * weight
        return out.to(flat.dtype)

    def _sample(self, matrix: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        full = tuple(int(extent) for extent in tensor.shape[1:])
        whole = tuple(slice(0, extent) for extent in full)
        return self._sample_region(matrix, tensor, whole, whole, full)

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return self._sample(self._grid_matrix(index, a, list(tensor.shape[1:])), tensor)

    def _stream_region_source(
        self, index: int, a: int, target_slices: tuple[slice, ...], source_spatial_shape: list[int]
    ) -> list[slice]:
        """The source box a target region samples from: the affine image of the region's box, widened
        for the interpolation taps and the border reflection, clamped to the volume."""
        full = tuple(int(extent) for extent in source_spatial_shape)
        box = self._mapped_box(self._grid_matrix(index, a, list(full)), tuple(target_slices), full)
        pull: list[slice] = []
        for axis, (low, high) in enumerate(box):
            extent = full[axis]
            low, high = _reflect_interval(low - 1.0, high + 1.0, float(extent - 1))
            start = max(0, int(np.floor(low)))
            stop = min(extent, int(np.ceil(high)) + 1)
            pull.append(slice(start, max(stop, start + 1)))
        return pull

    def _stream_region(
        self, name: str, index: int, a: int, tensor: torch.Tensor, context: RegionContext
    ) -> torch.Tensor:
        if self._patch_locality(index, a, Attribute()).kind is not LocalityKind.REGRID:
            return self._compute(name, index, a, tensor)
        return self._sample_region(
            self._grid_matrix(index, a, list(context.source_shape)),
            tensor,
            tuple(context.source),
            tuple(context.target),
            tuple(int(extent) for extent in context.source_shape),
        )

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return self._sample(self._grid_matrix(index, a, list(tensor.shape[1:])).inverse(), tensor)


class Translate(EulerTransform):
    def __init__(self, t_min: float = -10, t_max=10, is_int: bool = False):
        super().__init__()
        self.t_min = t_min
        self.t_max = t_max
        self.is_int = is_int
        self.translate: dict[int, torch.Tensor] = {}

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        dim = len(shapes[0])
        translate = torch.rand((len(shapes), dim)) * torch.tensor(self.t_max - self.t_min) + torch.tensor(self.t_min)
        self.translate[index] = torch.round(translate) if self.is_int else translate
        return shapes

    def _grid_matrix(self, index: int, a: int, shape: list[int]) -> torch.Tensor:
        # The draw is a shift in voxels, in (x, y, z). ``affine_grid`` spans [-1, 1] over whatever
        # extent it is given, so the shift is normalised against that extent.
        # A singleton axis reads its one voxel whatever the shift (``align_corners=True``): no shift, not 0/0.
        sizes = torch.tensor(list(reversed(shape)), dtype=torch.float32)
        shift = torch.where(sizes > 1, self.translate[index][a] * 2.0 / (sizes - 1).clamp(min=1), 0.0)
        return torch.unsqueeze(_translate_matrix(shift), dim=0)

    def _patch_locality(self, index: int, a: int, cache_attribute: Attribute) -> PatchLocality:
        # One voxel past the ceiling covers the far tap. The draw is in (x, y, z), a halo in array order.
        radius = (torch.ceil(self.translate[index][a].abs()).to(torch.int64) + 1).tolist()
        return PatchLocality(LocalityKind.HALO, halo=tuple(int(r) for r in reversed(radius)))


class Rotate(EulerTransform):
    """Rotate a copy of the case about its centre, in world units: the spacing of the grid it is
    handed, voxels without one. A spacing that does not describe the grid turns as drawn, in
    normalised coordinates.

    A quarter draw is a signed permutation of the axes, an exact index remap that transposes the
    extents it swaps, so the copy is cut on its own grid. A free angle resamples as a REGRID.
    """

    def __init__(self, a_min: float = 0, a_max: float = 360, is_quarter: bool = False, in_plane: bool = False):
        super().__init__()
        self.a_min = a_min
        self.a_max = a_max
        self.is_quarter = is_quarter
        self.in_plane = in_plane
        #: Per case index and copy, the exact index remap the draw is: settled with the draw, because
        #: every window of a streamed copy asks and the permutation test costs three allclose.
        self._remaps: dict[int, list[AxisRemap | None]] = {}
        #: Per case index and copy, the grid's half extents about its centre in world units, (x, y, z).
        self._half_extents: dict[int, list[torch.Tensor]] = {}

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        dim = len(shapes[0])
        func = _rotation_3d_matrix if dim == 3 else _rotation_2d_matrix
        angles: torch.Tensor

        if self.is_quarter:
            quarter_angles = torch.tensor([90.0, 180.0, 270.0])
            choices = torch.randint(0, quarter_angles.numel(), (len(shapes), dim))
            angles = torch.deg2rad(quarter_angles[choices])
        else:
            angles = torch.deg2rad(
                torch.rand((len(shapes), dim)) * torch.tensor(self.a_max - self.a_min) + torch.tensor(self.a_min)
            )

        if self.in_plane and dim == 3:
            # One angle, about the slice axis: a 2.5D stack carries neighbouring slices as channels,
            # and a turn out of the plane draws each of them from a different place.
            angles = torch.cat((torch.zeros((len(shapes), 2)), angles[:, 2:]), dim=1)
        self.matrix[index] = [torch.unsqueeze(func(value), dim=0) for value in angles]
        self._remaps[index] = [Rotate._index_remap(matrix) for matrix in self.matrix[index]]
        self._half_extents[index] = [
            Rotate._world_half_extents(shape, attribute)
            for shape, attribute in zip(shapes, caches_attribute, strict=True)
        ]
        for remap, attribute in zip(self._remaps[index], caches_attribute, strict=True):
            if remap is not None:
                _carry_spacing(attribute, remap)
        # A quarter turn transposes the extents it swaps; a sampled draw keeps its grid.
        return [Rotate._draw_shape(remap, shape) for remap, shape in zip(self._remaps[index], shapes, strict=True)]

    @staticmethod
    def _world_half_extents(shape: list[int], attribute: Attribute) -> torch.Tensor:
        """``spacing * (extent - 1) / 2`` per axis in (x, y, z): the header's spacing, one without it.
        A spacing that does not describe this grid (another rank, as a Squeeze leaves it, or a step
        that is not positive) gives equal half extents: the turn as drawn, in normalised coordinates."""
        spacing = np.ones(len(shape))
        if "Spacing" in attribute:
            spacing = attribute.get_np_array("Spacing")
            if spacing.size != len(shape) or not np.all(spacing > 0):
                return torch.ones(len(shape), dtype=torch.float64)
        return torch.tensor(
            [step * max(extent - 1, 1) / 2 for step, extent in zip(spacing, reversed(shape), strict=True)],
            dtype=torch.float64,
        )

    def _grid_matrix(self, index: int, a: int, shape: list[int]) -> torch.Tensor:
        # A quarter turn is its index remap, read off the drawn matrix itself. A sampled angle turns
        # the world about the centre, and ``affine_grid`` spans [-1, 1] over each extent, so the turn
        # is conjugated by the world half extents the draw was made on, ``S^-1 R S``: where they
        # differ, the matrix as drawn would shear. Equal half extents give a ratio of exactly 1.
        del shape
        matrix = self.matrix[index][a]
        if self._remaps[index][a] is not None:
            return matrix
        half = self._half_extents[index][a]
        turned = matrix.clone()
        turned[0, :-1, :-1] *= (half[None, :] / half[:, None]).to(matrix.dtype)
        return turned

    def _axis_remap(self, index: int, a: int) -> AxisRemap | None:
        return self._remaps[index][a]

    @classmethod
    def _index_remap(cls, matrix: torch.Tensor) -> AxisRemap | None:
        """The exact index remap this draw is, or ``None`` if it must be sampled: ``matrix`` is a
        signed permutation exactly for a quarter turn."""
        return signed_permutation(matrix[0, :-1, :-1], SIGNED_PERMUTATION_ATOL_FLOAT32)

    @classmethod
    def _draw_shape(cls, remap: AxisRemap | None, shape: list[int]) -> list[int]:
        """The spatial extents a draw lands on: a quarter turn carries each extent with the axis it
        reads, a sampled draw spans the extent it is given."""
        if remap is None:
            return list(shape)
        return remap_shape(shape, remap)

    def _reorient(self, index: int, a: int, matrix: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        # A sampled draw stays sampled: its conjugated matrix is no quarter turn, even where rounding says so.
        remap = Rotate._index_remap(matrix) if self._remaps[index][a] is not None else None
        if remap is None:
            return self._sample(matrix, tensor)
        # apply_remap materialises, so the copy never aliases the tensor it was drawn from.
        return apply_remap(tensor, remap)

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return self._reorient(index, a, self._grid_matrix(index, a, list(tensor.shape[1:])), tensor)

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return self._reorient(index, a, self._grid_matrix(index, a, list(tensor.shape[1:])).inverse(), tensor)

    def _patch_locality(self, index: int, a: int, cache_attribute: Attribute) -> PatchLocality:
        # Permuting and mirroring voxels is the bijection ORIENTATION promises; any angle is a REGRID.
        if self._remaps[index][a] is None:
            return PatchLocality(LocalityKind.REGRID)
        return PatchLocality(LocalityKind.ORIENTATION)

    def _stream_shape(self, index: int, a: int, shape: list[int]) -> list[int]:
        return Rotate._draw_shape(self._remaps[index][a], list(shape))

    def _stream_region_source(
        self,
        index: int,
        a: int,
        target_slices: tuple[slice, ...],
        source_spatial_shape: list[int],
    ) -> list[slice]:
        remap = self._remaps[index][a]
        if remap is None:
            return super()._stream_region_source(index, a, target_slices, source_spatial_shape)
        return remap_region(target_slices, source_spatial_shape, remap)


class Scale(EulerTransform):
    """Scale a copy about the volume centre."""

    def __init__(self, s_std: float = 0.2):
        super().__init__()
        self.s_std = s_std

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        scale = torch.Tensor.repeat(
            torch.exp2(torch.randn(len(shapes)) * self.s_std).unsqueeze(1),
            [1, len(shapes[0])],
        )
        self.matrix[index] = [torch.unsqueeze(_scale_matrix(value), dim=0) for value in scale]
        return shapes


class Flip(DataAugmentation):
    def __init__(self, f_prob: list[float] = [0.33, 0.33, 0.33], vector_field: bool = False) -> None:
        super().__init__()
        self.f_prob = f_prob
        self.vector_field = vector_field
        self.flip: dict[int, list[list[int]]] = {}
        self.directions: dict[int, list[np.ndarray]] = {}

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        rank = len(shapes[0])
        if len(self.f_prob) > rank:
            # The default names three axes.
            raise AugmentationError(
                f"'Flip' draws on {len(self.f_prob)} axes (f_prob={self.f_prob}), and the case has {rank}.",
                f"Give one probability per axis: f_prob: {[0.33] * rank}.",
            )
        dims = [1, 2, 3][: len(self.f_prob)]
        # The grids' directions, which a vector field's components are reflected through: a test-time copy's
        # inverse reads them as a training draw's does.
        self.directions[index] = [
            Flip._direction(attribute, len(shape)) for attribute, shape in zip(caches_attribute, shapes, strict=True)
        ]
        if os.environ.get("KONFAI_STATE") == str(State.PREDICTION):
            # Test-time copies take the distinct mirrors in turn, from the axes f_prob allows: none is drawn
            # twice before all have come, and none is the identity.
            axes = [dim for dim, prob in zip(dims, self.f_prob, strict=True) if prob > 0]
            mirrors = [list(c) for size in range(1, len(axes) + 1) for c in itertools.combinations(axes, size)]
            self.flip[index] = [mirrors[copy % len(mirrors)] if mirrors else [] for copy in range(len(shapes))]
            return shapes
        prob = torch.rand((len(shapes), len(self.f_prob))) < torch.tensor(self.f_prob)
        self.flip[index] = [torch.tensor(dims)[mask].tolist() for mask in prob]
        return shapes

    @staticmethod
    def _direction(attribute: Attribute, dim: int) -> np.ndarray:
        """The grid's direction matrix, whose column ``j`` is voxel axis ``j``'s world direction; the
        identity for a tensor that carries no geometry of its own rank."""
        if "Direction" in attribute:
            direction = attribute.get_np_array("Direction")
            if direction.size == dim * dim:
                return direction.reshape(dim, dim)
        return np.eye(dim)

    def _flip(self, tensor: torch.Tensor, index: int, a: int) -> torch.Tensor:
        dims = self.flip[index][a]
        result = flip(tensor, dims)
        # With the header kept, mirroring voxel axis j mirrors the world about the plane normal to that
        # axis's direction, so a vector (channels in world x, y, z order) is reflected by I - 2 u u^T, u
        # the direction's column j (j = tensor.dim() - 1 - dim, tensor axes being reversed). Negating
        # component j is that reflection only for an identity direction. Enable ``vector_field`` only
        # where the tensors are single-channel or genuine vector fields.
        if self.vector_field and tensor.shape[0] == tensor.dim() - 1:
            for dim in dims:
                axis = self.directions[index][a][:, tensor.dim() - 1 - dim]
                projection = sum(float(u) * result[c] for c, u in enumerate(axis) if u)
                for c, u in enumerate(axis):
                    if u:
                        result[c] -= 2 * float(u) * projection
        return result

    def _patch_locality(self, index: int, a: int, cache_attribute: Attribute) -> PatchLocality:
        # A mirror is a bijection on the voxels (ORIENTATION). Negating a component channel is a
        # per-voxel map, but it changes the values, so a later GLOBAL_STAT cannot seed from the stored volume.
        return PatchLocality(LocalityKind.ORIENTATION, preserves_statistics=False if self.vector_field else None)

    def _stream_region_source(
        self,
        index: int,
        a: int,
        target_slices: tuple[slice, ...],
        source_spatial_shape: list[int],
    ) -> list[slice]:
        # ``flip`` holds channel-first tensor dims, so spatial axis k is dim k + 1.
        dims = self.flip[index][a]
        remap: AxisRemap = [(k, (k + 1) in dims) for k in range(len(target_slices))]
        return remap_region(target_slices, source_spatial_shape, remap)

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return self._flip(tensor, index, a)

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return self._flip(tensor, index, a)


class Permute(DataAugmentation):
    def __init__(self, prob_permute: list[float] | None = [0.5, 0.5]) -> None:
        super().__init__()
        if prob_permute and len(prob_permute) != 2:
            raise AugmentationError(
                f"Permute.prob_permute takes two probabilities, one per axis swap; got {prob_permute}.",
                "Give two values, or none to apply each swap to one of exactly two copies.",
            )
        self._permute_dims = torch.tensor([[0, 2, 1, 3], [0, 3, 1, 2]])
        self.prob_permute = prob_permute
        self.permute: dict[int, torch.Tensor] = {}

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        if len(shapes):
            dim = len(shapes[0])
            if dim != 3:
                raise AugmentationError(f"Permute swaps the axes of a 3D volume; this case has {dim} spatial axes.")
            if self.prob_permute:
                self.permute[index] = torch.rand((len(shapes), len(self.prob_permute))) < torch.tensor(
                    self.prob_permute
                )
            else:
                if len(shapes) != 2:
                    raise AugmentationError(
                        f"Permute without prob_permute applies each of its two axis swaps to one copy, so it "
                        f"needs 2 copies; got {len(shapes)}.",
                        "Set nb to 2, or give prob_permute two probabilities.",
                    )
                self.permute[index] = torch.eye(2, dtype=torch.bool)
            for i in range(len(shapes)):
                shapes[i] = remap_shape(shapes[i], self._axis_remap(index, i))
                _carry_spacing(caches_attribute[i], self._axis_remap(index, i))
        return shapes

    def _source_axes(self, index: int, a: int) -> list[int]:
        """Which source spatial axis each output spatial axis is drawn from, for copy *a*."""
        axes = list(range(3))
        for permute in self._permute_dims[self.permute[index][a]]:
            axes = [axes[dim - 1] for dim in permute[1:]]
        return axes

    # Reordering axes moves every voxel and touches none: a bijection, which ORIENTATION promises.
    locality = LocalityKind.ORIENTATION

    def _axis_remap(self, index: int, a: int) -> AxisRemap:
        # Output axis k is source axis ``_source_axes()[k]``, never mirrored.
        return [(axis, False) for axis in self._source_axes(index, a)]

    def _stream_shape(self, index: int, a: int, shape: list[int]) -> list[int]:
        return remap_shape(shape, self._axis_remap(index, a))

    def _stream_region_source(
        self,
        index: int,
        a: int,
        target_slices: tuple[slice, ...],
        source_spatial_shape: list[int],
    ) -> list[slice]:
        return remap_region(target_slices, source_spatial_shape, self._axis_remap(index, a))

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        for permute in self._permute_dims[self.permute[index][a]]:
            tensor = tensor.permute(tuple(permute))
        return tensor

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        for permute in reversed(self._permute_dims[self.permute[index][a]]):
            tensor = tensor.permute(tuple(np.argsort(permute)))
        return tensor


#: Voxels one chunk of an Elastix warp evaluates at once: the float64 corner walk holds tens of
#: bytes per voxel, so the sampling grid is filled in chunks and only the grid stands at the peak.
_ELASTIX_CHUNK_VOXELS = 1 << 21


class Elastix(DataAugmentation):
    """A random cubic-B-spline elastic warp, drawn as a control-point lattice per copy.

    The only state of a draw is its lattice (a :class:`DisplacementStage`, O(control points)); the
    displacement at a voxel is evaluated lazily with the order-3 kernel ITK uses
    (``konfai.data.sampling``), so a region computes exactly its part and the copies stream.

    ``grid_spacing`` and ``max_displacement`` are in the case's world units (its header spacing; a
    headerless case counts voxels). Control values are uniform in ``[-max_displacement,
    max_displacement]`` and the kernel is a convex combination of them, so no voxel's displacement
    exceeds ``max_displacement``.
    """

    # REGRID rather than HALO keeps the pull exactly the mapped box.
    locality = LocalityKind.REGRID
    measures_at_run = True

    def __init__(self, grid_spacing: int = 16, max_displacement: int = 16) -> None:
        super().__init__()
        self.grid_spacing = grid_spacing
        self.max_displacement = max_displacement
        #: Per case index, per selected copy: the drawn lattice and the case grid it warps.
        self.draws: dict[int, list[tuple[DisplacementStage, Grid]]] = {}

    def reset_state(self, index: int | None = None) -> None:
        super().reset_state(index)
        if index is None:
            self.draws.clear()
        else:
            self.draws.pop(index, None)

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        self.draws[index] = []
        for shape, cache_attribute in zip(shapes, caches_attribute, strict=False):
            dim = len(shape)
            grid, _missing = Grid.from_header(list(shape), cache_attribute, "the case this draw warps")
            # The transform domain covers the volume's physical footprint (voxel edges), and the
            # coefficient grid is what sitk.BSplineTransform(order=3) stores for it.
            physical_xyz = np.array(list(reversed(shape)), dtype=np.float64) * grid.spacing_xyz
            mesh_xyz = np.maximum(1, (physical_xyz / float(self.grid_spacing) + 0.5).astype(np.int64))
            node_spacing_xyz = physical_xyz / mesh_xyz
            domain_origin_xyz = grid.origin_xyz - grid.direction_xyz @ (0.5 * grid.spacing_xyz)
            coefficient_grid = Grid(
                tuple(int(nodes) + 3 for nodes in reversed(mesh_xyz)),
                domain_origin_xyz - grid.direction_xyz @ node_spacing_xyz,
                node_spacing_xyz,
                grid.direction_xyz,
            )
            control = torch.rand((dim, *(int(nodes) + 3 for nodes in reversed(mesh_xyz))), dtype=torch.float64)
            control = (control - 0.5) * (2.0 * self.max_displacement)
            self.draws[index].append((DisplacementStage(coefficient_grid, control.numpy(), order=3), grid))
        return shapes

    def _stream_region_source(
        self,
        index: int,
        a: int,
        target_slices: tuple[slice, ...],
        source_spatial_shape: list[int],
    ) -> list[slice]:
        # |displacement| <= max_displacement per world component by convexity, so an index axis
        # reaches that row's L1 norm times the bound, plus one voxel for the far interpolation tap.
        _stage, grid = self.draws[index][a]
        rank = len(source_spatial_shape)
        row_reach_xyz = np.abs(grid.world_to_index.matrix).sum(axis=1)
        pull: list[slice] = []
        for k, (part, extent) in enumerate(zip(target_slices, source_spatial_shape, strict=True)):
            reach = int(np.ceil(self.max_displacement * float(row_reach_xyz[rank - 1 - k]))) + 1
            start = max(0, part.start - reach)
            stop = min(extent, part.stop + reach)
            pull.append(slice(start, max(stop, start + 1)))
        return pull

    def _measured_region_source(
        self,
        index: int,
        a: int,
        target_slices: tuple[slice, ...],
        source_spatial_shape: list[int],
    ) -> list[slice]:
        # The draw's lattice walked along the region's faces: a smooth draw does not fold, so they
        # bound the region (konfai.data.sampling.walked_window).
        del source_spatial_shape
        stage, grid = self.draws[index][a]
        return list(walked_window(grid.sub_grid(tuple(target_slices)), grid, (stage,)))

    def _sampling_grid(
        self,
        stage: DisplacementStage,
        grid: Grid,
        target: tuple[slice, ...],
        source: tuple[slice, ...],
        device: torch.device,
    ) -> torch.Tensor:
        """Where each target voxel samples from, normalised on the source block for ``grid_sample``.

        Per target voxel: its world point, plus the lattice's displacement there, back to a
        continuous index. Filled slab by slab along the first target axis.
        """
        target_shape = tuple(int(part.stop - part.start) for part in target)
        rank = len(target_shape)
        starts = torch.tensor([float(part.start) for part in reversed(source)], dtype=torch.float64, device=device)
        spans = torch.tensor(
            [float(part.stop - part.start - 1) for part in reversed(source)], dtype=torch.float64, device=device
        )
        out = torch.empty((*target_shape, rank), dtype=torch.float32, device=device)
        plane = int(np.prod(target_shape[1:], dtype=np.int64)) if rank > 1 else 1
        rows = max(1, _ELASTIX_CHUNK_VOXELS // max(1, plane))
        for begin in range(0, target_shape[0], rows):
            slab = (slice(target[0].start + begin, min(target[0].stop, target[0].start + begin + rows)), *target[1:])
            axes = [torch.arange(part.start, part.stop, dtype=torch.float64, device=device) for part in slab]
            mesh = torch.meshgrid(*axes, indexing="ij")
            index_xyz = torch.stack(list(reversed(mesh)), dim=-1)
            world = _apply(index_xyz, grid.index_to_world, device)
            world = world + _displacement_at(stage, world, device)
            coordinates = _to_index(world, grid, device)
            local = torch.where(
                spans > 0, (coordinates - starts) * 2.0 / spans.clamp(min=1.0) - 1.0, torch.zeros_like(coordinates)
            )
            out[begin : begin + (slab[0].stop - slab[0].start)] = local.to(torch.float32)
        return out

    def _warp(
        self,
        stage: DisplacementStage,
        grid: Grid,
        tensor: torch.Tensor,
        source: tuple[slice, ...],
        target: tuple[slice, ...],
    ) -> torch.Tensor:
        # Integer tensors are label maps: nearest-neighbour keeps class ids intact.
        mode = "nearest" if not tensor.dtype.is_floating_point else "bilinear"
        sampling = self._sampling_grid(stage, grid, target, source, tensor.device).unsqueeze(0)
        return (
            F.grid_sample(
                tensor.type(torch.float32).unsqueeze(0),
                sampling,
                align_corners=True,
                mode=mode,
                padding_mode="border",
            )
            .type(tensor.dtype)
            .squeeze(0)
        )

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        stage, grid = self.draws[index][a]
        whole = tuple(slice(0, int(extent)) for extent in tensor.shape[1:])
        return self._warp(stage, grid, tensor, whole, whole)

    def _stream_region(
        self, name: str, index: int, a: int, tensor: torch.Tensor, context: RegionContext
    ) -> torch.Tensor:
        stage, grid = self.draws[index][a]
        return self._warp(stage, grid, tensor, tuple(context.source), tuple(context.target))

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        raise AugmentationError(
            "Elastix cannot be undone.", "Drop it from the test-time augmentations: their copies are undone."
        )
