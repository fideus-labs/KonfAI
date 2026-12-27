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

"""SimpleITK-based helpers for geometric transforms, resampling, and masking."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None  # type: ignore[assignment]

from konfai.utils.errors import TransformError

if TYPE_CHECKING:
    from konfai.data.geometry import AffineMap, AffineStage, DisplacementStage, Grid, SpatialStages, WorldBox
    from konfai.utils.dataset import Dataset


def _require_simpleitk() -> None:
    """Raise a clear project error when an ITK-only path is used without SimpleITK."""
    if sitk is None:
        raise TransformError("SimpleITK is required for this operation. Install it with `pip install konfai[itk]`.")


def read_displacement_field(path: str | Path) -> sitk.Image:
    """A displacement field, from an ITK image file OR an NGFF RFC-5 OME-Zarr store.

    A field written as a store cannot go through ``sitk.ReadImage``, and reading it as an ordinary
    image yields one third of the field. This is the one place that knows how to open either form.

    The result is ``sitkVectorFloat64``: what ``DisplacementFieldTransform`` requires.
    """
    _require_simpleitk()
    path = Path(path)
    if not path.is_dir():
        return sitk.ReadImage(str(path), sitk.sitkVectorFloat64)

    from konfai.utils.dataset import data_to_image, ome_zarr_attributes
    from konfai.utils.ome_zarr import get_ome_zarr_info, is_displacement_field, read_ome_zarr_data_slice

    if not is_displacement_field(path):
        raise TransformError(
            f"'{path}' is an OME-Zarr image, not a displacement field: its component axis is not "
            "typed as an NGFF RFC-5 displacement.",
            "A three-component volume is a perfectly ordinary image, so the store's own declaration "
            "is the only thing that tells them apart: write the field with "
            "write_ome_zarr(displacement_field=True).",
        )
    axes = get_ome_zarr_info(path)["axes"]
    n_axes = 1 + sum(axis in axes for axis in ("z", "y", "x"))  # channel-first C[Z]YX
    data, metadata = read_ome_zarr_data_slice(path, tuple(slice(None) for _ in range(n_axes)))
    # Reconstruct the physical grid from RFC-5 metadata before building the ITK field.
    field = data_to_image(data, ome_zarr_attributes(metadata))
    return sitk.Cast(field, sitk.sitkVectorFloat64)


#: The pixels of one slab a streamed field statistic reads: with its derivatives and determinants, ~200 B each.
FIELD_SLAB_VOXELS = 2**21


def open_field(
    dataset: Dataset, group: str, name: str
) -> tuple[Callable[[tuple[slice, ...]], np.ndarray], list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A stored displacement field opened for region reads: a reader of ``[c, z, y, x]`` regions (float64),
    its shape, origin, direction (3x3), spacing, and the matrix taking a world offset to grid indices.

    A region is read off the store alone where the store serves bounded reads. A compressed MetaImage, a
    gzipped NIfTI or an NRRD decodes the whole volume for every region asked of it, so such a field is read
    whole once and the regions are sliced from it: the declared whole-volume route ``Dataset.iter_data_blocks``
    takes for the same stores.
    """
    shape, attributes = dataset.get_infos(group, name)
    if dataset.bounded_region_reads(group, name):

        def read(region: tuple[slice, ...]) -> np.ndarray:
            return np.asarray(dataset.read_data_slice(group, name, region)[0], dtype=np.float64)

    else:
        whole = dataset.read_data(group, name)[0]

        def read(region: tuple[slice, ...]) -> np.ndarray:
            return np.asarray(whole[region], dtype=np.float64)

    origin, spacing = attributes.get_np_array("Origin"), attributes.get_np_array("Spacing")
    direction = attributes.get_np_array("Direction").reshape(3, 3)
    return read, shape, origin, direction, spacing, np.linalg.inv(direction @ np.diag(spacing))


def _slab_planes(shape: list[int]) -> int:
    return max(1, FIELD_SLAB_VOXELS // (shape[2] * shape[3]))


def field_reach(dataset: Dataset, group: str, name: str) -> float:
    """The longest displacement a stored field holds, in world units, read in slabs of ``FIELD_SLAB_VOXELS``."""
    read, shape, *_ = open_field(dataset, group, name)
    planes, longest = _slab_planes(shape), 0.0
    for first in range(0, shape[1], planes):
        block = read((slice(None), slice(first, min(first + planes, shape[1])), slice(None), slice(None)))
        longest = max(longest, float(np.sqrt((block**2).sum(axis=0)).max(initial=0.0)))
    return longest


def _along(values: np.ndarray, axis: int) -> np.ndarray:
    """The central differences of ``values`` along ``axis`` (``np.gradient``), 0 where it is one pixel thick."""
    return np.gradient(values, axis=axis) if values.shape[axis] > 1 else np.zeros_like(values)


def field_jacobian_determinant(block: np.ndarray, to_index: np.ndarray) -> np.ndarray:
    """``det(I + du/dx)`` at every pixel of a field block ``[c, z, y, x]`` (components x, y, z in world units):
    central differences along the grid's axes (one-sided at the block's faces, as ``np.gradient`` takes them),
    taken to world axes through ``to_index``, the matrix from a world offset to grid indices. A block one pixel
    thick along an axis has no derivative there."""
    # With G the derivatives along the grid's axes and T = to_index, I + G T = (T^-1 + G) T.
    a, b, c = (
        [_along(component, axis) + shift for axis, shift in zip((2, 1, 0), row, strict=True)]
        for component, row in zip(block, np.linalg.inv(to_index), strict=True)
    )
    determinant = a[0] * (b[1] * c[2] - b[2] * c[1])
    determinant -= a[1] * (b[0] * c[2] - b[2] * c[0])
    determinant += a[2] * (b[0] * c[1] - b[1] * c[0])
    return determinant * np.linalg.det(to_index)


def field_jacobian_determinants(values: np.ndarray, core: tuple[slice, ...], to_index: np.ndarray) -> np.ndarray:
    """:func:`field_jacobian_determinant` over the ``core`` (z, y, x slices) of a displacement field ``values``
    (``[c, z, y, x]``). The differences run through the pixels around the core: a patch read with one pixel of halo past
    its slot, clamped at the field's faces, gets the whole field's. Slabs of planes with one plane of halo on each side
    bound the working set to ``FIELD_SLAB_VOXELS``."""
    determinant = np.empty(values[0][core].shape)
    first, last = core[0].indices(values.shape[1])[:2]
    planes = _slab_planes(list(values.shape))
    for start in range(first, last, planes):
        low, stop = max(start - 1, 0), min(start + planes, last)
        slab = field_jacobian_determinant(values[:, low : stop + 1].astype(np.float64), to_index)
        determinant[start - first : stop - first] = slab[(slice(start - low, stop - low), *core[1:])]
    return determinant


#: The sufficient statistics of a field's Jacobian determinant over some pixels: how many, how many folded
#: (``det <= 0``), the lowest determinant, then how many logs, their sum and the sum of their squares (the
#: determinant clipped to ``[1e-9, 1e9]`` first, so a fold counts as a vanishing volume rather than being left out).
JacobianSums = tuple[int, int, float, int, float, float]


def field_jacobian_sums(
    determinant: np.ndarray,
    core: tuple[slice, ...],
    spatial: tuple[int, ...],
    mask: np.ndarray | None = None,
    offset: float = 0.0,
    margin: int = 0,
) -> JacobianSums:
    """The :data:`JacobianSums` of the ``determinant`` (:func:`field_jacobian_determinants`) over the ``core`` (z, y, x
    slices) of a field of ``spatial`` shape; with a ``mask`` (of that shape, bool), over the pixels of the core inside
    it.

    The logs are of the determinant plus ``offset``, over the pixels at least ``margin`` from the field's faces: a
    patch read with ``margin`` pixels of halo, clamped at the field's faces, then leaves out the field's own border
    and nothing inside it, so patches log the pixels the whole field does. An axis one pixel thick (a 2-D field's
    third) has no border; a field no thicker than twice the margin along another has no log.
    """
    inner = []
    for axis, extent in zip(core, spatial, strict=True):
        start, stop = axis.indices(extent)[:2]
        low, high = (max(start, margin), min(stop, extent - margin)) if extent > 1 else (start, stop)
        inner.append(slice(low - start, max(high - start, 0)))
    inside = np.ones(determinant.shape, dtype=bool) if mask is None else mask[core]
    count = folded = logged = 0
    lowest, log_sum, log_squares = float("inf"), 0.0, 0.0
    for plane, held in zip(determinant, inside, strict=True):
        scored = plane[held]
        count, folded = count + scored.size, folded + int((scored <= 0).sum())
        lowest = min(lowest, float(scored.min(initial=np.inf)))
    for plane, held in zip(determinant[tuple(inner)], inside[tuple(inner)], strict=True):
        logs = np.log(np.clip(plane[held] + offset, 1e-9, 1e9))
        logged += logs.size
        log_sum, log_squares = log_sum + float(logs.sum()), log_squares + float((logs**2).sum())
    return count, folded, lowest, logged, log_sum, log_squares


def jacobian_statistics(sums: Iterable[JacobianSums]) -> dict[str, float]:
    """How regular the map a displacement field stores is, from the :func:`field_jacobian_sums` of the blocks that
    cover it once: the fraction of pixels where it folds, the lowest determinant, and the standard deviation of the
    log of the determinant. NaN over no pixel (an empty mask)."""
    blocks = list(sums)
    count, folded = sum(block[0] for block in blocks), sum(block[1] for block in blocks)
    logged, log_sum = sum(block[3] for block in blocks), sum(block[4] for block in blocks)
    log_squares = sum(block[5] for block in blocks)
    return {
        "folded_fraction": folded / count if count else float("nan"),
        "min": min(block[2] for block in blocks) if count else float("nan"),
        "sd_log": float(np.sqrt(max(log_squares / logged - (log_sum / logged) ** 2, 0.0))) if logged else float("nan"),
    }


#: Where each second derivative of a pair of axes sits among the six distinct ones.
_HESSIAN = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])


def field_regularity_statistics(
    read: Callable[[tuple[slice, ...]], np.ndarray], shape: list[int], to_index: np.ndarray
) -> dict[str, float]:
    """How smooth and how large the map a displacement field stores is, over the field's grid: its bending energy,
    the mean over its pixels of every squared second derivative ``d2u_c / dx_i dx_j`` (world axes, so in 1/mm^2
    for a field in mm), and the length of its displacements (mean, 95th percentile, maximum).

    ``read``, ``shape`` and ``to_index`` as :func:`open_field` hands them back. The second derivatives are central
    differences of central differences along the grid's axes (one-sided at its faces, as ``np.gradient`` takes
    them), taken to world axes through ``to_index`` on both sides; the field is read in slabs of planes with two
    planes of halo on each side, so every derivative is the whole field's.
    """

    planes = max(1, _slab_planes(shape) // 3)  # a pixel holds six second derivatives per component
    metric = to_index @ to_index.T
    bending, lengths = 0.0, []
    for first in range(0, shape[1], planes):
        last = min(first + planes, shape[1])
        low, high = max(first - 2, 0), min(last + 2, shape[1])
        block = read((slice(None), slice(low, high), slice(None), slice(None))).astype(np.float64, copy=False)
        core = slice(first - low, last - low)
        # d2u_c / d(index_a) d(index_b), a and b along x, y, z: derivatives along two axes commute, so six are taken of
        # the nine, and only those along z read the halo. The squares in world axes come from their products over the
        # slab: |T' H T|^2 = sum G G H H, G = T T'.
        along_z = _along(block, 1)
        zz = _along(along_z, 1)[:, core]
        block, along_z = block[:, core], along_z[:, core]
        along_x, along_y = _along(block, 3), _along(block, 2)
        xx, xy, xz = (_along(first, 3) for first in (along_x, along_y, along_z))
        yy, yz = (_along(first, 2) for first in (along_y, along_z))
        hessian = np.stack([second.ravel() for second in (xx, xy, xz, yy, yz, zz)])
        products = (hessian @ hessian.T)[_HESSIAN][:, :, _HESSIAN]
        bending += float(np.einsum("ac,bd,abcd->", metric, metric, products))
        lengths.append(np.sqrt((block**2).sum(0)).ravel().astype(np.float32))
    length = np.concatenate(lengths)
    return {
        "bending_energy": bending / length.size,
        "displacement_mean": float(length.mean()),
        "displacement_p95": float(np.percentile(length, 95)),
        "displacement_max": float(length.max()),
    }


def displace_points(points: np.ndarray, dataset: Dataset, group: str, name: str) -> np.ndarray:
    """``points`` (``[N, 3]``, LPS) moved by a stored displacement field, read at the pixels around each point
    alone when the store reads a region (whole otherwise): a 2x2x2 block that SimpleITK interpolates where it sits
    in the field, with the same pixels, weights and outside-the-field rule as ``DisplacementFieldTransform`` on the
    whole field."""
    _require_simpleitk()
    read, shape, origin, direction, spacing, to_index = open_field(dataset, group, name)
    size = np.array(shape[:0:-1])  # (x, y, z)
    moved = np.array(points, dtype=np.double)
    for point in moved:
        # The pixel below the point and the next one, pulled inside the field at its faces, where ITK clamps
        # to the face pixel and returns no displacement beyond it.
        start = np.clip(np.floor(to_index @ (point - origin)).astype(int), 0, np.maximum(size - 2, 0))
        stop = np.minimum(start + 2, size)
        block = read((slice(None), *map(slice, start[::-1], stop[::-1])))
        local = sitk.GetImageFromArray(np.moveaxis(block, 0, -1), isVector=True)
        local.SetSpacing(spacing.tolist())
        local.SetDirection(direction.ravel().tolist())
        local.SetOrigin((origin + direction @ (spacing * start)).tolist())
        point[:] = sitk.DisplacementFieldTransform(local).TransformPoint(point.tolist())
    return moved


def _linear_map(transform: sitk.Transform) -> AffineMap:
    """The exact world map of a linear transform: ``T(p) = M p + T(0)``.

    ``M`` comes from ``GetMatrix`` where the type has one, past the center/translation
    parameterization that differs between Euler, Similarity, Scale and Affine, and from
    ``T(e_k) - T(0)`` otherwise. Probing is sound HERE and nowhere else in this file: for an affine
    map the columns are the map exactly, while for a non-linear one the same arithmetic measures a
    local gradient and under-bounds.
    """
    from konfai.data.geometry import AffineMap

    rank = int(transform.GetDimension())
    offset = np.asarray(transform.TransformPoint((0.0,) * rank), dtype=np.float64)
    if hasattr(transform, "GetMatrix"):
        matrix = np.asarray(transform.GetMatrix(), dtype=np.float64).reshape(rank, rank)
    else:
        basis = np.eye(rank)
        columns = [
            np.asarray(transform.TransformPoint(tuple(basis[k])), dtype=np.float64) - offset for k in range(rank)
        ]
        matrix = np.stack(columns, axis=1)
    return AffineMap(matrix, offset)


def _grid_of_image(image: sitk.Image) -> Grid:
    from konfai.data.geometry import Grid

    rank = int(image.GetDimension())
    return Grid(
        tuple(int(extent) for extent in reversed(image.GetSize())),
        np.asarray(image.GetOrigin(), dtype=np.float64),
        np.asarray(image.GetSpacing(), dtype=np.float64),
        np.asarray(image.GetDirection(), dtype=np.float64).reshape(rank, rank),
    )


def physical_point_to_index(grid: Grid) -> np.ndarray:
    """The world-to-index matrix ITK holds for ``grid`` (``ImageBase::m_PhysicalPointToIndex``).

    ITK inverts ``direction @ diag(spacing)`` through a singular value decomposition, whose last bits
    are not the exact inverse's (on a signed permutation, terms of an ulp's order where the exact
    inverse has zeros); a nearest pick on a half-pixel tie follows them. Read off an image of that
    geometry at origin zero, where a unit vector's continuous index is the matrix's column exactly.
    Without SimpleITK no route runs ITK, and the exact inverse stands in.
    """
    if sitk is None:
        return grid.world_to_index.matrix
    image = sitk.Image([1] * grid.rank, sitk.sitkUInt8)
    _, spacing, direction = grid.itk_geometry()
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    return np.array([image.TransformPhysicalPointToContinuousIndex(tuple(axis)) for axis in np.eye(grid.rank)]).T


def _displacement_stage(
    grid: Grid, values: np.ndarray, order: int, what: str, dtype: np.dtype | type = np.float64
) -> DisplacementStage:
    """A stage over ``values``, component-first ``(rank, *grid)``, contiguous in ``dtype``: one copy
    where they are not that already, none where they are.

    ``dtype`` is a CEILING, not a target: the values are held at the width the STORE holds them at,
    never widened past it. So float64, the default ceiling and the bit-exact contract with
    SimpleITK, narrows nothing that was stored wide and lets a float32 store stay float32. A caller
    whose coordinate walk runs in float32 lowers the ceiling to float32, the trade
    ``precision: fast`` names, and there a genuinely float64 field does narrow. Anything not already
    float32 or float64 is converted to the ceiling: SimpleITK has no pixel type for those widths.
    """
    from konfai.data.geometry import DisplacementStage

    ceiling = np.dtype(dtype)
    stored = np.asarray(values).dtype
    held = stored if stored.kind == "f" and np.float32().itemsize <= stored.itemsize <= ceiling.itemsize else ceiling
    values = np.ascontiguousarray(values, dtype=held)
    if not np.isfinite(values).all():
        raise TransformError(
            f"{what} carries a non-finite displacement value, so no bound on its reach exists.",
            "A NaN or infinite coefficient means the transform was written from a failed solve;"
            " re-export it, or drop it from 'transforms:'.",
        )
    return DisplacementStage(grid, values, order)


def decode_transform_stages(transform: sitk.Transform) -> SpatialStages:
    """A stored transform as geometry stages in APPLICATION order, or a refusal naming the type.

    ``CompositeTransform`` applies its member list in REVERSE (the last added runs first, though
    ``GetNthTransform(0)`` is the first added); the reversal is normalized here, once, so every
    consumer reads stages first-applied-first.
    """
    _require_simpleitk()
    if isinstance(transform, sitk.CompositeTransform):
        stages: list[AffineStage | DisplacementStage] = []
        for index in reversed(range(transform.GetNumberOfTransforms())):
            # Downcast restores the concrete type behind GetNthTransform's generic wrapper.
            stages.extend(decode_transform_stages(transform.GetNthTransform(index).Downcast()))
        return tuple(stages)
    from konfai.data.geometry import AffineStage

    if isinstance(transform, sitk.BSplineTransform):
        # One copy per component, into the stack: the images stay alive for as long as the views do.
        coefficients = transform.GetCoefficientImages()
        values = np.stack([sitk.GetArrayViewFromImage(component) for component in coefficients])
        return (
            _displacement_stage(
                _grid_of_image(coefficients[0]), values, int(transform.GetOrder()), "this BSpline transform"
            ),
        )
    if isinstance(transform, sitk.DisplacementFieldTransform):
        # One copy of the field: the view is (Z, Y, X, rank) with the components (x, y, z) fastest,
        # and the stage's component-first float64 layout is written straight from it.
        field = transform.GetDisplacementField()
        values = np.array(np.moveaxis(sitk.GetArrayViewFromImage(field), -1, 0), dtype=np.float64, order="C")
        return (_displacement_stage(_grid_of_image(field), values, 1, "this displacement field"),)
    if transform.IsLinear():
        return (AffineStage(_linear_map(transform)),)
    raise TransformError(
        f"A stored '{transform.GetName()}' decomposes into no bounded map: how far a target region"
        " reaches into its source is unknown, so the region it must read is unbounded.",
        "Convert it to a displacement field when it is written, or use a rigid/affine/BSpline"
        " transform, which all decompose.",
    )


def read_transform_stages(
    dataset: Any,
    group: str,
    name: str,
    box: Callable[[], WorldBox] | None = None,
    headers_only: bool = False,
    field_dtype: np.dtype | type = np.float64,
) -> SpatialStages:
    """The stored transform ``(group, name)`` of ``dataset`` as geometry stages in APPLICATION order.

    A displacement entry becomes its stage straight from the array the store hands over, on the grid
    its attributes describe, without passing through a SimpleITK image. Every other entry decodes
    through :func:`decode_transform_stages`, as does everything a store that serves transforms alone
    (``read_transform`` and nothing else) hands over.

    ``box`` answers the world box the caller will evaluate the map over, asked only of a field entry
    a store can serve by slice: that entry then comes back as its own sub-grid over the nodes linear
    interpolation reads there. Without it the whole entry is
    read, which is what a whole-volume call and the plan's own decode want. Only a displacement
    entry is windowed: an affine is a matrix and a BSpline a coarse control grid, both small.
    ``headers_only`` is the plan's read: a dense field comes back as NO stage at all, which is the
    identity, and its values are never touched. ``field_dtype`` is what a dense field's values are
    held in: float64 for the bit-exact walk, float32 for a caller whose walk runs in float32.
    """
    from konfai.data.geometry import Grid
    from konfai.utils.dataset import data_to_transform, is_displacement_entry

    read_data = getattr(dataset, "read_data", None)
    if read_data is None:
        return decode_transform_stages(dataset.read_transform(group, name))
    what = f"the displacement field '{group}' of case '{name}'"
    if headers_only:
        # The PLAN's read: a dense field answers as the identity and its values are never touched.
        # Everything else is coefficients, small and bounded exactly, so it decodes as usual.
        shape, header = dataset.get_infos(group, name)
        if is_displacement_entry(shape, header):
            return ()
        data, attribute = read_data(group, name)
        return decode_transform_stages(data_to_transform(data, attribute, name))
    window = None
    # A backend that cannot serve a slice reads whole, as it would for any window it was given.
    if box is not None and getattr(dataset, "read_data_slice", None) is not None:
        shape, header = dataset.get_infos(group, name)
        if is_displacement_entry(shape, header):
            grid = Grid.of([int(extent) for extent in shape[1:]], header, what)
            window = grid.node_window(box())
    if window is not None:
        data, attribute = dataset.read_data_slice(group, name, (slice(None), *window))
        return (_displacement_stage(grid.sub_grid(window), data, 1, what, field_dtype),)
    data, attribute = read_data(group, name)
    if not is_displacement_entry(np.shape(data), attribute):
        return decode_transform_stages(data_to_transform(data, attribute, name))
    return (
        _displacement_stage(
            Grid.of([int(extent) for extent in np.shape(data)[1:]], attribute, what), data, 1, what, field_dtype
        ),
    )


def encode_transform_stages(stages: SpatialStages) -> sitk.Transform:
    """Geometry stages, in APPLICATION order, as one SimpleITK transform: the decoder's inverse.

    An affine stage becomes an ``AffineTransform`` (matrix and translation, world units); a
    displacement stage of order 1 a ``DisplacementFieldTransform`` on its own grid, of order 3 a
    ``BSplineTransform`` from its coefficient images. ``CompositeTransform`` applies its members
    LAST-ADDED-FIRST, so the stages are added in reverse to run in order.
    """
    _require_simpleitk()
    from konfai.data.geometry import AffineStage

    members: list[sitk.Transform] = []
    for stage in stages:
        if isinstance(stage, AffineStage):
            rank = stage.map.rank
            affine = sitk.AffineTransform(rank)
            affine.SetMatrix(np.asarray(stage.map.matrix, dtype=np.float64).ravel().tolist())
            affine.SetTranslation(np.asarray(stage.map.translation, dtype=np.float64).tolist())
            members.append(affine)
            continue
        grid = stage.grid
        origin, spacing, direction = grid.itk_geometry()
        images = []
        for component in range(grid.rank):
            image = sitk.GetImageFromArray(np.ascontiguousarray(stage.values[component], dtype=np.float64))
            image.SetOrigin(origin)
            image.SetSpacing(spacing)
            image.SetDirection(direction)
            images.append(image)
        if stage.order == 1:
            field = sitk.Compose(images)
            members.append(sitk.DisplacementFieldTransform(field))
        else:
            members.append(sitk.BSplineTransform(images, int(stage.order)))
    if not members:
        raise TransformError(
            "encode_transform_stages() was given no stage to encode.",
            "Hand it the decoded stages of a transform; an identity is sitk.Transform(rank, sitk.sitkIdentity).",
        )
    if len(members) == 1:
        return members[0]
    composite = sitk.CompositeTransform(members[0].GetDimension())
    for member in reversed(members):
        composite.AddTransform(member)
    return composite


def invert_stages(stages: SpatialStages, rank: int) -> SpatialStages | None:
    """The exact inverse of an all-affine decoded map, or ``None`` when one is not algebraic.

    A BSpline or a field inverts by an iterative dense solve, and a field solved per region is not
    the restriction of the field solved once, so a non-affine inverse is ``None``.
    """
    from konfai.data.geometry import AffineMap, AffineStage

    if not all(isinstance(stage, AffineStage) for stage in stages):
        return None
    folded = AffineMap.identity(rank)
    for stage in stages:
        folded = folded.then(cast("AffineStage", stage).map)
    return (AffineStage(folded.inverted()),)
