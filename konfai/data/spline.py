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

"""scipy's ``ndimage.zoom`` (order 0, 1 and 3, ``mode='nearest'``) and scikit-image's ``resize``, in torch, to the bit.

The faces grid resamples with ``skimage.transform.resize`` (order 3, edge, no antialiasing, clipped to the input's
range), which is ``scipy.ndimage.zoom`` with ``grid_mode=True``; the zoom grid is ``scipy.ndimage.zoom`` with its
corners aligned. Neither library is a KonfAI dependency, so their arithmetic is written out here in the order their C
code runs it (``ni_splines.c``, ``NI_ZoomShift``): the same float64 operations in the same order give the same bits, on
the processor and on a card. A product and its sum are two operations: ``alpha=`` would round them once on a card.

A cubic B-spline interpolates through a prefilter that is an infinite recursion along every axis, but the recursion
forgets where it started as ``0.268^n``: a region of the result is read off a window of the volume ``HALO`` pixels wider
than its taps (``window_of``), the window prefiltered alone. A value so read differs from the whole volume's by at
most 16 float64 ulps of the volume's largest magnitude, or one float32 ulp of itself: only a value under about
``2^-25`` of the largest can differ by more than its ulp (an exact 0 against the last tail of a far impulse), and a NaN
reaches only the windows that hold it, where the whole volume's recursion spreads it over every pixel.
"""

import itertools
import math

import numpy as np
import torch

#: The pole of the cubic B-spline prefilter, ``sqrt(3) - 2``, as scipy writes it.
_POLE = -0.267949192431122706472553658494127633
#: Pixels scipy pads a ``mode='nearest'`` prefilter with (``_prepad_for_spline_filter``).
_NPAD = 12
#: Past this ratio of an axis's spacing to the finest, that coarse axis is resampled apart, by nearest neighbor.
ANISO_THRESHOLD = 3.0
#: Pixels the prefilter copies at once on the processor to run along the last axis, whose rows are scattered in memory.
_BLOCK = 1 << 24
#: Output pixels per tile of the tap sum: its temporaries stay in the processor's cache. A card's tile is four of them.
_TILE = 1 << 18
#: Pixels a resample through this module writes at once, when it cuts a volume into slabs to spare its float64 copies.
SLAB_VOXELS = 1 << 24
#: Pixels a window reads past a cubic B-spline's taps. The prefilter's error at a window's edge falls as ``0.268^n``,
#: under a float64's rounding of the volume's largest value (``2^-53``, times the prefilter's gain on three axes) past
#: about 30 pixels; what lies further, a NaN or a value's last tail, the window does not see.
HALO = 32


def _prefilter_axis(c: torch.Tensor) -> None:
    """``apply_filter`` along axis 0, in place, mode ``nearest`` (scipy's reflect initialization)."""
    n = len(c)
    if n < 2:
        return
    z = _POLE
    c *= (1.0 - z) * (1.0 - 1.0 / z)
    row, scaled = c.unbind(), torch.empty_like(c[0])
    # _init_causal_reflect: row 0 is updated in place, so the last term reads the running sum.
    z_i = z
    z_n = math.pow(z, n)
    c0 = row[0].clone()
    row[0].add_(torch.mul(row[n - 1], z_n, out=scaled))
    for i in range(1, min(n, 2 * HALO)):  # past them a row weighs under 1e-37
        row[0].add_(torch.mul(row[n - 1 - i], z_n, out=scaled).add_(row[i]).mul_(z_i))
        z_i *= z
    row[0].mul_(z / (1 - z_n * z_n)).add_(c0)
    for i in range(1, n):
        row[i].add_(torch.mul(row[i - 1], z, out=scaled))
    row[n - 1].mul_(z / (z - 1))
    for i in range(n - 2, -1, -1):
        torch.sub(row[i + 1], row[i], out=row[i]).mul_(z)


def _weights(cc: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Per output index: the first tap and the ``order + 1`` weights (``get_spline_interpolation_weights``)."""
    if order == 0:
        return np.floor(cc + 0.5).astype(np.int64), np.ones((cc.size, 1))
    floor = np.floor(cc)
    x = cc - floor
    weights = np.empty((cc.size, order + 1))
    if order == 1:
        weights[:, 0] = 1.0 - x
    else:  # 3
        y, z = x, 1.0 - x
        weights[:, 1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0
        weights[:, 2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
        weights[:, 0] = z * z * z / 6.0
    last = np.ones(cc.size)
    for tap in range(order):
        last -= weights[:, tap]
    weights[:, order] = last
    return floor.astype(np.int64) - order // 2, weights


def _add_taps(total: torch.Tensor, term: torch.Tensor, picks: list[list[torch.Tensor]], dim: int = -1) -> None:
    """Add to ``total`` the products of ``term`` over ``picks``, the taps and the weights of one axis after another,
    ``dim`` and those before it. Not a closure of :func:`_sum_taps`: one that calls itself is a cycle, which holds the
    source until the collector runs."""
    if not picks:
        total += term
        return
    (index, weights), *others = picks
    for tap in range(index.shape[1]):
        taken = term.index_select(dim, index[:, tap])
        if index.shape[1] > 1:  # one tap, order 0, weighs 1
            taken *= weights[:, tap].reshape(-1, *[1] * (-1 - dim))
        _add_taps(total, taken, others, dim - 1)


def _sum_taps(
    source: torch.Tensor,
    coordinates: list[np.ndarray],
    order: int,
    starts: list[int],
    extents: list[int],
    reverse: bool = False,
) -> torch.Tensor:
    """``NI_ZoomShift``'s sum over the last axes of ``source``: per output pixel, the taps in C order, each coefficient
    times its weights axis by axis, accumulated from 0. ``coordinates`` are continuous indices into ``source`` per axis;
    a tap past an edge reads the edge (mode ``nearest``). ``source`` is a window ``starts`` into a volume of ``extents``:
    the coordinates and the edges are the volume's. With ``reverse``, the sum and its rounding are those of the
    transposed volume, the last axis first. A coefficient times its first weights is shared by the pixels that read
    it."""
    taps = []
    for cc, start, extent in zip(coordinates, starts, extents, strict=True):
        first, weights = _weights(cc, order)
        taps.append((np.clip(first[:, None] + np.arange(order + 1), 0, extent - 1) - start, weights))
    lead = source.ndim - len(taps)
    turned = [*range(lead), *range(lead, source.ndim)[:: 1 if reverse else -1]]
    if not reverse:
        taps.reverse()
    # The axis weighted last, the one of the most sums, is the outermost in memory: its picks are whole rows.
    source = source.permute(turned)
    out = source.new_empty((*source.shape[:lead], *(len(index) for index, _ in taps)))
    tile = 4 * _TILE if source.is_cuda else _TILE
    steps = [max(1, min(size, tile // max(1, math.prod(out.shape[dim + 1 :])))) for dim, size in enumerate(out.shape)]
    for corner in itertools.product(*map(range, [0] * out.ndim, out.shape, steps)):
        part = tuple(slice(first, first + step) for first, step in zip(corner, steps, strict=True))
        reads, picks = list(part[:lead]), []
        for (index, weights), along in zip(taps, part[lead:], strict=True):
            low, high = int(index[along].min()), int(index[along].max())
            reads.append(slice(low, high + 1))
            picks.append([torch.from_numpy(array).to(source.device) for array in (index[along] - low, weights[along])])
        _add_taps(out[part].zero_(), source[tuple(reads)], picks[::-1])
    return out.permute(turned)


def _zoom_coordinates(n_in: int, n_out: int, corners: bool, shift: float) -> np.ndarray:
    """``NI_ZoomShift``'s source coordinate of each output index: ``(k + 0.5) n / m - 0.5`` (``grid_mode``, the
    extents aligned) or ``k (n - 1) / (m - 1)`` (the corners), plus the prefilter's padding."""
    if corners:
        zoom = (n_in - 1) / (n_out - 1) if n_out > 1 else 1.0
        cc = np.arange(n_out, dtype=np.float64) * zoom
    else:
        zoom = n_in / n_out
        cc = (np.arange(n_out, dtype=np.float64) + 0.5) * zoom - 0.5
    return cc + shift


def zoom_window(
    window: torch.Tensor,
    starts: list[int],
    extents: list[int],
    shape: tuple[int, ...],
    region: tuple[slice, ...],
    order: int,
    corners: bool = False,
    reverse: bool = False,
) -> torch.Tensor:
    """``region`` of ``scipy.ndimage.zoom(volume, ..., order=order, mode='nearest', grid_mode=not corners)`` of the
    ``extents``-long volume, in float64 on the window's device, read off ``window``, its part from ``starts`` on
    (:func:`window_of`); axes of ``window`` before the volume's are as many volumes. At order 3 the window is
    prefiltered as scipy prefilters the volume: padded by 12 of its edge pixels where it meets the volume's edges
    (``spline_filter(np.pad(volume, 12, 'edge'), 3, mode='nearest')``)."""
    if order not in (0, 1, 3):
        raise ValueError(f"spline order {order}: 0, 1 or 3")
    rank = len(extents)
    pads = [(0, 0)] * rank
    if order == 3:
        spatial = window.shape[-rank:]
        pads = [
            (_NPAD if start == 0 else 0, _NPAD if start + size == extent else 0)
            for start, size, extent in zip(starts, spatial, extents, strict=True)
        ]
        # np.pad, written into the one float64 copy the prefilter runs on.
        source = window.new_empty(
            (
                *window.shape[:-rank],
                *(before + size + after for size, (before, after) in zip(spatial, pads, strict=True)),
            ),
            dtype=torch.float64,
        )
        inside = source
        for axis, (size, (before, _)) in enumerate(zip(spatial, pads, strict=True)):
            inside = inside.narrow(axis - rank, before, size)
        inside.copy_(window)
        for axis, (before, after) in enumerate(pads):
            along = source.movedim(axis - rank, 0)
            along[:before] = along[before]
            along[len(along) - after :] = along[len(along) - after - 1]
        for axis in range(-rank, 0):
            along = source.movedim(axis, 0)
            if axis < -1 or source.is_cuda:
                _prefilter_axis(along)
                continue
            for block in along.split(max(1, _BLOCK * along.shape[1] // max(1, along.numel())), 1):
                rows = block.contiguous()
                _prefilter_axis(rows)
                block.copy_(rows)
    else:
        source = window.double()
    shift = float(_NPAD) if order == 3 else 0.0
    coordinates = [
        _zoom_coordinates(n, m, corners, shift)[part] for n, m, part in zip(extents, shape, region, strict=True)
    ]
    # The window's first pixel in the padded volume's indices, and the padded volume's extents.
    first = [int(start + shift) - before for start, (before, _) in zip(starts, pads, strict=True)]
    return _sum_taps(source, coordinates, order, first, [int(n + 2 * shift) for n in extents], reverse)


def window_of(
    extents: list[int],
    shape: tuple[int, ...],
    region: tuple[slice, ...],
    order: int,
    corners: bool = False,
    axis: int | None = None,
) -> list[slice]:
    """The part of a volume of ``extents`` that ``region`` of its resampling onto ``shape`` reads: the taps of the
    zoom and, at order 3, ``HALO`` pixels past them; with ``axis`` resampled apart (:func:`resample_region`), the
    slices picked along it, each whole."""
    window = []
    for dim, (n, m, part) in enumerate(zip(extents, shape, region, strict=True)):
        if axis is not None:
            picked = _picks(n, m, part)
            window.append(slice(int(picked.min()), int(picked.max()) + 1) if dim == axis else slice(0, n))
            continue
        first, stop, _ = part.indices(m)
        # The first tap of each end, as the sum reads it, clamped to the volume as mode 'nearest' clamps it.
        starts, _ = _weights(_zoom_coordinates(n, m, corners, 0.0)[[first, stop - 1]], order)
        low, high = np.clip([starts[0], starts[1] + order], 0, n - 1)
        reach = HALO if order == 3 else 0
        window.append(slice(max(0, int(low) - reach), min(n, int(high) + 1 + reach)))
    return window


def _picks(n: int, m: int, part: slice) -> np.ndarray:
    """The slice of ``n`` each of ``m`` (``part`` of them) takes along an axis resampled apart, its nearest one."""
    cc = float(n) / m * (np.arange(m)[part] + 0.5) - 0.5
    return np.clip(np.floor(cc + 0.5).astype(np.int64), 0, n - 1)


def zoom_region(
    window: torch.Tensor, starts: list[int], extents: list[int], shape: tuple[int, ...], region: tuple[slice, ...]
) -> torch.Tensor:
    """``region`` of ``scipy.ndimage.zoom(volume, ..., order=1, mode='nearest', grid_mode=False)`` onto ``shape``, read
    off ``window``, the part of the ``extents``-long volume from ``starts`` on that holds its taps: the zoom grid's samples,
    to the bit, without the whole volume. The zoom runs on the volume as a NIfTI array holds it, (x, y, z), the
    reverse of these axes (z, y, x): the order of the sum and its rounding are that volume's."""
    return zoom_window(window, starts, extents, shape, region, 1, corners=True, reverse=True)


def value_range(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The range scikit-image clips a resize to: the least and greatest values of each of ``images``, NaN left out."""
    ranges = []
    for image in images:  # one at a time: some take a copy
        if image.dtype in (torch.uint16, torch.uint32, torch.uint64):  # torch has no aminmax for them
            image = image.long()
        low, high = image.aminmax()
        if low.isnan() and (kept := image[~image.isnan()]).numel():
            low, high = kept.aminmax()
        ranges.append(torch.stack([low, high]))
    low, high = torch.stack(ranges, dim=1)
    return low, high


def separate_axis(current_zyx: list[float], new_zyx: list[float]) -> int | None:
    """The axis resampled apart, or None: on the first of the two spacings (array order) whose coarsest axis is
    over ``ANISO_THRESHOLD`` times its finest, that axis when it is the only coarsest one."""
    for spacing in (current_zyx, new_zyx):
        if max(spacing) / min(spacing) > ANISO_THRESHOLD:
            axes = np.where(max(spacing) / np.array(spacing) == 1)[0]
            return int(axes[0]) if len(axes) == 1 else None
    return None


def resample_region(
    window: torch.Tensor,
    starts: list[int],
    extents: list[int],
    shape: tuple[int, ...],
    region: tuple[slice, ...],
    order: int,
    corners: bool = False,
    axis: int | None = None,
    bounds: tuple[float, float] | None = None,
) -> torch.Tensor:
    """``region`` of one channel resampled onto ``shape``, read off ``window`` (:func:`window_of`): :func:`zoom_window`,
    clipped to ``bounds`` (the whole channel's range, where scikit-image's ``resize`` clips). With ``axis`` (the
    faces grid), each slice the region picks across it is resized whole in plane, clipped to its own range."""
    if axis is None:
        out = zoom_window(window, starts, extents, shape, region, order, corners)
        return out if bounds is None or order == 0 else out.clamp_(*bounds)
    read, inverse = np.unique(_picks(extents[axis], shape[axis], region[axis]) - starts[axis], return_inverse=True)
    slices = window.double().movedim(axis, 0)[torch.from_numpy(read)]
    dims = [dim for dim in range(len(shape)) if dim != axis]
    plane, in_plane = tuple(shape[dim] for dim in dims), tuple(region[dim] for dim in dims)
    out = zoom_window(slices, [0] * len(dims), [extents[dim] for dim in dims], plane, in_plane, order)
    if order > 0:
        low, high = (bound.reshape(-1, *[1] * len(dims)) for bound in value_range(slices))
        torch.clamp(out, low, high, out=out)
    return out[torch.from_numpy(inverse)].movedim(0, axis)
