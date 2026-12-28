# Copyright (c) 2025 Valentin Boussot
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


"""The antialiasing a downsampling ``Resample`` can apply (its ``antialias`` option), each as a library does it.

- ``triangle``: a triangle filter widened by the scale, which IS the resample (it replaces the linear read):
  torchvision's ``Resize(antialias=True)`` on a float image (torch's antialiased bilinear ``interpolate``),
  PIL's bilinear ``resize`` on a uint8 one (its 22-bit fixed point, each pass rounded to 8 bits).
- ``gaussian``: scikit-image's ``resize(anti_aliasing=True)``: a Gaussian of sigma ``max(0, (s - 1) / 2)``
  per axis, ``s`` the input extent over the output's, run before the resample, as
  ``scipy.ndimage.gaussian_filter`` (``mode='mirror'``, ``truncate=4``) runs it: each axis in float64, in
  scipy's order of terms, stored back in the input's float dtype.

The same filter is the ``Gaussian`` stage's, at the sigma, the boundary and the cut it is given.
"""

from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from konfai.data.transform.base import sitk
from konfai.utils.errors import TransformError
from konfai.utils.ITK import _require_simpleitk

ANTIALIAS_MODES = ("triangle", "gaussian")
#: scipy's boundaries a Gaussian reads past the volume: ``mirror`` (d c b | a b c d | c b a), ``reflect``
#: (d c b a | a b c d | d c b a), ``nearest`` (the edge pixel) and ``constant`` (zeros).
BORDERS = ("mirror", "reflect", "nearest", "constant")


def triangle_resize(tensor: torch.Tensor, size: list[int]) -> torch.Tensor:
    """``tensor`` (``[C, H, W]``) onto ``size``, antialiased bilinearly: a uint8 image as PIL's ``resize(BILINEAR)``
    computes it (:func:`_pil_resize`), any other dtype as torchvision's ``Resize(antialias=True)`` computes a float
    tensor (torch's ``interpolate``, in float32 for an integer image), cast back."""
    if tensor.dtype == torch.uint8:
        return _pil_resize(tensor, size)
    work = tensor if tensor.dtype in (torch.float32, torch.float64) else tensor.float()
    result = F.interpolate(work[None], size=tuple(size), mode="bilinear", align_corners=False, antialias=True)[0]
    return result.to(tensor.dtype)


#: PIL's fixed point for 8-bit resampling (``Resample.c``: ``PRECISION_BITS = 32 - 8 - 2``).
_PIL_BITS = 22


def _pil_weights(n_in: int, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """PIL's ``precompute_coeffs`` for its bilinear (triangle) filter, then ``normalize_coeffs_8bpc``, computed in
    double exactly as its C does, kept as PIL keeps them: each output's first input ``[n_out]`` and its integer
    weights ``[n_out, taps]``, as many taps as the filter's support spans, not one weight per input."""
    scale = n_in / n_out
    filterscale = max(scale, 1.0)
    support = 1.0 * filterscale
    starts, rows = [], []
    for xx in range(n_out):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), n_in) - xmin
        k = [max(0.0, 1.0 - abs((x + xmin - center + 0.5) * ss)) for x in range(xmax)]
        ww = 0.0
        for w in k:
            ww += w
        row = []
        for w in k:
            w = w / ww if ww != 0.0 else w
            row.append(int(0.5 + w * (1 << _PIL_BITS)) if w >= 0 else int(-0.5 + w * (1 << _PIL_BITS)))
        starts.append(xmin)
        rows.append(torch.tensor(row, dtype=torch.int64))
    return torch.tensor(starts, dtype=torch.int64), torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)


def _pil_pass(values: torch.Tensor, band: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """One of PIL's 8-bit passes along the last axis: ``(2^21 + sum x k) >> 22``, clipped to 0..255. Summed tap by
    tap in int64 on the values' device, where an integer matmul has no kernel; a tap past a row's span weighs 0."""
    starts, weights = (part.to(values.device) for part in band)
    index = (starts[:, None] + torch.arange(weights.shape[1], device=values.device)).clamp_(max=values.shape[-1] - 1)
    total = torch.full((*values.shape[:-1], len(starts)), 1 << (_PIL_BITS - 1), dtype=torch.int64, device=values.device)
    for tap in range(weights.shape[1]):
        total += values[..., index[:, tap]] * weights[:, tap]
    return (total >> _PIL_BITS).clamp_(0, 255)


def _pil_resize(tensor: torch.Tensor, size: list[int]) -> torch.Tensor:
    """PIL's ``Image.resize(size, BILINEAR)`` of a uint8 image: two passes, the first's result held in 8 bits,
    each skipped where its extent does not change. The vertical runs first where the height shrinks by more
    than twice what the width does (``ImagingResampleInner``'s ``horizontal_first``)."""
    height, width = (int(extent) for extent in tensor.shape[1:])

    def horizontal(values: torch.Tensor) -> torch.Tensor:
        return values if width == size[1] else _pil_pass(values, _pil_weights(width, size[1]))

    def vertical(values: torch.Tensor) -> torch.Tensor:
        if height == size[0]:
            return values
        return _pil_pass(values.transpose(1, 2), _pil_weights(height, size[0])).transpose(1, 2)

    shrunk = height - size[0]
    first, second = (vertical, horizontal) if shrunk > 0 and shrunk > (width - size[1]) * 2 else (horizontal, vertical)
    return second(first(tensor.long())).to(torch.uint8).contiguous()


def gaussian_sigmas(source: list[int], target: list[int]) -> list[float]:
    """scikit-image's ``anti_aliasing_sigma``: ``max(0, (s - 1) / 2)``, ``s`` each axis's input extent over its
    output's."""
    return [max(0.0, (n / m - 1) / 2) for n, m in zip(source, target, strict=True)]


def checked_border(stage: str, border: str) -> str:
    """``border``, refused in ``stage``'s name when it is none of :data:`BORDERS`."""
    if border not in BORDERS:
        raise TransformError(
            f"'{stage}' has an unknown border '{border}'.",
            "Use mirror (the edge pixel not repeated), reflect (repeated), nearest (the edge pixel) or constant"
            " (zeros).",
        )
    return border


def gaussian_radius(sigma: float, truncate: float = 4.0) -> int:
    """How far scipy's Gaussian of ``sigma`` reads on each side of a pixel."""
    return int(truncate * float(sigma) + 0.5)


@lru_cache(maxsize=64)
def gaussian_kernel(sigma: float, truncate: float = 4.0, recursive: bool = False) -> torch.Tensor:
    """The half of a Gaussian's kernel from the center outwards, in float64: scipy's ``_gaussian_kernel1d`` (order 0)
    cut at ``truncate`` sigmas, in NumPy as scipy evaluates it (its polynomial by Horner, NumPy's exp and pairwise
    sum); ``recursive``, ITK's ``RecursiveGaussianImageFilter`` (order 0) as the filter it is, its response to one
    pixel down to 1e-10 of its peak."""
    if not recursive:
        radius = gaussian_radius(sigma, truncate)
        x = np.arange(-radius, radius + 1)
        phi = np.exp(x * (x * (-0.5 / (sigma * sigma))), dtype=np.double)
        phi /= phi.sum()
        return torch.from_numpy(phi[radius:].copy())
    _require_simpleitk()
    half = int(np.ceil(12 * sigma)) + 10
    line = np.zeros((4, 4, 2 * half + 1))  # ITK filters four pixels an axis at least
    line[..., half] = 1.0
    smoother = sitk.RecursiveGaussianImageFilter()
    smoother.SetSigma(sigma)
    smoother.SetDirection(0)
    response = sitk.GetArrayFromImage(smoother.Execute(sitk.GetImageFromArray(line)))[0, 0, half:]
    return torch.from_numpy(response[: np.flatnonzero(np.abs(response) > 1e-10 * response[0])[-1] + 1].copy())


def _border_index(index: torch.Tensor, n: int, border: str) -> torch.Tensor:
    """The pixel scipy's ``border`` reads at ``index``, however far past ``[0, n)``; the edge pixel under
    ``constant``, whose zeros are written over it."""
    if n == 1 or border in ("nearest", "constant"):
        return index.clamp(0, n - 1)
    period = 2 * (n - 1) if border == "mirror" else 2 * n
    index = index.remainder(period)
    return torch.where(index >= n, period - int(border == "reflect") - index, index)


#: The pixels ``gaussian_filter`` sums at once.
_PIECE = 1 << 22


def gaussian_filter(
    tensor: torch.Tensor, sigmas: list[float], border: str = "mirror", truncate: float = 4.0, recursive: bool = False
) -> torch.Tensor:
    """``scipy.ndimage.gaussian_filter(x, sigmas, mode=border, truncate=truncate)`` over the spatial axes of
    ``[C, ...]``, channel by channel, by :func:`gaussian_kernel`: an axis of sigma 0 is skipped, as scipy skips it.
    Each axis sums in float64 in scipy's order (the center, then the symmetric pairs from the farthest in) and is
    stored in the working dtype, the input's float dtype (float32 for an integer input), as scipy stores each axis's
    output in the output array. Beside that array, the float64 sums of ``_PIECE`` pixels are held, margins included:
    an axis is filtered by pieces, each written in place."""
    dtype = tensor.dtype if tensor.is_floating_point() else torch.float32
    result = tensor.to(dtype, copy=True)
    for axis, sigma in enumerate(sigmas, start=1):
        if sigma <= 1e-15:
            continue
        weights = gaussian_kernel(float(sigma), truncate, recursive).to(tensor.device)
        radius = len(weights) - 1
        n = result.shape[axis]
        index = _border_index(torch.arange(-radius, n + radius, device=tensor.device), n, border)
        across = axis % (result.dim() - 1) + 1 if result.dim() > 2 else 0  # another spatial axis, else the channels
        # of a piece with its margins: on a thin axis they are many times the piece
        rows = _PIECE * result.shape[across] * n // max(1, result.numel() * (n + 2 * radius))
        for piece in result.split(max(1, rows), dim=across):
            padded = piece.index_select(axis, index).to(torch.float64)
            if border == "constant":
                padded.narrow(axis, 0, radius).zero_()
                padded.narrow(axis, n + radius, radius).zero_()
            total = padded.narrow(axis, radius, n) * weights[0]
            pair = torch.empty_like(total)
            for j in range(radius, 0, -1):
                torch.add(padded.narrow(axis, radius - j, n), padded.narrow(axis, radius + j, n), out=pair)
                total += pair.mul_(weights[j])
            piece.copy_(total)
            del padded, total, pair  # not held while the next piece builds its own
    return result
