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


"""Draws that depend on where a pixel sits: noise, cut-outs, a companion mask."""

from abc import abstractmethod
from pathlib import Path

import torch

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None  # type: ignore[assignment]
from konfai.data.augmentation.base import DataAugmentation, _hashed_normal_field
from konfai.data.sampling import _where
from konfai.data.transform import LocalityKind, PatchLocality, RegionContext
from konfai.utils.dataset import Attribute
from konfai.utils.errors import AugmentationError
from konfai.utils.ITK import _require_simpleitk


class PlacedDraw(DataAugmentation):
    """A per-pixel draw whose value at a pixel is a function of the pixel's place in the volume.

    A region computes its part from where it sits (``offsets``) and the volume's extent (``full``).
    """

    locality = LocalityKind.POINTWISE

    @abstractmethod
    def _apply(
        self, index: int, a: int, tensor: torch.Tensor, offsets: tuple[int, ...], full: tuple[int, ...]
    ) -> torch.Tensor:
        pass

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        full = tuple(int(extent) for extent in tensor.shape[1:])
        return self._apply(index, a, tensor, tuple(0 for _ in full), full)

    def _stream_region(
        self, name: str, index: int, a: int, tensor: torch.Tensor, context: RegionContext
    ) -> torch.Tensor:
        offsets = tuple(int(part.start) for part in context.source)
        return self._apply(index, a, tensor, offsets, tuple(int(extent) for extent in context.source_shape))

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        # A value draw moves no pixel: the inverse a TTA applies is the tensor itself.
        return tensor


class Noise(PlacedDraw):
    def __init__(
        self,
        n_std: float,
        noise_step: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        groups: list[str] | None = None,
    ) -> None:
        super().__init__(groups)
        self.n_std = n_std
        self.noise_step = noise_step

        self.ts: dict[int, list[torch.Tensor | int]] = {}
        self.field_seeds: dict[int, list[int]] = {}  #: one field seed per copy, drawn with the step
        self.betas = torch.linspace(beta_start, beta_end, noise_step)
        self.betas = Noise.enforce_zero_terminal_snr(self.betas)
        self.alphas = 1 - self.betas
        self.alpha_hat = torch.concat((torch.ones(1), torch.cumprod(self.alphas, dim=0)))
        self.max_T = 0.0

    @staticmethod
    def enforce_zero_terminal_snr(betas: torch.Tensor):
        alphas = 1 - betas
        alphas_bar = alphas.cumprod(0)
        alphas_bar_sqrt = alphas_bar.sqrt()
        alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
        alphas_bar_sqrt_t = alphas_bar_sqrt[-1].clone()
        alphas_bar_sqrt -= alphas_bar_sqrt_t
        alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_t)
        alphas_bar = alphas_bar_sqrt**2
        alphas = alphas_bar[1:] / alphas_bar[:-1]
        alphas = torch.cat([alphas_bar[0:1], alphas])
        rescaled = 1 - alphas
        # The rescale divides by the drop of the signal and by each step's signal: none, or one float32 rounds to 0,
        # and it is 0 / 0.
        if not bool(((betas >= 0) & (betas < 1)).all()) or not bool(torch.isfinite(rescaled).all()):
            raise AugmentationError(
                f"'Noise' was given a schedule of {betas.numel()} step(s) (betas from {float(betas[0])} to"
                f" {float(betas[-1])}) that its zero-terminal-SNR rescale cannot hold: the signal must decrease"
                " and stay above zero in float32.",
                "Give noise_step >= 2 and betas in [0, 1) with beta_end above zero; a signal that vanishes in"
                " float32 needs fewer steps or smaller betas.",
            )
        return rescaled

    def load(self, prob: float):
        # Every copy is drawn: the probability scales the noise step, not whether a copy gets one.
        self._prob = 1.0
        self.max_T = prob * self.noise_step

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        if int(self.max_T) == 0:
            self.ts[index] = [0 for _ in shapes]
        else:
            self.ts[index] = [torch.randint(0, int(self.max_T), (1,)) for _ in shapes]
        self.field_seeds[index] = [int(torch.randint(0, 2**31 - 1, (1,))) for _ in shapes]
        return shapes

    def _apply(
        self, index: int, a: int, tensor: torch.Tensor, offsets: tuple[int, ...], full: tuple[int, ...]
    ) -> torch.Tensor:
        alpha_hat_t = self.alpha_hat[self.ts[index][a]].to(tensor.device).reshape(*[1 for _ in tensor.shape])
        field = _hashed_normal_field(self.field_seeds[index][a], tuple(tensor.shape), offsets, full, tensor.device)
        # The field is this draw's own buffer: scaled in place, so the sum is the only other volume.
        return (alpha_hat_t.sqrt() * tensor).add_(field.mul_((1 - alpha_hat_t).sqrt()).mul_(self.n_std))


class CutOUT(PlacedDraw):
    """Cut a box out of the copy and fill it with ``value``.

    ``cutout_size`` is the box's edge as a fraction of the volume's extent per axis, in (0, 1], never
    a count of pixels: a 0.34 box cuts about ``0.34**rank`` of the volume.
    """

    def __init__(
        self,
        cutout_size: float,
        value: float,
        groups: list[str] | None = None,
    ) -> None:
        super().__init__(groups)
        if not 0.0 < float(cutout_size) <= 1.0:
            raise AugmentationError(
                f"'CutOUT' was given cutout_size={cutout_size!r}, which is not in (0, 1].",
                "cutout_size is the box's edge as a fraction of the volume's extent per axis:"
                " cutout_size: 0.34 cuts about a third of each axis.",
            )
        self.cutout_size = float(cutout_size)
        self.centers: dict[int, list[torch.Tensor]] = {}
        self.value = value

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        self.centers[index] = [torch.rand((3) if len(shape) == 3 else (2)) for shape in shapes]
        return shapes

    def _apply(
        self, index: int, a: int, tensor: torch.Tensor, offsets: tuple[int, ...], full: tuple[int, ...]
    ) -> torch.Tensor:
        center = self.centers[index][a]
        masks = []
        for i, w in enumerate(tensor.shape[1:]):
            re = [1] * i + [-1] + [1] * (len(tensor.shape[1:]) - i - 1)
            positions = torch.arange(offsets[i], offsets[i] + w).reshape(re)
            masks.append(
                ((positions + 0.5) / full[i] - center[i].reshape([1, 1])).abs()
                >= torch.tensor(self.cutout_size).reshape([1, 1]) / 2
            )
        result = masks[0]
        for mask in masks[1:]:
            result = torch.logical_or(result, mask)
        # The bool mask broadcasts over the channels, never repeated C times and re-tested.
        return _where(result.unsqueeze(0).to(tensor.device), tensor, self._fill(tensor))

    def _fill(self, tensor: torch.Tensor) -> torch.Tensor:
        """The fill, in an integer group's own dtype when that dtype holds it exactly: a label map
        stays one. A value it cannot hold widens the copy to float."""
        value = float(self.value)
        try:
            bounds = torch.iinfo(tensor.dtype)
        except TypeError:  # a float, complex or bool group
            bounds = None
        if bounds is not None and value.is_integer() and bounds.min <= value <= bounds.max:
            return torch.tensor(int(value), dtype=tensor.dtype, device=tensor.device)
        return torch.tensor(value, device=tensor.device)


class PlacedMask(DataAugmentation):
    def __init__(self, mask: str, value: float, groups: list[str] | None = None) -> None:
        _require_simpleitk()
        super().__init__(groups)
        self.mask_path = Path(mask)
        if not self.mask_path.is_file():
            raise AugmentationError(f"Mask file '{self.mask_path}' does not exist.")
        reader = sitk.ImageFileReader()
        reader.SetFileName(str(self.mask_path))
        reader.ReadImageInformation()
        self.mask_shape = tuple(reversed(reader.GetSize()))
        self._mask: torch.Tensor | None = None
        self.positions: dict[int, list[torch.Tensor]] = {}
        self.value = value

    def _load_mask(self) -> torch.Tensor:
        if self._mask is None:
            self._mask = torch.from_numpy(sitk.GetArrayFromImage(sitk.ReadImage(str(self.mask_path))))
        return self._mask

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        self.positions[index] = [
            torch.rand((3) if len(shape) == 3 else (2))
            * (torch.tensor([max(s1 - s2, 0) for s1, s2 in zip(torch.tensor(shape), self.mask_shape, strict=False)]))
            for shape in shapes
        ]
        return [list(self.mask_shape) for _ in shapes]

    def _stream_shape(self, index: int, a: int, shape: list[int]) -> list[int]:
        # The mask's own grid, the extent state_init gave the copy: the draw crops or pads to it.
        return list(self.mask_shape)

    def _patch_locality(self, index: int, a: int, cache_attribute: Attribute) -> PatchLocality:
        return PatchLocality(
            LocalityKind.WHOLE_VOLUME, reason="the copy is cut on the mask's grid, and the mask is read whole"
        )

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        mask = self._load_mask()
        position = self.positions[index][a]
        slices = [slice(None, None)] + [
            slice(int(s1), int(s1) + s2) for s1, s2 in zip(position, mask.shape, strict=False)
        ]
        padding = []
        for s1, s2 in zip(reversed(tensor.shape), reversed(mask.shape), strict=False):
            padding.append(0)
            padding.append(s2 - s1 if s1 < s2 else 0)
        value = (
            torch.tensor(0, dtype=torch.uint8)
            if tensor.dtype == torch.uint8
            else torch.tensor(self.value).to(tensor.device)
        )
        return _where(
            mask.to(tensor.device) != 0,
            torch.nn.functional.pad(tensor, tuple(padding), mode="constant", value=value.item())[tuple(slices)],
            value,
        )

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        raise AugmentationError(
            "PlacedMask cannot be undone.", "Drop it from the test-time augmentations: their copies are undone."
        )
