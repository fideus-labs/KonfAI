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


"""The criterion contract: losses and metrics, with or without init and attributes; masking."""

import importlib
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import torch

from konfai.network.network.measure import CriterionOutput as CriterionOutput
from konfai.network.network.measure import CriterionResult as CriterionResult
from konfai.network.network.measure import CriterionValue as CriterionValue
from konfai.network.network.measure import LabelledValues as LabelledValues
from konfai.utils.config import record_given_arguments
from konfai.utils.dataset import Attribute
from konfai.utils.errors import MeasureError


def _require_optional(module: str, *, criterion: str, extra: str) -> ModuleType:
    """Import an optional criterion dependency or raise an actionable error.

    Several criteria (LPIPS, the IMPACT family) rely on heavyweight optional packages
    that are not part of the base install. Importing them through this helper
    turns a missing dependency into a clear, install-ready message raised at
    criterion construction, instead of a raw ``ImportError`` surfacing mid-run.
    """
    package = module.split(".")[0]
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MeasureError(
            f"The '{criterion}' criterion requires the optional dependency '{package}'.",
            f"Install it with `pip install konfai[{extra}]` (or `pip install {package}`).",
        ) from exc


class _LastRead:
    """What several criteria read off the same tensors, computed for the first one: the last value, kept while those
    tensors live and answered under the same ``key``."""

    def __init__(self) -> None:
        self._last: tuple[list[weakref.ref], Any, Any] | None = None

    def _forget(self, _: weakref.ref) -> None:
        self._last = None

    def of(self, tensors: list[torch.Tensor], key: Any, compute: Callable[[], Any]) -> Any:
        last = self._last
        if last is None or last[1] != key or any(ref() is not held for ref, held in zip(last[0], tensors, strict=True)):
            last = self._last = None  # the value kept goes before the next one is made
            last = self._last = ([weakref.ref(held, self._forget) for held in tensors], key, compute())
        return last[2]


class Criterion(torch.nn.Module, ABC):
    # Natural optimization direction of this criterion's reported value: False = lower-is-better
    # (the default: losses and distances), True = higher-is-better (score-style metrics like Dice).
    # It is a property of the criterion, not a global mode: consumers (leaderboard ranking, best-metric
    # selection) read it via getattr instead of guessing the direction from the metric's name.
    maximize: bool = False

    # Streamed-evaluation contract, the metric mirror of ``Reduction.voxel_local``: ``True`` declares
    # that this metric's whole-case value can be rebuilt from per-patch PARTIAL states (running sums,
    # never per-patch final values), so evaluation may feed it disjoint patches instead of the whole
    # volume. Default ``False``: an unknown metric evaluates whole: a wrong ``True`` would corrupt
    # the reported value, so only a metric whose ``partial_metric``/``combine_metric`` reproduce
    # ``forward`` to float32 rounding may set it.
    reducible: bool = False

    # ``True`` declares that the reported value and the loss are each the mean of one value per patch
    # of the batch (patch = the output's first axis): a mean over batches then weighs each batch by
    # its patch count, so a partial last batch, or the validation split over several ranks, scores
    # every patch alike (a masked mean runs over the patches the mask reaches: alike when each holds
    # a mask pixel). Default ``False``: each batch weighs one, which is all a value pooled over the
    # batch (a sum, a norm, the log of a pooled mean, a class-weighted mean) allows.
    batch_mean: bool = False

    # Pixels of context a partial state needs past a patch's faces on every spatial axis (a window's
    # radius). A reducible metric declaring one is handed patches read that much wider than their
    # grid slot, clamped at the volume's faces, and ``partial_metric`` receives ``core=``, the slot's
    # slices within the patch: it scores the core through the context and nothing outside it.
    halo: int = 0

    # The role the criterion takes when its training config writes no ``is_loss``. A score whose loss
    # form must be asked for (SSIM) or does not exist (PSNR) is a metric unless the config says otherwise.
    default_is_loss: bool = True

    # ``False`` for a score with no loss form (PSNR): ``is_loss: true`` on it is refused.
    loss_capable: bool = True

    # Set from the resolved ``is_loss`` when training builds the criterion: a criterion whose loss form
    # costs more than its value (SSIM keeps a gradient) computes it only then.
    as_loss: bool = False

    def __init_subclass__(cls, **kwargs: object) -> None:
        # A metric is config-built like a stage: record its constructor arguments as given, so
        # konfai.api can write the config tree back from live objects (see Transform).
        super().__init_subclass__(**kwargs)
        record_given_arguments(cls)

    def __init__(self) -> None:
        super().__init__()

    def get_name(self) -> str:
        """The name its column takes: its ``name`` where it has one, its class's without."""
        return getattr(self, "name", type(self).__name__)

    def _require_target(self, targets: tuple[torch.Tensor, ...]) -> None:
        if not targets:
            raise MeasureError(
                f"{self.get_name()} compares the output with a target and was handed none.",
                "Name the target group under its targets_criterions.",
            )

    def partial_metric(self, output: torch.Tensor, *targets: torch.Tensor) -> Any:
        """Sufficient statistics of one disjoint patch (only meaningful when ``reducible``)."""
        raise NotImplementedError(f"{self.get_name()} is not reducible: it has no partial state.")

    def combine_metric(self, states: list[Any]) -> Any:
        """Combine per-patch states into what ``forward`` returns on the whole volume, to float32 rounding."""
        raise NotImplementedError(f"{self.get_name()} is not reducible: it cannot combine states.")

    @abstractmethod
    def forward(self, output: torch.Tensor, *targets: torch.Tensor) -> CriterionOutput:
        """A loss ``Tensor``, or ``(loss, value)`` / ``(loss, value, map)``: every accepted shape
        is normalized by ``CriterionResult.of`` at the consumers."""
        raise NotImplementedError()


class CriterionWithInit(Criterion):
    accepts_init = True
    #: The output ``init`` gave the criterion, once it rewired the graph.
    rewired: str | None = None

    @abstractmethod
    def init(self, model: torch.nn.Module, output_group: str, target_group: str) -> str:
        raise NotImplementedError()


class CriterionWithAttribute(Criterion):
    """A criterion handed the per-sample attributes of its targets: ``attributes[i]`` belongs to
    ``targets[i]``, in the order of the target group, in training and in evaluation alike. A subclass
    that also reads the output's own declares ``accepts_output_attributes`` and takes an
    ``output_attributes`` keyword, ``None`` in training (a model output has none); a reducible one
    takes it on ``partial_metric`` too, the case's header with every patch."""

    accepts_attributes = True
    accepts_output_attributes = False

    @abstractmethod
    def forward(  # type: ignore[override]  # the added keyword is this subclass's contract
        self, output: torch.Tensor, *targets: torch.Tensor, attributes: list[list[Attribute]]
    ) -> CriterionOutput:
        raise NotImplementedError()


class MaskedLoss(Criterion):
    def __init__(
        self,
        loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        mode_image_masked: bool,
    ) -> None:
        super().__init__()
        self.loss = loss
        self.mode_image_masked = mode_image_masked

    @staticmethod
    def get_mask(targets: list[torch.Tensor]) -> torch.Tensor | None:
        """The pixels inside every mask, as bool: a mask counts a pixel in when it is not 0."""
        if len(targets) == 0:
            return None
        mask = targets[0] != 0
        for target in targets[1:]:
            mask = mask & (target != 0)
        return mask

    def _kernel(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor | None:
        """Per-pixel contribution whose masked per-item sums reproduce ``self.loss`` through
        ``_value``; ``None`` routes the masked forward through the generic per-item loop (a loss
        that is not a pointwise reduction)."""
        return None

    def _value(self, total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        """The per-item values ``self.loss`` returns from per-item (total, count): the batched
        twin of ``_finish``."""
        raise NotImplementedError()

    def _masked_forward(self, kernel: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The masked loss batched: per-item masked sums over the flattened axes, finished by
        ``_value``, averaged over the items whose mask holds a pixel. No host readout: an empty
        item is neutralized on the device (its value multiplied by zero, never NaN, so backward
        stays finite) and the reported value is NaN only when every item is empty."""
        items = kernel.shape[0]
        per_item = kernel.masked_fill(~mask, 0).reshape(items, -1).sum(1)
        counts = mask.reshape(items, -1).sum(1) * (kernel[0].numel() // mask[0].numel())
        scored = counts > 0
        values = self._value(torch.where(scored, per_item, per_item.new_ones(())), counts.clamp(min=1))
        scored_nb = scored.sum()
        loss = (values * scored).sum() / scored_nb.clamp(min=1)
        return loss, torch.where(scored_nb > 0, loss, loss.new_tensor(float("nan"))).detach()

    def forward(
        self,
        output: torch.Tensor,
        *targets: torch.Tensor,
    ) -> CriterionOutput:

        self._require_target(targets)
        target = targets[0]
        mask = self.get_mask(list(targets[1:]))

        if mask is None:
            loss_b = self.loss(
                output.float(),
                target.to(device=output.device).float(),
            )
            return loss_b, loss_b.detach()

        mask = mask.to(device=output.device)
        # Before the loss: a NaN outside the mask would reach the gradient through a loss masked after it.
        output, target = (x.to(device=output.device).float().masked_fill(~mask, 0) for x in (output, target))

        kernel = None if self.mode_image_masked else self._kernel(output, target)
        if kernel is not None:
            return self._masked_forward(kernel, mask)

        # One readout for the whole batch, where a per-item ``torch.any`` was one sync each.
        scored = torch.any(mask.reshape(mask.shape[0], -1), dim=1).tolist()
        loss = output.new_tensor(0.0)
        for batch in range(output.shape[0]):
            if not scored[batch]:
                continue

            if self.mode_image_masked:
                # The item keeps its batch axis: the loss takes [B, C, ...] masked or not.
                item = slice(batch, batch + 1)
                loss_b = self.loss(output[item], target[item])

            else:
                mask_b = mask[batch, ...]
                loss_b = self.loss(
                    torch.masked_select(output[batch, ...], mask_b),
                    torch.masked_select(target[batch, ...], mask_b),
                )

            loss = loss + loss_b

        true_nb = sum(scored)
        if true_nb == 0:
            return loss, np.nan

        loss = loss / true_nb
        return loss, loss.detach()

    # . Streamed-evaluation hooks -------------------------------------------------------------------
    # A subclass whose ``loss`` reduces to a running sum provides its sufficient statistic and its
    # finisher, and declares itself ``reducible``; the generic partial/combine below then reproduces
    # ``forward`` from disjoint patches, to float32 rounding (masked and unmasked paths alike).

    def _stat(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """Sum-contribution of one (output, target) pair to this loss's running total."""
        kernel = self._kernel(x, y)
        if kernel is None:
            raise NotImplementedError()
        return float(kernel.sum().item())

    def _finish(self, total: float, count: int) -> float:
        """The value ``self.loss`` would return from a running (total, count)."""
        raise NotImplementedError()

    def partial_metric(self, output: torch.Tensor, *targets: torch.Tensor) -> Any:
        self._require_target(targets)
        target = targets[0].to(device=output.device)
        mask = self.get_mask(list(targets[1:]))
        if mask is None:
            x, y = output.float(), target.float()
            return ("whole", self._stat(x, y), x.numel())
        mask = mask.to(device=output.device)
        items = []
        for batch in range(output.shape[0]):
            mask_b = mask[batch, ...]
            if not torch.any(mask_b):
                items.append((0.0, 0, False))
                continue
            output_b, target_b = output[batch, ...].float(), target[batch, ...].float()
            if self.mode_image_masked:
                output_b, target_b = (x.masked_fill(~mask_b, 0) for x in (output_b, target_b))
                items.append((self._stat(output_b, target_b), output_b.numel(), True))
            else:
                # The mask broadcasts over the channels when it selects, so the count is the
                # selection's, not the mask's: one channel of mask over C channels of output
                # selects C times the mask's pixels, which is what ``forward``'s mean divides by.
                selected_output = torch.masked_select(output_b, mask_b)
                selected_target = torch.masked_select(target_b, mask_b)
                items.append((self._stat(selected_output, selected_target), selected_output.numel(), True))
        return ("items", items)

    def combine_metric(self, states: list[Any]) -> Any:
        if states[0][0] == "whole":
            total = sum(state[1] for state in states)
            count = sum(state[2] for state in states)
            value = self._finish(total, count)
            return torch.tensor(value), value
        # Masked: sum each batch item's statistic across patches, finish per item, then average the
        # items that saw any masked pixel: the exact structure of ``forward``.
        n_items = len(states[0][1])
        values = []
        for item in range(n_items):
            total = sum(state[1][item][0] for state in states)
            count = sum(state[1][item][1] for state in states)
            if any(state[1][item][2] for state in states):
                values.append(self._finish(total, count))
        if not values:
            return torch.tensor(0.0), np.nan
        value = float(np.mean(values))
        return torch.tensor(value), value
