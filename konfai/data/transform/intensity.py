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


"""Value transforms: clipping, normalization, casting, histogram matching, statistics."""

import inspect
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np
import torch

from konfai.data.sampling import _masked_fill, _picked, _saturate_overshoot
from konfai.data.transform.antialias import checked_border, gaussian_filter, gaussian_kernel
from konfai.data.transform.base import (
    MEASURING_STATISTICS,
    LocalityKind,
    PatchLocality,
    Transform,
    TransformInverse,
    sitk,
)
from konfai.data.transform.chain import Reduce
from konfai.data.transform.labels import _COMPARED_AS
from konfai.utils.config import apply_config
from konfai.utils.dataset import Attribute, Dataset, data_to_image, image_to_data
from konfai.utils.dataset.statistics import (
    _STATISTICS_UPDATE_ELEMENTS,
    _update_pieces,
    data_quantiles,
    data_statistics,
    masked_statistics,
    nonzero_statistics,
    read_masked_data_statistics,
)
from konfai.utils.errors import DatasetManagerError, KonfAIWarning, TransformError
from konfai.utils.ITK import _require_simpleitk
from konfai.utils.utils import get_module, module_attribute


def _seeded_scalar(cache_attribute: Attribute, key: str) -> float:
    """A seeded statistic, as whoever seeded it wrote it: a bare scalar or a one-element array."""
    try:
        return float(cache_attribute[key])
    except (TypeError, ValueError):
        return float(cache_attribute.get_tensor(key).reshape(-1)[0])


def _refuse_nan(stage: "Normalize | Standardize", name: str, *statistics: Any) -> None:
    """One NaN pixel makes every statistic of its case NaN, and with them every pixel the stage gives."""
    if any(np.isnan(np.asarray(statistic)).any() for statistic in statistics):
        raise TransformError(
            f"'{type(stage).__name__}' cannot scale case '{name}': it holds NaN, so its statistics are NaN too.",
            "Replace them in the file first (numpy.nan_to_num writes 0, as ITK reads a NaN of a NIfTI).",
        )


def _writes_into(volume: torch.Tensor, stat: torch.Tensor) -> bool:
    """Whether an op of ``volume`` with ``stat`` keeps its shape and dtype: it then writes into the
    volume, where the out-of-place spelling allocates a second one."""
    return (
        volume.is_floating_point()
        and torch.result_type(volume, stat) == volume.dtype
        and (stat.numel() == 1 or stat.shape[0] == volume.shape[0])
    )


def _shifted(tensor: torch.Tensor, by: float | torch.Tensor) -> torch.Tensor:
    """``tensor - by`` in a tensor of its own. A stored integer is cast once and shifted in place:
    the subtraction would hold the cast beside its result. A bool tensor refuses the subtraction."""
    dtype = torch.result_type(tensor, by)
    if tensor.dtype in (dtype, torch.bool):
        return tensor - by
    cast = tensor.to(dtype)
    return cast.sub_(by) if not isinstance(by, torch.Tensor) or _writes_into(cast, by) else cast - by


def _extremum(statistic: str, values: torch.Tensor) -> torch.Tensor:
    """``torch.min`` or ``torch.max`` of ``values``, in a type that holds them where torch has none for their own
    (uint16 and uint32, which an MR is often stored as)."""
    return getattr(torch, statistic)(values.to(_COMPARED_AS.get(values.dtype, values.dtype)))


def _clamps_as_integers(dtype: torch.dtype, low: float, high: float) -> bool:
    """Whether the fills of a ``Clip`` to ``[low, high]`` are the integer clamp of a tensor of ``dtype``:
    whole bounds the dtype holds, over values a float32 comparison reads exactly. The fills compare a
    float copy of the volume, which a stored CT is then clipped without."""
    if dtype not in (torch.int8, torch.uint8, torch.int16):
        return False
    held = torch.iinfo(dtype)
    return all(bound.is_integer() and held.min <= bound <= held.max for bound in (low, high))


def _dataset_holding(datasets: list[Dataset], group: str, name: str) -> Dataset:
    """The dataset holding the case's ``group``, or a refusal naming it."""
    for dataset in datasets:
        if dataset.is_dataset_exist(group, name):
            return dataset
    raise DatasetManagerError(
        f"No dataset holds '{group}' for case '{name}'.",
        "Check the group name against the datasets the run reads.",
    )


def percentile_key(percentile: float) -> str:
    """The statistic a ``percentile:<p>`` bound of ``Clip`` is, as a scope and a seed name it: ``p`` to the last
    digit, so two percentiles never share a name."""
    return f"Percentile:{percentile!r}"


def _percentile_of(bound: str, statistic: str, argument: str) -> float | None:
    """The percentile a string bound of ``Clip`` names, ``None`` for the statistic itself."""
    if bound == statistic:
        return None
    try:
        percentile = float(bound.split(":")[1]) if bound.startswith("percentile:") else -1.0
    except (IndexError, ValueError):
        percentile = -1.0
    if not 0.0 <= percentile <= 100.0:
        raise TransformError(
            f"'Clip' was given {argument}={bound!r}.",
            f"A bound is a number, '{statistic}', or 'percentile:<p>' with p in [0, 100] (percentile:99.5).",
        )
    return percentile


class _MaskedStatisticsSeed:
    """The masked whole-volume statistics of a stage's own group, per case, from the stores.

    A masked ``Clip``/``Standardize`` needs the case's statistic under the mask before its first
    region: the two volumes are scanned once per case, streamed, and memoized here.
    ``transform_shape`` records the group the chain reads, which ``__call__`` is never told.
    """

    def __init__(self, mask: str) -> None:
        self.mask = mask
        self.group: str | None = None
        self._by_case: dict[str, dict[str, Any]] = {}

    def record_group(self, group_src: str) -> None:
        if group_src:
            self.group = group_src

    def statistics(self, datasets: list[Dataset], name: str) -> dict[str, Any]:
        cached = self._by_case.get(name)
        if cached is not None:
            return cached
        if self.group is None:
            raise TransformError(
                "The masked statistic has no group to scan: the chain was never planned.",
                "Report this: transform_shape() records the group before any region flows.",
            )
        holder = _dataset_holding(datasets, self.group, name)
        stats = read_masked_data_statistics(
            holder, self.group, _dataset_holding(datasets, self.mask, name), self.mask, name
        )
        self._by_case[name] = stats
        return stats


def _percentiles(values: torch.Tensor, percentiles: Sequence[float]) -> list[float]:
    """The ``percentiles`` of ``values``, as those of a stored volume are read."""
    if not percentiles:
        return []
    block = values.detach().cpu().numpy().reshape(1, -1)
    return [float(value) for value in data_quantiles(lambda: iter([block]), [asked / 100 for asked in percentiles])]


def _stated(stated: Sequence[float], channel: int) -> float:
    """The number ``stated`` for ``channel``: one for every channel, or one per channel."""
    return float(stated[0] if len(stated) == 1 else stated[channel])


def _mask_of(stage: "Clip | Standardize", name: str, tensor: torch.Tensor) -> np.ndarray:
    """``stage``'s mask, on the whole-volume path, refused where it is not the tensor's grid."""
    mask = stage.read_companion(stage.mask, name)  # type: ignore[arg-type]
    if tuple(mask.shape) != tuple(tensor.shape):
        raise TransformError(
            f"The mask '{stage.mask}' has shape {list(mask.shape)} where the tensor in hand has {list(tensor.shape)}.",
            "The mask is read on the stored grid: apply this stage before the stages that change the grid.",
        )
    return mask


def _masked_values(stage: "Clip | Standardize", name: str, tensor: torch.Tensor) -> torch.Tensor:
    """The tensor's values under ``stage``'s mask, on the whole-volume path."""
    return _picked(tensor, (torch.as_tensor(_mask_of(stage, name, tensor) != 0, device=tensor.device),))


def _host_pieces(tensor: torch.Tensor | np.ndarray) -> Iterator[np.ndarray]:
    """``tensor`` in the pieces a scan of its store folds, each on the host in float64: a statistic of the
    tensor in hand is then the store's to the bit, and no host copy of the volume is made."""
    for piece in _update_pieces(tensor):  # type: ignore[arg-type]  # a tensor slices as an array does
        yield torch.as_tensor(piece).to("cpu", torch.float64).contiguous().numpy()


class Clip(Transform):
    """Clip tensor intensities to a fixed or data-dependent value range."""

    working_multiple = 2.5

    def __init__(
        self,
        min_value: float | str = -1024,
        max_value: float | str = 1024,
        save_clip_min: bool = False,
        save_clip_max: bool = False,
        mask: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(min_value, int | float) and isinstance(max_value, int | float) and max_value <= min_value:
            raise TransformError(
                f"'Clip' was given max_value={max_value}, which is not above min_value={min_value}.",
                "Give a max_value greater than min_value.",
            )
        for bound, statistic, argument in ((min_value, "min", "min_value"), (max_value, "max", "max_value")):
            if isinstance(bound, str):
                _percentile_of(bound, statistic, argument)
        self.min_value = min_value
        self.max_value = max_value
        self.save_clip_min = save_clip_min
        self.save_clip_max = save_clip_max
        self.mask = mask
        self._masked_seed = _MaskedStatisticsSeed(mask) if mask is not None else None
        self.reads_input_only = mask is None

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        # Identity on the shape; a masked bound records the group the masked disk scan needs.
        if self._masked_seed is not None:
            self._masked_seed.record_group(group_src)
        return shape

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # A 'min'/'max' bound needs a global statistic: a seeded disk one, or under a mask a masked disk scan the
        # stage seeds itself (GLOBAL_STAT with no key). A percentile is one too, the stored volume's read exactly
        # by bounded passes; under a mask it needs the whole histogram. Fixed float bounds are POINTWISE. A bound
        # is recorded, under its statistic's name, only when it is saved.
        stat_keys: set[str] = set()
        percentiles: set[str] = set()
        saved = {key for key, save in (("Min", self.save_clip_min), ("Max", self.save_clip_max)) if save}
        bounds = ((self.min_value, "Min", "min_value"), (self.max_value, "Max", "max_value"))
        for bound, key, argument in bounds:
            if isinstance(bound, str):
                percentile = _percentile_of(bound, key.lower(), argument)
                if percentile is None:
                    stat_keys.add(key)
                elif self.mask is not None:
                    return PatchLocality(
                        LocalityKind.WHOLE_VOLUME,
                        reason=f"a '{bound}' bound under a mask needs the whole histogram; fixed values,"
                        " 'min'/'max' or a percentile without a mask stream",
                    )
                else:
                    percentiles.add(percentile_key(percentile))
                    if key in saved:
                        saved.add(percentile_key(percentile))
        if not stat_keys and not percentiles:
            return PatchLocality(LocalityKind.POINTWISE, records=frozenset(saved))
        if self.mask is not None:
            return PatchLocality(LocalityKind.GLOBAL_STAT, records=frozenset(saved))
        return PatchLocality(
            LocalityKind.GLOBAL_STAT, stat_keys=frozenset(stat_keys | percentiles), records=frozenset(saved)
        )

    def _percentile(
        self, values: Callable[[], torch.Tensor], percentile: float, cache_attribute: Attribute, save: bool
    ) -> float:
        """The ``percentile`` of the volume: seeded on a streamed region, else measured, and recorded when the bound is
        saved or a pass over the whole volume measures it for the regions."""
        key = percentile_key(percentile)
        if self.mask is None and "StatisticsSeeded" in cache_attribute and key in cache_attribute:
            return _seeded_scalar(cache_attribute, key)
        value = _percentiles(values(), [percentile])[0]
        if save or MEASURING_STATISTICS in cache_attribute:
            cache_attribute[key] = value
        return value

    def _bound(
        self,
        bound: float | str,
        statistic: str,
        name: str,
        values: Callable[[], torch.Tensor],
        cache_attribute: Attribute,
        save: bool,
    ) -> float:
        """One bound: its number, or the ``statistic`` (``min`` or ``max``) or percentile it asks of the volume."""
        if not isinstance(bound, str):
            return float(bound)
        percentile = _percentile_of(bound, statistic, f"{statistic}_value")
        if percentile is not None:
            return self._percentile(values, percentile, cache_attribute, save)
        # Seeded first: on a streamed path a bound computed here would be one region's. A masked bound seeds from
        # the masked disk scan, a bare seed being an unmasked stage's.
        if "StatisticsSeeded" in cache_attribute:
            if self._masked_seed is not None:
                return float(self._masked_seed.statistics(self.datasets, name)[statistic])
            if statistic.capitalize() in cache_attribute:
                return _seeded_scalar(cache_attribute, statistic.capitalize())
        value = float(_extremum(statistic, values()))
        if MEASURING_STATISTICS in cache_attribute and not save:
            cache_attribute[statistic.capitalize()] = value
        return value

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        selected: torch.Tensor | None = None

        def values() -> torch.Tensor:
            nonlocal selected
            if selected is None:
                selected = tensor if self.mask is None else _masked_values(self, name, tensor)
            return selected

        min_value = self._bound(self.min_value, "min", name, values, cache_attribute, self.save_clip_min)
        max_value = self._bound(self.max_value, "max", name, values, cache_attribute, self.save_clip_max)

        # Fast paths: one fused in-place clamp, for float32 with non-NaN bounds and for a stored integer
        # with whole bounds. float16/float64 compare at another precision than the fallback, and
        # clamp_ propagates a NaN bound where the fallback fill no-ops on it.
        if tensor.dtype == torch.float32 and min_value == min_value and max_value == max_value:
            tensor.clamp_(min=min_value, max=max_value)
        elif _clamps_as_integers(tensor.dtype, min_value, max_value):
            tensor.clamp_(min=int(min_value), max=int(max_value))
        else:
            # A bound the volume's type does not hold (-1024 over a uint16) is that type's nearest value.
            for bound, beyond in ((min_value, torch.lt), (max_value, torch.gt)):
                held = _saturate_overshoot(torch.tensor(bound, dtype=torch.float64), tensor.dtype)
                tensor = _masked_fill(tensor, beyond(tensor.float(), bound), float(held))
        if self.save_clip_min:
            cache_attribute["Min"] = min_value
        if self.save_clip_max:
            cache_attribute["Max"] = max_value
        return tensor


def _distinct(channels: list[int], tensor: torch.Tensor) -> list[int]:
    """``channels`` as indices of ``tensor``'s channel axis, each once: ``[1, -1]`` of two channels is ``[1]``."""
    return list(dict.fromkeys(range(int(tensor.shape[0]))[channel] for channel in channels))


def _handed(stage: "Normalize | Standardize", cache_attribute: Attribute) -> frozenset[str]:
    """The statistics the stages before ``stage`` in its chain leave for it: what one declares it ``records`` (the bounds
    a ``Clip`` saves), what the same stage measured in ``lazy``, up to the stage that applies them. Whatever else the
    scope holds describes another tensor: the header of a file carries the statistics of the run that wrote it. Outside
    a chain, what the caller put in the scope. A percentile is always the stage's own."""
    keys = [key for key in stage._keys if not key.startswith("Percentile:")]
    if stage.preceding is None:
        return frozenset(key for key in keys if key in cache_attribute)
    handed: frozenset[str] = frozenset()
    for earlier in stage.preceding:
        if isinstance(earlier, Reduce):
            handed = frozenset()  # one case's, and the stages after it are handed another
        elif isinstance(earlier, (Normalize, Standardize)):
            handed = handed.union(earlier._keys) if earlier.lazy else handed.difference(earlier._keys)
        elif isinstance(earlier, Transform):  # past an Expand, a draw declares nothing it leaves
            handed |= earlier.patch_locality(Attribute(cache_attribute)).leaves
    return handed.intersection(keys)


def _uncover(stage: "Normalize | Standardize", cache_attribute: Attribute) -> None:
    """Take off the scope the records that lie over the ones ``stage`` applied and that no inverse pops: its ``buried``,
    which the prediction counts from the chain."""
    for key, count in stage.buried.items():
        for _ in range(count):
            cache_attribute.pop(key)


def _unknown(stage: "Normalize | Standardize", cache_attribute: Attribute, seeded: bool) -> list[str]:
    """The statistics ``stage`` measures as it runs: those neither handed to it nor ``seeded`` on a streamed region.
    One a stage before it left and the scope lost is refused: measured here, it would be another tensor's."""
    handed = stage.patch_locality(cache_attribute).takes
    if lost := sorted(key for key in handed if key not in cache_attribute):
        raise TransformError(
            f"'{type(stage).__name__}' takes {lost} from a stage before it, and the cache it is read from keeps none.",
            "Write the Save before it in a format that keeps attributes: mha, h5 or omezarr.",
        )
    known = stage._keys if seeded else handed
    return [key for key in stage._keys if key not in known or key not in cache_attribute]


class Normalize(TransformInverse):
    """Map intensities linearly, the volume's minimum onto ``min_value`` and its maximum onto ``max_value``, and
    optionally invert it. With ``percentiles``, two of the volume's percentiles (numpy's) are mapped in place of
    its extrema, low then high, and what lies outside them is not clipped: ``percentiles: [1, 99]`` onto 0 and 1 is
    Cellpose's ``normalize99``. ``channels`` restricts the statistics and the map to those channels."""

    # The inverse holds one intermediate volume next to its result; the forward writes into its result.
    working_multiple = 1.0

    reads_input_only = True
    writes_input = False

    def __init__(
        self,
        lazy: bool = False,
        channels: list[int] | None = None,
        min_value: float = -1,
        max_value: float = 1,
        inverse: bool = True,
        percentiles: list[float] | None = None,
    ) -> None:
        super().__init__(inverse)
        if max_value <= min_value:
            raise TransformError(
                f"'Normalize' was given max_value={max_value}, which is not above min_value={min_value}.",
                "Give a max_value greater than min_value.",
            )
        if percentiles is not None and not (len(percentiles) == 2 and 0 <= percentiles[0] < percentiles[1] <= 100):
            raise TransformError(
                f"'Normalize' was given percentiles={percentiles}.",
                "Give the two percentiles mapped onto min_value and max_value, low then high, in [0, 100]:"
                " percentiles: [1, 99].",
            )
        if lazy and percentiles is not None:
            raise TransformError(
                "'Normalize' was given lazy and percentiles.",
                "A lazy Normalize leaves its extrema to a later one, which measures its own percentiles: drop one.",
            )
        self.lazy = lazy
        self.min_value = min_value
        self.max_value = max_value
        self.channels = channels
        self.percentiles = percentiles
        #: The two statistics mapped onto ``min_value`` and ``max_value``, as the scope names them.
        self._keys = ("Min", "Max") if percentiles is None else tuple(percentile_key(float(p)) for p in percentiles)
        self.buried: dict[str, int] = {}

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # Rescaling uses the volume-global statistics, seeded once so every patch sees the same range.
        takes = _handed(self, cache_attribute)
        measured = frozenset(self._keys) - takes
        kind = LocalityKind.GLOBAL_STAT if measured else LocalityKind.POINTWISE
        return PatchLocality(kind, stat_keys=measured, stat_channels=self.channels, takes=takes)

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if unknown := _unknown(self, cache_attribute, "StatisticsSeeded" in cache_attribute):
            values = _picked(tensor, (torch.tensor(self.channels),)) if self.channels else tensor
            asked = [key for key in unknown if key.startswith("Percentile:")]
            found = dict(zip(asked, _percentiles(values, [float(key.partition(":")[2]) for key in asked]), strict=True))
            for key in unknown:
                cache_attribute[key] = found[key] if key in found else _extremum(key.lower(), values)
        if not self.lazy:
            input_min, input_max = (float(cache_attribute[key]) for key in self._keys)
            _refuse_nan(self, name, input_min, input_max)
            norm = input_max - input_min

            # Never into the tensor handed over (``writes_input``). Every branch yields the floating dtype the affine
            # map below does: an integer case filled or written in place would stay integer.
            dtype = torch.result_type(tensor, 1.0)
            if norm == 0:
                warnings.warn(
                    f"Norm is zero for case '{name}': input is constant with value = {input_min}.",
                    KonfAIWarning,
                    stacklevel=2,
                )
                if self.channels:
                    tensor = tensor.to(dtype, copy=True)
                    for channel in _distinct(self.channels, tensor):
                        tensor[channel].fill_(self.min_value)
                else:
                    tensor = torch.full_like(tensor, self.min_value, dtype=dtype)
            else:
                # One new volume, then in place: each out-of-place step would allocate a volume of its own.
                span = self.max_value - self.min_value
                if self.channels:
                    tensor = tensor.to(dtype, copy=True)
                    for channel in _distinct(self.channels, tensor):
                        tensor[channel].sub_(input_min).mul_(span).div_(norm).add_(self.min_value)
                else:
                    tensor = _shifted(tensor, input_min).mul_(span).div_(norm).add_(self.min_value)

        return tensor

    def inverse_patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # The inverse only pops what the forward stacked: a per-pixel affine map.
        return PatchLocality(LocalityKind.POINTWISE)

    def inverse(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if self.lazy:
            return tensor
        else:
            _uncover(self, cache_attribute)
            input_min, input_max = (float(cache_attribute.pop(key)) for key in self._keys)
            norm, span = input_max - input_min, self.max_value - self.min_value
            if self.channels:  # the channels the forward rescaled, the others as they are
                restored = tensor.to(torch.result_type(tensor, 1.0), copy=True)
                for channel in _distinct(self.channels, restored):
                    restored[channel].sub_(self.min_value).mul_(norm).div_(span).add_(input_min)
                return restored
            # The product by a float is floating whatever the tensor, so the rest writes into it.
            return ((tensor - self.min_value) * norm).div_(span).add_(input_min)


class UnNormalize(Transform):
    # One intermediate volume stands next to the result.
    working_multiple = 1.0

    reads_input_only = True

    locality = LocalityKind.POINTWISE

    def __init__(self, min_value: int = -1024, max_value: int = 3071) -> None:
        super().__init__()
        self.min_value = min_value
        self.max_value = max_value

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return _shifted(tensor, -1.0).div_(2).mul_(self.max_value - self.min_value).add_(self.min_value)


class Standardize(TransformInverse):
    """Standardize tensors by the mean and standard deviation given, handed by the stages before it, or measured.

    The statistics a stage measures are the ones a streamed case is seeded with: folded in float64, piece
    by piece, as a scan of the store folds them (``konfai.utils.dataset.statistics``), over the tensor in hand
    on the whole-volume route, so the two routes standardize to the same bits. Held in float32, as applied.

    ``nonzero`` standardizes each channel over its pixels that are not exactly 0: its mean and population
    standard deviation (N, not N - 1; 0 taken as 1) over those pixels, applied to them alone, the zeros kept,
    in float32. Per channel always: KonfAI states a ``Standardize``'s numbers per channel. Not invertible (a pixel at 0 and one at the mean both land on 0), so it takes ``inverse: false``.
    """

    working_multiple = 1.0  # at most the mask a masked statistic reads; the fold's pieces, per case
    writes_input = False

    _keys = ("Mean", "Std")
    #: What ``nonzero`` measures each of :attr:`_keys` as.
    _nonzero_keys = ("NonzeroMeanPerChannel", "NonzeroStdPerChannel")

    def __init__(
        self,
        lazy: bool = False,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        mask: str | None = None,
        inverse: bool = True,
        nonzero: bool = False,
    ) -> None:
        super().__init__(inverse)
        if nonzero and mask is not None:
            raise TransformError(
                f"'Standardize' was given nonzero=True and mask={mask!r}.",
                "The non-zero pixels are the mask: drop one of the two.",
            )
        if nonzero and inverse:
            raise TransformError(
                "'Standardize' with nonzero=True cannot be inverted: a pixel at 0 and one at the mean both land on 0.",
                "Set inverse: false.",
            )
        self.lazy = lazy
        self.mean = mean
        self.std = std
        self.mask = mask
        self.nonzero = nonzero
        self._masked_seed = _MaskedStatisticsSeed(mask) if mask is not None else None
        self.reads_input_only = self._masked_seed is None
        self._cases: dict[str, tuple[str, list[int]]] = {}
        self.buried: dict[str, int] = {}

    def case_working_multiple(self, name: str) -> float:
        """Applying: under a mask, the mask; over the non-zero pixels, per channel, the mask, the gathered values and
        their centered copy. Measuring: float64 copies of a piece of the case (the piece and its centered values; under
        a mask, the mask's piece and the selection too; over the non-zero pixels, the selection). A piece within the
        fold's grain is a few MiB whatever the case; one row of every channel over it is a piece of its own, the whole
        of a shallow case. Answered from headers: the shape :meth:`transform_shape` met for this case and the channels
        its group holds."""
        base = 2.5 if self.nonzero else self.working_multiple
        case = self._cases.get(name)
        if case is None or (self.mean is not None and self.std is not None):
            return base
        group, shape = case
        if self._channels(group, name) * int(np.prod(shape[1:], dtype=np.int64)) <= _STATISTICS_UPDATE_ELEMENTS:
            return base
        share = 1.0 / max(1, int(shape[0]))
        copies = 4 if self.mask is not None else 3 if self.nonzero else 2
        # A float64 value is two of the plan's float32 ones.
        return max(base, (1.0 if self.mask is not None else 0.0) + 2 * copies * share)

    def _channels(self, group: str, name: str) -> int:
        """The channels the case's group holds, from its header; one where no dataset of the run holds it."""
        holder = self.dataset_holding(group, name) if group else None
        return int(holder.get_infos(group, name)[0][0]) if holder is not None else 1

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        # Identity on the shape, kept with the case's group for its working multiple; a masked statistic records the
        # group the masked disk scan needs.
        group = group_src or self._cases.get(name, ("", []))[0]
        self._cases[name] = (group, [int(extent) for extent in shape])
        if self._masked_seed is not None:
            self._masked_seed.record_group(group_src)
        return shape

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # A mean or std neither given nor handed is a global statistic: a seeded one, or under a mask a disk scan the
        # stage seeds itself once per case. Over the non-zero pixels it is always the stage's own.
        keys = self._nonzero_keys if self.nonzero else self._keys
        asked = frozenset(key for key, given in zip(keys, (self.mean, self.std), strict=True) if given is None)
        takes = frozenset() if self.nonzero else asked & _handed(self, cache_attribute)
        return PatchLocality(
            LocalityKind.GLOBAL_STAT if asked - takes else LocalityKind.POINTWISE,
            stat_keys=asked - takes if self._masked_seed is None else frozenset(),
            records=frozenset(self._keys) - takes,
            takes=takes,
        )

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if self.nonzero:
            return self._nonzero(name, tensor, cache_attribute)
        streamed = "StatisticsSeeded" in cache_attribute
        # A bare 'Mean' seed is an unmasked stage's.
        unknown = _unknown(self, cache_attribute, streamed and self.mask is None)
        statistics: dict[str, Any] | None = None
        for key, given in zip(self._keys, (self.mean, self.std), strict=True):
            if given is not None:
                cache_attribute[key] = torch.tensor(given)
            elif key in unknown:
                if statistics is None:
                    # What a streamed case is seeded with: the store's fold, here over the tensor in hand.
                    if self.mask is None:
                        statistics = data_statistics(_host_pieces(tensor))
                    elif streamed:  # the mask cannot be indexed against a region: scanned from the stores, once
                        statistics = self._masked_seed.statistics(self.datasets, name)  # type: ignore[union-attr]
                    else:
                        pieces = zip(_host_pieces(tensor), _host_pieces(_mask_of(self, name, tensor)), strict=True)
                        statistics = masked_statistics(pieces)
                cache_attribute[key] = torch.tensor([float(statistics[key.lower()])], dtype=torch.float32)
        if self.lazy:
            return tensor
        mean, std = (cache_attribute.get_tensor(key) for key in ("Mean", "Std"))
        _refuse_nan(self, name, mean, std)
        return self._standardized(tensor, mean, std)

    def _standardized(self, tensor: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        centered = _shifted(tensor, self._broadcast(mean.to(tensor.device), tensor))
        std = self._broadcast(std.to(tensor.device), tensor)
        return centered.div_(std) if _writes_into(centered, std) else centered / std

    @staticmethod
    def _broadcast(stat: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        """Shape a scalar or per-channel statistic to broadcast over a channel-first tensor."""
        if stat.numel() > 1:
            return stat.reshape(-1, *([1] * (tensor.dim() - 1)))
        return stat

    def _nonzero(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        """Each channel over its non-zero pixels, by the statistics a streamed region is seeded with, else those of the
        tensor in hand, folded as a scan of the store folds them (:func:`nonzero_statistics`); what was applied is
        recorded per channel."""
        keys = self.patch_locality(cache_attribute).stat_keys
        measured: dict[str, Any] = {}
        if "StatisticsSeeded" in cache_attribute and all(key in cache_attribute for key in keys):
            measured = {key: cache_attribute.get_np_array(key) for key in keys}
        elif keys:
            measured = dict(zip(self._nonzero_keys, nonzero_statistics(_host_pieces(tensor)).values(), strict=True))
            if MEASURING_STATISTICS in cache_attribute:
                for key in keys:
                    cache_attribute[key] = np.asarray(measured[key], dtype=np.float32)
        means, stds = (
            measured[key] if given is None else given
            for key, given in zip(self._nonzero_keys, (self.mean, self.std), strict=True)
        )
        out = tensor.to(torch.float32, copy=True)
        applied: list[tuple[float, float]] = []
        for index, channel in enumerate(out):
            selected = channel != 0
            values = channel[selected]
            # A channel of no non-zero pixel reads 0 and 1: applied to no pixel, it is left as it is.
            mean, std = _stated(means, index), _stated(stds, index)
            applied.append((mean, std))
            if not self.lazy and values.numel():
                _refuse_nan(self, name, mean, std)
                channel[selected] = (values - mean).div_(std)
        for key, values in zip(self._keys, zip(*applied, strict=True), strict=True):
            cache_attribute[key] = torch.tensor(values)
        return tensor if self.lazy else out

    def inverse_patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # Mask or not, the inverse only pops the Mean/Std the forward stacked: a per-pixel affine map.
        return PatchLocality(LocalityKind.POINTWISE)

    def inverse(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if self.lazy:
            return tensor
        else:
            _uncover(self, cache_attribute)
            # The stats parse back as float64 on the CPU; float32 on the volume's device keeps an
            # fp16 output from being promoted.
            mean = self._broadcast(cache_attribute.pop_tensor("Mean").to(tensor.device, torch.float32), tensor)
            std = self._broadcast(cache_attribute.pop_tensor("Std").to(tensor.device, torch.float32), tensor)
            scaled = tensor * std
            return scaled.add_(mean) if _writes_into(scaled, mean) else scaled + mean


class Fill(Transform):
    """Set every pixel to ``value``, the case's grid and geometry kept, in float32: an image of ones (or zeros) of
    the case, for instance to resample into the share of another grid it covers (``Resample``'s ``fill`` marks the
    rest)."""

    working_multiple = 0.0
    locality = LocalityKind.POINTWISE

    def __init__(self, value: float = 1.0) -> None:
        super().__init__()
        self.value = float(value)

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        del name, cache_attribute
        return torch.full_like(tensor, self.value, dtype=torch.float32)


class Gaussian(Transform):
    """A Gaussian blur of the spatial axes, ``scipy.ndimage.gaussian_filter(x, sigma, mode=border,
    truncate=truncate)``, in the input's float dtype (float32 for an integer input). ``sigma`` counts pixels, or with
    ``mm`` the unit of the case's ``Spacing``, each axis then blurred by its own count. ``border`` is what is read
    past the volume: ``mirror``, ``reflect``, ``nearest`` or ``constant`` (zeros). ``recursive`` blurs with the
    response of ITK's ``RecursiveGaussianImageFilter``, which ``truncate`` does not cut: with ``mm`` and ``border:
    nearest``, ``SmoothingRecursiveGaussian``."""

    working_multiple = 7.0  # in float64: a piece of the volume with its margins, its pairs and its sums
    reads_input_only = True

    def __init__(
        self,
        sigma: float = 1.0,
        mm: bool = False,
        border: str = "mirror",
        truncate: float = 4.0,
        recursive: bool = False,
    ) -> None:
        super().__init__()
        if sigma <= 0 or truncate <= 0:
            raise TransformError(f"'Gaussian' was given sigma={sigma} and truncate={truncate}.", "Both are above 0.")
        self.sigma = float(sigma)
        self.mm = mm
        self.border = checked_border("Gaussian", border)
        self.truncate = float(truncate)
        self.recursive = recursive

    def _sigmas(self, cache_attribute: Attribute) -> list[float] | None:
        """The sigma in pixels, per axis in array order under ``mm`` (None for a case with no spacing)."""
        if not self.mm:
            return [self.sigma]
        if "Spacing" not in cache_attribute:
            return None
        return [self.sigma / float(step) for step in cache_attribute.get_np_array("Spacing")[::-1]]

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        sigmas = self._sigmas(cache_attribute)
        if sigmas is None:
            return PatchLocality(LocalityKind.WHOLE_VOLUME, reason="its halo is sigma over the case's spacing")
        halo = tuple(len(gaussian_kernel(sigma, self.truncate, self.recursive)) - 1 for sigma in sigmas)
        return PatchLocality(LocalityKind.HALO, halo=halo)

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        sigmas = self._sigmas(cache_attribute)
        rank = tensor.dim() - 1
        if sigmas is None or len(sigmas) not in (1, rank):
            raise TransformError(
                f"'Gaussian' counts its sigma in mm and case '{name}' has no spacing for its {rank} axes.",
                "Give the case a Spacing, or count the sigma in pixels (mm: false).",
            )
        return gaussian_filter(tensor, sigmas * (rank // len(sigmas)), self.border, self.truncate, self.recursive)


class TensorCast(TransformInverse):
    working_multiple = 1.0

    reads_input_only = True

    # Wide enough to hold every dtype a volume is read as (int8/int16/uint8/float32) with no value moved.
    _VALUE_PRESERVING_DTYPES = frozenset({torch.float32, torch.float64})

    def __init__(self, dtype: str = "float32", inverse: bool = True, round: bool = False) -> None:
        super().__init__(inverse)
        self.dtype: torch.dtype = TensorCast.safe_dtype_cast(dtype)
        #: Round to the nearest integer first, half to even (numpy's ``rint``), where a cast truncates.
        self.round = round

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        # The stored volume's statistics stay a later GLOBAL_STAT's input only where the cast keeps
        # every value: float32 holds an int16 exactly, float16 runs out of mantissa at 2048.
        return PatchLocality(
            LocalityKind.POINTWISE,
            preserves_statistics=self.dtype in TensorCast._VALUE_PRESERVING_DTYPES and not self.round,
        )

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if self.apply_inverse:  # an entry no inverse pops would be popped by another cast's
            cache_attribute["dtype"] = str(tensor.dtype).replace("torch.", "")
        if self.round and tensor.is_floating_point():
            tensor = torch.round(tensor)
        return tensor.type(self.dtype)

    @staticmethod
    def safe_dtype_cast(dtype_str: str) -> torch.dtype:
        dtype = getattr(torch, dtype_str, None)
        if not isinstance(dtype, torch.dtype):
            raise TransformError(f"'{dtype_str}' is not a torch dtype.", "Name one: float32, float16, int16, uint8...")
        return dtype

    def inverse(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return tensor.to(TensorCast.safe_dtype_cast(cache_attribute.pop("dtype")))


class HistogramMatching(Transform):
    """Match a volume's intensity distribution onto a reference group's.

    Whole-volume: the LUT is built from the volume's 256-bin histogram, which is not a statistic
    ``GLOBAL_STAT`` names.
    """

    def __init__(self, reference_group: str) -> None:
        super().__init__()
        self.reference_group = reference_group

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        return PatchLocality(
            LocalityKind.WHOLE_VOLUME, reason="its lookup table is built from the whole volume's histogram"
        )

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        image = data_to_image(tensor, cache_attribute)
        reference = self.dataset_holding(self.reference_group, name)
        if reference is None:
            raise DatasetManagerError(
                f"The reference '{self.reference_group}/{name}' is not in any dataset.",
                "Add the group to a dataset the run reads, or name one that is there.",
            )
        image_ref = reference.read_image(self.reference_group, name)
        _require_simpleitk()
        matcher = sitk.HistogramMatchingImageFilter()
        matcher.SetNumberOfHistogramLevels(256)
        matcher.SetNumberOfMatchPoints(1)
        matcher.SetThresholdAtMeanIntensity(True)
        result, _ = image_to_data(matcher.Execute(image, image_ref))
        return torch.tensor(result)


class Statistics(Transform):
    """Record the volume's Min/Max/Mean/Std on the case, under ``Image*`` keys.

    The four numbers are what the disk-statistics scan computes, so a streamed chain seeds them
    (``GLOBAL_STAT``) and each region restates the case's answer.
    """

    working_multiple = 2.0

    _KEYS = (("Min", "ImageMin"), ("Max", "ImageMax"), ("Mean", "ImageMean"), ("Std", "ImageStd"))

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        return PatchLocality(
            LocalityKind.GLOBAL_STAT, stat_keys=frozenset({"Min", "Max", "Mean", "Std"}), records=frozenset()
        )

    def __call__(self, name: str, tensors: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        trusted = "StatisticsSeeded" in cache_attribute
        measured: dict[str, Any] = {}
        if not trusted or any(seeded not in cache_attribute for seeded, _ in self._KEYS):
            measured = data_statistics(_host_pieces(tensors))
        for seeded, recorded in self._KEYS:
            # in float32, as a seed is
            value = float(np.float32(measured[seeded.lower()])) if measured else _seeded_scalar(cache_attribute, seeded)
            cache_attribute[recorded] = value
            if measured and MEASURING_STATISTICS in cache_attribute:
                cache_attribute[seeded] = value
        return tensors


class CaseStatistic(Transform):
    """One float32 channel on the input's grid, every pixel the case's statistic the class ``statistic`` names (a
    classpath, ``model:NoiseSigma``). That class reads ``halo`` pixels past a region, edge-replicated past the volume's
    border, maps the float64 block to a 1-D ``partial`` of the region's own pixels, and turns the float64 sum of the
    partials into the 0-d statistic with ``finish``. Streamed, the stored volume is folded by bounded slabs first.
    Every other key of the stage's mapping is an argument of the class (``statistic: model:NoiseSigma, coils: 0``)."""

    # A float64 copy of the volume padded by the halo, and what the class's partial makes of it in float64 (a
    # Laplacian residual and its square hold three volumes more).
    working_multiple = 6.0
    #: What the fold holds an element of a scanned block: the block in float64 and three float64 copies more.
    _FOLD_BYTES = 4 * 8

    def __init__(self, statistic: str) -> None:
        super().__init__()
        module, name = get_module(statistic, "konfai.data.transform")
        self.factory = module_attribute(module, name)
        if "statistic" in inspect.signature(self.factory).parameters:
            raise TransformError(
                f"'{statistic}' has a parameter 'statistic', which the CaseStatistic stage reads for itself.",
                "Rename it: every other key of the CaseStatistic mapping is the class's.",
            )
        self._statistic: Any = None
        self.key = f"Statistic:{statistic}"

    def prepare(self, konfai_args: str) -> None:
        # Bound here, not lazily: a strict read of the config counts a key only if something read it.
        self._statistic = apply_config(konfai_args)(self.factory)()

    @property
    def statistic(self) -> Any:
        """The bound class; a stage built in Python, never prepared, builds it from its defaults."""
        if self._statistic is None:
            self._statistic = self.factory()
        return self._statistic

    def output_channels(self, channels: int) -> int:
        return 1

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        return PatchLocality(
            LocalityKind.GLOBAL_STAT, stat_keys=frozenset({self.key}), records=frozenset(), measure=self._measure
        )

    def _fold(self, blocks: Iterable[Any]) -> float:
        partials = (self.statistic.partial(torch.as_tensor(block, dtype=torch.float64)) for block in blocks)
        return float(self.statistic.finish(sum(partials)))

    def _measure(self, dataset: Dataset, group: str, entry: str) -> float:
        return self._fold(dataset.iter_data_blocks(group, entry, int(self.statistic.halo), self._FOLD_BYTES)())

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        if "StatisticsSeeded" in cache_attribute and self.key in cache_attribute:
            value = float(cache_attribute[self.key])
        else:
            halo = int(self.statistic.halo)
            padded = torch.nn.functional.pad(tensor[None].double(), (halo, halo) * (tensor.dim() - 1), "replicate")
            value = self._fold([padded[0]])
            if MEASURING_STATISTICS in cache_attribute:
                cache_attribute[self.key] = value
        return torch.full((1, *tensor.shape[1:]), value, dtype=torch.float32, device=tensor.device)
