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

"""Operators that aggregate several tensors into one, and the contract that lets them stream.

The predictor reduces the copies of one case (an ensemble, a TTA draw); the transform workflow
reduces one region across N cases. Both fold a leading axis at fixed pixel, region by region.
Subclass :class:`Reduction` and reference it by classpath.
"""

from abc import ABC, abstractmethod
from typing import ClassVar

import torch

from konfai.data.sampling import _less, _where
from konfai.utils.errors import ReductionError


class Reduction(ABC):
    """Aggregate a list of tensors, one per case, into one.

    Implement :meth:`__call__`; override :meth:`start`, :meth:`accumulate` and :meth:`finalize` when
    the operator can fold cases one at a time. Both engines hand over ``[1, K, C, *spatial]``: a
    singleton stack axis, the axis distinguishing the folded things, then the volume.
    """

    #: ``True`` declares a per-pixel operation over the case axis: every output pixel depends only on
    #: the SAME pixel of each input. Anything reading across spatial positions must stay ``False``.
    #: The streamed gates check nothing else: a wrong ``True`` corrupts a streamed output, a wrong
    #: ``False`` costs the whole-volume path.
    voxel_local: bool = False

    #: Whether :meth:`accumulate` can fold cases one at a time (working set: two regions, whatever
    #: N is). A wrong ``True`` is a wrong plan; a wrong ``False`` only costs memory.
    incremental: bool = False

    #: Buffers-worth this operator allocates on top of the regions it is handed (a stack, a sorted
    #: copy). The plan multiplies it into the peak it sizes regions against.
    working_multiple: float = 0.0

    def working_multiple_for(self, cases: int) -> float:
        """:attr:`working_multiple` for a fold of ``cases`` members, which is what the plan asks.

        The attribute is the worst case; an operator whose route depends on the count answers what
        THAT route holds.
        """
        return float(self.working_multiple)

    @abstractmethod
    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError()

    def output_channels(self, channels: int, cases: int) -> int:
        """How many channels folding ``cases`` volumes of ``channels`` leaves; the same by default.
        The plan sizes and probes the output with it (``Concat`` widens)."""
        del cases
        return channels

    def start(self) -> None:
        """Begin one region. The default buffers, so a non-incremental operator needs nothing."""
        self._buffer: list[torch.Tensor] = []

    def accumulate(self, tensor: torch.Tensor) -> None:
        """Fold one case's region in. The default keeps it, which is what ``__call__`` expects."""
        self._buffer.append(tensor)

    def finalize(self) -> torch.Tensor:
        """The reduced region, and the end of this region's state."""
        result = self(self._buffer)
        self._buffer = []
        return result


def norm_over(values: torch.Tensor, axis: int) -> torch.Tensor:
    """The Euclidean norm of ``values`` over ``axis``, a component at a time. On the CPU, ``torch.linalg.norm`` over an
    axis before the spatial ones takes 20 to 100 times as long."""
    first, *others = values.unbind(axis)
    total = first.square()
    for component in others:
        total += component.square()  # no addcmul_: see Std
    return total.sqrt_()


def _averaged_dtype(reference: torch.dtype) -> torch.dtype:
    """The dtype an average of ``reference`` values belongs in: floating inputs keep their own,
    integer inputs widen to float32."""
    return reference if reference.is_floating_point else torch.float32


class _Running(Reduction):
    """A float32 total the cases are added to in turn, which ``Mean`` and ``Sum`` close each their own way. A lone
    case is the answer as it stands, in the dtype :func:`_averaged_dtype` says. An ensemble adds its models' outputs
    in place into the total :meth:`opened` makes of the first, closed by :meth:`closed` (``ModelComposite``)."""

    voxel_local = True
    incremental = True

    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        if len(tensors) == 1:
            return tensors[0].to(_averaged_dtype(tensors[0].dtype))
        self.start()
        for tensor in tensors:
            self.accumulate(tensor)
        return self.finalize()

    def start(self) -> None:
        self._total: torch.Tensor | None = None
        self._dtype: torch.dtype = torch.float32
        self._count = 0

    def accumulate(self, tensor: torch.Tensor) -> None:
        if self._total is None:
            self._total, self._dtype = tensor.to(torch.float32, copy=True), tensor.dtype
        else:
            # Promoted by the add, to the same bits as float(); on the CPU the kernel still casts an
            # integer member through a float32 copy of it. A member wider than float32 would be added
            # at its own width and rounded after, so it is narrowed first.
            promoted = torch.promote_types(torch.float32, tensor.dtype) is torch.float32
            self._total.add_(tensor if promoted else tensor.float())
        self._count += 1

    def finalize(self) -> torch.Tensor:
        if self._total is None:
            name = type(self).__name__
            raise ReductionError(f"{name}.finalize() with no case accumulated.", "Accumulate at least one case.")
        total, count = self._total, self._count
        self._total, self._count = None, 0
        return self.closed(total, count).to(_averaged_dtype(self._dtype))

    def opened(self, first: torch.Tensor) -> torch.Tensor:
        """The total the other outputs are added to in place, from the first."""
        return first

    def closed(self, total: torch.Tensor, count: int) -> torch.Tensor:
        """The fold of the ``count`` cases added to ``total``, in place."""
        raise NotImplementedError


class Mean(_Running):
    """Average the cases element-wise, accumulated in float32 and returned as :func:`_averaged_dtype` says."""

    def closed(self, total: torch.Tensor, count: int) -> torch.Tensor:
        # A lone case is the answer as it stands, and dividing it by one would copy it.
        return total if count == 1 else total.div_(count)


class Sum(_Running):
    """Add the cases element-wise, as ``Mean`` adds them, so it streams and folds the same way (a displacement and
    another read at its end, composed)."""

    def opened(self, first: torch.Tensor) -> torch.Tensor:
        # Label maps are counted in float32, as the incremental route counts them, and not in their own width.
        return first if first.is_floating_point() or first.is_complex() else first.float()

    def closed(self, total: torch.Tensor, count: int) -> torch.Tensor:
        return total


class Std(Reduction):
    """The element-wise standard deviation across cases: the ensemble-spread map.

    Welford's running moments. Unbiased (N-1), matching ``torch.std``; a single case has no spread
    and finalizes to zeros.
    """

    voxel_local = True
    incremental = True
    # Two persistent accumulators (mean, m2) plus, per accumulate: the float copy of the case,
    # ``delta``, and ``value - mean`` again after the mean moved: five buffers beside the region.
    working_multiple = 5.0

    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        self.start()
        for tensor in tensors:
            self.accumulate(tensor)
        return self.finalize()

    def start(self) -> None:
        self._count = 0
        self._mean: torch.Tensor | None = None
        self._m2: torch.Tensor | None = None

    def accumulate(self, tensor: torch.Tensor) -> None:
        value = tensor.float()
        self._count += 1
        if self._mean is None or self._m2 is None:
            self._mean, self._m2 = value.clone(), torch.zeros_like(value)
            return
        delta = value - self._mean
        self._mean.add_(delta / self._count)
        # A multiply then an add, each rounded. addcmul_ may fuse them on one path of its loop and not on
        # another, and the path a pixel takes depends on the tensor's size: on ARM a region-wise fold
        # drifted from the whole volume by one ULP.
        self._m2.add_(delta.mul_(value - self._mean))

    def finalize(self) -> torch.Tensor:
        if self._mean is None or self._m2 is None:
            raise ReductionError("Std.finalize() with no case accumulated.", "Accumulate at least one case.")
        result = torch.zeros_like(self._mean) if self._count < 2 else (self._m2 / (self._count - 1)).sqrt_()
        self._mean, self._m2, self._count = None, None, 0
        return result


class Median(Reduction):
    """The element-wise median across cases, averaging the middle pair on an even count as
    ``numpy.median`` does. Not incremental: every case is resident at one region. Not for label
    maps; fold segmentations with :class:`Vote`.
    """

    voxel_local = True
    # THE MIDDLE IS SELECTED, NEVER SORTED. A selection network of element-wise min/max holds a
    # window of the k+1 smallest members seen so far: no stack, no int64 indices, and the members
    # stay in the dtype they arrived in. The attribute is the worst case the plan may see;
    # :meth:`working_multiple_for` prices the network for the count it is handed.
    working_multiple = 2.5
    #: What the hand-written networks (three to five) hold beside the members they are handed.
    _NETWORK_MULTIPLE: ClassVar[dict[int, float]] = {1: 1.0, 2: 1.5, 3: 1.0, 4: 2.5, 5: 1.5}
    #: Past five, the window: k+1 float32 buffers for k = count // 2, and the two it blends.
    _WINDOW_MULTIPLE = 1.8
    #: Integer dtypes no wider than float32 that torch takes an element-wise min/max of on every device.
    _SELECTED_AS_STORED: ClassVar[frozenset[torch.dtype]] = frozenset(
        {torch.uint8, torch.int8, torch.int16, torch.int32}
    )

    def working_multiple_for(self, cases: int) -> float:
        if cases > 5:
            return self._WINDOW_MULTIPLE
        return self._NETWORK_MULTIPLE.get(cases, float(self.working_multiple))

    @staticmethod
    def _median_of_three(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(a, b), torch.minimum(torch.maximum(a, b), c))

    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        dtype = _averaged_dtype(tensors[0].dtype)
        if len(tensors) == 1:
            return tensors[0].to(dtype)
        # A cast to the averaging dtype is monotone, so it commutes with min/max: members of one dtype
        # torch selects in are selected as stored and only the middle pair is widened, without a
        # float32 copy of every member. Any other cohort is widened first (torch has no uint16 or
        # uint32 min/max kernel on the CPU).
        stored = tensors[0].dtype
        as_stored = stored in self._SELECTED_AS_STORED and all(tensor.dtype == stored for tensor in tensors)
        low, high = self._middle_pair(tensors, stored if as_stored else dtype)
        if low is high:
            return low.to(dtype)
        # Widened one after the other: the stored pair and both widened copies are never held at once.
        low = low.to(dtype)
        high = high.to(dtype)
        return torch.lerp(low, high, 0.5)

    def _middle_pair(self, members: list[torch.Tensor], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The one middle member of an odd fold (the same tensor twice), or the two an even fold
        averages: by a hand-written network up to five members, by the insertion window past it.
        ``dtype`` is what the network computes in: up to five members are widened to it together,
        past that one at a time as the window takes them."""
        minimum, maximum = torch.minimum, torch.maximum
        count = len(members)
        if count > 5:
            return self._middle_pair_by_window(members, dtype)
        members = [member.to(dtype) for member in members]
        if count == 2:
            first, second = members
            return minimum(first, second), maximum(first, second)
        if count == 3:
            middle = self._median_of_three(*members)
            return middle, middle
        if count == 4:
            a, b, c, d = members
            a, b = minimum(a, b), maximum(a, b)
            c, d = minimum(c, d), maximum(c, d)
            second, third = maximum(a, c), minimum(b, d)
            return minimum(second, third), maximum(second, third)
        a, b, c, d, e = members
        a, b = minimum(a, b), maximum(a, b)
        c, d = minimum(c, d), maximum(c, d)
        a, c = minimum(a, c), maximum(a, c)  # a is the fold's smallest: out of the running
        b, d = minimum(b, d), maximum(b, d)  # d is its largest: out too
        middle = self._median_of_three(b, c, e)
        return middle, middle

    @staticmethod
    def _middle_pair_by_window(members: list[torch.Tensor], dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """The middle pair of any count, by an insertion window of the ``k + 1`` smallest seen,
        ``k = count // 2``. Each insertion is a chain of element-wise min/max, and the values are
        the ones a full sort returns, to the bit."""
        count = len(members)
        keep = count // 2 + 1
        window: list[torch.Tensor] = []
        for member in members:
            window.append(member.to(dtype))
            for index in range(len(window) - 1, 0, -1):
                lower, upper = window[index - 1], window[index]
                window[index - 1], window[index] = torch.minimum(lower, upper), torch.maximum(lower, upper)
            if len(window) > keep:
                window.pop()
        middle = window[count // 2]
        if count % 2:
            return middle, middle
        return window[count // 2 - 1], middle


class Vote(Reduction):
    """The label the most cases agree on, per pixel: the operator for folding segmentations. It
    picks and never blends, keeps the input's dtype, and breaks a tie on the smallest label. Not
    incremental."""

    voxel_local = True
    # What the running best holds beside the members: two counts, the best label, the mask deciding
    # it and the comparisons behind it. A fixed set of planes, so as a share of the cohort it
    # shrinks with the count; the attribute is the two-member fold, the worst case.
    working_multiple = 2.0

    def working_multiple_for(self, cases: int) -> float:
        return 4.0 / cases if cases > 1 else 0.0

    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        if len(tensors) == 1:
            return tensors[0]
        # NOT torch.mode: its tie-break is the smallest label on CPU and the LARGEST on CUDA, so a
        # --gpu reduce and a CPU reduce would write different label maps. Every member is a
        # candidate counted against the others, and the running best keeps a strictly larger count
        # or the same count on a smaller label: the smallest label with the most votes, on every
        # device and whatever the members' order.
        best, best_votes = tensors[0], self._votes_for(0, tensors)
        for index in range(1, len(tensors)):
            member, votes = tensors[index], self._votes_for(index, tensors)
            # One mask, folded in place and dropped before the next member is counted: a comparison kept is a plane
            # held, and a wide unsigned label is ordered through a plane of its own.
            better = _less(member, best)
            better &= votes == best_votes
            better |= votes > best_votes
            best = _where(better, member, best)
            best_votes = torch.where(better, votes, best_votes)
            del better
        return best

    @staticmethod
    def _votes_for(index: int, tensors: list[torch.Tensor]) -> torch.Tensor:
        """How many members hold member ``index``'s label, per pixel: its own vote and every equal
        one. Counted in uint8 from the mask viewed as uint8, the same dtype on both sides of the
        add; int16 past 255 members, where uint8 would wrap."""
        member = tensors[index]
        votes = torch.ones_like(member, dtype=torch.uint8 if len(tensors) < 256 else torch.int16)
        for other_index, other in enumerate(tensors):
            if other_index != index:
                votes.add_((other == member).view(torch.uint8))
        return votes


class Concat(Reduction):
    """Concatenate the cases along the channel dimension."""

    voxel_local = True  # along the channel axis: per pixel
    working_multiple = 0.0  # the concatenation is the output region, charged at its own width

    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=1)

    def output_channels(self, channels: int, cases: int) -> int:
        return channels * cases
