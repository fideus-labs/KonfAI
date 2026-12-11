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

"""A case prepared where the network reads it."""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from torch.utils._pytree import tree_leaves, tree_map

#: The case's chain over one region of what it lands, every channel read: ``DatasetManager.read_region``.
ReadRegion = Callable[[tuple[slice, ...]], torch.Tensor]


_READ_ONLY = "This image is read where it is indexed, and holds nothing to write into: write into its clone()."


def held(value: Any) -> Any:
    """``value`` with every case on demand in it read whole."""
    return tree_map(lambda each: each.whole() if isinstance(each, OnDemand) else each, value)


class OnDemand(torch.Tensor):
    """A case as its chain leaves it, read and prepared where it is indexed: ``image[0, 0, 10:20]`` is those slices
    alone. An index of the axes before the spatial ones (the batch, the channels) is still on demand; any other
    operation, an index by a tensor included, takes the case whole: the same values, held. It holds nothing to write
    into: an operation in place is refused.

    Handed to a network one of whose modules reads its inputs by parts (``reads_on_host``), for a case that is one patch;
    its other modules are handed the case whole.
    """

    _read: ReadRegion
    _spatial: int

    @staticmethod
    def __new__(
        cls, read: ReadRegion, shape: torch.Size, dtype: torch.dtype, device: torch.device, spatial: int
    ) -> "OnDemand":
        self = torch.Tensor._make_wrapper_subclass(cls, shape, dtype=dtype, device=device)  # type: ignore[attr-defined]
        self._read, self._spatial = read, spatial
        return self

    __torch_function__ = torch._C._disabled_torch_function_impl  # type: ignore[assignment]

    @classmethod
    def __torch_dispatch__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:  # type: ignore[override]
        kwargs = kwargs or {}
        for at, taken in enumerate(func._schema.arguments):
            given = args[at] if at < len(args) else kwargs.get(taken.name)
            if taken.alias_info is not None and taken.alias_info.is_write:
                if any(isinstance(each, cls) for each in tree_leaves(given)):
                    raise TypeError(_READ_ONLY)
        return func(*held(args), **held(kwargs))

    @property
    def _extents(self) -> torch.Size:
        return self.shape[self.ndim - self._spatial :]

    def whole(self) -> torch.Tensor:
        return self._read(tuple(slice(0, extent) for extent in self._extents))

    def numpy(self, *, force: bool = False) -> np.ndarray:
        return self.whole().numpy(force=force)

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        return self.whole().__dlpack__(*args, **kwargs)

    def __repr__(self, *, tensor_contents: Any = None) -> str:  # type: ignore[override]
        return f"OnDemand(shape={tuple(self.shape)}, dtype={self.dtype})"

    def __setitem__(self, index: Any, value: Any) -> None:
        raise TypeError(_READ_ONLY)

    def __getitem__(self, index: Any) -> torch.Tensor:
        parts = index if isinstance(index, tuple) else (index,)
        if any(isinstance(p, bool) or not isinstance(p, int | np.integer | slice | None | type(...)) for p in parts):
            return self.whole()[index]
        # torch's own answer on a tensor of one stored value: its shape, its errors
        shape = torch.zeros((), dtype=self.dtype).expand(self.shape)[index].shape
        given = sum(p is not None and p is not ... for p in parts)
        at = parts.index(...) if ... in parts else len(parts)
        parts = (*parts[:at], *[slice(None)] * (self.ndim - given), *parts[at + 1 :])
        lead: list[Any] = []  # what is taken of the axes before the spatial ones
        region: list[slice] = []  # what is read
        inside: list[Any] = []  # what is taken of it
        axes = iter(range(self._spatial - self.ndim, self._spatial))  # a spatial axis is 0 or above
        for part in parts:
            if part is None:
                (inside if region else lead).append(None)
                continue
            axis = next(axes)
            if axis < 0:
                lead.append(part)
                continue
            extent = self._extents[axis]
            if isinstance(part, slice):
                start, stop, step = part.indices(extent)
                region.append(slice(start, stop))
                inside.append(slice(None, None, step))
            else:
                region.append(slice(int(part) % extent, int(part) % extent + 1))
                inside.append(0)
        if 0 in shape:
            return torch.empty(shape, dtype=self.dtype, device=self.device)
        taken = (*lead, ...)
        if region == [slice(0, extent) for extent in self._extents] and inside == [slice(None, None, 1)] * len(region):
            return OnDemand(lambda region: self._read(region)[taken], shape, self.dtype, self.device, self._spatial)
        return self._read(tuple(region))[taken][(..., *inside)]
