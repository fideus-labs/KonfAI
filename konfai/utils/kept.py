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

"""What a tool keeps from one prediction to the next, for the life of the process."""

import itertools
import threading
from collections.abc import Callable, Hashable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, TypeVar

import torch
from torch.utils._pytree import tree_leaves, tree_map

from konfai.utils.budget import available_memory_bytes
from konfai.utils.dataset import Attribute
from konfai.utils.on_demand import held
from konfai.utils.vram import resident_room

T = TypeVar("T")

_KEPT: dict[Hashable, Any] = {}

#: How many images ``of_image`` keeps something of: the last ones shown.
IMAGES = 4

#: The member of an ensemble that runs (``ModelComposite``): what each makes of an image is its own.
MEMBER: ContextVar[int] = ContextVar("member", default=0)

_LOCK = threading.Lock()


def kept(key: Hashable, make: Callable[[], T]) -> T:
    """What a tool keeps from one prediction to the next, made once under ``key`` (the tool, its weights, its
    device) and held for the life of the process."""
    # ponytail: nothing is ever dropped; evict by use when one process serves several prompted apps.
    if key not in _KEPT:
        _KEPT[key] = make()
    return _KEPT[key]


@contextmanager
def scope() -> Iterator[None]:
    """What the tools keep while it is open is its own, and goes at its exit; what they kept before is theirs again."""
    global _KEPT
    outside, _KEPT = _KEPT, {}
    try:
        yield
    finally:
        _KEPT = outside


def _tensors(value: Any) -> list[torch.Tensor]:
    return [leaf for leaf in tree_leaves(value) if isinstance(leaf, torch.Tensor)]


def _moved(value: Any, devices: Iterable[torch.device]) -> Any:
    each = iter(devices)
    return tree_map(lambda leaf: leaf.to(next(each)) if isinstance(leaf, torch.Tensor) else leaf, value)


def of_image(header: Attribute, key: Hashable, make: Callable[[], T]) -> T:
    """What a tool makes of the image alone (its statistics, its encoding), made once under ``key`` while a session
    predicts on that image, and dropped once ``IMAGES`` others have come; made each time for an image no session holds.
    ``header`` is the image's attributes: a session's image has its ``ImageToken`` there, and its augmented copies none.

    Where its tensors are kept is not the tool's to choose: on the device each was made on while a run leaves them room
    there (``resident_room``, as it was at the last image's first), then on the host within half of what it has free
    without them, then nowhere, and they are made again; the oldest go first. Each is handed back on the device it was
    made on. What holds no tensor when it is made (an empty list, a session) is kept as it is."""
    if "ImageToken" not in header:
        return make()
    token, key = header["ImageToken"], (MEMBER.get(), key)
    with _LOCK:
        made: dict[tuple[str, Hashable], tuple[Any, list[torch.device]]] = kept("images: made", dict)
        if (token, key) in made:
            value, devices = made[token, key]
            there = not devices or [tensor.device for tensor in _tensors(value)] == devices
            return value if there else _moved(value, devices)
    value, host = held(make()), torch.device("cpu")
    devices = [tensor.device for tensor in _tensors(value)]
    with _LOCK:
        made[token, key] = (value, devices)
        tokens: list[str] = kept("images: tokens", list)
        rooms: dict[torch.device, float] = kept("images: rooms", dict)
        if token not in tokens:
            tokens.append(token)
            rooms.clear()
            for each in [each for each in made if each[0] in tokens[:-IMAGES]]:
                del made[each]
            del tokens[:-IMAGES]
        for place in dict.fromkeys((*devices, host)) if devices else ():
            sizes = {
                each: sum(tensor.nbytes for tensor in _tensors(values) if tensor.device == place)
                for each, (values, at) in made.items()
                if at
            }
            if place not in rooms:  # a share of what is free there without them
                taken = sum(sizes.values())
                cuda = place.type == "cuda"
                rooms[place] = resident_room(place, taken) if cuda else (available_memory_bytes()[0] + taken) / 2
            while sum(sizes.values()) > rooms[place]:
                oldest = next(each for each, size in sizes.items() if size)
                del sizes[oldest]
                values, at = made[oldest]
                if place == host:
                    del made[oldest]
                else:
                    made[oldest] = (_moved(values, itertools.repeat(host)), at)
    return value
