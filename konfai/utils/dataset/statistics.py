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


"""Running statistics of a volume read block by block on the store's own grid."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import numpy as np

from konfai.utils.budget import MINIMUM_DECLARED_BUDGET_BYTES, budget_share, format_bytes, per_rank_budget_bytes
from konfai.utils.errors import DatasetManagerError

#: What an OME-Zarr reader holds beside the blocks it decodes.
_STORE_READER_BYTES = 48 << 20
#: Elements a block of ``Dataset.iter_data_blocks`` holds when no budget was declared: the read grain
#: of a scan (the statistics fold, the quantile scan), whatever the backend.
_STATISTICS_CHUNK_ELEMENTS = 8_000_000
#: Blocks a scan holds at its peak: the map of the one being read, its copy, and the copy the fold
#: has not released yet, a generator reading the next while its caller still names the last.
#: Measured at 95.6 MiB of resident set for a 30.5 MiB block over a 78 MiB case.
_STATISTICS_BLOCKS_IN_FLIGHT = 3
#: The bytes a scanned element is priced at when the source's own size is not known. A block is the
#: store's OWN dtype, so where the store can be asked (:meth:`Dataset._scanned_element_bytes`) it
#: answers instead.
_STATISTICS_ELEMENT_BYTES = 4
#: Elements one running-statistics update takes at once, so its float64 temporaries stay in cache.
#: Below the block on purpose: the block is the READ grain of a chunked store.
_STATISTICS_UPDATE_ELEMENTS = 1 << 18


def chunk_hull_voxels(span: Sequence[slice], granularity: Sequence[int], shape: Sequence[int]) -> int:
    """The pixels a store of ``granularity`` materializes to serve ``span``.

    A chunked read decodes whole blocks and assembles the window out of them, so what it holds is
    the block-aligned hull of the window, never the window: a span that straddles two planes of the
    grid pays both in full, and one aligned to the grid pays exactly itself. The hull is capped at
    the array. The three sequences describe the same axes, in the same order.
    """
    hull = 1
    for part, block, extent in zip(span, granularity, shape, strict=True):
        low, high = max(0, part.start), min(int(extent), part.stop)
        if high <= low:
            return 0
        step = max(1, int(block))
        hull *= min(int(extent), -(-high // step) * step) - low // step * step
    return hull


def _scan_block_on_the_store_grid(
    rows: int,
    extent: int,
    plane: int,
    granularity: Sequence[int] | None,
    budget: float | None,
    element_bytes: int = _STATISTICS_ELEMENT_BYTES,
    companions: Sequence[tuple[Sequence[int] | None, int]] = (),
    piece: int = 1,
    halo: int = 0,
    fold_bytes: int = 0,
) -> tuple[int, int]:
    """The rows one scan block reads, and what reading it holds.

    A chunked store decodes whole blocks, so a scan stepping finer than the store's grain decodes
    the same block again at every step it takes inside it. Where the budget can hold a whole stored
    block the grain is RAISED to it, which reads each block once; where it cannot, to the largest
    fraction of it that fits, which decodes it the fewest times. Where none does, the grain stays
    and what the store decodes is CHARGED, so an impossible scan is refused by the plan instead of
    by the kernel. ``companions`` are the entries read at the same steps (a mask), each as its grain
    and its element size: each holds its own blocks and decodes on its own grain, so each is charged.
    A block raised to the grain stays a whole number of ``piece`` (their common multiple), so the fold sees the same
    pieces; where that multiple is taller than the grain and than the block the scan reads anyway, the block keeps
    its own height, a whole number of pieces too, and the grain is decoded again where a block straddles it.
    A block read with ``halo`` rows more on both sides holds them too, on a ``plane`` its caller pads. The fold holds
    ``fold_bytes`` an element of the block it takes, over the blocks in flight.
    """
    grain = max(1, int(granularity[0])) if granularity else 0
    block = math.lcm(grain, piece) if grain else 0
    if block > max(grain, rows):
        block = 0
    sources = [(granularity, element_bytes), *companions]

    def decoded(step: int, grain: Sequence[int] | None) -> int:
        """Rows a store of ``grain`` materializes to serve one step, at the worst place the walk puts it."""
        if not grain:
            return step + 2 * halo
        return max(
            chunk_hull_voxels(
                [slice(max(0, start - halo), min(extent, start + step + halo))], [max(1, int(grain[0]))], [extent]
            )
            for start in range(0, extent, step)
        )

    def held_for(step: int) -> int:
        """Blocks in flight, plus what the read in flight decodes above the step it serves."""
        read = step + 2 * halo
        return read * plane * fold_bytes + sum(
            int((read * _STATISTICS_BLOCKS_IN_FLIGHT + max(0, decoded(step, grain) - read)) * plane * nbytes)
            for grain, nbytes in sources
        )

    if block:
        whole = range(max(block, rows // block * block), 0, -block)
        parts = (part for part in range(block // 2, rows, -1) if block % part == 0 and part % piece == 0)
        for step in (*whole, *parts):
            if budget is None or held_for(step) <= budget:
                return step, held_for(step)
    held = held_for(rows)
    if budget is not None and held > budget:
        # Over the budget, a lower whole number of pieces may still fit: what it decodes past it shrinks with it.
        for lower in range(rows - piece, 0, -piece):
            if held_for(lower) <= budget:
                return lower, held_for(lower)
    return rows, held


def _block_rows(
    entries: Sequence[tuple[Any, str]],
    name: str,
    shape: list[int],
    halo: int = 0,
    fold_bytes: int = 0,
    element_bytes: int = _STATISTICS_ELEMENT_BYTES,
) -> int:
    """The rows one block of a scan of an entry of ``shape`` reads along its first spatial axis: a whole number of
    update pieces, so the fold sees the same pieces whatever the read grain. Sized and refused by :func:`_scan_rows`
    for ``entries``, the entries read by bounded regions; on the budget alone without them, probing a store read
    whole for its element size decoding it once more. ``halo`` rows on both sides of a block, and around its plane,
    are read and held with it, and ``fold_bytes`` an element of a block by the fold that takes it; a store read whole
    holds ``element_bytes`` an element. An entry shorter than a piece is one block, one piece."""
    if len(shape) < 2:
        return 1
    piece = piece_rows(shape)
    if entries:
        return _scan_rows(entries, name, shape, piece, halo, fold_bytes)
    padded = _padded(shape, halo)
    # A fold's scan holds the volume read whole beside its blocks, and is refused as a scan by regions is where the
    # shortest block does not fit beside it; ordinary scans keep their rule. With no halo to pad them, its blocks are
    # views of that volume: they hold nothing of their own beside the fold.
    resident = int(np.prod(shape, dtype=np.int64)) * element_bytes if fold_bytes else 0
    blocks = 0 if resident and not halo else element_bytes
    elements = _statistics_block_elements(blocks, fold_bytes, resident)
    rows = max(piece, (_statistics_chunk_length(padded, 1, elements) - 2 * halo) // piece * piece)
    held = (rows + 2 * halo) * _statistics_plane_elements(padded, 1)
    held = held * (_STATISTICS_BLOCKS_IN_FLIGHT * blocks + fold_bytes) + resident
    budget = per_rank_budget_bytes()
    if fold_bytes and budget is not None and held > budget:
        raise DatasetManagerError(
            f"'{name}': the shortest block a whole-volume scan can read holds {format_bytes(held)} with its fold and"
            f" the volume read whole, over the per-rank memory budget ({format_bytes(budget)}).",
            "Raise 'memory_budget'.",
        )
    return rows


def _padded(shape: list[int], halo: int) -> list[int]:
    """``shape`` with ``halo`` pixels more on both sides of every spatial axis but the first, which a block cuts."""
    return [*shape[:2], *(int(extent) + 2 * halo for extent in shape[2:])]


def _scan_rows(
    entries: Sequence[tuple[Any, str]],
    name: str,
    shape: list[int],
    piece: int = 1,
    halo: int = 0,
    fold_bytes: int = 0,
) -> int:
    """The rows one step of a whole-volume scan reads along the first spatial axis, for ``entries``
    read at the same steps (a volume and its mask; ``Dataset``s, duck typed): a whole number of
    ``piece``, sized against the budget this rank published and put on the first entry's grain
    where that fits, ``halo`` rows more read on both sides of a step and its plane padded by it, the fold holding
    ``fold_bytes`` an element of it. A budget the shortest step still exceeds is refused."""
    budget = per_rank_budget_bytes()
    # Only a declared budget pays the probe.
    element_bytes = [
        _STATISTICS_ELEMENT_BYTES if budget is None else dataset._scanned_element_bytes(group, name, shape)
        for dataset, group in entries
    ]
    padded = _padded(shape, halo)
    rows = _statistics_chunk_length(padded, 1, _statistics_block_elements(sum(element_bytes), fold_bytes)) - 2 * halo
    grains = []
    for dataset, group in entries:
        granularity = dataset.read_granularity(group, name)
        grains.append(granularity[1:2] if granularity else None)
    kept = 0
    if budget is not None and any(grain and grain[0] > 1 for grain in grains):
        # Beside the scan's own, a store of blocks keeps those it decoded, in the budget's share for them.
        kept = int(budget_share("cache") or 0) + (_STORE_READER_BYTES if budget >= MINIMUM_DECLARED_BUDGET_BYTES else 0)
    rows, held = _scan_block_on_the_store_grid(
        max(piece, rows // piece * piece),
        int(shape[1]),
        _statistics_plane_elements(padded, 1),
        grains[0],
        None if budget is None else budget - kept,
        element_bytes[0],
        list(zip(grains[1:], element_bytes[1:], strict=True)),
        piece,
        halo,
        fold_bytes,
    )
    if budget is not None and held + kept > budget:
        raise DatasetManagerError(
            f"'{name}': the shortest block a whole-volume scan of '{entries[0][1]}' can read holds"
            f" {format_bytes(held + kept)}, over the per-rank memory budget ({format_bytes(budget)}).",
            "Raise 'memory_budget'.",
        )
    return rows


def _statistics_block_elements(
    element_bytes: int = _STATISTICS_ELEMENT_BYTES, fold_bytes: int = 0, reserved: int = 0
) -> int:
    """Elements one block of a whole-volume scan may hold: its share of the budget this rank
    published past the ``reserved`` bytes, :data:`_STATISTICS_BLOCKS_IN_FLIGHT` of them being in flight at the peak,
    each ``element_bytes`` an element, and the fold holding ``fold_bytes`` an element of the one it takes. Without a
    declared budget, the grain that keeps a chunked store's decode whole."""
    budget = per_rank_budget_bytes()
    if budget is None:
        return _STATISTICS_CHUNK_ELEMENTS
    held = _STATISTICS_BLOCKS_IN_FLIGHT * element_bytes + fold_bytes
    return max(1, min(_STATISTICS_CHUNK_ELEMENTS, int((budget - reserved) / held)))


def _statistics_plane_elements(shape: Sequence[int], axis: int) -> int:
    """What one step along ``axis`` costs: a chunk spans every other axis whole (channels included)."""
    return int(np.prod([extent for other, extent in enumerate(shape) if other != axis], dtype=np.int64))


def _statistics_chunk_length(shape: Sequence[int], axis: int, budget: int) -> int:
    """How far along ``axis`` a chunk may reach to hold about ``budget`` elements: that budget over
    the per-step cost, floored to one step."""
    return max(1, budget // max(1, _statistics_plane_elements(shape, axis)))


def piece_rows(shape: Sequence[int]) -> int:
    """The rows of one piece of the fold of a volume of ``shape``, channels first (:func:`_update_pieces`)."""
    return min(int(shape[1]), _statistics_chunk_length(shape, 1, _STATISTICS_UPDATE_ELEMENTS))


def _update_pieces(block: np.ndarray) -> Iterator[np.ndarray]:
    """``block`` in pieces of about ``_STATISTICS_UPDATE_ELEMENTS`` along its first spatial axis, one
    running-statistics update or one quantile binning each; a vector is one piece."""
    if block.ndim < 2:
        yield block
        return
    rows = max(1, piece_rows(block.shape))
    for start in range(0, block.shape[1], rows):
        yield block[:, start : start + rows]


def _quantile_positions(count: int, q: float) -> tuple[int, int, float]:
    """The two order statistics ``numpy.quantile(..., method='linear')`` interpolates between, and the
    weight: the same arithmetic as numpy's ``_compute_virtual_index`` (alpha = beta = 1)."""
    virtual = count * q + (1 + q * (1 - 1 - 1)) - 1
    if virtual >= count - 1:
        return count - 1, count - 1, 0.0
    if virtual < 0:
        return 0, 0, 0.0
    previous = int(np.floor(virtual))
    return previous, previous + 1, float(virtual - previous)


def _lerp_like_numpy(a: Any, b: Any, t: float) -> Any:
    """``numpy.lib._function_base_impl._lerp`` on two scalars of the array's dtype and a Python weight."""
    diff = b - a
    result = a + diff * t
    if t >= 0.5:
        result = b - diff * (1 - t)
    return result


def _in_order(values: np.ndarray) -> np.ndarray:
    """Unsigned integers of the values' size, in their order: an integer's own, a float's bits with its sign folded, the
    infinities at the ends."""
    bits = values.view(f"u{values.itemsize}")
    if values.dtype.kind == "u":
        return bits
    top = 8 * values.itemsize - 1
    flips = bits.dtype.type(1 << top)
    if values.dtype.kind == "f":  # every bit of a value below 0
        flips = (values.view(f"i{values.itemsize}") >> top).view(bits.dtype) | flips
    return bits ^ flips


def _of_order(place: int, dtype: np.dtype) -> Any:
    """The value of ``dtype`` whose place :func:`_in_order` gives."""
    sign = 1 << (8 * dtype.itemsize - 1)
    if dtype.kind == "f" and not place & sign:
        place = 2 * sign - 1 - place
    elif dtype.kind != "u":
        place ^= sign
    return np.array([place], dtype=f"u{dtype.itemsize}").view(dtype)[0]


def data_quantiles(
    blocks: Callable[[], Iterator[np.ndarray]], qs: Sequence[float], channels: list[int] | None = None
) -> list[Any]:
    """``numpy.quantile(volume, q)`` (the default ``linear`` method, to the value) for each of ``qs``, of a volume handed
    as passes over its blocks, in any order, without holding it; of the ``channels`` given (every one without).

    Each pass counts the values by the next 16 bits of their place in the order of their type (:func:`_in_order`), so a
    type of 8 or 16 bits takes one pass, one of 32 two, one of 64 four, however many quantiles are asked."""

    def pieces() -> Iterator[np.ndarray]:
        for block in blocks():
            for piece in _update_pieces(block if channels is None else block[channels]):
                yield piece.reshape(-1).astype(piece.dtype.newbyteorder("="), copy=False)

    def tally(places: np.ndarray, counts: np.ndarray) -> None:
        counts += np.bincount(places.astype(np.intp) & 0xFFFF, minlength=1 << 16)

    dtype, shift, counts = np.dtype(np.uint8), 0, {0: np.zeros(1 << 16, dtype=np.int64)}
    for piece in pieces():
        if piece.dtype.kind == "f" and np.isnan(piece).any():
            return [np.nan] * len(qs)  # as numpy.quantile of anything holding a NaN
        dtype, shift = piece.dtype, max(0, 8 * piece.itemsize - 16)
        tally(_in_order(piece) >> shift, counts[0])
    if not counts[0].any():
        raise ValueError("quantile of an empty volume")
    positions = [_quantile_positions(int(counts[0].sum()), float(q)) for q in qs]
    # Of each order statistic, the leading bits found, and its rank among the values that start with them.
    found = {rank: (0, rank) for low, high, _ in positions for rank in (low, high)}
    while True:
        for wanted, (top, rank) in found.items():
            below = np.cumsum(counts[top])
            digit = int(np.searchsorted(below, rank, side="right"))
            found[wanted] = (top << 16 | digit, rank - (int(below[digit - 1]) if digit else 0))
        if not shift:
            break
        shift -= 16
        counts = {top: np.zeros(1 << 16, dtype=np.int64) for top, _ in found.values()}
        for piece in pieces():
            places = _in_order(piece) >> shift
            for top, among in counts.items():
                tally(places[places >> 16 == top], among)
    values = {rank: _of_order(top, dtype) for rank, (top, _) in found.items()}
    if not np.issubdtype(dtype, np.inexact):
        # numpy.quantile promotes an integer input to float64 before it interpolates.
        values = {rank: np.float64(value) for rank, value in values.items()}
    return [
        _lerp_like_numpy(values[low], values[high], weight) if weight else values[low]
        for low, high, weight in positions
    ]


def _fold_extremum(fold: Callable[[float, float], float], current: float, candidate: float) -> float:
    """``fold`` (``min`` or ``max``) of the running scalar and a piece's, a NaN kept as numpy keeps it:
    Python's ``min`` and ``max`` drop a NaN candidate."""
    return candidate if math.isnan(candidate) else fold(current, candidate)


def _update_running_statistics(
    state: dict[str, Any] | None,
    array: np.ndarray,
) -> dict[str, Any]:
    """Update running min/max/mean/std from a NumPy chunk, over the volume AND per channel.

    A chunk arrives as ``(C, ...)``, so the per-channel figures are the Welford recurrence applied
    along axis 0. Every channel holds the same count, so the whole-volume figures are pooled from the
    channels' own (the between-channel spread added to the within), never computed a second time.
    """
    values = np.asarray(array, dtype=np.float64)
    per_channel = values.reshape(values.shape[0], -1) if values.ndim > 1 else values.reshape(1, -1)
    channels = per_channel.shape[0]
    if per_channel.size == 0:
        return state or _empty_statistics_state(channels)

    if state is None:
        state = _empty_statistics_state(channels)

    channel_count = float(per_channel.shape[1])
    channel_mean = per_channel.mean(axis=1)
    centred = per_channel - channel_mean[:, None]
    # numpy's pairwise sum, as the mean takes it: a port can repeat it to the bit, where einsum's
    # accumulation follows the vector width of the build that runs it.
    channel_m2 = np.square(centred, out=centred).sum(axis=1)

    chunk_count = float(per_channel.size)
    chunk_mean = float(channel_mean.mean())
    chunk_m2 = float(channel_m2.sum() + channel_count * np.square(channel_mean - chunk_mean).sum())

    channel_total = state["channel_count"] + channel_count
    if channel_total > 0:
        channel_delta = channel_mean - state["channel_mean"]
        state["channel_mean"] = state["channel_mean"] + channel_delta * channel_count / channel_total
        state["channel_m2"] = (
            state["channel_m2"]
            + channel_m2
            + channel_delta * channel_delta * state["channel_count"] * channel_count / channel_total
        )
        state["channel_count"] = channel_total

    total_count = state["count"] + chunk_count
    delta = chunk_mean - state["mean"]
    if total_count > 0:
        state["mean"] += delta * chunk_count / total_count
        state["m2"] += chunk_m2 + delta * delta * state["count"] * chunk_count / total_count
        state["count"] = total_count
    _fold_extrema(state, per_channel)
    return state


def _update_running_extrema(state: dict[str, Any] | None, array: np.ndarray) -> dict[str, Any]:
    """Update running min/max only, over the volume and per channel, in the array's own dtype: what
    a ``Normalize`` asks for, without the float64 cast and the Welford pass. The state keeps its
    moment fields at zero, and the reader that asked for extrema reads nothing else."""
    values = np.asarray(array)
    per_channel = values.reshape(values.shape[0], -1) if values.ndim > 1 else values.reshape(1, -1)
    channels = per_channel.shape[0]
    if per_channel.size == 0:
        return state or _empty_statistics_state(channels)
    if state is None:
        state = _empty_statistics_state(channels)
    _fold_extrema(state, per_channel)
    state["count"] += float(per_channel.size)
    state["channel_count"] += float(per_channel.shape[1])
    return state


def _fold_extrema(state: dict[str, Any], per_channel: np.ndarray) -> None:
    """Fold a piece's extrema, over the volume and per channel, then per channel with NaN left out, as ``numpy.nanmin``
    takes them (scikit-image's resize clips to these): the extrema themselves where no NaN came."""
    channel_min = per_channel.min(axis=1)
    channel_max = per_channel.max(axis=1)
    state["channel_min"] = np.minimum(state["channel_min"], channel_min)
    state["channel_max"] = np.maximum(state["channel_max"], channel_max)
    state["min"] = _fold_extremum(min, state["min"], float(channel_min.min()))
    state["max"] = _fold_extremum(max, state["max"], float(channel_max.max()))
    holed = np.isnan(channel_min) | np.isnan(channel_max)
    if holed.any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a channel of NaN alone: its range stays unmeasured
            channel_min = np.where(holed, np.nanmin(per_channel, axis=1), channel_min)
            channel_max = np.where(holed, np.nanmax(per_channel, axis=1), channel_max)
    state["channel_nanmin"] = np.fmin(state["channel_nanmin"], channel_min)
    state["channel_nanmax"] = np.fmax(state["channel_nanmax"], channel_max)


def needs_moments(keys: Iterable[str] | None) -> bool:
    """Whether a statistics request (the public keys, ``min``/``max_per_channel``/...) needs the
    mean or the std: ``None`` asks for everything."""
    return keys is None or any(key.startswith(("mean", "std")) for key in keys)


def asks_nonzero(keys: Iterable[str] | None) -> bool:
    """Whether a statistics request is for those over the pixels that are not 0 (:func:`nonzero_statistics`): a stage
    asks for them alone."""
    return keys is not None and any(key.startswith("nonzero") for key in keys)


def _empty_statistics_state(channels: int) -> dict[str, Any]:
    return {
        "count": 0.0,
        "mean": 0.0,
        "m2": 0.0,
        "min": np.inf,
        "max": -np.inf,
        "channel_count": 0.0,
        "channel_mean": np.zeros(channels, dtype=np.float64),
        "channel_m2": np.zeros(channels, dtype=np.float64),
        "channel_min": np.full(channels, np.inf),
        "channel_max": np.full(channels, -np.inf),
        "channel_nanmin": np.full(channels, np.inf),
        "channel_nanmax": np.full(channels, -np.inf),
    }


def read_masked_data_statistics(
    source: Any,
    group: str,
    mask_source: Any,
    mask_group: str,
    name: str,
) -> dict[str, Any]:
    """Min/max/mean/std of one entry over the pixels where the mask entry is not 0, streamed.

    The masked twin of ``Dataset.read_data_statistics``: both volumes are walked slab by slab along
    the first spatial axis, the slab sized and refused as ``Dataset.iter_data_blocks`` sizes and
    refuses its block, with the two entries it reads held together, and only the selected values
    enter the running fold, so neither volume is ever held. A store that cannot serve bounded region
    reads is read whole ONCE and sliced in memory, as ``Dataset.iter_data_blocks`` serves such stores.

    The mask must sit on the volume's own grid (same spatial extent) and the channel counts must
    agree, since selection is ``volume[mask != 0]``. ``source`` and ``mask_source`` are Datasets
    (duck typed: this module is below the Dataset class).
    """
    shape, _ = source.get_infos(group, name)
    mask_shape, _ = mask_source.get_infos(mask_group, name)
    if list(shape) != list(mask_shape):
        raise DatasetManagerError(
            f"'{name}': the mask '{mask_group}' has shape {list(mask_shape)} where '{group}' has {list(shape)}.",
            "A masked statistic reads the two volumes pixel by pixel: store the mask on the"
            " volume's own grid (same extent, same channels).",
        )

    return masked_statistics(_walk_slabs([(source, group), (mask_source, mask_group)], name, shape))


def data_statistics(
    blocks: Iterable[np.ndarray], channels: list[int] | None = None, keys: Iterable[str] | None = None
) -> dict[str, Any]:
    """Min/max/mean/std of a volume handed as blocks of rows along its first spatial axis, over the volume
    and per channel (``channels`` restricts both to those), folded piece by piece in float64, the pieces cut
    from every channel before the channels are selected. Blocks of a whole number of pieces fold to the same
    bits whatever their height, so a volume in hand folds to what a scan of its store reads. ``keys`` as
    :meth:`Dataset.read_data_statistics` takes them."""
    if asks_nonzero(keys):
        return nonzero_statistics(block if channels is None else block[channels] for block in blocks)
    update = _update_running_statistics if needs_moments(keys) else _update_running_extrema
    state = None
    for block in blocks:
        # Pieces of every channel, then the channels asked for: the pieces are the block's whatever is selected.
        for piece in _update_pieces(block):
            state = update(state, piece if channels is None else piece[channels])
    return _finalize_running_statistics(state)


def nonzero_statistics(blocks: Iterable[np.ndarray]) -> dict[str, list[float]]:
    """Each channel's mean and population standard deviation over its pixels that are not 0, of a volume
    handed as :func:`data_statistics` takes it, folded piece by piece. A channel with no such pixel reads
    0 and 1, and a deviation of 0 reads 1, as ``Standardize(nonzero=True)`` applies them."""
    states: list[dict[str, Any] | None] = []
    for block in blocks:
        for piece in _update_pieces(block):
            states = states or [None] * len(piece)
            for index, channel in enumerate(piece):
                selected = channel[channel != 0]
                if selected.size:
                    states[index] = _update_running_statistics(states[index], selected.reshape(1, -1))
    means = [state["mean"] if state else 0.0 for state in states]
    stds = [math.sqrt(state["m2"] / state["count"]) if state else 1.0 for state in states]
    return {"nonzero_mean_per_channel": means, "nonzero_std_per_channel": [std or 1.0 for std in stds]}


def masked_statistics(blocks: Iterable[Sequence[np.ndarray]]) -> dict[str, Any]:
    """Min/max/mean/std over the pixels whose mask is not 0, of a volume and its mask handed as
    :func:`data_statistics` takes a volume, each step a ``(volume, mask)`` pair of blocks on one grid."""
    state: dict[str, Any] | None = None
    for volume, mask in blocks:
        for volume_piece, mask_piece in zip(_update_pieces(volume), _update_pieces(mask), strict=True):
            selected = volume_piece[mask_piece != 0]
            if selected.size:
                state = _update_running_statistics(state, selected.reshape(1, -1))
    return _finalize_running_statistics(state)


def _walk_slabs(entries: Sequence[tuple[Any, str]], name: str, shape: list[int]) -> Iterator[list[np.ndarray]]:
    """The entries (``(dataset, group)``, duck typed) read at the same steps along the first spatial axis,
    one slab of each per step, the step sized and refused as ``Dataset.iter_data_blocks`` sizes and
    refuses its block, with the entries held together. A store that cannot serve bounded region reads
    is read whole ONCE and sliced in memory, as ``Dataset.iter_data_blocks`` serves such stores."""
    by_region = [
        (dataset, group) for dataset, group in entries if len(shape) >= 2 and dataset.bounded_region_reads(group, name)
    ]

    def slab_reader(dataset: Any, group: str) -> Callable[[tuple[slice, ...]], np.ndarray]:
        if (dataset, group) in by_region:
            return lambda slices: dataset.read_data_slice(group, name, slices)[0]
        resident = dataset.read_data(group, name)[0]
        return lambda slices: resident[slices]

    readers = [slab_reader(dataset, group) for dataset, group in entries]
    rows = _block_rows(by_region, name, shape)
    extent = int(shape[1]) if len(shape) >= 2 else 1
    for start in range(0, extent, rows):
        slices: tuple[slice, ...] = (
            slice(None),
            slice(start, min(extent, start + rows)),
            *(slice(None) for _ in shape[2:]),
        )
        if len(shape) < 2:
            slices = (slice(None),)
        yield [read(slices) for read in readers]


def _finalize_running_statistics(state: dict[str, Any] | None) -> dict[str, Any]:
    """Convert a running-statistics state into the public stats dictionary.

    The four scalars are the volume's; the four ``*_per_channel`` lists are the same figures per
    channel, which is what a vector-valued quantity needs.
    """
    if state is None or state["count"] == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0} | {
            f"{key}_per_channel": [0.0] for key in ("min", "max", "mean", "std", "nanmin", "nanmax")
        }
    variance = state["m2"] / (state["count"] - 1) if state["count"] > 1 else 0.0
    channel_variance = state["channel_m2"] / max(1.0, state["channel_count"] - 1)
    measured = state["channel_nanmin"] <= state["channel_nanmax"]
    return {
        "min": state["min"],
        "max": state["max"],
        "mean": state["mean"],
        "std": math.sqrt(max(variance, 0.0)),
        "min_per_channel": state["channel_min"].tolist(),
        "max_per_channel": state["channel_max"].tolist(),
        "mean_per_channel": state["channel_mean"].tolist(),
        "std_per_channel": np.sqrt(np.maximum(channel_variance, 0.0)).tolist(),
        # A channel of NaN alone has no range: NaN, as numpy.nanmin gives it.
        "nanmin_per_channel": np.where(measured, state["channel_nanmin"], np.nan).tolist(),
        "nanmax_per_channel": np.where(measured, state["channel_nanmax"], np.nan).tolist(),
    }
