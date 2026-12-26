# Copyright (c) 2026 Valentin Boussot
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

"""The sweep's pricing engine, keyed to the segment it prices.

A :class:`SegmentSizer` is constructed per segment from explicit inputs, so the price reads only the
segment's own facts.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import torch

from konfai.data.patching import budget
from konfai.data.patching import sweep as sweep_module
from konfai.data.patching.budget import (
    _START_SHARE,
    _SWEEP_TILE_MARGIN,
    CASE_ELEMENT_BYTES,
    RegionGrowth,
)
from konfai.data.patching.stage import Stage, _ReadStagePlan
from konfai.data.patching.sweep import (
    BlockReads,
    _cubic_tile,
    _pull_block_spans,
    _span_voxels,
    _sweep_resident_regions,
)
from konfai.utils.budget import format_bytes
from konfai.utils.dataset import chunk_hull_voxels as _chunk_hull_voxels
from konfai.utils.errors import DatasetManagerError


def tallest_rows(price: Callable[[int], int], allowance: float, cap: int, block: int) -> int | None:
    """The tallest height up to ``cap`` whose ``price`` holds inside ``allowance``; ``None`` when one row does not.
    Bisected on the price itself, then raised to the largest fraction of the store's ``block`` that holds."""
    if price(cap) <= allowance:  # the usual case
        return cap
    low, high = 1, cap
    while low < high:
        middle = (low + high + 1) // 2
        if price(middle) <= allowance:
            low = middle
        else:
            high = middle - 1
    if low == 1 and price(1) > allowance:  # one row maps every row of the landing: priced only where no other holds
        return None
    # The price is not monotone under a stored block: a height that divides it never straddles two.
    for rows in range(min(block, cap), low, -1):
        if block % rows == 0 and price(rows) <= allowance:
            return rows
    return low


def start_rows(price: Callable[[int], int], budget_bytes: float, cap: int, block: int, full: int) -> int:
    """Where the growth starts: the tallest height that holds inside ``_START_SHARE`` of the budget, else ``full``,
    the tallest the whole of it holds, on a whole number of the store's blocks where one fits."""
    rows = tallest_rows(price, budget_bytes * _START_SHARE, cap, block) or full
    if rows < block <= full:
        # A region under one stored block holds the block's decoded hull all the same and only
        # lands less of it: where a whole block fits the budget, the block is the start.
        rows = block
    return rows - rows % block if rows >= block else rows  # a whole number of blocks reads each stored block once


@dataclass
class SegmentSizer:
    """Prices one sweep segment: what a decomposition reads, what a block holds, what fits.

    ``spatial``/``channels``/``plans``/``stages`` are the segment's own landing, source channels,
    region plans and stage list; ``granularity`` is the segment's OWN store's decode grain (spatial
    axes, ``None`` when a read costs what it asks for, a cache this run has still to write included).
    ``block_reads_memo`` is shared across sizers by the owning manager.
    """

    spatial: list[int]
    channels: int
    plans: tuple[_ReadStagePlan, ...]
    stages: tuple[Stage, ...]
    granularity: tuple[int, ...] | None
    case: str
    group: str
    budget_bytes: float | None
    device: torch.device | None
    #: The most units a region grows to, ``GROWTH_CAP_UNITS`` without one.
    growth_units: int | None = None
    block_reads_memo: dict[tuple, tuple[tuple, BlockReads]] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ chain facts

    def chain_channels(self) -> tuple[int, int, int, float]:
        """What the channel axis costs along the SEGMENT's stages: the channels the source pulls,
        the channels a block lands with, the widest the segment ever holds, and the volumes-worth
        its widest stage allocates, that one counted on the channels that stage is handed.

        Every stage of the segment answers, a copy's draws included.
        """
        source = held = landed = peak = max(1, int(self.channels))
        working = 0.0
        for stage in self.stages:
            working = max(working, float(stage.case_working_multiple(self.case)) * held)
            held = landed = max(1, int(stage.output_channels(held)))
            peak = max(peak, held)
        return source, landed, peak, working

    # ------------------------------------------------------------------ reads

    def _source_extents(self) -> list[int]:
        """The extents the pull spans live in: the first stage's own input, the stored volume, never
        the landing."""
        if self.plans:
            return [int(extent) for extent in self.plans[0].in_shape]
        return [int(extent) for extent in self.spatial]

    def block_reads(self, tile: Sequence[int]) -> BlockReads:
        """What a decomposition of the landing into ``tile`` reads, walked once and kept, keyed by the
        decomposition AND by the plans that map it, whose tuple is held so no identity is reused under
        the key."""
        key = (tuple(self.spatial), tuple(tile), tuple(id(plan) for plan in self.plans), self.granularity)
        held = self.block_reads_memo.get(key)
        if held is not None:
            return held[1]
        extents = self._source_extents() if self.granularity is not None else []
        widest_pull = widest_hull = total = 0
        for span in _pull_block_spans(list(self.spatial), tile, self.plans):
            pull = _span_voxels(span)
            hull = pull if self.granularity is None else _chunk_hull_voxels(span, self.granularity, extents)
            widest_pull, widest_hull, total = max(widest_pull, pull), max(widest_hull, hull), total + hull
        reads = BlockReads(widest_pull, widest_hull, total)
        self.block_reads_memo[key] = (tuple(self.plans), reads)
        return reads

    def slab_reads(self, rows: int) -> BlockReads:
        """What a decomposition into ``rows``-row regions reads."""
        return self.block_reads(self._slab(rows))

    def decomposition_reads(self, tile: Sequence[int]) -> int:
        """What sweeping the landing in ``tile`` reads from the store, all blocks together: the sum of
        the blocks' hulls, the figure :meth:`sweep_block_bytes` prices."""
        return self.block_reads(tile).total

    def sweep_block_bytes(self, tile: list[int], depth: int) -> int:
        """What a sweep decomposed into ``tile`` holds at its peak: the source regions it has pulled
        and the blocks it has landed, both counted by :func:`_sweep_resident_regions`, plus what the
        widest stage of the segment allocates on top of the largest of them. Each term is counted on
        the channels it holds (:meth:`chain_channels`), at ``CASE_ELEMENT_BYTES`` each. Outside
        it, a streamed case holds ``SWEEP_ENGINE_FLOOR_BYTES``.
        """
        pulled, landed = _sweep_resident_regions(depth)
        block = int(np.prod(tile, dtype=np.int64))
        reads = self.block_reads(tile)
        pull = reads.widest_pull or block
        source, landed_channels, _peak, working = self.chain_channels()
        held = pulled * pull * source + landed * block * landed_channels + working * max(pull, block)
        # A chunked store decodes the block-aligned hull covering a window, one read in flight: the
        # hull is resident ONCE, and it does not fall when the region does.
        held += reads.widest_excess * source
        return int(held * CASE_ELEMENT_BYTES)

    # ------------------------------------------------------------------ the search

    def sweep_shape(self, rows: int) -> list[int]:
        """The block ``rows`` rows of the landing become: the slab itself, or the cube of the same
        volume where that pulls less.

        A region pulls the BOUNDING BOX of its own image under the chain's maps. Both are priced
        against the plans' own pull maps, and the cube wins only by ``_SWEEP_TILE_MARGIN``. Without
        plans, the slab.
        """
        slab, cube = self._slab(rows), self._cube(rows)
        if cube == slab or not self.plans:
            return slab
        cheaper = self.decomposition_reads(cube) <= (self.decomposition_reads(slab) * _SWEEP_TILE_MARGIN)
        return cube if cheaper else slab

    @property
    def block_rows(self) -> int:
        """The rows of the store's block along the sweep axis, one where it serves any row alone."""
        return int(self.granularity[0]) if self.granularity is not None else 1

    def unit_rows(self) -> int:
        """What a region grows by: the store's block along the sweep axis, else ``SWEEP_SLAB_ROWS``.
        A region that straddles the grid decodes both blocks it touches."""
        return self.block_rows if self.block_rows > 1 else int(budget.SWEEP_SLAB_ROWS)

    def cap_rows(self) -> int:
        """The tallest region the growth reaches: ``growth_units`` units, the landing at most."""
        units = (self.growth_units or budget.GROWTH_CAP_UNITS) * max(self.unit_rows(), int(budget.SWEEP_SLAB_ROWS))
        return max(1, min(int(self.spatial[0]), units))

    def _slab(self, rows: int) -> list[int]:
        return [min(int(rows), int(self.spatial[0])), *(int(extent) for extent in self.spatial[1:])]

    def _cube(self, rows: int) -> list[int]:
        from konfai.utils.ome_zarr import CHUNK_SPATIAL_TILE

        voxels = int(rows) * int(np.prod(self.spatial[1:], dtype=np.int64))
        return _cubic_tile(self.spatial, voxels, CHUNK_SPATIAL_TILE)

    def _tallest(self, allowance: float, depth: int, shape: Callable[[int], list[int]]) -> int | None:
        """:func:`tallest_rows` of the priced block in ``shape``."""
        return tallest_rows(
            lambda rows: self.sweep_block_bytes(shape(rows), depth), allowance, self.cap_rows(), self.block_rows
        )

    def start(self, depth: int | None = None) -> tuple[list[int], RegionGrowth]:
        """The block the first region covers and how the regions grow from it (:class:`RegionGrowth`).

        The shape is decided at the height the whole budget buys (:meth:`sweep_shape`). A slab starts
        at the tallest height whose price holds inside ``_START_SHARE`` of the budget, snapped down to
        a whole number of the store's blocks when one fits, and grows from there; a cube starts where
        the budget's own price puts it. Without a budget the unit stands. The priced block
        (:meth:`sweep_block_bytes`) is what is held to the budget, never the landed rows alone.

        A budget one row does not fit is a refusal naming both figures, with the read-ahead given up
        first.
        """
        depth = sweep_module._sweep_pipeline_depth() if depth is None else depth
        budget_bytes = self.budget_bytes
        cap = self.cap_rows()
        if not budget_bytes or budget_bytes <= 0:
            rows = min(self.unit_rows(), cap)
            return self.sweep_shape(rows), RegionGrowth(rows, cap, None)
        full = self._tallest(budget_bytes, depth, self.sweep_shape)
        if full is None:
            held = self.sweep_block_bytes(self.sweep_shape(1), depth)
            serial = self.sweep_block_bytes(self.sweep_shape(1), 0) if depth > 0 else None
            if serial is not None and serial <= budget_bytes:
                return self.sweep_shape(1), RegionGrowth(1, cap, budget_bytes)
            raise DatasetManagerError(
                f"'{self.case}': no region of '{self.group}' fits the per-rank memory budget"
                f" ({format_bytes(budget_bytes)}): the smallest one this chain can sweep holds"
                f" {format_bytes(held)}"
                + (f", and {format_bytes(serial)} with the read-ahead given up" if serial is not None else "")
                + ".",
                "Raise 'memory_budget'.",
            )
        if self.sweep_shape(full) != self._slab(full):
            return self._cube(full), RegionGrowth(full, cap, budget_bytes)
        rows = start_rows(
            lambda rows: self.sweep_block_bytes(self._slab(rows), depth), budget_bytes, cap, self.block_rows, full
        )
        return self._slab(rows), RegionGrowth(rows, cap, budget_bytes)

    def planes_tile(self, piece: int) -> list[int] | None:
        """The slab of whole planes, a whole number of ``piece`` rows high, for a fold that takes them in order: the
        tallest a sweep's first share of the budget holds, else the whole of it; ``None`` where it holds no piece."""
        for share in (_START_SHARE, 1.0):
            rows = tallest_rows(
                lambda rows: self.sweep_block_bytes(self._slab(rows), 0),
                cast(float, self.budget_bytes) * share,
                max(piece, self.cap_rows()),
                self.block_rows,
            )
            if rows is not None and rows >= piece:
                return self._slab(rows - rows % piece)
        return None

    def growth(self, depth: int | None = None) -> RegionGrowth:
        return self.start(depth)[1]

    def sweep_depth(self, tile: list[int]) -> int:
        """How many blocks the sweep keeps in flight beside the one it transforms: the rank's
        pipeline depth while the priced block still holds inside the budget with it, none
        otherwise."""
        depth = sweep_module._sweep_pipeline_depth()
        budget_bytes = self.budget_bytes
        if not depth or not budget_bytes or budget_bytes <= 0:
            return depth
        return depth if self.sweep_block_bytes(tile, depth) <= budget_bytes else 0

    def sweep_tile(self, depth: int | None = None) -> list[int]:
        """The block the first region covers (:meth:`start`): the chunk the output is cut in."""
        return self.start(depth)[0]
