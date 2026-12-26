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

"""A sweep region is a BLOCK, and its shape decides how much of the source it pulls.

A region pulls the bounding box of its own image under the chain's maps, so the sweep prices two
decompositions of the same resident bytes, the slab and the cube, and takes the cheaper. Pinned
here: the pricing, the cover, the store chunking a block write asks for, and the claim the
decomposition may not change, that the values are the undecomposed pass's.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from konfai.data.materialize import CaseMaterializer, Verdict
from konfai.data.patching import DatasetManager, DatasetPatch
from konfai.data.patching import budget as budget_module
from konfai.data.patching.budget import CASE_ELEMENT_BYTES
from konfai.data.patching.sizer import SegmentSizer, tallest_rows
from konfai.data.patching.sweep import (
    _cubic_tile,
    _sweep_pipeline_depth,
    _sweep_resident_regions,
    _sweep_targets,
)
from konfai.data.transform import OneHot, Resample, Save
from konfai.utils.dataset import Attribute, Dataset
from konfai.utils.dataset import chunk_hull_voxels as _chunk_hull_voxels
from konfai.utils.dataset.ome_zarr_file import _store_chunks
from konfai.utils.errors import DatasetManagerError
from oracle_support import chain_sizer, geometry, manager

pytest.importorskip("SimpleITK")

SPACING = (1.0, 1.0, 1.0)  # (x, y, z) SimpleITK order


def _attributes(direction: np.ndarray | None = None) -> Attribute:
    return geometry(spacing=SPACING, direction=direction)


#: The landing, and the height rule these tests pin, chosen so the two decompositions are far apart:
#: the slab reads 2.40x the source where the cube reads 0.91x (``BlockReads.total``).
LANDING = (48, 128, 128)
ROWS = 12


def _rotation(degrees: float) -> np.ndarray:
    """A rotation mixing x and z: the shear a slab pays for, its z pull growing with the x extent.
    A rotation about z alone shears nothing along the axis a slab advances on."""
    angle = np.deg2rad(degrees)
    return np.asarray([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])


def _sheared_fixture(tmp_path: Path) -> tuple[Dataset, np.ndarray]:
    """A case and a reference grid of the same extent, rotated 20 degrees in the x-z plane."""
    rng = np.random.default_rng(0)
    volume = (rng.random((1, *LANDING)) * 100).astype(np.float32)
    source = Dataset(tmp_path / "src", "h5")
    source.write("CT", "CASE_000", volume, _attributes())
    reference = Dataset(tmp_path / "ref", "h5")
    reference.write("GRID", "TARGET", np.zeros((1, *LANDING), np.float32), _attributes(_rotation(20.0)))
    return source, volume


def _sweep_plans(manager: DatasetManager):
    """The plans of the segment a pending ``Save`` sweeps: the ones ``_sweep`` itself prices."""
    stream = manager._resolve_patch_stream_source(0, False)
    assert stream is not None and stream.pending_sweeps
    source, _evolved, refusal = manager._replan_sweep(stream.pending_sweeps[0])
    assert source is not None, refusal
    return source.stage_plans


def _manager(source: Dataset, transforms: list) -> DatasetManager:
    return manager(source, transforms, name="CASE_000", patch=DatasetPatch([4, 5, 4]))


# ---------------------------------------------------------------- the block itself


@pytest.mark.parametrize(
    "spatial,voxels",
    [
        ([513, 1331, 1776], 105 * 1331 * 1776),
        ([300, 300, 300], 64 * 300 * 300),
        ([1, 4096, 4096], 64 * 4096 * 4096),
        ([10, 10, 10], 4 * 10 * 10),
        ([7, 11, 13], 1),
    ],
)
def test_a_cubic_tile_stays_inside_the_landing_and_inside_its_voxel_budget(spatial, voxels) -> None:
    tile = _cubic_tile(spatial, voxels, 128)
    assert all(1 <= extent <= spatial[axis] for axis, extent in enumerate(tile))
    assert int(np.prod(tile, dtype=np.int64)) <= max(voxels, 1) or tile == [1] * len(spatial)


def test_a_cubic_tile_takes_a_short_axis_whole_and_spends_the_rest_on_the_others() -> None:
    """The budget freed by an axis the landing is already thinner than is not thrown away."""
    tile = _cubic_tile([16, 1024, 1024], 16 * 512 * 512, 128)
    assert tile == [16, 512, 512], "a 16-row landing takes 16, and the freed budget squares the rest"


def test_sweep_targets_cover_the_landing_exactly_once() -> None:
    spatial = [7, 9, 5]
    seen = np.zeros(spatial, dtype=np.int32)
    for target in _sweep_targets(spatial, [3, 4, 2]):
        seen[target] += 1
    assert np.array_equal(seen, np.ones(spatial, dtype=np.int32))


def test_sweep_targets_advance_on_the_innermost_axis_first() -> None:
    """The order is the source's: consecutive blocks differ on the axis stored contiguously."""
    targets = list(_sweep_targets([4, 4, 4], [2, 2, 2]))
    assert [t[2].start for t in targets[:2]] == [0, 2]
    assert [t[0].start for t in targets[:2]] == [0, 0]


# ---------------------------------------------------------------- which block the sweep picks


def test_a_chain_with_nothing_to_price_keeps_the_slab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No plans, no pull maps, no reason to change what the height rule already decided."""
    monkeypatch.setattr("konfai.data.patching.budget.SWEEP_SLAB_ROWS", ROWS)
    source, _volume = _sheared_fixture(tmp_path)
    manager = _manager(source, [])
    assert chain_sizer(manager, list(LANDING)).sweep_tile() == [ROWS, *LANDING[1:]]


def test_a_sheared_resample_takes_the_cube_and_reads_less_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("konfai.data.patching.budget.SWEEP_SLAB_ROWS", ROWS)
    source, _volume = _sheared_fixture(tmp_path)
    resample = Resample(reference="TARGET", reference_group="GRID", reference_dataset=f"{tmp_path / 'ref'}:h5")
    manager = _manager(source, [resample, Save(f"{tmp_path / 'out'}:h5")])
    plans = _sweep_plans(manager)

    spatial = list(LANDING)
    slab = [ROWS, *LANDING[1:]]
    sizer = chain_sizer(manager, spatial, 1, plans)
    tile = sizer.sweep_tile()

    assert tile != slab, "a 20-degree x-z shear makes the full-plane slab the expensive decomposition"
    assert sizer.block_reads(tile).total < sizer.block_reads(slab).total


def test_an_axis_aligned_chain_prices_the_two_the_same_and_keeps_the_slab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resample onto an UNROTATED grid pulls a box per axis: the cube buys nothing, so the sweep
    stays on the shape it has always used."""
    monkeypatch.setattr("konfai.data.patching.budget.SWEEP_SLAB_ROWS", ROWS)
    rng = np.random.default_rng(0)
    source = Dataset(tmp_path / "src", "h5")
    source.write("CT", "CASE_000", (rng.random((1, *LANDING)) * 100).astype(np.float32), _attributes())
    reference = Dataset(tmp_path / "ref", "h5")
    reference.write("GRID", "TARGET", np.zeros((1, *LANDING), np.float32), _attributes())
    resample = Resample(reference="TARGET", reference_group="GRID", reference_dataset=f"{tmp_path / 'ref'}:h5")
    manager = _manager(source, [resample, Save(f"{tmp_path / 'out'}:h5")])

    assert chain_sizer(manager, list(LANDING), 1, _sweep_plans(manager)).sweep_tile() == [ROWS, *LANDING[1:]]


# ---------------------------------------------------------------- what the budget buys


def _priced(manager: DatasetManager, plans, rows: int) -> int:
    """What a decomposition of ``rows`` rows holds, priced as the sizing prices it."""
    tile = chain_sizer(manager, list(LANDING), 1, plans).sweep_shape(rows)
    return chain_sizer(manager, list(LANDING), 1, plans).sweep_block_bytes(tile, _sweep_pipeline_depth())


def _block_voxels(manager: DatasetManager, plans) -> int:
    """The landed voxels of the block the sizing picks under the budget the manager carries."""
    return int(np.prod(chain_sizer(manager, list(LANDING), 1, plans).sweep_tile(), dtype=np.int64))


def test_a_chain_that_widens_the_channel_axis_is_priced_on_what_it_lands(tmp_path: Path) -> None:
    """``OneHot`` lands one block per class. The source is still pulled at one channel, so the price
    grows by the classes on the landed term alone, not by a flat multiple of the whole."""
    source, _volume = _sheared_fixture(tmp_path)
    classes = 4
    plain = _manager(source, [Save(f"{tmp_path / 'out'}:h5")])
    widened = _manager(source, [OneHot(classes), Save(f"{tmp_path / 'out'}:h5")])
    tile = chain_sizer(plain, list(LANDING)).sweep_shape(5)
    depth = _sweep_pipeline_depth()

    _pulled, landed = _sweep_resident_regions(depth)
    block = int(np.prod(tile, dtype=np.int64))
    before = chain_sizer(plain, list(LANDING)).sweep_block_bytes(tile, depth)
    after = chain_sizer(widened, list(LANDING)).sweep_block_bytes(tile, depth)

    # Two terms, and only two: the landed blocks widen by the classes, and OneHot's own declared
    # buffers enter a chain that had none (Save declares nothing). The pulled regions do not widen.
    widening = landed * block * (classes - 1) * CASE_ELEMENT_BYTES
    own = OneHot(classes).working_multiple * block * CASE_ELEMENT_BYTES
    assert (after - before) == widening + own
    assert after < before * classes  # the pulled regions did not widen with it


@pytest.mark.parametrize(("allowance", "found"), [(100, 64), (40, 40), (1, 1), (0, None)])
def test_one_row_is_priced_only_where_no_taller_height_holds(allowance: int, found: int | None) -> None:
    asked: list[int] = []
    assert tallest_rows(lambda rows: asked.append(rows) or rows, allowance, 64, 1) == found
    assert asked[0] == 64
    assert (asked == [64]) == (found == 64)
    assert (1 in asked) == (allowance < 2)


def test_the_first_region_is_the_tallest_under_half_of_the_budget(tmp_path: Path) -> None:
    """The budget is a ceiling the regions grow towards, not a target the first one is cut to: the
    first region is the tallest whose price holds inside half of it, and one row more does not."""
    source, _volume = _sheared_fixture(tmp_path)
    manager = _manager(source, [Save(f"{tmp_path / 'out'}:h5")])
    budget = _priced(manager, (), 5) * 2
    manager.set_memory_budget(float(budget))

    rows = chain_sizer(manager, list(LANDING)).sweep_tile()[0]
    assert _priced(manager, (), rows) <= budget / 2 < _priced(manager, (), rows + 1)


def test_the_regions_grow_by_doubling_while_they_hold_under_a_third_of_the_budget() -> None:
    """The rule every route grows by: a region measured under a third of the budget doubles the next,
    one over the budget halves it, never above the cap and never below the first, so every region
    starts on a multiple of the first and the output's chunk grid is never straddled."""
    growth = budget_module.RegionGrowth(rows=8, cap=64, budget_bytes=1000.0)
    assert growth.after(300) == 16 and growth.after(333) == 32 and growth.after(334) == 32, "a third is the line"
    assert growth.after(200) == 64 and growth.after(1) == 64, "the cap"
    assert growth.after(1001) == 32 and growth.after(2000) == 16 and growth.after(5000) == 8, "over halves"
    assert growth.after(9999) == 8, "and never below the first"
    assert growth.after(None) == 8, "an instrument that went quiet leaves the height"
    assert budget_module.RegionGrowth(rows=8, cap=64, budget_bytes=None).after(1) == 8, "no budget, no growth"

    # A pipelined sweep holds depth + 2 regions in flight: that many must have run at a height
    # before a reading says what it costs, so the height doubles only once they have.
    settled = budget_module.RegionGrowth(rows=8, cap=64, budget_bytes=1000.0, settle=3)
    assert [settled.after(100) for _ in range(7)] == [8, 8, 16, 16, 16, 32, 32]
    assert settled.after(2000) == 16 and settled.after(100) == 16, "a halving restarts the count"


def test_an_over_budget_reading_still_shrinks_while_old_regions_are_queued() -> None:
    growth = budget_module.RegionGrowth(rows=8, cap=64, budget_bytes=1000.0)
    assert growth.after(100, rows=8) == 16
    assert growth.after(2000, rows=8) == 8, "a stale height only prevents growth, not a needed shrink"


def test_the_regions_stop_doubling_below_a_cap_off_the_ladder() -> None:
    """Under a cap of 300 from 64 the height stops at 256: 300 is not 64 x 2^n, and halving it would give 150."""
    growth = budget_module.RegionGrowth(rows=64, cap=300, budget_bytes=1000.0)
    assert [growth.after(1) for _ in range(3)] == [128, 256, 256]
    assert growth.after(2000) == 128
    assert budget_module.RegionGrowth(rows=64, cap=256, budget_bytes=1000.0).after(1) == 128, "a dyadic cap"


def test_a_reading_of_an_older_height_never_grows_the_current_one() -> None:
    """Settled at 64 rows, a 32-row region still in flight reads low: it says nothing of what 64 rows cost."""
    growth = budget_module.RegionGrowth(rows=32, cap=512, budget_bytes=300.0, settle=2)
    assert [growth.after(10, rows=32) for _ in range(2)] == [32, 64]
    assert [growth.after(150, rows=64) for _ in range(2)] == [64, 64]
    assert growth.after(10, rows=32) == 64


@pytest.fixture
def two_core_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rank that owns two cores, so the sweep queues a read-ahead: the price, and the text of the
    refusal, depend on the share (``rank_cpu_share``), and the test suite pins one thread per worker."""
    monkeypatch.setenv("OMP_NUM_THREADS", "2")


def test_a_regrid_pays_for_what_it_pulls_and_not_for_what_it_lands(tmp_path: Path, two_core_rank: None) -> None:
    """The bytes a region costs are the source's box under the chain's maps, so the same budget buys
    a resample onto a sheared grid a smaller block than it buys a chain that reads where it lands."""
    source, _volume = _sheared_fixture(tmp_path)
    resample = Resample(reference="TARGET", reference_group="GRID", reference_dataset=f"{tmp_path / 'ref'}:h5")
    regrid = _manager(source, [resample, Save(f"{tmp_path / 'out'}:h5")])
    pointwise = _manager(source, [Save(f"{tmp_path / 'flat'}:h5")])
    plans = _sweep_plans(regrid)
    budget = float(_priced(pointwise, (), 8))
    depth = _sweep_pipeline_depth()

    assert _priced(regrid, plans, 8) > _priced(pointwise, (), 8), "the shear pulls more than it lands"
    sheared, flat = chain_sizer(regrid, list(LANDING), 1, plans), chain_sizer(pointwise, list(LANDING))
    bought = sheared._tallest(budget, depth, sheared.sweep_shape)
    assert bought is not None
    assert np.prod(sheared.sweep_shape(bought)) < np.prod(flat._slab(flat._tallest(budget, depth, flat._slab) or 1))


def test_a_budget_that_only_fits_without_the_queue_gives_the_queue_up(tmp_path: Path, two_core_rank: None) -> None:
    """The read-ahead is bought, not owed. A sweep that cannot afford it stops buying it.

    Three source regions are resident with a queue and one without, so a chain whose stage buffers
    do not dominate holds a quarter to a third less serially. That band is narrow -- 1.31x to 1.34x
    on this fixture -- and inside it the alternative is not a slower run but no run at all.
    """
    source, _volume = _sheared_fixture(tmp_path)
    resample = Resample(reference="TARGET", reference_group="GRID", reference_dataset=f"{tmp_path / 'ref'}:h5")
    manager = _manager(source, [resample, Save(f"{tmp_path / 'out'}:h5")])
    plans = _sweep_plans(manager)
    base = _sweep_pipeline_depth()
    assert base > 0, "a rank with one core queues nothing and has nothing to give up"

    tile = chain_sizer(manager, list(LANDING), 1, plans).sweep_shape(1)
    queued = chain_sizer(manager, list(LANDING), 1, plans).sweep_block_bytes(tile, base)
    serial = chain_sizer(manager, list(LANDING), 1, plans).sweep_block_bytes(tile, 0)
    assert serial < queued, "the queue is part of what one row costs"

    # A budget between the two: the queue is what makes it refuse, and nothing else does.
    manager.set_memory_budget((queued + serial) / 2.0)
    found = chain_sizer(manager, list(LANDING), 1, plans).sweep_tile()
    assert chain_sizer(manager, list(LANDING), 1, plans).sweep_block_bytes(found, 0) <= manager._sweep_budget_bytes

    # And the run walks the depth the sizing solved for, or it holds what it was never priced for.
    assert chain_sizer(manager, list(LANDING), 1, plans).sweep_depth(found) == 0


def test_a_budget_no_region_fits_refuses_with_both_figures(tmp_path: Path, two_core_rank: None) -> None:
    """A budget one row of the landing does not fit is not a one-row sweep: it is a refusal naming
    the budget and what the smallest region holds, so the reader knows what to raise it to."""
    source, _volume = _sheared_fixture(tmp_path)
    manager = _manager(source, [Save(f"{tmp_path / 'out'}:h5")])
    # Under what one row holds WITHOUT the queue, since that is the last thing the sizing tries:
    # half of the queued price is a budget the serial retry now buys, and buying it is the point.
    serial = chain_sizer(manager, list(LANDING)).sweep_block_bytes(
        chain_sizer(manager, list(LANDING)).sweep_shape(1), 0
    )
    manager.set_memory_budget(serial / 2.0)

    with pytest.raises(DatasetManagerError, match=r"no region of 'CT' fits the per-rank memory budget") as raised:
        chain_sizer(manager, list(LANDING)).sweep_tile()
    # Both attempts, so the reader raising the budget knows which figure to clear.
    assert "with the read-ahead given up" in str(raised.value)
    assert manager.stream_refusal(0) is not None, "and the plan routes the case away from streaming"


# ---------------------------------------------------------------- the values are still the values


def test_a_tiled_sweep_lands_the_undecomposed_answer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The claim the decomposition is allowed to change nothing about."""
    monkeypatch.setattr("konfai.data.patching.budget.SWEEP_SLAB_ROWS", ROWS)
    source, volume = _sheared_fixture(tmp_path)
    resample = Resample(reference="TARGET", reference_group="GRID", reference_dataset=f"{tmp_path / 'ref'}:h5")
    reference = resample("CASE_000", torch.from_numpy(volume), _attributes()).numpy()

    manager = _manager(source, [resample, Save(f"{tmp_path / 'out'}:h5")])
    tile = chain_sizer(manager, list(LANDING), 1, _sweep_plans(manager)).sweep_tile()
    assert tile != [ROWS, *LANDING[1:]] and tile[1] < LANDING[1], "the case must actually tile"
    assert CaseMaterializer(manager).materialize() is Verdict.STREAM

    streamed, _ = Dataset(tmp_path / "out", "h5").read_data("CT", "CASE_000")
    np.testing.assert_allclose(streamed, reference, rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------- what a block write asks of the store


def test_a_region_that_already_fits_is_taken_as_it_stands() -> None:
    assert _store_chunks([1, 300, 300, 300], [1, 64, 300, 300], np.float32) == (1, 64, 300, 300)


def test_an_oversized_chunk_is_cut_on_every_axis_at_once() -> None:
    """A chunk long on one axis is the shape measured slowest to write."""
    assert _store_chunks([1, 513, 1331, 1776], [1, 513, 640, 640], np.uint16) == (1, 128, 128, 128)


def test_a_slab_writer_still_gets_the_chunking_it_always_got() -> None:
    assert _store_chunks([1, 513, 1331, 1776], [1, 105, 1331, 1776], np.uint16) == (1, 105, 128, 128)


def test_a_partial_axis_is_only_ever_cut_into_a_divisor_of_the_region() -> None:
    """Anything else splits a region write across chunks: a read-modify-write on every block."""
    chunks = _store_chunks([1, 513, 1331, 1776], [1, 513, 320, 320], np.uint16)
    assert chunks is not None
    assert 320 % chunks[2] == 0 and 320 % chunks[3] == 0


def test_the_channels_are_cut_to_what_the_target_leaves_them() -> None:
    """Taken whole, 118 classes made a chunk of 413 MiB, decoded to read one of them."""
    assert _store_chunks([118, 400, 512, 512], [118, 56, 512, 512], np.float32) == (9, 56, 128, 128)
    assert _store_chunks([48, 400, 512, 512], [12, 400, 512, 512], np.float32) == (4, 128, 128, 128)
    # 127 channels a member: no part of them but one divides them
    assert _store_chunks([381, 56, 128, 128], [127, 56, 128, 128], np.float32) == (1, 56, 128, 128)


def test_an_axis_whose_only_small_divisor_is_a_sliver_is_left_alone() -> None:
    """A chunk one voxel wide costs a reader the store; an oversized one costs it some bytes."""
    chunks = _store_chunks([1, 513, 1331, 1776], [1, 513, 641, 641], np.uint16)
    assert chunks == (1, 128, 641, 641)


def test_the_device_is_not_a_ceiling_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A GPU chain is bounded the way a host chain is: by the budget, which the workflow caps at
    what the card can give this process (``device_capped_budget``), and by what the regions then
    hold on the allocator. The sizing itself reads nothing off the device: a ceiling read at
    sizing time moved with how much the process had already reserved (47 rows under 4.99 GiB in
    one run, 65 under 11.58 GiB in the next, same fold, same idle card).
    """
    monkeypatch.setattr("konfai.data.patching.budget.SWEEP_SLAB_ROWS", ROWS)
    source, _volume = _sheared_fixture(tmp_path)
    resample = Resample(reference="TARGET", reference_group="GRID", reference_dataset=f"{tmp_path / 'ref'}:h5")
    manager = _manager(source, [resample, Save(f"{tmp_path / 'out'}:h5")])
    plans = _sweep_plans(manager)
    on_host = chain_sizer(manager, list(LANDING), 1, plans).sweep_tile()
    monkeypatch.setattr(manager, "_chain_device", torch.device("cuda"), raising=False)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: pytest.fail("the sizing read the device"))

    assert chain_sizer(manager, list(LANDING), 1, plans).sweep_tile() == on_host, "no budget: the unit, on a device too"
    assert np.prod(on_host) <= ROWS * LANDING[1] * LANDING[2]


# ---------------------------------------------------------------- what a chunked store really costs


def _chunked(monkeypatch: pytest.MonkeyPatch, block: tuple[int, ...]) -> None:
    """Answer ``block`` for every read granularity, as a chunked store would."""
    monkeypatch.setattr(Dataset, "read_granularity", lambda self, groups, name: (1, *block))


def test_a_window_on_the_store_grid_pays_itself_and_a_straddling_one_pays_both_blocks() -> None:
    """What a chunked read materialises is the block-aligned hull, not the window: the closed form
    the sizing prices with."""
    grid, extent = [128, 128, 128], [512, 512, 512]
    whole = [slice(0, 128), slice(0, 512), slice(0, 512)]
    assert _chunk_hull_voxels(whole, grid, extent) == 128 * 512 * 512

    aligned = [slice(128, 256), slice(0, 512), slice(0, 512)]
    assert _chunk_hull_voxels(aligned, grid, extent) == 128 * 512 * 512, "one block, read once"

    straddling = [slice(100, 228), slice(0, 512), slice(0, 512)]
    assert _chunk_hull_voxels(straddling, grid, extent) == 256 * 512 * 512, "the same rows, two blocks"

    short = [slice(0, 18), slice(0, 512), slice(0, 512)]
    assert _chunk_hull_voxels(short, grid, extent) == _chunk_hull_voxels(whole, grid, extent), (
        "cutting under one stored block buys nothing back: the read decodes the block either way"
    )


def test_an_unchunked_store_costs_what_it_is_asked_for() -> None:
    span = [slice(3, 21), slice(0, 40)]
    assert _chunk_hull_voxels(span, [1, 1], [64, 40]) == 18 * 40


def test_a_region_under_one_stored_block_is_priced_at_the_block_it_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shorter region does not hold less on a chunked store, so the price may not say it does.
    Without this a budget buys rows that were never free, and the run is killed holding what the
    plan promised it would not."""
    source, _volume = _sheared_fixture(tmp_path)
    manager = _manager(source, [Save(f"{tmp_path / 'out'}:h5")])
    ungranular = _priced(manager, (), 4)

    _chunked(monkeypatch, (16, 128, 128))
    manager._read_granularity = budget_module._UNRESOLVED
    assert _priced(manager, (), 4) > ungranular, "the block it decodes is charged"
    # Halving the rows does not halve the price: both cut inside one stored block, and that block is
    # decoded whole either way.
    assert _priced(manager, (), 4) > _priced(manager, (), 8) / 2


def test_the_sizing_lands_on_the_store_grid_when_a_block_fits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Aligned is free at the peak and cheaper on the way, so a budget that holds one stored block
    buys a decomposition that lands on the grid rather than one that straddles it."""
    source, _volume = _sheared_fixture(tmp_path)
    manager = _manager(source, [Save(f"{tmp_path / 'out'}:h5")])
    _chunked(monkeypatch, (16, 128, 128))
    manager._read_granularity = budget_module._UNRESOLVED
    manager.set_memory_budget(float(_priced(manager, (), 20)) * 2)  # half of it holds 20 rows: one block and a bit

    assert chain_sizer(manager, list(LANDING)).sweep_tile()[0] == 16


@pytest.mark.parametrize(("budget_rows", "start"), [(150, 16), (350, 128)])
def test_a_budget_near_one_stored_block_starts_on_a_fraction_of_it(budget_rows: int, start: int) -> None:
    """A sweep of ``n`` rows inside a 128-row block holds the block and ``n`` rows, and two blocks where it straddles:
    3 rows hold more than 32. The bisection stopped at 2, and the store was read 64 times."""
    row = 64 * 64 * budget_module.CASE_ELEMENT_BYTES
    sizer = SegmentSizer([512, 64, 64], 1, (), (), (128, 64, 64), "CASE", "CT", budget_rows * row)

    tile, _growth = sizer.start(depth=0)

    assert tile == [start, 64, 64]
    assert sizer.block_reads(tile).total == 128 // start * 512 * 64 * 64


def test_a_region_read_is_charged_only_for_what_the_block_grid_adds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``slab_reads`` answers the EXCESS a block-aligned decode materialises above the window it
    was asked for: zero on a store that serves exactly that, and more the shorter the region, since
    a region under one stored block decodes the block anyway and simply wastes more of it."""
    source, _volume = _sheared_fixture(tmp_path)
    manager = _manager(source, [Save(f"{tmp_path / 'out'}:h5")])
    assert manager.region_sizer().slab_reads(6).widest_excess == 0, "a store with no block grid adds nothing"

    _chunked(monkeypatch, (16, 128, 128))
    manager._read_granularity = budget_module._UNRESOLVED
    assert manager.region_sizer().slab_reads(16).widest_excess < manager.region_sizer().slab_reads(4).widest_excess, (
        "a region under one stored block wastes more of the block it decodes, not less"
    )


def test_entry_granularity_is_keyed_by_pyramid_level(tmp_path: Path) -> None:
    """Two handles on one store at different levels must not share a memoized grain.

    OmeZarrFile.read_granularity answers level-specific chunk metadata; a key of
    (filename, group, entry) alone handed level 1 the grain memoized for level 0,
    and the sizing then priced the wrong block.
    """
    from types import SimpleNamespace

    source, _volume = _sheared_fixture(tmp_path)
    holder = _manager(source, [])

    def stub(level: int) -> SimpleNamespace:
        return SimpleNamespace(
            filename=tmp_path / "pyramid",
            file_format="omezarr",
            level=level,
            is_dataset_exist=lambda group, entry: True,
            read_granularity=lambda group, entry, _level=level: (1, 8 * (_level + 1), 8, 8),
        )

    assert holder._entry_granularity(stub(0), "CT", "CASE_000") == (8, 8, 8)
    assert holder._entry_granularity(stub(1), "CT", "CASE_000") == (16, 8, 8)


def test_a_one_row_region_that_does_not_fit_ends_the_recovery(monkeypatch) -> None:
    """A volume's last region can be one row while the height still stands higher: halving the height
    would retry that same row until the height reached one."""
    monkeypatch.setattr("konfai.data.patching.budget.device_signals_oom", lambda device: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    growth = budget_module.RegionGrowth(rows=8, cap=64, budget_bytes=1000.0)

    assert growth.halve_after_device_oom(None, "test", failed_rows=8)
    assert growth.rows == 4
    assert not growth.halve_after_device_oom(None, "test", failed_rows=1)
    assert growth.rows == 4
    # what it holds is read against the budget, which the device could not give: the height that failed stays out
    assert growth.after(1) == 4
