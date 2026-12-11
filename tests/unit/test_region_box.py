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

"""A finalize chain's region pipe on any box of the written image, not only on the slabs a stream emits.

The pipe a streamed case runs (``OutputDataset._plan_pipe``) answers two questions about a box: what the written
image holds there (``_RegionState.box``), which must be what the whole-volume chain writes, and which box of the
written image reads a given region of the pipe's input (``_RegionState.support``), outside which a change of that
region changes nothing. Both are proved here on chains of every region kind, against the whole-volume chain.
"""

import numpy as np
import pytest
import torch
from konfai.data.transform import (
    Canonical,
    Clip,
    Crop,
    Dilate,
    Flip,
    Normalize,
    Padding,
    Permute,
    Resample,
    Softmax,
    Standardize,
    TensorCast,
    Transform,
)
from konfai.predictor import OutputDataset
from konfai.predictor.output import _FinalizeStage, _RegionState
from konfai.utils.dataset import Attribute
from oracle_support import geometry

NAME = "CASE_000"
SHAPE = (2, 9, 7, 6)


def _oblique() -> Attribute:
    turn = np.deg2rad(30.0)
    rotation = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    return geometry(origin=(4.0, -2.0, 1.0), spacing=(0.8, 1.2, 2.0), direction=rotation)


def _labels(rng: np.random.Generator) -> torch.Tensor:
    return torch.from_numpy(rng.integers(0, 5, size=SHAPE).astype(np.uint8))


def _values(rng: np.random.Generator) -> torch.Tensor:
    return torch.from_numpy(rng.standard_normal(SHAPE).astype(np.float32)) * 100


def _sparse(rng: np.random.Generator) -> torch.Tensor:
    return torch.from_numpy((rng.random(SHAPE) > 0.9).astype(np.uint8))


# name: (forward transforms, final transforms, the case's geometry, the volume)
CHAINS = {
    "flip": ([Flip("0")], [], geometry, _values),
    "permute": ([Permute("1|0|2")], [], geometry, _values),
    "padding": ([Padding([0, 0, 1, 1, 2, 1])], [], geometry, _values),
    "crop, edge": ([Crop()], [], geometry, _values),
    "crop, fill": ([Crop(fill=0.0)], [], geometry, _labels),
    "canonical": ([Canonical()], [], geometry, _values),
    "canonical, mirrored": ([Canonical()], [], lambda: geometry(direction=np.diag([-1.0, 1.0, -1.0])), _values),
    "resample nearest": ([Resample([0.5, 0.7, 2.0])], [], geometry, _labels),
    "resample nearest, oblique": ([Resample([0.5, 0.7, 1.0])], [], _oblique, _labels),
    "resample linear": ([Resample([0.5, 0.7, 2.0], interpolation="linear")], [], geometry, _values),
    "resample cubic": ([Resample([0.6, 0.6, 1.5], interpolation="cubic")], [], geometry, _values),
    "normalize": ([Normalize(), Flip("1")], [], geometry, _values),
    "standardize": ([Standardize(), Permute("2|1|0")], [], geometry, _values),
    "cast": ([Flip("2")], [TensorCast("uint8", inverse=False)], geometry, _values),
    "dilate": ([Flip("0")], [Dilate(1)], geometry, _sparse),
    "crop then resample": ([Crop(fill=0.0), Resample([0.5, 0.5, 1.0])], [], geometry, _labels),
    "resample then crop": ([Resample([0.5, 0.5, 1.0]), Crop(fill=0.0)], [], geometry, _labels),
    "canonical, resample, padding": (
        [Canonical(), Resample([0.5, 0.5, -1.0]), Padding([0, 0, 0, 0, 2, 1])],
        [TensorCast("uint8", inverse=False)],
        geometry,
        _labels,
    ),
    "oblique stack": (
        [Resample([0.5, 0.7, 1.0]), Crop(fill=0.0), Flip("1")],
        [TensorCast("uint8", inverse=False)],
        _oblique,
        _labels,
    ),
}

# A Crop's box per chain position: what it drops (positive) and pads (negative) on each side of each axis.
BOXES = [[[2, 1], [0, 2], [1, -1]], [[3, 0], [-2, 1], [0, 2]]]


def _pipe(
    forward: list[Transform], final: list[Transform], attribute: Attribute, volume: torch.Tensor
) -> tuple[torch.Tensor, list[_FinalizeStage], _RegionState | None]:
    """The model output the finalize chain undoes (the forward run on ``volume``), its stages, and its region pipe."""
    crops = iter(BOXES)
    output = volume
    for transform in forward:
        if isinstance(transform, Crop):  # the box ``transform_shape`` would have measured
            attribute["box"] = np.asarray(next(crops))
        output = transform(NAME, output, attribute)
    stages = [*(_FinalizeStage(t, True) for t in reversed(forward)), *(_FinalizeStage(t, False) for t in final)]
    dataset = OutputDataset.__new__(OutputDataset)
    dataset.group_src, dataset.names, dataset._reported_paths = "src", {0: NAME}, set()
    return output, stages, dataset._plan_pipe(0, stages, list(output.shape[1:]), output, attribute)


def _whole(stages: list[_FinalizeStage], output: torch.Tensor, attribute: Attribute) -> torch.Tensor:
    walked = Attribute(attribute)
    for stage in stages:
        output = stage(NAME, output, walked)
    return output


def _random_box(shape: list[int], rng: np.random.Generator) -> tuple[slice, ...]:
    starts = [int(rng.integers(0, n)) for n in shape]
    return tuple(slice(start, int(rng.integers(start + 1, n + 1))) for start, n in zip(starts, shape, strict=True))


def _same(got: torch.Tensor, expected: torch.Tensor) -> None:
    assert got.dtype == expected.dtype
    assert torch.equal(got, expected)


@pytest.mark.parametrize("chain", list(CHAINS))
@pytest.mark.parametrize("seed", range(3))
def test_a_box_holds_what_the_whole_chain_writes_there(chain: str, seed: int) -> None:
    forward, final, header, volume = CHAINS[chain]
    rng = np.random.default_rng(seed)
    attribute = header()
    output, stages, state = _pipe(forward, final, attribute, volume(rng))
    assert state is not None, f"the chain {chain} has no region pipe"
    whole = _whole(stages, output, attribute)
    assert list(whole.shape[1:]) == state.shapes[-1]
    full = tuple(slice(0, n) for n in state.shapes[-1])
    for target in [full, *(_random_box(state.shapes[-1], rng) for _ in range(12))]:
        _same(state.box(output, target), whole[(slice(None), *target)])


@pytest.mark.parametrize("chain", list(CHAINS))
@pytest.mark.parametrize("seed", range(3))
def test_a_change_of_the_pipe_input_stays_inside_its_support(chain: str, seed: int) -> None:
    # The support is found from the stages' declarations alone; a change of the region it is asked about, every voxel
    # of it given another value, may change the written image only in its box, which is then refinalized. The
    # region is what a box of the written image reads, so the change does reach the image.
    forward, final, header, volume = CHAINS[chain]
    rng = np.random.default_rng(seed)
    attribute = header()
    output, stages, state = _pipe(forward, final, attribute, volume(rng))
    assert state is not None
    changed = tuple(state.pull(_random_box(state.shapes[-1], rng)))
    edited = output.clone()
    region = edited[(slice(None), *changed)]
    region.copy_(region + 1.5 if region.is_floating_point() else (region + 1) % 5)
    support = state.support(changed, tile=2, level=0)
    assert support is not None
    covered = torch.zeros(state.shapes[-1], dtype=torch.bool)
    covered[support] = True
    before, after = _whole(stages, output, attribute), _whole(stages, edited, attribute)
    moved = (before != after).flatten(0, -len(state.shapes[-1]) - 1).any(0)
    assert moved.any(), "the change reached nothing: the support is not put to the test"
    assert not (moved & ~covered).any(), "the change reached a voxel outside its support"
    _same(state.box(edited, support), after[(slice(None), *support)])


@pytest.mark.parametrize("chain", [chain for chain in CHAINS if len(CHAINS[chain][0]) + len(CHAINS[chain][1]) > 1])
@pytest.mark.parametrize("seed", range(3))
def test_a_change_between_two_stages_stays_inside_its_support_there(chain: str, seed: int) -> None:
    # The same, the change made between two stages of the pipe (what a window's stage writes, an incremental session's
    # support): the stages before it run whole, those after it see it.
    forward, final, header, volume = CHAINS[chain]
    rng = np.random.default_rng(seed)
    attribute = header()
    output, stages, state = _pipe(forward, final, attribute, volume(rng))
    assert state is not None
    for level in range(1, len(stages)):
        walked = Attribute(attribute)
        middle = output
        for stage in stages[:level]:
            middle = stage(NAME, middle, walked)
        assert list(middle.shape[1:]) == state.shapes[level]
        changed = tuple(state.spans(_random_box(state.shapes[-1], rng))[level])
        edited = middle.clone()
        region = edited[(slice(None), *changed)]
        region.copy_(region + 1.5 if region.is_floating_point() else (region + 1) % 5)
        before, after = _whole(stages[level:], middle, walked), _whole(stages[level:], edited, walked)
        covered = torch.zeros(state.shapes[-1], dtype=torch.bool)
        support = state.support(changed, tile=2, level=level)
        assert support is not None
        covered[support] = True
        moved = (before != after).flatten(0, -len(state.shapes[-1]) - 1).any(0)
        assert moved.any(), f"the change at stage {level} reached nothing: the support is not put to the test"
        assert not (moved & ~covered).any(), f"the change at stage {level} reached a voxel outside its support"


def test_the_plan_walks_the_geometry_a_flip_writes_on_the_whole_case() -> None:
    # A stage after it (a Resample onto a reference grid) reads its source's grid off the walk: the flipped origin is
    # the far side of the whole case, not of the planner's one-voxel probe.
    attribute = geometry()
    output, stages, state = _pipe([], [Flip("0")], attribute, _values(np.random.default_rng(0)))
    assert state is not None
    walked = Attribute(attribute)
    for stage in stages:
        output = stage(NAME, output, walked)
    for key in ("Origin", "Direction"):
        np.testing.assert_allclose(state.attributes[-1].get_np_array(key), walked.get_np_array(key))


def test_the_support_of_a_small_change_is_a_small_box() -> None:
    # On a grid of 64 tiles, a two-voxel change behind a flip reaches the one tile its mirror falls in.
    def pull(target: tuple[slice, ...]) -> list[slice]:
        return Flip("0").stream_region_target(NAME, target, [16, 16, 16], Attribute())

    state = _RegionState([[16, 16, 16]], 1, lambda target: [pull(target), list(target)], lambda window, *_: window)
    changed = (slice(0, 2), slice(5, 7), slice(9, 11))
    assert state.support(changed, tile=4, level=0) == (slice(12, 16), slice(4, 8), slice(8, 12))
    assert state.support((slice(3, 3), slice(0, 16), slice(0, 16)), tile=4, level=0) is None


def test_a_tilted_image_is_pulled_back_as_an_upright_one() -> None:
    # The way back of a resampling stays on the image's own axes: a slab's pull is the same whatever the image's
    # direction, where a hull taken in the world grows with the slab's length, and a support with it.
    def pull(attribute: Attribute) -> list[slice]:
        resample = Resample([0.5, 0.7, 1.0])
        held = resample(NAME, torch.zeros(SHAPE), attribute)
        slab = (slice(0, 9), slice(2, 4), slice(0, 6))
        return resample.stream_region_target(NAME, slab, list(held.shape[1:]), attribute)

    assert pull(_oblique()) == pull(geometry(origin=(4.0, -2.0, 1.0), spacing=(0.8, 1.2, 2.0)))


def test_a_statistic_present_and_not_taken_keeps_the_whole_volume_path() -> None:
    # An earlier Clip recorded its percentile; a Clip after the window measures it again on what it is handed unless
    # the statistics are seeded, so a box would clip on its own percentile: no region pipe then.
    attribute = geometry()
    attribute["Percentile:75.0"] = 0.5
    final = [Clip(min_value="percentile:75", max_value=10.0)]
    assert _pipe([Flip("0")], final, attribute, _values(np.random.default_rng(0)))[2] is None
    attribute["StatisticsSeeded"] = 1.0
    assert _pipe([Flip("0")], final, attribute, _values(np.random.default_rng(0)))[2] is not None


def test_a_chain_that_reads_the_whole_volume_has_no_region_pipe() -> None:
    # Where a stage reads beyond its region, no box is exact: the case keeps the whole-volume path.
    _, _, state = _pipe([Flip("0")], [Softmax(1)], geometry(), _values(np.random.default_rng(0)))
    assert state is None


def test_a_box_leaves_the_pipe_s_input_to_the_next_one() -> None:
    state = _RegionState([[6], [6]], 1, lambda target: [list(target)] * 2, lambda block, target, source: block.add_(1))
    source = torch.zeros(1, 6)
    for target in (slice(0, 4), slice(2, 6)):
        assert torch.equal(state.box(source, (target,)), torch.ones(1, 4))
