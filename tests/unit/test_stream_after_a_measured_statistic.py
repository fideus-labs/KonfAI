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

"""A statistic the store cannot seed is measured once, and the chain streams from there.

``Standardize`` after a value-changing stage wants the statistics of its OWN input, which the stored
volume no longer describes, so the chain cannot stream and every patch of the case costs a whole
volume. The number it needs is the one a whole-volume pass computes anyway: kept past the pass, it
seeds the regions, and the case pays one materialization instead of one per read.

The whole-volume result is the reference, as everywhere on this path: streaming is an optimisation of
memory, never of meaning.
"""

from typing import cast

import numpy as np
import pytest
import torch
from konfai.data.augmentation import ContrastAroundMean, Flip, Gamma
from konfai.data.augmentation.base import DataAugmentationsList
from konfai.data.patching import DatasetManager, DatasetPatch
from konfai.data.transform import (
    CaseStatistic,
    Clip,
    Mask,
    Normalize,
    Permute,
    Resample,
    Save,
    Standardize,
    Statistics,
    TensorCast,
    Transform,
    TransformInverse,
    stat_seed_valid,
)
from konfai.data.transform.base import LocalityKind, PatchLocality
from konfai.utils.dataset import Attribute, Dataset
from konfai.utils.errors import TransformError
from oracle_support import CASE_NAME, bound, ct_store, geometry, manager


def test_a_measured_statistic_lets_the_chain_stream_and_lands_on_the_same_values(tmp_path):
    ct_store(tmp_path)
    chain = [Clip(min_value=-50.0, max_value=50.0), Standardize()]
    case = manager(Dataset(tmp_path / "src", "omezarr"), chain)

    # Nothing has measured it yet, and the refusal says which stage and why.
    assert not case.can_stream_patch(0, apply_augmentations=False)
    refusal = case.stream_refusal(0, apply_augmentations=False)
    assert "Standardize" in refusal
    assert "the stored volume's statistic is not this stage's input" in refusal

    case.load(chain, [], load_augmentations=False)
    whole = case.data[0]

    # The pass measured it, so the same chain streams now.
    assert case.can_stream_patch(0, apply_augmentations=False)
    assert case.stream_refusal(0, apply_augmentations=False) is None

    target = (slice(0, 4), slice(0, 8), slice(0, 8))
    region = case.read_region(target, 0, False)
    assert region.shape == (1, 4, 8, 8)
    assert torch.equal(region, whole[:, 0:4])


def test_the_statistic_kept_is_the_stage_s_own_input_not_the_stored_volume(tmp_path):
    """The two numbers differ, and taking the wrong one is a silently wrong training.

    ``Clip`` moves the mean of this volume, so a region seeded with the STORED statistic lands
    somewhere else entirely. Pinning the gap keeps the seed honest if the source of it ever moves.
    """
    volume = ct_store(tmp_path)
    chain = [Clip(min_value=-50.0, max_value=50.0), Standardize()]
    case = manager(Dataset(tmp_path / "src", "omezarr"), chain)
    # A pass keeps the measurement a plan waits for.
    assert not case.can_stream_patch(0, apply_augmentations=False)
    case.load(chain, [], load_augmentations=False)

    clipped = np.clip(volume, -50.0, 50.0)
    assert abs(float(clipped.mean()) - float(volume.mean())) > 1.0

    region = case.read_region((slice(0, 4), slice(0, 8), slice(0, 8)), 0, False)
    seeded_with_the_stored_mean = (clipped[:, 0:4] - volume.mean()) / volume.std()
    assert not np.allclose(region.numpy(), seeded_with_the_stored_mean, atol=1e-3)


def test_the_cache_is_sized_on_what_the_chain_lands_on(tmp_path):
    """A resample lands 27 times smaller than it reads, and the cache holds what it lands on.

    Sized on the stored shape, a dataset that fits is refused the cache and pays the streamed route
    instead.
    """
    ct_store(tmp_path)
    case = manager(Dataset(tmp_path / "src", "omezarr"), [Resample(spacing=[2.0, 2.0, 2.0])])
    assert case.base_shape == [1, 8, 8, 8]
    assert case.spatial_shape == [4, 4, 4]
    assert case.landed_channels == 1


def test_the_cache_counts_the_channels_the_chain_lands_on(tmp_path):
    """A one-hot lands three channels where one was stored: the cache holds three."""
    from konfai.data.transform import OneHot, TensorCast

    ct_store(tmp_path)
    case = manager(Dataset(tmp_path / "src", "omezarr"), [TensorCast(dtype="int64"), OneHot(num_classes=3)])
    assert case.landed_channels == 3


def _volume(offset: float) -> np.ndarray:
    return (np.random.default_rng(0).normal(size=(1, 12, 32, 32)) * 40 + offset).astype(np.float32)


def _case(stub, transforms, draws=(), nb: int = 1) -> DatasetManager:
    augmentations = []
    if draws:
        listed = DataAugmentationsList(nb=nb, data_augmentations={})
        listed.data_augmentations = list(draws)
        augmentations = [listed]
    return DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, stub),
        patch=DatasetPatch([4, 16, 16]),
        transforms=bound(transforms),
        data_augmentations_list=augmentations,
    )


def _patches(case: DatasetManager, a: int, augmented: bool) -> list[torch.Tensor]:
    return [case.get_data(index, a, [], True, augmented).clone() for index in range(case.patch.get_size(a))]


def _whole(case: DatasetManager, a: int, augmented: bool) -> list[torch.Tensor]:
    case.load(case.transforms, case.data_augmentations_list, load_augmentations=augmented)
    patches = _patches(case, a, augmented)
    case.unload()
    case.unload_augmentation()
    return patches


def _same(left: list[torch.Tensor], right: list[torch.Tensor]) -> bool:
    return all(torch.equal(one, other) for one, other in zip(left, right, strict=True))


def _close(left: list[torch.Tensor], right: list[torch.Tensor], atol: float = 1e-6) -> bool:
    """Within what the region tests allow a resample: its interpolation rounds with the region it is
    computed over on some platforms (Windows)."""
    return all(
        np.allclose(one.numpy(), other.numpy(), rtol=0.0, atol=atol) for one, other in zip(left, right, strict=True)
    )


def test_a_later_draw_recording_the_same_keys_leaves_each_draw_its_own_statistic(streaming_dataset_stub):
    """A pass records every draw's statistic into one scope, and a second Gamma records the same keys
    over the first's. Once a redraw lets the first Gamma stream, its regions are seeded with what it
    measured, not with what the scope held at the end of the chain."""
    stub = streaming_dataset_stub(_volume(100.0))
    first, contrast, second = Gamma(1.4, 1.4), ContrastAroundMean(0.5, 0.5), Gamma(0.6, 0.6)
    for draw in (first, contrast, second):
        draw.load(1.0)
    case = _case(stub, [Clip(min_value=0.0, max_value=180.0)], [first, contrast, second])
    case.warm_stream_statistics([1])

    contrast.load(0.0)
    second.load(0.0)
    case.reset_augmentation()
    case.warm_stream_statistics([1])

    assert case.stream_refusal(1, True) is None
    assert _same(_patches(case, 1, True), _whole(case, 1, True))


def test_a_later_transform_recording_the_same_keys_leaves_both_routes_on_the_first_pass(streaming_dataset_stub):
    """``Normalize`` records the Min and Max it measured, and a saving ``Clip`` after it records its bounds
    under the same keys. Seeded with the Clip's, the regions and every later whole-volume pass would
    saturate: both keep landing where the first pass did."""
    stub = streaming_dataset_stub(_volume(20.0))
    chain = [
        Clip(min_value=-50.0, max_value=50.0),
        Normalize(),
        Clip(min_value=-0.5, max_value=0.5, save_clip_min=True, save_clip_max=True),
    ]
    case = _case(stub, chain)
    reference = _whole(case, 0, False)
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert case.stream_refusal(0, False) is None
    assert _same(_patches(case, 0, False), reference)
    assert _same(_whole(case, 0, False), reference)


def test_a_stage_no_pass_can_measure_is_not_measured_again(streaming_dataset_stub):
    """A stage that wants Min/Max/Mean/Std and records none of them: no pass gives its seed, and the numbers other
    stages recorded under those names are not its own. It is refused for good, not measured again at every warm-up."""

    class Silent(Statistics):
        def __call__(self, name, tensors, cache_attribute):
            return tensors

    stub = streaming_dataset_stub(_volume(20.0))
    chain = [Clip(min_value=-50.0, max_value=50.0, save_clip_min=True, save_clip_max=True), Standardize(), Silent()]
    case = _case(stub, chain)
    for _ in range(3):
        case.warm_stream_statistics([0], apply_augmentations=False)
    reads = stub.full_reads

    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, False) is not None
    assert stub.full_reads == reads


def test_a_draw_that_did_not_select_the_copy_does_not_hold_back_the_statistic_behind_it(streaming_dataset_stub):
    """A draw that did not select the copy is the identity, so the stage behind it sees the chain's own
    output, the same every epoch: its measurement serves, and the copy streams."""
    stub = streaming_dataset_stub(_volume(100.0))
    contrast, gamma = ContrastAroundMean(0.5, 0.5), Gamma(1.4, 1.4)
    contrast.load(0.0)
    gamma.load(1.0)
    case = _case(stub, [Clip(min_value=0.0, max_value=180.0)], [contrast, gamma])
    case.warm_stream_statistics([1])

    assert case.stream_refusal(1, True) is None
    assert _same(_patches(case, 1, True), _whole(case, 1, True))


class _SeedsItself(Transform):
    """A statistic stage with no key to seed: it reads the stored volume itself, as a masked Clip does."""

    def __call__(self, name, tensor, cache_attribute):
        return tensor

    def transform_shape(self, group_src, name, shape, cache_attribute):
        return shape

    def patch_locality(self, cache_attribute):
        return PatchLocality(LocalityKind.GLOBAL_STAT)


def test_a_stage_seeding_itself_from_the_stored_volume_does_not_stream_behind_a_value_change(streaming_dataset_stub):
    stub = streaming_dataset_stub(_volume(100.0))
    case = _case(stub, [Clip(min_value=0.0, max_value=180.0), _SeedsItself()])
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert case.stream_refusal(0, False) is not None
    assert stub.full_reads == 0


def test_a_pass_runs_under_the_statistics_the_regions_replay(streaming_dataset_stub):
    """``Standardize`` at the head is seeded from the store, and ``Gamma`` behind it is measured by a pass.
    Measured on the stage's own float32 standardization instead of the store's, a gamma below one turns
    the 1e-6 offset at the darkest voxel into 2e-3."""
    volume = (np.random.default_rng(1).normal(size=(1, 12, 32, 32)) * 37.3 + 113.7).astype(np.float32)
    stub = streaming_dataset_stub(volume)
    gamma = Gamma(0.5, 0.5)
    gamma.load(1.0)
    case = _case(stub, [Standardize()], [gamma])
    case.warm_stream_statistics([0, 1])

    assert case.stream_refusal(1, True) is None
    assert _same(_patches(case, 1, True), _whole(case, 1, True))


def test_a_measured_stage_replays_the_statistics_the_pass_measured_it_with(streaming_dataset_stub):
    """Only copy 0 is planned, so the store's statistic for the head ``Standardize`` never reaches the pass:
    the pass measures it too, and the regions replay that number rather than the store's."""
    stub = streaming_dataset_stub(_volume(100.0))
    case = _case(stub, [Standardize(), Resample(spacing=[1.5, 1.5, 1.5]), Normalize()])
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert case.stream_refusal(0, False) is None
    assert _close(_patches(case, 0, False), _whole(case, 0, False))


def test_one_pass_answers_every_copy_waiting_on_a_transform(streaming_dataset_stub):
    stub = streaming_dataset_stub(_volume(20.0))
    gamma = Gamma(1.4, 1.4)
    gamma.load(0.0)
    case = _case(stub, [Clip(min_value=-50.0, max_value=50.0), Standardize()], [gamma], nb=3)
    case.warm_stream_statistics([0, 1, 2, 3])

    assert all(case.stream_refusal(a, True) is None for a in range(4))
    assert stub.full_reads == 1


def test_one_pass_measures_stages_that_wait_on_each_other(streaming_dataset_stub):
    """The walk that finds a stage waiting on a pass goes on and asks for every other one."""
    stub = streaming_dataset_stub(_volume(20.0))
    chain = [Clip(min_value=-50.0, max_value=50.0), Normalize(), Clip(min_value=-0.5, max_value=0.5), Standardize()]
    case = _case(stub, chain)
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert case.stream_refusal(0, False) is None
    assert stub.full_reads == 1
    assert _same(_patches(case, 0, False), _whole(case, 0, False))


def test_a_warm_up_leaves_a_case_in_hand_loaded(streaming_dataset_stub):
    stub = streaming_dataset_stub(_volume(20.0))
    chain = [Clip(min_value=-50.0, max_value=50.0), Standardize()]
    case = _case(stub, chain)
    case.load(chain, [], load_augmentations=False)
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert case.loaded


class _WholeVolume(Transform):
    """Declares no locality, so the plan routes it whole-volume."""

    def __call__(self, name, tensor, cache_attribute):
        return tensor

    def transform_shape(self, group_src, name, shape, cache_attribute):
        return shape


def test_no_pass_runs_for_a_chain_a_later_stage_keeps_whole(streaming_dataset_stub):
    stub = streaming_dataset_stub(_volume(20.0))
    case = _case(stub, [Clip(min_value=-50.0, max_value=50.0), Standardize(), _WholeVolume()])
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert "WHOLE_VOLUME" in case.stream_refusal(0, False)
    assert stub.full_reads == 0


def test_a_pass_that_drops_the_plans_leaves_the_case_its_measured_statistics(streaming_dataset_stub):
    """The inverse and the patch transforms read the case attribute, which a streamed copy fills from its
    first region: after a pass drops the plans, the next region fills it again."""
    stub = streaming_dataset_stub(_volume(20.0))
    gamma = Gamma(1.4, 1.4)
    gamma.load(1.0)
    case = _case(stub, [Clip(min_value=-50.0, max_value=50.0), Standardize()], [gamma])
    case.warm_stream_statistics([0])
    case.get_data(0, 0, [], True, True)
    case.get_data(0, 1, [], True, True)  # copy 1 waits on a pass: served whole, the plans dropped
    case.unload()
    case.unload_augmentation()

    case.get_data(1, 0, [], True, True)
    assert "Mean" in case.cache_attributes[0]
    assert "Std" in case.cache_attributes[0]


def test_a_replan_while_the_case_is_loaded_keeps_its_statistics(streaming_dataset_stub):
    """A copy waiting on a pass loads the case whole, and the loader's next probe replans the copy that
    streams: the attribute its patches and inverse read keeps what the pass recorded."""
    stub = streaming_dataset_stub(_volume(20.0))
    gamma = Gamma(1.4, 1.4)
    gamma.load(1.0)
    case = _case(stub, [Clip(min_value=-50.0, max_value=50.0), Standardize(lazy=True)], [gamma])
    case.warm_stream_statistics([0])
    case.get_data(0, 1, [], True, True)
    assert case.loaded

    case.can_stream_patch(0, True)
    assert "Mean" in case.cache_attributes[0]
    assert "Std" in case.cache_attributes[0]


def test_a_store_seed_reaches_the_regions_that_use_it_and_nothing_else(streaming_dataset_stub):
    """``Statistics`` is seeded from the store and records nothing under those names: the seed is pushed
    before it runs and taken back after, so the ``Standardize`` behind a value change measures its own
    input on the whole route, which a whole load after the plan still is, and the regions replay it."""
    chain = [Statistics(), Clip(min_value=-1.0, max_value=1.0), Standardize()]
    case = _case(streaming_dataset_stub(_volume(20.0)), chain)
    case.warm_stream_statistics([0], apply_augmentations=False)
    fresh = _case(
        streaming_dataset_stub(_volume(20.0)), [Statistics(), Clip(min_value=-1.0, max_value=1.0), Standardize()]
    )
    reference = _whole(fresh, 0, False)

    assert case.stream_refusal(0, False) is None
    assert _same(_patches(case, 0, False), reference)
    assert _same(_whole(case, 0, False), reference)


def test_a_store_seed_does_not_reach_the_patch_transforms(streaming_dataset_stub):
    """A patch transform reads the case attribute: with the store's Mean left there by a seeded
    ``Statistics``, a patch ``Standardize`` would take the case's number over its own patch's."""

    def items(case: DatasetManager) -> list[torch.Tensor]:
        return [
            case.get_data(index, 0, [Standardize()], True, False).clone() for index in range(case.patch.get_size(0))
        ]

    case = _case(streaming_dataset_stub(_volume(20.0)), [Statistics()])
    case.warm_stream_statistics([0], apply_augmentations=False)
    fresh = _case(streaming_dataset_stub(_volume(20.0)), [Statistics()])
    fresh.load(fresh.transforms, [], load_augmentations=False)
    reference = items(fresh)

    assert case.stream_refusal(0, False) is None
    assert _close(items(case), reference)  # a patch's mean, over a view and over a copy of the same values
    case.load(case.transforms, [], load_augmentations=False)
    assert _same(items(case), reference)


def test_a_stage_taking_a_recorded_statistic_streams_without_a_seed(streaming_dataset_stub):
    """``Normalize`` and ``Standardize`` take a statistic already in the scope over measuring their own:
    behind a stage that records it, the streamed route records it there too, so the stage needs no seed.
    The stages' declarations say so, and no pass reads the volume for it: only the statistic a stage has
    to measure on its own input (the first ``Standardize`` behind a ``Clip``) costs one."""
    for passes, chain in (
        (0, [Clip(min_value=-50.0, max_value=50.0, save_clip_min=True, save_clip_max=True), Normalize()]),
        (1, [Clip(min_value=-50.0, max_value=50.0), Standardize(), Clip(min_value=-1.0, max_value=1.0), Standardize()]),
    ):
        stub = streaming_dataset_stub(_volume(20.0))
        case = _case(stub, chain)
        case.warm_stream_statistics([0], apply_augmentations=False)

        assert case.stream_refusal(0, False) is None
        assert stub.full_reads == passes
        assert _same(_patches(case, 0, False), _whole(case, 0, False))


def test_a_save_header_carries_what_the_stage_records_and_not_the_stores_seed(tmp_path):
    """A sweep writes the case state as the Save header. A seeded ``Statistics`` left the store's Mean
    there, and the ``Standardize`` behind the boundary took it over its own input."""
    from konfai.data.transform import Save

    volume = ct_store(tmp_path)
    chain = [Statistics(), Clip(min_value=-50.0, max_value=50.0), Save(str(tmp_path / "cache")), Standardize()]
    reference = torch.from_numpy(volume.copy())
    for stage in chain:
        if not isinstance(stage, Save):
            reference = stage("CASE_000", reference, Attribute())

    case = manager(Dataset(tmp_path / "src", "omezarr"), chain)
    region = case.read_region((slice(0, 8), slice(0, 8), slice(0, 8)), 0, False)
    _shape, header = Dataset(tmp_path / "cache", "mha").get_infos("CT", "CASE_000")
    assert "Mean" not in header and "Std" not in header
    assert "ImageMean" in header
    np.testing.assert_allclose(region.numpy(), reference.numpy(), atol=1e-6)


def test_a_copy_streamed_after_a_whole_load_records_its_geometry_once(streaming_dataset_stub):
    """A whole-volume load records the resample's grid on the case attribute, and the first streamed region
    after it records it again: counted twice, the inverse would pop back to the resampled grid."""
    chain = [Resample(spacing=[1.5, 1.5, 1.5]), Standardize()]
    case = _case(streaming_dataset_stub(_volume(20.0)), chain)
    case.warm_stream_statistics([0], apply_augmentations=False)
    case.load(case.transforms, [], load_augmentations=False)
    case.can_stream_patch(0, False)
    case.unload()
    case.get_data(0, 0, [], True, False)

    fresh = _case(streaming_dataset_stub(_volume(20.0)), [Resample(spacing=[1.5, 1.5, 1.5]), Standardize()])
    fresh.load(fresh.transforms, [], load_augmentations=False)
    assert case.cache_attributes[0]._count_key("Spacing") == fresh.cache_attributes[0]._count_key("Spacing")


def test_a_stage_recording_its_seed_itself_leaves_it_once(streaming_dataset_stub):
    """A saving ``Clip`` records the bound it read from its seed: the seed and the record would stack the
    same value twice, where the whole-volume route leaves it once."""
    stub = streaming_dataset_stub(_volume(20.0))
    chain = [Clip(min_value=-50.0, max_value="max", save_clip_min=True, save_clip_max=True), Normalize()]
    case = _case(stub, chain)
    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, False) is None
    case.get_data(0, 0, [], True, False)
    fresh = _case(streaming_dataset_stub(_volume(20.0)), chain)
    fresh.load(fresh.transforms, [], load_augmentations=False)

    for key in ("Min", "Max"):
        assert case.cache_attributes[0]._count_key(key) == fresh.cache_attributes[0]._count_key(key)


def test_a_stage_taking_one_key_and_measuring_the_other_streams(streaming_dataset_stub):
    """``Normalize`` behind a ``Clip`` saving its lower bound alone takes the Min it recorded and measures the Max,
    by slabs of what the ``Clip`` leaves: the case is never read whole."""
    stub = streaming_dataset_stub(_volume(20.0))
    chain = [Clip(min_value=-50.0, max_value=50.0, save_clip_min=True), Normalize()]
    case = _case(stub, chain)
    case.warm_stream_statistics([0], apply_augmentations=False)

    assert case.stream_refusal(0, False) is None
    assert stub.full_reads == 0
    assert _same(_patches(case, 0, False), _whole(case, 0, False))


def test_a_stage_measuring_its_own_statistic_is_seeded_over_a_headers(tmp_path):
    """A Save header carries the Mean and Std a ``Standardize`` recorded. ``Statistics`` behind the
    boundary describes the saved tensor, whose mean is nought: seeded from its own store, over the
    header's, it records that on the streamed route as on the whole one."""
    from konfai.data.transform import Save

    ct_store(tmp_path)
    chain = [Standardize(), Save(str(tmp_path / "cache")), Statistics()]
    case = manager(Dataset(tmp_path / "src", "omezarr"), chain)
    assert case.can_stream_patch(0, apply_augmentations=False), case.stream_refusal(0, False)
    case.get_data(0, 0, [], True, False)  # sweeps the Save, streams the patch, records the case's numbers
    assert not case.loaded
    streamed = float(case.cache_attributes[0]["ImageMean"])

    fresh = manager(Dataset(tmp_path / "src", "omezarr"), [Standardize(), Save(str(tmp_path / "cache2")), Statistics()])
    fresh.load(fresh.transforms, [], load_augmentations=False)
    whole = float(fresh.cache_attributes[0]["ImageMean"])
    assert abs(whole) < 1e-5
    assert streamed == pytest.approx(whole, abs=1e-5)


def test_a_free_rotation_or_scale_streams_bit_for_bit(streaming_dataset_stub):
    """A draw that resamples through an affine map samples on the full grid's own indices: a region
    lands where the whole volume does, bit for bit, and so does a label map through the nearest voxel."""
    from konfai.data.augmentation import Rotate, Scale
    from konfai.data.transform import TensorCast

    for dtype, chain in (("float32", []), ("int64", [TensorCast(dtype="int64")])):
        stub = streaming_dataset_stub(_volume(100.0))
        rotate, scale = Rotate(a_min=17.0, a_max=17.0, in_plane=True), Scale(s_std=0.3)
        rotate.load(1.0)
        scale.load(1.0)
        case = _case(stub, [Clip(min_value=-50.0, max_value=250.0), *chain], [rotate, scale])
        case.warm_stream_statistics([1])

        assert case.stream_refusal(1, True) is None, dtype
        assert _same(_patches(case, 1, True), _whole(case, 1, True)), dtype


@pytest.mark.parametrize(
    ("before", "save"),
    [
        ([], False),
        ([Resample(spacing=[2.0, 2.0, 2.0], interpolation="linear")], False),
        ([Resample(spacing=[2.0, 2.0, 2.0], interpolation="linear")], True),
    ],
    ids=["stored", "resampled", "resampled-saved"],
)
def test_a_percentile_bound_streams_on_the_number_the_whole_volume_gives(tmp_path, before, save):
    # On the stored volume, numpy's percentile read by bounded passes seeds the Clip; after a resample, a pass over
    # the whole volume measures it. Either way the regions land where the whole volume does, and a bound reaches the
    # header only when it is saved.
    ct_store(tmp_path)
    clip = Clip(min_value="percentile:0.5", max_value="percentile:99.5", save_clip_min=save, save_clip_max=save)
    chain = [*before, clip, Normalize(min_value=0, max_value=1)]
    case = manager(Dataset(tmp_path / "src", "omezarr"), chain)
    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, apply_augmentations=False) is None
    region = case.read_region(tuple(slice(0, extent) for extent in case.spatial_shape), 0, False)

    case.load(chain, [], load_augmentations=False)
    assert torch.equal(region, case.data[0])
    assert ("Percentile:0.5" in case.cache_attributes[0]) is save
    assert ("Percentile:0.5" in case.landed_attributes(0)) is save


def test_a_store_percentile_is_read_on_the_channels_its_stage_declares(tmp_path):
    # Two stages of one case reading the median of another channel each get their own channel's, as the moments are
    # read: the first answer does not serve the second, and no stage's channels read the volume's.
    dataset = Dataset(tmp_path / "src", "mha")
    dataset.write("CT", CASE_NAME, np.stack([np.zeros((6, 6, 6)), np.full((6, 6, 6), 100.0)]), geometry())
    case = manager(dataset, [])

    def median(channels: list[int] | None) -> float:
        locality = PatchLocality(
            LocalityKind.GLOBAL_STAT, stat_keys=frozenset({"Percentile:50.0"}), stat_channels=channels
        )
        return float(dict(case._store_seed(dataset, "CT", CASE_NAME, locality))["Percentile:50.0"])

    assert [median([0]), median([1]), median(None)] == [0.0, 100.0, 50.0]


def test_a_case_statistic_is_folded_by_slabs_of_the_store_to_the_whole_volume_s_value(tmp_path, monkeypatch):
    # A statistic of the app's own, read with a halo: bounded slabs of the stored volume, each read with its neighbour
    # rows, fold to the value the whole volume gives, and every region is that one float32.
    import konfai.utils.dataset.statistics as statistics

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 8 * 32 * 32)
    monkeypatch.setattr(statistics, "_STATISTICS_CHUNK_ELEMENTS", 8 * 32 * 32)
    volume = np.random.default_rng(0).normal(size=(1, 40, 32, 32)).astype(np.float32)
    dataset = Dataset(tmp_path / "src", "mha")
    dataset.write("CT", CASE_NAME, volume, geometry())
    stage = CaseStatistic("oracle_support:Roughness")
    case = manager(dataset, [stage])
    rows: list[range] = []
    read = Dataset.read_data_slice
    monkeypatch.setattr(Dataset, "read_data", lambda *_: pytest.fail("the statistic must not read the whole volume"))
    monkeypatch.setattr(
        Dataset, "read_data_slice", lambda self, g, n, s: rows.append(range(*s[1].indices(40))) or read(self, g, n, s)
    )

    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, apply_augmentations=False) is None
    region = case.read_region((slice(3, 9), slice(0, 32), slice(0, 32)), 0, False)

    assert len(set(rows)) > 3 and max(map(len, rows)) < 40
    whole = stage(CASE_NAME, torch.from_numpy(volume), Attribute())
    assert whole.dtype == torch.float32 and whole.shape == (1, 40, 32, 32)
    assert torch.equal(region, whole[:, 3:9])


def test_a_case_statistic_of_a_store_read_whole_folds_it_by_slabs(tmp_path, monkeypatch):
    # A store that serves no region alone (GIPL) is read whole once, as every region read of it decodes it whole; the
    # fold still takes that volume by slabs, never all of it at once in float64 with the class's working copies.
    import konfai.utils.dataset.statistics as statistics
    from oracle_support import Roughness

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 8 * 32 * 32)
    monkeypatch.setattr(statistics, "_STATISTICS_CHUNK_ELEMENTS", 8 * 32 * 32)
    volume = np.random.default_rng(0).normal(size=(1, 40, 32, 32)).astype(np.float32)
    dataset = Dataset(tmp_path / "src", "gipl")
    dataset.write("CT", CASE_NAME, volume, geometry())
    assert not dataset.bounded_region_reads("CT", CASE_NAME)
    rows: list[int] = []
    whole: list[tuple] = []
    partial, read = Roughness.partial, Dataset.read_data
    monkeypatch.setattr(Roughness, "partial", lambda self, block: rows.append(block.shape[1]) or partial(self, block))
    monkeypatch.setattr(Dataset, "read_data", lambda self, *entry: whole.append(entry) or read(self, *entry))
    stage = CaseStatistic("oracle_support:Roughness")
    case = manager(dataset, [stage])

    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, apply_augmentations=False) is None
    assert len(whole) == 1  # read whole once: a region read of it would decode it whole for each block
    region = case.read_region((slice(3, 9), slice(0, 32), slice(0, 32)), 0, False)

    assert len(rows) > 3 and max(rows) < 40
    assert torch.equal(region, stage(CASE_NAME, torch.from_numpy(volume), Attribute())[:, 3:9])


@pytest.mark.parametrize(("extension", "grain"), [("mha", None), ("mha", 8), ("gipl", None)])
def test_a_case_statistic_s_scan_holds_its_float64_fold_within_the_budget(tmp_path, monkeypatch, extension, grain):
    # Three float32 blocks in flight fit the budget at 26 rows, and at 24 on the grain of 8, each block starting and
    # stopping on it; the fold holds each block in float64 and the class's partial three float64 copies more, 32 B an
    # element over the 12 the blocks in flight cost, beside the volume a store read whole holds.
    import konfai.utils.dataset.statistics as statistics
    from konfai.utils.budget import set_per_rank_budget
    from oracle_support import Roughness

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 32 * 32)
    if grain:
        monkeypatch.setattr(Dataset, "read_granularity", lambda self, groups, name: (1, grain, 32, 32))
    volume = np.random.default_rng(0).normal(size=(1, 40, 32, 32)).astype(np.float32)
    dataset = Dataset(tmp_path / "src", extension)
    dataset.write("CT", CASE_NAME, volume, geometry())
    sizes: list[int] = []
    partial = Roughness.partial
    monkeypatch.setattr(Roughness, "partial", lambda self, block: sizes.append(block.numel()) or partial(self, block))
    blocks: list[slice] = []  # the rows each block reads along the first spatial axis, its halo of 1 included
    read_slice = Dataset.read_data_slice

    def read(self, groups, name, slices):
        if len(slices) == 4 and slices[2] == slice(None):
            blocks.append(slices[1])
        return read_slice(self, groups, name, slices)

    monkeypatch.setattr(Dataset, "read_data_slice", read)
    stage, budget = CaseStatistic("oracle_support:Roughness"), 1_500_000
    set_per_rank_budget(budget)
    try:
        stage._measure(dataset, "CT", CASE_NAME)
    finally:
        set_per_rank_budget(None)

    resident = volume.nbytes if extension == "gipl" else 0
    assert sizes and max(sizes) * (3 * 4 + 4 * 8) + resident <= budget, f"blocks of {max(sizes)} elements"
    if grain:
        edges = [block.start + 1 for block in blocks if block.start] + [
            block.stop - 1 for block in blocks if block.stop < 40
        ]
        assert edges and all(edge % grain == 0 for edge in edges), blocks


@pytest.mark.parametrize("extension", ["mha", "gipl"])
def test_a_case_statistic_whose_shortest_block_and_fold_exceed_the_budget_is_refused(tmp_path, monkeypatch, extension):
    # One row read with its halo holds 3 x 34 x 34 voxels: 152,592 B with the fold, over 100,000 B, whether the store
    # is read by regions or whole.
    import konfai.utils.dataset.statistics as statistics
    from konfai.utils.budget import set_per_rank_budget
    from konfai.utils.errors import DatasetManagerError

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 32 * 32)
    dataset = Dataset(tmp_path / "src", extension)
    dataset.write("CT", CASE_NAME, np.zeros((1, 40, 32, 32), np.float32), geometry())
    set_per_rank_budget(100_000)
    try:
        with pytest.raises(DatasetManagerError, match="over the per-rank memory budget"):
            CaseStatistic("oracle_support:Roughness")._measure(dataset, "CT", CASE_NAME)
        # The moments of a store read whole keep their rule: one row of 12,288 B over 10,000 B is read, and blocks of
        # 24 rows in 300,000 B, the volume unpriced.
        set_per_rank_budget(10_000)
        if extension == "gipl":
            assert dataset.read_data_statistics("CT", CASE_NAME)["mean"] == 0.0
            set_per_rank_budget(300_000)
            assert statistics._block_rows([], CASE_NAME, [1, 40, 32, 32]) == 24
    finally:
        set_per_rank_budget(None)


@pytest.mark.parametrize(("dtype", "budget"), [(np.float32, 200_000), (np.float64, 500_000)])
def test_a_case_statistic_of_a_store_read_whole_holds_the_volume_within_the_budget(
    tmp_path, monkeypatch, dtype, budget
):
    # Read whole, the store holds the volume (163,840 B in float32) beside the shortest block and its fold (152,592 B):
    # over 200,000 B together, the scan is refused, though the block alone fits. A float64 store holds twice as much,
    # and its blocks in flight too: 327,680 B and 194,208 B, over 500,000 B, which a float32 pricing of its blocks
    # (152,592 B) would fit.
    import konfai.utils.dataset.statistics as statistics
    from konfai.utils.budget import set_per_rank_budget
    from konfai.utils.errors import DatasetManagerError

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 32 * 32)
    dataset = Dataset(tmp_path / "src", "gipl")
    dataset.write("CT", CASE_NAME, np.zeros((1, 40, 32, 32), dtype), geometry())
    set_per_rank_budget(budget)
    try:
        with pytest.raises(DatasetManagerError, match="over the per-rank memory budget"):
            CaseStatistic("oracle_support:Roughness")._measure(dataset, "CT", CASE_NAME)
    finally:
        set_per_rank_budget(None)


def test_a_store_read_whole_over_the_budget_at_a_byte_an_element_is_refused_before_it_is_read(tmp_path, monkeypatch):
    # 40,960 voxels do not fit 30,000 B whatever the element size: refused before the store is decoded whole.
    import konfai.utils.dataset.statistics as statistics
    from konfai.utils.budget import set_per_rank_budget
    from konfai.utils.errors import DatasetManagerError

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 32 * 32)
    dataset = Dataset(tmp_path / "src", "gipl")
    dataset.write("CT", CASE_NAME, np.zeros((1, 40, 32, 32), np.uint8), geometry())
    monkeypatch.setattr(Dataset, "read_data", lambda *args, **kwargs: pytest.fail("the store was decoded whole"))
    set_per_rank_budget(30_000)
    try:
        with pytest.raises(DatasetManagerError, match="over the per-rank memory budget"):
            CaseStatistic("oracle_support:Roughness")._measure(dataset, "CT", CASE_NAME)
    finally:
        set_per_rank_budget(None)


class Total:
    """A ``CaseStatistic`` class reading no voxel past its own: the mean of the volume, with no halo."""

    halo = 0

    def partial(self, block: torch.Tensor) -> torch.Tensor:
        return torch.stack([block.sum(), torch.ones_like(block).sum()])

    def finish(self, total: torch.Tensor) -> torch.Tensor:
        return total[0] / total[1]


def test_a_store_read_whole_is_scanned_by_views_of_the_volume_it_holds(tmp_path, monkeypatch):
    # With no halo, a store read whole hands its blocks as views of the volume (327,680 B in float64): the scan holds it
    # and the fold (32,768 B a row), not three blocks of its own more (24,576 B), and fits 370,000 B.
    import konfai.utils.dataset.statistics as statistics
    from konfai.utils.budget import set_per_rank_budget

    monkeypatch.setattr(statistics, "_STATISTICS_UPDATE_ELEMENTS", 32 * 32)
    volume = np.random.default_rng(0).normal(size=(1, 40, 32, 32))
    dataset = Dataset(tmp_path / "src", "gipl")
    dataset.write("CT", CASE_NAME, volume, geometry())
    set_per_rank_budget(370_000)
    try:
        measured = CaseStatistic("test_stream_after_a_measured_statistic:Total")._measure(dataset, "CT", CASE_NAME)
    finally:
        set_per_rank_budget(None)
    assert float(measured) == pytest.approx(volume.mean())


class AlongX:
    """A ``CaseStatistic`` class that tells the axes apart: the RMS of the difference of each voxel's two neighbours
    along x."""

    halo = 1

    def partial(self, block: torch.Tensor) -> torch.Tensor:
        step = block[:, 1:-1, 1:-1, 2:] - block[:, 1:-1, 1:-1, :-2]
        return torch.stack([(step**2).sum(), torch.ones_like(step).sum()])

    def finish(self, total: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(total[0] / total[1])


def test_a_statistic_of_the_voxels_arrangement_is_measured_behind_a_reorientation(tmp_path):
    # A reorientation keeps the values a moment or a percentile reads, not the arrangement a class may read: behind a
    # Permute the stored volume's y is the stage's x, so the stored volume's number is not the stage's, and the regions
    # take the one the whole route measures.
    volume = np.random.default_rng(0).normal(size=(1, 12, 16, 20)).astype(np.float32).cumsum(axis=3)
    dataset = Dataset(tmp_path / "src", "mha")
    dataset.write("CT", CASE_NAME, volume, geometry())
    chain = [Permute("0|2|1"), CaseStatistic("test_stream_after_a_measured_statistic:AlongX")]
    case = manager(dataset, chain)

    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, apply_augmentations=False) is None
    region = case.read_region(tuple(slice(0, extent) for extent in case.spatial_shape), 0, False)

    case.load(chain, [], load_augmentations=False)
    assert torch.equal(region, case.data[0])
    # The rule itself: what a reorientation keeps, and what a cast that keeps every value keeps.
    turned, cast = (stage.patch_locality(Attribute()) for stage in (Permute("0|2|1"), TensorCast("float32")))
    assert stat_seed_valid([turned], {"Percentile:50"}) and stat_seed_valid([cast], {chain[1].key})
    assert not stat_seed_valid([turned], {chain[1].key})


class _Window(Transform):
    """A stage of an app's own that leaves its bounds to the ``Normalize`` after it, as it declares."""

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        return PatchLocality(LocalityKind.POINTWISE, records=frozenset({"Min", "Max"}))

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        cache_attribute["Min"], cache_attribute["Max"] = -400.0, 400.0
        return tensor.clamp(-400.0, 400.0)


def _scaled(values: np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    low, high = values.min() if low is None else low, values.max() if high is None else high
    return (values - low) * 2 / (high - low) - 1


def _reduced(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / values.std(ddof=1)


@pytest.mark.parametrize("stale", [False, True], ids=["bare", "stale-header"])
@pytest.mark.parametrize(
    ("chain", "patch_chain", "expected"),
    [
        pytest.param([Normalize()], [], _scaled, id="normalize"),
        pytest.param([Standardize()], [], _reduced, id="standardize"),
        pytest.param([Standardize(mean=[10.0], std=[4.0])], [], lambda v: (v - 10) / 4, id="given"),
        pytest.param([Normalize(), Clip(-0.5, 0.5), Normalize()], [], lambda v: _scaled(_scaled(v).clip(-0.5, 0.5))),
        pytest.param([Standardize(), Clip(-1, 1), Standardize()], [], lambda v: _reduced(_reduced(v).clip(-1, 1))),
        pytest.param(
            [Normalize(channels=[0]), Normalize(channels=[1])],
            [],
            lambda v: np.stack([_scaled(v[0]), _scaled(v[1])]),
            id="a-channel-each",
        ),
        pytest.param([Clip(-400, 400, True, True), Normalize()], [], lambda v: _scaled(v, -400, 400), id="saving-clip"),
        pytest.param([_Window(), Normalize()], [], lambda v: _scaled(v, -400, 400), id="a-stage-that-records"),
        pytest.param([Clip(-400, 400, True, True)], [Normalize()], lambda v: _scaled(v, -400, 400), id="clip-patch"),
        pytest.param([Normalize(lazy=True)], [Normalize()], _scaled, id="lazy-patch"),
        pytest.param([Standardize(lazy=True)], [Standardize()], _reduced, id="lazy-standardize-patch"),
        pytest.param(
            [Normalize(lazy=True), Clip(-50, 50), Normalize()],
            [],
            lambda v: _scaled(v.clip(-50, 50), v.min(), v.max()),
            id="lazy-before-a-clip",
        ),
    ],
)
def test_a_statistic_is_the_configurations_the_chains_or_measured_never_the_headers(
    tmp_path, chain, patch_chain, expected, stale
):
    # A file another run wrote carries that run's Min, Max, Mean and Std, and a stage applied its own to its input:
    # neither describes what the stage is handed. Both routes land on the same values, and the inverses undo them.
    volume = np.random.default_rng(3).normal(20.0, 60.0, size=(2, 12, 16, 16)).astype(np.float32)
    header = geometry()
    for key, value in {"Min": -3000.0, "Max": 9000.0, "Mean": [500.0], "Std": [7.0]}.items() if stale else ():
        header[key] = value
    Dataset(tmp_path / "src", "mha").write("CT", CASE_NAME, volume, header)
    case = manager(Dataset(tmp_path / "src", "mha"), chain, patch=DatasetPatch([4, 16, 16]))
    for rank, stage in enumerate(patch_chain):
        stage.preceding = [*chain, *patch_chain[:rank]]

    def patches() -> torch.Tensor:
        return torch.cat(
            [case.get_data(index, 0, patch_chain, True, False) for index in range(case.patch.get_size(0))], 1
        )

    case.warm_stream_statistics([0], apply_augmentations=False)
    assert case.stream_refusal(0, False) is None
    streamed = patches()
    assert not case.loaded
    case.load(chain, [], load_augmentations=False)
    whole = patches()

    np.testing.assert_allclose(whole.numpy(), expected(volume.astype(np.float64)), rtol=0, atol=2e-5)
    assert torch.equal(streamed, whole)
    if not any(isinstance(stage, Clip) and stage.max_value < 400 for stage in chain):  # which nothing undoes
        scope = Attribute(case.cache_attributes[0])
        for stage in reversed([*chain, *patch_chain]):
            if isinstance(stage, TransformInverse):
                whole = stage.inverse(CASE_NAME, whole, scope)
        np.testing.assert_allclose(whole.numpy(), volume, rtol=0, atol=2e-3)


def test_a_patch_statistic_nothing_leaves_is_each_patchs_own_on_both_routes(tmp_path):
    # The case-level stage has applied its range: the patch-level one behind it measures each patch.
    ct_store(tmp_path)
    chain, patch_stage = [Normalize()], Normalize(min_value=0, max_value=1)
    patch_stage.preceding = chain
    case = manager(Dataset(tmp_path / "src", "omezarr"), chain, patch=DatasetPatch([4, 16, 16]))
    streamed = [case.get_data(index, 0, [patch_stage], True, False) for index in range(case.patch.get_size(0))]
    assert not case.loaded
    assert {(float(patch.min()), float(patch.max())) for patch in streamed} == {(0.0, 1.0)}
    case.load(chain, [], load_augmentations=False)
    assert _same(streamed, [case.get_data(index, 0, [patch_stage], True, False) for index in range(len(streamed))])


@pytest.mark.parametrize("streamed_writes", ["1", "0"])
@pytest.mark.parametrize(
    ("stages", "expected", "streams"),
    [
        # A .nii keeps no attribute: nothing holds the Clip's bounds behind such a cache, the source's header least of all.
        pytest.param(
            lambda save: [Clip(-50, 50, True, True), save("a", "nii"), Normalize()],
            lambda v, _mask: _scaled(v.clip(-50, 50), -50, 50),
            False,
            id="a-cache-without-attributes",
        ),
        pytest.param(
            lambda save: [Clip(-50, 50, True, True), save("a", "mha"), Clip(-20, 20), save("b", "mha"), Normalize()],
            lambda v, _mask: _scaled(v.clip(-20, 20), -50, 50),
            True,
            id="two-caches",
        ),
        pytest.param(
            lambda save: [Clip(-50, 50), save("a", "mha"), Standardize(mask="MASK")],
            lambda v, mask: (v.clip(-50, 50) - v.clip(-50, 50)[mask].mean()) / v.clip(-50, 50)[mask].std(ddof=1),
            False,
            id="a-mask",
        ),
    ],
)
def test_behind_a_cache_a_statistic_is_of_the_volume_it_holds(
    tmp_path, monkeypatch, stages, expected, streams, streamed_writes
):
    monkeypatch.setenv("KONFAI_STREAMED_WRITES", streamed_writes)
    volume = np.random.default_rng(3).normal(20.0, 60.0, size=(1, 12, 16, 16)).astype(np.float32)
    mask = np.zeros_like(volume, dtype=np.uint8)
    mask[:, 2:9, 3:12, 4:13] = 1
    header = geometry()
    header["Mean"], header["Std"], header["Min"], header["Max"] = [500.0], [7.0], -3000.0, 9000.0
    source = Dataset(tmp_path / "src", "mha")
    source.write("CT", CASE_NAME, volume, header)
    source.write("MASK", CASE_NAME, mask, geometry())
    for resumed in (False, True):
        chain = stages(lambda name, extension: Save(f"{tmp_path / name}:{extension}"))
        for stage in chain:
            stage.set_datasets([source])
        case = manager(source, chain, patch=DatasetPatch([4, 16, 16]))
        ready = case._stream_ready(0, False)
        assert ready == (streams and (resumed or streamed_writes == "1"))
        if not ready:
            case.load(chain, [], load_augmentations=False)
        read = torch.cat(_patches(case, 0, False), 1).numpy()
        np.testing.assert_allclose(read, expected(volume.astype(np.float64), mask > 0), rtol=0, atol=2e-5)


def test_behind_a_cache_the_geometry_is_the_caches(tmp_path):
    """A source KonfAI wrote stacks its geometries (Origin_0, Origin_1); a .nii header holds one, which the source's
    last one hid."""
    header = geometry(spacing=(2.0, 2.0, 2.0))
    header["Origin"], header["Spacing"] = np.array([5.0, 6.0, 7.0]), np.array([1.0, 1.0, 1.0])
    source = Dataset(tmp_path / "src", "mha")
    source.write("CT", CASE_NAME, np.random.default_rng(3).normal(size=(1, 12, 16, 16)).astype(np.float32), header)
    left = []
    for _resumed in (False, True):
        case = manager(source, [Resample(spacing=[2.0, 2.0, 2.0]), Save(f"{tmp_path / 'cache'}:nii")])
        case.load(case.transforms, [], load_augmentations=False)
        left.append(np.concatenate([case.cache_attributes[0].get_np_array(key) for key in ("Origin", "Spacing")]))
    np.testing.assert_allclose(left[1], left[0])
    np.testing.assert_allclose(left[1][3:], 2.0)


def test_a_patch_stage_does_not_measure_what_a_cache_without_attributes_lost(tmp_path):
    """Measured on the patch, the statistic Standardize(lazy) left on the whole case would be each patch's own."""
    ct_store(tmp_path)
    chain = [Standardize(lazy=True), Save(f"{tmp_path / 'cache'}:nii")]
    measuring, given = Standardize(), Standardize(mean=[2.0], std=[3.0])
    measuring.preceding = given.preceding = chain
    case = manager(Dataset(tmp_path / "src", "omezarr"), chain, patch=DatasetPatch([4, 8, 8]))
    with pytest.raises(TransformError, match=r"(?s)keeps none.*mha, h5 or omezarr"):
        case.get_data(0, 0, [measuring], True, False)
    assert float(case.get_data(0, 0, [given], True, False).min()) == pytest.approx((-200.0 - 2.0) / 3.0)


@pytest.mark.parametrize(
    "stage",
    [
        Clip(-50, 50),
        Mask(),
        Normalize(),
        Normalize(channels=[0]),
        Standardize(),
        Standardize(nonzero=True, inverse=False),
    ],
)
def test_a_patch_stage_leaves_the_loaded_case_as_it_was(tmp_path, stage):
    """A patch of a loaded case is a view of it: a stage writing there changed what the next patches read."""
    ct_store(tmp_path)
    source = Dataset(tmp_path / "src", "omezarr")
    if isinstance(stage, Mask):
        sitk = pytest.importorskip("SimpleITK")
        stage.path = str(tmp_path / "mask.mha")
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), np.uint8)), stage.path)
    case = manager(source, [], patch=DatasetPatch([8, 8, 8]))
    case.load([], [], load_augmentations=False)
    volume = case.data[0].clone()
    case.get_data(0, 0, [stage], True, False)
    assert torch.equal(case.data[0], volume)


def test_a_second_cache_keeps_what_the_stages_before_the_first_recorded(tmp_path):
    """The header of the second one was the plan's, without what the first stages record as they run: a prediction
    streamed through both could not undo its TensorCast."""
    ct_store(tmp_path)
    a, b = (Save(f"{tmp_path / name}:mha") for name in "ab")
    case = manager(Dataset(tmp_path / "src", "omezarr"), [TensorCast("float64"), a, Clip(-50, 50), b])
    assert case._stream_ready(0, False)
    assert case.cache_attributes[0]["dtype"] == "float32"


@pytest.mark.parametrize(
    ("chain", "expected"),
    [
        pytest.param([Standardize(mask="MASK")], lambda v, of: (v - of.mean()) / of.std(ddof=1), id="standardize"),
        pytest.param(
            [Clip("min", "max", True, True, mask="MASK"), Normalize()],
            lambda v, of: _scaled(v.clip(of.min(), of.max()), of.min(), of.max()),
            id="clip",
        ),
    ],
)
def test_a_statistic_under_a_mask_is_the_masks_on_both_routes(tmp_path, chain, expected):
    volume = np.random.default_rng(3).normal(20.0, 60.0, size=(1, 12, 16, 16)).astype(np.float32)
    mask = np.zeros_like(volume, dtype=np.uint8)
    mask[:, 2:9, 3:12, 4:13] = 1
    header = geometry()
    header["Mean"], header["Std"], header["Min"], header["Max"] = [500.0], [7.0], -3000.0, 9000.0
    source = Dataset(tmp_path / "src", "mha")
    source.write("CT", CASE_NAME, volume, header)
    source.write("MASK", CASE_NAME, mask, geometry())
    for stage in chain:
        stage.set_datasets([source])
    case = manager(source, chain, patch=DatasetPatch([4, 16, 16]))
    streamed = _patches(case, 0, False)
    assert not case.loaded
    case.load(chain, [], load_augmentations=False)
    np.testing.assert_allclose(
        torch.cat(_patches(case, 0, False), 1).numpy(),
        expected(volume, volume[mask > 0].astype(np.float64)),
        rtol=0,
        atol=2e-5,
    )
    assert _same(streamed, _patches(case, 0, False))


def _ct(root, extent: int = 41) -> Dataset:
    """A volume with a background at 0, stored on a grid the chains below resample."""
    volume = np.random.default_rng(5).normal(40.0, 300.0, size=(1, extent, 29, 31)).astype(np.float32)
    volume[:, :, :9] = 0.0
    source = Dataset(root / "src", "mha")
    source.write("CT", CASE_NAME, volume, geometry())
    return source


@pytest.mark.parametrize("copies", [0, 1])
@pytest.mark.parametrize(
    ("stages", "scans"),
    [
        pytest.param([Clip("min", "percentile:97")], 3, id="percentile"),
        pytest.param([Clip("percentile:3", "percentile:97", True, True), Normalize()], 2, id="saved"),
        pytest.param([Standardize()], 1, id="moments"),
        pytest.param([Standardize(nonzero=True, inverse=False), Normalize()], 2, id="nonzero"),
        pytest.param([Statistics()], 1, id="recorded"),
    ],
)
def test_a_statistic_after_a_resample_is_measured_by_regions_where_a_whole_pass_does_not_fit(
    tmp_path, monkeypatch, stages, scans, copies
):
    """The numbers of the whole-volume pass, to the bit, the volume read by regions alone, once for every copy."""
    pytest.importorskip("SimpleITK")
    monkeypatch.setattr("konfai.utils.dataset.statistics._STATISTICS_UPDATE_ELEMENTS", 3 * 24 * 26)  # several pieces
    chain = [TensorCast("float32"), Resample(spacing=[1.3, 1.3, 1.7]), *stages]
    draws = [DataAugmentationsList(nb=1, data_augmentations={})] if copies else []
    for listed in draws:
        listed.data_augmentations = [Flip(f_prob=[1.0, 0.0, 0.0])]
        listed.data_augmentations[0].load(1.0)
    cases = [
        DatasetManager(0, "CT", "CT", CASE_NAME, _ct(tmp_path), DatasetPatch([8, 16, 16]), bound(chain), draws)
        for _ in range(2)
    ]
    drawn = list(range(copies + 1))
    assert cases[0].warm_stream_statistics(drawn, bool(copies)) is True

    passes = []
    received = DatasetManager.received_blocks

    def counted(self, *args, **kwargs):
        regions = received(self, *args, **kwargs)
        return regions and (lambda: passes.append(1) or regions())

    def unread(*_):
        raise AssertionError("the volume was read whole")

    monkeypatch.setattr(DatasetManager, "received_blocks", counted)
    monkeypatch.setattr(Dataset, "read_data", unread)
    assert cases[1].warm_stream_statistics(drawn, bool(copies), fits=False) is False
    assert len(passes) == scans
    for a in drawn:
        whole, regions = (_patches(case, a, bool(copies)) for case in cases)
        assert _same(whole, regions)
        assert dict(cases[0].cache_attributes[a]) == dict(cases[1].cache_attributes[a])


def test_a_moment_is_measured_by_blocks_where_the_budget_holds_no_plane(tmp_path, monkeypatch):
    pytest.importorskip("SimpleITK")
    chain = [TensorCast("float32"), Resample(spacing=[1.3, 1.3, 1.7]), Standardize()]
    whole, regions = (
        DatasetManager(0, "CT", "CT", CASE_NAME, _ct(tmp_path), DatasetPatch([8, 16, 16]), bound(chain), [])
        for _ in range(2)
    )
    assert whole.warm_stream_statistics([0], False) is True
    monkeypatch.setattr("konfai.data.patching.sizer.SegmentSizer.planes_tile", lambda *_: None)
    monkeypatch.setattr(Dataset, "read_data", lambda *_: pytest.fail("the volume was read whole"))
    assert regions.warm_stream_statistics([0], False, fits=False) is False
    torch.testing.assert_close(_patches(regions, 0, False), _patches(whole, 0, False), rtol=1e-5, atol=1e-5)
