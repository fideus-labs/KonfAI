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

"""The write mirror of the read-side patch-streaming dispatcher.

A finalize chain streams to the written image through its region stages (composed in any number,
each pulling through the next) scheduled by :class:`SlabRegionStream` from the stages' own
declarations (``inverse_patch_locality``, ``stream_region_target``), with the read side's promise:
streaming is an optimisation, so every streamed output must equal the whole-volume result voxel for
voxel. These tests prove that per region kind and in composition over random slab partitions, pin
the window to its bound, and pin the planner's classification of chains onto the direct / region /
buffered (chain-split) modes.
"""

from types import SimpleNamespace
from typing import ClassVar, cast

import numpy as np
import pytest
import torch
from konfai.data.data_manager import DatasetIter
from konfai.data.patching import SlabRegionStream
from konfai.data.patching.stage import _halo_radii
from konfai.data.reduction import Mean, Reduction
from konfai.data.transform import (
    Argmax,
    Canonical,
    Clip,
    Crop,
    Dilate,
    Flip,
    LocalityKind,
    Normalize,
    Padding,
    Permute,
    RegionContext,
    Resample,
    Softmax,
    Standardize,
    TensorCast,
    Transform,
    TransformInverse,
)
from konfai.predictor import OutputDataset
from konfai.predictor.output import _FinalizeStage
from konfai.utils.dataset import Attribute
from konfai.utils.errors import PatchError
from oracle_support import geometry

# --------------------------------------------------------------------------------------
# SlabRegionStream: each region kind, streamed over random slab partitions, must equal the
# whole-volume operator, and hold only a bounded window while doing it.
# --------------------------------------------------------------------------------------

C, Z, Y, X = 2, 8, 6, 5


def _run_stream(pull, produce, in_shape, out_shape, volume, partitions):
    """Push ``volume`` slab by slab and reassemble the emitted blocks into one output tensor."""
    stream = SlabRegionStream(pull, produce, in_shape, out_shape)
    out = torch.zeros([volume.shape[0], *out_shape], dtype=volume.dtype)
    written = torch.zeros(out_shape, dtype=torch.bool)
    emitted = []
    start = 0
    for stop in partitions:
        emitted += stream.push(slice(start, stop), volume[:, start:stop].clone())
        start = stop
    emitted += stream.finalize()
    for target, tensor in emitted:
        assert not written[target].any(), "a region was emitted twice"
        written[target] = True
        out[(slice(None), *target)] = tensor
    assert written.all(), "the emitted regions do not tile the output"
    return out


def _partitions(n: int, rng: np.random.Generator) -> list[int]:
    cuts = rng.choice(range(1, n), size=int(rng.integers(0, min(4, n - 1))), replace=False)
    return [*sorted(cuts.tolist()), n]


@pytest.mark.parametrize("seed", range(4))
def test_stream_orientation_mirrored_slab_axis_matches_whole_volume(seed: int) -> None:
    # Flip on the slab axis: input slabs arrive ascending, output regions descend: the scheduler must
    # discover the mirrored direction from the pull map alone and still tile the output exactly.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.standard_normal((C, Z, Y, X)).astype(np.float32))
    flip = Flip("0")
    reference = flip.inverse("case", volume, Attribute())
    got = _run_stream(
        lambda target: flip.stream_region_target("case", target, [Z, Y, X], Attribute()),
        lambda window, target, source: flip.inverse("case", window, Attribute()),
        [Z, Y, X],
        [Z, Y, X],
        volume,
        _partitions(Z, rng),
    )
    assert torch.equal(got, reference)


@pytest.mark.parametrize("seed", range(4))
def test_stream_orientation_permuted_slab_axis_matches_whole_volume(seed: int) -> None:
    # Permute z<->y: the input slab axis feeds output axis 1, so the emitted regions are slabs of a
    # NON-first output axis, written by random access.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.standard_normal((C, Z, Y, X)).astype(np.float32))
    permute = Permute("1|0|2")
    permuted = permute("case", volume, Attribute())
    reference = permute.inverse("case", permuted, Attribute())
    in_shape = [Y, Z, X]
    out_shape = permute.inverse_transform_shape(in_shape, Attribute())
    assert out_shape == [Z, Y, X]
    got = _run_stream(
        lambda target: permute.stream_region_target("case", target, in_shape, Attribute()),
        lambda window, target, source: permute.inverse("case", window, Attribute()),
        in_shape,
        out_shape,
        permuted,
        _partitions(Y, rng),
    )
    assert torch.equal(got, reference)


@pytest.mark.parametrize("seed", range(4))
def test_stream_orientation_canonical_inverse_matches_whole_volume(seed: int) -> None:
    # An identity-direction case: Canonical's forward remap mirrors x and y, so the inverse mirrors
    # them back INSIDE each slab while the slab axis maps identically.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.standard_normal((C, Z, Y, X)).astype(np.float32))
    canonical = Canonical()
    attribute = Attribute()
    attribute["Direction"] = np.eye(3).flatten()
    attribute["Spacing"] = np.ones(3)
    attribute["Origin"] = np.zeros(3)
    canonical_volume = canonical("case", volume, attribute)  # stacks the canonical geometry
    assert canonical.inverse_patch_locality(attribute).kind is LocalityKind.ORIENTATION
    reference = canonical.inverse("case", canonical_volume.clone(), Attribute(attribute))
    got = _run_stream(
        lambda target: canonical.stream_region_target("case", target, [Z, Y, X], Attribute(attribute)),
        lambda window, target, source: canonical.inverse("case", window, Attribute(attribute)),
        [Z, Y, X],
        canonical.inverse_transform_shape([Z, Y, X], attribute),
        canonical_volume,
        _partitions(Z, rng),
    )
    assert torch.equal(got, reference)


def test_forward_orientation_records_case_geometry_from_the_volume_not_the_slab() -> None:
    # A FORWARD orientation in the write pipe records the output origin from the extent it is handed;
    # streamed, that is a slab window, so it must be given the FULL volume extent instead (Canonical
    # documents "the extent is the VOLUME's, never a patch's"). Otherwise the sink origin is
    # derived from the slab height and diverges from the whole-volume path.
    ds = _output_dataset()
    canonical = Canonical()
    stage = _FinalizeStage(transform=canonical, inverted=False)
    in_shape = [Z, Y, X]
    direction = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]]).flatten()  # swap y/z: origin then depends on the z-extent

    def _attr() -> Attribute:
        attribute = Attribute()
        attribute["Direction"] = direction
        attribute["Spacing"] = np.ones(3)
        attribute["Origin"] = np.array([7.0, 5.0, 3.0])
        return attribute

    reference = _attr()
    canonical.write_stream_cache_attribute(reference, in_shape)  # the whole-volume path's geometry

    slab_derived = _attr()
    canonical.write_stream_cache_attribute(slab_derived, [2, Y, X])  # what the slab shape would produce

    got = _attr()
    target = (slice(0, 2), slice(0, Y), slice(0, X))  # a 2-row slab, height != Z
    ds._apply_pipe_stage(
        stage, LocalityKind.ORIENTATION, torch.zeros(C, 2, Y, X), target, list(target), in_shape, in_shape, got, "case"
    )

    assert np.allclose(got.get_np_array("Origin"), reference.get_np_array("Origin"))
    assert not np.allclose(
        reference.get_np_array("Origin"), slab_derived.get_np_array("Origin")
    )  # the test distinguishes
    # The whole stack must match, not just the top Origin: a bug that pushed the slab geometry and then
    # the full-volume one would leave a stale entry lower in the stack for the later inverse pop to hit.
    assert got == reference


@pytest.mark.parametrize("seed", range(4))
def test_stream_crop_padding_inverse_matches_whole_volume(seed: int) -> None:
    # Padding's inverse is a translation that drops the padded border: the pulled window IS the block
    # (the CROP contract), including slabs that lie entirely inside the dropped border.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.standard_normal((C, Z, Y, X)).astype(np.float32))
    padding = Padding([0, 0, 1, 1, 2, 1])
    padded = padding("case", volume, Attribute())
    in_shape = [Z + 3, Y + 2, X]
    out_shape = padding.inverse_transform_shape(in_shape, Attribute())
    reference = padding.inverse("case", padded, Attribute())
    assert list(reference.shape[1:]) == out_shape
    got = _run_stream(
        lambda target: padding.stream_region_target("case", target, in_shape, Attribute()),
        lambda window, target, source: window,
        in_shape,
        out_shape,
        padded,
        _partitions(in_shape[0], rng),
    )
    assert torch.equal(got, reference)


@pytest.mark.parametrize(
    ("seed", "fill", "empty"), [(0, None, False), (1, 0.0, False), (2, 7.0, False), (3, 5.0, True)]
)
def test_stream_a_crop_inverse_pads_the_box_back_as_the_whole_volume_does(seed: int, fill, empty: bool) -> None:
    # Crop's inverse is Padding's forward: a region pulls the rows of the box it covers, and the edge (no
    # fill) or the fill covers the rest; a case with no foreground is the fill everywhere.
    rng = np.random.default_rng(seed)
    box = np.array([[3, 2], [0, 1], [2, 0]])
    in_shape = [Z, Y, X]
    volume = torch.from_numpy(rng.integers(0, 9, size=(C, *in_shape)).astype(np.uint8))
    crop = Crop(fill=fill, empty="fill" if empty else "refuse")
    attribute = Attribute()
    attribute["box"] = box
    if empty:
        attribute["boxempty"] = 1
    assert crop.inverse_patch_locality(attribute).kind is LocalityKind.REGRID
    out_shape = crop.inverse_transform_shape(in_shape, attribute)
    reference = crop.inverse("case", volume.clone(), Attribute(attribute))
    assert list(reference.shape[1:]) == out_shape == [Z + 5, Y + 1, X + 2]
    got = _run_stream(
        lambda target: crop.stream_region_target("case", target, in_shape, Attribute(attribute)),
        lambda window, target, source: crop.stream_region_inverse(
            "case", window, RegionContext(tuple(source), tuple(target), tuple(in_shape)), Attribute(attribute)
        ),
        in_shape,
        out_shape,
        volume,
        _partitions(Z, rng),
    )
    assert torch.equal(got, reference)
    walked = Attribute(attribute)
    crop.inverse_stream_cache_attribute(walked, in_shape)
    assert "box" not in walked and "boxempty" not in walked


@pytest.mark.parametrize("seed", range(4))
def test_stream_rescale_nearest_is_byte_identical_to_the_whole_volume_inverse(seed: int) -> None:
    # The streamed inverse runs the code the whole-volume inverse runs, over a region that happens
    # to be smaller: byte-identical by construction rather than by agreement.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.integers(0, 7, size=(C, Z, Y, X)).astype(np.uint8))
    resample = Resample([1.0, 1.0, 1.0])
    attribute = Attribute()
    attribute["Spacing"] = torch.tensor([1.0, 1.0, 1.0])
    attribute["Size"] = np.asarray([12, 9, 7])  # the size the inverse restores
    attribute["Size"] = np.asarray([Z, Y, X])
    in_shape = [Z, Y, X]
    out_shape = resample.inverse_transform_shape(in_shape, attribute)
    assert out_shape == [12, 9, 7]
    reference = resample.inverse("case", volume.clone(), Attribute(attribute))
    got = _run_stream(
        lambda target: resample.stream_region_target("case", target, in_shape, Attribute(attribute)),
        lambda window, target, source: resample.stream_region_inverse(
            "case",
            window,
            RegionContext(tuple(source), tuple(target), tuple(in_shape)),
            Attribute(attribute),
        ),
        in_shape,
        out_shape,
        volume,
        _partitions(Z, rng),
    )
    assert torch.equal(got, reference)


@pytest.mark.parametrize("seed", range(4))
def test_stream_rescale_linear_matches_the_whole_volume_inverse_to_float_rounding(seed: int) -> None:
    # And a float one too: coordinates are GLOBAL, so a region and the whole volume put the same
    # sample in the same place. There is no tolerance to negotiate here any more.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.standard_normal((C, Z, Y, X)).astype(np.float32)) * 100.0
    resample = Resample([1.0, 1.0, 1.0])
    attribute = Attribute()
    attribute["Spacing"] = torch.tensor([1.0, 1.0, 1.0])
    attribute["Size"] = np.asarray([12, 9, 7])
    attribute["Size"] = np.asarray([Z, Y, X])
    in_shape = [Z, Y, X]
    out_shape = resample.inverse_transform_shape(in_shape, attribute)
    reference = resample.inverse("case", volume.clone(), Attribute(attribute))
    got = _run_stream(
        lambda target: resample.stream_region_target("case", target, in_shape, Attribute(attribute)),
        lambda window, target, source: resample.stream_region_inverse(
            "case",
            window,
            RegionContext(tuple(source), tuple(target), tuple(in_shape)),
            Attribute(attribute),
        ),
        in_shape,
        out_shape,
        volume,
        _partitions(Z, rng),
    )
    assert got.shape == reference.shape
    torch.testing.assert_close(got, reference, atol=1e-2, rtol=0)  # ~1e-4 relative on values ~100


@pytest.mark.parametrize("seed", range(2))
def test_an_inverse_b_spline_streams_on_what_its_locality_declares_of_a_header_of_spacing_alone(seed: int) -> None:
    # A header with a Spacing and no Origin nor Direction: the inverse samples between the grids it reads, unit
    # spacing, where the faces grid clips a B-spline to its input's range, and its locality asks for that range,
    # which the write dispatcher measures and seeds. A 4 mm axis judged on the header would ask for nothing.
    rng = np.random.default_rng(seed)
    volume = torch.from_numpy(rng.standard_normal((C, 24, Y, X)).astype(np.float32)) * 100.0
    resample = Resample([1.0, 1.0, 1.0], interpolation="bspline", grid="faces")
    attribute = Attribute()
    attribute["Spacing"] = np.asarray([1.0, 1.0, 4.0])  # (x, y, z), as stored
    attribute["Spacing"] = np.asarray([1.0, 1.0, 1.0])  # the forward's
    attribute["Size"] = np.asarray([6, Y, X])
    attribute["Size"] = np.asarray([24, Y, X])
    seeded = Attribute(attribute)
    for key in resample.inverse_patch_locality(attribute).stat_keys:
        reduce = torch.amin if key.startswith("NanMin") else torch.amax
        seeded[key] = reduce(volume, dim=(1, 2, 3)).double().numpy()
    reference = resample.inverse("case", volume.clone(), Attribute(attribute))
    got = _run_stream(
        lambda target: resample.stream_region_target("case", target, [24, Y, X], Attribute(seeded)),
        lambda window, target, source: resample.stream_region_inverse(
            "case", window, RegionContext(tuple(source), tuple(target), (24, Y, X)), Attribute(seeded)
        ),
        [24, Y, X],
        [6, Y, X],
        volume,
        _partitions(24, rng),
    )
    torch.testing.assert_close(got, reference, atol=1e-3, rtol=0)


@pytest.mark.parametrize("seed", range(4))
def test_stream_halo_dilate_matches_whole_volume(seed: int) -> None:
    # A forward HALO stage (Dilate) rides the same window: the pull enlarges by the declared radius,
    # the stage runs on the window, and the halo is cropped back: seams must agree bit for bit.
    rng = np.random.default_rng(seed)
    volume = (torch.from_numpy(rng.standard_normal((C, Z, Y, X)).astype(np.float32)) > 0.7).to(torch.float32)
    dilate = Dilate(1)
    radii = _halo_radii(dilate.patch_locality(Attribute()).halo, 3)
    in_shape = [Z, Y, X]
    reference = dilate("case", volume, Attribute())

    def pull(target):
        return [
            slice(max(0, t.start - radius), min(extent, t.stop + radius))
            for t, radius, extent in zip(target, radii, in_shape, strict=False)
        ]

    def produce(window, target, source):
        result = dilate("case", window, Attribute())
        crop = tuple(slice(t.start - s.start, t.stop - s.start) for t, s in zip(target, source, strict=False))
        return result[(slice(None), *crop)]

    got = _run_stream(pull, produce, in_shape, in_shape, volume, _partitions(Z, rng))
    assert torch.equal(got, reference)


def test_stream_window_is_bounded_by_the_pull_span() -> None:
    # The whole point: the buffer holds the pull span of the pending output rows, never the volume.
    tall = 64
    volume = (torch.arange(1 * tall * Y * X).reshape(1, tall, Y, X) % 5).to(torch.uint8)
    resample = Resample([1.0, 1.0, 1.0])
    attribute = Attribute()
    attribute["Spacing"] = torch.tensor([1.0, 1.0, 1.0])
    attribute["Size"] = np.asarray([96, Y, X])
    attribute["Size"] = np.asarray([tall, Y, X])
    in_shape = [tall, Y, X]
    out_shape = [96, Y, X]
    stream = SlabRegionStream(
        lambda target: resample.stream_region_target("case", target, in_shape, Attribute(attribute)),
        lambda window, target, source: resample.stream_region_inverse(
            "case",
            window,
            RegionContext(tuple(source), tuple(target), tuple(in_shape)),
            Attribute(attribute),
        ),
        in_shape,
        out_shape,
    )
    emitted = []
    max_buffered = 0
    for z in range(0, tall, 8):
        emitted += stream.push(slice(z, z + 8), volume[:, z : z + 8].clone())
        max_buffered = max(max_buffered, sum(slab.shape[1] for _, slab in stream._slabs))
    emitted += stream.finalize()
    assert max_buffered <= 16, f"window held {max_buffered} of {tall} rows"
    reference = resample.inverse("case", volume.clone(), Attribute(attribute))
    out = torch.zeros([1, *out_shape], dtype=torch.uint8)
    for target, block in emitted:
        out[(slice(None), *target)] = block
    assert torch.equal(out, reference)


def test_stream_rejects_non_contiguous_slabs_and_incomplete_finalize() -> None:
    identity = SlabRegionStream(lambda t: list(t), lambda w, t, s: w, [4, 2], [4, 2])
    identity.push(slice(0, 2), torch.zeros(1, 2, 2))
    with pytest.raises(PatchError):
        identity.push(slice(3, 4), torch.zeros(1, 1, 2))
    with pytest.raises(PatchError):
        list(identity.finalize())


# --------------------------------------------------------------------------------------
# The write-mirror declarations: how each inverse answers, and the safe defaults.
# --------------------------------------------------------------------------------------


def test_inverse_locality_defaults_and_overrides() -> None:
    empty = Attribute()
    # A per-voxel value map inverts to a per-voxel value map; an index remap to an index remap.
    assert TensorCast().inverse_patch_locality(empty).kind is LocalityKind.POINTWISE
    assert Flip("0").inverse_patch_locality(empty).kind is LocalityKind.ORIENTATION
    assert Permute("1|0|2").inverse_patch_locality(empty).kind is LocalityKind.ORIENTATION
    # Stat-based inverses only pop what the forward stacked: pointwise on the finalize-time attribute.
    assert Normalize().inverse_patch_locality(empty).kind is LocalityKind.POINTWISE
    assert Standardize().inverse_patch_locality(empty).kind is LocalityKind.POINTWISE
    # Geometry inverses declare their own kind.
    assert Padding().inverse_patch_locality(empty).kind is LocalityKind.CROP
    # A resample inverse is patch-native only when the Size stack it pops is on the case.
    assert Resample().inverse_patch_locality(empty).kind is LocalityKind.WHOLE_VOLUME
    seeded = Attribute()
    seeded["Size"] = np.asarray([4, 4, 4])
    seeded["Size"] = np.asarray([2, 2, 2])
    assert Resample().inverse_patch_locality(seeded).kind is LocalityKind.REGRID
    # Canonical judges the POPPED state: without a stacked direction there is nothing to invert onto.
    assert Canonical().inverse_patch_locality(empty).kind is LocalityKind.WHOLE_VOLUME

    # Any other kind falls to the safety net, exactly like the read side's default.
    class _OpaqueInverse(TransformInverse):
        def __call__(self, name, tensor, cache_attribute):
            return tensor

        def inverse(self, name, tensor, cache_attribute):
            return tensor

    assert _OpaqueInverse(True).inverse_patch_locality(empty).kind is LocalityKind.WHOLE_VOLUME


def test_canonical_oblique_direction_refuses_the_inverse_remap() -> None:
    attribute = Attribute()
    theta = np.deg2rad(30.0)
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    attribute["Direction"] = rotation.flatten()
    attribute["Direction"] = np.diag([-1.0, -1.0, 1.0]).flatten()  # what a forward pass stacked on top
    assert Canonical().inverse_patch_locality(attribute).kind is LocalityKind.WHOLE_VOLUME


# --------------------------------------------------------------------------------------
# The planner: which chains stream, through which mode.
# --------------------------------------------------------------------------------------


def _output_dataset(
    reduction: Reduction | None = None,
    before: list[Transform] | None = None,
    after: list[Transform] | None = None,
    final: list[Transform] | None = None,
    file_format: str = "h5",
    nb_data_augmentation: int = 1,
) -> OutputDataset:
    ds = OutputDataset.__new__(OutputDataset)
    ds.nb_data_augmentation = nb_data_augmentation
    ds.reduction = reduction if reduction is not None else Mean()
    ds.before_reduction_transforms = before or []
    ds.after_reduction_transforms = after or []
    ds.final_transforms = final or []
    ds.group_src, ds.group_dest = "src", "dest"
    ds.file_format = file_format
    return ds


def _dataset_iter(transforms: list[Transform]) -> DatasetIter:
    return cast(
        DatasetIter,
        SimpleNamespace(groups_src={"src": {"dest": SimpleNamespace(transforms=list(transforms))}}),
    )


def test_plan_all_pointwise_streams_direct() -> None:
    plan = _output_dataset(final=[TensorCast("float32", inverse=False)])._plan_stream(_dataset_iter([]), 0, geometry())
    assert plan is not None and plan.mode == "direct"


def test_plan_one_geometry_inverse_streams_through_the_region_stage() -> None:
    plan = _output_dataset()._plan_stream(_dataset_iter([Flip("0", inverse=True)]), 0, geometry())
    assert plan is not None and plan.mode == "region"
    assert plan.pipe_start == 0 and plan.stages[0].inverted


def test_plan_several_region_stages_compose_into_one_streamed_pipe() -> None:
    # Padding + Flip inverses: region stages compose (each pulls through the next), so a multi-inverse
    # geometry chain still streams to the write: no chain is one region too many.
    plan = _output_dataset()._plan_stream(
        _dataset_iter([Flip("0", inverse=True), Padding([0, 0, 0, 0, 2, 1], inverse=True)]),
        0,
        geometry(),
    )
    assert plan is not None and plan.mode == "region"
    assert plan.pipe_start == 0 and plan.tail_start == len(plan.stages)


def test_plan_whole_volume_stage_falls_to_the_buffered_tail_and_swallows_the_region() -> None:
    # [region, WHOLE_VOLUME]: the tail must start at the region stage, not after it: a buffered head
    # is pointwise-only so the buffer sits on the accumulator grid.
    plan = _output_dataset(final=[Softmax(1)])._plan_stream(_dataset_iter([Flip("0", inverse=True)]), 0, geometry())
    assert plan is not None and plan.mode == "buffered"
    assert plan.pipe_start is None and plan.tail_start == 0


def test_plan_seeded_global_stat_counts_as_pointwise_and_unseeded_does_not() -> None:
    # Normalize forward in the finalize chain needs the volume's Min/Max: with the statistic already on
    # the case it is a per-voxel map; without it each slab would derive its own, so it must be a tail.
    seeded = geometry()
    seeded["Min"] = 0.0
    seeded["Max"] = 1.0
    plan = _output_dataset(final=[Normalize(inverse=False)])._plan_stream(_dataset_iter([]), 0, seeded)
    assert plan is not None and plan.mode == "direct"
    plan = _output_dataset(final=[Normalize(inverse=False)])._plan_stream(_dataset_iter([]), 0, geometry())
    assert plan is not None and plan.mode == "buffered" and plan.tail_start == 0


def test_plan_refuses_tta_custom_reduction_and_non_pointwise_before_reduction() -> None:
    class _CustomReduction(Reduction):
        def __call__(self, tensors):
            return tensors[0]

    attribute = geometry()
    assert _output_dataset(nb_data_augmentation=2)._plan_stream(_dataset_iter([]), 0, attribute) is None
    assert _output_dataset(reduction=_CustomReduction())._plan_stream(_dataset_iter([]), 0, attribute) is None
    assert _output_dataset(before=[Softmax(1)])._plan_stream(_dataset_iter([]), 0, attribute) is None


def test_plan_non_region_writable_format_buffers_and_writes_classically() -> None:
    # gipl cannot serve region writes: the pointwise chain still streams the accumulator into a buffer
    # (the windowed-accumulator win survives), and the volume is written through the classic writer.
    plan = _output_dataset(file_format="gipl")._plan_stream(_dataset_iter([]), 0, geometry())
    assert plan is not None and plan.mode == "buffered" and plan.tail_start == len(plan.stages)


# --------------------------------------------------------------------------------------
# End to end at the unit level: a geometry inverse streamed through add_layer into a real sink.
# --------------------------------------------------------------------------------------


def _drive_prediction(
    tmp_path,
    transforms,
    volume,
    monkeypatch,
    streamed=True,
    before=(),
    final=(),
    sweep_axis=0,
    store=("output.h5", "h5"),
    patch_rows=1,
):
    """Push a whole case patch by patch through add_layer against an h5 sink and read the entry back.

    The forward ``transforms`` run once on ``volume`` (chained, stacking the attribute exactly as the
    input pipeline would), and the transformed volume plays the model output: the finalize chain must
    invert it back. The patches are ``patch_rows`` planes along ``sweep_axis``, the axis the grid is swept along.
    """
    from konfai.utils.dataset import Dataset

    monkeypatch.setenv("KONFAI_STREAMED_WRITES", "1" if streamed else "0")
    monkeypatch.setenv("KONFAI_config_file", "unused.yml")
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    # Toy volumes sit far below the worth gate: zero it so the streamed machinery is exercised.
    monkeypatch.setenv("KONFAI_STREAM_WORTH_THRESHOLD", "0")

    attribute = geometry()
    model_volume = volume.clone()
    for transform in transforms:
        model_volume = transform("CASE_000", model_volume, attribute)
    spatial = list(model_volume.shape[1:])
    rows = spatial[sweep_axis]
    patch_slices = [
        tuple(
            slice(k, k + patch_rows) if axis == sweep_axis else slice(0, extent) for axis, extent in enumerate(spatial)
        )
        for k in range(0, rows, patch_rows)
    ]

    class DummyPatch:
        patch_size: ClassVar[list[int]] = [
            patch_rows if axis == sweep_axis else extent for axis, extent in enumerate(spatial)
        ]
        placement = "pad"

        @staticmethod
        def get_patch_slices(index_augmentation: int):
            del index_augmentation
            return patch_slices

        @staticmethod
        def get_sweep_axis(index_augmentation: int) -> int:
            del index_augmentation
            return sweep_axis

    class DummyManager:
        name = "CASE_000"
        patch = DummyPatch()
        shapes: ClassVar[list[list[int]]] = [list(model_volume.shape[1:])]
        base_shape: ClassVar[list[int]] = list(volume.shape)
        cache_attributes: ClassVar[list[Attribute]] = [Attribute()]

    class DummyDatasetIter:
        groups_src: ClassVar[dict] = {
            "src": {"dest": SimpleNamespace(transforms=list(transforms), patch_transforms=[])}
        }

        @staticmethod
        def get_dataset_from_index(group_dest: str, index: int):
            return DummyManager()

    output_dataset = OutputDataset(
        same_as_group="src:dest",
        dataset_filename=f"{tmp_path}/{store[0]}:{store[1]}",
        group="out",
        patch_combine=None,
        reduction="Mean",
    )
    output_dataset.reduction = Mean()
    output_dataset.nb_data_augmentation = 1
    output_dataset.before_reduction_transforms = list(before)
    output_dataset.final_transforms = list(final)

    for k, patch_slice in enumerate(patch_slices):
        # Patch.get_data squeezes size-1 patch axes, so a [1, Y, X] patch reaches add_layer as [C, Y, X].
        patch = model_volume[(slice(None), *patch_slice)]
        output_dataset.add_layer(
            0,
            0,
            k,
            (patch.squeeze(sweep_axis + 1) if patch_rows == 1 else patch).clone(),
            cast(DatasetIter, DummyDatasetIter()),
            Attribute(attribute),
        )
        if output_dataset.is_done(0):
            result = output_dataset.get_output(0, [volume.shape[0]], cast(DatasetIter, DummyDatasetIter()))
            output_dataset.write_prediction(0, "CASE_000", result)

    output_dataset.finalize_writes()  # a background writer may still hold the case
    data, _ = Dataset(f"{tmp_path}/{store[0]}", store[1]).read_data("out", "CASE_000")
    return torch.from_numpy(data)


def test_add_layer_streams_a_flip_inverse_through_the_region_stage(tmp_path, monkeypatch) -> None:
    # The forward Flip was applied to the model input, so the accumulator holds the flipped volume and
    # the finalize chain flips it back; the streamed sink entry must equal the original bit for bit: # and equal what the whole-volume path (kill-switch) writes.
    volume = torch.from_numpy(np.random.default_rng(0).standard_normal((1, 6, 4, 3)).astype(np.float32))
    transforms = [Flip("0", inverse=True)]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True)
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.equal(streamed, reference)
    assert torch.equal(streamed, volume)


def test_a_statistic_left_before_the_reduction_reaches_the_next_stage_on_both_routes(tmp_path, monkeypatch) -> None:
    volume = torch.from_numpy(np.random.default_rng(1).uniform(-500, 500, (1, 6, 4, 3)).astype(np.float32))
    for streamed in (True, False):
        before = [Clip(-1000, 1000, save_clip_min=True, save_clip_max=True), Normalize(min_value=0, max_value=1)]
        written = _drive_prediction(tmp_path / str(streamed), [], volume, monkeypatch, streamed=streamed, before=before)
        np.testing.assert_allclose(written.numpy(), (volume.numpy() + 1000) / 2000, rtol=0, atol=1e-6)


@pytest.mark.parametrize("sweep_axis", [0, 2])
def test_a_slice_by_slice_prediction_rewrites_an_ome_zarr_chunk_eight_times_at_most(
    tmp_path, monkeypatch, chunk_writes, sweep_axis: int
) -> None:
    # Chunked on the store's own 128 rows, every slice rewrote the whole chunk it lies in.
    volume = torch.from_numpy(np.random.default_rng(0).standard_normal((1, 24, 20, 24)).astype(np.float32))
    streamed = _drive_prediction(tmp_path, [], volume, monkeypatch, sweep_axis=sweep_axis, store=("output", "omezarr"))
    assert torch.equal(streamed, volume)
    assert max(chunk_writes.values()) == 8 and len(chunk_writes) == 3


def test_an_argmax_over_released_slabs_writes_an_ome_zarr_chunk_once(tmp_path, monkeypatch, chunk_writes) -> None:
    # Released two rows at a time for its eight channels, a patch leaves one label channel: one block of its rows.
    monkeypatch.setattr("konfai.data.patching.accumulate.SLAB_VALUES", 2 * 8 * 20 * 24)
    volume = torch.from_numpy(np.random.default_rng(0).standard_normal((8, 24, 20, 24)).astype(np.float32))
    streamed = _drive_prediction(
        tmp_path, [], volume, monkeypatch, final=[Argmax()], store=("output", "omezarr"), patch_rows=12
    )
    assert torch.equal(streamed, volume.argmax(0, keepdim=True))
    assert list(chunk_writes.values()) == [1, 1]


def test_add_layer_streams_a_stat_inverse_riding_the_pipe(tmp_path, monkeypatch) -> None:
    # The common synthesis finalize: the forward Normalize stacked Min/Max, so its inverse is a
    # per-voxel affine map riding the pipe behind the flip's region.
    volume = torch.from_numpy(np.random.default_rng(2).standard_normal((1, 6, 4, 3)).astype(np.float32))
    transforms = [Normalize(inverse=True), Flip("0", inverse=True)]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True)
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.equal(streamed, reference)


def test_add_layer_streams_a_forward_region_final_transform(tmp_path, monkeypatch) -> None:
    # A region transform applied FORWARD in final_transforms (reorient the written output): the pull
    # map is stream_region_source, the same declaration the read dispatcher uses.
    volume = torch.from_numpy(np.random.default_rng(3).standard_normal((1, 6, 4, 3)).astype(np.float32))
    final = [Flip("0", inverse=False)]
    streamed = _drive_prediction(tmp_path / "streamed", [], volume, monkeypatch, streamed=True, final=final)
    reference = _drive_prediction(tmp_path / "reference", [], volume, monkeypatch, streamed=False, final=final)
    assert torch.equal(streamed, reference)
    assert torch.equal(streamed, volume.flip(1))


@pytest.mark.parametrize("sweep_axis", [0, 2])
def test_add_layer_streams_a_full_geometry_stack_through_the_composed_pipe(
    tmp_path, monkeypatch, capsys, sweep_axis: int
) -> None:
    # The general case the composition exists for: Canonical + Resample + Padding forward,
    # so the finalize chain carries CROP + REGRID + ORIENTATION in sequence. With the labelmap cast
    # to uint8 before the reduction, the whole stack streams to the sink and must match the
    # whole-volume path bit for bit, along whichever axis the grid is swept.
    volume = (torch.arange(1 * 6 * 4 * 3).reshape(1, 6, 4, 3) % 5).to(torch.float32)
    transforms = [
        Canonical(inverse=True),
        Resample([0.5, 0.5, -1.0], inverse=True),
        Padding([0, 0, 0, 0, 2, 1], inverse=True),
    ]
    before = [TensorCast("uint8", inverse=False)]
    streamed = _drive_prediction(
        tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True, before=before, sweep_axis=sweep_axis
    )
    said = capsys.readouterr().out
    assert "takes the streamed path" in said and "buffer" not in said and "whole-volume" not in said, said
    reference = _drive_prediction(
        tmp_path / "reference", transforms, volume, monkeypatch, streamed=False, before=before, sweep_axis=sweep_axis
    )
    assert streamed.dtype == reference.dtype
    assert torch.equal(streamed, reference)
    assert list(streamed.shape) == list(volume.shape)


@pytest.mark.parametrize(
    ("accumulator", "case_grid"),
    # The second network writes on a grid 64 times coarser than the case's: its output is written back 64 times larger.
    [([64, 64, 64], [64, 64, 64]), ([32, 32, 32], [128, 128, 128])],
)
def test_the_stream_worth_gate_prices_the_config_budget_not_the_machine(
    monkeypatch, accumulator: list[int], case_grid: list[int]
) -> None:
    """The streamed-vs-assembled route is a function of configuration and data.

    Same output, two budgets: the verdict must flip with the budget. What is priced is the larger of the accumulators
    and the output they are written back as on the case's grid, which the whole-volume path holds.
    """
    from types import SimpleNamespace

    monkeypatch.delenv("KONFAI_STREAM_WORTH_THRESHOLD", raising=False)

    from konfai.predictor import OutputDataset

    writer = OutputDataset.__new__(OutputDataset)
    writer.group_dest = "CT"
    writer.nb_data_augmentation = 1
    layer = torch.zeros(2, 1, dtype=torch.float32)
    case = SimpleNamespace(shapes=[accumulator], base_shape=[1, *case_grid])
    dataset = SimpleNamespace(get_dataset_from_index=lambda group, index: case)
    priced = 2 * max(int(np.prod(accumulator)), int(np.prod(case_grid))) * layer.element_size()

    writer.set_memory_budget(priced)  # the output is 100% of the budget: worth streaming
    assert writer._worth_streaming(dataset, 0, layer)
    writer.set_memory_budget(priced * 1000.0)  # a sliver of the budget: assembling costs nothing
    assert not writer._worth_streaming(dataset, 0, layer)


@pytest.mark.parametrize(("spacing", "back"), [([1.0, 1.0, 3.0], None), ([1.5, 1.5, 1.5], "linear")])
def test_add_layer_streams_a_b_spline_inverse_from_the_buffer_once_its_range_is_measured(
    tmp_path, monkeypatch, capsys, spacing: list[float], back: str | None
) -> None:
    # A B-spline on the faces grid clips to its input's range, which the buffer holds: measured there, the
    # inverse streams from it into the sink and writes what the whole-volume inverse writes. The case is longer than a
    # region's window, so a region does not read it all.
    volume = torch.from_numpy((np.random.default_rng(5).standard_normal((1, 300, 12, 9)) * 300).astype(np.float32))
    transforms = [Resample(spacing, grid="faces", interpolation="bspline", inverse_interpolation=back, inverse=True)]
    tails: list[bool] = []
    stream_tail = OutputDataset._stream_tail
    monkeypatch.setattr(OutputDataset, "_stream_tail", lambda *args: tails.append(stream_tail(*args)) or tails[-1])
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True)
    assert "could not be planned" not in capsys.readouterr().out
    assert tails == ([True] if back is None else [])  # a linear inverse needs no range: it streams from the start
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.equal(streamed, reference)


def test_a_second_b_spline_in_the_tail_reads_the_range_of_its_own_input(tmp_path, monkeypatch) -> None:
    # Undone, the second B-spline reads what the first left shifted by the standardize: the range measured on the
    # buffer is the first's alone, so the second must not clip to it.
    volume = torch.from_numpy((np.random.default_rng(6).standard_normal((1, 13, 12, 9)) * 3).astype(np.float32))
    transforms = [
        Resample([1.0, 1.0, 3.0], grid="faces", interpolation="bspline", inverse=True),
        Standardize(mean=[-100.0], std=[1.0], inverse=True),
        Resample([1.0, 1.0, 2.0], grid="faces", interpolation="bspline", inverse=True),
    ]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True)
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.equal(streamed, reference)


def test_a_streamed_tail_cuts_its_blocks_by_the_output_it_writes(tmp_path, monkeypatch) -> None:
    # Undone onto a grid 8 times finer, a slab of the buffer completes 8 times its voxels of output: the tail cuts its
    # slabs by the output each row of the buffer writes, so its blocks are a slab each but the last, which holds what
    # the halo held back. None grows with the case.
    import konfai.predictor.output as output_module

    slab = 1280
    monkeypatch.setattr(output_module, "SLAB_VOXELS", slab)
    blocks: list[int] = []
    write = OutputDataset._write_stream_block
    monkeypatch.setattr(
        OutputDataset, "_write_stream_block", lambda self, *args: blocks.append(args[2].numel()) or write(self, *args)
    )
    transforms = [Resample([2.0, 2.0, 2.0], grid="faces", interpolation="bspline", inverse=True)]
    largest = []
    for rows in (300, 600):
        volume = torch.from_numpy((np.random.default_rng(9).standard_normal((1, rows, 8, 8)) * 3).astype(np.float32))
        blocks.clear()
        streamed = _drive_prediction(tmp_path / f"streamed{rows}", transforms, volume, monkeypatch, streamed=True)
        assert max(blocks[:-1]) <= slab
        largest.append(max(blocks))
    assert largest[1] <= largest[0] + slab
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.allclose(streamed, reference, rtol=float(np.finfo(np.float32).eps), atol=1e-9)


@pytest.mark.parametrize("sweep_axis", [0, 2])
def test_a_resample_apart_from_the_sweep_axis_is_never_one_block(tmp_path, monkeypatch, sweep_axis: int) -> None:
    # The faces grid resamples axis 0 apart: a region reads its picked slices whole in plane. Swept along that axis, the
    # pipe streams; swept along another, every region would read the whole case and the pipe would resample it in one
    # block, so the case takes the buffered tail, which streams along axis 0 slab by slab.
    import konfai.data.transform.resample as resample_module
    import konfai.predictor.output as output_module

    monkeypatch.setattr(resample_module, "SLAB_VOXELS", 4 * 12 * 9)
    monkeypatch.setattr(output_module, "SLAB_VOXELS", 4 * 12 * 9)
    blocks: list[int] = []
    region = Resample._spline_region
    monkeypatch.setattr(Resample, "_spline_region", lambda *args: blocks.append((out := region(*args)).numel()) or out)
    volume = torch.from_numpy((np.random.default_rng(12).standard_normal((1, 24, 12, 9)) * 3).astype(np.float32))
    transforms = [Resample([1.0, 1.0, 4.0], grid="faces", interpolation="bspline", inverse=True)]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, sweep_axis=sweep_axis)
    assert max(blocks) < volume.numel()
    reference = _drive_prediction(
        tmp_path / "reference", transforms, volume, monkeypatch, streamed=False, sweep_axis=sweep_axis
    )
    assert torch.equal(streamed, reference)


@pytest.mark.parametrize("interpolation", ["bspline", "linear"])
@pytest.mark.parametrize(("spacing", "apart", "sweep_axis"), [([1.0, 1.0, 4.0], 0, 2), ([4.0, 1.0, 1.0], 2, 0)])
def test_a_tail_waiting_for_the_whole_case_streams_along_the_axis_resampled_apart(
    tmp_path, monkeypatch, interpolation: str, spacing: list[float], apart: int, sweep_axis: int
) -> None:
    # Swept along another axis than the one the faces grid resamples apart, the pipe would read the whole case for its
    # first row: the case is buffered, and its tail streams from the buffer along the axis apart. Every block holds a
    # slab of values across its channels, none grows with the case, and the output is the whole route's to the bit.
    import konfai.predictor.output as output_module

    slab = 2 * 8 * 12 * 9
    monkeypatch.setattr(output_module, "SLAB_VOXELS", slab)
    blocks: list[int] = []
    write = OutputDataset._write_stream_block
    monkeypatch.setattr(
        OutputDataset, "_write_stream_block", lambda self, *args: blocks.append(args[2].numel()) or write(self, *args)
    )
    transforms = [Flip("1", inverse=True), Resample(spacing, grid="faces", interpolation=interpolation, inverse=True)]
    largest = []
    for rows in (24, 48):
        shape = [9, 12, 9]
        shape[apart] = rows
        volume = torch.from_numpy((np.random.default_rng(13).standard_normal((2, *shape)) * 3).astype(np.float32))
        blocks.clear()
        streamed = _drive_prediction(tmp_path / f"s{rows}", transforms, volume, monkeypatch, sweep_axis=sweep_axis)
        assert len(blocks) == rows // 8
        largest.append(max(blocks))
        reference = _drive_prediction(
            tmp_path / f"r{rows}", transforms, volume, monkeypatch, streamed=False, sweep_axis=sweep_axis
        )
        assert torch.equal(streamed, reference)
    assert largest == [slab, slab]


class _Repeat(Transform):
    """Repeats its channels four times: a per-voxel stage that widens the tensor."""

    locality = LocalityKind.POINTWISE

    def output_channels(self, channels: int) -> int:
        return 4 * channels

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return tensor.repeat(4, *([1] * (tensor.dim() - 1)))


def test_a_streamed_tail_cuts_its_blocks_by_the_widest_stage_of_its_pipe(tmp_path, monkeypatch) -> None:
    # A per-voxel stage behind the resample widens each block four times: the tail counts the channels of the widest
    # stage, not the buffer's, so a block still holds a slab of values.
    import konfai.predictor.output as output_module

    slab = 4 * 8 * 12 * 9
    monkeypatch.setattr(output_module, "SLAB_VOXELS", slab)
    blocks: list[int] = []
    write = OutputDataset._write_stream_block
    monkeypatch.setattr(
        OutputDataset, "_write_stream_block", lambda self, *args: blocks.append(args[2].numel()) or write(self, *args)
    )
    transforms = [Resample([1.0, 1.0, 4.0], grid="faces", interpolation="linear", inverse=True)]
    volume = torch.from_numpy((np.random.default_rng(14).standard_normal((1, 48, 12, 9)) * 3).astype(np.float32))
    streamed = _drive_prediction(tmp_path / "s", transforms, volume, monkeypatch, final=[_Repeat()], sweep_axis=2)
    assert max(blocks) == slab
    reference = _drive_prediction(
        tmp_path / "r", transforms, volume, monkeypatch, streamed=False, final=[_Repeat()], sweep_axis=2
    )
    assert torch.equal(streamed, reference)


def test_a_streamed_tail_cuts_its_blocks_by_the_largest_grid_of_its_pipe(tmp_path, monkeypatch) -> None:
    # Undone, the second resample grows the buffer eight times and the first halves it again: the tail counts the grid
    # between them, the largest of its pipe, so no block of it holds much more than a slab.
    import konfai.predictor.output as output_module

    slab = 8 * 12 * 9
    monkeypatch.setattr(output_module, "SLAB_VOXELS", slab)
    blocks: list[int] = []
    apply = OutputDataset._apply_pipe_stage
    monkeypatch.setattr(
        OutputDataset,
        "_apply_pipe_stage",
        lambda self, *args: blocks.append((out := apply(self, *args)).numel()) or out,
    )
    transforms = [
        Resample([1.0, 1.0, 0.5], grid="faces", interpolation="linear", inverse=True),
        Resample([1.0, 1.0, 4.0], grid="faces", interpolation="linear", inverse=True),
    ]
    volume = torch.from_numpy((np.random.default_rng(15).standard_normal((1, 48, 12, 9)) * 3).astype(np.float32))
    streamed = _drive_prediction(tmp_path / "s", transforms, volume, monkeypatch, sweep_axis=2)
    assert 0 < max(blocks) < 2 * slab
    reference = _drive_prediction(tmp_path / "r", transforms, volume, monkeypatch, streamed=False, sweep_axis=2)
    assert torch.equal(streamed, reference)


class _ForeignRange(Transform):
    """Leaves in the case's attribute a range that describes some other tensor."""

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        cache_attribute["MinPerChannel"], cache_attribute["MaxPerChannel"] = np.asarray([-0.5]), np.asarray([0.5])
        return tensor


def test_a_b_spline_inverse_clips_to_its_own_input_whatever_range_the_case_holds(tmp_path, monkeypatch) -> None:
    # A range present in the attribute need not be the range of the stage's input: the B-spline measures its own, so
    # it waits in the tail, which seeds it from the buffer.
    volume = torch.from_numpy((np.random.default_rng(10).standard_normal((1, 13, 12, 9)) * 3).astype(np.float32))
    transforms = [Resample([1.0, 1.0, 3.0], grid="faces", interpolation="bspline", inverse=True), _ForeignRange()]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True)
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.equal(streamed, reference)


def test_a_streamed_tail_measures_its_buffer_by_slabs(tmp_path, monkeypatch) -> None:
    # The buffer's range is taken a slab at a time: no copy of the whole buffer reaches the host or a wider dtype.
    import konfai.predictor.output as output_module

    slab = 1280
    monkeypatch.setattr(output_module, "SLAB_VOXELS", slab)
    copied: list[int] = []
    host_array = output_module._host_array
    monkeypatch.setattr(
        output_module, "_host_array", lambda tensor: copied.append(tensor.numel()) or host_array(tensor)
    )
    volume = torch.from_numpy((np.random.default_rng(11).standard_normal((1, 300, 8, 8)) * 3).astype(np.float32))
    transforms = [Resample([2.0, 2.0, 2.0], grid="faces", interpolation="bspline", inverse=True)]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, streamed=True)
    assert len(copied) > 1 and max(copied) <= slab
    reference = _drive_prediction(tmp_path / "reference", transforms, volume, monkeypatch, streamed=False)
    assert torch.allclose(streamed, reference, rtol=float(np.finfo(np.float32).eps), atol=1e-9)


def test_a_buffered_case_with_no_tail_is_written_whole(tmp_path, monkeypatch) -> None:
    # A destination that serves no region write buffers the case; with no stage left, the buffer is written as is.
    volume = torch.from_numpy(np.random.default_rng(7).standard_normal((1, 6, 4, 3)).astype(np.float32))
    written = _drive_prediction(tmp_path, [], volume, monkeypatch, store=("output", "gipl"))
    assert torch.equal(written, volume)


def test_a_bfloat16_buffer_streams_its_b_spline_inverse(tmp_path, monkeypatch) -> None:
    volume = torch.from_numpy((np.random.default_rng(8).standard_normal((1, 13, 12, 9)) * 3).astype(np.float32))
    transforms = [Resample([1.0, 1.0, 3.0], grid="faces", interpolation="bspline", inverse=True)]
    # A bfloat16 buffer has no NumPy type: its range is read as float32; written back as float32.
    before, final = [TensorCast("bfloat16", inverse=False)], [TensorCast("float32", inverse=False)]
    streamed = _drive_prediction(tmp_path / "streamed", transforms, volume, monkeypatch, before=before, final=final)
    reference = _drive_prediction(
        tmp_path / "reference", transforms, volume, monkeypatch, streamed=False, before=before, final=final
    )
    assert torch.equal(streamed, reference)
