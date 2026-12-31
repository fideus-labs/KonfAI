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

"""Unit tests for ``konfai.data.patching``: patch reconstruction, overlap-blending, and the
DatasetManager patch grids."""

import itertools
import math
import pickle
from typing import cast

import numpy as np
import pytest
import torch
from konfai.data import transform
from konfai.data.augmentation import DataAugmentationsList, Flip, Permute, Rotate
from konfai.data.materialize import CaseMaterializer
from konfai.data.patching import (
    Accumulator,
    Cosinus,
    DatasetManager,
    DatasetPatch,
    Gaussian,
    GaussianFloat16,
    Mean,
    ModelPatch,
    StreamingAccumulator,
    Trim,
    blend_axes,
    blend_overlap,
)
from konfai.data.patching.blend import outer_product
from konfai.utils.dataset import Dataset
from konfai.utils.errors import ConfigError, PatchError
from konfai.utils.utils import best_sweep_axis, get_patch_slices_from_shape, resolve_overlap


def _tile_2d(full: torch.Tensor, patch_size: list[int], overlap: int):
    """Return (patch_slices, patches) tiling the spatial dims of *full* ([B, C, H, W])."""
    patch_slices = get_patch_slices_from_shape(patch_size, list(full.shape[2:]), overlap)
    patches = [full[:, :, sl[0], sl[1]].clone() for sl in patch_slices]
    return patch_slices, patches


# --------------------------------------------------------------------------------------
# Accumulator reassembly
# --------------------------------------------------------------------------------------


def test_accumulator_reconstructs_non_overlapping_tiles():
    """Without blending, non-overlapping patches must reassemble exactly."""
    full = torch.arange(1 * 1 * 4 * 4, dtype=torch.float32).reshape(1, 1, 4, 4)
    patch_slices = [(slice(0, 2), slice(0, 4)), (slice(2, 4), slice(0, 4))]
    acc = Accumulator(patch_slices, [2, 4], patch_combine=None, batch=True)
    acc.add_layer(0, full[:, :, 0:2, :])
    acc.add_layer(1, full[:, :, 2:4, :])
    assert acc.is_full()
    assert torch.equal(acc.assemble(), full)


def test_accumulator_overwrites_overlap_without_combine():
    """With overlap but no blending, patches drawn from one field still reconstruct it."""
    full = torch.arange(1 * 1 * 8 * 8, dtype=torch.float32).reshape(1, 1, 8, 8)
    patch_slices, patches = _tile_2d(full, [4, 4], overlap=2)
    acc = Accumulator(patch_slices, [4, 4], patch_combine=None, batch=True)
    for i, patch in enumerate(patches):
        acc.add_layer(i, patch)
    assert torch.equal(acc.assemble(), full)


def test_accumulator_is_full_tracks_added_patches():
    patch_slices = [(slice(0, 2),), (slice(2, 4),)]
    acc = Accumulator(patch_slices, [2], patch_combine=None, batch=False)
    assert not acc.is_full()
    acc.add_layer(0, torch.zeros(1, 2))
    assert not acc.is_full()
    acc.add_layer(1, torch.zeros(1, 2))
    assert acc.is_full()


def test_assemble_without_any_patch_raises_patch_error():
    """Assembling an empty accumulator must raise a typed PatchError, not crash."""
    acc = Accumulator([(slice(0, 2),), (slice(2, 4),)], [2], patch_combine=None, batch=False)
    with pytest.raises(PatchError):
        acc.assemble()


def test_assemble_with_missing_first_patch_does_not_crash():
    """A missing index-0 patch must not raise UnboundLocalError.

    The seed tensor (shape/dtype/device) is taken from the first *present* patch,
    so any single missing patch (including index 0) assembles cleanly.
    """
    full = torch.arange(1 * 1 * 4 * 4, dtype=torch.float32).reshape(1, 1, 4, 4)
    patch_slices = [(slice(0, 2), slice(0, 4)), (slice(2, 4), slice(0, 4))]
    acc = Accumulator(patch_slices, [2, 4], patch_combine=None, batch=True)
    # Only the second patch is added; index 0 stays None.
    acc.add_layer(1, full[:, :, 2:4, :])
    out = acc.assemble()  # must not raise
    assert out.shape == full.shape
    assert torch.equal(out[:, :, 2:4, :], full[:, :, 2:4, :])


def _combine(combine_cls, patch_size, overlap):
    if combine_cls is None:
        return None
    combine = combine_cls()
    combine.set_patch_config(patch_size, overlap)
    return combine


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for the GPU-accumulation path")
@pytest.mark.parametrize("combine_cls", [None, Mean, Cosinus, Gaussian])
def test_accumulator_gpu_blend_matches_cpu(combine_cls):
    # GPU accumulation blends patches on-device; it is only correct if the assembled
    # volume matches the CPU assembly of the same patches. Nothing else in the suite compares the two,
    # so a device-dependent blend regression would pass silently. Reassemble identical overlapping
    # patches on CPU and CUDA and require the outputs to be identical.
    torch.manual_seed(0)
    # 18 = 8 + 5 + 5 tiles exactly at step (patch-overlap)=5, so every patch is full patch_size (the
    # model always emits full-size patches; the Accumulator crops the border tail only after blending).
    full = torch.randn(2, 3, 18, 18)
    patch_size, overlap = [8, 8], 3
    patch_slices, patches = _tile_2d(full, patch_size, overlap)
    assert all(p.shape[2:] == tuple(patch_size) for p in patches), [tuple(p.shape[2:]) for p in patches]

    def assemble_on(device: str) -> torch.Tensor:
        combine = None
        if combine_cls is not None:
            combine = combine_cls()
            combine.set_patch_config(patch_size, overlap)
        acc = Accumulator(patch_slices, patch_size, patch_combine=combine, batch=True)
        for i, patch in enumerate(patches):
            acc.add_layer(i, patch.to(device))
        return acc.assemble()

    cpu = assemble_on("cpu")
    gpu = assemble_on("cuda").cpu()
    assert gpu.shape == cpu.shape
    assert torch.equal(gpu, cpu), (gpu - cpu).abs().max().item()


# --------------------------------------------------------------------------------------
# Blending windows (Mean / Cosinus)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("combine_cls", [None, Gaussian, Trim])
@pytest.mark.parametrize("free_axis", [0, 1, 2])
def test_free_axis_reassembles_like_its_concrete_extent(free_axis, combine_cls):
    """A free (``0``) axis spans the full extent and must reassemble identically to the concrete-extent
    patch: the Accumulator must not collapse the axis to a zero-width slice, and the blend window must
    broadcast at any axis position (a *trailing* free axis is what a rank-collapsed window misaligns)."""
    torch.manual_seed(0)
    # 8 = 4 + 2 + 2 tiles at step (patch-overlap)=2, so every tiled patch is full patch_size (the model
    # emits full-size patches; the Accumulator crops the border tail only after blending).
    full = torch.rand(1, 1, 8, 8, 8)
    spatial = list(full.shape[2:])
    free = [4, 4, 4]
    free[free_axis] = 0  # one free axis (single full-extent patch); the other two tile with overlap
    concrete = [p if p > 0 else spatial[i] for i, p in enumerate(free)]
    # A free axis is a single patch spanning the extent -> no taper. The concrete reference mirrors that
    # with overlap 0 on that axis (the free version zeroes it itself via the size-1 kept entry).
    concrete_overlap = [2, 2, 2]
    concrete_overlap[free_axis] = 0

    def assemble(patch_size: list[int], overlap: int | list[int]) -> torch.Tensor:
        slices = get_patch_slices_from_shape(patch_size, spatial, overlap)
        combine = None
        if combine_cls is not None:
            combine = combine_cls()
            kept = blend_axes(patch_size)
            combine.set_patch_config(kept, blend_overlap(overlap, kept))
        acc = Accumulator(slices, patch_size, patch_combine=combine, batch=True)
        for i, sl in enumerate(slices):
            acc.add_layer(i, full[(slice(None), slice(None), *sl)].clone())
        return acc.assemble()

    out = assemble(free, 2)
    assert out.shape == full.shape, out.shape
    assert torch.equal(out, assemble(concrete, concrete_overlap))


def _axis_overlaps(slices, patch_size):
    """Per-axis overlap (patch minus tiling step) inferred from consecutive patch starts."""
    overlaps = []
    for d in range(len(patch_size)):
        starts = sorted({chunk[d].start for chunk in slices})
        step = starts[1] - starts[0] if len(starts) > 1 else patch_size[d]
        overlaps.append(patch_size[d] - step)
    return overlaps


def test_declared_free_axis_keeps_the_fraction_overlap_after_restart_concretization() -> None:
    """An OOM re-plan pins a declared free (``0``) axis to a concrete size in place; the axis must keep the
    fraction overlap default, not fall back to the fixed-patch remainder (near-zero -> seam artifacts)."""
    shape = [512, 256, 256]
    declared = [0, 128, 128]  # free axis 0
    concrete = [64, 128, 128]  # what the restart pins it to

    # Baseline: passing the declared flag explicitly must not change the non-restart result.
    declared_slices = get_patch_slices_from_shape(declared, shape, None, None, True)
    derived_slices = get_patch_slices_from_shape(declared, shape, None)
    assert _axis_overlaps(declared_slices, [512, 128, 128]) == _axis_overlaps(derived_slices, [512, 128, 128])

    # On the concretized grid the derived flag is False (no ``0`` left), which takes the remainder
    # branch; carrying declared_free_axis=True keeps the fraction default on the tiled axes.
    remainder = get_patch_slices_from_shape(concrete, shape, None, None, False)
    fixed = get_patch_slices_from_shape(concrete, shape, None, None, True)
    assert _axis_overlaps(remainder, concrete) == [0, 0, 0]
    assert _axis_overlaps(fixed, concrete) == list(resolve_overlap(None, concrete, shape))


def test_a_voxel_overlap_is_dropped_on_an_axis_one_patch_spans() -> None:
    """An app's preset writes ``overlap: 32``: a case 30 voxels deep bounds the
    96-deep patch to 30, and the plain int, alone among the spellings, kept 32 there and refused the
    case. Every spelling now tiles the same grid."""
    patch_size, shape = [96, 128, 160], [30, 200, 200]

    slices = get_patch_slices_from_shape(patch_size, shape, 32)

    assert slices == get_patch_slices_from_shape(patch_size, shape, [32, 32, 32])
    assert _axis_overlaps(slices, [30, 128, 160]) == [0, 32, 32]
    with pytest.raises(ConfigError, match=">= 0 pixels"):
        get_patch_slices_from_shape(patch_size, shape, -8)


@pytest.mark.parametrize("combine_cls", [Mean, Cosinus])
def test_path_combine_window_is_bounded_and_unit_at_center(combine_cls):
    """Blending windows weight each voxel in [0, 1] and reach 1 at the patch centre."""
    combine = combine_cls()
    combine.set_patch_config([6, 6], 2)
    window = outer_product(combine.windows_1d)
    assert window.shape == (6, 6)
    assert float(window.min()) >= 0.0
    assert float(window.max()) <= 1.0 + 1e-6
    assert float(window.max()) == pytest.approx(1.0, abs=1e-4)


def test_cosinus_tapers_more_than_mean_in_overlap():
    """Cosine blending must down-weight the overlap border more than uniform mean."""
    mean = Mean()
    mean.set_patch_config([6, 6], 2)
    cosinus = Cosinus()
    cosinus.set_patch_config([6, 6], 2)
    # The very first row/col sits in the overlap border where cosine tapers to ~0.
    assert float(cosinus.windows_1d[0][0]) < float(mean.windows_1d[0][0])


def test_path_combine_overlap_zero_uses_uniform_weights() -> None:
    """B10: overlap=0 tiles patches without overlap, so the blend window is all ones."""
    for combine_cls in (Mean, Cosinus):
        combine = combine_cls()
        combine.set_patch_config([8, 8, 8], 0)  # must not raise
        assert torch.equal(outer_product(combine.windows_1d), torch.ones(8, 8, 8))


def test_gaussian_window_favours_centre_and_reassembles_to_a_weighted_average():
    gaussian = Gaussian()
    gaussian.set_patch_config([8, 8], 2)
    # A Gaussian importance map: centre weight far exceeds the border, but the edge stays > 0.
    window = outer_product(gaussian.windows_1d)
    assert float(window[4, 4]) > float(window[0, 0]) > 0
    # A single patch must still reassemble to its raw values (assemble divides by the accumulated weight).
    accumulator = Accumulator([(slice(0, 8), slice(0, 8))], patch_size=[8, 8], patch_combine=gaussian, batch=True)
    accumulator.add_layer(0, torch.full((1, 1, 8, 8), 3.0))
    out = accumulator.assemble()[0, 0]
    torch.testing.assert_close(out, torch.full((8, 8), 3.0), rtol=0, atol=1e-4)


# --------------------------------------------------------------------------------------
# Overlap-blended reassembly is a partition of unity (no darkened borders)
# --------------------------------------------------------------------------------------


def test_overlap_blend_is_partition_of_unity_at_the_border() -> None:
    # 1-D volume of 20 tiled with patch 8 / overlap 2 -> patches at 0, 6, 12. The border voxels are
    # covered by a single patch, whose edge band weights ~0.5, so a sum without normalisation
    # reassembles them at 0.5 instead of 1.0. Dividing by the accumulated weight restores unity.
    patch_slices = [(slice(0, 8),), (slice(6, 14),), (slice(12, 20),)]
    combine = Mean()  # Cosinus needs >=2D (SimpleITK distance map), covered below.
    combine.set_patch_config([8], 2)
    accumulator = Accumulator(patch_slices, patch_size=[8], patch_combine=combine, batch=True)
    for index in range(len(patch_slices)):
        accumulator.add_layer(index, torch.ones(1, 1, 8))

    out = accumulator.assemble()[0, 0]

    assert out.shape == (20,)
    torch.testing.assert_close(out, torch.ones(20), rtol=0, atol=1e-5)


def test_overlap_blend_corner_not_quartered_in_2d() -> None:
    # A 2-D corner is covered by one patch on both axes, so an unnormalised sum lands at ~0.25 there.
    patch_slices = [
        (slice(0, 8), slice(0, 8)),
        (slice(0, 8), slice(6, 14)),
        (slice(6, 14), slice(0, 8)),
        (slice(6, 14), slice(6, 14)),
    ]
    for combine_cls in (Mean, Cosinus):
        combine = combine_cls()
        combine.set_patch_config([8, 8], 2)
        accumulator = Accumulator(patch_slices, patch_size=[8, 8], patch_combine=combine, batch=True)
        for index in range(len(patch_slices)):
            accumulator.add_layer(index, torch.ones(1, 1, 8, 8))

        out = accumulator.assemble()[0, 0]

        assert out.shape == (14, 14)
        torch.testing.assert_close(out, torch.ones(14, 14), rtol=0, atol=1e-5)


def test_blended_reassembly_preserves_patch_dtype() -> None:
    # The weight-normalised reassembly must not promote a float16 accumulator to float32: a default
    # float32 weight_sum silently doubles the peak memory of large multi-class volumes (a 118-class
    # whole-body segmentation OOMs). Many channels make the effect visible in the assembled shape.
    patch_slices = [
        (slice(0, 8), slice(0, 8)),
        (slice(0, 8), slice(6, 14)),
        (slice(6, 14), slice(0, 8)),
        (slice(6, 14), slice(6, 14)),
    ]
    combine = Cosinus()
    combine.set_patch_config([8, 8], 2)
    accumulator = Accumulator(patch_slices, patch_size=[8, 8], patch_combine=combine, batch=True)
    for index in range(len(patch_slices)):
        accumulator.add_layer(index, torch.ones(1, 5, 8, 8, dtype=torch.float16))

    out = accumulator.assemble()

    assert out.dtype == torch.float16
    torch.testing.assert_close(out[0], torch.ones(5, 14, 14, dtype=torch.float16), rtol=0, atol=1e-2)


@pytest.mark.parametrize("placement", ["pad", "end"])
@pytest.mark.parametrize("combine_cls", [Mean, Cosinus, Gaussian])
def test_a_reassembled_output_carries_the_gradient_to_every_patch(combine_cls, placement) -> None:
    """A network trained through a ``ModelPatch`` reads its loss on the reassembled output: the values are the
    ones blended without a gradient, and the shares the patches receive back sum to one at every pixel."""
    shape, patch, overlap = [10, 12], [6, 6], 2
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = combine_cls()
    combine.set_patch_config(patch, overlap)
    accumulators = [Accumulator(slices, patch, combine, batch=False, placement=placement) for _ in range(2)]
    patches = _padded_patches(torch.rand(2, *shape), slices, patch)
    for index, layer in enumerate(patches):
        accumulators[0].add_layer(index, layer.clone())
        accumulators[1].add_layer(index, layer.requires_grad_())

    result = accumulators[1].assemble()
    result.sum().backward()

    torch.testing.assert_close(result.detach(), accumulators[0].assemble())
    received = sum(float(cast(torch.Tensor, layer.grad).sum()) for layer in patches)
    assert received == pytest.approx(2 * math.prod(shape), rel=1e-3)


def test_gaussian_blend_in_fp16_has_no_nan_at_single_coverage_corners() -> None:
    # The 3-D Gaussian corner weight (~7e-10 for a 16^3 patch) underflows fp16, and the 1e-8 division
    # floor itself rounds to zero in fp16, so corner voxels covered by a single patch reassemble as
    # 0/0 = NaN. Weights must be floored at the dtype's smallest normal instead, keeping the weighted
    # average exact wherever the true weight is representable and recoverable at the corners.
    gaussian = Gaussian()
    gaussian.set_patch_config([16, 16, 16], 8)
    accumulator = Accumulator(
        [(slice(0, 16), slice(0, 16), slice(0, 16))], patch_size=[16, 16, 16], patch_combine=gaussian, batch=True
    )
    accumulator.add_layer(0, torch.full((1, 1, 16, 16, 16), 3.0, dtype=torch.float16))

    out = accumulator.assemble()[0, 0]

    assert not torch.isnan(out).any()
    # Single coverage: dividing by the accumulated weight must recover the raw value, corners included.
    torch.testing.assert_close(out.float(), torch.full((16, 16, 16), 3.0), rtol=0.02, atol=0.02)


@pytest.mark.parametrize("combine_cls", [Mean, Cosinus, Gaussian])
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint8])
def test_a_weighted_blend_refuses_an_integer_layer(combine_cls, dtype) -> None:
    # A fractional share cast to an integer dtype is 0: the overlap band of a label map (an Argmax
    # head) came back erased, even where every patch agrees.
    labels = torch.full((1, 1, 14, 14), 2, dtype=dtype)
    patch_slices, patches = _tile_2d(labels, [8, 8], overlap=2)
    combine = combine_cls()
    combine.set_patch_config([8, 8], 2)
    accumulator = Accumulator(patch_slices, [8, 8], patch_combine=combine, batch=True)
    with pytest.raises(PatchError, match="Trim"):
        for index, patch in enumerate(patches):
            accumulator.add_layer(index, patch)


@pytest.mark.parametrize(
    ("combine_cls", "overlap", "dtype"),
    [
        (None, 2, torch.int64),
        (Trim, 2, torch.int64),
        (Mean, 0, torch.int64),
        (Cosinus, 0, torch.int64),
        (Mean, 2, torch.bool),
        (Cosinus, 2, torch.bool),
    ],
)
def test_an_integer_layer_reassembles_exactly_without_a_fractional_share(combine_cls, overlap, dtype) -> None:
    labels = torch.randint(0, 5, (1, 1, 14, 14), generator=torch.Generator().manual_seed(0)).to(dtype)
    patch_slices, patches = _tile_2d(labels, [8, 8], overlap=overlap)
    combine = None
    if combine_cls is not None:
        combine = combine_cls()
        combine.set_patch_config(blend_axes([8, 8]), blend_overlap(overlap, blend_axes([8, 8])))
    accumulator = Accumulator(patch_slices, [8, 8], patch_combine=combine, batch=True)
    for index, patch in enumerate(patches):
        accumulator.add_layer(index, patch)
    assert torch.equal(accumulator.assemble(), labels)


# --------------------------------------------------------------------------------------
# StreamingAccumulator: slab-by-slab finalization must equal whole-volume assembly
# --------------------------------------------------------------------------------------


def _padded_patches(full: torch.Tensor, patch_slices, patch_size: list[int]) -> list[torch.Tensor]:
    """Emit model-like patches: always full patch_size, garbage in the padded out-of-volume tail."""
    patches = []
    for sl in patch_slices:
        patch = torch.randn(full.shape[0], *patch_size, dtype=full.dtype)
        extents = [min(s.stop, full.shape[dim + 1]) - s.start for dim, s in enumerate(sl)]
        source = (slice(None), *[slice(s.start, s.start + extent) for s, extent in zip(sl, extents, strict=True)])
        patch[(slice(None), *[slice(0, extent) for extent in extents])] = full[source]
        patches.append(patch)
    return patches


@pytest.mark.parametrize("combine_cls", [None, Mean, Cosinus, Gaussian, GaussianFloat16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize(
    ("shape", "patch_size", "overlap"),
    [
        ((2, 13, 9, 11), [4, 4, 4], 2),
        ((1, 7, 8), [3, 8], 1),
        ((3, 16, 8, 8), [4, 8, 8], 0),
        ((1, 5, 6, 7), [5, 6, 7], 0),
        ((2, 75, 14), [40, 14], 12),  # several slabs a release, of several rows
        ((1, 75, 31), [40, 31], 30),  # more rows kept than released
    ],
)
def test_streaming_accumulator_slabs_match_assemble(combine_cls, dtype, shape, patch_size, overlap, monkeypatch):
    monkeypatch.setattr("konfai.data.patching.accumulate.SLAB_VALUES", 112)
    torch.manual_seed(0)
    full = torch.randn(shape, dtype=dtype)
    patch_slices = get_patch_slices_from_shape(patch_size, list(shape[1:]), overlap)
    patches = _padded_patches(full, patch_slices, patch_size)

    reference = Accumulator(
        patch_slices, patch_size, patch_combine=_combine(combine_cls, patch_size, overlap), batch=False
    )
    streaming = StreamingAccumulator(
        patch_slices, patch_size, patch_combine=_combine(combine_cls, patch_size, overlap), batch=False
    )
    slabs = []
    for index, patch in enumerate(patches):
        reference.add_layer(index, patch.clone())
        slabs += streaming.add_layer(index, patch.clone())
    assert streaming.is_full()
    slabs += streaming.finalize()

    expected = reference.assemble()
    # The slab regions must tile the first spatial axis exactly, in order.
    assert slabs[0][0].start == 0
    assert slabs[-1][0].stop == shape[1]
    assert all(a.stop == b.start for (a, _), (b, _) in itertools.pairwise(slabs))
    assert all(tensor.shape[1] == region.stop - region.start for region, tensor in slabs)
    result = torch.cat([tensor for _, tensor in slabs], dim=1)
    assert torch.equal(result, expected), (result - expected).abs().max().item()


def test_streaming_accumulator_rejects_unordered_patches():
    with pytest.raises(PatchError, match="non-decreasing"):
        StreamingAccumulator([(slice(4, 8),), (slice(0, 4),)], [4], patch_combine=None, batch=False)


def test_streaming_accumulator_refuses_whole_volume_assemble():
    streaming = StreamingAccumulator([(slice(0, 4),), (slice(4, 8),)], [4], patch_combine=None, batch=False)
    streaming.add_layer(0, torch.ones(1, 4))
    with pytest.raises(PatchError, match="assemble"):
        streaming.assemble()


def test_streaming_accumulator_is_reusable_after_finalize():
    full = torch.arange(2 * 8, dtype=torch.float32).reshape(1, 2, 8)
    patch_slices = get_patch_slices_from_shape([1, 8], [2, 8], 0)
    streaming = StreamingAccumulator(patch_slices, [1, 8], patch_combine=None, batch=False)
    for _ in range(2):
        slabs = []
        for index, sl in enumerate(patch_slices):
            slabs += streaming.add_layer(index, full[(slice(None), *sl)])
        slabs += streaming.finalize()
        assert torch.equal(torch.cat([tensor for _, tensor in slabs], dim=1), full)


def test_streaming_accumulator_rejects_out_of_order_arrival():
    # Correctness needs patches to ARRIVE in non-decreasing first-axis-start order, not just the slice
    # list to be sorted. Arriving 0, 2, 3 then the skipped 1 flushes the window past start=2 before
    # patch 1 (start=2) shows up; without the guard its window offset goes negative -> silent misplace.
    patch_slices = get_patch_slices_from_shape([4, 8], [10, 8], 2)  # starts 0, 2, 4, 6; window 4
    starts = [sl[0].start for sl in patch_slices]
    assert starts == [0, 2, 4, 6]
    streaming = StreamingAccumulator(patch_slices, [4, 8], patch_combine=None, batch=False)
    streaming.add_layer(0, torch.ones(1, 4, 8))
    streaming.add_layer(1, torch.ones(1, 4, 8))
    streaming.add_layer(3, torch.ones(1, 4, 8))  # start=6 flushes the window up to 6
    with pytest.raises(PatchError, match="non-decreasing"):
        streaming.add_layer(2, torch.ones(1, 4, 8))  # start=4 < flushed=6


# --------------------------------------------------------------------------------------
# Separable blend weight
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("combine_cls", [Mean, Cosinus, Gaussian])
def test_blend_weight_factorises_into_one_vector_per_axis(combine_cls):
    """``sum_p prod_d w_d == prod_d sum_k w_d``, so the total weight is one vector per axis.

    The patch grid is a full per-axis product and the window is separable, so summing the window over
    the grid factorises exactly. That is what lets the accumulator normalise without ever holding a
    spatial-sized weight buffer.
    """
    shape, patch, overlap = [10, 12, 14], [6, 6, 6], 2
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = combine_cls()
    combine.set_patch_config(patch, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)

    naive = torch.zeros(shape)
    for patch_slice in accumulator.patch_slices:
        dest = tuple(slice(s.start, min(s.stop, shape[d])) for d, s in enumerate(patch_slice))
        naive[dest] += outer_product(combine.windows_1d)[tuple(slice(0, d.stop - d.start) for d in dest)]

    _, totals = accumulator._weight_geometry()
    assert [total.shape for total in totals] == [torch.Size([extent]) for extent in shape]
    outer = totals[0][:, None, None] * totals[1][None, :, None] * totals[2][None, None, :]
    torch.testing.assert_close(outer, naive, rtol=0, atol=1e-5)


@pytest.mark.parametrize("combine_cls", [Cosinus, Gaussian])
def test_blend_recovers_the_source_in_low_precision(combine_cls):
    """A float16 blend returns the volume it was cut from, borders included.

    Each patch carries its SHARE of the weight, ``w / sum_k w``: a ratio of comparable quantities, so
    it stays in [0, 1]. The raw product underflows float16 at a tapered border (a Gaussian corner is
    ~1e-8 against a 6e-5 smallest normal), and flooring it there, as a weight accumulated in the blend
    dtype forces, leaves those voxels off by ~0.5.
    """
    shape, patch, overlap = [10, 12, 14], [6, 6, 6], 2
    full = torch.rand(2, *shape)
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = combine_cls()
    combine.set_patch_config(patch, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)
    for index, patch_slice in enumerate(slices):
        accumulator.add_layer(index, full[(slice(None), *patch_slice)].to(torch.float16))
    torch.testing.assert_close(accumulator.assemble().float(), full, rtol=0, atol=5e-3)


@pytest.mark.parametrize("combine_cls", [Mean, Cosinus, Gaussian])
@pytest.mark.parametrize(
    ("patch", "weighted_axes"),
    [([6, 12, 14], [0]), ([1, 12, 14], []), ([10, 12, 14], [])],
)
def test_an_axis_the_grid_does_not_tile_carries_no_share(combine_cls, patch, weighted_axes):
    """One grid position on an axis makes the patch the whole of the blend weight there, so its share
    is exactly one and the blend skips it: same values, one factor fewer. A grid that tiles a single
    pixel at a time, or nothing at all, leaves nothing to weight.
    """
    shape, overlap = [10, 12, 14], 2
    full = torch.rand(2, *shape)
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = combine_cls()
    axes = blend_axes(patch)
    combine.set_patch_config(axes, blend_overlap(overlap, axes))
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)
    for index, patch_slice in enumerate(slices):
        block = full[(slice(None), *patch_slice)]
        # The loader hands the patch over with its singleton axes dropped; the accumulator puts them back.
        tiled = [extent for extent in block.shape[1:] if extent > 1]
        accumulator.add_layer(index, block.reshape(block.shape[0], *tiled))

    # The share is keyed by the patch's own extent, and the blend asks for it at full rank.
    probe = torch.zeros(2, *[min(size, extent) for size, extent in zip(patch, shape, strict=True)])
    weighted = [dim for dim in range(3) if accumulator._share(dim, 0, probe) is not None]
    assert weighted == weighted_axes
    assert (accumulator._weight(probe, slices[0]) is not None) == bool(weighted_axes)
    torch.testing.assert_close(accumulator.assemble(), full, rtol=0, atol=1e-6)


# --------------------------------------------------------------------------------------
# Reassembly contract: per-axis overlap, arrival order, unweighted semantics
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("combine_cls", [Cosinus, Gaussian])
def test_anisotropic_overlap_reassembles_exactly(combine_cls):
    """A different overlap per axis still reconstructs the source.

    The window tapers over each axis's own overlap, so an axis that does not tile (overlap 0) must
    contribute a flat factor rather than the taper of its neighbours.
    """
    # 12=2x6, 14=6+8, 16=4+4+8: every patch is full patch_size (the model emits full-size patches)
    shape, patch, overlap = [12, 14, 16], [6, 8, 8], [0, 2, 4]
    full = torch.rand(2, *shape)
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = combine_cls()
    combine.set_patch_config(patch, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)
    for index, patch_slice in enumerate(slices):
        accumulator.add_layer(index, full[(slice(None), *patch_slice)])
    torch.testing.assert_close(accumulator.assemble(), full, rtol=0, atol=1e-5)


@pytest.mark.parametrize("combine_cls", [Mean, Cosinus, Gaussian])
def test_blend_does_not_depend_on_patch_arrival_order(combine_cls):
    """A weighted blend is a sum, so the assembled volume does not depend on the order patches arrive.

    Only the whole-volume accumulator: StreamingAccumulator requires non-decreasing starts by
    construction and rejects anything else.
    """
    shape, patch, overlap = [10, 10, 14], [6, 6, 6], 2  # exact tiling at step 4
    full = torch.rand(2, *shape)
    slices = get_patch_slices_from_shape(patch, shape, overlap)

    def assemble(order: list[int]) -> torch.Tensor:
        combine = combine_cls()
        combine.set_patch_config(patch, overlap)
        accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)
        for index in order:
            accumulator.add_layer(index, full[(slice(None), *slices[index])])
        return accumulator.assemble()

    forward = list(range(len(slices)))
    torch.testing.assert_close(assemble(forward), assemble(forward[::-1]), rtol=0, atol=1e-6)


def test_unweighted_overlap_is_last_write_wins():
    """Without a combine, an overlapped voxel keeps the LAST patch that covered it.

    Pinned because it is a choice, not a consequence: the winning patch may hold that voxel on its
    own border, with no context behind it, which is what shows up as a seam.
    """
    shape, patch, overlap = [8], [4], 2
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=None, batch=False)
    for index, _ in enumerate(slices):
        accumulator.add_layer(index, torch.full((1, 4), float(index)))
    out = accumulator.assemble()[0]
    # starts 0, 2, 4 -> the last patch covering each voxel wins, so the volume reads 0,0,1,1,2,2,2,2
    assert out.tolist() == [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]


def test_trim_selects_the_most_central_patch():
    """Trim keeps the patch that holds a voxel most centrally, not the last one that wrote it.

    Volume 8, patch 4, overlap 2 -> starts 0, 2, 4. The kept bands are [0,3), [3,5), [5,8): they tile
    the axis, the first and last open to the edge, and every interior voxel sits at least one row
    inside the patch it came from. Compare test_unweighted_overlap_is_last_write_wins.
    """
    slices = get_patch_slices_from_shape([4], [8], 2)
    combine = Trim()
    combine.set_patch_config([4], 2)
    accumulator = Accumulator(slices, [4], patch_combine=combine, batch=False)
    for index, _ in enumerate(slices):
        accumulator.add_layer(index, torch.full((1, 4), float(index)))
    assert accumulator.assemble()[0].tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0]


@pytest.mark.parametrize(
    "shape, patch, overlap",
    [
        ([10, 10, 14], [6, 6, 6], 2),  # every patch reaches full patch_size
        ([9, 11], [6, 6], 4),  # the last patch of each axis is truncated AND needs its tail opened
    ],
)
def test_trim_reassembles_exactly_and_keeps_values_discrete(shape, patch, overlap):
    """The kept bands tile every axis, so the weights sum to one: the volume comes back untouched.

    Values are never averaged, which is what lets a label map survive reassembly. A truncated last
    patch is what Trim is most fragile to: a weighting always has a strictly positive total, so a
    coverage gap only darkens a voxel, where a 0/1 selection leaves it unwritten.
    """
    labels = torch.randint(0, 5, (2, *shape)).float()
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = Trim()
    combine.set_patch_config(patch, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)
    for index, patch_slice in enumerate(slices):
        accumulator.add_layer(index, labels[(slice(None), *patch_slice)])
    out = accumulator.assemble()
    assert torch.equal(out, labels)
    assert torch.equal(out, out.round())


@pytest.mark.parametrize(
    "shape, patch, overlap",
    [
        ([8], [4], 2),  # 1-D, exact tiling
        ([10, 12, 14], [6, 6, 6], 2),  # 3-D, no axis divisible by the stride
        ([12, 14, 16], [6, 8, 8], [0, 2, 4]),  # a different overlap per axis, including none
        ([5, 14, 14], [8, 8, 8], 4),  # patch larger than the volume on axis 0
        ([16, 16], [8, 8], 0),  # no overlap at all
        ([10, 10], [10, 10], 2),  # a single patch covering everything
        ([9, 11], [4, 4], 3),  # odd overlap: the two halves must still abut
        ([9, 11], [6, 6], 4),  # truncated last patch whose tail opening is what closes the volume
    ],
)
def test_trim_kept_boxes_partition_the_volume(shape, patch, overlap):
    """Every voxel is written exactly once: no gap, no overlap.

    This is the property the selection path rests on: if the kept boxes tiled imperfectly, assembly
    would leave holes (never written) or race (written twice), and neither shows up as an error.
    """
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    combine = Trim()
    combine.set_patch_config(patch, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)

    hits = torch.zeros(shape, dtype=torch.int32)
    for patch_slice in accumulator.patch_slices:
        dest = [slice(s.start, min(s.stop, shape[d])) for d, s in enumerate(patch_slice)]
        box = accumulator._kept_box(patch_slice)
        hits[tuple(slice(d.start + b.start, d.start + b.stop) for d, b in zip(dest, box, strict=True))] += 1

    assert int(hits.min()) == 1, f"{int((hits == 0).sum())} voxel(s) written by no patch"
    assert int(hits.max()) == 1, f"{int((hits > 1).sum())} voxel(s) written by more than one patch"


@pytest.mark.parametrize("placement, last", [("pad", [12, 16]), ("end", [12, 14]), ("spread", [10, 14])])
def test_trim_kept_boxes_are_cached_per_axis_position_not_per_patch(placement, last):
    """A kept box is the product of one span per axis, so the cache holds one span per (axis,
    start): sum(n_d) entries for prod(n_d) patches, and the grid's starts are read off the slices
    once. Keyed per patch, every patch missed and each miss re-sorted the starts of every patch:
    O(P^2) over a case (15.6 s for 18,000 thin 2.5D patches, 16 ms here, measured).

    Each box keeps the voxels nearer its patch's centre than any other's (a tie to the later patch), however the
    placement sets the patches (``end``'s last one nearer its neighbour than the stride, ``spread``'s rounded
    steps): checked voxel by voxel.
    """
    shape, patch, overlap = [20, 22, 24], [8, 8, 8], 4
    slices = get_patch_slices_from_shape(patch, shape, overlap, placement=placement)
    combine = Trim()
    combine.set_patch_config(patch, overlap)
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False, placement=placement)

    starts = [sorted({s[dim].start for s in accumulator.patch_slices}) for dim in range(len(shape))]
    assert starts[1][-2:] == last  # 22 voxels: on the stride, moved back to end inside, or spread
    for dim, axis_starts in enumerate(starts):
        for voxel in range(shape[dim]):
            nearest = min(axis_starts, key=lambda start: (abs(voxel - start - (patch[dim] - 1) / 2), -start))
            kept = accumulator._kept_span(dim, nearest)
            assert kept.start <= voxel - nearest < kept.stop, (dim, voxel, nearest, kept)
    assert len(accumulator._kept) == sum(len(axis_starts) for axis_starts in starts) < len(slices)
    assert [list(positions) for positions in accumulator._positions()] == starts


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int16, torch.uint8, torch.uint16, torch.uint32])
def test_border_patches_pad_with_the_patch_minimum_kept_on_the_device(dtype):
    """Under ``pad_value=None`` a border patch pads with its own minimum (a uint8 map with zero).

    The minimum is filled from the 0-d device tensor, never read back through ``.item()``, which
    drained the CUDA stream once per padded patch: 37 of the 64 patches of a 100^3 case at 32^3,
    measured, and none now. The values are those of the ``.item()`` spelling to the bit, which is
    the oracle here (a padded patch keeps every band, on every axis that pads).
    """
    torch.manual_seed(0)
    shape = [7, 9, 10]
    data = torch.randn(2, *shape) * 40
    if dtype in (torch.uint16, torch.uint32):
        # torch has no min for these: a minimum above zero tells it from a zero pad.
        data = data.abs() + 100
    data = data.to(dtype)
    patch = DatasetPatch(patch_size=[4, 4, 4], overlap=0)
    assert patch.pad_value is None
    patch.load(shape)

    padded = 0
    for index in range(patch.get_size()):
        plan = patch.get_read_plan(list(data.shape), index, 0, True)
        window = data[plan.data_slices]
        pad_with = 0 if dtype is torch.uint8 else float(window.double().min().item())
        oracle = torch.nn.functional.pad(window, plan.constant_padding, "constant", pad_with)
        padded += any(plan.constant_padding)
        assert torch.equal(patch.get_data(data, index, 0, True), oracle)
    assert padded > 0


@pytest.mark.parametrize("sweep_axis", [0, 1, 2])
def test_streaming_accumulator_sweeps_any_axis(sweep_axis):
    """The window slides along the declared axis, and the volume comes back the same whichever it is.

    The window costs ``patch[axis] x (the other extents)``, so the axis is worth choosing rather than
    fixing: on an anisotropic volume the cheapest sweep can be several times smaller than axis 0. This
    pins that the machinery is axis-agnostic; picking the axis is a separate decision.
    """
    shape, patch, overlap = [10, 10, 14], [6, 6, 6], 2
    full = torch.rand(2, *shape)
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    # The grid is emitted with axis 0 outermost; a sweep along another axis needs that axis outermost.
    rest = [axis for axis in range(3) if axis != sweep_axis]
    ordered = sorted(slices, key=lambda sl: tuple(sl[axis].start for axis in (sweep_axis, *rest)))

    combine = Cosinus()
    combine.set_patch_config(patch, overlap)
    accumulator = StreamingAccumulator(ordered, patch, patch_combine=combine, batch=False, sweep_axis=sweep_axis)
    assert accumulator.footprint_shape[sweep_axis] == 6  # the window, not the extent
    assert accumulator.footprint_shape == [6 if a == sweep_axis else shape[a] for a in range(3)]

    out = torch.zeros(2, *shape)
    finalized = []
    for index, patch_slice in enumerate(ordered):
        finalized += accumulator.add_layer(index, full[(slice(None), *patch_slice)])
    finalized += accumulator.finalize()
    for region, slab in finalized:
        destination = [slice(None)] * 3
        destination[sweep_axis] = region
        out[(slice(None), *destination)] = slab
    torch.testing.assert_close(out, full, rtol=0, atol=1e-5)


@pytest.mark.parametrize("sweep_axis", [0, 1, 2])
def test_patch_grid_orders_by_the_sweep_axis(sweep_axis):
    """The grid holds the same patches whatever the sweep axis; only the order changes.

    The order is what the reassembly window relies on: it slides along that axis, so starts on it must
    never decrease. Emitting a different SET of patches would silently change what is predicted, which
    is why the set is asserted and not just the ordering.
    """
    shape, patch, overlap = [10, 12, 14], [6, 6, 6], 2
    reference = get_patch_slices_from_shape(patch, shape, overlap)
    ordered = get_patch_slices_from_shape(patch, shape, overlap, sweep_axis=sweep_axis)

    assert sorted(map(str, ordered)) == sorted(map(str, reference)), "the grid itself must not change"
    starts = [patch_slice[sweep_axis].start for patch_slice in ordered]
    assert starts == sorted(starts), f"starts on axis {sweep_axis} must not decrease: {starts}"
    if sweep_axis == 0:
        assert ordered == reference, "axis 0 must reproduce the historical order exactly"


@pytest.mark.parametrize(
    "shape, patch, expected",
    [
        ([256, 512, 640], [128, 128, 128], 2),  # the patch divides the last axis most
        ([295, 259, 219], [96, 128, 160], 0),  # axis 0 is already the cheapest here
        ([64, 64, 64], [32, 32, 32], 0),  # a tie falls back to the first axis
        ([100, 20, 20], [10, 20, 20], 0),  # an axis the patch spans whole is the worst sweep
        ([100, 40, 20], [0, 20, 20], 1),  # a free axis spans the extent, so it never wins
    ],
)
def test_best_sweep_axis_is_the_smallest_window(shape, patch, expected):
    """The window costs ``min(patch, extent) x the other extents``; the axis is picked to minimise it.

    Not a preference: on a 256x512x640 volume it is the difference between holding 0.47 GiB and 0.19,
    for the same patches read in the same total time.
    """
    assert best_sweep_axis(patch, shape) == expected
    windows = [
        min(patch[axis] or shape[axis], shape[axis]) * math.prod(shape[d] for d in range(3) if d != axis)
        for axis in range(3)
    ]
    assert windows[best_sweep_axis(patch, shape)] == min(windows)


# DatasetManager construction, one augmentation draw per case, shared by every group
# --------------------------------------------------------------------------------------


def test_two_groups_share_one_construction_draw(streaming_dataset_stub) -> None:
    """Building the label group's manager must reuse the image group's draw, not redraw over it.

    A quarter Rotate transposes per-copy extents, so a per-group redraw leaves the two groups with
    different copy grids: crashing the streamed read of the stale grid's last patch.
    """
    volume = np.zeros((1, 6, 8, 10), dtype=np.float32)
    for seed in range(10):
        torch.manual_seed(seed)
        augmentations = DataAugmentationsList(nb=2, data_augmentations={})
        rotate = Rotate(is_quarter=True)
        rotate.load(1.0)
        augmentations.data_augmentations = [rotate]
        image_manager, label_manager = (
            DatasetManager(
                index=0,
                group_src=group,
                group_dest=group,
                name="CASE_000",
                dataset=cast(Dataset, streaming_dataset_stub(volume)),
                patch=DatasetPatch([4, 4, 4]),
                transforms=[],
                data_augmentations_list=[augmentations],
            )
            for group in ("CT", "SEG")
        )
        assert image_manager.shapes == label_manager.shapes, f"seed {seed}"


def test_chain_device_is_opt_in_and_cpu_is_a_no_op(streaming_dataset_stub) -> None:
    """This same machinery loads training cases inside DataLoader workers: only an explicit
    non-CPU device handed to materialize() may ever move the chain."""
    volume = np.zeros((1, 4, 6, 8), dtype=np.float32)
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, streaming_dataset_stub(volume)),
        patch=None,
        transforms=[],
        data_augmentations_list=[],
    )
    assert manager._chain_device is None
    CaseMaterializer(manager).materialize(rewrite=True, device=torch.device("cpu"))
    assert manager._chain_device is None


def test_chain_device_lives_only_for_the_materialize_call(streaming_dataset_stub, monkeypatch) -> None:
    """The rank's device routes the chain during the call only: one that outlived it would move a
    later get_data() onto CUDA inside a DataLoader worker."""
    volume = np.zeros((1, 4, 6, 8), dtype=np.float32)
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, streaming_dataset_stub(volume)),
        patch=None,
        transforms=[],
        data_augmentations_list=[],
    )
    seen: list[torch.device | None] = []
    original = manager._stream_ready

    def spy(*args, **kwargs):
        seen.append(manager._chain_device)
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "_stream_ready", spy)
    CaseMaterializer(manager).materialize(rewrite=True, device=torch.device("cuda", 0))
    assert seen == [torch.device("cuda", 0)]
    assert manager._chain_device is None


# --------------------------------------------------------------------------------------
# Patch pickling: a rank cuts the grids, it is not shipped them
# --------------------------------------------------------------------------------------


def _multi_copy_patch(patch_size: list[int], shapes: list[list[int]]) -> DatasetPatch:
    """A patch loaded for one copy per shape, carrying the flags its cut and its reads depend on."""
    patch = DatasetPatch(patch_size=list(patch_size))
    patch.pad_to_patch = False
    patch.halo = 3
    patch.free_axis_multiple = [8, 8, 8]
    for a, shape in enumerate(shapes):
        patch.load(shape, a)
    return patch


def test_a_pickled_patch_does_not_carry_its_grids() -> None:
    """mp.spawn pickles the configured object with every manager's patch, and the per-case grids
    dominated those bytes: 100 synthetic cases of 2048 patches shipped 3.69 MB, 47 kB once the cuts
    stay home (32 patches each: 139 kB -> 47 kB)."""
    patch = _multi_copy_patch([16, 16, 16], [[64, 64, 64]])

    assert len(pickle.dumps(patch)) < len(pickle.dumps(patch.get_patch_slices(0)))


@pytest.mark.parametrize(
    "patch_size, pinned",
    [
        ([16, 16, 16], None),
        ([0, 16, 16], None),
        ([1, 8, 8], None),
        ([0, 16, 16], [40, 16, 16]),  # an OOM re-plan pinned the declared free axis in place
    ],
)
def test_an_unpickled_patch_cuts_back_the_same_grids(patch_size, pinned) -> None:
    """The rebuilt grid is the shipped grid: same slices in the same order, same sweep axis, same
    reads. The cut is a pure function of the recorded shape and the configuration, so every input
    it reads must survive the pickle: the halo and ``pad_to_patch`` a reducing consumer sets, the
    model's free-axis multiple, and the DECLARED free axis a restart's concretization erases from
    ``patch_size`` (without it the axis falls back to the fixed-patch remainder overlap)."""
    shapes = [[40, 48, 56], [48, 40, 56], [56, 48, 40]]
    patch = _multi_copy_patch(patch_size, shapes)
    if pinned is not None:
        patch.patch_size[:] = pinned
        for a, shape in enumerate(shapes):
            patch.load(shape, a)
    reference = {a: (patch.get_sweep_axis(a), patch.get_patch_slices(a)) for a in range(len(shapes))}

    restored = pickle.loads(pickle.dumps(patch))

    assert restored._grids == {}, "the cuts must not travel"
    assert (restored.pad_to_patch, restored.halo, restored.free_axis_multiple) == (False, 3, [8, 8, 8])
    assert restored._declared_free_axis == patch._declared_free_axis
    for a, shape in enumerate(shapes):
        assert (restored.get_sweep_axis(a), restored.get_patch_slices(a)) == reference[a]
        assert restored.get_size(a) == patch.get_size(a)
        indices = range(patch.get_size(a))
        assert [restored.read_slices(a, i, shape) for i in indices] == [patch.read_slices(a, i, shape) for i in indices]
        assert [restored.core_in_read(a, i) for i in indices] == [patch.core_in_read(a, i) for i in indices]


def test_reloading_a_copy_recuts_its_grid() -> None:
    """``load`` is the only thing that changes a copy's grid, so a second call must not hand back
    the first one's cut (a model patch re-loads per forward, on the shape it is given)."""
    patch = _multi_copy_patch([16, 16, 16], [[64, 64, 64]])
    first = patch.get_patch_slices(0)

    patch.load([32, 32, 32], 0)

    assert patch.get_patch_slices(0) != first
    assert patch.get_patch_slices(0) == _multi_copy_patch([16, 16, 16], [[32, 32, 32]]).get_patch_slices(0)


def test_a_pickled_manager_hands_every_copy_the_grid_it_was_counted_on(streaming_dataset_stub) -> None:
    """The loader mapping shipped to a rank is ``(case, copy, patch)`` triples counted on the
    parent's grids: a rank that cut different ones would index patches that are not there.

    A quarter ``Rotate`` transposes per-copy extents, so the copies are cut on three different
    grids and a shape confused between them shows up at once.
    """
    torch.manual_seed(0)
    augmentations = DataAugmentationsList(nb=2, data_augmentations={})
    rotate = Rotate(is_quarter=True)
    rotate.load(1.0)
    augmentations.data_augmentations = [rotate]
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, streaming_dataset_stub(np.zeros((1, 6, 8, 10), dtype=np.float32))),
        patch=DatasetPatch([4, 4, 4]),
        transforms=[],
        data_augmentations_list=[augmentations],
    )
    copies = range(len(manager.shapes))
    reference = {a: (manager.patch.get_sweep_axis(a), manager.patch.get_patch_slices(a)) for a in copies}

    restored = pickle.loads(pickle.dumps(manager))

    assert restored.shapes == manager.shapes
    for a in copies:
        assert (restored.patch.get_sweep_axis(a), restored.patch.get_patch_slices(a)) == reference[a]


@pytest.mark.parametrize(
    "shape, patch, overlap",
    [
        ([13], [6], 4),  # five patches, the last padded past the volume by three
        ([9, 11], [6, 6], 4),  # the last patch of each axis truncated
        ([13, 7, 9], [6, 4, 4], [4, 2, 2]),
    ],
)
def test_trim_streams_a_padded_final_patch_like_the_whole_volume(shape, patch, overlap):
    """The kept run of a padded final patch may end in the padding, past the volume. The whole
    volume buffer clips that implicitly; the streaming window, wider than the volume's tail, clips
    it too, or it writes a [1, 4] destination from a [3] source and fails at the last patch."""
    labels = torch.randint(0, 5, (2, *shape)).float()
    slices = get_patch_slices_from_shape(patch, shape, overlap)
    patches = _padded_patches(labels, slices, patch)

    def _trim():
        combine = Trim()
        combine.set_patch_config(patch, overlap)
        return combine

    whole = Accumulator(slices, patch, patch_combine=_trim(), batch=False)
    streaming = StreamingAccumulator(slices, patch, patch_combine=_trim(), batch=False)
    slabs = []
    for index, tensor in enumerate(patches):
        whole.add_layer(index, tensor.clone())
        slabs += streaming.add_layer(index, tensor.clone())
    slabs += streaming.finalize()

    assert torch.equal(whole.assemble(), labels)
    assert torch.equal(torch.cat([tensor for _, tensor in slabs], dim=1), labels)


# --------------------------------------------------------------------------------------
# Placement: on the stride (default), the last window moved back to the end, windows spread evenly
# --------------------------------------------------------------------------------------


def _end_starts(extent: int, patch: int, overlap: float) -> list[int]:
    """The ``end`` placement's window starts on one axis, written independently: the truncated step
    ``int(patch * (1 - overlap))``, as many windows as reach the end of the axis padded up to the patch, the last one
    moved back to end on it."""
    extent = max(extent, patch)
    interval = patch if patch == extent else max(int(patch * (1 - overlap)), 1)
    count = next(d for d in range(math.ceil(extent / interval)) if d * interval + patch >= extent) + 1
    return [d * interval - max(d * interval + patch - extent, 0) for d in range(count)]


def _importance_map(patch: list[int], sigma_scale: float = 0.125) -> torch.Tensor:
    """A Gaussian importance map written independently: per axis ``exp(-x ** 2 / (2 * sigma ** 2))`` about the
    centre, ``sigma`` being ``size * sigma_scale``, their outer product floored at its own minimum or ``1e-3``,
    whichever is larger."""
    sigmas = [size * sigma_scale for size in patch]
    importance_map = torch.ones(())
    for i, size in enumerate(patch):
        x = torch.arange(start=-(size - 1) / 2.0, end=(size - 1) / 2.0 + 1, dtype=torch.float)
        x = torch.exp(x**2 / (-2 * sigmas[i] ** 2))
        importance_map = importance_map.unsqueeze(-1) * x[(None,) * i] if i > 0 else x
    min_non_zero = max(torch.min(importance_map).item(), 1e-3)
    return torch.clamp_(importance_map.to(torch.float), min=min_non_zero)


@pytest.mark.parametrize(
    "extent, starts",
    [(154, [0, 58]), (247, [0, 72, 144, 151]), (96, [0]), (78, [0]), (168, [0, 72])],
)
def test_the_end_placement_s_last_window_ends_on_the_last_voxel(extent, starts):
    """Windows of 96 at overlap 0.25 on an axis 154 voxels long start at 0 and 58 under ``placement: end``: the
    last one ends on the volume's last voxel. The default keeps it on the stride."""
    assert _end_starts(extent, 96, 0.25) == starts
    slices = get_patch_slices_from_shape([96], [extent], 0.25, placement="end")
    assert [s[0].start for s in slices] == starts
    if extent == 154:
        assert [s[0].start for s in get_patch_slices_from_shape([96], [extent], 0.25)] == [0, 72]


def _spread_steps(image_size, tile_size, tile_step_size):
    """The ``spread`` placement's window starts, written independently: on each axis the fewest windows the step
    ``tile_size * tile_step_size`` covers it with, spread evenly from the first voxel to the last."""
    assert [i >= j for i, j in zip(image_size, tile_size, strict=True)], (
        "image size must be as large or larger than patch_size"
    )
    assert 0 < tile_step_size <= 1, "step_size must be larger than 0 and smaller or equal to 1"

    # our step width is patch_size*step_size at most, but can be narrower. For example if we have image size of
    # 110, patch size of 64 and step_size of 0.5, then we want to make 3 steps starting at coordinate 0, 23, 46
    target_step_sizes_in_voxels = [i * tile_step_size for i in tile_size]

    num_steps = [
        int(np.ceil((i - k) / j)) + 1
        for i, j, k in zip(image_size, target_step_sizes_in_voxels, tile_size, strict=True)
    ]

    steps = []
    for dim in range(len(tile_size)):
        # the highest step value for this dimension is
        max_step_value = image_size[dim] - tile_size[dim]
        if num_steps[dim] > 1:
            actual_step_size = max_step_value / (num_steps[dim] - 1)
        else:
            actual_step_size = 99999999999  # does not matter because there is only one step at 0

        steps_here = [int(np.round(actual_step_size * i)) for i in range(num_steps[dim])]

        steps.append(steps_here)

    return steps


@pytest.mark.parametrize("tile_step_size", [0.5, 0.75, 0.25])
def test_spread_places_the_windows_evenly_from_the_first_voxel_to_the_last(tile_step_size):
    """``placement: spread`` with ``overlap`` the fraction ``1 - tile_step_size`` starts every window where the
    reference does, on every axis from shorter than the patch (padded up to one patch) to many patches, a multiple of
    the step among them."""
    checked = 0
    for patch in range(4, 132, 4):
        for extent in [*range(1, 3 * patch + 2), 5 * patch, 7 * patch + 1]:
            expected = _spread_steps([max(extent, patch)], [patch], tile_step_size)[0]
            slices = get_patch_slices_from_shape([patch], [extent], 1 - tile_step_size, placement="spread")
            assert [s[0].start for s in slices] == expected, (patch, extent)
            assert [s[0].stop for s in slices] == [min(start + patch, extent) for start in expected]
            checked += 1
    assert checked > 5000
    # 110 voxels, a patch of 64, step 0.5.
    assert [s[0].start for s in get_patch_slices_from_shape([64], [110], 0.5, placement="spread")] == [0, 23, 46]


@pytest.mark.parametrize("combine_cls", [Mean, Gaussian])
def test_spread_places_a_window_once_where_two_starts_round_together(combine_cls):
    """A step under a voxel (a patch of 4 at overlap 0.9) rounds the starts onto one another, 0, 0, 1, 1: each
    window is placed once, so a blend sees it once (the accumulator counts a start once in its total weight; placed
    twice, an all-ones prediction came out all twos)."""
    slices = get_patch_slices_from_shape([4], [5], 0.9, placement="spread")
    assert [s[0].start for s in slices] == [0, 1]
    combine = combine_cls()
    combine.set_patch_config([4], blend_overlap(0.9, [4]))
    accumulator = Accumulator(slices, [4], combine, batch=False, placement="spread")
    for index in range(len(slices)):
        accumulator.add_layer(index, torch.ones(1, 4))
    torch.testing.assert_close(accumulator.assemble(), torch.ones(1, 5), rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "placement, starts",
    [("pad", [0, 64, 128, 192]), ("end", [0, 64, 128, 172]), ("spread", [0, 57, 115, 172])],
)
def test_each_placement_starts_its_windows(placement, starts):
    """An axis of 300 under a patch of 128, overlap 64: on the stride with the last cut at 300 (the default), the last moved back to end on voxel 299, or four spread evenly."""
    slices = get_patch_slices_from_shape([128], [300], 64, placement=placement)
    assert [s[0].start for s in slices] == starts
    assert [s[0].stop for s in slices] == [min(start + 128, 300) for start in starts]


def test_a_placed_grid_counts_on_the_unrounded_step_and_defaults_to_twenty_percent():
    """``spread`` counts its windows on the fractional step (3.75 voxels here, not 4); ``end`` and ``spread``
    take the documented 20% when ``overlap`` is unset, ``pad`` keeps its remainder rule."""
    starts = [s[0].start for s in get_patch_slices_from_shape([5], [17], 0.25, placement="spread")]
    assert starts == [0, 3, 6, 9, 12]
    # A step of 0.2: the float error of 10 * (1 - 0.8) adds no window.
    starts = [s[0].start for s in get_patch_slices_from_shape([10], [20], 0.8, placement="spread")]
    assert starts == [0, 2, 4, 6, 8, 10]
    # A stride truly short of 2 still takes the extra window the ceiling takes.
    assert len(get_patch_slices_from_shape([10], [20], 0.800000000008, placement="spread")) == 7
    end = [s[0].start for s in get_patch_slices_from_shape([128], [350], None, placement="end")]
    assert end == [0, 102, 204, 222]  # the truncated step int(128 * 0.8)
    with pytest.raises(ConfigError, match="unknown placement 'mona'"):
        DatasetPatch(patch_size=[4, 4], placement="mona")


def test_a_patch_places_on_the_stride_unless_told_and_carries_its_placement(streaming_dataset_stub):
    """``pad`` is the default of both patch configs, and the manager's per-case copy keeps a declared placement."""
    assert DatasetPatch().placement == "pad" and ModelPatch().placement == "pad"
    patch = DatasetPatch(patch_size=[4, 128], overlap=[0, 64], placement="spread")
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, streaming_dataset_stub(np.zeros((1, 4, 300), dtype=np.float32))),
        patch=patch,
        transforms=[],
        data_augmentations_list=[],
    )
    assert manager.patch is not patch and manager.patch.placement == "spread"
    assert [s[1].start for s in manager.patch.get_patch_slices()] == [0, 57, 115, 172]


@pytest.mark.parametrize("combine_cls", [Gaussian, GaussianFloat16])
def test_a_mirrored_copy_is_cut_on_the_case_s_windows_mirrored(streaming_dataset_stub, monkeypatch, combine_cls):
    """Under ``spread``, a copy ``Flip`` mirrors gives what mirroring each window gives, where the padding is odd (11
    voxels under a patch of 16) and the starts round to one side (0, 4 and 7 on 17 voxels): the network, which weighs
    a pixel by its place in the window, reads the same windows, and each answer keeps its blend weight."""
    monkeypatch.setenv("KONFAI_STATE", "PREDICTION")
    copies = DataAugmentationsList(nb=3, data_augmentations={})
    flip = Flip(f_prob=[1, 1])
    flip.load(1.0)
    copies.data_augmentations = [flip]
    volume = torch.randn(1, 11, 17)
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, streaming_dataset_stub(volume.numpy())),
        patch=DatasetPatch(patch_size=[16, 10], overlap=0.5, pad_value=0, placement="spread"),
        transforms=[],
        data_augmentations_list=[copies],
    )
    patch, combine = manager.patch, combine_cls()
    combine.set_patch_config([16, 10], blend_overlap(0.5, [16, 10]))
    ramp = torch.arange(160.0).reshape(1, 16, 10) / 160

    def blended(source: torch.Tensor, a: int, network) -> torch.Tensor:
        accumulator = Accumulator(
            patch.get_patch_slices(a), [16, 10], combine, batch=False, placement="spread", mirrored=patch.mirrored(a)
        )
        for index in range(patch.get_size(a)):
            accumulator.add_layer(index, network(patch.get_data(source, index, a, True)))
        return accumulator.assemble()

    assert [patch.mirrored(a) for a in range(4)] == [(), (0,), (1,), (0, 1)]
    for a, dims in enumerate([[1], [2], [1, 2]], start=1):
        copy = blended(volume.flip(dims), a, lambda window: window * ramp).flip(dims)
        windows = blended(volume, 0, lambda window, dims=dims: (window.flip(dims) * ramp).flip(dims))
        torch.testing.assert_close(copy, windows, rtol=0, atol=1e-2 if combine_cls is GaussianFloat16 else 1e-6)


def test_the_axes_a_copy_mirrors_follow_a_swap_and_leave_out_a_draw_of_another_group(streaming_dataset_stub):
    """A mirror along the first axis, then a swap of the first two: the windows are mirrored along the second. A draw
    kept to another group mirrors none of this one's."""
    for group, want in (("CT", (1,)), ("MASK", ())):
        copies = DataAugmentationsList(nb=1, data_augmentations={})
        flip, swap = Flip(f_prob=[1, 0, 0]), Permute(prob_permute=[1, 0])
        flip.load(1.0)
        swap.load(1.0)
        flip.groups = ["CT"]
        copies.data_augmentations = [flip, swap]
        manager = DatasetManager(
            index=0,
            group_src="CT",
            group_dest=group,
            name="CASE_000",
            dataset=cast(Dataset, streaming_dataset_stub(np.zeros((1, 5, 6, 7), dtype=np.float32))),
            patch=DatasetPatch(patch_size=[4, 4, 4], overlap=0.5, placement="spread"),
            transforms=[],
            data_augmentations_list=[copies],
        )
        assert manager.shapes[1] == [6, 5, 7]
        assert manager.patch.mirrored(1) == want


@pytest.mark.parametrize(
    ("after", "want"),
    [(transform.TensorCast("float32"), (2,)), (transform.Permute("1|0|2"), ()), (transform.Squeeze(dim=1), ())],
)
def test_an_expanded_copy_past_a_transform_that_changes_its_grid_mirrors_the_case_no_more(
    streaming_dataset_stub, after, want
):
    flip = Flip(f_prob=[0, 0, 1])
    flip.load(1.0)
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE_000",
        dataset=cast(Dataset, streaming_dataset_stub(np.zeros((1, 1, 11, 17), dtype=np.float32))),
        patch=DatasetPatch(
            patch_size=[10] * (2 if isinstance(after, transform.Squeeze) else 3), overlap=0.5, placement="spread"
        ),
        transforms=[transform.Expand(nb=1), flip, after],
        data_augmentations_list=[],
    )
    assert manager.patch.mirrored(1) == want
    assert manager.patch.get_patch_slices(1)


@pytest.mark.parametrize("placement", ["end", "spread"])
def test_a_reduction_refuses_windows_that_overlap(placement):
    """A reduction's slots must not overlap: only ``pad`` keeps them disjoint at the volume's end."""
    patch = DatasetPatch(patch_size=[96], overlap=0, placement=placement)
    patch.pad_to_patch = False
    patch.load([154])
    with pytest.raises(ConfigError, match="cannot be placed"):
        patch.get_patch_slices()


def test_the_default_pads_after_the_volume():
    """On the stride, a patch past the volume is padded after it, as before ``placement`` existed; ``end`` and
    ``spread`` centre an axis shorter than the patch."""
    volume = torch.randn(1, 12, 7)
    for placement, padding in (("pad", (0, 5, 0, 2)), ("end", (2, 3, 0, 0)), ("spread", (2, 3, 0, 0))):
        patch = DatasetPatch(patch_size=[8, 12], overlap=0.25, placement=placement)
        patch.load([12, 7])
        last = patch.get_size() - 1
        assert patch.get_read_plan(list(volume.shape), last, 0, True).constant_padding == padding, placement


@pytest.mark.parametrize("placement", ["pad", "end", "spread"])
@pytest.mark.parametrize(("shape", "window"), [([5, 6, 7], [8, 12]), ([5, 8, 17], [8, 20]), ([5, 13, 3], [16, 12])])
def test_a_free_axis_is_padded_as_a_patch_of_min_size_pads_it(placement, shape, window):
    """The slice is read whole and never smaller than ``min_size``, both rounded to the network's multiple: what a
    patch of that window reads, stack of neighbors and padding included."""
    volume = torch.randn(1, *shape)
    free = DatasetPatch([1, 0, 0], pad_value=-2, extend_slice=2, placement=placement, min_size=[1, 8, 10])
    free.free_axis_multiple = [4, 4]
    fixed = DatasetPatch([1, *window], pad_value=-2, extend_slice=2, placement=placement)
    for patch in (free, fixed):
        patch.load(shape)
    assert free.get_size() == fixed.get_size() == shape[0]
    for index in range(shape[0]):
        assert torch.equal(free.get_data(volume, index, 0, True), fixed.get_data(volume, index, 0, True))


@pytest.mark.parametrize(
    ("patch_size", "min_size"), [([1, 0, 0], [288, 288]), ([1, 96, 0], [1, 288, 288]), ([], [8, 8])]
)
def test_a_min_size_that_fits_no_free_axis_is_refused(patch_size, min_size):
    with pytest.raises(ConfigError, match="min_size"):
        DatasetPatch(patch_size, min_size=min_size)


@pytest.mark.parametrize("placement", ["pad", "end", "spread"])
@pytest.mark.parametrize("combine_cls", [None, Trim, Mean, Cosinus, Gaussian])
def test_each_placement_streams_as_it_assembles_whole(placement, combine_cls):
    """Whatever the placement, the patches read off a volume reassemble it, whole and slab by slab alike."""
    torch.manual_seed(0)
    shape, size, overlap = [21, 6, 17], [8, 8, 8], 4
    volume = torch.randn(2, *shape)
    patch = DatasetPatch(patch_size=size, overlap=overlap, placement=placement)
    patch.load(shape)

    slices = patch.get_patch_slices()
    whole = Accumulator(slices, size, _combine(combine_cls, size, overlap), batch=False, placement=placement)
    streaming = StreamingAccumulator(
        slices, size, _combine(combine_cls, size, overlap), batch=False, placement=placement
    )
    slabs = []
    for index in range(patch.get_size()):
        data = patch.get_data(volume, index, 0, True)
        assert list(data.shape[1:]) == size
        whole.add_layer(index, data.clone())
        slabs += streaming.add_layer(index, data.clone())
    slabs += streaming.finalize()

    assembled = whole.assemble()
    torch.testing.assert_close(assembled, volume, rtol=0, atol=1e-5)
    torch.testing.assert_close(torch.cat([tensor for _, tensor in slabs], dim=1), assembled, rtol=0, atol=0)


def test_a_short_axis_is_padded_on_both_sides_with_its_edge():
    """Under ``placement: end``, an axis shorter than the window is padded half before (the floor), half after,
    here with the edge voxel; the accumulator crops the same middle back out."""
    volume = torch.randn(1, 12, 7)
    patch = DatasetPatch(patch_size=[8, 12], overlap=0.25, pad_value="edge", placement="end")
    patch.load([12, 7])
    assert [s[0].start for s in patch.get_patch_slices()] == [0, 4]
    plan = patch.get_read_plan(list(volume.shape), 0, 0, True)
    assert plan.constant_padding == (2, 3, 0, 0)
    padded = patch.get_data(volume, 0, 0, True)
    assert torch.equal(padded, torch.nn.functional.pad(volume[:, 0:8], (2, 3), "replicate"))

    accumulator = Accumulator(patch.get_patch_slices(), [8, 12], None, batch=False, placement="end")
    for index in range(patch.get_size()):
        accumulator.add_layer(index, patch.get_data(volume, index, 0, True))
    assert torch.equal(accumulator.assemble(), volume)


@pytest.mark.parametrize(
    "size, shape, overlap, sweep",
    [
        ([8, 8, 8], [21, 17, 6], 0.25, 0),
        ([8, 8, 8], [16, 30, 11], 0.25, 0),
        ([8, 8, 8], [16, 30, 11], 0.0, 0),
        ([8, 6, 4], [19, 17, 11], [0.75, 0.25, 0.5], 1),  # another overlap and another sweep axis
        ([8, 8], [21, 17], [0.0, 0.75], 1),  # 2-D
        ([8, 8], [5, 30], 0.5, 0),  # one row of patches, longer than the case
        ([8, 8], [5, 6], 0.5, 0),  # one patch, longer than the case on both axes
    ],
)
def test_a_gaussian_blends_as_a_sliding_window_inference(size, shape, overlap, sweep):
    """Under ``placement: end``, ``Gaussian`` reassembles the patches as a sliding-window inference does: each patch
    weighted by the importance map clamped at 1e-3, divided by the sum of the maps covering the voxel, an axis shorter
    than the window padded on both sides and cropped back. At ``overlap: 0`` too: the last window, moved back, overlaps
    its neighbour, and the map weighs that band as any other."""
    torch.manual_seed(0)
    overlaps = overlap if isinstance(overlap, list) else [overlap] * len(size)
    starts = [_end_starts(*axis) for axis in zip(shape, size, overlaps, strict=True)]
    outputs = {start: torch.randn(2, *size) for start in itertools.product(*starts)}

    padded = [max(extent, p) for extent, p in zip(shape, size, strict=True)]
    importance = _importance_map(size)
    total, weight = torch.zeros(2, *padded), torch.zeros(1, *padded)
    for start, output in outputs.items():
        window = tuple(slice(s, s + p) for s, p in zip(start, size, strict=True))
        total[(slice(None), *window)] += importance * output
        weight[(slice(None), *window)] += importance
    crop = tuple(slice((p - e) // 2, (p - e) // 2 + e) for p, e in zip(padded, shape, strict=True))
    reference = (total / weight)[(slice(None), *crop)]

    slices = get_patch_slices_from_shape(size, shape, overlap, sweep_axis=sweep, placement="end")
    gaussian = Gaussian()
    gaussian.set_patch_config(size, blend_overlap(overlap, size))
    accumulator = Accumulator(slices, size, gaussian, batch=False, sweep_axis=sweep, placement="end")
    for index, patch_slice in enumerate(slices):
        accumulator.add_layer(index, outputs[tuple(s.start for s in patch_slice)].clone())
    torch.testing.assert_close(accumulator.assemble(), reference, rtol=1e-5, atol=1e-5)


def test_a_pad_value_spelled_as_a_word_must_be_edge():
    """``edge`` is the one word ``pad_value`` takes; a typo is refused rather than padded with nothing."""
    with pytest.raises(ConfigError, match="unknown pad_value 'replicate'"):
        DatasetPatch(patch_size=[8, 8], pad_value="replicate")


@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.uint8, torch.bool])
def test_an_edge_pad_repeats_the_edge_voxel_of_any_dtype(dtype):
    """``pad_value: edge`` pads a label map or a mask with its edge voxel too, not with 0 or its minimum: after the
    volume on the stride, on both sides of it under ``end``."""
    volume = torch.randint(0, 3, (1, 5, 6)).to(dtype)
    for placement, index in (("pad", [0, 1, 2, 3, 4, 4, 4, 4]), ("end", [0, 0, 1, 2, 3, 4, 4, 4])):
        patch = DatasetPatch(patch_size=[8, 6], pad_value="edge", placement=placement)
        patch.load([5, 6])
        assert torch.equal(patch.get_data(volume, 0, 0, True), volume[:, index])


def test_gaussian_float16_sums_and_divides_in_float16_whole_and_streamed() -> None:
    scipy_ndimage = pytest.importorskip("scipy.ndimage")
    from konfai.data.patching import GaussianFloat16
    from konfai.data.patching.accumulate import Accumulator, StreamingAccumulator
    from konfai.utils.utils import get_patch_slices_from_shape

    shape, patch = [9, 12, 7], [4, 6, 5]
    grid = get_patch_slices_from_shape(patch, shape, [2, 3, 2], placement="spread")
    patches = [40 * torch.rand(1, 3, *patch, generator=torch.Generator().manual_seed(i)) for i in range(len(grid))]
    # The window and its float16 sums, written out by hand: what the accumulators must write.
    impulse = np.zeros(patch)
    impulse[tuple(size // 2 for size in patch)] = 1
    window = scipy_ndimage.gaussian_filter(impulse, [size / 8 for size in patch], 0, mode="constant", cval=0)
    window = torch.from_numpy(window / window.max() * 10).to(torch.float16)
    window[window == 0] = window[window != 0].min()
    logits, counts = torch.zeros(3, *shape, dtype=torch.half), torch.zeros(shape, dtype=torch.half)
    for piece, cut in zip(patches, grid, strict=True):
        logits[(slice(None), *cut)] += piece[0] * window
        counts[cut] += window
    expected = torch.div(logits, counts)

    combine = GaussianFloat16()
    combine.set_patch_config(patch, [2, 3, 2])
    whole = Accumulator(grid, patch, combine, batch=True)
    for index, piece in enumerate(patches):
        whole.add_layer(index, piece)
    written = whole.assemble()
    assert written.dtype == torch.float16
    assert torch.equal(written[0], expected)

    streamed = StreamingAccumulator(grid, patch, combine)
    rows = []
    for index, piece in enumerate(patches):
        rows += [slab for _, slab in streamed.add_layer(index, piece)]
    rows += [slab for _, slab in streamed.finalize()]
    assert torch.equal(torch.cat(rows, dim=2)[0], expected)


def test_an_apps_own_fold_keeps_what_it_returns_and_writes_what_it_leaves() -> None:
    # A class of an app's module, as its configuration names one by classpath: no accumulator method overridden.
    from konfai.data.patching import Fold
    from konfai.data.patching.accumulate import Accumulator, StreamingAccumulator
    from konfai.utils.utils import get_patch_slices_from_shape

    class Highest(Fold):
        """Each voxel keeps the patch whose first channel is highest, and writes its second."""

        def fold(self, held: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
            return torch.where(patch[:1] > held[:1], patch, held)

        def leave(self, held: torch.Tensor) -> torch.Tensor:
            return held[1:]

    shape, patch = [9, 12, 7], [4, 6, 5]
    grid = get_patch_slices_from_shape(patch, shape, [2, 3, 2], placement="spread")
    generator = torch.Generator().manual_seed(0)
    patches = [torch.rand(2, *patch, generator=generator) for _ in grid]
    score, value = torch.zeros(shape), torch.zeros(shape)
    for piece, cut in zip(patches, grid, strict=True):
        value[cut] = torch.where(piece[0] > score[cut], piece[1], value[cut])
        score[cut] = torch.maximum(score[cut], piece[0])

    whole = Accumulator(grid, patch, Highest(), batch=False)
    streamed = StreamingAccumulator(grid, patch, Highest(), batch=False)
    rows = []
    for index, piece in enumerate(patches):
        whole.add_layer(index, piece)
        rows += [slab for _, slab in streamed.add_layer(index, piece)]
    rows += [slab for _, slab in streamed.finalize()]
    assert torch.equal(whole.assemble(), value[None])
    assert torch.equal(torch.cat(rows, dim=1), value[None])


@pytest.mark.parametrize("models", [1, 2])
def test_most_confident_keeps_the_class_of_the_surest_patch_of_each_model(models: int) -> None:
    # IMPACT-Seg's fusion: a patch is its highest class and that class's probability on 8 bits, a model at a time;
    # a voxel keeps the class of the highest probability, the later patch's at a tie.
    from konfai.data.patching import MostConfident
    from konfai.data.patching.accumulate import Accumulator, StreamingAccumulator
    from konfai.utils.utils import get_patch_slices_from_shape

    shape, patch, ignored = [9, 12, 7], [4, 6, 5], [0, 3]
    grid = get_patch_slices_from_shape(patch, shape, [2, 3, 2], placement="spread")
    generator = torch.Generator().manual_seed(0)
    patches = [torch.rand(models, 5, *patch, generator=generator).softmax(1) for _ in grid]
    label = torch.zeros(models, *shape, dtype=torch.uint8)
    surest = torch.zeros(models, *shape, dtype=torch.uint8)
    for piece, cut in zip(patches, grid, strict=True):
        kept = piece.clone()
        kept[:, ignored] = 0
        confidence, labels = torch.max(kept, dim=1)
        confidence, where = torch.round(confidence * 255.0).to(torch.uint8), (slice(None), *cut)
        label[where] = torch.where(confidence >= surest[where], labels.to(torch.uint8), label[where])
        surest[where] = torch.maximum(surest[where], confidence)
    assert not set(label.unique().tolist()) & set(ignored) and len(surest.unique()) < surest.numel() // 8  # ties

    combine = MostConfident(ignore_classes=ignored)
    combine.models = models
    whole = Accumulator(grid, patch, combine, batch=False)
    streamed = StreamingAccumulator(grid, patch, combine, batch=False)
    rows = []
    for index, piece in enumerate(patches):
        entered = combine.enter(piece.flatten(0, 1))
        whole.add_layer(index, entered)
        rows += [slab for _, slab in streamed.add_layer(index, entered)]
    rows += [slab for _, slab in streamed.finalize()]
    assert torch.equal(whole.assemble(), label)
    assert torch.equal(torch.cat(rows, dim=1), label)
    with pytest.raises(ConfigError, match="8 bits"):
        combine.enter(torch.rand(models * 257, 2, 2, 2))


def test_a_narrow_gaussian_blends_a_constant_back_to_itself() -> None:
    """At sigma_scale 0.01 a 4-voxel window's edges underflow float32: a voxel only those edges cover took
    a share of 0 / 0. Floored, every share is defined and a constant comes back whole."""
    shape, patch = [4, 4, 12], [4, 4, 4]
    slices = get_patch_slices_from_shape(patch, shape, 0)
    combine = Gaussian(sigma_scale=0.01)
    axes = blend_axes(patch)
    combine.set_patch_config(axes, blend_overlap(0, axes))
    accumulator = Accumulator(slices, patch, patch_combine=combine, batch=False)
    for index, _ in enumerate(slices):
        accumulator.add_layer(index, torch.full((1, *patch), 7.0))
    assert torch.equal(accumulator.assemble(), torch.full((1, *shape), 7.0))


@pytest.mark.parametrize("cls", ["Gaussian", "GaussianFloat16"])
def test_a_gaussian_blend_refuses_a_width_of_zero(cls: str) -> None:
    from konfai.data.patching import blend

    with pytest.raises(ConfigError, match="sigma_scale=0"):
        getattr(blend, cls)(sigma_scale=0)


def test_a_read_drops_every_singleton_patch_axis() -> None:
    """A [1, 1, 4] patch of a two-channel case reaches the model as [2, 4]: each axis is dropped by its
    index in the read, not in a tensor an earlier squeeze already shortened."""
    data = torch.rand(2, 3, 3, 4)
    patch = DatasetPatch(patch_size=[1, 1, 4], overlap=0)
    patch.load([3, 3, 4])
    assert tuple(patch.get_data(data, 0, 0, True).shape) == (2, 4)
