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

"""Tests for ``konfai.data.augmentation``: per-sample state (draw/reset/inverse),
Flip (incl. vector fields), Rotate, Translate, intensity augmentations, Elastix, and the
SimpleITK-backed PlacedMask."""

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch
from konfai.data.augmentation import (
    Brightness,
    CutOUT,
    DataAugmentation,
    Elastix,
    Flip,
    Noise,
    Permute,
    PlacedMask,
    Rotate,
    Translate,
)
from konfai.data.transform import LocalityKind
from konfai.utils.dataset import Attribute
from konfai.utils.errors import AugmentationError, TransformError

# --------------------------------------------------------------------------------------
# Per-sample state: draw caching, reset, and inverse slot lookup
# --------------------------------------------------------------------------------------


def test_hue_axis_rotation_preserves_luma() -> None:
    # Hue rotation is a rotation of RGB about the luma axis: it must be identity at theta=0 and leave a
    # grey pixel unchanged for any angle (an Euler XYZ rotation about the coordinate axes would recolour it).
    from konfai.data.augmentation.base import _axis_rotation_matrix

    v = torch.tensor([1.0, 1.0, 1.0]) / torch.sqrt(torch.tensor(3.0))
    assert torch.allclose(_axis_rotation_matrix(torch.tensor(0.0), v), torch.eye(4), atol=1e-6)
    grey = torch.tensor([0.5, 0.5, 0.5, 1.0])
    for theta in (0.3, 0.7, 1.5):
        assert torch.allclose(_axis_rotation_matrix(torch.tensor(theta), v) @ grey, grey, atol=1e-5)


def test_saturation_matrix_scales_chroma_not_luma() -> None:
    # v vT + (I - v vT) * s : s=1 is identity, s=0 collapses a colour to its luma (greyscale), and luma is
    # preserved for any s: (v vT + (I - v vT)) * s = I * s would be a uniform gain instead.
    v = torch.tensor([1.0, 1.0, 1.0, 0.0]) / torch.sqrt(torch.tensor(3.0))
    colour = torch.tensor([0.8, 0.2, 0.5, 0.0])
    luma = colour[:3].mean()
    for s in (1.0, 0.0, 2.0):
        matrix = v.ger(v) + (torch.eye(4) - v.ger(v)) * s
        out = matrix @ colour
        assert torch.allclose(out[:3].mean(), luma, atol=1e-5)
    assert torch.allclose((v.ger(v) + (torch.eye(4) - v.ger(v)) * 1.0) @ colour, colour, atol=1e-5)
    grey = (v.ger(v) + (torch.eye(4) - v.ger(v)) * 0.0) @ colour
    assert torch.allclose(grey[:3], torch.full((3,), luma), atol=1e-5)


def test_augmentation_resamples_after_reset_state():
    """Augmentation parameters must be re-sampled each epoch via reset_state.

    Within an epoch ``state_init`` caches the per-case draw so every patch shares
    one transform; ``reset_state`` must clear that cache so the next epoch draws
    fresh parameters (an uncleared ``who_index`` freezes the draw forever).
    """
    aug = Flip([1.0, 1.0, 1.0])
    aug.load(1.0)

    aug.state_init(0, [[4, 4, 4]], [Attribute()])
    first = aug.flip[0]
    # Re-running state_init without a reset returns the cached draw unchanged.
    aug.state_init(0, [[4, 4, 4]], [Attribute()])
    assert aug.flip[0] is first

    aug.reset_state(0)
    assert 0 not in aug.who_index
    aug.state_init(0, [[4, 4, 4]], [Attribute()])
    assert 0 in aug.who_index
    assert aug.flip[0] is not first  # a fresh draw replaced the cached one


def test_noise_field_is_part_of_the_draw_not_of_the_global_rng() -> None:
    """The field is drawn from a generator seeded in ``state_init``: applying the same copy twice,
    with the global RNG in any state between the two, yields the same tensor. Otherwise a copy's
    bytes depend on how many other copies the rank computed before it (``--cpu 1`` vs ``--cpu 2``).
    """
    aug = Noise(n_std=0.5)
    aug.load(1.0)
    aug.state_init(0, [[4, 4, 4], [4, 4, 4]], [Attribute(), Attribute()])
    volume = torch.ones(1, 4, 4, 4)
    first = aug._compute("case", 0, 1, volume.clone())
    torch.manual_seed(12345)
    torch.randn(100)
    again = aug._compute("case", 0, 1, volume.clone())
    assert torch.equal(first, again)
    # Two copies of one draw carry two different fields.
    assert not torch.equal(first, aug._compute("case", 0, 0, volume.clone()))


def test_augmentation_inverse_uses_local_slot_for_global_index():
    """``inverse(a)`` receives the *global* sample index.

    Per-sample state (``flip``/``matrix``) is stored only for the selected
    samples, in selection order (local slots). The global index must therefore
    be translated to the sample's position within ``who_index`` before indexing
    that state, otherwise a selected sample either reads a neighbour's transform
    (silent corruption) or overruns the list (IndexError).
    """
    aug = Flip([1.0, 0.0, 0.0])
    # Samples 1 and 2 were selected; their flip axes occupy local slots 0 and 1.
    aug.who_index[0] = [1, 2]
    aug.flip[0] = [[1], [2]]  # global 1 -> axis 1, global 2 -> axis 2

    x = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)

    # Unselected sample is passed through untouched.
    assert torch.equal(aug.inverse(0, 0, x.clone()), x)
    # Global 1 -> local slot 0 -> axis 1 (a raw global read would hit slot 1 -> axis 2).
    assert torch.equal(aug.inverse(0, 1, x.clone()), torch.flip(x, [1]))
    # Global 2 -> local slot 1 -> axis 2 (a raw global read would run out of range).
    assert torch.equal(aug.inverse(0, 2, x.clone()), torch.flip(x, [2]))


def test_intensity_augmentation_inverses_are_identity():
    """Value-only augmentations must invert to the identity.

    ColorTransform/Noise/CutOUT do not move voxels, so the inverse applied to a
    prediction is the tensor itself. Returning ``None`` instead crashes the
    prediction inverse path (``NoneType`` has no ``device``).
    """
    x = torch.randn(3, 4, 5, 6)  # 3 channels for the ColorTransform path

    color = Brightness(b_std=0.5)
    color.who_index[0] = [0]
    assert torch.equal(color.inverse(0, 0, x.clone()), x)

    noise = Noise(n_std=0.1)
    noise.who_index[0] = [0]
    assert torch.equal(noise.inverse(0, 0, x.clone()), x)

    cutout = CutOUT(cutout_size=0.5, value=0.0)
    cutout.who_index[0] = [0]
    assert torch.equal(cutout.inverse(0, 0, x.clone()), x)


# --------------------------------------------------------------------------------------
# Flip: vector-field awareness
# --------------------------------------------------------------------------------------


def _flip_all_axes(vector_field: bool) -> Flip:
    flip = Flip(f_prob=[1.0, 1.0, 1.0], vector_field=vector_field)
    flip._state_init(0, [[4, 5, 6]], [Attribute()])
    return flip


def test_test_time_flips_take_the_distinct_mirrors_in_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """In prediction the copies are the distinct mirrors the axes allow, none twice and none the identity."""
    from konfai.utils.runtime import State

    monkeypatch.setenv("KONFAI_STATE", str(State.PREDICTION))
    flip = Flip(f_prob=[0.5, 0.5, 0.5])
    flip._state_init(0, [[4, 4, 4]] * 7, [Attribute()] * 7)
    assert sorted(map(tuple, flip.flip[0])) == sorted(
        combination for size in (1, 2, 3) for combination in itertools.combinations((1, 2, 3), size)
    )


def test_a_test_time_flip_of_a_field_is_undone(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registration's TTA: in prediction a copy's field is un-flipped, its components reflected through the grid's
    directions, which the test-time mirrors recorded as a training draw does (they were missing: KeyError)."""
    from konfai.utils.runtime import State

    monkeypatch.setenv("KONFAI_STATE", str(State.PREDICTION))
    flip = Flip(f_prob=[0.5, 0.5, 0.5], vector_field=True)
    flip._state_init(0, [[4, 5, 6]] * 2, [Attribute()] * 2)
    dvf = torch.randn(3, 4, 5, 6)
    for copy in range(2):
        assert torch.equal(flip._inverse(0, copy, flip._compute("case", 0, copy, dvf.clone())), dvf)


def test_flip_vector_field_round_trip_is_identity() -> None:
    # TTA un-flips the model output with ``_inverse``: on a displacement field the compose of
    # ``_compute`` and ``_inverse`` must be the identity, component signs included.
    flip = _flip_all_axes(vector_field=True)
    dvf = torch.randn(3, 4, 5, 6)

    augmented = flip._compute("case", 0, 0, dvf.clone())

    assert torch.equal(flip._inverse(0, 0, augmented), dvf)


def test_flip_vector_field_negates_flipped_components() -> None:
    # Mirroring a spatial axis reverses the voxel layout AND the sign of that axis' component channel
    # (channels are (dx, dy, dz) while tensor axes are reversed: dim 3 = x -> channel 0, ...).
    flip = _flip_all_axes(vector_field=True)
    dvf = torch.randn(3, 4, 5, 6)

    augmented = flip._compute("case", 0, 0, dvf.clone())

    layout_only = torch.flip(dvf, dims=[1, 2, 3])
    assert torch.equal(augmented, -layout_only)


def test_flip_undoes_a_registration_of_the_mirrored_pair_on_an_oblique_grid() -> None:
    # Registration TTA mirrors the fixed and moving voxels with their headers kept, so the pair seen
    # is the world mirrored by M, M(y) = W(R(W^-1(y))) with W the grid's index-to-world map and R the
    # index mirror. A perfect registration of that pair returns D'(x) = M(M(x) + D(M(x))) - x, where D
    # is the unmirrored pair's field; the inverse flip must give D back, whatever the direction.
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    direction = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, np.cos(0.2), -np.sin(0.2)], [0, np.sin(0.2), np.cos(0.2)]]
    )
    spacing, origin, size = np.array([1.5, 1.0, 2.0]), np.array([-10.0, 5.0, 3.0]), np.array([6, 5, 4])
    flip = Flip(f_prob=[1.0, 0.0, 1.0], vector_field=True)  # tensor dims 1 and 3: voxel axes z and x
    flip._state_init(
        0, [[4, 5, 6]], [Attribute({"Origin": origin, "Spacing": spacing, "Direction": direction.flatten()})]
    )

    def world(index: np.ndarray) -> np.ndarray:  # (x, y, z) index rows -> world rows
        return origin + (index * spacing) @ direction.T

    def mirror(point: np.ndarray) -> np.ndarray:
        index = np.linalg.solve(direction, (point - origin).T).T / spacing
        index[:, [0, 2]] = (size - 1)[[0, 2]] - index[:, [0, 2]]
        return world(index)

    z, y, x = np.meshgrid(np.arange(4), np.arange(5), np.arange(6), indexing="ij")
    points = world(np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(float))
    rng = np.random.default_rng(0)
    affine, shift = rng.normal(scale=0.05, size=(3, 3)), np.array([3.0, -2.0, 1.5])
    field = points @ affine.T + shift
    mirrored = mirror(points)
    field_of_mirrored_pair = mirror(mirrored + mirrored @ affine.T + shift) - points

    def as_tensor(rows: np.ndarray) -> torch.Tensor:  # world (x, y, z) rows -> channel-first [3, Z, Y, X]
        return torch.from_numpy(rows.T.reshape(3, 4, 5, 6).copy())

    assert torch.allclose(flip._inverse(0, 0, as_tensor(field_of_mirrored_pair)), as_tensor(field), atol=1e-9)
    # Negating the x and z components, the identity-direction answer, is off on this grid.
    naive = torch.flip(as_tensor(field_of_mirrored_pair), dims=[1, 3])
    naive[[0, 2]] *= -1
    assert not torch.allclose(naive, as_tensor(field), atol=0.1)


def test_flip_scalar_data_is_layout_only() -> None:
    # Single-channel data (images, masks) is mirror-invariant: even with ``vector_field`` enabled the
    # shared Flip instance must not negate intensities.
    flip = _flip_all_axes(vector_field=True)
    volume = torch.randn(1, 4, 5, 6)

    augmented = flip._compute("case", 0, 0, volume.clone())

    assert torch.equal(augmented, torch.flip(volume, dims=[1, 2, 3]))
    assert torch.equal(flip._inverse(0, 0, augmented), volume)


def test_flip_default_stays_layout_only_on_vector_data() -> None:
    # ``vector_field`` is opt-in: existing intensity-TTA bundles keep their behaviour unchanged.
    flip = _flip_all_axes(vector_field=False)
    dvf = torch.randn(3, 4, 5, 6)

    augmented = flip._compute("case", 0, 0, dvf.clone())

    assert torch.equal(augmented, torch.flip(dvf, dims=[1, 2, 3]))


# --------------------------------------------------------------------------------------
# Rotate
# --------------------------------------------------------------------------------------


def test_rotate_converts_degrees_to_radians():
    """A 90-degree rotation must yield [[0,-1],[1,0]], not cos/sin of 90 radians."""
    rot = Rotate(a_min=90.0, a_max=90.0, is_quarter=False)
    rot._state_init(0, [[8, 8]], [Attribute()])
    block = rot.matrix[0][0][0, :2, :2]
    assert torch.allclose(block, torch.tensor([[0.0, -1.0], [1.0, 0.0]]), atol=1e-5)


def test_rotate_quarter_builds_one_signed_permutation_per_sample():
    """``is_quarter`` must draw one rotation per sample/axis.

    A flat 9-vector draw produces 0-d angles that crash
    ``_rotation_3d_matrix`` and ignore the sample count. Each resulting matrix
    must be a proper multiple-of-90-degree rotation, i.e. an orthogonal signed
    permutation matrix (integer entries, determinant +1).
    """
    torch.manual_seed(0)
    rot = Rotate(is_quarter=True)
    shapes = [[8, 8, 8], [8, 8, 8]]
    rot._state_init(0, shapes, [Attribute(), Attribute()])

    assert len(rot.matrix[0]) == len(shapes)  # one matrix per sample, not 9
    identity = torch.eye(3)
    for matrix in rot.matrix[0]:
        assert matrix.shape == (1, 4, 4)
        rotation = matrix[0, :3, :3]
        assert torch.allclose(rotation @ rotation.T, identity, atol=1e-5)
        assert torch.allclose(rotation, rotation.round(), atol=1e-5)
        assert torch.allclose(torch.det(rotation), torch.tensor(1.0), atol=1e-5)


def test_rotate_preserves_label_ids_with_nearest() -> None:
    # A geometric augmentation applies to every group, including uint8 segmentation targets.
    # Bilinear resampling would blend class ids into a non-existent intermediate label (1|3 -> 2);
    # nearest-neighbour must keep the label set unchanged.
    rotate = Rotate(a_min=45.0, a_max=45.0)  # a_max == a_min -> deterministic 45 degrees
    labels = torch.zeros(1, 32, 32, dtype=torch.uint8)
    labels[:, 8:24, 8:24] = 1
    labels[:, 12:20, 12:20] = 3
    rotate._state_init(0, [[32, 32]], [Attribute()])

    out = rotate._compute("case", 0, 0, labels.clone())

    assert out.dtype == torch.uint8
    assert set(out.unique().tolist()).issubset({0, 1, 3})
    assert 2 not in out.unique().tolist()


def _rotate_volume(spatial: tuple[int, ...]) -> torch.Tensor:
    # Distinct values everywhere: a repeated one could survive a wrong remap by coincidence, and the
    # multiset check below is only as strict as the volume is varied.
    return torch.from_numpy((np.random.default_rng(0).standard_normal(spatial) * 500.0).astype(np.float32))[None]


@pytest.mark.parametrize("seed", range(8))
def test_rotate_quarter_is_an_exact_bijection_on_a_cubic_grid(seed: int) -> None:
    # A multiple of 90 degrees about each axis composes to a signed permutation of the axes, so it only
    # moves voxels: the sorted multiset of values must come back bit for bit. This is what
    # LocalityKind.preserves_statistics lets a later stage trust, and it is strictly stronger than
    # comparing statistics: a sampled turn can leave one looking right while moving the values under it.
    torch.manual_seed(seed)
    volume = _rotate_volume((12, 12, 12))
    rotate = Rotate(is_quarter=True)
    rotate._state_init(0, [[12, 12, 12]], [Attribute()])

    out = rotate._compute("case", 0, 0, volume)

    assert out.shape == volume.shape
    assert torch.equal(torch.sort(out.flatten())[0], torch.sort(volume.flatten())[0])
    assert torch.min(out) == torch.min(volume)
    assert torch.max(out) == torch.max(volume)
    assert torch.std(out) == torch.std(volume)
    # And it is the SAME turn the sampler describes, not merely some bijection: a different permutation
    # would disagree by the data's own range, where interpolating this one disagrees by ~1e-3 of it.
    sampled = rotate._sample(rotate._grid_matrix(0, 0, [12, 12, 12]), volume)
    assert (out.double() - sampled.double()).abs().max() < 0.05


@pytest.mark.parametrize("seed", range(8))
def test_rotate_quarter_inverse_restores_the_volume_exactly(seed: int) -> None:
    # An exact turn undone by a sampled one would put the interpolation error back at prediction time.
    torch.manual_seed(seed)
    volume = _rotate_volume((12, 12, 12))
    rotate = Rotate(is_quarter=True)
    rotate._state_init(0, [[12, 12, 12]], [Attribute()])

    assert torch.equal(rotate._inverse(0, 0, rotate._compute("case", 0, 0, volume)), volume)


@pytest.mark.parametrize("seed", range(12))
def test_rotate_quarter_transposes_a_non_cubic_grid_exactly(seed: int) -> None:
    # A 90 degree turn transposes the two extents it swaps, so the copy it draws is cut on the grid the
    # turn lands on, which _state_init announces and the patch grid is loaded from. The remap stays a
    # bijection on the voxels whatever the extents: only where they sit changes.
    torch.manual_seed(seed)
    volume = _rotate_volume((9, 10, 11))
    rotate = Rotate(is_quarter=True)

    drawn = rotate._state_init(0, [[9, 10, 11]], [Attribute()])
    out = rotate._compute("case", 0, 0, volume)

    assert list(out.shape[1:]) == drawn[0], "the copy must be cut on the grid its draw announced"
    assert sorted(drawn[0]) == [9, 10, 11], "a turn permutes the extents, it does not invent them"
    assert torch.equal(torch.sort(out.flatten())[0], torch.sort(volume.flatten())[0])
    # And the inverse brings back the source extent as well as the values.
    assert torch.equal(rotate._inverse(0, 0, out), volume)


def test_rotate_declares_orientation_from_the_draw_not_from_the_flag() -> None:
    # The declaration is about the turn that was drawn, so a free range pinned to a right angle is just
    # as exact as a quarter draw (an index remap), and a free angle resamples through its own pull
    # map (a REGRID): whatever the extents it was drawn for.
    torch.manual_seed(0)
    right_angle = Rotate(a_min=90.0, a_max=90.0)
    right_angle._state_init(0, [[9, 10, 11]], [Attribute()])
    assert right_angle._patch_locality(0, 0, Attribute()).kind is LocalityKind.ORIENTATION

    free = Rotate(a_min=10.0, a_max=10.0)
    free._state_init(0, [[12, 12, 12]], [Attribute()])
    assert free._patch_locality(0, 0, Attribute()).kind is LocalityKind.REGRID


def test_a_regrid_draw_pulls_the_hull_of_its_mapped_corners() -> None:
    """The pull box is the affine image of the target box (``WorldBox.image_under``): the hull of
    the ``2^n`` mapped corners, which is enumerated here the long way and must give the very same
    voxel window, for a rotation composed with a scale at free angles."""
    from konfai.data.augmentation import EulerTransform
    from konfai.data.augmentation.base import _reflect_interval, _rotation_3d_matrix, _scale_matrix

    class _Draw(EulerTransform):
        def _state_init(self, index, shapes, caches_attribute):
            return shapes

    def corner_hull(matrix: torch.Tensor, target: tuple[slice, ...], full: tuple[int, ...]) -> list[slice]:
        n = len(full)
        corners = [
            [
                *reversed(
                    [
                        (-1.0 + 2.0 * (part.stop - 1 if bit else part.start) / (extent - 1)) if extent > 1 else 0.0
                        for part, extent, bit in zip(target, full, bits, strict=True)
                    ]
                ),
                1.0,
            ]
            for bits in itertools.product((0, 1), repeat=n)
        ]
        mapped = torch.tensor(corners, dtype=torch.float64) @ matrix[0, :n, :].to(torch.float64).T
        pull = []
        for axis in range(n):
            span = float(full[axis] - 1)
            values = mapped[:, n - 1 - axis]
            low, high = _reflect_interval(
                float((values.min() + 1.0) / 2.0 * span) - 1.0, float((values.max() + 1.0) / 2.0 * span) + 1.0, span
            )
            start, stop = max(0, int(np.floor(low))), min(full[axis], int(np.ceil(high)) + 1)
            pull.append(slice(start, max(stop, start + 1)))
        return pull

    torch.manual_seed(3)
    full = (7, 11, 13)
    for _ in range(20):
        draw = _Draw()
        matrix = _rotation_3d_matrix(torch.deg2rad(torch.rand(3) * 360)) @ _scale_matrix(
            torch.exp2(torch.randn(1) * 0.3).repeat(3)
        )
        draw.matrix[0] = [matrix.unsqueeze(0)]
        target = tuple(slice(int(start), int(start) + 4) for start in torch.randint(0, 4, (3,)))
        assert draw._stream_region_source(0, 0, target, list(full)) == corner_hull(draw.matrix[0][0], target, full)


@pytest.mark.parametrize(
    "spatial, spacing, angle",
    [
        ((64, 128), None, 45.0),
        ((24, 32, 48), None, 30.0),
        ((64, 64), None, 45.0),
        ((32, 32, 32), None, 30.0),
        ((16, 32, 32), (2.5, 0.8, 0.8), 30.0),
        ((64, 64), (2.0, 1.0), 45.0),
        ((21, 41, 41), (2.0, 1.0, 1.0), 30.0),
    ],
    ids=["2d", "3d", "2d-square", "3d-cubic", "3d-thick-slices", "2d-anisotropic", "3d-cubic-world"],
)
def test_a_free_rotate_turns_the_world_about_its_centre(
    spatial: tuple[int, ...], spacing: tuple[float, ...] | None, angle: float
) -> None:
    """A free angle turns the copy about its centre in world units, the header's spacing (a case
    without one counts voxels): SimpleITK's resample through the drawn rotation. ``affine_grid`` spans
    [-1, 1] over each extent, so the same matrix applied there shears wherever the world extents
    differ."""
    sitk = pytest.importorskip("SimpleITK")
    rank = len(spatial)
    steps = (1.0,) * rank if spacing is None else spacing  # array order
    volume = np.random.default_rng(0).standard_normal(spatial).astype(np.float32)
    header = Attribute()
    if spacing is not None:
        header["Spacing"] = np.array(spacing[::-1])
    rotate = Rotate(a_min=angle, a_max=angle)
    rotate._state_init(0, [list(spatial)], [header])

    out = rotate._compute("case", 0, 0, torch.from_numpy(volume)[None])[0].numpy()

    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(steps[::-1])
    half = [step * (extent - 1) / 2 for step, extent in zip(steps, spatial, strict=True)]
    turn = sitk.AffineTransform(rank)
    turn.SetMatrix(rotate.matrix[0][0][0, :rank, :rank].double().flatten().tolist())
    turn.SetCenter(half[::-1])
    expected = sitk.GetArrayFromImage(sitk.Resample(image, image, turn, sitk.sitkLinear, 0.0))
    # Compared on the inscribed ball, which a turn about the centre keeps inside the grid: neither
    # side reads past the border, where each pads its own way.
    offsets = np.meshgrid(
        *[(np.arange(extent) - (extent - 1) / 2) * step for extent, step in zip(spatial, steps, strict=True)],
        indexing="ij",
    )
    ball = sum(offset**2 for offset in offsets) <= (min(half) - max(steps)) ** 2
    np.testing.assert_allclose(out[ball], expected[ball], rtol=0, atol=1e-3)
    if len(set(half)) == 1:  # equal world half extents: the drawn matrix is already the turn, bit for bit
        assert torch.equal(rotate._grid_matrix(0, 0, list(spatial)), rotate.matrix[0][0])


@pytest.mark.parametrize(
    "draw",
    [lambda: Permute(prob_permute=[1.0, 1.0]), lambda: Rotate(is_quarter=True)],
    ids=["Permute", "Rotate-quarter"],
)
def test_a_draw_that_swaps_axes_hands_on_the_spacing_along_them(draw) -> None:
    """The draws after a swap read the spacing of the grid they are handed: each extent keeps the
    spacing it had, wherever the draw moved it."""
    torch.manual_seed(0)
    shape, spacing = [10, 20, 30], np.array([0.8, 1.5, 2.5])  # array order (z, y, x), spacing (x, y, z)
    headers = [Attribute() for _ in range(8)]
    for header in headers:
        header["Spacing"] = spacing
    augmentation = draw()
    drawn = augmentation._state_init(0, [list(shape) for _ in headers], headers)
    assert any(copy != shape for copy in drawn), "no copy swapped an axis"
    for copy, header in zip(drawn, headers, strict=True):
        handed = header.get_np_array("Spacing")[::-1]
        assert sorted(zip(copy, handed, strict=True)) == sorted(zip(shape, spacing[::-1], strict=True))


# --------------------------------------------------------------------------------------
# Translate
# --------------------------------------------------------------------------------------


def test_translate_scales_voxel_offset_to_normalized_grid():
    """``t_min``/``t_max`` are voxel offsets.

    ``F.affine_grid`` expects normalized coordinates where a full axis spans
    [-1, 1] (align_corners=True), so a d-voxel shift becomes d * 2 / (size - 1),
    per axis in affine order (x, y, z) = reversed spatial (z, y, x).
    """
    aug = Translate(t_min=5.0, t_max=5.0, is_int=False)  # deterministic 5-voxel shift
    aug._state_init(0, [[4, 6, 10]], [Attribute()])  # spatial (z, y, x)
    column = aug._grid_matrix(0, 0, [4, 6, 10])[0, :3, 3]  # affine order (x, y, z)
    expected = torch.tensor([5.0 * 2 / (10 - 1), 5.0 * 2 / (6 - 1), 5.0 * 2 / (4 - 1)])
    assert torch.allclose(column, expected, atol=1e-6)


def test_translate_is_int_rounds_to_whole_voxels():
    """``is_int`` must round to entire voxels, not to two decimals (0.01)."""
    aug = Translate(t_min=5.3, t_max=5.3, is_int=True)
    aug._state_init(0, [[9, 9, 9]], [Attribute()])
    column = aug._grid_matrix(0, 0, [9, 9, 9])[0, :3, 3]
    expected = torch.full((3,), 5.0 * 2 / (9 - 1))  # round(5.3) == 5, then normalized
    assert torch.allclose(column, expected, atol=1e-6)
    # Neither a 0.01-precision rounding (5.3) nor raw-voxel units may survive.
    assert not torch.allclose(column, torch.full((3,), 5.3), atol=1e-6)


def test_translate_leaves_a_singleton_axis_unshifted():
    """A one-voxel axis reads its voxel whatever the shift: the normalised shift is 0 there, not 0 / 0."""
    aug = Translate(t_min=0.0, t_max=0.0)
    aug._state_init(0, [[1, 6, 10]], [Attribute()])
    matrix = aug._grid_matrix(0, 0, [1, 6, 10])
    assert torch.isfinite(matrix).all() and matrix[0, 2, 3] == 0
    case = torch.rand(1, 1, 6, 10)
    assert torch.allclose(aug._compute("CASE", 0, 0, case), case, atol=1e-6)


@pytest.mark.parametrize(
    ("steps", "beta_start", "beta_end"), [(4, 0.0, 0.0), (1, 1e-4, 0.02), (100, 0.99, 0.99), (8, -0.5, 0.02)]
)
def test_noise_refuses_a_schedule_its_rescale_cannot_hold(steps, beta_start, beta_end):
    """The zero-terminal-SNR rescale divides by the drop of the signal and by each step's signal: no drop, a signal
    float32 rounds to 0 (0.99 over 100 steps) or a negative beta, and the multipliers are not finite."""
    with pytest.raises(AugmentationError, match="cannot hold"):
        Noise(n_std=1.0, noise_step=steps, beta_start=beta_start, beta_end=beta_end)


# --------------------------------------------------------------------------------------
# SimpleITK-backed augmentations (Elastix / PlacedMask)
# --------------------------------------------------------------------------------------


def test_simpleitk_augmentations_fail_clearly_when_dependency_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("konfai.utils.ITK.sitk", None)

    with pytest.raises(TransformError, match="SimpleITK"):
        PlacedMask("mask.mha", 0)
    # Elastix evaluates its lattice with KonfAI's own kernel: no SimpleITK needed.
    Elastix()


def test_placed_mask_reads_pixels_only_on_first_compute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sitk = pytest.importorskip("SimpleITK")
    mask_path = tmp_path / "mask.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.ones((2, 2), dtype=np.uint8)), str(mask_path))

    read_count = 0
    original_read_image = sitk.ReadImage

    def counting_read_image(path: str):
        nonlocal read_count
        read_count += 1
        return original_read_image(path)

    monkeypatch.setattr(sitk, "ReadImage", counting_read_image)
    augmentation = PlacedMask(str(mask_path), 0)
    augmentation._state_init(0, [[2, 2]], [Attribute()])

    assert read_count == 0
    augmentation._compute("case", 0, 0, torch.ones((1, 2, 2)))
    augmentation._compute("case", 0, 0, torch.ones((1, 2, 2)))
    assert read_count == 1


# --------------------------------------------------------------------------------------
# The copies of a case, and what a draw allocates for them
# --------------------------------------------------------------------------------------


def _source_coordinates_reference(
    matrix: torch.Tensor, target: tuple[slice, ...], full: tuple[int, ...]
) -> torch.Tensor:
    """``EulerTransform._source_coordinates`` as it was written, one temporary per step: the oracle
    the in-place spelling is held bit for bit against."""
    n = len(full)
    axes = [
        (torch.linspace(-1.0, 1.0, extent, dtype=torch.float32) if extent > 1 else torch.zeros(1))[part]
        for extent, part in zip(full, target, strict=True)
    ]
    mesh = torch.meshgrid(*axes, indexing="ij")
    homogeneous = torch.stack([*reversed(mesh), torch.ones_like(mesh[0])], dim=-1)
    source = homogeneous.reshape(-1, n + 1) @ matrix[0, :n, :].T.to(torch.float32)
    source = source.reshape(*[part.stop - part.start for part in target], n).flip(-1)
    extents = torch.tensor([float(extent - 1) for extent in full], dtype=torch.float32)
    index = (source + 1.0) / 2.0 * extents
    span = extents.clamp(min=1.0)
    magnitude = index.abs()
    extra = torch.remainder(magnitude, span)
    flips = torch.floor(magnitude / span)
    reflected = torch.where(flips.remainder(2) == 0, extra, span - extra)
    reflected = torch.where(extents > 0, reflected, torch.zeros_like(reflected))
    return torch.minimum(torch.maximum(reflected, torch.zeros_like(reflected)), extents)


@pytest.mark.parametrize("seed", range(6))
def test_euler_source_coordinates_are_bitwise_the_chain_of_temporaries(seed: int) -> None:
    """The fused, in-place coordinate build equals the step-by-step one bit for bit, on random
    rotations in 2D and 3D, over regions that stay interior (where the reflection is skipped) and
    regions that cross the border (where it runs), and on a singleton axis."""
    from konfai.data.augmentation import EulerTransform
    from konfai.data.augmentation.base import _rotation_2d_matrix, _rotation_3d_matrix

    generator = torch.Generator().manual_seed(seed)
    for full in ((9, 11, 13), (17, 15), (1, 9, 11)):
        n = len(full)
        angles = torch.rand(n if n == 3 else 1, generator=generator) * (0.6 if seed % 2 else 6.0)
        matrix = torch.unsqueeze((_rotation_3d_matrix if n == 3 else _rotation_2d_matrix)(angles), 0)
        whole = tuple(slice(0, extent) for extent in full)
        centre = tuple(slice(extent // 3, extent - extent // 3) for extent in full)
        interior = [
            EulerTransform._interior(EulerTransform._mapped_box(matrix, region, full), full)
            for region in (whole, centre)
        ]
        if n == 3 and full[0] > 1 and seed % 2:
            assert interior[1], "a small central region under a small rotation must be interior"
        assert not interior[0] or full[0] > 1
        for region in (whole, centre):
            got = EulerTransform._source_coordinates(matrix, region, full)
            assert torch.equal(got, _source_coordinates_reference(matrix, region, full)), (full, region)


def test_euler_source_coordinates_build_on_the_block_s_device() -> None:
    """Handed a device, the coordinates are built there rather than built on the host and moved.
    The float32 matmul then runs on that device: how far its last bit lands from the host's is
    measured below, and the interpolation it feeds is grid_sample's own tolerance."""
    from konfai.data.augmentation import EulerTransform
    from konfai.data.augmentation.base import _rotation_3d_matrix

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    matrix = torch.unsqueeze(_rotation_3d_matrix(torch.tensor([0.3, -0.2, 0.1])), 0)
    full = (9, 11, 13)
    whole = tuple(slice(0, extent) for extent in full)
    on_device = EulerTransform._source_coordinates(matrix, whole, full, torch.device("cuda"))
    assert on_device.device.type == "cuda"
    host = EulerTransform._source_coordinates(matrix, whole, full)
    assert (on_device.cpu() - host).abs().max().item() <= 1e-5 * max(full)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_a_cut_or_a_placed_mask_keeps_an_unsigned_group_bit_for_bit(dtype: type, tmp_path: Path) -> None:
    """torch 2.12 has no where for uint16, uint32 or uint64, 2.15 has: on either both draws keep such a group in its
    dtype, its values past the signed half too, and fill the voxels a run on int16 fills."""
    sitk = pytest.importorskip("SimpleITK")
    sitk.WriteImage(sitk.GetImageFromArray(np.eye(7, 8, dtype=np.uint8)[None].repeat(6, 0)), str(tmp_path / "m.mha"))
    top = dtype(np.iinfo(dtype).max)
    for draw in (CutOUT(0.5, 0.0), PlacedMask(str(tmp_path / "m.mha"), 0)):
        draw._state_init(0, [[6, 7, 8]], [Attribute()])
        kept = draw._compute("case", 0, 0, torch.ones((1, 6, 7, 8), dtype=torch.int16)).numpy() != 0
        got = draw._compute("case", 0, 0, torch.from_numpy(np.full((1, 6, 7, 8), top, dtype))).numpy()
        assert kept.any() and not kept.all()
        assert got.dtype == dtype and np.array_equal(got, np.where(kept, top, dtype(0))), type(draw).__name__


@pytest.mark.parametrize(("dtype", "value"), [(torch.uint16, -1), (torch.int8, 300)])
def test_a_cut_whose_fill_the_group_cannot_hold_widens_it_to_float(dtype: torch.dtype, value: int) -> None:
    """A fill out of the group's range widens the copy: never wrapped into it, -1 as 65535 in a uint16 group."""
    draw = CutOUT(0.5, value)
    draw._state_init(0, [[6, 7, 8]], [Attribute()])
    cut = draw._apply(0, 0, torch.ones((1, 6, 7, 8), dtype=dtype), (0, 0, 0), (6, 7, 8))
    assert cut.dtype == torch.float32 and sorted(cut.unique().tolist()) == sorted([1.0, float(value)])


def test_a_cut_keeps_the_gradient_of_what_it_keeps() -> None:
    """A discriminator's augmentation cuts the generator's output (DiffusionGAN's): the gradient flows through the
    voxels kept, and none through the voxels cut."""
    fake = torch.ones((1, 6, 7, 8), requires_grad=True)
    draw = CutOUT(0.5, 0.0)
    draw._state_init(0, [[6, 7, 8]], [Attribute()])
    draw._apply(0, 0, fake, (0, 0, 0), (6, 7, 8)).sum().backward()
    assert fake.grad is not None and 0 < int(fake.grad.sum()) < fake.numel()


def test_cutout_broadcasts_its_mask_over_the_channels() -> None:
    """One bool mask over the volume, broadcast over the channels: the same voxels are cut, in
    every channel, as when the mask was repeated per channel and re-tested against 1."""
    draw = CutOUT(0.5, -7.0)
    draw._state_init(0, [[6, 7, 8]], [Attribute()])
    tensor = torch.rand((3, 6, 7, 8))
    got = draw._apply(0, 0, tensor, (0, 0, 0), (6, 7, 8))
    centre = draw.centers[0][0]
    cut = torch.ones((6, 7, 8), dtype=torch.bool)
    for axis, extent in enumerate((6, 7, 8)):
        positions = torch.arange(extent, dtype=torch.float32)
        shape = [1, 1, 1]
        shape[axis] = -1
        cut &= (((positions + 0.5) / extent - centre[axis]).abs() < 0.25).reshape(shape)
    want = torch.where((~cut).unsqueeze(0).repeat(3, 1, 1, 1) == 1, tensor, torch.tensor(-7.0))
    assert torch.equal(got, want)
    assert bool((got == -7.0).any()) and bool((got == tensor).any())


def test_cutout_fraction_binds_through_the_config_and_cuts_its_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cutout_size`` is a FRACTION and must survive the YAML binder as one: 0.34 through
    apply_config cuts about ``0.34**rank`` of the volume (bound as an ``int`` it would be 0, a
    silent no-op, and any integer size erases the whole copy)."""
    config = tmp_path / "Config.yml"
    config.write_text(
        "Trainer:\n  Dataset:\n    augmentations:\n      A:\n        nb: 1\n"
        "        data_augmentations:\n          CutOUT:\n"
        "            cutout_size: 0.34\n            value: 0.0\n"
    )
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")
    from konfai.data.augmentation import DataAugmentationsList
    from konfai.utils.config import apply_config

    augmentations = apply_config("Trainer.Dataset.augmentations.A")(DataAugmentationsList)()
    augmentations.prepare("A")
    draw = augmentations.data_augmentations[0]
    assert isinstance(draw, CutOUT)
    assert draw.cutout_size == pytest.approx(0.34)

    shape = [24, 24, 24]
    draw._state_init(0, [list(shape)], [Attribute()])
    draw.centers[0][0] = torch.tensor([0.5, 0.5, 0.5])  # an interior box: nothing clips at a border
    cut = draw._apply(0, 0, torch.ones(1, *shape), (0, 0, 0), tuple(shape))
    fraction = float((cut == 0.0).float().mean())
    assert fraction == pytest.approx(0.34**3, rel=0.15)


def test_cutout_refuses_a_size_outside_the_unit_interval() -> None:
    # An integer count of voxels is the value the old ``int`` annotation invited, and every one of
    # them erased the whole copy: refused with the fractional semantics spelled out.
    for size in (0.0, -0.2, 2, 16):
        with pytest.raises(AugmentationError, match="cutout_size"):
            CutOUT(cutout_size=size, value=0.0)


def test_elastix_resident_state_is_the_control_lattice_not_the_volume() -> None:
    """A draw's only state is its control-point lattice: O(control points), never O(volume), and
    reset_state drops the copies' lattices with the draw they belonged to."""
    draw = Elastix(grid_spacing=8, max_displacement=4)
    shapes = [[48, 48, 48] for _ in range(3)]
    draw._state_init(0, shapes, [Attribute() for _ in shapes])
    kept = sum(stage.values.nbytes for stage, _grid in draw.draws[0])
    # 48 voxels at unit spacing over a node every 8: 6 mesh cells -> 9 nodes per axis, 3 float64
    # components. The volume itself is 48**3 voxels: the lattice must not scale with it.
    assert kept == 3 * (6 + 3) ** 3 * 3 * 8
    assert kept < 48**3
    draw.reset_state(0)
    assert 0 not in draw.draws
    draw._state_init(1, shapes[:1], [Attribute()])
    draw.reset_state()
    assert not draw.draws


def test_elastix_displacement_matches_simpleitk_to_double_rounding() -> None:
    """The lazily-evaluated lattice is the SAME transform SimpleITK materialises: the equivalent
    sitk.BSplineTransform (same domain, same lattice as its parameters) run through
    TransformToDisplacementFieldFilter agrees at every voxel to double rounding."""
    sitk = pytest.importorskip("SimpleITK")
    from konfai.data.sampling import _apply, _displacement_at

    torch.manual_seed(3)
    shape = [10, 12, 14]
    attributes = Attribute()
    attributes["Origin"] = np.asarray([-3.0, 5.0, 11.0])
    attributes["Spacing"] = np.asarray([1.5, 1.75, 2.0])
    attributes["Direction"] = np.eye(3).reshape(-1)
    draw = Elastix(grid_spacing=8, max_displacement=4)
    draw._state_init(0, [list(shape)], [attributes])
    stage, grid = draw.draws[0][0]

    mesh_xyz = [int(nodes) - 3 for nodes in reversed(stage.grid.size_zyx)]
    transform = sitk.BSplineTransform(3, 3)
    domain_origin = grid.origin_xyz - grid.direction_xyz @ (0.5 * grid.spacing_xyz)
    transform.SetTransformDomainOrigin([float(v) for v in domain_origin])
    transform.SetTransformDomainPhysicalDimensions(
        [float(mesh * spacing) for mesh, spacing in zip(mesh_xyz, stage.grid.spacing_xyz, strict=True)]
    )
    transform.SetTransformDomainMeshSize(mesh_xyz)
    transform.SetTransformDomainDirection([float(v) for v in grid.direction_xyz.flatten()])
    transform.SetParameters([float(v) for v in stage.values.flatten()])

    reference = sitk.Image([int(v) for v in reversed(shape)], sitk.sitkUInt8)
    reference.SetOrigin([-3.0, 5.0, 11.0])
    reference.SetSpacing([1.5, 1.75, 2.0])
    materialise = sitk.TransformToDisplacementFieldFilter()
    materialise.SetReferenceImage(reference)
    want = sitk.GetArrayFromImage(materialise.Execute(transform))

    axes = [torch.arange(0, extent, dtype=torch.float64) for extent in shape]
    index_xyz = torch.stack(list(reversed(torch.meshgrid(*axes, indexing="ij"))), dim=-1)
    world = _apply(index_xyz, grid.index_to_world, torch.device("cpu"))
    got = _displacement_at(stage, world, torch.device("cpu")).numpy()
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_elastix_streams_each_region_of_a_copy() -> None:
    """A region of the warped copy equals the whole-volume warp on that region: the draw declares
    REGRID, its pull box covers the bounded reach (|d| <= max_displacement plus the far tap), and
    the same absolute-coordinate arithmetic runs on both routes."""
    torch.manual_seed(1)
    draw = Elastix(grid_spacing=8, max_displacement=4)
    shape = [12, 12, 12]
    draw._state_init(0, [list(shape)], [Attribute()])
    assert draw._patch_locality(0, 0, Attribute()).kind is LocalityKind.REGRID
    volume = torch.rand(1, *shape)
    whole = draw._compute("case", 0, 0, volume)
    for target in [
        (slice(2, 8), slice(3, 9), slice(0, 6)),
        (slice(0, 12), slice(0, 4), slice(8, 12)),
    ]:
        source = tuple(draw._stream_region_source(0, 0, target, list(shape)))
        for part in source:
            assert part.start >= 0 and part.stop <= 12
        block = volume[(slice(None), *source)]
        from konfai.data.transform import RegionContext

        region = draw._stream_region("case", 0, 0, block, RegionContext(source, target, tuple(shape)))
        torch.testing.assert_close(region, whole[(slice(None), *target)], rtol=0, atol=1e-5)


def test_elastix_streams_each_region_of_an_oblique_copy() -> None:
    """An oblique Direction mixes the world displacement components on an index axis, so the pull
    reach comes from the inverse affine's rows: a 45-degree grid combines two components into
    sqrt(2) times the per-axis bound, and a reach from the spacing alone under-pulls the block
    (border padding then made a streamed region differ from the whole-volume warp by 0.63 here)."""
    from konfai.data.geometry import DisplacementStage
    from konfai.data.transform import RegionContext

    torch.manual_seed(2)
    draw = Elastix(grid_spacing=8, max_displacement=4)
    shape = [24, 24, 24]
    cos, sin = float(np.cos(np.pi / 4)), float(np.sin(np.pi / 4))
    attribute = Attribute()
    attribute["Origin"] = np.zeros(3)
    attribute["Spacing"] = np.ones(3)
    attribute["Direction"] = np.asarray([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]).reshape(-1)
    draw._state_init(0, [list(shape)], [attribute])
    stage, grid = draw.draws[0][0]
    # The worst-case draw: every control value at the +bound, so d = (+4, +4, +4) at every voxel
    # and the combined index reach along the rotated axes is realized, not merely possible.
    draw.draws[0][0] = (DisplacementStage(stage.grid, np.full_like(stage.values, 4.0), stage.order), grid)
    volume = torch.rand(1, *shape)
    whole = draw._compute("case", 0, 0, volume)
    for target in [
        (slice(8, 14), slice(8, 14), slice(8, 14)),
        (slice(0, 24), slice(6, 10), slice(14, 24)),
    ]:
        source = tuple(draw._stream_region_source(0, 0, target, list(shape)))
        block = volume[(slice(None), *source)]
        region = draw._stream_region("case", 0, 0, block, RegionContext(source, target, tuple(shape)))
        torch.testing.assert_close(region, whole[(slice(None), *target)], rtol=0, atol=1e-5)


def test_an_augmentation_group_is_handed_the_case_not_a_clone_of_it(tmp_path: Path) -> None:
    """The copies of a case start as the case tensor itself: a draw that selects a copy hands
    back a tensor of its own, one that does not leaves the case's, and nothing is cloned for
    either. The case tensor is what it was before the draws ran."""
    from konfai.data.augmentation import DataAugmentationsList
    from konfai.data.patching import DatasetManager
    from konfai.utils.dataset import Dataset

    dataset = Dataset(tmp_path / "source", "h5")
    attributes = Attribute()
    attributes["Origin"] = np.zeros(3)
    attributes["Spacing"] = np.ones(3)
    attributes["Direction"] = np.eye(3).reshape(-1)
    dataset.write("CT", "CASE", np.random.default_rng(0).random((1, 6, 7, 8)).astype(np.float32), attributes)
    flip = Flip(f_prob=[1.0, 1.0, 1.0])
    flip.load(0.5)
    # The selection is drawn from the global RNG, so the seed is the fixture: at 0.5 over eight
    # copies one run in 128 selects all of them or none, and the case below covers neither.
    torch.manual_seed(0)
    group = DataAugmentationsList(nb=8)
    group.data_augmentations = [flip]
    manager = DatasetManager(0, "CT", "CT", "CASE", dataset, None, [], [group])
    manager._load([])
    before = manager.data[0].clone()
    manager._load_augmentation_group(1, group)
    selected = flip.who_index[0]
    assert 0 < len(selected) < 8, "the fixture wants selected and unselected copies"
    for slot in range(8):
        copy = manager.augmented_data[slot + 1]
        if slot in selected:
            assert copy.data_ptr() != manager.data[0].data_ptr()
            assert torch.equal(copy, torch.flip(before, dims=[1, 2, 3]))
        else:
            assert copy is manager.data[0]
    assert torch.equal(manager.data[0], before)


def test_an_undeclared_locality_says_what_to_declare() -> None:
    """The base must answer WHOLE_VOLUME for a class nobody described, and the plan prints that
    answer. Told only the kind, a reader cannot tell a stage that truly needs the volume from one
    whose author never declared anything, and the second costs every case a materialization."""
    from konfai.data.augmentation.base import DataAugmentation
    from konfai.data.transform.base import Transform
    from konfai.utils.dataset import Attribute

    class UndeclaredAugmentation(DataAugmentation):
        def _state_init(self, index, shape, cache_attribute) -> None:
            del index, shape, cache_attribute

        def _compute(self, index, a, tensor):
            del index, a
            return tensor

        def _inverse(self, *args, **kwargs):
            return None

    class UndeclaredTransform(Transform):
        def __call__(self, name, tensor, cache_attribute):
            del name, cache_attribute
            return tensor

        def transform_shape(self, group_src, name, shape, cache_attribute):
            del group_src, name, cache_attribute
            return shape

    for reason in (
        UndeclaredAugmentation()._patch_locality(0, 0, Attribute()).reason,
        UndeclaredTransform().patch_locality(Attribute()).reason,
    ):
        assert reason is not None, "the plan would print the kind with no way to act on it"
        assert "locality" in reason


def test_a_copy_the_draw_did_not_select_keeps_its_shape_and_reads_its_own_region() -> None:
    # A draw with prob < 1 keeps state for the copies it selected only: every hook asked about another
    # copy answers as the identity, the shape and the pull map included (the fill pricing walks them all).
    from konfai.data.augmentation import Rotate
    from konfai.utils.dataset import Attribute

    rotate = Rotate(a_min=-10, a_max=10, in_plane=True)
    rotate.load(0.0)
    rotate.state_init(0, [[4, 6, 6], [4, 6, 6]], [Attribute(), Attribute()])
    assert rotate.who_index[0] == []

    target = (slice(0, 2), slice(1, 3), slice(2, 4))
    assert rotate.stream_shape(0, 1, [4, 6, 6]) == [4, 6, 6]
    assert rotate.stream_region_source(0, 1, target, [4, 6, 6]) == list(target)


def test_a_second_group_of_a_case_takes_the_draw_on_its_own_grid() -> None:
    """An image at 2 mm beside its label at 1 mm: the label's copy was cut to the image's shape."""
    permute = Permute()
    permute.load(1.0)
    image = permute.state_init(0, [[2, 3, 4], [2, 3, 4]], [Attribute(), Attribute()])
    label = permute.state_init(0, [[4, 6, 8], [4, 6, 8]], [Attribute(), Attribute()])
    assert label == [[2 * extent for extent in shape] for shape in image]


def test_a_draw_that_hides_its_shape_is_refused() -> None:
    class Halve(DataAugmentation):
        def _state_init(self, index, shapes, caches_attribute):
            return [[extent // 2 for extent in shape] for shape in shapes]

        def _compute(self, name, index, a, tensor):
            return tensor[..., ::2, ::2]

        def _inverse(self, index, a, tensor):
            return tensor

    halve = Halve()
    halve.load(1.0)
    with pytest.raises(AugmentationError, match="_stream_shape"):
        halve.state_init(0, [[4, 4]], [Attribute()])


def test_a_draw_reading_the_header_reads_the_grid_the_chain_lands_on(streaming_dataset_stub) -> None:
    """An Elastix warp is drawn on the grid of what it warps: the chain's landing, not the stored
    header, whichever route served copy 0 and however many times the case was redrawn."""
    from typing import cast

    from konfai.data.augmentation.base import DataAugmentationsList
    from konfai.data.augmentation.spatial import Elastix
    from konfai.data.patching import DatasetManager, DatasetPatch
    from konfai.data.transform import Clip, Resample, TensorCast
    from konfai.utils.dataset import Dataset

    volume = (np.random.default_rng(0).normal(size=(1, 12, 32, 32)) * 40 + 100).astype(np.float32)
    for tail in ([], [Clip(min_value="min", max_value=150.0)]):  # the second keeps copy 0 whole
        warp = Elastix(grid_spacing=8, max_displacement=1)
        warp.load(1.0)
        listed = DataAugmentationsList(nb=1, data_augmentations={})
        listed.data_augmentations = [warp]
        case = DatasetManager(
            index=0,
            group_src="CT",
            group_dest="CT",
            name="CASE_000",
            dataset=cast(Dataset, streaming_dataset_stub(volume)),
            patch=DatasetPatch([4, 16, 16]),
            transforms=[TensorCast(dtype="float32"), Resample(spacing=[1.5, 1.5, 1.5]), *tail],
            data_augmentations_list=[listed],
        )
        # With `align: extent` the resample keeps each extent and derives the spacing: 32 voxels at
        # 1 mm land as 21 at 32/21 mm, which is what the draw's grid must carry.
        landed = [float(x) for x in case.transforms[1]._target_of("CASE_000")[1].spacing_xyz]
        assert landed != [1.0, 1.0, 1.0]
        spacings = []
        for _epoch in range(3):
            spacings.append([float(x) for _stage, grid in warp.draws[0] for x in grid.spacing_xyz][:3])
            case.load(case.transforms, case.data_augmentations_list, load_augmentations=True)
            case.unload()
            case.unload_augmentation()
            case.reset_augmentation()
        assert spacings == [landed] * 3, (tail, spacings)


def test_an_affine_draw_keeps_a_float64_volume_s_digits() -> None:
    """Blended in the block's own precision: sampled on its own voxels, a float64 volume is itself."""
    from konfai.data.augmentation import EulerTransform

    full = (6, 8, 8)
    volume = torch.rand((1, *full), dtype=torch.float64) + 1e-9
    axes = [torch.arange(extent, dtype=torch.float32) for extent in full]
    coordinates = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    sampled = EulerTransform._walk(volume.reshape(1, -1), coordinates, [0, 0, 0], list(full), full)
    assert sampled.dtype == torch.float64
    assert torch.equal(sampled, volume)


def test_a_permute_given_the_wrong_draw_count_is_refused_at_construction() -> None:
    """A configuration mistake stops the build, which names the key, rather than the first draw."""
    with pytest.raises(AugmentationError, match="prob_permute"):
        Permute(prob_permute=[0.5])


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.float16, torch.float32, torch.float64])
def test_cutout_keeps_the_dtype_of_the_group_it_cuts(dtype: torch.dtype) -> None:
    """A label map cut by CutOUT stays a label map: widened to float, the next spatial draw
    interpolated it linearly and wrote labels that are no class."""
    labels = torch.zeros(1, 32, 32, dtype=dtype)
    labels[:, 8:24, 8:24] = 1
    labels[:, 12:20, 12:20] = 3
    draw = CutOUT(0.3, 0.0)
    draw._state_init(0, [[32, 32]], [Attribute()])
    cut = draw._apply(0, 0, labels, (0, 0), (32, 32))
    assert cut.dtype == dtype
    assert torch.equal(cut.double(), torch.where(cut == 0, 0.0, labels.double()))


@pytest.mark.parametrize(
    ("build", "shapes"),
    [
        (lambda: Permute(), [[4, 4]]),
        (lambda: Permute(prob_permute=[0.5]), [[4, 4, 4]]),
        (lambda: Permute(prob_permute=None), [[4, 4, 4]] * 3),
    ],
    ids=["2d", "probabilities", "copies"],
)
def test_a_permute_draw_it_cannot_make_is_an_augmentation_error(build, shapes: list[list[int]]) -> None:
    """The CLI reports a KonfAIError as a message and anything else as a traceback."""
    with pytest.raises(AugmentationError, match="Permute"):
        draw = build()
        draw.load(1.0)
        draw.state_init(0, shapes, [Attribute() for _ in shapes])


def test_a_draw_that_cannot_be_undone_is_an_augmentation_error() -> None:
    with pytest.raises(AugmentationError, match="Elastix cannot be undone"):
        Elastix()._inverse(0, 0, torch.zeros(1, 4, 4, 4))


def test_the_three_axis_flip_draw_is_refused_by_name_on_a_2d_case() -> None:
    """``f_prob`` names three axes by default: a 2-D case fell on torch's error at the first copy."""
    draw = Flip()
    draw.load(1.0)
    with pytest.raises(AugmentationError, match="'Flip' draws on 3 axes"):
        draw.state_init(0, [[5, 6]], [Attribute()])
