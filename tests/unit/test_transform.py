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

"""Tests for ``konfai.data.transform``: Clip, Dilate, Norm, Crop, Standardize, Padding,
Resample, and InferenceStack."""

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from konfai.data.transform import (
    Argmax,
    Canonical,
    Clip,
    Crop,
    Dilate,
    Flatten,
    Flip,
    Gaussian,
    InferenceStack,
    LocalityKind,
    Mask,
    Mean,
    Norm,
    Normalize,
    OneHot,
    Padding,
    Permute,
    Reduce,
    RegionContext,
    Resample,
    SegmentationDisagreement,
    SelectLabel,
    Squeeze,
    StandardDeviation,
    Standardize,
    Statistics,
    Sum,
    TensorCast,
    ThresholdLabels,
    Transform,
    UnNormalize,
    Variance,
    WorldCoordinates,
)
from konfai.utils.dataset import Attribute, Dataset
from konfai.utils.dataset.statistics import nonzero_statistics
from konfai.utils.errors import TransformError

# --------------------------------------------------------------------------------------
# Clip
# --------------------------------------------------------------------------------------


def test_onehot_inverse_argmaxes_the_channel_axis() -> None:
    """The class axis is the channel axis of the [C, *spatial] case: a first extent other than num_classes
    never moves it onto a spatial axis whose extent happens to be num_classes."""
    one_hot = OneHot(num_classes=4)
    for case in (torch.randn(4, 5, 6, 7), torch.randn(3, 4, 6, 7)):
        decoded = one_hot.inverse("seg", case, Attribute())
        assert torch.equal(decoded, case.argmax(0).unsqueeze(0))


def test_onehot_refuses_a_label_map_of_several_channels() -> None:
    # Its output is [num_classes, *spatial], which leaves no axis for a second label map's classes.
    with pytest.raises(TransformError, match="2 channels"):
        OneHot(num_classes=3)("seg", torch.zeros(2, 4, 5, 6), Attribute())


@pytest.mark.parametrize(
    "stage",
    [Argmax(0), Argmax(1), Argmax(-1), Sum(0), Sum(2), Sum(-3), Mean(0), Mean(2)],
    ids=lambda s: f"{type(s).__name__}({s.dim})",
)
def test_an_axis_reduction_predicts_the_shape_it_leaves(stage: Transform) -> None:
    out = stage("case", torch.rand(3, 4, 5, 6), Attribute())
    # A reduction over the channels leaves the spatial extent: the stripped channel axis is folded.
    expected = [4, 5, 6] if stage.dim == 0 else list(out.shape[1:])
    assert stage.transform_shape("group", "case", [4, 5, 6], Attribute()) == expected
    assert stage.output_channels(3) == out.shape[0]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_mean_over_the_channels_is_the_grey_numpy_gives(dtype) -> None:
    # Cellpose's grey image: pixels.mean(axis=-1) of the float32 [y, x, c] image
    colour = np.random.default_rng(0).integers(0, 256, (3, 64, 80)).astype(dtype)
    grey = Mean()("case", torch.from_numpy(colour), Attribute())
    assert grey.dtype == torch.float32 and grey.shape == (1, 64, 80)
    np.testing.assert_allclose(grey[0].numpy(), colour.transpose(1, 2, 0).astype(np.float32).mean(axis=-1), rtol=2e-7)


@pytest.mark.parametrize("cls", [Variance, StandardDeviation])
def test_ensemble_dispersion_keeps_member_axis_for_single_member(cls) -> None:
    # One member spreads 0 in the shape and the dtype several members give.
    transform = cls()
    stack = torch.randint(0, 9, (3, 2, 4, 4), dtype=torch.int16)
    multi, single = transform("x", stack, Attribute()), transform("x", stack[:1], Attribute())
    assert (single.shape, single.dtype) == (multi.shape, multi.dtype)
    assert not single.any()


@pytest.mark.parametrize(
    ("ignore_background", "want"), [(False, [0.0, 1 / 3, 2 / 3, 0.0]), (True, [0.0, 0.0, 0.5, 0.0])]
)
def test_segmentation_disagreement_is_one_minus_the_majority_share(ignore_background: bool, want: list[float]) -> None:
    members = torch.tensor([[[3, 3, 1, 0]], [[3, 0, 2, 0]], [[3, 3, 0, 0]]], dtype=torch.int16)
    got = SegmentationDisagreement(ignore_background)("case", members, Attribute())
    assert tuple(got.shape) == (1, 1, 4)
    torch.testing.assert_close(got[0, 0], torch.tensor(want), rtol=0, atol=1e-7)


def test_clip_resolves_min_and_percentile_bounds() -> None:
    # ``min`` (torch scalar) and ``percentile:<p>`` (numpy scalar) bounds must be coerced to float
    # so the in-place clip assignments are valid for a torch tensor.
    tensor = torch.arange(0, 100, dtype=torch.float32)
    clip = Clip(min_value="min", max_value="percentile:90")

    out = clip("case", tensor.clone(), Attribute())

    assert out.min().item() == pytest.approx(0.0)
    assert out.max().item() == pytest.approx(89.1)
    assert out.dtype == torch.float32


def test_clip_fixed_numeric_bounds() -> None:
    tensor = torch.arange(-50, 50, dtype=torch.float32)
    clip = Clip(min_value=-10.0, max_value=10.0)

    out = clip("case", tensor.clone(), Attribute())

    assert out.min().item() == pytest.approx(-10.0)
    assert out.max().item() == pytest.approx(10.0)


@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32])
@pytest.mark.parametrize(
    "stage",
    [
        Clip(),
        Clip(100.5, 500),
        Clip("min", "max", save_clip_min=True, save_clip_max=True),
        Clip("percentile:5", "percentile:95"),
        Normalize(),
        Normalize(channels=[1]),
        Normalize(percentiles=[5, 95]),
        Standardize(),
        Standardize(nonzero=True, inverse=False),
        UnNormalize(),
        Gaussian(),
        Statistics(),
    ],
    ids=lambda stage: type(stage).__name__,
)
def test_an_intensity_stage_takes_an_unsigned_volume(stage: Transform, dtype: torch.dtype) -> None:
    """torch has no extremum, addition or fill for uint16 and uint32, which an MR is often stored as: the result is
    the int32 volume's, in the type of the volume where the stage keeps it."""
    volume = torch.arange(2 * 4 * 8 * 8, dtype=torch.int32).reshape(2, 4, 8, 8) * 5
    expected = stage("case", volume.clone(), Attribute())
    out = stage("case", volume.to(dtype), Attribute())
    assert out.dtype == (dtype if expected.dtype == torch.int32 else expected.dtype)
    assert torch.equal(out.double(), expected.double())


def test_clip_reads_an_unsigned_volume_under_its_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    volume = torch.arange(64).reshape(1, 4, 4, 4)
    clip = Clip("min", "max", mask="Body")
    monkeypatch.setattr(clip, "read_companion", lambda group, name: ((volume > 9) & (volume < 31)).numpy())
    assert torch.equal(clip("case", volume.to(torch.uint16), Attribute()), volume.clamp(10, 30).to(torch.uint16))


@pytest.mark.parametrize(("bounds", "expected"), [((-1024, 1024), [0, 7, 255]), ((5, 1e6), [5, 7, 255])])
def test_clip_takes_a_bound_the_type_of_the_volume_does_not_hold(bounds: tuple, expected: list[int]) -> None:
    out = Clip(*bounds)("case", torch.tensor([[0, 7, 255]], dtype=torch.uint8), Attribute())
    assert out.dtype == torch.uint8 and out.tolist() == [expected]


# --------------------------------------------------------------------------------------
# Dilate
# --------------------------------------------------------------------------------------


def _dense_cube_dilation(tensor: torch.Tensor, dilate: int) -> torch.Tensor:
    """Reference: dilation via a single dense k**n max-pool (the pre-separable implementation)."""
    data = (tensor > 0).to(torch.float32)
    k = 2 * dilate + 1
    if data.dim() - 1 == 2:
        data = F.max_pool2d(data, kernel_size=k, stride=1, padding=dilate)
    else:
        data = F.max_pool3d(data, kernel_size=k, stride=1, padding=dilate)
    return data.to(tensor.dtype)


@pytest.mark.parametrize("dilate", [1, 2, 5])
@pytest.mark.parametrize("shape", [(1, 24, 30), (2, 12, 20, 18)])
def test_dilate_separable_matches_dense_cube(shape: tuple[int, ...], dilate: int) -> None:
    # The separable 1-D max-pool implementation must be bit-identical to the dense k**n cube it replaces,
    # for both [C,H,W] and [C,D,H,W] inputs and several radii: this is the correctness guarantee that
    # lets the ~14x speedup ship as a transparent optimization.
    torch.manual_seed(0)
    mask = (torch.rand(shape) > 0.7).to(torch.uint8)

    out = Dilate(dilate)("case", mask.clone(), Attribute())
    ref = _dense_cube_dilation(mask, dilate)

    assert torch.equal(out, ref)
    assert out.dtype == mask.dtype
    assert out.shape == mask.shape


def test_dilate_single_voxel_fills_neighbourhood() -> None:
    # A single active voxel dilated by 1 must fill its full 3x3x3 neighbourhood.
    mask = torch.zeros(1, 5, 5, 5, dtype=torch.uint8)
    mask[0, 2, 2, 2] = 1

    out = Dilate(1)("case", mask.clone(), Attribute())

    assert out[0, 1:4, 1:4, 1:4].sum().item() == 27
    assert out.sum().item() == 27


def test_dilate_zero_is_identity() -> None:
    mask = (torch.rand(1, 8, 8, 8) > 0.5).to(torch.uint8)
    out = Dilate(0)("case", mask.clone(), Attribute())
    assert torch.equal(out, mask)


# --------------------------------------------------------------------------------------
# Norm
# --------------------------------------------------------------------------------------


def _stack_attribute() -> Attribute:
    # Geometry of a displacement-field stack: the leading image axis holds the vector components
    # (origin 0 / spacing 1 / identity direction row), the remaining axes carry the fixed grid.
    attribute = Attribute()
    attribute["Origin"] = np.asarray([0.0, 1.0, 2.0, 3.0])
    attribute["Spacing"] = np.asarray([1.0, 2.0, 2.0, 2.0])
    direction = np.eye(4)
    direction[1:, 1:] = np.diag([1.0, -1.0, 1.0])
    attribute["Direction"] = direction.flatten()
    return attribute


def test_norm_reduces_trailing_component_axis_and_geometry() -> None:
    # A stack of 2 displacement fields [N=2, D, H, W, C=3] -> per-sample magnitudes [2, D, H, W].
    tensors = torch.randn(2, 4, 5, 6, 3)
    attribute = _stack_attribute()

    out = Norm()("case", tensors, attribute)

    assert list(out.shape) == [2, 4, 5, 6]
    assert torch.allclose(out, torch.linalg.norm(tensors, dim=-1))
    # The reduced trailing tensor axis is the first geometry axis: it must be dropped.
    assert attribute.get_np_array("Origin").tolist() == [1.0, 2.0, 3.0]
    assert attribute.get_np_array("Spacing").tolist() == [2.0, 2.0, 2.0]
    assert attribute.get_np_array("Direction").tolist() == np.diag([1.0, -1.0, 1.0]).flatten().tolist()


def test_norm_transform_shape_drops_trailing_axis() -> None:
    assert Norm().transform_shape("group", "case", [4, 5, 6, 3], Attribute()) == [4, 5, 6]


# --------------------------------------------------------------------------------------
# Squeeze: transform_shape must track which axis squeeze() drops, so the patch grid folds it
# --------------------------------------------------------------------------------------


def test_flatten_keeps_the_channel_axis_its_planned_shape_counts_on() -> None:
    assert Flatten().transform_shape("group", "case", [4, 5, 6], Attribute()) == [120]
    assert list(Flatten()("case", torch.zeros(2, 4, 5, 6), Attribute()).shape) == [2, 120]


def test_squeeze_channel_axis_leaves_spatial_shape_untouched() -> None:
    # ``shape`` is the channel-stripped spatial shape, so the runtime tensor is [C, 4, 5, 6] and
    # dim 0 squeezes the channel: the spatial grid the patches tile is unchanged.
    assert Squeeze(0).transform_shape("group", "case", [4, 5, 6], Attribute()) == [4, 5, 6]


def test_squeeze_singleton_spatial_axis_is_dropped_from_the_grid() -> None:
    # Runtime tensor [C, 1, 5, 6]; dim 1 is the leading spatial axis (size 1), which squeeze() removes.
    assert Squeeze(1).transform_shape("group", "case", [1, 5, 6], Attribute()) == [5, 6]
    # A negative dim indexes from the back: -1 is the trailing spatial axis.
    assert Squeeze(-1).transform_shape("group", "case", [4, 5, 1], Attribute()) == [4, 5]


def test_squeeze_non_singleton_axis_is_a_no_op() -> None:
    # squeeze() leaves a size>1 axis in place, so the grid must not drop it either.
    assert Squeeze(1).transform_shape("group", "case", [4, 5, 6], Attribute()) == [4, 5, 6]


@pytest.mark.parametrize(
    ("dim", "shape"),
    [(1, [2, 1, 5, 6]), (1, [2, 4, 5, 6]), (0, [1, 4, 5]), (0, [3, 4, 5]), (-4, [1, 4, 5, 6])],
)
def test_squeeze_inverse_puts_back_only_the_axis_it_removed(dim: int, shape: list[int]) -> None:
    # The inverse unsqueezed whatever the squeeze did: of an axis torch kept, it added one past the case's grid.
    # A later squeeze whose inverse never runs must not hand it its own record. The channel axis of a case is kept, one
    # channel, and nothing is put back.
    tensor = torch.arange(float(np.prod(shape))).reshape(shape)
    attribute = Attribute()
    squeeze, kept = Squeeze(dim), Squeeze(dim, inverse=False)
    squeezed = kept("case", squeeze("case", tensor, attribute), attribute)
    if dim % tensor.dim() == 0:
        assert squeezed.shape == tensor.shape
    assert torch.equal(squeeze.inverse("case", squeezed, attribute), tensor)


# --------------------------------------------------------------------------------------
# Crop: transform_shape predicts the spatial crop exactly (patch planning depends on it)
# --------------------------------------------------------------------------------------


def test_crop_transform_shape_matches_spatial_crop() -> None:
    # ``shape`` is already channel-stripped: treating ``shape[0]`` as a channel dim pairs the crop
    # box with ``shape[1:]``, shifting every axis by one and returning a wrong shape.
    attribute = Attribute()
    attribute["box"] = np.array([[2, 3], [1, 1], [4, 2]])  # (start, end-distance) per spatial axis

    out = Crop().transform_shape("CT", "CASE_001", [10, 20, 30], attribute)

    # 10-2-3, 20-1-1, 30-4-2, each spatial axis cropped by its own box row.
    assert out == [5, 18, 24]


def _geometry() -> Attribute:
    attribute = Attribute()
    attribute["Origin"] = np.zeros(3)
    attribute["Spacing"] = np.ones(3)
    attribute["Direction"] = np.eye(3).reshape(-1)
    return attribute


@pytest.mark.parametrize("stage", [Canonical(), Padding([1, 1, 1, 1, 1, 1]), WorldCoordinates()])
def test_a_grid_stage_refuses_a_header_a_squeeze_left_of_another_rank(stage: Transform) -> None:
    # Canonical stopped on an IndexError, Padding padded the channel axis of the squeezed volume and WorldCoordinates
    # stopped on a numpy reshape.
    attribute = _geometry()
    squeezed = Squeeze(1)("case", torch.zeros(1, 1, 5, 6), attribute)
    with pytest.raises(TransformError, match="does not describe a 2-dimensional grid: got 3 value"):
        stage("case", squeezed, attribute)


def test_canonical_refuses_a_header_of_another_rank_as_the_case_is_planned() -> None:
    # The plan reads the shape first, and the remap stopped on an IndexError before the stage was called.
    with pytest.raises(TransformError, match="does not describe a 2-dimensional grid: got 3 value"):
        Canonical().transform_shape("group", "case", [5, 6], _geometry())


def test_canonical_leaves_a_2d_case_as_its_plan_says() -> None:
    attribute = Attribute()
    attribute["Origin"] = np.zeros(2)
    attribute["Spacing"] = np.ones(2)
    attribute["Direction"] = np.eye(2).reshape(-1)
    image, stage = torch.arange(30.0).reshape(1, 5, 6), Canonical()
    assert stage.transform_shape("group", "case", [5, 6], attribute) == [5, 6]
    assert torch.equal(stage("case", image, attribute), image)
    assert torch.equal(stage.inverse("case", image, attribute), image)


@pytest.mark.parametrize("file_format", ["mha", "h5"])
def test_crop_finds_its_box_without_holding_the_volume(tmp_path: Path, monkeypatch, file_format: str) -> None:
    """The box is the SimpleITK one (bounding box of the voxels above the 5th percentile, every
    channel voting), found by bounded passes over the store: no read_data of the volume, and one
    computation per volume however many chains crop it."""
    from konfai.utils.dataset import Dataset

    pytest.importorskip("SimpleITK")
    rng = np.random.default_rng(2)
    volume = np.where(rng.random((2, 30, 25, 20)) < 0.5, -5.0, rng.random((2, 30, 25, 20)) * 100).astype(np.float32)
    dataset = Dataset(tmp_path / "source", file_format)
    dataset.write("CT", "CASE", volume, _geometry())
    threshold = np.percentile(volume, 5)
    expected = np.array([[axis.min(), axis.max()] for axis in np.nonzero((volume > threshold).any(axis=0))])

    reads: list[str] = []
    monkeypatch.setattr(Dataset, "read_data", lambda self, group, name: reads.append(name) or (volume, _geometry()))
    if file_format == "h5":  # h5 serves bounded reads: the volume is never read whole
        monkeypatch.setattr(
            Dataset, "read_data", lambda self, group, name: pytest.fail("Crop must not read the whole volume")
        )
    quantile_calls: list[float] = []
    real_quantile = Dataset.read_data_quantile
    monkeypatch.setattr(
        Dataset, "read_data_quantile", lambda self, g, n, q: quantile_calls.append(q) or real_quantile(self, g, n, q)
    )
    first, second = Crop(), Crop()  # two chains of one case: two Crop instances
    first.set_datasets([dataset])
    second.set_datasets([dataset])
    for crop in (first, second):
        attribute = _geometry()
        # b is the LAST foreground index, so the extent that keeps it is b - a + 1.
        assert crop.transform_shape("CT", "CASE", [30, 25, 20], attribute) == [int(b - a + 1) for a, b in expected]
        assert np.array_equal(Crop._parse_box(attribute["box"])[:, 0], expected[:, 0])
    assert quantile_calls == [0.05], "one scan per volume, shared by every chain"


@pytest.mark.parametrize("before", ["Resample", "Padding", "Canonical"])
def test_a_crop_behind_a_stage_that_moves_the_grid_is_refused_before_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: str
) -> None:
    """Crop measures its box on the stored volume, which is its input only while the stages before it
    leave the stored grid alone. Behind a Resample, a Padding or a Canonical that mirrors the case, that
    box lands on another grid, so the chain is refused as it is planned, before a voxel is written. The
    mirror keeps the extent: only the geometry tells its grid from the stored one."""
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.data.transform import Write

    monkeypatch.chdir(tmp_path)
    volume = np.zeros((24, 28, 32), dtype=np.float32)
    volume[6:20, 4:22, 10:26] = 1.0
    image = sitk.GetImageFromArray(volume)
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Raw" / "P000" / "CT.mha"))
    if before == "Resample":
        stage: Transform = Resample(spacing=[0.5, 0.5, 0.5], interpolation="nearest", inverse=False)
        handed = sitk.Resample(image, [64, 56, 48], sitk.Transform(), sitk.sitkNearestNeighbor, [-0.25] * 3, [0.5] * 3)
    elif before == "Padding":
        stage = Padding(padding=[2] * 6, inverse=False)
        handed = sitk.ConstantPad(image, [2, 2, 2], [2, 2, 2], 0.0)
    else:
        # The identity direction is LPS, which Canonical mirrors along x and y onto RAS.
        stage = Canonical(inverse=False)
        handed = sitk.Flip(image, [True, True, False])
    # What Crop is handed, cut to its own foreground box.
    z, y, x = np.nonzero(sitk.GetArrayFromImage(handed))
    expected = sitk.RegionOfInterest(handed, [int(np.ptp(a)) + 1 for a in (x, y, z)], [int(a.min()) for a in (x, y, z)])
    chains = {"CT": {"CT": [stage, Crop(inverse=False), Write(dataset="./Out:mha")]}}

    with pytest.raises(TransformError, match="'Crop' measures its box on the stored volume"):
        api.transform("CROP", "./Raw:mha", chains, transforms_dir=tmp_path / "Transforms", quiet=True)
        # Reached only when nothing refused: the written volume must then be that region.
        written = sitk.ReadImage(str(tmp_path / "Out" / "P000" / "CT.mha"))
        assert written.GetSize() == expected.GetSize()
        np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(expected))
    assert not (tmp_path / "Out").exists()


def test_a_handed_crop_measures_its_box_on_the_volume_the_stages_before_leave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``handed`` replays the stages before the Crop once on the stored volume and crops to the box it finds
    there: behind a Resample, the resampled volume's
    box, which the stored-box Crop refuses. With ``nonzero`` the box is that of the voxels other than 0 (a
    face of zeros is cut), where the 5th-percentile rule would
    keep a voxel of 0.5 as foreground."""
    sitk = pytest.importorskip("SimpleITK")
    from konfai import api
    from konfai.data.transform import Write

    monkeypatch.chdir(tmp_path)
    volume = np.full((24, 28, 32), 0.5, dtype=np.float32)
    volume[:, :, :10] = 0.0  # a face of zeros along x
    volume[6:20, 4:22, 12:26] = 1.0
    image = sitk.GetImageFromArray(volume)
    (tmp_path / "Raw" / "P000").mkdir(parents=True)
    sitk.WriteImage(image, str(tmp_path / "Raw" / "P000" / "CT.mha"))
    handed = sitk.Resample(image, [64, 56, 48], sitk.Transform(), sitk.sitkNearestNeighbor, [-0.25] * 3, [0.5] * 3)
    z, y, x = np.nonzero(sitk.GetArrayFromImage(handed))
    expected = sitk.RegionOfInterest(handed, [int(np.ptp(a)) + 1 for a in (x, y, z)], [int(a.min()) for a in (x, y, z)])
    resample = Resample(spacing=[0.5] * 3, interpolation="nearest", inverse=False)
    chains = {"CT": {"CT": [resample, Crop(nonzero=True, handed=True, inverse=False), Write(dataset="./Out:mha")]}}

    api.transform("CROP", "./Raw:mha", chains, transforms_dir=tmp_path / "Transforms", quiet=True)

    written = sitk.ReadImage(str(tmp_path / "Out" / "P000" / "CT.mha"))
    assert written.GetSize() == expected.GetSize() == (44, 56, 48)
    np.testing.assert_array_equal(sitk.GetArrayFromImage(written), sitk.GetArrayFromImage(expected))
    np.testing.assert_allclose(written.GetOrigin(), expected.GetOrigin(), rtol=0, atol=1e-9)


def test_a_handed_crop_outside_a_chain_and_a_handed_source_crop_are_refused() -> None:
    with pytest.raises(TransformError, match="both handed and source"):
        Crop(source="SEG", handed=True)
    with pytest.raises(TransformError, match="not bound in a group's chain"):
        Crop(handed=True)._handed_box(Dataset("./Raw", "mha"), "CT", "CASE", [3, 3, 3])


def test_crop_moves_a_read_cases_origin_to_its_box_near_corner(tmp_path: Path) -> None:
    """A read stacks the header as ``Origin_0``/``Spacing_0``/``Direction_0``. The whole-volume call and
    the hook the region routes call must both write ITK's ``RegionOfInterest`` header, and the inverse
    must hand the stored one back."""
    sitk = pytest.importorskip("SimpleITK")
    volume = np.zeros((12, 14, 16), dtype=np.float32)
    volume[3:10, 2:11, 5:13] = 1.0  # foreground box: index (x, y, z) = (5, 2, 3), size (8, 9, 7)
    image = sitk.GetImageFromArray(volume)
    image.SetOrigin((0.5, -1.0, 2.5))
    image.SetSpacing((1.05, 0.95, 1.15))
    # An axis permutation: the origin moves along the direction's columns, not along the array axes.
    image.SetDirection((0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    (tmp_path / "CASE").mkdir()
    sitk.WriteImage(image, str(tmp_path / "CASE" / "CT.mha"))
    dataset = Dataset(tmp_path, "mha")
    data, attribute = dataset.read_data("CT", "CASE")
    assert "Origin_0" in attribute.keys()
    stored = Attribute(attribute)
    crop = Crop()
    crop.set_datasets([dataset])

    shape = crop.transform_shape("CT", "CASE", list(data.shape[1:]), attribute)
    streamed = Attribute(attribute)
    crop.write_stream_cache_attribute(streamed, list(data.shape[1:]), "CASE")
    out = crop("CASE", torch.from_numpy(data.copy()), attribute)

    expected = sitk.RegionOfInterest(sitk.ReadImage(str(tmp_path / "CASE" / "CT.mha")), [8, 9, 7], [5, 2, 3])
    assert list(out.shape[1:]) == shape == list(reversed(expected.GetSize()))
    np.testing.assert_array_equal(out[0].numpy(), sitk.GetArrayFromImage(expected))
    for header in (attribute, streamed):
        np.testing.assert_allclose(header.get_np_array("Origin"), expected.GetOrigin(), rtol=0, atol=1e-9)
        np.testing.assert_allclose(header.get_np_array("Spacing"), expected.GetSpacing(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(header.get_np_array("Direction"), expected.GetDirection(), rtol=0, atol=1e-12)

    back = crop.inverse("CASE", out, attribute)
    assert back.shape == data.shape
    assert attribute == stored


def test_crop_moves_the_origin_along_a_sheared_direction() -> None:
    """A non-orthonormal direction, which an mha round-trips, separates ``D`` from its inverse
    transpose: the origin moves along the direction's own columns."""
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(np.zeros((20, 18, 16), dtype=np.float32))
    image.SetOrigin((0.5, -1.0, 2.5))
    image.SetSpacing((1.05, 0.95, 1.15))
    image.SetDirection((1.0, 0.3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.0))
    attribute = Attribute()
    attribute["Origin"] = np.asarray(image.GetOrigin())
    attribute["Spacing"] = np.asarray(image.GetSpacing())
    attribute["Direction"] = np.asarray(image.GetDirection())
    # Array order (z, y, x): the near index and the margin left after the box.
    attribute["box"] = np.array([[3, 9], [4, 7], [5, 5]])

    Crop().write_stream_cache_attribute(attribute, [20, 18, 16])

    expected = sitk.RegionOfInterest(image, [6, 7, 8], [5, 4, 3])
    np.testing.assert_allclose(attribute.get_np_array("Origin"), expected.GetOrigin(), rtol=0, atol=1e-9)


def _crop_then_pad(volume: np.ndarray, shape: list[int]) -> np.ndarray:
    """mri_synthseg's ``crop_volume(cropping_shape=shape)`` (mode center) then ``pad_volume(padding_shape=shape)``,
    padding 0: the oracle of ``Crop(shape, fill=0)``."""
    low = np.maximum([int((volume.shape[i] - shape[i]) / 2) for i in range(3)], 0)
    high = np.minimum([low[i] + shape[i] for i in range(3)], np.array(volume.shape))
    cropped = volume[low[0] : high[0], low[1] : high[1], low[2] : high[2]]
    before = np.maximum(np.int32(np.floor((np.array(shape) - np.array(cropped.shape)) / 2)), 0)
    after = np.maximum(np.int32(np.ceil((np.array(shape) - np.array(cropped.shape)) / 2)), 0)
    return np.pad(cropped, tuple(zip(before, after, strict=True)), mode="constant", constant_values=0)


def test_a_crop_to_a_shape_is_mri_synthsegs_crop_then_pad_from_the_header_alone() -> None:
    # No dataset holds the case: the centre where the volume is larger, a pad of fill where it is smaller, odd
    # differences split as mri_synthseg splits them; streamed region by region, and undone by the inverse.
    volume = torch.arange(7 * 5 * 6, dtype=torch.float32).reshape(1, 7, 5, 6) + 1
    crop = Crop(shape=[4, 0, 9], fill=0.0)
    attribute = Attribute()

    assert crop.transform_shape("CT", "case", [7, 5, 6], attribute) == [4, 5, 9]
    assert crop.patch_locality(attribute).kind is LocalityKind.REGRID
    cropped = crop("case", volume.clone(), Attribute(attribute))
    assert np.array_equal(cropped[0].numpy(), _crop_then_pad(volume[0].numpy(), [4, 5, 9]))
    for target in ((slice(0, 2), slice(0, 5), slice(0, 9)), (slice(1, 4), slice(2, 4), slice(5, 9))):
        source = crop.stream_region_source("case", target, [7, 5, 6], attribute)
        context = RegionContext(tuple(source), target, (7, 5, 6))
        region = crop.stream_region("case", volume[(slice(None), *source)], context, attribute)
        assert torch.equal(region, cropped[(slice(None), *target)])
    back = crop.inverse("case", cropped, Attribute(attribute))
    assert torch.equal(back[:, 1:5], volume[:, 1:5]) and not back[:, [0, 5, 6]].any()
    with pytest.raises(TransformError, match="shape"):
        Crop(shape=[4, 4, 4], source="BODY")


@pytest.mark.parametrize("fill", [0.0, None])
def test_a_region_far_past_the_volume_pads_only_what_it_covers(monkeypatch, fill) -> None:
    # A crop to a shape far larger than the volume, its inverse and a pad: a region past the volume reads its nearest
    # rows, and the pad holds that region, not the gap between it and them (1.7 GiB for one plane of Crop(shape=[4096,
    # 512, 512]) over a 512^3 volume).
    pad, held = F.pad, []

    def measured(*args, **kwargs):
        out = pad(*args, **kwargs)
        held.append(out.numel())
        return out

    def streamed(read, run, stage, target, attribute):
        held.clear()
        source = read("case", target, [4, 5, 6], attribute)
        region = run("case", volume[(slice(None), *source)], RegionContext(tuple(source), target, (4, 5, 6)), attribute)
        assert max(held) <= 2 * region.numel(), stage
        return region

    volume = torch.arange(1 * 4 * 5 * 6, dtype=torch.float32).reshape(1, 4, 5, 6) + 1
    crop = Crop(shape=[400, 0, 0], fill=fill)
    attribute, back = Attribute(), Attribute()
    crop.transform_shape("CT", "case", [4, 5, 6], attribute)
    back["box"] = np.array([[100, 100], [0, 0], [0, 0]])  # a crop that dropped 100 rows on each side
    padding = Padding([0, 0, 0, 0, 0, 3], mode="replicate" if fill is None else "constant")
    whole = crop("case", volume.clone(), Attribute(attribute))
    restored = crop.inverse("case", volume.clone(), Attribute(back))
    padded = padding("case", volume.clone(), Attribute())
    monkeypatch.setattr(F, "pad", measured)
    for rows in (slice(0, 1), slice(196, 200), slice(399, 400)):  # before the volume, across its start, after it
        target = (rows, slice(0, 5), slice(0, 6))
        region = streamed(crop.stream_region_source, crop.stream_region, "crop", target, attribute)
        assert torch.equal(region, whole[(slice(None), *target)])
    for rows in (slice(0, 1), slice(99, 101), slice(203, 204)):
        target = (rows, slice(0, 5), slice(0, 6))
        region = streamed(crop.stream_region_target, crop.stream_region_inverse, "inverse", target, back)
        assert torch.equal(region, restored[(slice(None), *target)])
    target = (slice(5, 7), slice(0, 5), slice(0, 6))  # past the volume's last row, which the block holds with others
    region = streamed(padding.stream_region_source, padding.stream_region, "padding", target, Attribute())
    assert torch.equal(region, padded[(slice(None), *target)])


def test_crop_inverse_pads_back_a_case_without_geometry() -> None:
    attribute = Attribute()
    attribute["box"] = np.array([[1, 2], [0, 1], [3, 0]])

    back = Crop().inverse("case", torch.ones(1, 4, 5, 6), attribute)

    assert list(back.shape) == [1, 7, 6, 9]
    assert "box" not in attribute


# --------------------------------------------------------------------------------------
# Permute / Flip: geometry
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stage, oracle, spatial",
    [
        (Permute("1|0|2"), lambda sitk, image: sitk.PermuteAxes(image, [0, 2, 1]), (4, 5, 6)),
        (Permute("2|0|1"), lambda sitk, image: sitk.PermuteAxes(image, [1, 2, 0]), (4, 5, 6)),
        (Flip("0"), lambda sitk, image: sitk.Flip(image, [False, False, True]), (4, 5, 6)),
        (Flip("1|2"), lambda sitk, image: sitk.Flip(image, [True, True, False]), (4, 5, 6)),
        (Permute("1|0"), lambda sitk, image: sitk.PermuteAxes(image, [1, 0]), (5, 6)),
        (Flip("0"), lambda sitk, image: sitk.Flip(image, [False, True]), (5, 6)),
    ],
    ids=["permute-yz", "permute-cycle", "flip-z", "flip-xy", "permute-2d", "flip-2d"],
)
def test_permute_and_flip_keep_every_voxel_where_it_sits_in_the_world(stage, oracle, spatial) -> None:
    """A reorientation changes the order voxels are stored in, not where they are: the header it
    records is SimpleITK's, on the whole-volume call and on the hook the region routes call, and the
    inverse hands the stored one back."""
    sitk = pytest.importorskip("SimpleITK")
    rank = len(spatial)
    image = sitk.GetImageFromArray(np.arange(np.prod(spatial), dtype=np.float32).reshape(spatial))
    image.SetOrigin((0.5, -1.0, 2.5)[:rank])
    image.SetSpacing((1.05, 0.95, 1.15)[:rank])
    # Sheared, so a column mixed up with a row or a sign on the wrong axis shows.
    sheared = np.asarray([[1.0, 0.3, 0.0], [0.0, 1.0, 0.0], [0.0, 0.2, 1.0]])[:rank, :rank]
    image.SetDirection(tuple(sheared.reshape(-1)))
    attribute = Attribute()
    attribute["Origin"] = np.asarray(image.GetOrigin())
    attribute["Spacing"] = np.asarray(image.GetSpacing())
    attribute["Direction"] = np.asarray(image.GetDirection())
    stored = Attribute(attribute)
    volume = torch.from_numpy(sitk.GetArrayFromImage(image))[None]

    streamed = Attribute(attribute)
    stage.write_stream_cache_attribute(streamed, list(spatial), "case")
    out = stage("case", volume, attribute)

    expected = oracle(sitk, image)
    np.testing.assert_array_equal(out[0].numpy(), sitk.GetArrayFromImage(expected))
    for header in (attribute, streamed):
        np.testing.assert_allclose(header.get_np_array("Origin"), expected.GetOrigin(), rtol=0, atol=1e-9)
        np.testing.assert_allclose(header.get_np_array("Spacing"), expected.GetSpacing(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(header.get_np_array("Direction"), expected.GetDirection(), rtol=0, atol=1e-12)

    back = stage.inverse("case", out, attribute)
    assert torch.equal(back, volume)
    assert attribute == stored


# --------------------------------------------------------------------------------------
# Standardize
# --------------------------------------------------------------------------------------


def test_standardize_explicit_scalar_stats():
    """Standardize with explicit scalar mean/std must not crash."""
    t = Standardize(lazy=False, mean=[10.0], std=[2.0])
    x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    out = t("c", x.clone(), Attribute())
    assert torch.allclose(out, (x - 10.0) / 2.0)


def test_standardize_explicit_per_channel_stats():
    """Per-channel mean/std broadcast over the channel axis."""
    t = Standardize(lazy=False, mean=[10.0, 20.0], std=[2.0, 4.0])
    x = torch.zeros(2, 3, 4)
    x[0] = 10.0
    x[1] = 20.0
    out = t("c", x.clone(), Attribute())
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)


def _zero_backed_volume() -> torch.Tensor:
    """Three channels with a zero background, a zero inside the foreground, and a channel at one value."""
    rng = np.random.default_rng(3)
    volume = (rng.standard_normal((3, 9, 11, 13)) * 300 + 50).astype(np.float32)
    volume[:, :3] = 0
    volume[1, 5, 5, 5] = 0
    volume[2] = np.where(volume[2] != 0, 7.0, 0.0)
    return torch.from_numpy(volume)


def test_standardize_nonzero_standardizes_each_channel_over_its_non_zero_voxels_to_the_bit() -> None:
    """Each channel over its own non-zero voxels: their mean and population deviation (0 read as 1) as a
    streamed case is seeded with them, applied to them alone, the zeros kept; recorded per channel."""
    volume = _zero_backed_volume()
    attribute = Attribute()
    out = Standardize(nonzero=True, inverse=False)("c", volume.clone(), attribute)
    expected = volume.to(torch.float32, copy=True)
    seed = nonzero_statistics([volume.numpy()])
    for channel, mean, std in zip(expected, *seed.values(), strict=True):
        values = channel[channel != 0]
        channel[channel != 0] = (values - mean) / std
    assert out.dtype is torch.float32
    assert torch.equal(out, expected)
    assert not out[volume == 0].any()
    assert not out[2][volume[2] != 0].any()  # a deviation of 0 read as 1
    assert attribute.get_tensor("Mean").shape == (3,)
    assert float(attribute.get_tensor("Std")[2]) == 1.0
    # A stated number applies to the non-zero voxels alone.
    stated = Standardize(nonzero=True, inverse=False, mean=[0.0], std=[2.0])("c", volume.clone(), Attribute())
    assert torch.equal(stated, torch.where(volume != 0, volume / 2.0, volume))
    # A channel of zeros alone is left as it is.
    assert not Standardize(nonzero=True, inverse=False)("c", torch.zeros(2, 4, 4), Attribute()).any()


@pytest.mark.parametrize(
    ("make", "untraced"),
    [(lambda: Standardize(inverse=False), 2.0), (lambda: Standardize(nonzero=True, inverse=False), 2.0)],
    ids=["measuring", "nonzero"],
)
def test_a_standardize_prices_the_float64_pieces_its_statistics_hold(
    tmp_path: Path, image_attributes, make, untraced: float
) -> None:
    """One row of a [1, 1, 2048, 2048] case is over a piece of the statistics fold (2^18 values), so the piece is
    the whole case, held in float64: its host copy (torch's, ``untraced`` volumes-worth at the plan's four bytes),
    its centred values, and over the non-zero voxels their selection (numpy's, traced). The stage prices them for
    this case, and the whole-volume fallback with it; a CT's pieces are slivers and keep the class's figure."""
    import tracemalloc

    from konfai.data.materialize import CaseMaterializer
    from konfai.data.patching import DatasetManager, DatasetPatch

    array = (np.random.default_rng(0).standard_normal((1, 1, 2048, 2048)) + 3.0).astype(np.float32)
    case_bytes = array.size * 4
    stage = make()
    stage.transform_shape("CT", "CASE", [1, 2048, 2048], Attribute())
    tensor = torch.from_numpy(array.copy())
    tracemalloc.start()
    stage("CASE", tensor, Attribute())
    _, traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    held = traced / case_bytes + untraced
    # The few KiB of Python objects a call makes beside its buffers are no volume's worth.
    assert stage.case_working_multiple("CASE") >= held - 0.01

    sliver = make()
    sliver.transform_shape("CT", "CT_CASE", [300, 512, 512], Attribute())
    assert sliver.case_working_multiple("CT_CASE") == (2.5 if sliver.nonzero else sliver.working_multiple)

    dataset = Dataset(tmp_path / "store", "mha")
    dataset.write("CT", "CASE", array, image_attributes([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))

    # Sixteen channels of one 512 x 512 row: each plane is within the grain, the row of them is not, and the piece is
    # the whole case again. The channels are the case's header's.
    shallow = (np.random.default_rng(1).standard_normal((16, 1, 512, 512)) + 3.0).astype(np.float32)
    dataset.write("CT", "SHALLOW", shallow, image_attributes([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    wide = make()
    wide.set_datasets([dataset])
    wide.transform_shape("CT", "SHALLOW", [1, 512, 512], Attribute())
    tensor = torch.from_numpy(shallow.copy())
    tracemalloc.start()
    wide("SHALLOW", tensor, Attribute())
    _, traced = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    shallow_held = traced / (shallow.size * 4) + untraced
    assert wide.case_working_multiple("SHALLOW") >= shallow_held - 0.01
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="CASE",
        dataset=dataset,
        patch=DatasetPatch([0, 0, 0]),
        transforms=[make()],
        data_augmentations_list=[],
    )
    assert CaseMaterializer(manager).fallback_working_set_bytes() >= (2 + held - 0.01) * case_bytes
    priced = make()
    priced.set_datasets([dataset])
    manager = DatasetManager(
        index=0,
        group_src="CT",
        group_dest="CT",
        name="SHALLOW",
        dataset=dataset,
        patch=DatasetPatch([0, 0, 0]),
        transforms=[priced],
        data_augmentations_list=[],
    )
    assert CaseMaterializer(manager).fallback_working_set_bytes() >= (2 + shallow_held - 0.01) * shallow.size * 4


def test_standardize_nonzero_refuses_an_inverse_and_a_mask() -> None:
    with pytest.raises(TransformError, match="cannot be inverted"):
        Standardize(nonzero=True)
    with pytest.raises(TransformError, match="nonzero=True and mask"):
        Standardize(nonzero=True, inverse=False, mask="MASK")


# --------------------------------------------------------------------------------------
# HistogramMatching
# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------
# Padding: origin bookkeeping
# --------------------------------------------------------------------------------------


def test_padding_shifts_origin_along_the_padded_axes(image_attributes):
    """Each F.pad pair (X, Y, Z) must shift the matching (x, y, z) origin component."""
    attributes = image_attributes([10.0, 20.0, 30.0], [1.0, 2.0, 4.0])

    padded = Padding(padding=[1, 0, 2, 0, 3, 0])("case", torch.zeros(1, 5, 5, 5), attributes)

    assert list(padded.shape) == [1, 8, 7, 6]
    np.testing.assert_allclose(
        attributes.get_np_array("Origin"),
        [10.0 - 1 * 1.0, 20.0 - 2 * 2.0, 30.0 - 3 * 4.0],
    )


def test_padding_after_the_data_keeps_origin(image_attributes):
    """Padding only on the high side of each axis must leave the origin untouched."""
    attributes = image_attributes([10.0, 20.0, 30.0], [1.0, 2.0, 4.0])

    padded = Padding(padding=[0, 2, 0, 0, 0, 1])("case", torch.zeros(1, 5, 5, 5), attributes)

    assert list(padded.shape) == [1, 6, 5, 7]
    np.testing.assert_allclose(attributes.get_np_array("Origin"), [10.0, 20.0, 30.0])


def test_padding_shifts_the_origin_along_a_sheared_direction() -> None:
    """Same rule as the crop, the other way: the pad moves the origin by ``D (-before * spacing)``."""
    sitk = pytest.importorskip("SimpleITK")
    image = sitk.GetImageFromArray(np.zeros((6, 5, 4), dtype=np.float32))
    image.SetOrigin((0.5, -1.0, 2.5))
    image.SetSpacing((1.05, 0.95, 1.15))
    image.SetDirection((1.0, 0.3, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.0))
    attribute = Attribute()
    attribute["Origin"] = np.asarray(image.GetOrigin())
    attribute["Spacing"] = np.asarray(image.GetSpacing())
    attribute["Direction"] = np.asarray(image.GetDirection())

    Padding(padding=[2, 0, 3, 0, 4, 0])("case", torch.zeros(1, 6, 5, 4), attribute)

    expected = sitk.ConstantPad(image, [2, 3, 4], [0, 0, 0])
    np.testing.assert_allclose(attribute.get_np_array("Origin"), expected.GetOrigin(), rtol=0, atol=1e-9)


# --------------------------------------------------------------------------------------
# Resample: spacing / shape
# --------------------------------------------------------------------------------------


def test_resample_to_resolution_transform_shape_missing_spacing_raises():
    """A density change is meaningless without the density it starts from, so it refuses."""
    with pytest.raises(TransformError):
        Resample(spacing=[1.0, 1.0, 1.0]).transform_shape("group", "case", [10, 10, 10], Attribute())


def test_resample_to_shape_needs_no_spacing_at_all():
    """A count is a count. Only a DENSITY change needs the density it starts from.

    Refusing here would cost nothing but would tell the user to
    go and find a geometry for an operation that is a pure resize. With no header the grid is the
    identity, and the map degenerates to the size ratio it always was.
    """
    assert Resample(shape=[4, 5, 6]).transform_shape("group", "case", [10, 10, 10], Attribute()) == [4, 5, 6]
    resized = Resample(shape=[4, 5, 6])("case", torch.zeros(1, 10, 10, 10), Attribute())
    assert list(resized.shape[1:]) == [4, 5, 6]


def test_resample_to_resolution_transform_shape_dimension_mismatch_message():
    """The dimension-mismatch error is raised and its message interpolates the actual shape."""
    attributes = Attribute()
    attributes["Spacing"] = np.asarray([1.0, 1.0], dtype=np.float64)
    with pytest.raises(TransformError) as excinfo:
        Resample(spacing=[1.0, 1.0]).transform_shape("group", "case", [10, 10, 10], attributes)
    message = str(excinfo.value)
    assert "case 'case'" in message and "3-dimensional grid" in message


def test_resample_to_shape_transform_shape_dimension_mismatch_message():
    """A shape resample raises a formatted (f-string) message on a shape/target mismatch."""
    attributes = Attribute()
    attributes["Spacing"] = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
    with pytest.raises(TransformError) as excinfo:
        Resample(shape=[4, 4]).transform_shape("group", "case", [10, 10, 10], attributes)
    message = str(excinfo.value)
    assert "shape of 2 value(s)" in message
    assert "3 spatial axis/axes" in message


def test_resample_to_shape_does_not_mutate_config():
    """transform_shape must not write resolved dims back into the shared instance config."""
    resampler = Resample(shape=[0, 16, 16])
    attributes = Attribute()
    attributes["Spacing"] = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)

    first = resampler.transform_shape("CT", "case_a", [8, 16, 16], Attribute(attributes))
    assert first[0] == 8  # sentinel 0 resolved to the input dim for this call
    # The sentinel has to survive it: the next case is a different volume, and a stage is shared.
    second = resampler.transform_shape("CT", "case_b", [11, 16, 16], Attribute(attributes))
    assert second[0] == 11


def test_resample_to_shape_inverse_without_spacing_metadata():
    """Inverting a resample must not pop a 'Spacing' the forward pass never pushed."""
    resampler = Resample(shape=[4, 4, 4])
    attributes = Attribute()  # no image metadata at all
    tensor = torch.arange(8 * 8 * 8, dtype=torch.float32).reshape(1, 8, 8, 8)

    forward = resampler("case", tensor, attributes)
    assert list(forward.shape) == [1, 4, 4, 4]

    restored = resampler.inverse("case", forward, attributes)
    assert list(restored.shape) == [1, 8, 8, 8]


def test_resample_to_shape_inverse_pops_pushed_spacing():
    """When 'Spacing' exists, the inverse removes the version the forward pass pushed."""
    resampler = Resample(shape=[4, 4, 4])
    attributes = Attribute()
    attributes["Spacing"] = np.asarray([1.0, 1.0, 1.0], dtype=np.float64)
    tensor = torch.zeros(1, 8, 8, 8)

    resampler("case", tensor, attributes)
    # image_shape / shape == 2 on every axis, so the resampled spacing doubles.
    np.testing.assert_allclose(attributes.get_np_array("Spacing"), [2.0, 2.0, 2.0])

    resampler.inverse("case", torch.zeros(1, 4, 4, 4), attributes)
    # The pushed spacing is popped, restoring the original resolution.
    np.testing.assert_allclose(attributes.get_np_array("Spacing"), [1.0, 1.0, 1.0])


# --------------------------------------------------------------------------------------
# InferenceStack / the KonfAIInference loader resolution (the stage itself lives in konfai-apps)
# --------------------------------------------------------------------------------------


def test_inference_stack_super_init_enables_dataset_fallback():
    """InferenceStack must inherit Transform's 'datasets' list for the fallback write path, and writes its stack under
    the group its `name` gives."""
    stack = InferenceStack(dataset="", name="Members", mode="mean")
    assert stack.datasets == []

    written: dict[str, object] = {}

    class _FakeDataset:
        file_format = "mha"  # the stack goes with the output where its form holds it

        def write(self, group, name, data, cache_attribute):
            written["group"] = group
            written["name"] = name
            written["shape"] = tuple(data.shape)

    stack.set_datasets([object(), _FakeDataset()])

    tensors = torch.stack(
        [torch.full((1, 2, 2), 3.0), torch.full((1, 2, 2), 5.0)],
        dim=0,
    )  # shape [2, 1, 2, 2]: two stacked predictions
    out = stack("pred", tensors, Attribute())

    assert written["group"] == "Members"
    assert written["name"] == "pred"
    assert written["shape"] == (2, 2, 2)
    # 'mean' mode averages the two predictions element-wise.
    assert torch.allclose(out, torch.full((1, 2, 2), 4.0))


@pytest.mark.parametrize(
    "build",
    [
        lambda: TensorCast("foo"),
        lambda: TensorCast("nn"),
        lambda: Clip(5.0, 1.0),
        lambda: Clip("MIN", 1.0),
        lambda: Clip(0.0, "percentile:x"),
        lambda: Clip("percentile:150", 1.0),
        lambda: Normalize(min_value=1, max_value=0),
        lambda: Dilate(-1),
        lambda: Dilate(1)("case", torch.zeros(1, 8), Attribute()),
    ],
    ids=[
        "dtype",
        "not-a-dtype",
        "clip-range",
        "clip-string",
        "clip-percentile",
        "clip-percentile-range",
        "normalize-range",
        "dilate",
        "rank",
    ],
)
def test_a_configuration_error_is_a_transform_error(build) -> None:
    """The CLI reports a KonfAIError as a message and anything else as a traceback."""
    with pytest.raises(TransformError):
        build()


def test_a_mask_off_the_grid_it_masks_is_refused_by_name(tmp_path: Path) -> None:
    sitk = pytest.importorskip("SimpleITK")
    path = tmp_path / "mask.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.ones((3, 3), dtype=np.uint8)), str(path))
    with pytest.raises(TransformError, match=r"shape \[1, 3, 3\], where the tensor it masks has \[1, 4, 4\]"):
        Mask(str(path))("case", torch.zeros(1, 4, 4), Attribute())


# --------------------------------------------------------------------------------------
# Finalize transforms are device-transparent (the volume may be blended on the GPU)
# --------------------------------------------------------------------------------------


def test_standardize_inverse_stats_follow_the_volume_and_stay_float32() -> None:
    # The cached stats parse back as float64: without the float32 cast, denormalizing a whole fp16
    # volume would promote it to a float64 copy (4x the memory of the fp16 finalize path).
    attr = Attribute()
    attr["Mean"] = torch.tensor([10.0])
    attr["Std"] = torch.tensor([2.0])
    out = Standardize().inverse("case", torch.ones(1, 4, dtype=torch.float16), attr)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.full((1, 4), 12.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cross-device finalize only applies on CUDA")
def test_finalize_transforms_accept_a_cuda_resident_volume() -> None:
    # GPU accumulation keeps the assembled volume on the device through the whole finalize chain:
    # every default finalize transform must accept a CUDA volume, never assume a CPU tensor.
    volume = torch.rand(1, 4, 4, device="cuda", dtype=torch.float16)

    normalized = Normalize()("case", volume.clone(), Attribute())  # writes Min/Max from CUDA tensors
    assert normalized.device.type == "cuda"

    stats = Attribute()
    stats["Mean"] = torch.tensor([10.0])
    stats["Std"] = torch.tensor([2.0])
    denormalized = Standardize().inverse("case", volume.clone(), stats)
    assert denormalized.device.type == "cuda"

    stats_forward = Attribute()
    stats_forward["Mean"] = torch.tensor([0.5])
    stats_forward["Std"] = torch.tensor([0.25])
    standardized = Standardize()("case", volume.clone(), stats_forward)  # get_tensor stats follow the device
    assert standardized.device.type == "cuda"

    attr = Attribute()
    Statistics()("case", volume, attr)  # writes ImageMin/Max/Mean/Std from CUDA tensors
    assert "ImageMin" in attr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cross-device finalize only applies on CUDA")
def test_clip_percentile_bounds_accept_a_cuda_resident_volume() -> None:
    # ``np.percentile`` cannot coerce a CUDA tensor; percentile bounds must sample from a host view
    # while the clip itself stays on-device.
    tensor = torch.arange(0, 100, dtype=torch.float16, device="cuda")
    out = Clip(min_value="percentile:10", max_value="percentile:90")("case", tensor, Attribute())
    assert out.device.type == "cuda"
    assert float(out.min()) == pytest.approx(9.9, abs=0.1)
    assert float(out.max()) == pytest.approx(89.1, abs=0.1)


# --------------------------------------------------------------------------------------
# Canonical. A reorientation between orthogonal direction cosines is a bijection on the
# voxels, so the property to hold it to is not closeness but exactness.
# --------------------------------------------------------------------------------------

# Deliberately non-cubic on every axis: a cube hides an axis swap, and equal extents make a
# wrong permutation look right.
_CANONICAL_SPATIAL = (9, 10, 11)

# LPS is what Canonical reorients ONTO, so it is the one direction that asks for no flip at all.
_LPS = np.diag([-1.0, -1.0, 1.0])
_RAS = np.eye(3)
# Orthogonal, and neither the identity nor a mirroring: it swaps physical x and z.
_PERMUTING = np.asarray([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
_OBLIQUE = np.asarray(
    [
        [np.cos(np.deg2rad(20.0)), -np.sin(np.deg2rad(20.0)), 0.0],
        [np.sin(np.deg2rad(20.0)), np.cos(np.deg2rad(20.0)), 0.0],
        [0.0, 0.0, 1.0],
    ]
)
# 60 degrees about y: nearer a swap of physical x and z than the identity, so the grid it is resampled
# onto takes the swapped extents, as _PERMUTING's does.
_OBLIQUE_SWAPPING = np.asarray([[0.5, 0.0, np.sqrt(0.75)], [0.0, 1.0, 0.0], [-np.sqrt(0.75), 0.0, 0.5]])
# A direction is orthonormal by definition, not by construction. None of these is, so none of them
# is a bijection on the voxels, and each wears one half of a signed permutation's disguise.
# Mixes two axes at unit weight: the column sums to 1 exactly as a permutation's does, and only its
# flattened peak refuses it.
_SHEARING = _LPS @ np.linalg.inv(np.asarray([[0.5, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]))
# Averages all three axes into each output. Its ROWS sum to unit weight too, so every sum a
# permutation's matrix satisfies, this one satisfies: again only the peak is not there.
_AVERAGING = _LPS @ np.linalg.inv(np.asarray([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]]))
# Reads a whole axis and a fraction of another on top: the peak IS a permutation's, and only the
# weight the column carries besides it refuses it.
_SUPERPOSING = _LPS @ np.linalg.inv(np.asarray([[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]]))


def _canonical_attributes(direction: np.ndarray) -> Attribute:
    # Deliberately anisotropic on every axis, for the reason the extents are non-cubic: a spacing an
    # axis shares with another is a spacing a wrong permutation can carry onto it and look right.
    attributes = Attribute()
    attributes["Origin"] = np.asarray([-3.0, 5.0, 11.0])
    attributes["Spacing"] = np.asarray([1.5, 1.75, 2.0])
    attributes["Direction"] = direction.reshape(-1)
    return attributes


def _ct_like_volume() -> torch.Tensor:
    # Distinct values everywhere: a repeated value could survive a wrong remap by coincidence, and
    # the multiset check below is only as strict as the volume is varied.
    rng = np.random.default_rng(0)
    return torch.from_numpy(rng.standard_normal(_CANONICAL_SPATIAL).astype(np.float32) * 500.0)[None]


@pytest.mark.parametrize(
    "direction, expected",
    [
        # LPS is what Canonical reorients ONTO: the one direction that asks for nothing at all.
        (_LPS, lambda volume: volume),
        # RAS mirrors physical x and y, and physical axis k is array axis dim - 1 - k: array axes 3 and 2.
        (_RAS, lambda volume: volume.flip((3, 2))),
        # Swapping physical x and z transposes the array axes carrying them (3 and 1), and mirrors the
        # two axes the canonical direction is negative on.
        (_PERMUTING, lambda volume: volume.permute(0, 3, 2, 1).flip((2, 3))),
    ],
    ids=["LPS", "RAS", "permuting"],
)
def test_canonical_is_the_exact_index_remap_bit_for_bit(direction: np.ndarray, expected) -> None:
    volume = _ct_like_volume()

    out = Canonical()("case", volume, _canonical_attributes(direction))

    assert torch.equal(out, expected(volume)), "an orthogonal reorientation must be the remap, not near it"


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_an_unsigned_volume_is_reoriented_and_flipped_bit_for_bit(dtype: type) -> None:
    """torch flips no uint16, uint32 or uint64 tensor on the CPU, the types an MR is often stored in."""
    array = (np.iinfo(dtype).max - np.arange(2 * 3 * 4, dtype=dtype)).reshape(1, 2, 3, 4)  # the high bit set
    for stage, attributes in ((Canonical(), lambda: _canonical_attributes(_RAS)), (Flip("1|2"), Attribute)):
        out = stage("case", torch.from_numpy(array.copy()), attributes())
        assert np.array_equal(out.numpy(), np.flip(array, (2, 3))) and out.numpy().dtype == dtype  # both mirror y, x


def test_an_oblique_canonical_keeps_an_int64_label_past_float32() -> None:
    # A nearest pick copies the voxel: a float32 trip would round 2**24 + 1 down to 2**24 in silence.
    volume = torch.full((1, *_CANONICAL_SPATIAL), 2**24 + 1, dtype=torch.int64)

    out = Canonical()("case", volume, _canonical_attributes(_OBLIQUE))

    assert out.dtype == torch.int64
    # The label where the rotated grid meets the source, the zero fill where it does not.
    assert torch.unique(out).tolist() == [0, 2**24 + 1]


@pytest.mark.parametrize(("dtype", "blended"), [(torch.int64, False), (torch.bool, False), (torch.int16, True)])
def test_an_oblique_canonical_picks_labels_by_dtype(dtype: torch.dtype, blended: bool) -> None:
    # An oblique direction is sampled, not remapped, so the dtype decides the interpolation as it does
    # for Resample: an Argmax's int64 and a mask keep their values, an int16 image is blended.
    volume = torch.zeros((1, *_CANONICAL_SPATIAL), dtype=dtype)
    volume[..., _CANONICAL_SPATIAL[-1] // 2 :] = True if dtype is torch.bool else 100

    out = Canonical()("case", volume, _canonical_attributes(_OBLIQUE))

    assert out.dtype == dtype
    assert (len(torch.unique(out)) > 2) is blended


def _image_of(volume: torch.Tensor, attributes: Attribute):
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(volume[0].numpy())
    image.SetOrigin(attributes.get_np_array("Origin").tolist())
    image.SetSpacing(attributes.get_np_array("Spacing").tolist())
    image.SetDirection(attributes.get_np_array("Direction").tolist())
    return image


def _resampled_onto(image, attributes: Attribute, shape: tuple[int, ...]) -> np.ndarray:
    import SimpleITK as sitk

    onto = sitk.Resample(
        image,
        list(reversed(shape)),
        sitk.Transform(),
        sitk.sitkLinear,
        attributes.get_np_array("Origin").tolist(),
        attributes.get_np_array("Spacing").tolist(),
        attributes.get_np_array("Direction").tolist(),
        0.0,
        sitk.sitkFloat32,
    )
    return sitk.GetArrayFromImage(onto)


@pytest.mark.parametrize(
    "direction, shape",
    [(_OBLIQUE, _CANONICAL_SPATIAL), (_OBLIQUE_SWAPPING, (11, 10, 9))],
    ids=["about-z", "about-y"],
)
@pytest.mark.parametrize("sampler", ["itk", "walk"])
def test_an_oblique_canonical_is_sitk_resample_onto_the_grid_it_writes(
    direction: np.ndarray, shape: tuple[int, ...], sampler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resampled onto the geometry it records, both ways, as ``sitk.Resample`` does, on an anisotropic,
    non-cubic grid where index space and world space part. The grid takes the extents of the signed
    permutation nearest the direction. ``walk`` is the sampler off the host."""
    pytest.importorskip("SimpleITK")
    if sampler == "walk":
        monkeypatch.setattr("konfai.data.transform.shape._resample_with_sitk", lambda *args: None)
    attributes = _canonical_attributes(direction)
    source = Attribute(attributes)
    # A smooth field of the WORLD position, so the oracle's interpolation error stays negligible.
    index = np.stack(np.meshgrid(*[np.arange(n) for n in reversed(_CANONICAL_SPATIAL)], indexing="ij"), -1)
    world = (index * np.asarray([1.5, 1.75, 2.0])) @ direction.T + np.asarray([-3.0, 5.0, 11.0])
    field = np.sin(0.4 * world[..., 0]) + np.cos(0.3 * world[..., 1]) + 0.5 * np.sin(0.5 * world[..., 2])
    volume = torch.from_numpy(field.transpose(2, 1, 0).astype(np.float32))[None]
    transform = Canonical()

    out = transform("case", volume, attributes)

    assert tuple(out.shape[1:]) == shape
    expected = _resampled_onto(_image_of(volume, source), attributes, shape)
    np.testing.assert_allclose(out[0].numpy(), expected, rtol=0, atol=1e-4)
    canonical = Attribute(attributes)
    assert transform.inverse_transform_shape(list(shape), attributes) == list(_CANONICAL_SPATIAL)
    back = transform.inverse("case", out, attributes)
    expected = _resampled_onto(_image_of(out, canonical), source, _CANONICAL_SPATIAL)
    np.testing.assert_allclose(back[0].numpy(), expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize("sampler", ["itk", "walk"])
def test_an_oblique_canonical_fills_the_corners_it_uncovers_with_fill(
    sampler: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The corners a turn uncovers take ``fill`` (air, for a CT), every other voxel the value it takes
    without one. The inverse reads a prediction back, not the source, so it keeps zero there."""
    if sampler == "walk":
        monkeypatch.setattr("konfai.data.transform.shape._resample_with_sitk", lambda *args: None)
    # No zero anywhere in the source, so a zero in the default run is a voxel the source does not reach.
    volume = torch.from_numpy(np.random.default_rng(0).uniform(1.0, 100.0, (1, *_CANONICAL_SPATIAL)).astype(np.float32))
    zero_filled, attributes = Canonical(), _canonical_attributes(_OBLIQUE)
    default = zero_filled("case", volume, attributes)
    uncovered = default == 0
    assert bool(uncovered.any()) and not bool(uncovered.all())
    filled, filled_attributes = Canonical(fill=-1024.0), _canonical_attributes(_OBLIQUE)

    out = filled("case", volume, filled_attributes)

    assert bool((out[uncovered] == -1024.0).all())
    assert torch.equal(out[~uncovered], default[~uncovered])
    assert torch.equal(
        filled.inverse("case", default, filled_attributes), zero_filled.inverse("case", default, attributes)
    )


@pytest.mark.parametrize("angle", [1e-6, np.deg2rad(3.0)], ids=["rounding", "3-degrees"])
def test_an_oblique_sagittal_canonical_keeps_its_field_of_view(angle: float) -> None:
    """A sagittal case a little off its axes, as most MR is, is resampled onto the extents its world
    axes carry, as the exact permutation lays them out: only the corners the turn moves out are lost.
    On the source's own array extents, half of this case would fall outside the grid."""
    sagittal = np.asarray([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    turn = np.asarray([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    attributes = Attribute()
    attributes["Origin"] = np.asarray([-20.0, -150.0, -140.0])
    attributes["Spacing"] = np.asarray([2.0, 2.0, 2.0])
    attributes["Direction"] = (turn @ sagittal).reshape(-1)
    volume = torch.from_numpy(np.random.default_rng(0).integers(1, 256, (1, 12, 24, 20), dtype=np.uint8))
    transform = Canonical()

    out = transform("case", volume, attributes)
    back = transform.inverse("case", out, attributes)

    # Physical x, y and z are read from the source's z, x and y.
    assert list(out.shape[1:]) == [24, 20, 12]
    assert float((out != 0).float().mean()) > 0.95
    assert float((back != 0).float().mean()) > 0.95


@pytest.mark.parametrize("direction", [_RAS, _LPS, _PERMUTING], ids=["RAS", "LPS", "permuting"])
def test_canonical_is_a_bijection_on_the_voxels(direction: np.ndarray) -> None:
    # The whole claim, stated as strongly as it can be: reorienting only moves values, so the sorted
    # multiset of them is bit-for-bit the input's. This is what LocalityKind.preserves_statistics lets a
    # later GLOBAL_STAT trust, and it is strictly stronger than comparing statistics: a sampled
    # reorientation can leave a statistic looking right while having moved the values under it.
    volume = _ct_like_volume()

    out = Canonical()("case", volume, _canonical_attributes(direction))

    assert torch.equal(torch.sort(out.flatten())[0], torch.sort(volume.flatten())[0])
    # Reductions that do not depend on the order the voxels are visited in follow bit for bit.
    assert torch.min(out) == torch.min(volume)
    assert torch.max(out) == torch.max(volume)
    assert torch.std(out) == torch.std(volume)
    # A mean does depend on it: float addition is not associative, so summing the SAME multiset along a
    # mirrored axis can land an ulp from summing it along the original one. That is the reduction's
    # traversal, not the remap: reduced in one order, or in a width the order cannot reach, it is 0.
    assert torch.mean(out.double()) == torch.mean(volume.double())


@pytest.mark.parametrize("direction", [_RAS, _LPS, _PERMUTING], ids=["RAS", "LPS", "permuting"])
def test_canonical_round_trips_exactly(direction: np.ndarray) -> None:
    # inverse() undoes a remap with a remap: an exact forward paired with a sampled inverse would put
    # the interpolation error back at prediction time, where the inverse is what the user is handed.
    # It restores the source EXTENT as well as the values: a permutation transposed it on the way out.
    volume = _ct_like_volume()
    attributes = _canonical_attributes(direction)
    transform = Canonical()

    restored = transform.inverse("case", transform("case", volume, attributes), attributes)

    assert restored.shape == volume.shape
    assert torch.equal(restored, volume)
    # And the geometry it popped is the source's, so a chain's stack comes back to the depth it started.
    np.testing.assert_allclose(attributes.get_np_array("Origin"), [-3.0, 5.0, 11.0])
    np.testing.assert_allclose(attributes.get_np_array("Spacing"), [1.5, 1.75, 2.0])
    np.testing.assert_allclose(attributes.get_np_array("Direction"), direction.reshape(-1))


def test_canonical_reorients_onto_the_orientation_it_is_given() -> None:
    # A model trained on arrays in DICOM order wants LPS, the identity: a volume stored RAS, diag(-1, -1, 1), is
    # mirrored on physical x and y (array axes 3 and 2), one already in LPS is left alone; a bad code is refused.
    volume = _ct_like_volume()
    attributes = _canonical_attributes(np.diag([-1.0, -1.0, 1.0]))

    assert torch.equal(Canonical(orientation="LPS")("case", volume, attributes), volume.flip((3, 2)))
    np.testing.assert_allclose(attributes.get_np_array("Direction"), np.eye(3).reshape(-1))
    assert torch.equal(Canonical(orientation="lps")("case", volume, _canonical_attributes(np.eye(3))), volume)
    with pytest.raises(TransformError, match="orientation"):
        Canonical(orientation="RAL")


def test_canonical_records_the_canonical_geometry_from_the_volume_extent() -> None:
    # The new origin is the corner the reorientation mirrors onto, so it is the far end of the extent
    # on each mirrored axis and untouched on the others. A mirroring moves no axis, so the spacing stays.
    attributes = _canonical_attributes(_RAS)

    Canonical()("case", _ct_like_volume(), attributes)

    np.testing.assert_allclose(attributes.get_np_array("Direction"), np.diag([-1.0, -1.0, 1.0]).reshape(-1))
    np.testing.assert_allclose(attributes.get_np_array("Spacing"), [1.5, 1.75, 2.0])
    # Origin (x, y, z) = (-3, 5, 11); spacing (1.5, 1.75, 2.0); extents (x, y, z) = (11, 10, 9).
    np.testing.assert_allclose(
        attributes.get_np_array("Origin"),
        [-3.0 + (11 - 1) * 1.5, 5.0 + (10 - 1) * 1.75, 11.0],
    )


def test_canonical_permuting_records_the_grid_the_remap_lands_on() -> None:
    # An extent and a spacing travel with the axis they belong to, so swapping physical x and z carries
    # the z spacing onto x. What the reorientation preserves is the physical extent: the volume's
    # centre is fixed, so the origin is that centre stepped back by the TARGET half-extent.
    attributes = _canonical_attributes(_PERMUTING)

    Canonical()("case", _ct_like_volume(), attributes)

    np.testing.assert_allclose(attributes.get_np_array("Direction"), np.diag([-1.0, -1.0, 1.0]).reshape(-1))
    # Spacing (x, y, z) = (1.5, 1.75, 2.0) with x and z swapped.
    np.testing.assert_allclose(attributes.get_np_array("Spacing"), [2.0, 1.75, 1.5])
    # Centre = D @ half_extent_in + origin = (8, 7.875, 7.5) + (-3, 5, 11) = (5, 12.875, 18.5); target
    # half-extent = (8, 7.875, 7.5); LPS steps back negatively on x and y, positively on z.
    np.testing.assert_allclose(attributes.get_np_array("Origin"), [13.0, 20.75, 11.0])


@pytest.mark.parametrize(
    "direction, expected",
    [
        (_LPS, list(_CANONICAL_SPATIAL)),
        (_RAS, list(_CANONICAL_SPATIAL)),
        # Swapping physical x and z transposes the extents they carry: array (9, 10, 11) -> (11, 10, 9).
        (_PERMUTING, [11, 10, 9]),
        # An oblique direction is resampled onto the grid of the signed permutation nearest it: a turn
        # of 20 degrees about z keeps the extents, 60 degrees about y swaps those of x and z.
        (_OBLIQUE, list(_CANONICAL_SPATIAL)),
        (_OBLIQUE_SWAPPING, [11, 10, 9]),
    ],
    ids=["LPS", "RAS", "permuting", "oblique", "oblique-swapping"],
)
def test_canonical_folds_the_patch_grid_onto_the_extent_it_produces(direction: np.ndarray, expected: list[int]) -> None:
    # The patch grid is folded from transform_shape, so a permuting case's patches are cut on the grid
    # this returns, which is only the right grid if it is the extent __call__ actually produces.
    transform = Canonical()
    attributes = _canonical_attributes(direction)

    folded = transform.transform_shape("Group", "case", list(_CANONICAL_SPATIAL), attributes)

    assert folded == expected
    assert list(transform("case", _ct_like_volume(), attributes).shape[1:]) == expected


def test_canonical_shape_fold_leaves_the_case_metadata_alone() -> None:
    # The attribute folded through transform_shape is the case's own, before a voxel has been read, and
    # it is what the streamed chain is later seeded from: writing the target geometry here would hand
    # every patch the reorientation's own result as the description of its input.
    attributes = _canonical_attributes(_PERMUTING)
    before = dict(attributes)

    Canonical().transform_shape("Group", "case", list(_CANONICAL_SPATIAL), attributes)

    assert dict(attributes) == before


@pytest.mark.parametrize(
    "direction, kind",
    [
        (_RAS, LocalityKind.ORIENTATION),
        (_LPS, LocalityKind.ORIENTATION),
        # Permuting is an exact remap too: onto a grid of its own, which the patch grid is folded onto.
        (_PERMUTING, LocalityKind.ORIENTATION),
        # Genuinely mixes axes: no remap reproduces it, so it is resampled from the whole volume.
        (_OBLIQUE, LocalityKind.WHOLE_VOLUME),
        # Not orthonormal: no remap is a bijection on the voxels, whatever their columns attest.
        (_SHEARING, LocalityKind.WHOLE_VOLUME),
        (_AVERAGING, LocalityKind.WHOLE_VOLUME),
        (_SUPERPOSING, LocalityKind.WHOLE_VOLUME),
    ],
    ids=["RAS", "LPS", "permuting", "oblique", "shearing", "averaging", "superposing"],
)
def test_canonical_declares_orientation_only_where_it_is_an_exact_index_remap(
    direction: np.ndarray, kind: LocalityKind
) -> None:
    assert Canonical().patch_locality(_canonical_attributes(direction)).kind is kind


def test_canonical_declaration_is_total_on_absent_metadata() -> None:
    # The config-time checks probe with an empty Attribute, and a group carries only what its writer
    # stored: a missing direction must fall to the safe kind rather than raise.
    assert Canonical().patch_locality(Attribute()).kind is LocalityKind.WHOLE_VOLUME


@pytest.mark.parametrize(
    "dtype, preserving",
    [("float64", True), ("float32", True), ("float16", False), ("bfloat16", False), ("int16", False)],
)
def test_tensor_cast_keeps_the_statistics_only_where_it_keeps_every_value(dtype: str, preserving: bool) -> None:
    # The promise lets a later GLOBAL_STAT seed itself from the stored volume, so it holds only where
    # the cast moves no value. The stored dtype is not on the header: the target has to hold whatever
    # a volume is read as.
    assert TensorCast(dtype).patch_locality(Attribute()).statistics_preserving is preserving


def test_a_half_cast_moves_a_ct_value() -> None:
    # What the promise would be hiding: float16 runs out of mantissa at 2048, and a CT reaches 3000.
    volume = torch.tensor([[-1024.0, 137.7, 1500.3, 2999.9]])
    through_half = TensorCast("float16")("CT", volume.clone(), Attribute()).to(torch.float32)
    assert not torch.equal(volume, through_half)
    assert torch.equal(volume, TensorCast("float32")("CT", volume.clone(), Attribute()))


@pytest.mark.parametrize("grid", ["reference:", "reference:   ", "whatever", ""])
def test_reduce_refuses_a_grid_policy_that_names_nothing(grid: str) -> None:
    """``reference:`` alone passes a prefix test and names no case.

    Accepted, it is diagnosed much later by the reduction engine (as a case that is not being
    reduced, which is not what went wrong) after every member's manager has been built.
    """
    with pytest.raises(TransformError, match="grid policy"):
        Reduce(operator="konfai.data.reduction:Mean", output="template", grid=grid)


def test_reduce_reads_a_reference_case_through_the_space_yaml_leaves() -> None:
    """``grid: reference: CASE_000`` is the ordinary YAML spelling, and the space is not part of the name."""
    assert Reduce(operator="konfai.data.reduction:Mean", output="template", grid="reference: CASE_000").grid == (
        "reference:CASE_000"
    )


def test_an_unknown_stage_name_names_both_namespaces_and_the_closest_match() -> None:
    """A misspelled bare stage name is a KonfAI refusal naming the two searched namespaces, never a
    raw AttributeError blaming an internal module with Python's own (wrong) suggestion."""
    from konfai.data.transform import TransformLoader

    with pytest.raises(TransformError, match="No transform or augmentation is named 'Clipp'") as excinfo:
        TransformLoader().get_transform("Clipp", "X")
    assert "Closest name: 'Clip'" in str(excinfo.value)


def test_a_qualified_stage_key_whose_class_is_missing_is_refused_the_same_way() -> None:
    """The bare form is refused by KonfAI; the qualified one fell through to a raw AttributeError.

    Both are the same authoring mistake, and only one of them told the author what to do about it.
    """
    from konfai.data.transform import TransformLoader

    with pytest.raises(TransformError, match="names no 'Missing' in module"):
        TransformLoader().get_transform("konfai.data.transform:Missing", "X")


def test_a_stage_key_naming_a_function_is_refused_as_not_a_class() -> None:
    """A module attribute that is not a class cannot be a stage: building it would call it bare and
    die far away on whatever it returns."""
    from konfai.data.transform import TransformLoader

    with pytest.raises(TransformError, match="names a function, not a stage class"):
        TransformLoader().get_transform("split_expand", "X")


def test_string_encoded_parameters_are_refused_with_their_spelling() -> None:
    """A YAML list where the transform wants its own string encoding must not surface as a bare
    ValueError from int(): the refusal says what the parameter looks like."""
    with pytest.raises(TransformError, match=r'dims: "1\|0\|2"'):
        Permute(dims=[0, 2, 1])  # type: ignore[arg-type]
    with pytest.raises(TransformError, match=r'"\(old,new\)"'):
        SelectLabel(["1->2"])
    assert SelectLabel(["(1,2)", "(3,1)"]).labels == [(1, 2), (3, 1)]
    assert Permute(dims="2|0|1").dims == [0, 3, 1, 2]


def _brats_labels(logits: torch.Tensor) -> torch.Tensor:
    """The BraTS postprocessing written out by hand: sigmoid, 0.5, then 4 where ET is on, else 1 where TC is, else 2
    where WT is."""
    on = torch.sigmoid(logits.float()) >= 0.5
    return torch.where(on[2], 4, torch.where(on[0], 1, torch.where(on[1], 2, 0))).unsqueeze(0).to(torch.uint8)


def test_threshold_labels_is_the_brats_rule_as_a_configuration() -> None:
    logits = torch.randn((3, 6, 7, 8), generator=torch.Generator().manual_seed(7)) * 3
    logits[:, 0, 0, 0] = torch.tensor([0.0, -3.0, -3.0])  # sigmoid(0) is 0.5: TC on, alone
    logits[:, 1, 1, 1] = float("nan")  # on nowhere
    logits[2, 2, 2, 2] = float("nan")  # the other channels decide
    out = ThresholdLabels(labels=[1, 2, 4], priority=[2, 0, 1])("logits", logits, Attribute())
    assert out.dtype is torch.uint8
    assert out.shape == (1, 6, 7, 8)
    assert torch.equal(out, _brats_labels(logits))
    assert (int(out[0, 0, 0, 0]), int(out[0, 1, 1, 1])) == (1, 0)
    assert len({int(label) for label in out.unique()}) == 4
    # The channels' own order when no priority is stated; without the sigmoid the values themselves, 0.5 on.
    on = torch.sigmoid(logits) >= 0.5
    in_order = torch.where(on[0], 1, torch.where(on[1], 2, torch.where(on[2], 4, 0))).unsqueeze(0).to(torch.uint8)
    assert torch.equal(ThresholdLabels(labels=[1, 2, 4])("logits", logits, Attribute()), in_order)
    raw = torch.tensor([[0.5, 0.49, float("nan"), 1.0]])
    expected = torch.tensor([[7, 0, 0, 7]], dtype=torch.uint8)
    assert torch.equal(ThresholdLabels(labels=[7], sigmoid=False)("p", raw, Attribute()), expected)
    assert torch.equal(
        ThresholdLabels(labels=[7], threshold=0.49, sigmoid=False)("p", raw, Attribute())[0, :2],
        raw.new_tensor([7, 7], dtype=torch.uint8),
    )
    assert ThresholdLabels(labels=[1, 2]).output_channels(2) == 1


def test_threshold_labels_refuses_what_a_uint8_map_of_the_channels_cannot_hold() -> None:
    with pytest.raises(TransformError, match=r"\[0, 255\]"):
        ThresholdLabels(labels=[1, 256])
    with pytest.raises(TransformError, match=r"\[0, 255\]"):
        ThresholdLabels(labels=[])
    with pytest.raises(TransformError, match="priority"):
        ThresholdLabels(labels=[1, 2], priority=[0, 0])
    with pytest.raises(TransformError, match="2 channels"):
        ThresholdLabels(labels=[1])("l", torch.zeros(2, 4), Attribute())


def test_a_streamed_mask_refuses_a_mask_off_the_stage_input_grid(tmp_path: Path) -> None:
    """A region of the mask is read where the region of the volume sits, which only means anything
    when the two share a grid; a mask of another extent would be sliced from the wrong place and the
    output would look right. The extent is checked once per case, headers only, at the first region;
    a mask on the grid streams as before."""
    pytest.importorskip("SimpleITK")
    store = Dataset(tmp_path / "source", "mha")
    store.write("CT", "CASE", np.ones((1, 8, 8, 8), dtype=np.float32), _geometry())
    store.write("MASK", "CASE", np.ones((1, 4, 8, 8), dtype=np.uint8), _geometry())  # 4 rows, not 8
    store.write("MASK", "ALIGNED", np.ones((1, 8, 8, 8), dtype=np.uint8), _geometry())
    context = RegionContext(
        source=(slice(0, 2), slice(0, 8), slice(0, 8)),
        target=(slice(0, 2), slice(0, 8), slice(0, 8)),
        source_shape=(8, 8, 8),
    )
    mask = Mask(path="MASK")
    mask.set_datasets([store])
    with pytest.raises(TransformError, match=r"extent \[4, 8, 8\] is not the stage input's \[8, 8, 8\]"):
        mask.stream_region("CASE", torch.ones(1, 2, 8, 8), context, Attribute())
    out = mask.stream_region("ALIGNED", torch.ones(1, 2, 8, 8), context, Attribute())
    assert out.shape == (1, 2, 8, 8)


def test_a_mask_of_one_channel_masks_every_channel_whole_or_by_region(tmp_path: Path) -> None:
    pytest.importorskip("SimpleITK")
    store = Dataset(tmp_path / "source", "mha")
    values = np.ones((1, 8, 8, 8), dtype=np.uint8)
    values[:, :3] = 0
    store.write("MASK", "CASE", values, _geometry())
    mask = Mask(path="MASK", value_outside=-1)
    mask.set_datasets([store])
    volume = torch.arange(2 * 8**3, dtype=torch.float32).reshape(2, 8, 8, 8)
    expected = volume.clone()
    expected[:, :3] = -1

    assert torch.equal(mask("CASE", volume.clone(), Attribute()), expected)
    rows = (slice(2, 5), slice(0, 8), slice(0, 8))
    context = RegionContext(source=rows, target=rows, source_shape=(8, 8, 8))
    region = mask.stream_region("CASE", volume[:, 2:5].clone(), context, Attribute())
    assert torch.equal(region, expected[:, 2:5])


def test_a_streamed_mask_declares_the_windows_of_the_mask_it_will_read(tmp_path: Path, monkeypatch) -> None:
    """Handed the contexts a sweep will hand ``stream_region``, a dataset mask declares to its
    dataset the windows ``stream_region`` then reads, in that order. A ``.mha`` mask has no dataset
    to declare to; a mask no dataset holds declares nothing and raises nothing, the first region's
    read being what raises."""
    pytest.importorskip("SimpleITK")
    store = Dataset(tmp_path / "source", "mha")
    store.write("MASK", "CASE", np.ones((1, 8, 8, 8), dtype=np.uint8), _geometry())
    declared: list = []
    read: list = []
    read_slice = Dataset.read_data_slice
    monkeypatch.setattr(
        Dataset, "plan_region_reads", lambda self, g, n, windows: declared.append((g, n, list(windows)))
    )
    monkeypatch.setattr(
        Dataset, "read_data_slice", lambda self, g, n, s: (read.append(s), read_slice(self, g, n, s))[1]
    )
    contexts = [
        RegionContext(
            source=(slice(z, z + 2), slice(0, 8), slice(0, 8)),
            target=(slice(z, z + 2), slice(0, 8), slice(0, 8)),
            source_shape=(8, 8, 8),
        )
        for z in (0, 2)
    ]
    mask = Mask(path="MASK")
    mask.set_datasets([store])
    mask.plan_region_reads("CASE", contexts)
    for context in contexts:
        mask.stream_region("CASE", torch.ones(1, 2, 8, 8), context, Attribute())
    assert declared == [("MASK", "CASE", read)] and len(read) == 2

    mask.plan_region_reads("ABSENT", contexts)
    Mask(path=str(tmp_path / "none.mha")).plan_region_reads("CASE", contexts)
    assert len(declared) == 1


def test_a_streamed_mha_mask_is_read_by_region_and_never_held_whole(tmp_path: Path, monkeypatch) -> None:
    """A ``.mha`` file mask is one file for every case: the whole-volume path reads it once, the
    streamed path reads each region's part of it and never the whole (a mask read whole beside a
    streamed case would defeat the memory budget the plan priced the case against)."""
    sitk = pytest.importorskip("SimpleITK")
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[2:6, :, :] = 1
    path = tmp_path / "mask.mha"
    sitk.WriteImage(sitk.GetImageFromArray(mask), str(path))
    stage = Mask(path=str(path), value_outside=-1)
    monkeypatch.setattr(stage, "_cached_mha", lambda: pytest.fail("the streamed path read the whole mask"))
    context = RegionContext(
        source=(slice(1, 4), slice(0, 8), slice(0, 8)),
        target=(slice(1, 4), slice(0, 8), slice(0, 8)),
        source_shape=(8, 8, 8),
    )
    out = stage.stream_region("CASE", torch.ones(1, 3, 8, 8), context, Attribute())
    np.testing.assert_array_equal(out[0, :, 0, 0].numpy(), [-1, 1, 1])  # rows 1..3 of the mask: 0, 1, 1
    monkeypatch.undo()
    whole = Mask(path=str(path), value_outside=-1)("CASE", torch.ones(1, 8, 8, 8), Attribute())
    np.testing.assert_array_equal(whole[0, :, 0, 0].numpy(), [-1, -1, 1, 1, 1, 1, -1, -1])


@pytest.mark.parametrize("dtype", [torch.uint16, torch.bool, torch.uint8, torch.int16, torch.float16])
def test_inference_stack_median_picks_the_same_element_whatever_the_dtype(dtype: torch.dtype) -> None:
    """The median of an odd count is one of its members, in the members' dtype, whatever that dtype."""
    stack = torch.tensor([[7, 1], [3, 5], [9, 0]]).to(dtype)
    expected = torch.median(stack.float(), dim=0).values.to(dtype)
    reduced = InferenceStack(dataset="", name="pred", mode="median")._reduce(stack)
    assert reduced.dtype == dtype
    assert torch.equal(reduced, expected)


@pytest.mark.parametrize("mode", ["Median", "max", "seg"])
def test_inference_stack_refuses_a_mode_it_does_not_know(mode: str) -> None:
    """Any mode other than 'median', 'Seg' and 'Labels' reduced by the mean: 'Median' averaged in silence."""
    with pytest.raises(TransformError, match="'mean', 'median', 'Seg' or 'Labels'"):
        InferenceStack(dataset="", name="pred", mode=mode)


def test_gradient_keeps_the_axis_dimension_apart_from_the_channels() -> None:
    """The differences are ``(C, rank, *spatial)`` and the axis dimension is its own.

    Dropped with ``squeeze(0)``, which only fires when the case has ONE channel, a multi-channel
    case would take its norm across the CHANNELS instead of across the axes and hand the writer a
    rank-5 array (on a 3-channel case: [1, 3, 128, 256, 256], refused by OME-Zarr). Every case here
    is four-dimensional, and the channel count is the one the stage declares -- a plan sizes its
    regions from that declaration.
    """
    from konfai.data.transform import Gradient

    attribute = Attribute()
    attribute["Origin"] = np.asarray([0.0, 0.0, 0.0])
    attribute["Spacing"] = np.asarray([1.0, 1.0, 1.0])
    attribute["Direction"] = np.eye(3).astype(np.float64).reshape(-1)

    for channels in (1, 3):
        for per_dim in (False, True):
            stage = Gradient(per_dim=per_dim)
            out = stage("CASE", torch.rand((channels, 8, 16, 16)), Attribute(attribute))
            assert out.dim() == 4, f"{channels} channel(s), per_dim={per_dim}: got shape {list(out.shape)}"
            assert out.shape[0] == stage.output_channels(channels), (
                f"{channels} channel(s), per_dim={per_dim}: writes {out.shape[0]} channels and"
                f" declares {stage.output_channels(channels)}, so a region is sized for the wrong width"
            )
            assert list(out.shape[1:]) == [8, 16, 16]


def test_an_ambiguous_bare_name_warns_with_the_winner_and_the_qualified_loser(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Flip/Permute/Foreign exist in BOTH stage namespaces, and an Expand marker flips which
    one a bare name means: the loader says which class won and how to spell the loser, because with
    default arguments neither the binder nor strict_config would ever say so. The sentence is also
    the stage's plan_note, so a TRANSFORM plan records which class ran."""
    import warnings as warnings_module

    from konfai.data.augmentation import Flip as FlipDraw
    from konfai.data.transform import Flip as FlipTransform
    from konfai.data.transform import TransformLoader

    config = tmp_path / "Config.yml"
    config.write_text("T:\n  transforms:\n    Flip: {}\n    Clip: {}\n")
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")

    with warnings_module.catch_warnings(record=True) as caught:
        warnings_module.simplefilter("always")
        transform = TransformLoader().get_transform("Flip", "T.transforms")
    assert isinstance(transform, FlipTransform)
    messages = [str(warning.message) for warning in caught]
    assert any(
        "konfai.data.transform.Flip" in message and "konfai.data.augmentation:Flip" in message for message in messages
    )
    note = transform.plan_note("G", "case", [4, 4, 4], Attribute())
    assert note is not None and "konfai.data.transform.Flip" in note

    with warnings_module.catch_warnings(record=True) as caught:
        warnings_module.simplefilter("always")
        draw = TransformLoader().get_transform("Flip", "T.transforms", prefer_augmentation=True)
    assert isinstance(draw, FlipDraw)
    assert any("konfai.data.augmentation.Flip" in str(warning.message) for warning in caught)

    with warnings_module.catch_warnings(record=True) as caught:
        warnings_module.simplefilter("always")
        clip = TransformLoader().get_transform("Clip", "T.transforms")
    assert not caught  # an unambiguous name stays silent
    assert clip.plan_note("G", "case", [4, 4, 4], Attribute()) is None


def test_a_repeated_stage_binds_by_occurrence(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated stage is keyed ``Name``, ``Name#2``: each key binds its own block and resolves to
    the class."""
    from konfai.data.transform import Clip, TensorCast, TransformLoader

    config = tmp_path / "Prediction.yml"
    config.write_text(
        "T:\n  transforms:\n"
        "    TensorCast: {dtype: float16}\n"
        "    Clip: {min_value: -1024, max_value: 5000}\n"
        "    TensorCast#2: {dtype: int16}\n"
        "    Clip#2: {min_value: 0, max_value: 10}\n"
    )
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")

    keys = ("TensorCast", "Clip", "TensorCast#2", "Clip#2")
    stages = {key: TransformLoader().get_transform(key, "T.transforms") for key in keys}
    assert [type(stage) for stage in stages.values()] == [TensorCast, Clip, TensorCast, Clip]
    assert [stages[key].dtype for key in ("TensorCast", "TensorCast#2")] == [torch.float16, torch.int16]
    assert [(stages[key].min_value, stages[key].max_value) for key in ("Clip", "Clip#2")] == [(-1024, 5000), (0, 10)]


def test_a_case_statistic_gives_its_other_keys_to_the_class(write_config) -> None:
    # The class reads the keys the stage does not: one neither reads is still reported.
    from konfai.data.transform import TransformLoader
    from konfai.utils.config import strict_config
    from konfai.utils.errors import ConfigError

    stage = "T:\n  transforms:\n    CaseStatistic: {{statistic: 'oracle_support:ScaledRoughness', {}: 0.9}}\n"
    write_config(stage.format("scale"))
    with strict_config("T"):
        assert TransformLoader().get_transform("CaseStatistic", "T.transforms").statistic.scale == 0.9
    write_config(stage.format("scal"))
    with pytest.raises(ConfigError, match=r"'T\.transforms\.CaseStatistic\.scal'"), strict_config("T"):
        TransformLoader().get_transform("CaseStatistic", "T.transforms")


def test_mask_is_the_transform_alone(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The mask draw is PlacedMask: `Mask` names one class, so its bare name resolves without an
    ambiguity warning, before an Expand marker and past it."""
    import warnings as warnings_module

    from konfai.data import augmentation
    from konfai.data.transform import TransformLoader

    assert not hasattr(augmentation, "Mask")
    config = tmp_path / "Config.yml"
    config.write_text("T:\n  transforms:\n    Mask:\n      path: MASK\n")
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")

    for prefer_augmentation in (False, True):
        with warnings_module.catch_warnings(record=True) as caught:
            warnings_module.simplefilter("always")
            stage = TransformLoader().get_transform("Mask", "T.transforms", prefer_augmentation=prefer_augmentation)
        assert isinstance(stage, Mask)
        assert not [w for w in caught if "resolved to" in str(w.message)]


def test_normalize_never_writes_into_the_tensor_it_is_handed() -> None:
    """A patch transform is handed a view of the loaded case, which later patches read again."""
    import torch
    from konfai.data.transform import Normalize
    from konfai.utils.dataset import Attribute

    constant = torch.full((1, 4, 4), 5.0)
    Normalize()("CASE", constant, Attribute())
    assert torch.equal(constant, torch.full((1, 4, 4), 5.0))

    channels = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4)
    before = channels.clone()
    Normalize(channels=[0])("CASE", channels, Attribute())
    assert torch.equal(channels, before)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int16"])
def test_a_rescaling_stage_never_writes_into_the_tensor_it_is_handed(dtype: str) -> None:
    """These stages write their chain into its first result, never into the case they are handed,
    forward or inverse."""
    import torch
    from konfai.data.transform import Normalize, Percentage, Standardize, UnNormalize
    from konfai.utils.dataset import Attribute

    case = (torch.arange(64).reshape(2, 4, 8) % 11).to(getattr(torch, dtype))
    before = case.clone()
    for stage in (Normalize(), Standardize(), Standardize(mean=[1.0, 2.0], std=[3.0, 4.0]), UnNormalize()):
        attribute = Attribute()
        out = stage("CASE", case, attribute)
        assert torch.equal(case, before), type(stage).__name__
        if hasattr(stage, "inverse"):
            handed = out.clone()
            stage.inverse("CASE", out, attribute)
            assert torch.equal(out, handed), type(stage).__name__
    Percentage(baseline=3.0)("CASE", case, Attribute())
    assert torch.equal(case, before)


def test_normalize_yields_a_floating_tensor_from_an_integer_case() -> None:
    """A constant integer case (an MR clipped flat) must reach the network as floats, like any other case."""
    import torch
    from konfai.data.transform import Normalize
    from konfai.utils.dataset import Attribute

    constant = torch.full((1, 4, 4), 5000, dtype=torch.int16)
    out = Normalize(min_value=-1, max_value=1)("CASE", constant, Attribute())
    assert out.dtype == torch.float32 and torch.equal(out, torch.full((1, 4, 4), -1.0))

    ramp = torch.arange(32, dtype=torch.int16).reshape(2, 4, 4)
    out = Normalize(channels=[0], min_value=-1, max_value=1)("CASE", ramp, Attribute())
    assert out.dtype == torch.float32 and out[0].min() == -1 and out[0].max() == 1 and -1 < out[0, 0, 1] < 1


def test_normalize_inverse_maps_back_only_the_channels_it_rescaled() -> None:
    import torch
    from konfai.data.transform import Normalize
    from konfai.utils.dataset import Attribute

    case = torch.tensor([[10.0, 20.0], [100.0, 200.0]])
    attribute = Attribute()
    normalized = Normalize(channels=[0], min_value=0, max_value=1)("CASE", case, attribute)
    back = Normalize(channels=[0], min_value=0, max_value=1).inverse("CASE", normalized, attribute)
    assert torch.equal(back, case)


def test_normalize_maps_a_channel_named_twice_once() -> None:
    """``[1, -1]`` names channel 1 twice on a two-channel case: it is rescaled once, and mapped back once."""
    import torch
    from konfai.data.transform import Normalize
    from konfai.utils.dataset import Attribute

    case = torch.tensor([[100.0, 200.0], [4.0, 5.0]])
    attribute = Attribute()
    stage = Normalize(channels=[1, -1], min_value=0, max_value=1)
    normalized = stage("CASE", case, attribute)
    assert torch.equal(normalized, torch.tensor([[100.0, 200.0], [0.0, 1.0]]))
    assert torch.equal(stage.inverse("CASE", normalized, attribute), case)


@pytest.mark.parametrize("stage", [Flip(), Permute()], ids=["flip", "permute"])
def test_the_three_axis_default_is_refused_by_name_on_a_2d_case(stage) -> None:
    """``Flip()`` and ``Permute()`` name three axes by default: a 2-D case fell on torch's error."""
    with pytest.raises(TransformError, match="axes"):
        stage.transform_shape("CT", "P0", [5, 6], Attribute())
    with pytest.raises(TransformError, match="axes"):
        stage("P0", torch.zeros(1, 5, 6), Attribute())


@pytest.mark.parametrize("rows", [1, 3, 64])
def test_keep_largest_component_keeps_scipys_largest_label_whatever_the_slabs(
    rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Joined across the slabs' faces, the components are scipy's (face connectivity), and of two of one size the
    # first in scan order is kept, as numbering them and taking the first maximum does.
    ndi = pytest.importorskip("scipy.ndimage")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    rng = np.random.default_rng(3)
    foreground = rng.random((12, 9, 11)) > 0.55
    foreground[:, 4, 5] = True  # a column through every slab
    foreground[0, 0, :2] = foreground[11, 8, -2:] = True  # two components of one size
    components, _count = ndi.label(foreground)
    wanted = components == np.argmax(np.bincount(components.ravel())[1:]) + 1
    labels = torch.from_numpy(rng.integers(1, 9, size=(1, *foreground.shape)).astype(np.int32))
    tensor = torch.cat([labels, torch.from_numpy(foreground[None].astype(np.int32))])

    kept = KeepLargestComponent(mask=1, rows=rows)("case", tensor, Attribute())

    assert torch.equal(kept, torch.where(torch.from_numpy(wanted), labels, 0))
    # Without per_label, one component whatever the values it holds.
    from konfai.data.transform.labels import kept_components

    assert kept_components(np.array([[1, 0, 2], [1, 0, 0]]), rows).tolist() == [[True, False, False]] * 2
    with pytest.raises(TransformError, match="from -2 to 1"):  # never wrapped onto channel 0
        KeepLargestComponent(mask=2, rows=rows)("case", tensor, Attribute())
    pair = np.zeros((1, 2, 2), dtype=bool)
    pair[0, 0, 0] = pair[0, 1, 1] = True  # two one-voxel components: the first in scan order
    assert KeepLargestComponent(rows=rows)("case", torch.from_numpy(pair), Attribute()).numpy()[0, 0].tolist() == [
        True,
        False,
    ]
    # SimpleITK numbers the slabs: without it the stage says how to install it when it runs, not on import.
    monkeypatch.setattr("konfai.utils.ITK.sitk", None)
    with pytest.raises(TransformError, match=r"konfai\[itk\]"):
        KeepLargestComponent()("case", torch.from_numpy(pair), Attribute())


def test_keep_largest_component_numbers_a_slab_in_itks_uint32() -> None:
    # Beside the boolean answer, one slab's numbers in ITK's uint32 and a mask of them: int64 numbers, or a widened
    # copy of them to count or index with, were 10 bytes a voxel.
    pytest.importorskip("SimpleITK")
    import tracemalloc

    from konfai.data.transform.labels import kept_components

    foreground = np.zeros((32, 64, 64), dtype=bool)
    foreground[4:28, 8:56, 8:56] = True
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        kept_components(foreground, 64)
        held = tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()
    assert held <= 6.5 * foreground.size


@pytest.mark.parametrize("rows", [1, 4, 64])
@pytest.mark.parametrize("seed", [0, 2, 3])
def test_keep_largest_component_per_label_is_monais_keep_largest_connected_component(rows: int, seed: int) -> None:
    # Touching islands of five labels, joined only to their own label, across the slabs' faces; at 26 a corner
    # joins them too. MONAI keeps whichever of two of one size its sort lands on: these seeds have none.
    transforms = pytest.importorskip("monai.transforms")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    rng = np.random.default_rng(seed)
    labels = torch.from_numpy(rng.integers(1, 6, (1, 11, 9, 10)) * (rng.random((1, 11, 9, 10)) < 0.6))
    for connectivity, hops in ((26, None), (6, 1)):
        wanted = torch.as_tensor(transforms.KeepLargestConnectedComponent(connectivity=hops)(labels.clone()))
        stage = KeepLargestComponent(rows=rows, per_label=True, connectivity=connectivity)
        assert torch.equal(stage("case", labels.clone(), Attribute()), wanted)
        # The labels read from the channel mask names, the values from the others.
        pair = torch.cat([labels * 10, labels])
        stage = KeepLargestComponent(mask=1, rows=rows, per_label=True, connectivity=connectivity)
        assert torch.equal(stage("case", pair, Attribute()), wanted * 10)


@pytest.mark.parametrize(("per_label", "connectivity"), [(False, 6), (False, 26), (True, 6), (True, 26)])
def test_keep_largest_component_holds_what_it_declares_on_the_most_broken_map(
    per_label: bool, connectivity: int
) -> None:
    # One record per component of the volume, beside one slab's numbers: on a map broken into as many components as
    # the configuration allows (every other voxel face to face, one in eight touching, per label a value per voxel and
    # 8 bytes each, every first byte the same), what the numbers, the records and the sort take stays inside the
    # declaration, in one slab and in several.
    import tracemalloc

    pytest.importorskip("SimpleITK")
    from konfai.data.patching.budget import CASE_ELEMENT_BYTES
    from konfai.data.transform import KeepLargestComponent
    from konfai.data.transform.labels import kept_components

    z, y, x = np.indices((32, 32, 32))
    if per_label:
        labels = 256 * np.arange(1, z.size + 1, dtype=np.int64).reshape(z.shape)
    else:
        labels = (z % 2 == 0) & (y % 2 == 0) & (x % 2 == 0) if connectivity == 26 else (z + y + x) % 2 == 0
    stage = KeepLargestComponent(per_label=per_label, connectivity=connectivity)
    tracemalloc.start()
    try:
        for rows in (stage.rows, 4):
            kept_components(labels, rows, per_label, stage.full)
        held = tracemalloc.get_traced_memory()[1] / (labels.size * CASE_ELEMENT_BYTES)
    finally:
        tracemalloc.stop()
    # And the foreground the stage hands it, a bool per voxel that torch holds and the tracer does not see (per_label,
    # the map itself).
    assert held + (0 if per_label else 1 / CASE_ELEMENT_BYTES) <= stage.case_working_multiple("case")


@pytest.mark.parametrize("per_label", [False, True])
def test_keep_largest_component_sends_every_voxel_outside_it_to_0(per_label: bool) -> None:
    # The background is no component, also when the foreground is empty: the values outside are 0.
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    labels = torch.zeros((1, 2, 3, 3), dtype=torch.int16)
    labels[0, 0, 0, :2] = 4
    values = torch.full_like(labels, 7)
    stage = KeepLargestComponent(mask=1, per_label=per_label)
    assert torch.equal(stage("case", torch.cat([values, labels]), Attribute()), values * (labels == 4))
    assert not stage("case", torch.cat([values, torch.zeros_like(labels)]), Attribute()).any()
    # A float label of any value is one, also one whose remainder rounds up to the divisor (-1e-7 % 16 is 16.0).
    floats = torch.tensor([[[[-1e-7, -1e-7, 0.0], [0.0, 0.0, 2.5]]]])
    assert torch.equal(KeepLargestComponent(per_label=True)("case", floats, Attribute()), floats)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.uint64])
def test_keep_largest_component_keeps_an_unsigned_map_bit_for_bit(dtype: type) -> None:
    # torch 2.12 has no where for uint16, uint32 or uint64, 2.15 has: on either the stage keeps such a map in its dtype,
    # its values past the signed half too.
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    top = dtype(np.iinfo(dtype).max)
    kept = KeepLargestComponent()(
        "case", torch.from_numpy(np.array([[[[top, top // 2 + 1, 0, 1]]]], dtype)), Attribute()
    )
    assert kept.numpy().dtype == dtype and kept.numpy().tolist() == [[[[top, top // 2 + 1, 0, 0]]]]


def test_normalize_between_percentiles_is_cellposes_normalize99_and_instansegs_percentile_normalize() -> None:
    rng = np.random.default_rng(0)
    image = (rng.gamma(2.0, 400.0, size=(3, 96, 120))).astype(np.float32)

    # The published Cellpose app's normalize99 of its grey channel.
    grey = image[:1].copy()
    x01, x99 = np.percentile(grey, 1), np.percentile(grey, 99)
    wanted = (grey - x01) / (x99 - x01)
    stage, case = Normalize(percentiles=[1, 99], min_value=0, max_value=1), Attribute()
    assert stage.transform_shape("I", "case", [96, 120], Attribute()) == [96, 120]
    got = stage("case", torch.from_numpy(grey), case)
    np.testing.assert_allclose(got.numpy(), wanted, rtol=0, atol=2e-6)
    assert got.min() < 0 and got.max() > 1  # nothing is clipped
    np.testing.assert_allclose(stage.inverse("case", got.clone(), case).numpy(), grey, rtol=0, atol=1e-3)

    # The published InstanSeg app's percentile_normalize: each channel by its own, one stage a channel.
    wanted = image.copy()
    for c in range(3):
        p_min, p_max = np.percentile(wanted[c], [0.1, 99.9])
        wanted[c] = (wanted[c] - p_min) / max(1e-3, p_max - p_min)
    got, case = torch.from_numpy(image.copy()), Attribute()
    stages = [Normalize(percentiles=[0.1, 99.9], channels=[c], min_value=0, max_value=1) for c in range(3)]
    for stage in stages:
        got = stage("case", got, case)
    np.testing.assert_allclose(got.numpy(), wanted, rtol=0, atol=2e-6)
    for stage in reversed(stages):
        got = stage.inverse("case", got, case)
    np.testing.assert_allclose(got.numpy(), image, rtol=0, atol=1e-3)
    with pytest.raises(TransformError, match="percentiles"):
        Normalize(percentiles=[99, 1])
    with pytest.raises(TransformError, match="lazy and percentiles"):
        Normalize(percentiles=[1, 99], lazy=True)


def _speckled_mask(seed: int, shape: tuple[int, ...] = (160, 200)) -> np.ndarray:
    """Blobs with small holes in them and small objects between them: a smooth field thresholded, then speckled."""
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(seed)
    blobs = ndimage.gaussian_filter(rng.normal(size=shape), 12 / len(shape)) > 0
    return blobs ^ (ndimage.gaussian_filter(rng.normal(size=shape), 2.4 / len(shape)) > 0.45)


def _small(region: torch.Tensor, size: int) -> torch.Tensor:
    """The published Otsu_Nuclei app's ``_small``: the pixels of ``region`` [H, W] whose 4-connected component holds
    ``size`` pixels or fewer, each pixel taking the least id of its component by ``size`` steps of its neighbours'."""

    def shifts(values: torch.Tensor, fill: float) -> list[torch.Tensor]:
        return [
            F.pad(values[1:], (0, 0, 0, 1), value=fill),
            F.pad(values[:-1], (0, 0, 1, 0), value=fill),
            F.pad(values[:, 1:], (0, 1), value=fill),
            F.pad(values[:, :-1], (1, 0), value=fill),
        ]

    height, width = region.shape
    outside = float(height * width + 1)
    ids = torch.arange(1, height * width + 1, dtype=torch.float32).reshape(height, width)
    labels = torch.where(region, ids, outside)
    for _ in range(size):
        least = labels
        for neighbour in shifts(labels, outside):
            least = torch.minimum(least, neighbour)
        labels = torch.where(region, least, outside)
    opened = torch.zeros_like(region)
    for neighbour in shifts(labels, outside):
        opened = opened | (region & (neighbour != outside) & (neighbour != labels))
    index = labels.reshape(-1).long()
    counts = torch.zeros(height * width + 2).scatter_add(0, index, region.reshape(-1).float())
    still_open = torch.zeros(height * width + 2).scatter_reduce(0, index, opened.reshape(-1).float(), reduce="amax")
    return region & (counts[index] <= size).reshape(height, width) & (still_open[index] == 0).reshape(height, width)


@pytest.mark.parametrize("rows", [7, 64])
def test_keep_largest_component_with_a_min_size_removes_the_small_objects_of_a_mask(rows: int) -> None:
    pytest.importorskip("skimage", minversion="0.26")  # max_size
    morphology = pytest.importorskip("skimage.morphology")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    mask = _speckled_mask(0)
    stage = KeepLargestComponent(rows=rows, min_size=65)
    assert stage.transform_shape("M", "case", [160, 200], Attribute()) == [160, 200]
    got = stage("case", torch.from_numpy(mask)[None], Attribute())[0]
    wanted = torch.from_numpy(mask) & ~_small(torch.from_numpy(mask), 64)  # Otsu_Nuclei's remove_small_objects
    assert 0 < int(got.sum()) < int(mask.sum()) and torch.equal(got, wanted)
    assert np.array_equal(got.numpy(), morphology.remove_small_objects(mask, max_size=64, connectivity=1))
    # Every touching pixel joined, in a volume.
    volume = np.random.default_rng(1).random((9, 20, 21)) < 0.12
    got = KeepLargestComponent(rows=rows, connectivity=26, min_size=4)(
        "case", torch.from_numpy(volume)[None], Attribute()
    )
    assert np.array_equal(got[0].numpy(), morphology.remove_small_objects(volume, max_size=3, connectivity=3))


def test_keep_largest_component_per_label_with_a_min_size_removes_the_small_labels() -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    masks = ndimage.label(_speckled_mask(2))[0].astype(np.int32)  # instances, each in one piece
    got = KeepLargestComponent(per_label=True, min_size=15)("case", torch.from_numpy(masks)[None], Attribute())[0]
    # The published Cellpose app's filter (fill_holes_and_remove_small_masks, min_size 15).
    counts = np.unique(masks, return_counts=True)[1][1:]
    wanted = masks.copy()
    wanted[np.isin(masks, np.nonzero(counts < 15)[0] + 1)] = 0
    assert 0 < len(np.unique(wanted)) < len(np.unique(masks)) and np.array_equal(got.numpy(), wanted)


@pytest.mark.parametrize("connectivity", [4, 8, 6, 26])
def test_fill_holes_is_scipys_binary_fill_holes(connectivity: int) -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import FillHoles

    shape = (160, 200) if connectivity in (4, 8) else (12, 40, 44)
    mask = _speckled_mask(3, shape)
    structure = np.ones((3,) * len(shape)) if connectivity in (8, 26) else None
    wanted = ndimage.binary_fill_holes(mask, structure=structure)
    stage = FillHoles(connectivity=connectivity)
    assert stage.transform_shape("M", "case", list(shape), Attribute()) == list(shape)
    # Each channel is a foreground of its own, filled with 1 in its dtype.
    pair = torch.from_numpy(np.stack([mask, ~mask]).astype(np.int16)) * 7
    got = stage("case", pair, Attribute())
    assert wanted.sum() > mask.sum() and np.array_equal(got[0].numpy() != 0, wanted)
    assert np.array_equal(got[1].numpy() != 0, ndimage.binary_fill_holes(~mask, structure=structure))
    assert sorted(got.unique().tolist()) == [0, 1, 7]
    # A wide unsigned label map, which torch 2.12 fills by no mask, is filled the same.
    wide = stage("case", pair.to(torch.uint16), Attribute())
    assert wide.dtype is torch.uint16 and torch.equal(wide.to(torch.int16), got)


def test_fill_holes_up_to_a_size_is_scikit_images_remove_small_holes() -> None:
    pytest.importorskip("skimage", minversion="0.26")  # max_size
    morphology = pytest.importorskip("skimage.morphology")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import FillHoles

    mask = _speckled_mask(0)
    got = FillHoles(max_size=64)("case", torch.from_numpy(mask)[None], Attribute())[0]
    wanted = torch.from_numpy(mask) | _small(torch.from_numpy(~mask), 64)  # Otsu_Nuclei's remove_small_holes
    assert int(got.sum()) > int(mask.sum()) and torch.equal(got, wanted)
    assert np.array_equal(got.numpy(), morphology.remove_small_holes(mask, max_size=64, connectivity=1))
    with pytest.raises(TransformError, match="per_label"):
        FillHoles(per_label=True, max_size=64)


@pytest.mark.parametrize("flood", [0, 1 << 15])
def test_fill_holes_per_label_is_cellposes_fill_of_each_mask(flood: int, monkeypatch: pytest.MonkeyPatch) -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import FillHoles, labels

    monkeypatch.setattr(labels, "_FLOOD", flood)  # every box numbered by ITK, then flooded

    def cellpose(masks: np.ndarray) -> np.ndarray:
        # The published Cellpose app's fill_holes_and_remove_small_masks, its two filters by size aside.
        masks = masks.copy()
        for i, slc in enumerate(ndimage.find_objects(masks.astype(np.int32))):
            if slc is not None:
                masks[slc][ndimage.binary_fill_holes(masks[slc] == (i + 1))] = i + 1
        return masks

    stage = FillHoles(per_label=True)
    masks = ndimage.label(_speckled_mask(4))[0].astype(np.int32)  # instances, each in one piece
    # A ring around an instance, numbered after it and before it: the instance is the ring's either way.
    for ring, inside in ((masks.max() + 1, 3), (masks.max() + 1, masks.max() + 2)):
        masks[10:21, 10:21], masks[12:19, 12:19], masks[14:17, 14:17] = ring, 0, inside
        got = stage("case", torch.from_numpy(masks)[None], Attribute())[0].numpy()
        assert (got[10:21, 10:21] == ring).all() and (got != masks).sum() > 49 and np.array_equal(got, cellpose(masks))
    volume = ndimage.label(_speckled_mask(5, (10, 40, 44)))[0].astype(np.float32)
    got = stage("case", torch.from_numpy(volume)[None], Attribute())[0].numpy()
    assert (got != volume).any() and np.array_equal(got, cellpose(volume))
    with pytest.raises(TransformError, match="no integers"):  # ITK would number 2.5 as 2 and fill nothing
        stage("case", torch.from_numpy(volume + 0.5)[None], Attribute())


@pytest.mark.parametrize("rows", [1, 64])
def test_keep_largest_component_per_label_keeps_the_first_of_two_of_one_size(rows: int) -> None:
    pytest.importorskip("SimpleITK")
    from konfai.data.transform import KeepLargestComponent

    labels = torch.zeros((1, 4, 3, 3), dtype=torch.int16)
    labels[0, 0, 0, 0] = labels[0, 1, 1, 1] = labels[0, 3, 2, 2] = 2  # the first two by a corner, across a face
    labels[0, 1, 1, 2] = labels[0, 3, 0, 0] = 5  # the first beside a 2, which it does not join
    full = KeepLargestComponent(rows=rows, per_label=True, connectivity=26)("case", labels, Attribute())
    face = KeepLargestComponent(rows=rows, per_label=True)("case", labels, Attribute())
    assert full.nonzero().tolist() == [[0, 0, 0, 0], [0, 1, 1, 1], [0, 1, 1, 2]]
    assert face.nonzero().tolist() == [[0, 0, 0, 0], [0, 1, 1, 2]]
    with pytest.raises(TransformError, match="per_label reads its labels from one channel"):
        KeepLargestComponent(per_label=True)("case", labels.expand(2, -1, -1, -1), Attribute())
    with pytest.raises(TransformError, match="connectivity=18"):
        KeepLargestComponent(connectivity=18)


def test_a_rounding_cast_is_numpys_rint() -> None:
    # Half to even, where a plain cast truncates; the values it moves are no statistic a later stage may reuse.
    values = torch.tensor([[-1.5, -0.5, 0.5, 1.5, 2.5, 2.6]])
    cast = TensorCast("int16", round=True, inverse=False)
    assert np.array_equal(cast("case", values, Attribute()).numpy(), np.rint(values.numpy()).astype(np.int16))
    assert not cast.patch_locality(Attribute()).preserves_statistics


@pytest.mark.parametrize("stage", [Normalize(), Standardize(), Standardize(nonzero=True, inverse=False)])
def test_a_case_that_holds_nan_is_refused_by_the_stages_that_scale_it(stage) -> None:
    volume = torch.rand(1, 4, 5, 6)
    volume[0, 1, 2, 3] = float("nan")
    with pytest.raises(TransformError, match=r"'P'.*holds NaN"):
        stage("P", volume, Attribute())
