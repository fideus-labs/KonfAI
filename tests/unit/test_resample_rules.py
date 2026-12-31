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

"""Other libraries' resampling, to the bit: scipy's zoom and scikit-image's resize (``konfai.data.spline``), the grid
rules of ``Resample(grid=...)``, ``interpolation: nearest_even`` (torch's ``grid_sample``) and
``Canonical(resample=False)`` (nibabel's ``as_closest_canonical``). Each reference library is optional: its test
skips where it is not installed."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from konfai.data import spline
from konfai.data.geometry import Grid
from konfai.data.transform import Canonical, LocalityKind, Resample
from konfai.data.transform import resample as resample_module
from konfai.data.transform.base import RegionContext
from konfai.data.transform.resample import _RuleGrid
from konfai.utils.dataset import Attribute
from konfai.utils.errors import TransformError
from oracle_support import assert_same_as_scipy, geometry, resample_faces, resize, zoom

_RNG = np.random.default_rng(7)
_VOLUME = (_RNG.normal(size=(13, 17, 11)) * 100).astype(np.float64)


def _ndi():
    return pytest.importorskip("scipy.ndimage")


@pytest.mark.parametrize("order", [0, 1, 3])
@pytest.mark.parametrize("corners", [False, True], ids=["extent", "corners"])
@pytest.mark.parametrize("shape", [(20, 9, 11), (7, 30, 5), (1, 4, 30)])
def test_zoom_is_scipys_to_the_bit(order: int, corners: bool, shape: tuple[int, ...]) -> None:
    ndi = _ndi()
    want = ndi.zoom(_VOLUME, np.divide(shape, _VOLUME.shape), order=order, mode="nearest", grid_mode=not corners)
    assert_same_as_scipy(zoom(_VOLUME, shape, order, corners), want)


@pytest.mark.parametrize("shape", [(20, 9, 11), (7, 30, 5)])
def test_resize_is_skimages_to_the_bit(shape: tuple[int, ...]) -> None:
    want = pytest.importorskip("skimage.transform").resize(_VOLUME, shape, 3, mode="edge", anti_aliasing=False)
    assert_same_as_scipy(resize(_VOLUME, shape, 3), want)


@pytest.mark.parametrize(("shape", "order"), [((30, 50, 20), 3), ((30, 50, 20), 1)])
def test_resample_faces_resizes_each_channel_as_scikit_image(shape: tuple[int, ...], order: int) -> None:
    data = (_RNG.normal(size=(2, 12, 40, 33)) * 300).astype(np.float32)
    want = np.stack([resize(channel.astype(np.float64), shape, order) for channel in data])
    np.testing.assert_array_equal(resample_faces(data, shape, order, None), want)


@pytest.mark.parametrize(("shape", "axis"), [((40, 60, 66), 0), ((12, 70, 20), 2)])
def test_resample_faces_resizes_slices_alone_then_picks_the_axis_apart_by_nearest_neighbour(
    shape: tuple[int, ...], axis: int
) -> None:
    data = (_RNG.normal(size=(1, 12, 40, 33)) * 300).astype(np.float32)
    out = resample_faces(data, shape, 3, axis)
    source = np.moveaxis(data[0].astype(np.float64), axis, 0)
    plane = tuple(extent for a, extent in enumerate(shape) if a != axis)
    for k, picked in enumerate(np.moveaxis(out[0], axis, 0)):
        # the output slice k reads the input slice nearest its centre, n / m (k + 1/2) - 1/2, rounded half up
        j = min(int(np.floor(source.shape[0] / shape[axis] * (k + 0.5) - 0.5 + 0.5)), source.shape[0] - 1)
        np.testing.assert_array_equal(picked, resize(source[max(j, 0)], plane, 3))


@pytest.mark.parametrize(
    ("current", "new", "apart"),
    [
        ((3, 1, 1), (1, 1, 1), None),  # a ratio of 3 is not over the threshold
        ((1, 1, 1), (5, 1, 1), 0),  # judged on the second spacing when the first is isotropic
        ((0.5, 0.5, 0.5), (1, 1, 1), None),
        ((4, 1, 4), (1, 1, 1), None),  # two coarsest axes: none apart
        ((1, 1, 6), (1, 1, 1), 2),
    ],
)
def test_the_axis_resampled_apart_is_the_only_one_over_three_times_the_finest(
    current: tuple, new: tuple, apart
) -> None:
    assert spline.separate_axis(list(current), list(new)) == apart


# A case as SimpleITK reads it: (z, y, x), spacing (x, y, z).
_ANISOTROPIC = ([0.7, 0.7, 4.0], (12, 40, 33))
_PELVIS = ([1.0, 1.0, 2.5], (16, 40, 33))


@pytest.mark.parametrize(
    ("case", "interpolation", "back"),
    [
        (_PELVIS, "bspline", None),
        (_ANISOTROPIC, "bspline", None),
        (_ANISOTROPIC, "linear", None),
        # the image by B-spline, the logits carried back by order 1
        (_PELVIS, "bspline", "linear"),
        (_ANISOTROPIC, "bspline", "linear"),
    ],
)
def test_a_resample_on_the_faces_grid_counts_its_voxels_and_comes_back(
    case, interpolation: str, back: str | None
) -> None:
    """``grid: faces`` counts ``round(s / s' * n)`` voxels per axis, resamples them through
    the faces grid's ``resample_region`` (the coarse axis apart where it is over the threshold), and its inverse brings the
    case back onto its own grid."""
    spacing, shape = case
    plans = [1.0, 1.0, 3.0]
    order = 3 if interpolation == "bspline" else 1
    data = (_RNG.normal(size=(1, *shape)) * 300).astype(np.float32)
    stage = Resample(spacing=plans, grid="faces", interpolation=interpolation, inverse_interpolation=back)
    attribute = Attribute(geometry([3.0, -2.0, 7.0], spacing, None))
    out = stage("case", torch.from_numpy(data.copy()), attribute)
    counted = tuple(round(s / p * n) for n, s, p in zip(shape, spacing[::-1], plans[::-1], strict=True))
    assert tuple(out.shape[1:]) == counted
    axis = spline.separate_axis(list(spacing[::-1]), list(plans[::-1]))
    if interpolation == "bspline" or axis is not None:
        np.testing.assert_array_equal(out.numpy(), resample_faces(data, counted, order, axis).astype(np.float32))
    restored = stage.inverse("case", out.clone(), attribute)
    assert tuple(restored.shape[1:]) == shape


def test_the_way_back_judges_the_axis_apart_on_the_grid_read_or_on_the_case_s() -> None:
    """A case thick along x on a grid thick along z: the way back resamples z apart, or x under ``case_axis_first``."""
    for first, axis in ((False, 0), (True, 2)):
        stage = Resample(
            spacing=[1.0, 1.0, 5.0], grid="faces", interpolation="bspline", inverse_interpolation="linear",
            case_axis_first=first,
        )  # fmt: skip
        attribute = Attribute(geometry([0.0, 0.0, 0.0], [6.0, 1.0, 1.0], None))
        read = stage("case", torch.from_numpy(_RNG.normal(size=(1, 30, 20, 8)).astype(np.float32)), attribute)
        back = stage.inverse("case", read.clone(), attribute)
        want = resample_faces(read.numpy(), (30, 20, 8), 1, axis).astype(np.float32)
        np.testing.assert_array_equal(back.numpy(), want)
    with pytest.raises(TransformError, match="case_axis_first"):
        Resample(spacing=[1.0, 1.0, 5.0], case_axis_first=True)


def _zoomed(volume: np.ndarray, spacing: list[float], card: bool = False, **kwargs) -> torch.Tensor:
    stage = Resample(spacing=spacing, **kwargs)
    if card:
        stage.to(0)
    return stage("case", torch.from_numpy(volume), Attribute(geometry([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], None)))


def test_a_mask_zoomed_linearly_holds_every_pixel_its_blend_reaches() -> None:
    mask = np.zeros((1, 1, 1, 2), dtype=bool)
    mask[..., 1] = True
    out = _zoomed(mask, [2 / 3, 1.0, 1.0], grid="zoom", interpolation="linear")
    assert out.dtype == torch.bool and out.flatten().tolist() == [False, True, True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", ["float32", "int16", "uint16", "uint8"])
@pytest.mark.parametrize("grid", ["faces", "zoom"])
@pytest.mark.parametrize("spacing", [[0.7, 1.6, 1.2], [1.0, 0.8, 4.0]])
def test_a_spline_gives_the_card_the_processor_s_values_and_leaves_a_full_one(
    spacing, grid: str, dtype: str, monkeypatch
) -> None:
    volume = np.abs(_RNG.normal(size=(2, 30, 41, 37)) * 80).astype(dtype)
    want = _zoomed(volume, spacing, grid=grid, interpolation="bspline")
    seen: list[str] = []
    real = resample_module.resample_region

    def run(window: torch.Tensor, *args) -> torch.Tensor:
        seen.append(window.device.type)
        if window.is_cuda and len(seen) > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(window, *args)

    assert torch.equal(_zoomed(volume, spacing, True, grid=grid, interpolation="bspline"), want)
    monkeypatch.setattr(resample_module, "resample_region", run)
    assert torch.equal(_zoomed(volume, spacing, True, grid=grid, interpolation="bspline"), want)
    assert seen == ["cuda", "cuda", "cpu", "cpu"]


def test_a_spline_resample_streams_and_a_faces_b_spline_asks_for_its_input_s_range() -> None:
    def declared(stage: Resample, spacing: list[float]) -> tuple[LocalityKind, frozenset[str]]:
        locality = stage.patch_locality(Attribute(geometry([0.0] * 3, spacing, None)))
        return locality.kind, locality.stat_keys

    ranged = (LocalityKind.REGRID, frozenset({"NanMinPerChannel", "NanMaxPerChannel"}))
    assert declared(Resample(spacing=[1.0, 1.0, 3.0], grid="faces", interpolation="bspline"), [1.0, 1.0, 2.5]) == ranged
    plain = (LocalityKind.REGRID, frozenset())
    assert declared(Resample(spacing=[1.0, 1.0, 3.0], grid="faces", interpolation="bspline"), [1.0, 1.0, 3.0]) == plain
    # scipy's zoom clips nothing; linear on the faces grid is ITK's, or slices resized apart, each clipped alone.
    assert declared(Resample(spacing=[1.5, 1.5, 1.5], grid="zoom", interpolation="bspline"), [0.8, 0.8, 2.5]) == plain
    assert declared(Resample(spacing=[1.0, 1.0, 3.0], grid="faces"), [1.0, 1.0, 2.5]) == plain
    linear = Resample(spacing=[1.0, 1.0, 1.0], grid="faces", interpolation="linear")
    assert declared(linear, [0.7, 0.7, 4.0]) == plain
    # Unstated, the interpolation is the dtype's, which only the tensor tells: held whole.
    assert declared(Resample(spacing=[1.0, 1.0, 1.0], grid="faces"), [0.7, 0.7, 4.0])[0] == LocalityKind.WHOLE_VOLUME
    assert declared(Resample(spacing=[1.0, 1.0, 1.0], grid="faces", interpolation="bspline"), [0.7, 0.7, 4.0]) == plain


def test_zoom_counts_and_samples_as_scipy_and_records_the_zoomed_spacing() -> None:
    """``ndimage.zoom`` (corners aligned) by ``s / s'``, the header's
    columns divided by that zoom, voxel 0 where it was."""
    ndi = _ndi()
    spacing, wanted = np.array([0.79, 0.79, 2.5]), np.array([1.5, 1.5, 1.5])
    data = (_RNG.normal(size=(1, 16, 40, 33)) * 300).astype(np.float32)
    factor = (spacing / wanted)[::-1]

    stage = Resample(spacing=wanted.tolist(), grid="zoom", interpolation="bspline")
    attribute = Attribute(geometry([3.0, -2.0, 7.0], spacing.tolist(), None))
    out = stage("case", torch.from_numpy(data.copy()), attribute)
    want = ndi.zoom(data[0].astype(np.float64), factor, order=3, mode="nearest").astype(np.float32)
    np.testing.assert_array_equal(out[0].numpy(), want)
    np.testing.assert_array_equal(attribute.get_np_array("Spacing"), spacing / (spacing / wanted))
    np.testing.assert_array_equal(attribute.get_np_array("Origin"), [3.0, -2.0, 7.0])

    # Linear streams through ITK's sampler on the grid zoom sampled, not on the header it records.
    linear = Resample(spacing=wanted.tolist(), grid="zoom")
    case = Attribute(geometry([3.0, -2.0, 7.0], spacing.tolist(), None))
    out = linear("case", torch.from_numpy(data.copy()), case)
    want = ndi.zoom(data[0].astype(np.float64), factor, order=1, mode="nearest")
    np.testing.assert_allclose(out[0].numpy(), want, rtol=0, atol=1e-3)
    back = linear.inverse("case", out.clone(), case)
    want_back = ndi.zoom(want, np.divide(data.shape[1:], want.shape), order=1, mode="nearest")
    np.testing.assert_allclose(back[0].numpy(), want_back, rtol=0, atol=1e-3)


@pytest.mark.parametrize("spacing", [1.302083333, 0.9765625, 0.75, 3.0])
def test_labels_back_from_the_zoom_grid_take_scipys_side_of_a_tie(spacing: float) -> None:
    """An axis that goes back from an even to an odd extent reads its center halfway between two pixels: scipy's own
    rounding picks the side, whole and by regions, whatever the origin."""
    ndi = _ndi()
    for extent in range(41, 260, 2):
        case = Attribute(geometry([-131.7, 12.3, 7.1], [spacing, 1.0, 1.0], None))
        stage = Resample(spacing=[1.0, 1.0, 1.0], grid="zoom")
        shape = stage("case", torch.zeros((1, 2, 3, extent)), case).shape
        labels = torch.arange(shape[-1]).expand(shape).clone()
        want = ndi.zoom(labels[0].numpy().astype(np.float64), (1, 1, extent / shape[-1]), order=0, mode="nearest")
        region = (slice(0, 2), slice(1, 3), slice(extent // 2 - 1, extent // 2 + 2))
        read = tuple(stage.stream_region_target("case", region, list(shape[1:]), case))
        context = RegionContext(read, region, tuple(shape[1:]))
        part = stage.stream_region_inverse("case", labels[(slice(None), *read)], context, Attribute(case))
        np.testing.assert_array_equal(part[0].numpy(), want[region])
        np.testing.assert_array_equal(stage.inverse("case", labels, case)[0].numpy(), want)


def _lab2im(**settings) -> Resample:
    """lab2im's ``resample_volume`` onto 1 mm, as a stage."""
    return Resample(
        spacing=[1.0, 1.0, 1.0],
        grid="ceil_nifti",
        interpolation="linear",
        fill="edge",
        antialias="gaussian",
        antialias_border="reflect",
        antialias_sigma=0.25,
        **settings,
    )


@pytest.mark.parametrize(
    ("spacing", "shape"),
    [([0.7, 0.8, 2.5], (21, 60, 70)), ([1.3, 1.0, 0.5], (40, 33, 37)), ([1.0, 1.0, 1.0], (16, 18, 20))],
    ids=["finer-in-plane", "mixed", "at-1mm"],
)
def test_the_ceil_nifti_grid_with_lab2ims_sigma_is_resample_volume(spacing, shape, tmp_path) -> None:
    ndi = _ndi()
    interpolate = pytest.importorskip("scipy.interpolate")
    sitk = pytest.importorskip("SimpleITK")
    from konfai.data.patching import DatasetManager, DatasetPatch
    from konfai.utils.dataset import Dataset

    volume = (ndi.gaussian_filter(_RNG.normal(size=shape), 1.5) * 800).astype(np.float32)
    origin, direction = np.array([-90.0, 126.0, -72.0]), np.diag([-1.0, -1.0, 1.0])
    header = geometry(origin.tolist(), spacing)
    header["Direction"] = direction.flatten()

    # The published SynthSeg apps' stage (lab2im's resample_volume), on nibabel's (i, j, k) axes, in float64 from the
    # float32 affine of a NIfTI.
    affine = np.eye(4)
    affine[:3, :3], affine[:3, 3] = (direction * np.array(spacing)).astype(np.float32), origin
    factor = np.sqrt(np.sum(affine * affine, axis=0))[:-1]
    sigmas = 0.25 / factor
    sigmas[factor > 1] = 0
    start = -(factor - 1) / (2 * factor)
    step = 1.0 / factor
    stop = start + step * np.ceil(np.array(shape[::-1]) * factor)
    axes = [np.clip(np.arange(start=start[d], stop=stop[d], step=step[d]), 0, shape[::-1][d] - 1) for d in range(3)]
    new = affine.copy()
    for c in range(3):
        new[:-1, c] = new[:-1, c] / factor[c]
    new[:-1, -1] = new[:-1, -1] - np.matmul(new[:-1, :-1], 0.5 * (factor - 1))
    blurred = ndi.gaussian_filter(volume.transpose(2, 1, 0).astype(np.float64), sigmas)
    reader = interpolate.RegularGridInterpolator(tuple(np.arange(n) for n in blurred.shape), blurred, method="linear")
    want = reader(tuple(np.meshgrid(*axes, indexing="ij", sparse=True))).transpose(2, 1, 0)

    stage, case = _lab2im(inverse_interpolation="nearest", inverse_fill=0.0), Attribute(header)
    assert stage.transform_shape("CT", "case", list(shape), Attribute(header)) == list(want.shape)
    got = stage("case", torch.from_numpy(volume)[None], case)
    np.testing.assert_allclose(got[0].numpy(), want, rtol=0, atol=5e-4)
    written = np.eye(4)
    written[:3, :3] = case.get_np_array("Direction").reshape(3, 3) * case.get_np_array("Spacing")
    written[:3, 3] = case.get_np_array("Origin")
    np.testing.assert_allclose(written, new, rtol=0, atol=1e-7)

    # A region is the whole volume's, read from its surroundings.
    dataset = Dataset(tmp_path / "D", "mha")
    dataset.write("CT", "case", volume[None], Attribute(header))
    manager = DatasetManager(0, "CT", "CT", "case", dataset, DatasetPatch([0, 0, 0]), [_lab2im()], [])
    assert manager.shapes[0] == list(want.shape)
    for region in ((slice(0, 4), slice(0, 5), slice(0, 6)), (slice(9, 14), slice(7, 16), slice(11, 19))):
        torch.testing.assert_close(manager.read_region(region), got[(slice(None), *region)], rtol=0, atol=1e-4)

    # A label map comes back as the apps bring it: sitk's nearest neighbour onto the input's grid, 0 outside.
    labels = _RNG.integers(0, 5, size=want.shape).astype(np.uint8)
    back = stage.inverse("case", torch.from_numpy(labels)[None], Attribute(case))
    image, reference = sitk.GetImageFromArray(labels), sitk.Image([int(n) for n in shape[::-1]], sitk.sitkUInt8)
    for held, grid in ((image, case), (reference, header)):
        held.SetOrigin(grid.get_np_array("Origin").tolist())
        held.SetSpacing(grid.get_np_array("Spacing").tolist())
        held.SetDirection(grid.get_np_array("Direction").tolist())
    resampled = sitk.Resample(image, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    np.testing.assert_array_equal(back[0].numpy(), sitk.GetArrayFromImage(resampled))


def test_a_case_within_the_tolerance_of_the_spacing_keeps_its_grid_unfiltered() -> None:
    volume = torch.from_numpy((_RNG.normal(size=(1, 9, 10, 11)) * 100).astype(np.float32))
    stage = _lab2im(tolerance=0.05)
    near, far = geometry([3.0, -2.0, 7.0], [0.96, 1.04, 1.0]), geometry([3.0, -2.0, 7.0], [0.96, 1.06, 1.0])
    assert stage.transform_shape("CT", "near", [9, 10, 11], Attribute(near)) == [9, 10, 11]
    case = Attribute(near)
    assert torch.equal(stage("near", volume.clone(), case), volume)
    np.testing.assert_array_equal(case.get_np_array("Spacing"), [0.96, 1.04, 1.0])
    assert torch.equal(stage.inverse("near", volume.clone(), Attribute(case)), volume)
    # One axis past it: every axis is resampled, and filtered.
    assert stage.transform_shape("CT", "far", [9, 10, 11], Attribute(far)) == [9, 11, 11]
    assert not torch.equal(stage("far", volume.clone(), Attribute(far))[:, :, :10], volume[:, :, :, :])
    with pytest.raises(TransformError, match="tolerance"):
        Resample(shape=[4, 4, 4], tolerance=0.05)
    with pytest.raises(TransformError, match="antialias_sigma"):
        Resample(spacing=[1.0, 1.0, 1.0], antialias_sigma=0.25)
    for width in (-1.0, float("nan"), float("inf")):
        with pytest.raises(TransformError, match="antialias_sigma"):
            Resample(spacing=[1.0, 1.0, 1.0], antialias="gaussian", antialias_sigma=width)


@pytest.mark.parametrize(("rule", "stored", "size", "count"), [("ceil", 0.8, 320, 256), ("floor", 0.7, 3000, 2100)])
def test_a_spacing_stored_in_float32_counts_as_its_decimal(rule: str, stored: float, size: int, count: int) -> None:
    """320 pixels of 0.800000012 are 256.0000038 pixels of 1, and 3000 of 0.699999988 are 2099.99996: the count is
    the decimal's, 256 and 2100, on the stage's shape and on the volume it writes."""
    header = geometry([0.0, 0.0], [float(np.float32(stored)), 1.0], None)
    stage = Resample(spacing=[1.0, 1.0], grid=rule, interpolation="linear", fill="edge")
    assert stage.transform_shape("CT", "P", [4, size], Attribute(header)) == [4, count]
    assert stage("P", torch.rand(1, 4, size), Attribute(header)).shape == (1, 4, count)
    # An exact count stays itself whatever its size: a kept axis of a million pixels keeps them all.
    halved = Resample(scale=[0, 0.5], grid=rule, interpolation="linear", fill="edge")
    assert halved.transform_shape("CT", "P", [1_000_000, 4], Attribute(geometry([0.0, 0.0], [1.0, 1.0], None))) == [
        1_000_000,
        2,
    ]


def test_the_ceil_nifti_grid_counts_a_tilted_case_on_the_affine_of_its_nifti(tmp_path) -> None:
    """192 pixels of 1 mm along a tilted axis are 192.00001 of them in float32, and lab2im lays 193 (MRART's scans);
    the case read from that NIfTI, whose axes ITK normalizes, has the same count. So has a case whose axes are not
    orthogonal, which ITK writes as the nearest ones that are."""
    sitk = pytest.importorskip("SimpleITK")
    size, more = np.array([192, 256, 256]), 0
    for *turns, lean in ((10, 5, -3, 0), (-4, 8, 12, 0), (7, -11, 2, 0), (3, 9, -3, 0), (0, 0, 0, 0), (0, 0, 0, 0.5)):
        (sx, sy, sz), (cx, cy, cz) = np.sin(np.deg2rad(turns)), np.cos(np.deg2rad(turns))
        about = ([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], [[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        header = geometry([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        about += ([[1, lean, 0], [0, 1, 0], [0, 0, 1]],)
        header["Direction"] = (
            np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ about[1] @ about[0] @ about[2]
        ).flatten()
        image = sitk.Image(size.tolist(), sitk.sitkUInt8)
        image.SetDirection(header.get_np_array("Direction").tolist())
        sitk.WriteImage(image, tmp_path / "case.nii")
        affine = np.frombuffer((tmp_path / "case.nii").read_bytes()[280:328], np.float32).reshape(3, 4)
        want = np.ceil(size * np.sqrt(np.sum(affine[:, :3].astype(np.float64) ** 2, axis=0)))
        read = geometry([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        read["Direction"] = np.array(sitk.ReadImage(tmp_path / "case.nii").GetDirection())
        for held in (header, read):
            assert _lab2im().transform_shape("CT", "case", size[::-1].tolist(), held) == want[::-1].tolist()
        more += (want > size).sum()
    assert more


def test_the_ceil_nifti_grid_keeps_an_axis_left_at_0_and_takes_a_plane() -> None:
    """0.8 mm is above itself in float32: an axis kept at it keeps its 320 pixels, one asked for at 0.8 gets a 321st."""
    header = geometry([0.0, 0.0], [0.8, 1.0], None)
    for asked, want in ((0.0, [4, 320]), (0.8, [4, 321])):
        stage = Resample(spacing=[asked, 1.0], grid="ceil_nifti")
        assert stage.transform_shape("CT", "P", [4, 320], Attribute(header)) == want


def test_a_volume_at_the_spacing_asked_for_but_for_float32_is_kept() -> None:
    """198 pixels of 1.49999988 mm are 197.99998 of 1.5: all are kept, and none is interpolated."""
    header = geometry([0.0, 0.0], [float(np.float32(1.49999988)), 1.5], None)
    stage, volume = Resample(spacing=[1.5, 1.5], interpolation="linear"), torch.rand(1, 4, 198)
    assert stage.transform_shape("CT", "P", [4, 198], Attribute(header)) == [4, 198]
    assert torch.equal(stage("P", volume.clone(), Attribute(header)), volume)


@pytest.mark.parametrize("scale", [0.46, 0.5, 1.3])
def test_a_scale_on_the_floor_grid_is_torchs_interpolate_by_a_scale_factor(scale: float) -> None:
    import torch.nn.functional as F

    image = torch.from_numpy((_RNG.random(size=(3, 97, 130)) * 255).astype(np.float32))
    # The published InstanSeg app's rescale to its model's pixel size.
    want = F.interpolate(image[None], scale_factor=scale, mode="bilinear")[0]
    stage = Resample(scale=[scale, scale], grid="floor", interpolation="linear", fill="edge")
    case = Attribute(geometry([0.0, 0.0], [0.5 * scale, 0.5 * scale], None))
    assert stage.transform_shape("I", "case", [97, 130], Attribute(case)) == list(want.shape[1:])
    got = stage("case", image.clone(), case)
    torch.testing.assert_close(got, want, rtol=0, atol=5e-3)  # of 255: torch walks its coordinates in float32
    np.testing.assert_allclose(case.get_np_array("Spacing"), [0.5, 0.5], rtol=1e-15)
    # The same grid named by its spacing, which a case within the tolerance of it keeps.
    by_spacing = Resample(spacing=[0.5, 0.5], grid="floor", interpolation="linear", fill="edge", tolerance=0.005)
    header = geometry([0.0, 0.0], [0.5 * scale, 0.5 * scale], None)
    torch.testing.assert_close(by_spacing("case", image.clone(), Attribute(header)), want, rtol=0, atol=5e-3)
    near = geometry([0.0, 0.0], [0.5025, 0.4975], None)
    assert torch.equal(by_spacing("near", image.clone(), Attribute(near)), image)


def test_a_scale_on_konfais_grid_is_torchs_interpolate_onto_the_scaled_size_and_back() -> None:
    import torch.nn.functional as F

    image = torch.from_numpy((_RNG.random(size=(2, 97, 130)) * 255).astype(np.float32))
    rescale = 30.0 / 17.0
    # The published Cellpose app's resize to its model's diameter, and its flows back.
    size = (int(97 * rescale), int(130 * rescale))
    want = F.interpolate(image[None], size=size, mode="bilinear")[0]
    stage = Resample(scale=[rescale, rescale], interpolation="linear", fill="edge")
    case = Attribute(geometry([0.0, 0.0], [1.0, 1.0], None))
    assert stage.transform_shape("I", "case", [97, 130], Attribute(case)) == list(size)
    got = stage("case", image.clone(), case)
    torch.testing.assert_close(got, want, rtol=0, atol=5e-3)  # of 255: torch walks its coordinates in float32
    back = stage.inverse("case", got.clone(), Attribute(case))
    torch.testing.assert_close(back, F.interpolate(want[None], size=(97, 130), mode="bilinear")[0], rtol=0, atol=1e-2)
    # An axis left at 0 keeps its extent; the count is torch's floor(n * scale), here 28.999999999999996.
    assert Resample(scale=[0, 0.5]).transform_shape("I", "case", [97, 130], Attribute()) == [97, 65]
    assert Resample(scale=[0.58, 0.58]).transform_shape("I", "case", [50, 50], Attribute(case)) == [28, 28]
    with pytest.raises(TransformError, match="names no spacing"):
        Resample(scale=[0.5, 0.5], grid="faces")
    with pytest.raises(TransformError, match="spacing and scale"):
        Resample(spacing=[1.0, 1.0], scale=[2.0, 2.0])
    with pytest.raises(TransformError, match="scale of 3"):
        Resample(scale=[2.0, 2.0, 2.0]).transform_shape("I", "case", [97, 130], Attribute())


def test_the_centers_grid_counts_round_n_minus_one_s_over_s_prime_plus_one() -> None:
    spacing = [0.79, 0.85, 2.5]
    stage = Resample(spacing=[1.5, 1.5, 1.5], grid="centers")
    attribute = Attribute(geometry([3.0, -2.0, 7.0], spacing, None))
    shape = stage.transform_shape("Volume", "case", [16, 40, 33], attribute)
    assert shape == [int(np.round((n - 1) * s / 1.5 + 1.0)) for n, s in zip([16, 40, 33], spacing[::-1], strict=True)]


_TILT = np.deg2rad(12.5)
#: Directions (columns): the axes and a tilt about x, which keep voxel 0, and VerSe 715's, which centres the grids.
_DIRECTIONS = {
    "axes": np.eye(3),
    "tilted": np.array([[1.0, 0.0, 0.0], [0.0, np.cos(_TILT), -np.sin(_TILT)], [0.0, np.sin(_TILT), np.cos(_TILT)]]),
    "verse": np.array(
        [
            [0.9987560953641755, -0.010064606841436, 0.04883610702867956],
            [-0.01293068385654846, -0.9981900794403377, 0.05873127933589366],
            [-0.04815661312746052, 0.05928970396299656, 0.9970785683575054],
        ]
    ),
}


@pytest.mark.parametrize("direction", list(_DIRECTIONS))
@pytest.mark.parametrize("spacing", [1.5, 3.0])
def test_the_centers_grid_sits_where_monais_spacing_puts_it(direction: str, spacing: float) -> None:
    """MONAI's ``Spacing`` keeps voxel 0 where the map between the two grids is a scaling, and centres the grids where
    a direction off the axes leaves the columns a little skewed (VerSe 715's): the count and voxel 0 of
    ``grid: centers`` are its own, either way."""
    utils = pytest.importorskip("monai.data.utils")
    matrix = _DIRECTIONS[direction] @ np.diag([0.79, 0.85, 2.5])
    origin, size_xyz = np.array([3.0, -2.0, 7.0]), [33, 40, 16]
    affine = np.eye(4)
    affine[:3, :3], affine[:3, 3] = matrix, origin
    shape, offset = utils.compute_shape_offset(size_xyz, affine, utils.zoom_affine(affine, [spacing] * 3, False))
    norms = np.linalg.norm(matrix, axis=0)
    case = Grid(tuple(size_xyz[::-1]), origin, norms, matrix / norms)
    grid = _RuleGrid([spacing] * 3, "centers").of(case, "case")
    assert list(grid.size_zyx[::-1]) == shape.tolist()
    np.testing.assert_allclose(grid.origin_xyz, offset, rtol=0, atol=1e-6)  # MONAI's axes are the rotation
    assert np.array_equal(grid.origin_xyz, origin) == (direction != "verse")  # both branches are met


def test_the_centers_grid_of_a_skewed_case_on_its_own_spacing_is_the_case() -> None:
    """A direction whose columns are skewed fails the corner test; centred along that direction, the grid of the
    case's own spacing is the case's own grid."""
    direction = np.array([[1.0, -0.6, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 1.0]])
    case = Grid((10, 10, 10), np.array([3.0, -2.0, 7.0]), np.ones(3), direction)
    grid = _RuleGrid([1.0, 1.0, 1.0], "centers").of(case, "case")
    assert grid.size_zyx == case.size_zyx
    np.testing.assert_allclose(grid.origin_xyz, case.origin_xyz, rtol=0, atol=1e-12)


def test_nearest_even_picks_as_grid_sample() -> None:
    """``grid_sample(mode='nearest')`` sends ties to the even voxel: at half the spacing every other voxel of the new
    grid lies EXACTLY between two of the case's."""
    labels = torch.from_numpy(_RNG.integers(0, 200, size=(1, 5, 9, 17)).astype(np.uint8))
    stage = Resample(spacing=[1.0, 1.0, 1.0], grid="centers", interpolation="nearest_even", inverse=False)
    out = stage("case", labels.clone(), Attribute(geometry([0.0] * 3, [2.0, 2.0, 2.0], None)))

    # The source index of target voxel j is j / 2: normalised for align_corners=True, exactly, as the extents
    # minus one are powers of two.
    extents = zip(out.shape[1:], labels.shape[1:], strict=True)
    axes = [torch.arange(m, dtype=torch.float64) / 2 * 2 / (n - 1) - 1 for m, n in extents]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack([x, y, z], dim=-1)[None]
    want = torch.nn.functional.grid_sample(labels[None].double(), grid, mode="nearest", align_corners=True)[0]
    torch.testing.assert_close(out, want.to(torch.uint8), rtol=0, atol=0)
    # ITK's nearest takes the other voxel of every tie.
    up = Resample(spacing=[1.0, 1.0, 1.0], grid="centers", interpolation="nearest", inverse=False)
    assert not torch.equal(up("case", labels.clone(), Attribute(geometry([0.0] * 3, [2.0, 2.0, 2.0], None))), out)


def test_nearest_even_streams_what_the_whole_volume_holds() -> None:
    from test_resample import _inverse_streamed

    labels = torch.from_numpy(_RNG.integers(0, 200, size=(1, 9, 17, 13)).astype(np.uint8))
    stage = Resample(spacing=[2.0, 2.0, 2.0], grid="centers", interpolation="nearest_even")
    case = Attribute(geometry([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], None))
    held = stage("case", labels.clone(), case)
    whole = stage.inverse("CASE", held.clone(), Attribute(case))
    torch.testing.assert_close(_inverse_streamed(stage, held, case, rows=2), whole, rtol=0, atol=0)


def test_canonical_without_resampling_is_nibabels_closest_canonical() -> None:
    """A CT tilted 12.5 degrees about x: permuted and flipped onto the nearest RAS axes, never resampled, its
    direction as oblique as it was. The same array and the same affine as ``nibabel.as_closest_canonical``."""
    nib = pytest.importorskip("nibabel")
    tilt = np.deg2rad(12.5)
    rotation = np.array([[1.0, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
    permuted = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    direction = rotation @ permuted  # LPS, as SimpleITK writes it
    origin, spacing = np.array([-11.3, 5.9, 3.3]), np.array([0.77, 1.31, 2.05])
    volume = _RNG.normal(size=(1, 7, 9, 11)).astype(np.float32)
    attribute = Attribute(geometry(origin.tolist(), spacing.tolist(), direction))

    out = Canonical(resample=False)("case", torch.from_numpy(volume.copy()), attribute)

    lps_to_ras = np.diag([-1.0, -1.0, 1.0])
    affine = np.eye(4)
    affine[:3, :3] = lps_to_ras @ direction @ np.diag(spacing)
    affine[:3, 3] = lps_to_ras @ origin
    want = nib.as_closest_canonical(nib.Nifti1Image(volume[0].transpose(2, 1, 0), affine))
    np.testing.assert_array_equal(out[0].numpy().transpose(2, 1, 0), np.asarray(want.dataobj))
    got = np.eye(4)
    written = attribute.get_np_array("Direction").reshape(3, 3) @ np.diag(attribute.get_np_array("Spacing"))
    got[:3, :3] = lps_to_ras @ written
    got[:3, 3] = lps_to_ras @ attribute.get_np_array("Origin")
    np.testing.assert_allclose(got, want.affine, rtol=0, atol=1e-12)  # doubles: `centers` places a grid by 1e-8

    stage = Canonical(resample=False)
    assert stage.patch_locality(Attribute(geometry(origin.tolist(), spacing.tolist(), direction))).kind == (
        LocalityKind.ORIENTATION
    )
    case = Attribute(geometry(origin.tolist(), spacing.tolist(), direction))
    back = stage.inverse("case", stage("case", torch.from_numpy(volume.copy()), case), case)
    np.testing.assert_array_equal(back.numpy(), volume)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spacing": [1.0, 1.0, 1.0], "grid": "elastix"},
        {"shape": [4, 4, 4], "grid": "faces"},
        {"spacing": [1.0, 1.0, 1.0], "grid": "centers", "interpolation": "bspline"},
        {"spacing": [1.0, 1.0, 1.0], "align": "origin", "interpolation": "bspline"},
        {"spacing": [1.0, 1.0, 1.0], "transforms": {"reg": False}, "interpolation": "bspline"},
    ],
)
def test_a_rule_or_a_spline_it_cannot_honour_is_refused(kwargs: dict) -> None:
    with pytest.raises(TransformError):
        Resample(**kwargs)


def test_a_map_on_the_faces_grid_is_refused() -> None:
    # The faces grid resamples an anisotropic axis apart, through konfai.data.spline on the source's own axes: a
    # map there would be dropped without a word.
    with pytest.raises(TransformError, match="faces grid"):
        Resample(spacing=[1, 1, 1], grid="faces", interpolation="linear", transforms={"T": False})


def test_growing_a_one_voxel_axis_on_the_zoom_grid_is_refused_by_name() -> None:
    # scipy's zoom copies the voxel along such an axis, on a grid with no extent there, which no inverse undoes.
    attribute = Attribute()
    attribute["Spacing"], attribute["Origin"], attribute["Direction"] = (
        np.array([1.0, 1.0, 4.0]),
        np.zeros(3),
        np.eye(3).flatten(),
    )
    with pytest.raises(TransformError, match="one-pixel axis of case 'c'"):
        Resample(spacing=[1, 1, 1], grid="zoom", interpolation="linear").transform_shape("G", "c", [1, 5, 6], attribute)


@pytest.mark.parametrize(
    "settings",
    [
        {"grid": "faces", "interpolation": "linear"},
        {"grid": "faces", "interpolation": "bspline"},
        {"grid": "zoom", "interpolation": "linear"},
        {"grid": "zoom", "interpolation": "bspline"},
    ],
)
def test_the_numpy_routes_take_bfloat16_as_float32_and_give_it_back(settings) -> None:
    # NumPy has no bfloat16: those routes read it as float32 and cast back, logits on the way back included.
    image = torch.from_numpy(_RNG.normal(size=(2, 7, 11, 9)).astype(np.float32))
    stage = Resample(spacing=[1.5, 1.5, 2.0], inverse_interpolation="linear", **settings)
    want = stage("case", image.clone(), Attribute(geometry([0.0] * 3, [1.0, 1.0, 1.0], None)))
    case = Attribute(geometry([0.0] * 3, [1.0, 1.0, 1.0], None))
    got = stage("case", image.to(torch.bfloat16), case)
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got, want.to(torch.bfloat16), rtol=0, atol=0.05)
    back = stage.inverse("case", got.clone(), Attribute(case))
    assert back.dtype == torch.bfloat16 and tuple(back.shape) == tuple(image.shape)
