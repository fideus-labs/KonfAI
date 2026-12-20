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

"""``Resample``'s ``antialias``: each mode bit for bit what its library computes."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from konfai.data.patching import DatasetManager, DatasetPatch
from konfai.data.transform import Canonical, Gaussian, Resample, antialias
from konfai.data.transform.antialias import BORDERS, gaussian_filter, gaussian_sigmas
from konfai.utils.dataset import Attribute, Dataset
from konfai.utils.errors import TransformError
from oracle_support import assert_same_as_scipy, geometry


def _header(rank: int) -> Attribute:
    return geometry([0.0] * rank, [1.0] * rank)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_triangle_antialiasing_of_a_float_image_is_torchvisions_resize(dtype) -> None:
    functional = pytest.importorskip("torchvision.transforms.functional")
    image = torch.from_numpy(np.random.default_rng(0).integers(0, 256, size=(3, 1010, 1220)).astype(np.uint8))
    image = image.to(dtype)
    stage = Resample(shape=[352, 352], interpolation="linear", antialias="triangle")
    header = _header(2)
    got = stage("case", image.clone(), header)
    expected = functional.resize(image, [352, 352], antialias=True)
    assert got.dtype == dtype
    assert torch.equal(got, expected)
    # The grid is the one a plain resample onto the shape writes, which the inverse undoes.
    plain = _header(2)
    Resample(shape=[352, 352], interpolation="linear")("case", image.float(), plain)
    assert np.array_equal(header.get_np_array("Spacing"), plain.get_np_array("Spacing"))
    back = stage.inverse("case", got.float(), header)
    assert tuple(back.shape) == tuple(image.shape)


def test_a_triangle_antialiasing_of_a_uint8_image_is_pils_bilinear_resize() -> None:
    pil = pytest.importorskip("PIL.Image")
    if int(pil.__version__.split(".")[0]) < 13:  # type: ignore[attr-defined]
        # Pillow 13 runs the vertical pass first where the height shrinks more than twice what the width does; 12
        # always ran the horizontal one first, and each pass rounds to uint8. The stage follows the current Pillow.
        pytest.skip(f"Pillow {pil.__version__} orders its passes as Pillow 12 did")  # type: ignore[attr-defined]
    # Down on both axes, down on one and up on the other, one axis kept (PIL skips its pass), and the shapes
    # either pass order is taken on; then random ones.
    rng = np.random.default_rng(1)
    fixed = [((605, 700), (512, 512)), ((1010, 1220), (352, 352)), ((605, 700), (300, 900)), ((64, 80), (64, 33))]
    drawn = [(tuple(rng.integers(5, 80, 2)), tuple(rng.integers(5, 80, 2))) for _ in range(100)]
    for shape, size in fixed + drawn:
        shape, size = tuple(int(n) for n in shape), tuple(int(n) for n in size)
        array = rng.integers(0, 256, size=(*shape, 3)).astype(np.uint8)
        expected = np.asarray(pil.fromarray(array).resize(size[::-1], pil.BILINEAR))
        got = Resample(shape=list(size), interpolation="linear", antialias="triangle")(
            "case", torch.from_numpy(array).permute(2, 0, 1).contiguous(), _header(2)
        )
        assert got.dtype == torch.uint8
        assert np.array_equal(got.permute(1, 2, 0).numpy(), expected), (shape, size)


def test_the_uint8_triangle_weights_follow_the_filters_support() -> None:
    # One weight per tap the support spans, not one per input: a dense [n_out, n_in] table of a 65536 to 32768 row
    # is 16 GiB. The band's pass is the dense integer product it stands for, to the bit.
    from konfai.data.transform.antialias import _pil_pass, _pil_weights

    starts, weights = _pil_weights(4096, 2048)
    assert weights.shape == (2048, 4)
    rng = np.random.default_rng(2)
    for n_in, n_out in [(64, 33), (33, 64), (100, 7), (7, 7)]:
        starts, weights = _pil_weights(n_in, n_out)
        dense = torch.zeros(n_out, n_in, dtype=torch.int64)
        for row, (start, taps) in enumerate(zip(starts.tolist(), weights, strict=True)):
            span = min(len(taps), n_in - start)
            dense[row, start : start + span] = taps[:span]
        values = torch.from_numpy(rng.integers(0, 256, size=(3, 5, n_in)))
        expected = ((values @ dense.T + (1 << 21)) >> 22).clamp(0, 255)
        assert torch.equal(_pil_pass(values, (starts, weights)), expected), (n_in, n_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_uint8_triangle_antialiasing_runs_on_the_images_device() -> None:
    # CUDA has no int64 matmul: the integer passes sum tap by tap on the image's device, as on the host.
    image = torch.from_numpy(np.random.default_rng(3).integers(0, 256, size=(3, 90, 70)).astype(np.uint8))
    stage = Resample(shape=[40, 50], interpolation="linear", antialias="triangle")
    host = stage("case", image.clone(), _header(2))
    device = stage("case", image.cuda(), _header(2))
    assert device.device.type == "cuda" and torch.equal(device.cpu(), host)


@pytest.mark.parametrize("shape", [(1000,), (40, 37), (9, 50, 61)])
def test_a_gaussian_filter_is_scipys(shape, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(antialias, "_PIECE", 400)  # several pieces an axis
    ndimage = pytest.importorskip("scipy.ndimage")
    volume = np.random.default_rng(2).normal(size=shape).astype(np.float32)
    sigmas = gaussian_sigmas(list(shape), [max(1, n // 3) for n in shape])
    got = gaussian_filter(torch.from_numpy(volume)[None], sigmas)[0].numpy()
    assert_same_as_scipy(got, ndimage.gaussian_filter(volume, sigmas, mode="mirror"))
    # Past the edge more than once (a sigma wider than the axis) and in float64.
    wide = np.random.default_rng(3).normal(size=(5, 30))
    got = gaussian_filter(torch.from_numpy(wide)[None], [3.0, 0.0])[0].numpy()
    assert_same_as_scipy(got, ndimage.gaussian_filter(wide, [3.0, 0.0], mode="mirror"))


@pytest.mark.parametrize("border", BORDERS)
def test_a_gaussian_stage_is_scipys_filter_at_its_border_and_cut(border) -> None:
    ndimage = pytest.importorskip("scipy.ndimage")
    # An axis shorter than the kernel's reach: every border is read more than once past the edge.
    volume = (np.random.default_rng(6).normal(size=(5, 23, 31)) * 300).astype(np.float32)
    stage = Gaussian(sigma=1.7, border=border, truncate=3.0)
    assert stage.transform_shape("CT", "case", [5, 23, 31], _header(3)) == [5, 23, 31]
    got = stage("case", torch.from_numpy(volume)[None], _header(3))[0].numpy()
    assert_same_as_scipy(got, ndimage.gaussian_filter(volume, 1.7, mode=border, truncate=3.0))
    labels = torch.from_numpy(volume.astype(np.int16))[None]
    assert stage("case", labels, _header(3)).dtype == torch.float32


def test_a_recursive_gaussian_in_mm_is_itks_smoothing_recursive_gaussian() -> None:
    sitk = pytest.importorskip("SimpleITK")
    spacing = [0.8, 0.9, 2.5]
    volume = (np.random.default_rng(7).normal(size=(24, 60, 70)) * 400 - 300).astype(np.float32)
    got = Gaussian(sigma=1.0, mm=True, border="nearest", recursive=True)(
        "case", torch.from_numpy(volume)[None], geometry([0.0] * 3, spacing)
    )[0].numpy()

    # The published Gaussian_Blur app's stage: ITK's response to one voxel per axis as taps, the edge voxel repeated.
    out = torch.from_numpy(volume).to(torch.float64)
    for axis, step in enumerate(reversed(spacing)):
        half = int(np.ceil(12 * 1.0 / step)) + 10
        line = np.zeros((4, 4, 2 * half + 1), np.float64)
        line[..., half] = 1
        image = sitk.GetImageFromArray(line)
        image.SetSpacing((step, 1.0, 1.0))
        smoother = sitk.RecursiveGaussianImageFilter()
        smoother.SetSigma(1.0)
        smoother.SetDirection(0)
        response = sitk.GetArrayFromImage(smoother.Execute(image))[0, 0]
        kept = np.nonzero(np.abs(response) > 1e-10 * np.abs(response).max())[0]
        radius = int(max(half - kept[0], kept[-1] - half))
        kernel, n = response[half - radius : half + radius + 1], out.shape[axis]
        padded = out.index_select(axis, torch.arange(-radius, n + radius).clamp_(0, n - 1))
        out = padded.narrow(axis, 0, n) * float(kernel[0])
        for tap in range(1, len(kernel)):
            out.add_(padded.narrow(axis, tap, n), alpha=float(kernel[tap]))
    np.testing.assert_allclose(got, out.to(torch.float32).numpy(), rtol=0, atol=2.5e-4)

    # ITK's own filter, recursive over the whole line where the stage sums a cut response.
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(spacing)
    np.testing.assert_allclose(
        got, sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(image, 1.0)), rtol=0, atol=2.5e-4
    )


def test_a_gaussian_in_mm_reads_a_halo_of_the_cases_spacing_and_refuses_a_case_without_one() -> None:
    stage = Gaussian(sigma=2.0, mm=True)
    assert stage.patch_locality(geometry([0.0] * 3, [0.5, 1.0, 4.0])).halo == (2, 8, 16)
    assert stage.patch_locality(Attribute()).kind.name == "WHOLE_VOLUME"
    with pytest.raises(TransformError, match="no spacing"):
        stage("case", torch.zeros(1, 4, 4, 4), Attribute())
    with pytest.raises(TransformError, match="border"):
        Gaussian(border="wrap")


def test_a_gaussian_antialiasing_reads_past_the_image_what_its_border_says() -> None:
    import torch.nn.functional as F

    image = torch.from_numpy(np.random.default_rng(8).random(size=(1, 300, 300)).astype(np.float32) * 255)
    got = Resample(shape=[128, 128], interpolation="linear", antialias="gaussian", antialias_border="constant")(
        "case", image, _header(2)
    )

    # torchxrayvision's XRayResizer as the published TXV app computes it: scikit-image's resize in mode constant.
    side, size = 300, 128
    x = image[None].double()
    sigma = max(0.0, (side / size - 1) / 2)
    radius = int(4.0 * sigma + 0.5)
    taps = torch.arange(-radius, radius + 1, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (taps / sigma) ** 2)
    kernel = kernel / kernel.sum()
    x = F.conv2d(F.pad(x, (0, 0, radius, radius)), kernel.view(1, 1, -1, 1))
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0)), kernel.view(1, 1, 1, -1))
    centers = (torch.arange(size, dtype=x.dtype) + 0.5) / size * 2 - 1
    grid = torch.stack(torch.meshgrid(centers, centers, indexing="xy"), dim=-1)[None]
    expected = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    np.testing.assert_allclose(got.numpy(), expected.numpy(), rtol=0, atol=1e-4)
    with pytest.raises(TransformError, match="border"):
        Resample(shape=[8, 8], antialias="gaussian", antialias_border="wrap")


def test_a_gaussian_antialiasing_filters_as_scikit_image_before_the_resample() -> None:
    transform = pytest.importorskip("skimage.transform")
    ndimage = pytest.importorskip("scipy.ndimage")
    image = np.random.default_rng(4).random(size=(120, 90)).astype(np.float32)
    # scikit-image's own prefilter: its sigma, scipy's filter, then its order-1 zoom.
    sigma = np.maximum(0, (np.divide(image.shape, (40, 30)) - 1) / 2)
    assert np.array_equal(gaussian_sigmas([120, 90], [40, 30]), sigma)
    prefiltered = ndimage.gaussian_filter(image, sigma, mode="mirror")
    plain = Resample(shape=[40, 30], interpolation="linear")("case", torch.from_numpy(prefiltered)[None], _header(2))
    got = Resample(shape=[40, 30], interpolation="linear", antialias="gaussian")(
        "case", torch.from_numpy(image)[None], _header(2)
    )
    assert torch.equal(got, plain)
    # Against resize itself: inside the border its order-1 zoom reads the samples KonfAI's linear reads.
    expected = transform.resize(image, (40, 30), order=1, anti_aliasing=True)
    assert np.allclose(got[0, 1:-1, 1:-1].numpy(), expected[1:-1, 1:-1], atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_a_region_of_a_gaussian_antialiasing_is_the_whole_volumes_read_from_its_surroundings(tmp_path, dtype) -> None:
    dataset = Dataset(tmp_path / "D", "mha")
    volume = (np.random.default_rng(5).normal(size=(1, 30, 41, 52)) * 100).astype(dtype)
    dataset.write("CT", "case", volume, geometry([3.0, -2.0, 5.0], [0.7, 0.8, 2.5]))
    stages = [Canonical(), Resample(spacing=[2.0, 1.5, 2.0], align="origin", antialias="gaussian", fill="edge")]
    manager = DatasetManager(0, "CT", "CT", "case", dataset, DatasetPatch([0, 0, 0]), stages, [])
    header, whole = Attribute(dataset.get_infos("CT", "case")[1]), torch.from_numpy(volume)
    for stage in (Canonical(), Resample(spacing=[2.0, 1.5, 2.0], align="origin", antialias="gaussian", fill="edge")):
        whole = stage("case", whole, header)
    assert manager.shapes[0] == list(whole.shape[1:])
    reads, read = [], Dataset.read_data_slice
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Dataset, "read_data_slice", lambda *args: (reads.append(args[3]), read(*args))[1])
        for region in ((slice(0, 4), slice(0, 5), slice(0, 6)), (slice(9, 12), slice(8, 13), slice(7, 11))):
            assert torch.equal(manager.read_region(region), whole[(slice(None), *region)])
    assert reads and all(s.stop - s.start < n for part in reads for s, n in zip(part[1:], (30, 41, 52), strict=True))


def test_an_antialiasing_that_reads_the_whole_volume_says_so_and_refuses_what_is_not_its_librarys() -> None:
    for stage in (
        Resample(shape=[8, 8], antialias="triangle"),
        Resample(spacing=[2.0, 2.0], interpolation="bspline", antialias="gaussian"),
    ):
        assert stage.patch_locality(_header(2)).kind.name == "WHOLE_VOLUME"
    with pytest.raises(TransformError, match="unknown antialias"):
        Resample(shape=[8, 8], antialias="lanczos")
    with pytest.raises(TransformError, match="triangle"):
        Resample(spacing=[2.0, 2.0], antialias="triangle")
    with pytest.raises(TransformError, match="triangle"):
        Resample(shape=[8, 8], interpolation="nearest", antialias="triangle")
    with pytest.raises(TransformError, match="2D image"):
        Resample(shape=[4, 8, 8], antialias="triangle")("case", torch.zeros(1, 8, 16, 16), _header(3))
