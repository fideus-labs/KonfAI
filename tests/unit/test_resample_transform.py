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

"""``Resample`` through stored transforms: against SimpleITK, and against its own whole-volume path.

The fixture is high-frequency and its direction cosines are oblique, because a smooth phantom on
an axis-aligned grid passes a map that is wrong in exactly the ways this stage can be wrong.
"""

import sys
import tracemalloc
from dataclasses import replace
from pathlib import Path

import konfai.data.transform.resample as transform_module
import numpy as np
import pytest
import torch
from konfai.data.geometry import DisplacementStage, Grid
from konfai.data.sampling import region_reach, source_window
from konfai.data.transform import LocalityKind, RegionContext, Resample
from konfai.data.transform.resample import _optional_image_filler, _SitkInput
from konfai.utils.dataset import DISPLACEMENT_FIELD_ATTRIBUTE, Attribute
from konfai.utils.errors import TransformError
from oracle_support import affine_map, euler_map

sitk = pytest.importorskip("SimpleITK")

SIZE = (22, 28, 34)
CASE = "CASE_000"
GOLDEN = Path(__file__).resolve().parents[1] / "assets" / "golden" / "resample.npz"


def _phantom() -> np.ndarray:
    z, y, x = np.meshgrid(*[np.arange(extent, dtype=np.float64) for extent in SIZE], indexing="ij")
    return (100.0 * np.sin(1.7 * z) * np.cos(2.1 * y) + 80.0 * np.sin(2.9 * x)).astype(np.float32)


def _image(oblique: bool = True) -> "sitk.Image":
    image = sitk.GetImageFromArray(_phantom())
    image.SetSpacing((0.8, 1.2, 1.5))
    image.SetOrigin((10.0, -5.0, 2.0))
    if oblique:
        a, b = np.deg2rad(20.0), np.deg2rad(15.0)
        rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[np.cos(b), 0.0, np.sin(b)], [0.0, 1.0, 0.0], [-np.sin(b), 0.0, np.cos(b)]])
        image.SetDirection(tuple((rz @ ry).ravel()))
    return image


def _attribute(image: "sitk.Image") -> Attribute:
    attribute = Attribute()
    attribute["Origin"] = np.asarray(image.GetOrigin())
    attribute["Spacing"] = np.asarray(image.GetSpacing())
    attribute["Direction"] = np.asarray(image.GetDirection())
    return attribute


class _StoredTransform:
    """The smallest thing that answers what a stored-transform ``Resample`` asks of a ``Dataset``."""

    def __init__(self, group: str, transform: "sitk.Transform") -> None:
        self.group = group
        self.transform = transform

    def is_dataset_exist(self, group: str, name: str) -> bool:
        del name
        return group == self.group

    def read_transform(self, group: str, name: str) -> "sitk.Transform":
        del group, name
        return self.transform


def _bspline(image, amplitude: float = 7.0):
    transform = sitk.BSplineTransformInitializer(image, [5] * image.GetDimension(), 3)
    size = np.asarray(transform.GetParameters()).size
    transform.SetParameters(list(np.random.RandomState(2).uniform(-amplitude, amplitude, size)))
    return transform


def _field(image, amplitude: float = 7.0):
    filt = sitk.TransformToDisplacementFieldFilter()
    filt.SetReferenceImage(image)
    return sitk.DisplacementFieldTransform(sitk.Cast(filt.Execute(_bspline(image, amplitude)), sitk.sitkVectorFloat64))


def _families(image) -> list[tuple[str, "sitk.Transform"]]:
    return [
        ("euler", euler_map(image)),
        ("affine", affine_map(image)),
        ("bspline", _bspline(image)),
        ("field", _field(image)),
    ]


def _stage(image, transform, **kwargs) -> Resample:
    stage = Resample(transforms={"reg": False}, **kwargs)
    stage.set_datasets([_StoredTransform("reg", transform)])
    stage.transform_shape("", CASE, list(SIZE), _attribute(image))
    return stage


DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
DEVICE_IDS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _label_map() -> np.ndarray:
    """The phantom as a label map: six bands of the same field, one integer per band."""
    return (np.digitize(_phantom(), np.linspace(-200.0, 200.0, 6)) * 7).astype(np.uint16)


def _golden_resamples() -> dict[str, np.ndarray]:
    """Every case the golden fixture pins: the oblique phantom, as intensities and as a label map,
    through a stored rigid and a stored affine, on the host's exact route."""
    image = _image(oblique=True)
    attribute = _attribute(image)
    resampled = {}
    for map_name, transform in (("euler", euler_map(image)), ("affine", affine_map(image))):
        for dtype_name, volume, interpolation in (
            ("float32", _phantom(), "linear"),
            ("uint16", _label_map(), "nearest"),
        ):
            stage = _stage(image, transform, interpolation=interpolation)
            output = stage(CASE, torch.from_numpy(volume).unsqueeze(0), Attribute(attribute))
            resampled[f"{map_name}_{dtype_name}"] = output.squeeze(0).numpy()
    return resampled


@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
def test_a_float32_field_is_warped_and_says_what_the_float64_transform_says(
    monkeypatch: pytest.MonkeyPatch, interpolation: str
) -> None:
    """A map that is one float32 field on the output grid does not go through a float64 transform.

    ``sitk.Warp`` is templated on the field's own type; ``DisplacementFieldTransform`` is not --
    SimpleITK's hierarchy is ``TransformBaseTemplate<double>``, so a field read as float32 is cast
    to float64 to be held and interleaved into a vector image at that width. On a 122-row native
    ExaSPIM region that is 6.9 GiB built in 5.0 s, 39% of what the whole member-region costs.

    The claim is that Warp over the float32 values and the transform over those same values widened
    (a lossless widening: every float32 is a float64) write the very same bytes. Both are run over
    one captured region, so nothing but the route differs.
    """
    image = _image(oblique=False)
    volume = _phantom() if interpolation == "linear" else _label_map()
    stage = _stage(image, _field(image), interpolation=interpolation)

    captured: list[tuple] = []
    real_resample = transform_module._resample_with_sitk
    transform_module._itk_picks_as_the_walk()  # cached here: its probe resamples through the same call

    def capture(payload, region, source, stages, starts, mode, fill, sitk_input=None):
        captured.append((payload, region, source, stages, starts, mode, fill))
        return real_resample(payload, region, source, stages, starts, mode, fill, sitk_input)

    monkeypatch.setattr(transform_module, "_resample_with_sitk", capture)
    stage(CASE, torch.from_numpy(volume).unsqueeze(0), Attribute(_attribute(image)))
    assert captured, "the host route is what this pins"
    payload, region, source, stages, starts, mode, fill = captured[0]
    assert len(stages) == 1 and isinstance(stages[0], DisplacementStage)

    narrowed = replace(stages[0], values=stages[0].values.astype(np.float32))
    widened = replace(narrowed, values=narrowed.values.astype(np.float64))
    assert transform_module._warp_field_float32((narrowed,), region) is not None, "Warp is for exactly this"
    assert transform_module._warp_field_float32((widened,), region) is None, "and never for float64"

    fast = real_resample(payload, region, source, (narrowed,), starts, mode, fill)
    exact = real_resample(payload, region, source, (widened,), starts, mode, fill)
    assert torch.equal(fast, exact), "float32 Warp and the float64 transform are the same map"


def test_a_float32_store_is_held_at_float32_with_no_flag_to_set() -> None:
    """The width a field is held at comes from the STORE, not from a precision the user declares.

    A DVF normally sits on disk in float32 -- it is how ITK writes one -- and widening it to
    float64 buys a copy of twice the bytes to say exactly the same thing. Held at its own width it
    is lossless, costs no flag, and is what lets ``sitk.Warp`` apply it without a float64 transform
    to hold it. The default ceiling narrows nothing: a genuinely float64 field stays float64.
    """
    from konfai.utils.ITK import _displacement_stage

    grid = Grid(size_zyx=(4, 5, 6), origin_xyz=np.zeros(3), spacing_xyz=np.ones(3), direction_xyz=np.eye(3))
    stored32 = np.zeros((3, 4, 5, 6), np.float32)
    stored64 = np.zeros((3, 4, 5, 6), np.float64)

    assert _displacement_stage(grid, stored32, 1, "f", np.float64).values.dtype == np.float32, "not widened"
    assert _displacement_stage(grid, stored64, 1, "f", np.float64).values.dtype == np.float64, "not narrowed"
    # 'fast' lowers the ceiling, and there a genuinely float64 field does narrow: the declared trade.
    assert _displacement_stage(grid, stored64, 1, "f", np.float32).values.dtype == np.float32, "the trade"
    # A width SimpleITK has no pixel type for goes to the ceiling rather than staying as it is.
    stored16 = np.zeros((3, 4, 5, 6), np.float16)
    assert _displacement_stage(grid, stored16, 1, "f", np.float64).values.dtype == np.float64, "no f16 pixel type"


def test_a_float64_field_is_not_narrowed_into_the_warp() -> None:
    """The fast route is a cheaper way to the same values, never a cheaper set of values.

    A field carrying float64 values has bits float32 does not, so narrowing it to reach
    ``sitk.Warp`` would answer a different map. 'exact' promises bit-identity with
    ``sitk.Resample``, and the guard keeps that promise by declining.
    """

    grid = Grid(size_zyx=(4, 5, 6), origin_xyz=np.zeros(3), spacing_xyz=np.ones(3), direction_xyz=np.eye(3))
    values = np.full((3, 4, 5, 6), np.nextafter(1.0, 2.0), dtype=np.float64)  # not a float32
    assert transform_module._warp_field_float32((DisplacementStage(grid, values, 1),), grid) is None


def test_a_stored_resample_reproduces_its_golden_output() -> None:
    """The values this stage produced when the fixture was stored, on the CPU's exact route.

    The oracle tests above compare against SimpleITK, so they move with it; this one holds the
    numbers still across releases of KonfAI and of its dependencies. A label map through nearest
    must come back voxel-identical: nearest picks source voxels, so a coordinate walk that moved by
    a fraction of a voxel returns another label. Intensities through linear are held to 1e-6
    relative, the band the interpolation's last bits live in.

    A deliberate value change regenerates the fixture and states the deviation in the commit:
        python tests/unit/test_resample_transform.py --regenerate
    """
    assert GOLDEN.is_file(), f"the golden fixture is missing; regenerate it: {GOLDEN}"
    with np.load(GOLDEN) as stored:
        golden = dict(stored)
    produced = _golden_resamples()
    assert sorted(produced) == sorted(golden)

    for key, want in golden.items():
        got = produced[key]
        assert got.dtype == want.dtype and got.shape == want.shape, key
        if want.dtype == np.uint16:
            moved = int(np.count_nonzero(got != want))
            assert moved == 0, f"{key}: {moved} of {want.size} labels moved"
        else:
            deviation = float(np.abs(got.astype(np.float64) - want.astype(np.float64)).max())
            assert deviation <= 1e-6 * float(np.abs(want).max()), f"{key}: {deviation:.4g}"


@pytest.mark.parametrize("oblique", [False, True], ids=["axis-aligned", "oblique"])
def test_the_whole_volume_path_matches_simpleitk(oblique: bool):
    device = torch.device("cpu")
    image = _image(oblique)
    volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0).to(device)
    for label, transform in _families(image):
        stage = _stage(image, transform)
        want = sitk.GetArrayFromImage(sitk.Resample(image, image, transform, sitk.sitkLinear, 0.0))
        got = stage(CASE, volume, _attribute(image)).squeeze(0).cpu().numpy()
        deviation = float(np.abs(want - got).max())
        assert deviation <= 1e-3 * float(np.abs(want).max()), f"{label}: {deviation:.4g}"


@pytest.mark.parametrize("device", DEVICES, ids=DEVICE_IDS)
@pytest.mark.parametrize("rows", [3, 8], ids=["slab-3", "slab-8"])
def test_the_streamed_slabs_agree_with_the_whole_volume(device: torch.device, rows: int):
    """A slab puts every sample where the whole volume puts it, to a fraction of the data's range.

    A stored transform never factorises, so this is the general path: the blend goes to
    ``grid_sample``, one fused kernel worth 4x, which takes NORMALISED coordinates and so divides by
    the extent of the tensor handed to it, and a slab is handed a window. That single region-local
    number is the whole of the disagreement. Everything else in the path is global, which is why it
    stays at rounding instead of moving a sample.

    The bound is far above what is measured and far below a moved map, which is wrong by voxels.
    Bit-identity still holds on the separable path, and ``test_resample.py`` pins it there.
    """
    image = _image()
    attribute = _attribute(image)
    volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0).to(device)
    for label, transform in _families(image):
        stage = _stage(image, transform)
        reference = stage(CASE, volume, Attribute(attribute))
        span = float((reference.max() - reference.min()).item())
        torch.testing.assert_close(
            _streamed(stage, volume, attribute, rows), reference, rtol=0.0, atol=1e-5 * span, msg=label
        )


def _streamed(stage: Resample, volume: torch.Tensor, attribute: Attribute, rows: int) -> torch.Tensor:
    """The volume resampled slab by slab, each from the source window the plan prices for it."""
    slabs = []
    for start in range(0, SIZE[0], rows):
        target = (slice(start, min(start + rows, SIZE[0])), slice(0, SIZE[1]), slice(0, SIZE[2]))
        source = tuple(stage.stream_region_source(CASE, target, list(SIZE), Attribute(attribute)))
        context = RegionContext(source, target, tuple(SIZE))
        slabs.append(stage.stream_region(CASE, volume[(slice(None), *source)], context, Attribute(attribute)))
    return torch.cat(slabs, dim=1)


def _slab_reads(stage: Resample, attribute: Attribute, rows: int) -> list[int]:
    reads = []
    for start in range(0, SIZE[0], rows):
        target = (slice(start, min(start + rows, SIZE[0])), slice(0, SIZE[1]), slice(0, SIZE[2]))
        source = stage.stream_region_source(CASE, target, list(SIZE), Attribute(attribute))
        reads.append(int(np.prod([part.stop - part.start for part in source])))
    return reads


def test_a_bspline_prices_a_region_by_the_control_points_around_it():
    # Large coefficients on the control points of the top of the lattice, small ones elsewhere: the bottom
    # slab reads a window grown by the small ones, as ngff-zarr bounds a block, not by the largest
    # coefficient anywhere (+40 mm along z reaches the whole volume from the bottom). And it still holds
    # what the run samples there.
    image = _image(oblique=False)
    transform = sitk.BSplineTransformInitializer(image, [5] * 3, 3)
    nx, ny, nz = transform.GetCoefficientImages()[0].GetSize()
    coefficients = np.random.RandomState(3).uniform(-0.3, 0.3, (3, nz, ny, nx))
    coefficients[:, -2:] = 40.0  # the last two planes of control points along z: 40 mm
    transform.SetParameters(coefficients.ravel().tolist())  # x component first, x fastest
    stage = _stage(image, transform)
    attribute = _attribute(image)
    source, target_grid = stage._grids_of(CASE)
    far = (slice(0, 4), slice(0, SIZE[1]), slice(0, SIZE[2]))
    local = stage.stream_region_source(CASE, far, list(SIZE), Attribute(attribute))
    region = target_grid.sub_grid(far)
    whole = source_window(region, source, stage._pricing_bound(CASE), stage._tap_margin)
    assert local[0].stop - local[0].start <= 8 < whole[0].stop - whole[0].start
    whole_reads = 0
    for start in range(0, SIZE[0], 4):
        slab = target_grid.sub_grid((slice(start, min(start + 4, SIZE[0])), slice(0, SIZE[1]), slice(0, SIZE[2])))
        window = source_window(slab, source, stage._pricing_bound(CASE), stage._tap_margin)
        whole_reads += int(np.prod([part.stop - part.start for part in window]))
    assert sum(_slab_reads(stage, attribute, 4)) < 0.75 * whole_reads

    volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
    reference = stage(CASE, volume, Attribute(attribute))
    streamed = _streamed(stage, volume, attribute, 4)
    torch.testing.assert_close(streamed, reference, rtol=0.0, atol=1e-5 * float(reference.abs().max()))


@pytest.mark.parametrize("mesh", [6, 60])
def test_a_bspline_reach_holds_every_landing_point(mesh):
    # 6 cells per axis takes the Bernstein form, 60 the control points' range alone: both hold every
    # point the region's voxels land on.
    image = _image(oblique=False)
    transform = sitk.BSplineTransformInitializer(image, [mesh] * 3, 3)
    transform.SetParameters(np.random.RandomState(0).uniform(-2.0, 2.0, len(transform.GetParameters())).tolist())
    stage = _stage(image, transform)
    _, target_grid = stage._grids_of(CASE)
    box = stage._region_reach(CASE, target_grid.sub_grid(tuple(slice(0, n) for n in SIZE)))
    field = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, image.GetSize(), image.GetOrigin(), image.GetSpacing(), image.GetDirection()
    )
    index = np.stack(np.meshgrid(*[np.arange(n) for n in image.GetSize()], indexing="ij"), -1)  # (x, y, z, xyz)
    points = np.asarray(image.GetOrigin()) + index * np.asarray(image.GetSpacing())
    landing = points.transpose(2, 1, 0, 3) + sitk.GetArrayFromImage(field)  # (z, y, x, xyz), as the field
    assert np.all(landing.reshape(-1, 3).min(axis=0) >= box.low_xyz - 1e-9)
    assert np.all(landing.reshape(-1, 3).max(axis=0) <= box.high_xyz + 1e-9)


def test_a_long_thin_region_on_an_anisotropic_lattice_is_priced_in_bounded_memory():
    # 10 000 control cells along x and one along y and z: within the Bernstein budget, and priced in
    # a few tens of MB. An operator over an axis's control points at once was quadratic in them, 3 GB
    # here for a 4 MB lattice.
    size = (4, 4, 10003)
    values = np.random.RandomState(0).uniform(-1.0, 1.0, (3, *size))
    stage = DisplacementStage(Grid(size, np.zeros(3), np.ones(3), np.eye(3)), values, 3)
    # World is index here: the region's outer faces span [1, 10001] along x and [1, 1.5] along y and z.
    region = Grid((1, 1, 10000), np.array([1.5, 1.25, 1.25]), np.array([1.0, 0.5, 0.5]), np.eye(3))
    tracemalloc.start()
    try:
        box = region_reach(region, (stage,))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 256 << 20
    # The Bernstein form, not the range alone, bounded it.
    range_low, range_high = stage.range_xyz
    assert np.all(box.low_xyz > region.world_box().low_xyz + range_low)
    assert np.all(box.high_xyz < region.world_box().high_xyz + range_high)


def test_a_slab_pulls_a_bounded_source_window():
    # The point of the whole exercise: on a map aligned with the storage axes a slab reads a slab,
    # not the volume.
    image = _image(oblique=False)
    stage = _stage(image, sitk.TranslationTransform(3, (2.0, -1.5, 1.0)))
    attribute = _attribute(image)
    for start in range(0, SIZE[0], 4):
        target = (slice(start, min(start + 4, SIZE[0])), slice(0, SIZE[1]), slice(0, SIZE[2]))
        source = stage.stream_region_source(CASE, target, list(SIZE), Attribute(attribute))
        assert source[0].stop - source[0].start <= 8, "a translated slab pulled more than its neighbours"
    assert sum(_slab_reads(stage, attribute, 4)) < 3 * np.prod(SIZE)


def test_an_oblique_map_does_not_bound_and_the_numbers_say_so():
    # Not a defect of the bound: the bound is exact here. A thin slab rotated against the storage
    # axes genuinely has an axis-aligned source box covering most of the volume, and it gets worse
    # the finer the decomposition. This is the measurement a cost model exists to report, and the
    # reason streaming this map is not automatically worth it.
    image = _image(oblique=True)
    stage = _stage(image, euler_map(image))
    attribute = _attribute(image)
    coarse = sum(_slab_reads(stage, attribute, SIZE[0])) / np.prod(SIZE)
    fine = sum(_slab_reads(stage, attribute, 4)) / np.prod(SIZE)
    assert fine > coarse, f"amplification must grow as slabs thin: {coarse:.2f}x then {fine:.2f}x"
    assert fine > 2.0, f"the oblique fixture is meant to be expensive, got {fine:.2f}x"


class TestLocality:
    def test_a_boundable_cohort_declares_regrid(self):
        image = _image()
        for label, transform in _families(image):
            stage = _stage(image, transform)
            assert stage.patch_locality(_attribute(image)).kind is LocalityKind.REGRID, label

    def test_a_case_without_geometry_falls_back_and_says_why(self):
        image = _image()
        stage = Resample(transforms={"reg": False})
        stage.set_datasets([_StoredTransform("reg", euler_map(image))])
        stage.transform_shape("", CASE, list(SIZE), Attribute())  # no Origin/Spacing/Direction
        locality = stage.patch_locality(Attribute())  # judged on the header handed over
        assert locality.kind is LocalityKind.WHOLE_VOLUME
        assert "physical space" in (locality.reason or "")

    def test_a_missing_transform_refuses_at_plan_time_and_says_which_group(self):
        """A map no route can apply refuses as the plan is built, not per case after bytes.

        Declaring WHOLE_VOLUME instead would print a fallback the run then contradicts by dying:
        the whole-volume path needs the same decode this refusal comes from.
        """
        image = _image()
        stage = Resample(transforms={"absent": False})
        stage.set_datasets([_StoredTransform("reg", euler_map(image))])
        with pytest.raises(TransformError, match="absent"):
            stage.transform_shape("", CASE, list(SIZE), _attribute(image))

    def test_a_spline_order_with_no_kernel_refuses_at_plan_time(self):
        """ITK writes orders 0 and 2 as readily as 3, and neither has a kernel here.

        The refusal has to happen where the plan is built, not where the value is finally sampled:
        a stage that decodes such a spline without complaint passes the plan and raises on the
        first region (halfway through a run, per case, after bytes are already written), and the
        whole-volume path raises the identical error, so there is no fallback to declare.
        """
        image = _image()
        quadratic = sitk.BSplineTransformInitializer(image, [5] * 3, 2)
        size = np.asarray(quadratic.GetParameters()).size
        quadratic.SetParameters(list(np.random.RandomState(3).uniform(-5.0, 5.0, size)))

        stage = Resample(transforms={"reg": False})
        stage.set_datasets([_StoredTransform("reg", quadratic)])
        with pytest.raises(TransformError, match="order 2"):
            stage.transform_shape("", CASE, list(SIZE), _attribute(image))

    def test_inverting_a_spline_refuses_at_plan_time_with_the_remedy(self):
        image = _image()
        stage = Resample(transforms={"reg": True})
        stage.set_datasets([_StoredTransform("reg", _bspline(image))])
        with pytest.raises(TransformError, match="Store the inverse"):
            stage.transform_shape("", CASE, list(SIZE), _attribute(image))

    def test_inverting_a_rigid_map_is_exact_and_still_streams(self):
        image = _image()
        transform = euler_map(image)
        stage = Resample(transforms={"reg": True})
        stage.set_datasets([_StoredTransform("reg", transform)])
        stage.transform_shape("", CASE, list(SIZE), _attribute(image))
        assert stage.patch_locality(_attribute(image)).kind is LocalityKind.REGRID
        volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
        want = sitk.GetArrayFromImage(sitk.Resample(image, image, transform.GetInverse(), sitk.sitkLinear, 0.0))
        got = stage(CASE, volume, _attribute(image)).squeeze(0).numpy()
        assert float(np.abs(want - got).max()) <= 1e-3 * float(np.abs(want).max())


class TestSampling:
    def test_a_label_map_is_not_blended(self):
        labels = (np.abs(_phantom()) % 5).astype(np.uint8)
        image = sitk.GetImageFromArray(labels)
        image.SetSpacing((0.8, 1.2, 1.5))
        image.SetOrigin((10.0, -5.0, 2.0))
        stage = _stage(image, euler_map(image))
        got = stage(CASE, torch.from_numpy(labels).unsqueeze(0), _attribute(image)).squeeze(0).numpy()
        want = sitk.GetArrayFromImage(sitk.Resample(image, image, euler_map(image), sitk.sitkNearestNeighbor, 0.0))
        np.testing.assert_array_equal(got, want)
        assert set(np.unique(got)) <= set(np.unique(labels))

    def test_the_fill_reaches_where_the_map_leaves_the_source(self):
        image = _image(oblique=False)
        transform = sitk.TranslationTransform(3, (12.0, 9.0, 6.0))
        stage = _stage(image, transform, fill=-1234.0)
        volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
        got = stage(CASE, volume, _attribute(image)).squeeze(0).numpy()
        want = sitk.GetArrayFromImage(sitk.Resample(image, image, transform, sitk.sitkLinear, -1234.0))
        assert 0 < int((want == -1234.0).sum()) < want.size
        np.testing.assert_array_equal(got == -1234.0, want == -1234.0)


class TestRefusals:
    def test_an_unknown_interpolation_is_refused_at_construction(self):
        with pytest.raises(TransformError, match="interpolation"):
            Resample(transforms={"reg": False}, interpolation="lanczos")

    def test_no_transforms_is_refused_at_construction(self):
        with pytest.raises(TransformError, match="empty 'transforms'"):
            Resample(transforms={})

    def test_the_inverse_direction_says_what_to_do_instead(self):
        stage = Resample(transforms={"reg": False})
        assert stage.inverse_patch_locality(Attribute()).kind is LocalityKind.WHOLE_VOLUME
        with pytest.raises(TransformError, match="inverse: false"):
            stage.inverse(CASE, torch.zeros(1, 2, 2, 2), Attribute())


class TestCompositeOrder:
    def test_two_groups_compose_as_they_always_did(self):
        # Declaration order has always meant SimpleITK's composite order (last declared applied
        # first), because this stage built a CompositeTransform from the declared list. Decoding
        # normalizes to application order, so the reversal has to be reinstated, and pinned.
        image = _image(oblique=False)
        first = sitk.TranslationTransform(3, (4.0, 0.0, 0.0))
        second = sitk.ScaleTransform(3, (1.5, 1.5, 1.5))
        stage = Resample(transforms={"a": False, "b": False})

        class _Two:
            def is_dataset_exist(self, group: str, name: str) -> bool:
                del name
                return group in ("a", "b")

            def read_transform(self, group: str, name: str):
                del name
                return first if group == "a" else second

        stage.set_datasets([_Two()])
        stage.transform_shape("", CASE, list(SIZE), _attribute(image))
        volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
        got = stage(CASE, volume, _attribute(image)).squeeze(0).numpy()
        want = sitk.GetArrayFromImage(
            sitk.Resample(image, image, sitk.CompositeTransform([first, second]), sitk.sitkLinear, 0.0)
        )
        assert float(np.abs(want - got).max()) <= 1e-3 * float(np.abs(want).max())


class _CrossFrameStore:
    """One root answering both lookups a cross-frame resample makes: the reference's header and the
    stored transform bridging the frames."""

    def __init__(self, reference: "sitk.Image", transform: "sitk.Transform") -> None:
        self.reference = reference
        self.transform = transform

    def is_dataset_exist(self, group: str, name: str) -> bool:
        del name
        return group in ("Reference", "reg")

    def get_infos(self, group: str, name: str):
        del group, name
        return [1, *list(self.reference.GetSize())[::-1]], _attribute(self.reference)

    def read_transform(self, group: str, name: str) -> "sitk.Transform":
        del group, name
        return self.transform


def test_a_stored_map_bridging_disjoint_frames_is_not_refused_as_disjoint():
    """An MR and a CT can sit 1000 mm apart in stage coordinates with a rigid bridging them.

    The all-fill refusal gates on coverage, and coverage must be judged THROUGH the declared map:
    judged before applying it, every cross-frame registration apply (the situation the stage
    exists to serve) is refused as disjoint. The counter-assert keeps the gate alive: a map that
    leads nowhere still refuses.
    """
    from konfai.data.transform import Resample

    case = _image(oblique=False)
    case.SetOrigin((1000.0, 0.0, 0.0))
    reference = _image(oblique=False)  # origin (10, -5, 2): ~1000 mm from the case in x
    bridge = sitk.TranslationTransform(3, (990.0, 5.0, -2.0))  # target world -> case world

    stage = Resample(reference="ref", reference_group="Reference", transforms={"reg": False})
    stage.set_datasets([_CrossFrameStore(reference, bridge)])
    assert stage.transform_shape("", CASE, list(SIZE), _attribute(case)) == list(SIZE)
    assert stage.coverage(CASE) > 0.9

    astray = sitk.TranslationTransform(3, (500000.0, 0.0, 0.0))
    refused = Resample(reference="ref", reference_group="Reference", transforms={"reg": False})
    refused.set_datasets([_CrossFrameStore(reference, astray)])
    with pytest.raises(TransformError, match="nothing but 'fill'"):
        refused.transform_shape("", CASE, list(SIZE), _attribute(case))


def test_cubic_tracks_the_bspline_oracle_closer_than_linear() -> None:
    """Keys' cubic is a real cubic reconstruction: brought to another density, the phantom must
    land nearer SimpleITK's spline resample than the linear blend does."""
    image = _image(oblique=False)
    volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
    outputs: dict[str, torch.Tensor] = {}
    attribute = _attribute(image)
    for interpolation in ("linear", "cubic"):
        attribute = _attribute(image)
        stage = Resample(spacing=[0.5, 0.9, 1.1], interpolation=interpolation)
        outputs[interpolation] = stage(CASE, volume.clone(), attribute)
    reference = sitk.Image([int(extent) for extent in reversed(outputs["cubic"].shape[1:])], sitk.sitkFloat32)
    reference.SetOrigin(tuple(attribute.get_np_array("Origin")))
    reference.SetSpacing(tuple(attribute.get_np_array("Spacing")))
    reference.SetDirection(tuple(attribute.get_np_array("Direction")))
    oracle = sitk.GetArrayFromImage(sitk.Resample(image, reference, sitk.Transform(), sitk.sitkBSpline, 0.0))
    crop = (slice(2, -2),) * 3  # away from the border, where tap-clamp and spline-edge policies differ
    error = {name: float(np.abs(out.numpy()[0][crop] - oracle[crop]).mean()) for name, out in outputs.items()}
    assert error["cubic"] < error["linear"]


@pytest.mark.parametrize(
    ("dtype", "blended"),
    [
        (torch.uint8, False),
        (torch.int64, False),
        (torch.bool, False),
        (torch.int16, True),
        (torch.uint16, True),
        (torch.int32, True),
        (torch.float32, True),
    ],
)
def test_an_unset_interpolation_picks_labels_by_dtype(dtype: torch.dtype, blended: bool) -> None:
    """uint8, int64 (an Argmax's output) and bool keep their values; the integer types scanners store
    intensities in are blended like any image."""
    volume = torch.zeros((1, 4, 4, 8), dtype=dtype)
    volume[..., 4:] = True if dtype is torch.bool else 100
    attribute = Attribute()
    attribute["Origin"] = np.zeros(3)
    attribute["Spacing"] = np.ones(3)
    attribute["Direction"] = np.eye(3).ravel()
    out = Resample(spacing=[0.5, 0.0, 0.0])(CASE, volume, attribute)
    assert out.dtype == dtype
    assert (len(torch.unique(out)) > 2) is blended


def test_a_stated_interpolation_wins_over_the_dtype() -> None:
    volume = torch.zeros((1, 4, 4, 8), dtype=torch.int64)
    volume[..., 4:] = 100
    attribute = Attribute()
    attribute["Origin"] = np.zeros(3)
    attribute["Spacing"] = np.ones(3)
    attribute["Direction"] = np.eye(3).ravel()
    out = Resample(spacing=[0.5, 0.0, 0.0], interpolation="linear")(CASE, volume, attribute)
    assert len(torch.unique(out)) > 2


def test_cubic_saturates_overshoot_instead_of_wrapping() -> None:
    """Keys' negative lobes overshoot beside an edge, and an integer cast would WRAP the overshoot
    to the opposite extreme: a uint8 step must stay a step, saturated at its plateaus."""
    volume = torch.zeros((1, 4, 4, 32), dtype=torch.uint8)
    volume[..., 16:] = 255
    attribute = Attribute()
    attribute["Origin"] = np.zeros(3)
    attribute["Spacing"] = np.ones(3)
    attribute["Direction"] = np.eye(3).ravel()
    stage = Resample(spacing=[0.5, 0.0, 0.0], interpolation="cubic")
    out = stage(CASE, volume, attribute)
    assert out.dtype == torch.uint8
    dark, bright = out[..., : out.shape[-1] // 2 - 2], out[..., out.shape[-1] // 2 + 2 :]
    assert int(dark.max()) <= 50
    assert int(bright.min()) >= 200


class _FieldPerCase:
    """A dense field per case, built from the case's name: what a cohort's transform group answers."""

    def is_dataset_exist(self, group: str, name: str) -> bool:
        del name
        return group == "reg"

    def read_transform(self, group: str, name: str) -> "sitk.Transform":
        del group
        rng = np.random.RandomState(int(name.rsplit("_", 1)[1]))
        image = sitk.GetImageFromArray(rng.normal(0.0, 2.0, (*SIZE, 3)), isVector=True)
        return sitk.DisplacementFieldTransform(image)


def test_the_plan_keeps_a_case_s_bound_and_the_run_holds_one_case_s_stages():
    """Planning a cohort of dense fields keeps three vectors per case, not the fields: the object
    that crosses mp.spawn does not grow with the cohort, and a rank holds the stages of the case it
    is sampling and of no other."""
    import pickle

    image = _image(oblique=False)
    attribute = _attribute(image)
    field_bytes = int(np.prod(SIZE)) * 3 * 8

    def planned(cases: int) -> Resample:
        stage = Resample(transforms={"reg": False})
        stage.set_datasets([_FieldPerCase()])
        for case in range(cases):
            stage.transform_shape("", f"CASE_{case:03d}", list(SIZE), Attribute(attribute))
        return stage

    one, ten = planned(1), planned(10)
    assert not one._stored and not ten._stored, "the plan must not hold decoded stages"
    assert len(ten._maps) == 10
    assert len(pickle.dumps(ten)) < field_bytes, "the pickle carries a field's values"
    assert len(pickle.dumps(ten)) - len(pickle.dumps(one)) < 9 * 1024, "a case is its grid and its bound"

    volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
    first = ten("CASE_003", volume, Attribute(attribute))
    # The cache is keyed on (case, box): a field read for one region answers for that one.
    assert {key[0] for key in ten._stored} == {"CASE_003"}
    ten("CASE_007", volume, Attribute(attribute))
    assert {key[0] for key in ten._stored} == {"CASE_003", "CASE_007"}, "the last cases are held, in bound"
    ten.stored_stage_bytes = 1
    ten("CASE_005", volume, Attribute(attribute))
    assert {key[0] for key in ten._stored} == {"CASE_005"}, "past the bound, the slot follows the case"
    # The same values as a stage that decoded the map once and kept it.
    kept = planned(10)
    kept._stored[("CASE_003", None)] = kept._decode_stored("CASE_003")
    torch.testing.assert_close(first, kept("CASE_003", volume, Attribute(attribute)), rtol=0.0, atol=0.0)
    # What a rank receives holds no stages either; it decodes what it samples.
    rank = pickle.loads(pickle.dumps(ten))
    assert not rank._stored and set(rank._maps) == set(ten._maps)
    torch.testing.assert_close(rank("CASE_003", volume, Attribute(attribute)), first, rtol=0.0, atol=0.0)


class _SlicedFieldStore:
    """A store that serves a dense field group and can serve a slice of it, counting what is asked."""

    def __init__(self, attribute: Attribute, reference: "sitk.Image | None" = None) -> None:
        self.values = np.random.RandomState(4).normal(0.0, 2.0, (3, *SIZE))
        self.header = Attribute(attribute)
        self.header[DISPLACEMENT_FIELD_ATTRIBUTE] = "true"
        self.reference = reference
        self.asked: list[tuple[int, ...]] = []
        self.whole = 0

    def is_dataset_exist(self, group: str, name: str) -> bool:
        del name
        return group == "reg" or (group == "Reference" and self.reference is not None)

    def get_infos(self, group: str, name: str) -> tuple[list[int], Attribute]:
        del name
        if group == "Reference" and self.reference is not None:
            return [1, *list(self.reference.GetSize())[::-1]], _attribute(self.reference)
        return [int(extent) for extent in self.values.shape], Attribute(self.header)

    def read_data(self, group: str, name: str) -> tuple[np.ndarray, Attribute]:
        del group, name
        self.whole += 1
        return self.values, Attribute(self.header)

    def read_data_slice(self, group: str, name: str, slices) -> tuple[np.ndarray, Attribute]:
        del group, name
        block = self.values[tuple(slices)]
        self.asked.append(tuple(block.shape[1:]))
        return block, Attribute(self.header)


def test_a_stored_field_bridging_disjoint_frames_is_not_refused_as_disjoint():
    """The rigid case above, with the bridge stored as a dense field instead of a matrix.

    The plan prices a field at the identity, declared or stored, because nothing bounds one from
    headers. So coverage judged through the priced map is zero for exactly the cohort the stage
    exists to serve -- ten brains registered onto a template they sit 25 mm from -- and the all-fill
    gate has to let a field through the way it already lets a declared one through. It did not, and
    the whole build would have been refused before a byte was read.
    """
    case = _image(oblique=False)
    case.SetOrigin((1000.0, 0.0, 0.0))
    reference = _image(oblique=False)  # origin (10, -5, 2): ~1000 mm from the case in x
    source = _SlicedFieldStore(_attribute(reference), reference=reference)
    source.values[:] = 0.0
    source.values[0] = 990.0  # the offset between the frames, carried in every voxel

    stage = Resample(reference="ref", reference_group="Reference", transforms={"reg": False})
    stage.set_datasets([source])
    # Does not raise, which is the whole test: the gate cannot know where a field reaches, so it
    # does not pretend to. transform_shape is where it fires, before a byte is read.
    assert stage.transform_shape("", "CASE_000", list(SIZE), Attribute(_attribute(case))) == list(SIZE)
    # And the target is NOT the case's own grid, so the gate was really reached: the affine part of
    # the priced map is the identity, and coverage judged through it is nothing at all.
    assert stage.coverage("CASE_000") == 0.0


def test_a_region_reads_the_window_of_a_stored_field_and_not_the_field():
    """A stored dense field is read on the box its region reaches, not whole.

    The declared route has always done this (``_field_stage``); the stored one read every voxel of
    every member, so a chain the plan sized in gigabytes held tens of them beside the budget --
    a cost the sizing never saw, because a decoded transform lives outside the regions it prices.
    At full resolution that is 14.5 GiB per case on disk and twice that in memory, float64 on the
    way in.

    Counted at the store, not inferred: what a region asks for is the slice it asks for.
    """
    attribute = _attribute(_image(oblique=False))
    source = _SlicedFieldStore(attribute)
    stage = Resample(transforms={"reg": False})
    stage.set_datasets([source])
    stage.transform_shape("", "CASE_000", list(SIZE), Attribute(attribute))

    grid = Grid.of(list(SIZE), Attribute(attribute), "the case")
    source.asked.clear()
    stage._stages("CASE_000", grid.sub_grid((slice(0, 2), slice(0, 2), slice(0, 2))))

    assert source.asked, "the region read a window rather than the whole entry"
    read = source.asked[-1]
    assert all(got < full for got, full in zip(read, SIZE, strict=True)), (
        f"a 2x2x2 region read {list(read)} of a {list(SIZE)} field"
    )
    # A second region is its own read: the cache is keyed on the box, so it cannot be handed the
    # first one's window and sample outside it.
    source.asked.clear()
    stage._stages("CASE_000", grid.sub_grid((slice(18, 20), slice(24, 26), slice(30, 32))))
    assert (source.asked and source.asked[-1] != read) or len(stage._stored) == 2


@pytest.mark.slow
def test_the_slabbed_walk_lands_each_slab_in_the_one_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Above the walk budget the general path gathers slab by slab, and each slab is written into
    the output as it lands: bit for bit the single pass, with no parts held for a cat."""
    from konfai.data.transform import resample as transform_module

    image = _image(oblique=True)
    attribute = _attribute(image)
    volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
    # Cubic: the host resampler declines it, so the walk serves the region on the CPU too.
    stage = _stage(image, euler_map(image), interpolation="cubic")
    whole = stage(CASE, volume, Attribute(attribute))
    monkeypatch.setattr(transform_module, "walk_rows", lambda *args, **kwargs: 5)
    joins: list[int] = []
    cat = torch.cat
    monkeypatch.setattr(torch, "cat", lambda *args, **kwargs: joins.append(1) or cat(*args, **kwargs))
    slabbed = stage(CASE, volume, Attribute(attribute))
    assert torch.equal(slabbed, whole)
    assert not joins


def _diagonal_maps(image) -> list[tuple[str, "sitk.Transform"]]:
    translation = sitk.TranslationTransform(3, (2.3, -1.7, 0.9))
    scale = sitk.ScaleTransform(3, (1.15, 0.9, 1.3))
    scale.SetCenter(image.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in image.GetSize()]))
    return [
        ("translation", translation),
        ("scale", scale),
        ("translation-then-scale", sitk.CompositeTransform([translation, scale])),
    ]


@pytest.mark.slow
def test_a_diagonal_stored_map_resamples_separably_within_the_routes_it_replaces() -> None:
    """A stored translation, an axis-aligned scale or their composition factorises: the region is
    read one axis at a time, from the very coordinates the general walk computes, and no coordinate
    per voxel is built. The values stay within the rounding of the two routes that served these
    maps before, the general walk and the host resampler, both kept here as oracles: measured at
    most 1.3e-6 of the range against the walk (grid_sample's normalisation) and 4.3e-8 against ITK
    (one float32 ulp) on a float32 blend, one unit on at most 0.23% of the voxels of an int16
    blend, and nothing at all on a nearest pick, where every route copies the same voxel.
    """
    from konfai.data.sampling import gather, source_index
    from konfai.data.transform.resample import _resample_with_sitk

    image = _image(oblique=False)
    counts = (_phantom() * 4.0).astype(np.int16)
    for array in (_phantom(), counts):
        payload = sitk.GetImageFromArray(array)
        payload.CopyInformation(image)
        attribute = _attribute(payload)
        volume = torch.from_numpy(array).unsqueeze(0)
        span = float(array.max() - array.min())
        for label, transform in _diagonal_maps(payload):
            for mode in ("linear", "nearest"):
                stage = _stage(payload, transform, interpolation=mode)
                assert stage.slab_height_sensitive(CASE) is False, label
                got = stage(CASE, volume, Attribute(attribute))
                source, target = stage._grids_of(CASE)
                stages = stage._stages(CASE, target)
                walk = gather(
                    volume, source_index(target, source, stages, torch.device("cpu")), [0, 0, 0], list(SIZE), mode, 0.0
                )
                host = _resample_with_sitk(volume, target, source, stages, [0, 0, 0], mode, 0.0)
                assert host is not None
                if mode == "nearest":
                    assert torch.equal(got, walk) and torch.equal(got, host), label
                    continue
                for name, other, band in (("walk", walk, 3e-6), ("host", host, 1e-7)):
                    apart = (got.double() - other.double()).abs()
                    if array.dtype == np.int16:
                        assert float(apart.max()) <= 1.0, f"{label}/{name}: {float(apart.max())} units apart"
                        assert int((apart > 0).sum()) <= apart.numel() // 200, f"{label}/{name}: the seam is not a seam"
                    else:
                        assert float(apart.max()) <= band * span, f"{label}/{name}: {float(apart.max()):.3g}"
    rotated = _stage(image, euler_map(image))
    assert rotated.slab_height_sensitive(CASE) is True


def test_a_diagonal_stored_map_matches_simpleitk_on_a_label_map() -> None:
    """The external oracle for the separable route through a stored map: a nearest pick through a
    translation and a scale lands every label where sitk.Resample lands it, byte for byte."""
    labels = (np.abs(_phantom()) % 7).astype(np.uint8)
    image = sitk.GetImageFromArray(labels)
    image.CopyInformation(_image(oblique=False))
    volume = torch.from_numpy(labels).unsqueeze(0)
    for label, transform in _diagonal_maps(image):
        stage = _stage(image, transform)
        got = stage(CASE, volume, _attribute(image)).squeeze(0).numpy()
        want = sitk.GetArrayFromImage(sitk.Resample(image, image, transform, sitk.sitkNearestNeighbor, 0.0))
        np.testing.assert_array_equal(got, want, err_msg=label)


class TestTheHostRouteReusesItsInputImage:
    """ITK's input image is filled in place from one region to the next, replaced on a change of
    shape or dtype (a same-length array is never reinterpreted), and never held past a whole-volume
    call or across a pickle."""

    def test_one_shape_fills_the_image_in_place_and_another_replaces_it(self):
        holder = _SitkInput()
        array = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        first = holder.filled(array)
        assert holder.filled(array + 1.0) is first
        assert np.array_equal(sitk.GetArrayViewFromImage(first), array + 1.0)
        for other in (array.view(np.int32), array.reshape(3, 2, 4)):  # the same 96 bytes
            image = holder.filled(other)
            assert image is not first
            assert image.GetSize() == other.shape[::-1]
            assert np.array_equal(sitk.GetArrayViewFromImage(image), other)
        holder.drop()
        assert holder.filled(array) is not first

    def test_a_simpleitk_without_the_in_place_fill_is_still_a_simpleitk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The fill is a private symbol of the wrapper: optional on its own.

        Guarded in the same clause as the package, a SimpleITK not exporting it made the whole
        module read as no SimpleITK at all, and every stage needing one refused with an install
        hint for a package that is installed.
        """
        import SimpleITK.SimpleITK as core

        monkeypatch.delattr(core, "_SetImageFromArray")
        assert _optional_image_filler() is None
        assert transform_module.sitk is not None

        monkeypatch.setattr("konfai.data.transform.resample._set_image_from_array", None)
        holder = _SitkInput()
        array = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        first = holder.filled(array)
        assert holder.filled(array + 1.0) is not first
        assert np.array_equal(sitk.GetArrayViewFromImage(holder.filled(array + 1.0)), array + 1.0)

    def test_a_sweep_keeps_the_image_and_a_whole_volume_call_does_not(self):
        image = _image()
        attribute = _attribute(image)
        volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
        stage = _stage(image, euler_map(image))  # never separable: the host route runs ITK
        target = (slice(0, 4), slice(0, SIZE[1]), slice(0, SIZE[2]))
        source = tuple(stage.stream_region_source(CASE, target, list(SIZE), Attribute(attribute)))
        context = RegionContext(source, target, tuple(SIZE))
        stage.stream_region(CASE, volume[(slice(None), *source)], context, Attribute(attribute))
        held = stage._sitk_input._image
        assert held is not None
        stage.stream_region(CASE, volume[(slice(None), *source)], context, Attribute(attribute))
        assert stage._sitk_input._image is held
        assert stage.__getstate__()["_sitk_input"]._image is None
        stage.stream_abort(CASE)
        assert stage._sitk_input._image is None
        stage(CASE, volume, Attribute(attribute))
        assert stage._sitk_input._image is None


if __name__ == "__main__":  # the golden fixture's regeneration entry point
    if sys.argv[1:] != ["--regenerate"]:
        raise SystemExit(f"usage: python {Path(__file__).name} --regenerate")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(GOLDEN, **_golden_resamples())
    print(f"wrote {GOLDEN} ({GOLDEN.stat().st_size / 1024:.0f} KiB)")


SIZE_2D = (40, 52)


def _image_2d(oblique: bool = True) -> "sitk.Image":
    """A high-frequency 2-D phantom on an anisotropic grid off the origin, its direction a rotation."""
    y, x = np.meshgrid(*[np.arange(extent, dtype=np.float64) for extent in SIZE_2D], indexing="ij")
    image = sitk.GetImageFromArray((100.0 * np.sin(1.3 * y) + 80.0 * np.cos(1.9 * x)).astype(np.float32))
    image.SetSpacing((0.8, 1.2))
    image.SetOrigin((10.0, -5.0))
    if oblique:
        a = np.deg2rad(20.0)
        image.SetDirection((np.cos(a), -np.sin(a), np.sin(a), np.cos(a)))
    return image


def _families_2d(image) -> list[tuple[str, "sitk.Transform"]]:
    centre = image.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in image.GetSize()])
    return [
        ("euler", sitk.Euler2DTransform(centre, 0.17, (2.0, -1.5))),
        ("affine", sitk.AffineTransform((1.08, 0.06, -0.04, 0.93), (3.0, -2.0), centre)),
        ("bspline", _bspline(image, amplitude=4.0)),
        ("field", _field(image, amplitude=4.0)),
    ]


@pytest.mark.parametrize("oblique", [False, True], ids=["axis-aligned", "oblique"])
def test_a_2d_image_is_warped_through_a_2d_map_as_simpleitk_warps_it(oblique: bool) -> None:
    """A 2-D map (rigid, affine, BSpline or displacement field) warps a 2-D image without passing it through a volume
    one plane thick."""
    image = _image_2d(oblique)
    plane = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
    for label, transform in _families_2d(image):
        stage = Resample(transforms={"reg": False})
        stage.set_datasets([_StoredTransform("reg", transform)])
        stage.transform_shape("", CASE, list(SIZE_2D), _attribute(image))
        want = sitk.GetArrayFromImage(sitk.Resample(image, image, transform, sitk.sitkLinear, 0.0))
        got = stage(CASE, plane, _attribute(image)).squeeze(0).numpy()
        deviation = float(np.abs(want - got).max())
        assert deviation <= 1e-3 * float(np.abs(want).max()), f"{label}: {deviation:.4g}"


@pytest.mark.parametrize(
    "transform", [Resample(shape=[4, 4, 4]), Resample(scale=[0.5, 0.5, 0.5]), Resample.coarsened(64)]
)
@pytest.mark.parametrize("header", [(), ("Spacing",)])
def test_the_inverse_of_a_case_without_a_full_geometry_fills_its_extent(
    transform: Resample, header: tuple[str, ...]
) -> None:
    """A header that says no origin records no grid: the inverse reads the one the forward sampled, never pixel for
    pixel from a corner."""
    volume = torch.rand(1, 4, 4, 4)
    attribute = Attribute({key: np.full(3, 2.0) for key in header})
    transform("case", torch.zeros(1, 8, 8, 8), attribute)
    restored = transform.inverse("case", volume, attribute)
    expected = torch.nn.functional.interpolate(volume[None], size=(8, 8, 8), mode="trilinear", align_corners=False)[0]
    torch.testing.assert_close(restored, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("interpolation", ["linear", "nearest", "cubic"])
@pytest.mark.parametrize(("spacing", "shape"), [([1.5, 1.5, 1.5], (13, 17, 11)), ([0.7, 2.3, 1.1], (9, 14, 20))])
def test_an_inverse_onto_a_grid_placed_by_its_extent_reads_no_fill(interpolation, spacing, shape) -> None:
    # The outer faces of the grid restored and of the one held coincide: no voxel restored reads past what is held,
    # so an inverse_fill is never read there, and a program undoing the resample has no fill to carry.
    stage = Resample(spacing=spacing, interpolation=interpolation, inverse_fill=-7.0)
    attribute = Attribute()
    attribute["Origin"], attribute["Spacing"] = np.array([3.0, -2.0, 7.0]), np.array([1.0, 1.1, 0.9])
    attribute["Direction"] = np.eye(3).flatten()
    volume = torch.from_numpy(np.random.default_rng(0).normal(size=(1, *shape)).astype(np.float32))
    stage.transform_shape("CT", CASE, list(shape), attribute)
    held = stage(CASE, volume.clone(), attribute)
    assert not (stage.inverse(CASE, held, attribute) == -7.0).any()
