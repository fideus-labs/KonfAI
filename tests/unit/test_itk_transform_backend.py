# Copyright (c) 2025 Valentin Boussot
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

"""The ``:itktransform`` backend: a displacement field written as an ITK transform file, by regions.

``sitk.WriteTransform`` needs the whole field resident in float64; the FILE is three HDF5 datasets
that write by regions. Both write paths must be the same file to ITK's reader (same type, fixed
parameters and parameters, exactly), and an entry must read back through ``Dataset.read_transform``
as the transform it stores."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("h5py")

from konfai.utils.dataset import Attribute, Dataset  # noqa: E402
from konfai.utils.dataset import h5 as h5_module  # noqa: E402
from konfai.utils.errors import DatasetManagerError  # noqa: E402
from oracle_support import geometry  # noqa: E402

_ORIGIN, _SPACING = [7.0, -3.0, 10.0], [1.5, 1.5, 2.0]
_DIRECTION = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def _attributes() -> Attribute:
    return geometry(_ORIGIN, _SPACING, _DIRECTION)


def _field(seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).normal(size=(3, 4, 5, 6)) * 8).astype(np.float32)


def _oracle(field: np.ndarray, attributes: Attribute | None = None) -> "sitk.DisplacementFieldTransform":
    """What ``sitk.WriteTransform`` would have written, held in memory instead: the field on the geometry of
    ``attributes`` (the 3-D one above by default)."""
    attributes = _attributes() if attributes is None else attributes
    image = sitk.GetImageFromArray(np.moveaxis(field, 0, -1).astype(np.float64), isVector=True)
    image.SetOrigin(attributes.get_np_array("Origin").tolist())
    image.SetSpacing(attributes.get_np_array("Spacing").tolist())
    image.SetDirection(attributes.get_np_array("Direction").tolist())
    return sitk.DisplacementFieldTransform(sitk.Cast(image, sitk.sitkVectorFloat64))


def test_the_whole_write_is_the_file_sitk_would_have_written(tmp_path: Path) -> None:
    field = _field()
    Dataset(tmp_path / "out", "itktransform").write("Transform", "P000", field, _attributes())

    got = sitk.ReadTransform(str(tmp_path / "out" / "P000" / "Transform.h5"))
    want = _oracle(field)
    assert got.GetFixedParameters() == want.GetFixedParameters()
    assert got.GetParameters() == want.GetParameters()


@pytest.mark.parametrize(("shape", "tile"), [((4, 5, 6), (2, 5, 6)), ((4, 5, 6), (3, 2, 4)), ((7, 9), (3, 4))])
def test_the_streamed_write_is_the_same_file(tmp_path: Path, shape: tuple[int, ...], tile: tuple[int, ...]) -> None:
    """Region by region, slabs or boxes in any order, and the same bytes of parameters as the whole field."""
    rank = len(shape)
    field = (np.random.default_rng(1).normal(size=(rank, *shape)) * 8).astype(np.float32)
    attributes = _attributes() if rank == 3 else geometry((4.0, -2.0), (0.9, 1.3), (0.0, -1.0, 1.0, 0.0))
    stream = Dataset(tmp_path / "out", "itktransform").open_data_stream(
        "Transform", "P000", [rank, *shape], np.dtype("float32"), attributes
    )
    assert stream is not None
    axes = [
        [slice(start, min(start + step, extent)) for start in range(0, extent, step)]
        for extent, step in zip(shape, tile, strict=True)
    ]
    with stream:
        empty = (slice(0, rank), slice(0, 0), *(slice(None),) * (rank - 1))
        stream.write_slice(empty, field[empty])  # an empty region writes nothing
        for box in reversed(list(itertools.product(*axes))):
            stream.write_slice((slice(0, rank), *box), field[(slice(None), *box)])

    got = sitk.ReadTransform(str(tmp_path / "out" / "P000" / "Transform.h5"))
    want = _oracle(field, attributes)
    assert got.GetFixedParameters() == want.GetFixedParameters()
    assert got.GetParameters() == want.GetParameters()


def test_a_streamed_region_without_every_component_is_refused(tmp_path: Path) -> None:
    dataset = Dataset(tmp_path / "out", "itktransform")
    stream = dataset.open_data_stream("Transform", "P000", [3, 4, 5, 6], np.dtype("float32"), _attributes())
    assert stream is not None
    with pytest.raises(DatasetManagerError, match="interleaves the components"), stream:
        stream.write_slice((slice(0, 1), slice(0, 4), slice(0, 5), slice(0, 6)), _field()[:1])


def test_an_aborted_stream_leaves_no_entry(tmp_path: Path) -> None:
    """A reader must never see a half-written transform under the final name."""
    dataset = Dataset(tmp_path / "out", "itktransform")
    stream = dataset.open_data_stream("Transform", "P000", [3, 4, 5, 6], np.dtype("float32"), _attributes())
    assert stream is not None
    stream.write_slice((slice(0, 3), slice(0, 2), slice(0, 5), slice(0, 6)), _field()[:, 0:2])
    stream.abort()

    assert not (tmp_path / "out" / "P000" / "Transform.h5").exists()


def test_an_entry_reads_back_as_the_transform_it_stores(tmp_path: Path) -> None:
    """``read_transform`` and ``get_infos`` answer from the file: the field, its grid, its marker."""
    field = _field(2)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())

    shape, attributes = dataset.get_infos("Transform", "P000")
    assert shape == [3, 4, 5, 6]
    np.testing.assert_allclose(attributes.get_np_array("Origin"), _ORIGIN)

    back = dataset.read_transform("Transform", "P000")
    want = _oracle(field)
    for point in ((8.0, -2.0, 11.0), (7.5, -2.5, 12.0)):
        assert back.TransformPoint(point) == pytest.approx(want.TransformPoint(point))


def test_a_foreign_affine_file_reads_back_too(tmp_path: Path) -> None:
    """The backend serves any ITK transform file on the read side, not only the fields it writes."""
    affine = sitk.AffineTransform(3)
    affine.SetTranslation((2.0, -1.0, 3.0))
    case = tmp_path / "out" / "P000"
    case.mkdir(parents=True)
    sitk.WriteTransform(affine, str(case / "Reg.h5"))

    back = Dataset(tmp_path / "out", "itktransform").read_transform("Reg", "P000")
    point = (1.0, 2.0, 3.0)
    assert back.TransformPoint(point) == pytest.approx(affine.TransformPoint(point))


def test_a_foreign_text_transform_serves_headers_without_crashing(tmp_path: Path) -> None:
    """A legacy `.tfm` is TEXT (`#Insight Transform File V1.0`), not HDF5: the header fast path
    must not open it with h5py."""
    affine = sitk.AffineTransform(3)
    affine.SetTranslation((2.0, -1.0, 3.0))
    case = tmp_path / "out" / "P000"
    case.mkdir(parents=True)
    sitk.WriteTransform(affine, str(case / "Reg.tfm"))

    dataset = Dataset(tmp_path / "out", "itktransform")
    shape, _attributes_back = dataset.get_infos("Reg", "P000")
    assert len(shape) == 2  # parameter rows, not a field
    assert not dataset.bounded_region_reads("Reg", "P000")
    back = dataset.read_transform("Reg", "P000")
    point = (1.0, 2.0, 3.0)
    assert back.TransformPoint(point) == pytest.approx(affine.TransformPoint(point))


def test_rewriting_a_tfm_entry_lands_on_the_h5_name(tmp_path: Path) -> None:
    """The write is HDF5; renamed onto a resolved `.tfm` it would corrupt that entry, since ITK
    selects its transform IO from the extension. One entry per name survives the rewrite."""
    affine = sitk.AffineTransform(3)
    case = tmp_path / "out" / "P000"
    case.mkdir(parents=True)
    sitk.WriteTransform(affine, str(case / "Reg.tfm"))

    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Reg", "P000", _field(7), _attributes())

    assert (case / "Reg.h5").is_file()
    assert not (case / "Reg.tfm").exists()


def test_a_stepped_region_read_honours_the_leading_axis_step(tmp_path: Path) -> None:
    """The row span is read whole and the step subsamples it: same values as slicing the whole."""
    field = _field(5)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())

    whole, _ = dataset.read_data("Transform", "P000")
    region, _ = dataset.read_data_slice("Transform", "P000", (slice(0, 3), slice(0, 4, 2), slice(2, 5), slice(0, 4)))

    np.testing.assert_array_equal(np.asarray(region), np.asarray(whole)[:, 0:4:2, 2:5, 0:4])


def test_a_region_read_decodes_only_its_rows_and_matches_the_whole(tmp_path: Path) -> None:
    """The parameters are HDF5, so a slab reads the span it maps to: same values as the whole."""
    field = _field(3)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())

    assert dataset.bounded_region_reads("Transform", "P000")
    whole, _ = dataset.read_data("Transform", "P000")
    region, _ = dataset.read_data_slice("Transform", "P000", (slice(0, 3), slice(1, 3), slice(2, 5), slice(0, 4)))

    np.testing.assert_array_equal(np.asarray(region), np.asarray(whole)[:, 1:3, 2:5, 0:4])


def test_a_transform_dataset_resolves_as_a_run_input(tmp_path: Path) -> None:
    """What a run writes, a run can read back.

    ``itktransform`` is a backend token, not a suffix: an entry is ``<group>.h5``, and no path is
    ever named ``.itktransform``. Validating a spec against the extensions alone rejected the very
    format the write side had just produced.
    """
    from konfai.data.data_manager import DataPrediction, Group, GroupTransform

    root = tmp_path / "out"
    Dataset(root, "itktransform").write("Transform", "P000", _field(4), _attributes())

    prediction = DataPrediction(
        augmentations=None,
        dataset_filenames=[f"{root}:a:itktransform"],
        groups_src={
            "Transform": Group(groups_dest={"Transform": GroupTransform(transforms=None, patch_transforms=None)})
        },
    )

    assert prediction._resolve_dataset_sources() == {"Transform": [(str(root), True)]}


def test_without_h5py_the_backend_names_the_extra_to_install(tmp_path: Path, monkeypatch) -> None:
    """The parameters are touched region by region through h5py, so it is a requirement, not a
    preference: a peak memory that turns on whether an optional import succeeded is one nobody can
    size. The ``h5`` backend has always demanded it: this says so out loud."""
    monkeypatch.setattr("konfai.utils.dataset.h5.h5py", None)
    monkeypatch.setitem(sys.modules, "h5py", None)

    with pytest.raises(DatasetManagerError, match="h5py"):
        Dataset(tmp_path / "out", "itktransform").write("Transform", "P000", _field(), _attributes())


@pytest.mark.parametrize("form", ["h5", "itktransform"])
def test_h5py_installed_after_konfai_was_imported_is_used(form: str, tmp_path: Path, monkeypatch) -> None:
    """An app's requirements are installed in the process that then writes its output."""
    for module in ("h5", "itk_transform_file"):
        monkeypatch.setattr(f"konfai.utils.dataset.{module}.h5py", None)

    dataset = Dataset(tmp_path / "out", form)
    dataset.write("Transform", "P000", _field(), _attributes())
    np.testing.assert_array_equal(dataset.read_data("Transform", "P000")[0], _field())


def test_without_simpleitk_a_non_field_transform_names_the_extra_to_install(tmp_path: Path, monkeypatch) -> None:
    """A displacement field reads through h5py; any other stored transform needs ITK's reader."""
    euler = sitk.Euler3DTransform()
    euler.SetParameters((0.1, 0.2, 0.3, 4.0, 5.0, 6.0))
    (tmp_path / "out" / "P000").mkdir(parents=True)
    sitk.WriteTransform(euler, str(tmp_path / "out" / "P000" / "Transform.tfm"))
    monkeypatch.setattr("konfai.utils.dataset.itk_transform_file.sitk", None)

    with pytest.raises(DatasetManagerError, match=r"konfai\[itk\]"):
        Dataset(tmp_path / "out", "itktransform").read_data("Transform", "P000")


def test_a_region_read_opens_the_file_once_for_the_process(tmp_path: Path, monkeypatch) -> None:
    """The header and the region come off one pooled handle: past the first region, no open at all."""

    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", _field(6), _attributes())
    opens = {"count": 0}
    real = h5_module._open_h5

    def counting(*args, **kwargs):
        opens["count"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr("konfai.utils.dataset.h5._open_h5", counting)
    for start in range(3):
        region = (slice(0, 3), slice(start, start + 2), slice(1, 4), slice(2, 6))
        got, _ = dataset.read_data_slice("Transform", "P000", region)
        np.testing.assert_array_equal(got, _field(6)[region])
    dataset.get_infos("Transform", "P000")

    assert opens["count"] == 1


@pytest.mark.parametrize(
    "region",
    [
        (slice(0, 3), slice(6, 1, -2), slice(0, 9), slice(0, 11)),  # the leading axis reversed
        (slice(0, 3), slice(1, 7, 2), slice(8, None, -3), slice(10, 2, -1)),  # every axis stepped or reversed
        (slice(2, None, -1), slice(None), slice(None, None, -1), slice(None)),  # channels and rows reversed
        (slice(0, 3), slice(2, 2), slice(0, 9), slice(0, 11)),  # an empty span of planes
    ],
    ids=["reversed-planes", "stepped-every-axis", "reversed-channels-rows", "empty"],
)
def test_a_stepped_or_reversed_region_is_the_whole_field_sliced(tmp_path: Path, region: tuple[slice, ...]) -> None:
    """Whatever the slice does, the region is what slicing the whole field gives, read bounded."""
    field = (np.random.default_rng(9).normal(size=(3, 7, 9, 11)) * 8).astype(np.float32)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())

    whole, _ = dataset.read_data("Transform", "P000")
    got, _ = dataset.read_data_slice("Transform", "P000", region)

    np.testing.assert_array_equal(got, np.asarray(whole)[region])
    np.testing.assert_array_equal(got, field[region])


def test_a_field_carrying_more_than_float32_reads_the_same_whole_and_by_region(tmp_path: Path) -> None:
    """The file keeps ITK's double, the pipeline carries float32. A value that needs more than 24
    bits is rounded once, at the read, so the whole route and the region route hold the same one."""
    import h5py

    field = (np.random.default_rng(3).normal(size=(3, 4, 5, 6)) * 8).astype(np.float32)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())

    path = tmp_path / "out" / "P000" / "Transform.h5"
    with h5py.File(path, "r+") as file:
        parameters = file["TransformGroup/0/TransformParameters"]
        exact = np.asarray(parameters[()], dtype=np.float64)
        exact += np.float64(2.0) ** -30  # below one float32 ulp of these values: it cannot survive
        parameters[...] = exact
    assert not np.array_equal(exact, exact.astype(np.float32).astype(np.float64))

    whole, _ = dataset.read_data("Transform", "P000")
    region = (slice(0, 3), slice(1, 3), slice(2, 5), slice(0, 4))
    got, _ = dataset.read_data_slice("Transform", "P000", region)

    assert np.asarray(whole).dtype == got.dtype == np.float32
    np.testing.assert_array_equal(got, np.asarray(whole)[region])


def test_a_region_read_holds_its_planes_and_rows_and_not_the_rows_around_them(tmp_path: Path) -> None:
    """A 8^3 region of a 64^3 field reads 8 rows of 8 planes (98 KB of parameters), not the 8 whole
    planes those rows sit on (786 KB)."""
    import tracemalloc

    field = (np.random.default_rng(4).normal(size=(3, 64, 64, 64)) * 8).astype(np.float32)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())
    region = (slice(0, 3), slice(20, 28), slice(30, 38), slice(40, 48))
    dataset.read_data_slice("Transform", "P000", region)  # the pooled handle, opened outside the trace

    tracemalloc.start()
    got, _ = dataset.read_data_slice("Transform", "P000", region)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    np.testing.assert_array_equal(got, field[region])
    span_bytes = 8 * 8 * 64 * 3 * 8
    assert peak < 4 * span_bytes, f"{peak} bytes at peak for a span of {span_bytes}"


def test_a_whole_read_of_a_field_entry_is_what_itk_decodes_off_the_same_file(tmp_path: Path) -> None:
    """The parameters are the field: read as one span, they are the values ITK's transform reader
    hands over, under the same attribute record, at the dtype the pipeline carries."""
    from konfai.utils.dataset import DISPLACEMENT_FIELD_ATTRIBUTE, image_to_data

    field = (np.random.default_rng(11).normal(size=(3, 5, 7, 6)) * 8).astype(np.float32)
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, _attributes())

    data, attributes = dataset.read_data("Transform", "P000")
    transform = sitk.ReadTransform(str(tmp_path / "out" / "P000" / "Transform.h5"))
    want, want_attributes = image_to_data(sitk.DisplacementFieldTransform(transform).GetDisplacementField())
    want_attributes[DISPLACEMENT_FIELD_ATTRIBUTE] = "true"

    assert data.dtype == np.float32 and want.dtype == np.float64 and data.flags.c_contiguous
    assert data.tobytes() == want.astype(np.float32).tobytes()
    assert dict(attributes) == dict(want_attributes)


def _maps_2d() -> list[tuple[str, "sitk.Transform"]]:
    """The 2-D maps a registration writes: SimpleITK's own files, as elastix and impact-reg-konfai leave them."""
    image = sitk.Image([12, 9], sitk.sitkFloat32)
    image.SetSpacing((0.8, 1.2))
    image.SetOrigin((10.0, -5.0))
    image.SetDirection((np.cos(0.3), -np.sin(0.3), np.sin(0.3), np.cos(0.3)))
    euler = sitk.Euler2DTransform((14.0, -1.0), 0.2, (1.5, -0.5))
    affine = sitk.AffineTransform((1.1, 0.05, -0.03, 0.92), (2.0, -1.0), (14.0, -1.0))
    bspline = sitk.BSplineTransformInitializer(image, [3, 3], 3)
    bspline.SetParameters(list(np.random.RandomState(5).uniform(-2.0, 2.0, len(bspline.GetParameters()))))
    filt = sitk.TransformToDisplacementFieldFilter()
    filt.SetReferenceImage(image)
    field = sitk.DisplacementFieldTransform(sitk.Cast(filt.Execute(bspline), sitk.sitkVectorFloat64))
    return [("euler", euler), ("affine", affine), ("bspline", bspline), ("field", field)]


@pytest.mark.parametrize("suffix", [".h5", ".tfm"])
def test_a_2d_transform_file_reads_back_as_its_map(tmp_path: Path, suffix: str) -> None:
    """A 2-D registration's transform file (rigid, affine, BSpline, displacement field) reads back through the backend,
    with its own dimension: its header and its points, as SimpleITK reads them."""
    dataset = Dataset(tmp_path / "out", "itktransform")
    for label, transform in _maps_2d():
        if label == "field" and suffix == ".tfm":
            continue  # a field goes as HDF5
        case = tmp_path / "out" / label
        case.mkdir(parents=True)
        sitk.WriteTransform(transform, str(case / f"Reg{suffix}"))
        dataset.get_infos("Reg", label)
        back = dataset.read_transform("Reg", label)
        assert back.GetDimension() == 2, label
        for point in ((12.0, -3.0), (15.5, 2.0)):
            assert back.TransformPoint(point) == pytest.approx(transform.TransformPoint(point)), label


def test_a_2d_field_is_written_and_read_back(tmp_path: Path) -> None:
    """A 2-component 2-D displacement field is an entry too: written as the file SimpleITK writes, read back whole and
    by region."""
    field = np.random.RandomState(6).uniform(-1.5, 1.5, (2, 7, 9))
    attributes = geometry((4.0, -2.0), (0.9, 1.3), (np.cos(0.2), -np.sin(0.2), np.sin(0.2), np.cos(0.2)))
    dataset = Dataset(tmp_path / "out", "itktransform")
    dataset.write("Transform", "P000", field, attributes)

    shape, back_attributes = dataset.get_infos("Transform", "P000")
    assert shape == [2, 7, 9]
    np.testing.assert_allclose(back_attributes.get_np_array("Direction"), attributes.get_np_array("Direction"))
    oracle = sitk.ReadTransform(str(tmp_path / "out" / "P000" / "Transform.h5"))
    want = _oracle(field, attributes)
    for point in ((5.0, -1.0), (7.5, 3.0)):
        assert oracle.TransformPoint(point) == pytest.approx(want.TransformPoint(point))
    assert dataset.bounded_region_reads("Transform", "P000")
    whole, _ = dataset.read_data("Transform", "P000")
    np.testing.assert_allclose(np.asarray(whole), field, rtol=1e-6)  # read at float32, as a region read is
    region, _ = dataset.read_data_slice("Transform", "P000", (slice(0, 2), slice(2, 5), slice(1, 8)))
    np.testing.assert_array_equal(np.asarray(region), np.asarray(whole)[:, 2:5, 1:8])


def test_a_displacement_field_in_a_text_file_is_not_read_by_region(tmp_path: Path) -> None:
    """A `.tfm` field is decoded whole by ITK, so a region read costs the whole field."""
    field = sitk.Cast(sitk.GetImageFromArray(np.zeros((4, 5, 6, 3)), isVector=True), sitk.sitkVectorFloat64)
    case = tmp_path / "out" / "P000"
    case.mkdir(parents=True)
    sitk.WriteTransform(sitk.DisplacementFieldTransform(field), str(case / "Reg.tfm"))

    dataset = Dataset(tmp_path / "out", "itktransform")
    assert dataset.get_infos("Reg", "P000")[0] == [3, 4, 5, 6]
    assert not dataset.bounded_region_reads("Reg", "P000")
