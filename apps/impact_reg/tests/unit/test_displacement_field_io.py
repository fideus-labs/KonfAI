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

"""The orchestrator's displacement-field I/O, for a field written either as an ITK image or as an
NGFF RFC-5 OME-Zarr store.

A preset may emit its DVF in either form, and every step that follows (locating it, copying it
beside the results, averaging an ensemble, exporting ``Transform.h5``) used to assume ``DVF.mha``.
"""

from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")
pytest.importorskip("zarr")
ngff_zarr = pytest.importorskip("ngff_zarr")

from impact_reg_konfai.impact_reg import (  # noqa: E402
    ImpactRegKonfAIApp,
    _copy_output,
    _find_outputs,
)
from konfai.data.transform.ensemble import member_count  # noqa: E402
from konfai.utils.dataset import DISPLACEMENT_FIELD_ATTRIBUTE, Dataset  # noqa: E402
from konfai.utils.errors import TransformError  # noqa: E402
from konfai.utils.ITK import read_displacement_field  # noqa: E402
from konfai.utils.ome_zarr import is_displacement_field, write_ome_zarr  # noqa: E402
from konfai_apps.ensemble import combine, stack_file  # noqa: E402


def _write_displacement_field(field: "sitk.Image", dest: Path) -> None:
    """Fixture-builder: a field in either form, as a preset app would have produced it."""
    if "".join(dest.suffixes).endswith(".ome.zarr"):
        from konfai.utils.dataset import image_to_data

        data, attributes = image_to_data(field)
        write_ome_zarr(
            dest,
            data,
            spacing=field.GetSpacing(),
            origin=field.GetOrigin(),
            attributes=dict(attributes),
            displacement_field=True,
        )
    else:
        sitk.WriteImage(field, str(dest))


SPACING = (1.5, 1.5, 2.0)
ORIGIN = (7.0, -3.0, 10.0)
# A 90 deg in-plane rotation: non-identity, so a Direction dropped on the store round-trip changes
# where the field is sampled and the mapped-point assertion below catches it.
DIRECTION = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _field(seed: int = 0) -> "sitk.Image":
    values = np.random.default_rng(seed).normal(size=(4, 5, 6, 3)) * 8
    field = sitk.GetImageFromArray(values, isVector=True)
    field.SetSpacing(SPACING)
    field.SetOrigin(ORIGIN)
    field.SetDirection(DIRECTION)
    return sitk.Cast(field, sitk.sitkVectorFloat64)


def _write_store(dest: Path, field: "sitk.Image") -> Path:
    _write_displacement_field(field, dest)
    return dest


@pytest.mark.parametrize("suffix", [".mha", ".ome.zarr"])
def test_find_outputs_locates_either_form(tmp_path: Path, suffix: str) -> None:
    """Discovery is by name, not by filename: a store is a directory whose stem is 'DVF.ome'."""
    produced = tmp_path / "P000"
    produced.mkdir()
    _write_displacement_field(_field(), produced / f"DVF{suffix}")

    assert _find_outputs(tmp_path, "DVF")["P000"].name == f"DVF{suffix}"


def test_find_outputs_keeps_the_header_of_a_two_file_output(tmp_path: Path) -> None:
    """A MetaImage written as a header and its pixel file is one output: the header, which names the other."""
    produced = tmp_path / "P000"
    produced.mkdir()
    for name in ("DVF.mhd", "DVF.raw"):
        (produced / name).write_bytes(b"")

    assert _find_outputs(tmp_path, "DVF")["P000"].name == "DVF.mhd"


def test_find_outputs_keys_every_case_the_run_produced(tmp_path: Path) -> None:
    """One run yields one entry per case, so none is silently dropped."""
    for case in ("P000", "P001", "P002"):
        (tmp_path / case).mkdir()
        _write_displacement_field(_field(), tmp_path / case / "DVF.mha")

    assert sorted(_find_outputs(tmp_path, "DVF")) == ["P000", "P001", "P002"]


def test_find_outputs_reports_the_name_it_looked_for(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="DVF"):
        _find_outputs(tmp_path, "DVF")


@pytest.mark.parametrize("suffix", [".mha", ".ome.zarr"])
def test_copy_output_keeps_the_produced_form(tmp_path: Path, suffix: str) -> None:
    """A store is copied as a store, an image as an image: the destination keeps the suffix rather
    than renaming everything to a form only one of them has."""
    source = tmp_path / "src"
    source.mkdir()
    _write_displacement_field(_field(), source / f"DVF{suffix}")
    destination = tmp_path / "out"
    destination.mkdir()

    copied = _copy_output(source / f"DVF{suffix}", destination, "DVF")

    assert copied.name == f"DVF{suffix}"
    assert copied.is_dir() == (suffix == ".ome.zarr")


@pytest.mark.parametrize("suffix", [".mha", ".ome.zarr"])
def test_copy_output_moves_what_the_workspace_will_not_keep(tmp_path: Path, suffix: str) -> None:
    """A preset's transform is moved out of the workspace, which is deleted next, instead of copied:
    on a full-resolution grid the copy was tens of gigabytes written a second time."""
    source, destination = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    destination.mkdir()
    _write_displacement_field(_field(), source / f"DVF{suffix}")

    moved = _copy_output(source / f"DVF{suffix}", destination, "DVF", move=True)

    assert moved.name == f"DVF{suffix}"
    assert not (source / f"DVF{suffix}").exists()
    assert read_displacement_field(moved).GetSize() == _field().GetSize()


def test_copy_output_replaces_an_existing_store(tmp_path: Path) -> None:
    """Re-running a case overwrites its outputs; a directory cannot be overwritten by copytree."""
    source, destination = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    destination.mkdir()
    _write_displacement_field(_field(), source / "DVF.ome.zarr")

    _copy_output(source / "DVF.ome.zarr", destination, "DVF")
    again = _copy_output(source / "DVF.ome.zarr", destination, "DVF")

    assert again.is_dir()
    assert is_displacement_field(again)


def test_replacing_a_store_is_not_served_from_the_reader_cache(tmp_path: Path) -> None:
    """The second of two registrations writing to one output directory must read its own field.

    The reader memoises NGFF metadata per store path, so a store copied over one already read is a
    hit: the new voxels arrive carrying the replaced store's geometry. Nothing raises when the two
    have the same shape: the field is simply sampled in the wrong place. Written without a konfai
    sidecar (what a third-party RFC-5 producer emits), since the sidecar is read outside the memo
    and would mask exactly the staleness under test.
    """
    source, destination = tmp_path / "src", tmp_path / "out"
    (source / "first").mkdir(parents=True)
    (source / "second").mkdir(parents=True)
    destination.mkdir()
    shape = (3, 4, 5, 6)
    write_ome_zarr(
        source / "first" / "DVF.ome.zarr",
        np.ones(shape, dtype=np.float32),
        spacing=SPACING,
        origin=ORIGIN,
        displacement_field=True,
    )
    write_ome_zarr(
        source / "second" / "DVF.ome.zarr",
        np.full(shape, 9.0, dtype=np.float32),
        spacing=(0.5, 0.5, 0.5),
        origin=(100.0, 200.0, 300.0),
        displacement_field=True,
    )

    read_displacement_field(_copy_output(source / "first" / "DVF.ome.zarr", destination, "DVF"))
    second = read_displacement_field(_copy_output(source / "second" / "DVF.ome.zarr", destination, "DVF"))

    assert second.GetSpacing() == pytest.approx((0.5, 0.5, 0.5))
    assert second.GetOrigin() == pytest.approx((100.0, 200.0, 300.0))
    assert sitk.GetArrayFromImage(second).flat[0] == pytest.approx(9.0)


def test_an_ordinary_image_store_is_refused_as_a_field(tmp_path: Path) -> None:
    """The declaration the store carries is the point: a three-component volume is a normal image,
    and reading one as a field yields a transform that registers to nowhere without ever failing."""
    image = tmp_path / "Image.ome.zarr"
    write_ome_zarr(image, np.ones((3, 4, 5, 6), dtype=np.float32), spacing=SPACING, origin=ORIGIN)

    assert not is_displacement_field(image)
    with pytest.raises(TransformError, match="not a displacement field"):
        read_displacement_field(image)


def test_a_failed_copy_keeps_the_previous_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The replacement is staged and published: a copy that fails leaves the previous result, in every form. A
    successful one leaves one output per stem, the neighbouring stems untouched."""
    (tmp_path / "Moved.mha").write_bytes(b"previous")
    (tmp_path / "Moved.ome.zarr").mkdir()
    (tmp_path / "MovedMask.mha").touch()  # shares a prefix, not the stem
    source = tmp_path / "src"
    source.mkdir()
    (source / "Moved.mha").write_bytes(b"new")
    monkeypatch.setattr(
        "impact_reg_konfai.impact_reg.shutil.copy2", lambda *args: (_ for _ in ()).throw(OSError("disk full"))
    )

    with pytest.raises(OSError, match="disk full"):
        _copy_output(source / "Moved.mha", tmp_path, "Moved")
    assert (tmp_path / "Moved.mha").read_bytes() == b"previous" and (tmp_path / "Moved.ome.zarr").is_dir()

    monkeypatch.undo()
    _copy_output(source / "Moved.mha", tmp_path, "Moved")
    assert (tmp_path / "Moved.mha").read_bytes() == b"new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Moved.mha", "MovedMask.mha", "src"]


def test_rerunning_in_the_other_form_leaves_one_output(tmp_path: Path) -> None:
    """Discovery is by stem, so a run that emits the other form must not leave the previous one
    beside it: discovery is by stem, and ``DVF.mha`` sorts before its store."""
    source, destination = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    destination.mkdir()
    _write_displacement_field(_field(), source / "DVF.mha")
    _write_displacement_field(_field(), source / "DVF.ome.zarr")

    _copy_output(source / "DVF.mha", destination, "DVF")
    _copy_output(source / "DVF.ome.zarr", destination, "DVF")

    assert [p.name for p in destination.iterdir()] == ["DVF.ome.zarr"]
    assert _find_outputs(destination, "DVF")[destination.name].name == "DVF.ome.zarr"


def test_ensemble_field_written_by_the_orchestrator_is_a_declared_field(tmp_path: Path) -> None:
    """The averaged DVF, combined as register does in the members' form, must stay a DECLARED field:
    ``read_displacement_field`` refuses an undeclared 3-channel store, so dropping the declaration would break
    ``evaluate`` right after a successful register. The values are the voxel-wise mean, on the members' geometry. Its
    stack, a store too, holds the members as plain channels (no RFC-5 axis types two fields as one) and their count."""
    members = []
    for index in (1, 2):
        (tmp_path / f"m{index}").mkdir()
        members.append(_write_store(tmp_path / f"m{index}" / "DVF.ome.zarr", _field(index)))
    output = tmp_path / "out"
    stack = output / "P000" / stack_file(".ome.zarr")

    combine(members, "Mean", output / "P000" / "DVF.ome.zarr", "omezarr", stack)

    assert stack.name == "InferenceStack.ome.zarr" and not is_displacement_field(stack)
    assert member_count(*Dataset(str(output), "omezarr").get_infos("InferenceStack", "P000")) == 2
    out = output / "P000" / "DVF.ome.zarr"
    assert is_displacement_field(out)
    averaged = sitk.GetArrayFromImage(read_displacement_field(out))
    expected = (sitk.GetArrayFromImage(_field(1)) + sitk.GetArrayFromImage(_field(2))) / 2
    np.testing.assert_allclose(averaged, expected, rtol=1e-5, atol=1e-5)


def test_a_moved_file_stands_beside_a_field_in_a_store(tmp_path: Path) -> None:
    """A root has one backend, read off what it holds: written beside the store, the moved file came out as a store,
    and was then dropped as another form of itself."""
    output, work = tmp_path / "out", tmp_path / "work"
    (output / "P000").mkdir(parents=True)
    work.mkdir()
    _write_store(output / "P000" / "Transform.ome.zarr", _field())
    moving = sitk.GetImageFromArray(np.arange(120.0, dtype=np.float32).reshape(4, 5, 6))
    moving.CopyInformation(_field())
    sitk.WriteImage(moving, str(tmp_path / "moving.mha"))

    moving_path = {"P000": tmp_path / "moving.mha"}  # the fixed image is lent to an affine alone: a field has a grid
    ImpactRegKonfAIApp()._derive_moved(moving_path, moving_path, set(), "Transform", output, work, [], 1, True, 0.0)

    assert sorted(path.name for path in (output / "P000").iterdir()) == ["Moved.mha", "Transform.ome.zarr"]
    assert sitk.ReadImage(str(output / "P000" / "Moved.mha")).GetSize() == (6, 5, 4)


def test_an_analyze_pair_is_replaced_by_the_next_run_or_kept_if_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(value: float) -> None:
        source = tmp_path / str(value) / "Moved.hdr"
        source.parent.mkdir()
        sitk.WriteImage(sitk.GetImageFromArray(np.full((2, 3, 4), value, dtype=np.float32)), str(source))
        _copy_output(source, tmp_path / "out", "Moved", move=True)

    def standing() -> tuple[list[str], float]:
        image = sitk.ReadImage(str(tmp_path / "out" / "Moved.hdr"))
        return sorted(path.name for path in (tmp_path / "out").iterdir()), sitk.GetArrayFromImage(image).max()

    run(1.0)
    with monkeypatch.context() as patch:
        patch.setattr(
            "impact_reg_konfai.impact_reg.transfer_entry", lambda *args: (_ for _ in ()).throw(OSError("full"))
        )
        with pytest.raises(OSError, match="full"):
            run(2.0)
    assert standing() == (["Moved.hdr", "Moved.img"], 1.0)

    run(3.0)
    assert standing() == (["Moved.hdr", "Moved.img"], 3.0)


def test_a_mean_in_a_file_stands_beside_a_store_of_an_earlier_run(tmp_path: Path) -> None:
    output, work = tmp_path / "out", tmp_path / "work"
    (output / "P000").mkdir(parents=True)
    work.mkdir()
    _write_store(output / "P000" / "Moved.ome.zarr", _field())
    members = []
    for index in (1, 2):
        (tmp_path / f"m{index}").mkdir()
        members.append(tmp_path / f"m{index}" / "DVF.mha")
        _write_displacement_field(_field(index), members[-1])

    from konfai_apps.ensemble import combine

    combine(members, "Mean", output / "P000" / "DVF.mha", "mha")

    assert sorted(path.name for path in (output / "P000").iterdir()) == ["DVF.mha", "Moved.ome.zarr"]


def test_the_uncertainty_of_declared_fields_is_an_image(tmp_path: Path) -> None:
    """The members' header marks them fields, and so their stack's. The spread map has one channel, in mm: declared a
    field, a reader would take it for a transformation."""
    from konfai.utils.dataset import Dataset
    from konfai_apps.ensemble import combine

    members = []
    for index in (1, 2):
        (tmp_path / f"m{index}" / "P000").mkdir(parents=True)
        members.append(_write_store(tmp_path / f"m{index}" / "P000" / "DVF.ome.zarr", _field(index)))
    stack = tmp_path / "ensemble" / "P000" / "InferenceStack.mha"
    combine(members, "Mean", tmp_path / "ensemble" / "P000" / "DVF.ome.zarr", "omezarr", stack)
    output, work = tmp_path / "out", tmp_path / "work"

    ImpactRegKonfAIApp().uncertainty(stacks=[stack], output=output, cpu=1, quiet=True, tmp_dir=work)

    written = next((output / "P000" / "Uncertainty" / "Map").rglob("Uncertainty.mha"))
    spread, header = Dataset(str(written.parent.parent), "mha").read_data("Uncertainty", written.parent.name)
    assert DISPLACEMENT_FIELD_ATTRIBUTE not in header
    fields = np.stack([sitk.GetArrayFromImage(_field(index)) for index in (1, 2)])
    np.testing.assert_allclose(spread[0], np.linalg.norm(fields.std(axis=0, ddof=1), axis=-1), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("suffix", [".mha", ".ome.zarr"])
def test_transform_reads_back_identically_from_either_form(tmp_path: Path, suffix: str) -> None:
    """What Transform.h5 is built from: the same transform whichever form the field was written in.

    Checked on a mapped point, not only on the array: a field read with its component axis mishandled
    keeps a plausible shape, and only applying it exposes that.
    """
    original = _field()
    _write_displacement_field(original, tmp_path / f"DVF{suffix}")

    restored = sitk.DisplacementFieldTransform(read_displacement_field(tmp_path / f"DVF{suffix}"))

    assert isinstance(restored, sitk.DisplacementFieldTransform)
    reference = sitk.DisplacementFieldTransform(sitk.Image(original))
    for point in ((9.0, -1.0, 12.0), (7.5, -2.5, 11.0)):
        assert restored.TransformPoint(point) == pytest.approx(reference.TransformPoint(point))
