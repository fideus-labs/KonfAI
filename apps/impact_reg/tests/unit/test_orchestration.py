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

"""Unit tests for the IMPACT-Reg orchestration logic (``impact_reg_konfai.impact_reg``), with the KonfAI
runtime stubbed out: preset resolution, output discovery, the mask sentinel, displacement averaging, and
the ``register`` single-preset (reuse) vs multi-preset (ensemble-and-warp) branches."""

import itertools
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from impact_reg_konfai import impact_reg as reg
from konfai import RemoteServer
from konfai.utils.errors import KonfAIError
from konfai.utils.ITK import field_reach, read_displacement_field
from konfai_apps.ensemble import combine
from konfai_apps.errors import AppRepositoryError


def _app_json(name: str, display_name: str = "") -> None:
    """The ``app.json`` of the preset ``name``: what resolving its app reads."""
    manifest = {"display_name": display_name or name, "short_description": "", "description": "", "tta": 0}
    path = Path(reg.IMPACT_REG_KONFAI_REPO) / name / "app.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({**manifest, "mc_dropout": 0, "task": "registration"}), encoding="utf-8")


@pytest.fixture(autouse=True)
def _local_presets(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """A local preset repository holding the names these tests register with: register checks the names it is
    given before it runs anything, and nothing here may reach Hugging Face."""
    monkeypatch.setattr(reg, "IMPACT_REG_KONFAI_REPO", str(tmp_path_factory.mktemp("presets")))
    for name in ("FireANTs", "A", "B", "P"):
        _app_json(name)


# --------------------------------------------------------------------------- preset id / discovery


def test_find_outputs_raises_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Moved"):
        reg._find_outputs(tmp_path, "Moved")


# --------------------------------------------------------------------------- mask sentinel


def _mask_groups(tmp_path: Path, monkeypatch, fixed: Path, fixed_masks, moving_masks, write_preset_output):
    """The ``-i`` groups ``_infer_preset`` hands konfai-apps."""
    captured: list[list[str]] = []

    def fake_run(command, **kwargs):
        captured.append(list(command))
        write_preset_output(Path(command[command.index("-o") + 1]) / "reg" / "DVF" / "P000")

    monkeypatch.setattr(reg.subprocess, "run", fake_run)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    moving = [tmp_path / "moving.mha"]
    reg.ImpactRegKonfAIApp()._infer_preset("P", [fixed], moving, fixed_masks, moving_masks, work, [], None, True)
    command, groups = captured[0], []
    for index, token in enumerate(command):
        if token == "-i":
            groups.append(list(itertools.takewhile(lambda item: not item.startswith("-"), command[index + 1 :])))
    return groups


def test_a_lone_fixed_mask_leaves_the_moving_mask_to_konfai_apps(tmp_path, monkeypatch, write_preset_output) -> None:
    """konfai-apps fills a trailing group left out with ones on the fixed grid, which patches like the fixed: the
    2 x 2 x 2 sentinel passed in its place made every patched or tiled run refuse the case."""
    fixed = tmp_path / "fixed.mha"
    groups = _mask_groups(tmp_path, monkeypatch, fixed, [tmp_path / "fm.mha"], [], write_preset_output)
    assert groups == [[str(fixed)], [str(tmp_path / "moving.mha")], [str(tmp_path / "fm.mha")]]


@pytest.mark.parametrize("form", [".mha", ".nii.gz", ".ome.zarr"])
def test_a_lone_moving_mask_gets_an_all_ones_fixed_mask_on_the_fixed_grid(
    tmp_path, monkeypatch, write_preset_output, form
) -> None:
    """The fixed-mask slot precedes the moving mask's, so it is filled: with ones on the fixed grid, in the fixed
    image's form (konfai-apps lists a staged dataset under the format of its first group)."""
    ome_zarr = pytest.importorskip("konfai.utils.ome_zarr")
    fixed = tmp_path / f"fixed{form}"
    if form == ".ome.zarr":
        ome_zarr.write_ome_zarr(fixed, np.zeros((1, 5, 6, 7), np.float32), spacing=(0.5, 1.0, 2.0), origin=(1, 2, 3))
    else:
        image = sitk.GetImageFromArray(np.zeros((5, 6, 7), dtype=np.float32))
        image.SetSpacing((0.5, 1.0, 2.0))
        image.SetOrigin((1.0, 2.0, 3.0))
        sitk.WriteImage(image, str(fixed))
    groups = _mask_groups(tmp_path, monkeypatch, fixed, [], [tmp_path / "mm.mha"], write_preset_output)

    assert len(groups) == 4 and groups[3] == [str(tmp_path / "mm.mha")]
    (mask,) = (Path(path) for path in groups[2])
    assert mask.name == f"FixedMask{form}"
    from konfai.utils.dataset import Dataset

    ones, attributes = Dataset(str(mask.parent.parent), "omezarr" if form == ".ome.zarr" else form[1:]).read_data(
        "FixedMask", mask.parent.name
    )
    assert np.asarray(ones).shape == (1, 5, 6, 7) and (np.asarray(ones) == 1).all()
    np.testing.assert_allclose(attributes.get_np_array("Spacing"), (0.5, 1.0, 2.0))
    np.testing.assert_allclose(attributes.get_np_array("Origin"), (1.0, 2.0, 3.0))


# --------------------------------------------------------------------------- displacement averaging


def _write_dvf(path: Path, vector, reference: sitk.Image) -> Path:
    field = np.zeros((*reference.GetSize()[::-1], 3), dtype=np.float32)
    field[...] = vector
    dvf = sitk.GetImageFromArray(field, isVector=True)
    dvf.CopyInformation(reference)
    sitk.WriteImage(dvf, str(path))
    return path


def test_ensemble_mean_is_the_voxelwise_mean_with_reference_geometry(tmp_path: Path) -> None:
    """konfai-apps' combine, as register calls it: the averaged DVF lands at <output>/<case>/DVF, on the members'
    shared grid."""
    reference = sitk.GetImageFromArray(np.zeros((6, 6, 6), dtype=np.float32))
    reference.SetSpacing((1.5, 1.5, 1.5))
    reference.SetOrigin((3.0, -2.0, 1.0))
    for member in ("a", "b"):  # as a run leaves them: <run>/<case>/<group>
        (tmp_path / member / "P000").mkdir(parents=True)
    paths = [
        _write_dvf(tmp_path / "a" / "P000" / "DVF.mha", (1.0, 0.0, 0.0), reference),
        _write_dvf(tmp_path / "b" / "P000" / "DVF.mha", (3.0, 2.0, -4.0), reference),
    ]
    output = tmp_path / "out"

    combine(paths, "Mean", output / "P000" / "DVF.mha", "mha")

    avg = sitk.ReadImage(str(output / "P000" / "DVF.mha"))
    field = sitk.GetArrayFromImage(avg)
    np.testing.assert_allclose(field[0, 0, 0], (2.0, 1.0, -2.0), atol=1e-6)
    assert avg.GetSpacing() == pytest.approx((1.5, 1.5, 1.5))
    assert avg.GetOrigin() == pytest.approx((3.0, -2.0, 1.0))


# --------------------------------------------------------------------------- register orchestration


def _stub_infer(app: reg.ImpactRegKonfAIApp, moving_image: Path, dvf_by_preset: dict[str, tuple]):
    """Replace ``_infer_preset`` so it writes a constant DVF.mha per preset on the moving grid,
    reported under group ``DVF`` as the real one reports the group it discovered."""
    reference = sitk.ReadImage(str(moving_image))

    def fake(preset, fixed, moving, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "DVF.mha", dvf_by_preset[preset], reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app._infer_preset = fake  # type: ignore[method-assign]


def test_a_tta_run_hands_its_copies_to_the_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under --uncertainty a preset run with TTA is asked for its copies' stack (-uncertainty), and every copy is a
    member: one preset's stack holds its two copies, an ensemble's its copies and the other preset's field."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    reference = sitk.ReadImage(str(moving))
    manifest = reg._manifest
    monkeypatch.setattr(reg, "_manifest", lambda preset: {**manifest(preset), "tta": 1})
    asked = {}

    def fake(preset, fixed, moving, fixed_masks, moving_masks, work, *args, **kwargs):
        asked[preset] = kwargs.get("uncertainty")
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        if preset == "A":  # two TTA copies, (0, 0, 0) and (2, 0, 0), and their mean
            _write_dvf(out / "DVF.mha", (1.0, 0.0, 0.0), reference)
            copies = np.zeros((*reference.GetSize()[::-1], 6), dtype=np.float32)
            copies[..., 3] = 2.0
            stack = sitk.GetImageFromArray(copies, isVector=True)
            stack.CopyInformation(reference)
            stack.SetMetaData("konfai_members", "2")
            stack.SetMetaData("konfai_displacement_field", "true")
            sitk.WriteImage(stack, str(out / "InferenceStack.mha"))
        else:
            _write_dvf(out / "DVF.mha", (4.0, 0.0, 0.0), reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = fake  # type: ignore[method-assign]
    for presets, members, mean in ((["A"], 2, 1.0), (["A", "B"], 3, 2.0)):
        out = tmp_path / f"Output{len(presets)}"
        app.register(presets, [fixed], [moving], output=out, quiet=True, tta=1, uncertainty=True, fields_only=True)
        assert asked["A"] is True
        stack = sitk.ReadImage(str(out / "P000" / "InferenceStack.mha"))
        assert stack.GetMetaData("konfai_members") == str(members)
        field = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "P000" / "DVF.mha")))
        np.testing.assert_allclose(field[0, 0, 0], (mean, 0.0, 0.0), atol=1e-6)


def test_register_single_preset_reuses_the_field_and_derives_the_moved(tmp_path: Path) -> None:
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"FireANTs": (2.0, 0.0, 0.0)})
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)

    case = out / "P000"
    assert (case / "Moved.mha").is_file() and (case / "DVF.mha").is_file()
    # nothing else is derived: the transform exists only in the form the preset wrote it
    assert not (case / "Transform.h5").exists()
    # single preset: the DVF is the model's own field, reused verbatim (no re-averaging)
    field = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "DVF.mha")))
    np.testing.assert_allclose(field[0, 0, 0], (2.0, 0.0, 0.0), atol=1e-6)


def test_output_format_sets_the_moved_image_s_form_and_leaves_the_engine_its_own(tmp_path: Path) -> None:
    """The moved image is derived here, so --output-format [Moved=]FORMAT is this orchestrator's to honour: the engine
    never sees Moved= (it has no such output) and keeps the specs naming its own outputs."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"FireANTs": (2.0, 0.0, 0.0)})
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out, output_format=["DVF=nii.gz", "Moved=nii.gz"])

    assert (out / "P000" / "Moved.nii.gz").is_file() and not (out / "P000" / "Moved.mha").exists()
    assert app._run_args == ["--output-format", "DVF=nii.gz"]
    with pytest.raises(KonfAIError, match="not a format register writes"):
        app.register(["FireANTs"], [fixed], [moving], output=tmp_path / "Other", output_format=["Moved=bogus"])
    app._infer_preset = lambda *_, **__: pytest.fail("registered first")  # type: ignore[method-assign]
    for spec in ("h5", "DVF=h5", "Moved=h5", "memory"):  # one store of every case: no file of the case's own
        with pytest.raises(KonfAIError, match="not a format register writes"):
            app.register(["FireANTs"], [fixed], [moving], output=tmp_path / "Other", output_format=[spec])


def test_a_set_of_an_outputs_file_takes_the_formats_output_format_takes(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--set …dataset_filename=NAME:h5`` is ``--output-format h5`` spelled otherwise: refused before the run too."""
    output = {"dataset_filename": "T:itktransform"}
    heads = ("Head:T", "Head:U")
    monkeypatch.setattr(
        reg,
        "_preset_config",
        lambda _: {"Predictor": {"outputs_dataset": {head: {"OutputDataset": {**output}} for head in heads}}},
    )
    name = "Predictor.outputs_dataset.Head:T.OutputDataset.dataset_filename"
    for kept in ("T", "T:mha", " 'T:nii.gz' ", "T:omezarr@1", "T:mha.gz", "T:itktransform", r"'C:\results\T'"):
        assert reg._preset_overrides(["A"], [f"{name}={kept}"]) == {"A": [f"{name}={kept}"]}
    second = name.replace("Head:T", "Head:U")
    for one_store in (f"{name}=T:h5", f"{second}=T:h5", f"{name.rpartition('.')[0]}={{dataset_filename: 'T:h5'}}"):
        with pytest.raises(KonfAIError, match="'h5' is not a format register writes"):
            reg._preset_overrides(["A"], [one_store])


def test_register_multi_preset_averages_and_warps_once(tmp_path: Path) -> None:
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"A": (1.0, 0.0, 0.0), "B": (3.0, 0.0, 0.0)})
    out = tmp_path / "Output"
    app.register(["A", "B"], [fixed], [moving], output=out, uncertainty=True)

    case = out / "P000"
    # ensemble DVF is the mean of the two constant fields
    field = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "DVF.mha")))
    np.testing.assert_allclose(field[0, 0, 0], (2.0, 0.0, 0.0), atol=1e-6)
    # with uncertainty the members stand in the ensemble's stack, two of three components, for a later uncertainty pass
    from konfai.data.transform.ensemble import MEMBERS_ATTRIBUTE
    from konfai.utils.dataset import Dataset

    stack, header = Dataset(str(out), "mha").read_data("InferenceStack", "P000")
    assert stack.shape[0] == 6 and int(float(header[MEMBERS_ATTRIBUTE])) == 2
    np.testing.assert_allclose(stack[[0, 3], 0, 0, 0], (1.0, 3.0), atol=1e-6)
    assert (case / "Moved.mha").is_file() and not (case / "Ensemble").exists()


def test_register_derives_moved_when_the_preset_emits_only_a_field(tmp_path: Path) -> None:
    """A preset is complete with a displacement field alone: the moved image is derived here.

    The field IS the registration; the moved image is that field applied to the moving. Requiring both
    made every preset carry a second output whose content the orchestrator can produce itself: and
    for the tiled presets, blend across every patch seam only to have it thrown away.
    """
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    reference = sitk.ReadImage(str(moving))
    app = reg.ImpactRegKonfAIApp()

    def field_only(preset, fixed, moving, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "DVF.mha", (2.0, 0.0, 0.0), reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app._infer_preset = field_only  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)

    case = out / "P000"
    assert (case / "Moved.mha").is_file(), "the orchestrator did not derive the moved image"
    # moved(p) = moving(p + d), and d is +2 along x on a unit grid: moving is z*64 + y*8 + x.
    moved = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "Moved.mha")))
    np.testing.assert_allclose(moved[0, 0, 0], 2.0, atol=1e-6)
    np.testing.assert_allclose(moved[1, 1, 0], 74.0, atol=1e-6)


def test_register_fields_only_writes_nothing_derived(tmp_path: Path) -> None:
    """A caller that composes the field itself pays for the field, and nothing else.

    The moved image is derived FROM the field: a full-size resample of the same voxels. The tiled
    refinement reads the field, composes it with its global pass and derives its own moved, so
    producing one for it is pure waste.
    """
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"FireANTs": (2.0, 0.0, 0.0)})
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out, fields_only=True)

    case = out / "P000"
    assert (case / "DVF.mha").is_file()
    assert not (case / "Moved.mha").exists()
    assert not (case / "Transform.h5").exists()


def test_register_reads_a_store_moving_against_an_itk_field(tmp_path: Path) -> None:
    """One store entry beside an ``.mha`` flips a mixed root's backend: the staging keeps one root
    per group, so a caller's OME-Zarr moving registers against the ``.mha`` field every published
    preset declares."""
    ome_zarr = pytest.importorskip("konfai.utils.ome_zarr")
    volume = np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)
    moving = tmp_path / "moving.ome.zarr"
    ome_zarr.write_ome_zarr(moving, volume[None], spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    reference = sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32))  # the moving's grid
    app = reg.ImpactRegKonfAIApp()

    def field_only(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "DVF.mha", (2.0, 0.0, 0.0), reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app._infer_preset = field_only  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)

    # The moved image takes the MOVING's form (a store in, a store out), while the field the
    # preset wrote keeps its own. moved(p) = moving(p + d), d = +2 along x on a unit grid:
    # moving is z*64 + y*8 + x.
    store = out / "P000" / "Moved.ome.zarr"
    assert store.is_dir(), "the moved image was not written in the moving's own form"
    moved = ome_zarr.read_ome_zarr_data_slice(store, (slice(None),) * 4)[0][0]
    np.testing.assert_allclose(moved[0, 0, 0], 2.0, atol=1e-6)
    np.testing.assert_allclose(moved[1, 1, 0], 74.0, atol=1e-6)
    assert (out / "P000" / "DVF.mha").is_file()


@pytest.mark.parametrize("name", ["plate.zarr/C/02/1", "link"])
def test_a_store_moving_named_without_a_suffix_keeps_its_moved_image(tmp_path: Path, name: str) -> None:
    """An HCS well's image (``plate.zarr/C/02/1``) and a symlink, which inputs are resolved through, carry no suffix:
    their form must still be the store's, or the moved image the writer puts down as ``Moved.ome.zarr`` is removed
    as another form and register fails after the whole run."""
    zarr = pytest.importorskip("zarr")
    ome_zarr = pytest.importorskip("konfai.utils.ome_zarr")
    volume = np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)
    store = tmp_path / "moving.ome.zarr"
    ome_zarr.write_ome_zarr(store, volume[None], spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    moving = tmp_path / name
    moving.parent.mkdir(parents=True, exist_ok=True)
    if name == "link":
        try:
            moving.symlink_to(store, target_is_directory=True)
        except OSError:
            pytest.skip("this machine refuses symlinks (Windows without Developer Mode)")
    else:
        zarr.open_group(tmp_path / "plate.zarr", mode="a")  # a plate is a group, which ngff-zarr opens a well through
        store.rename(moving)
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    reference = sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32))
    app = reg.ImpactRegKonfAIApp()

    def field_only(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "DVF.mha", (2.0, 0.0, 0.0), reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app._infer_preset = field_only  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)
    assert (out / "P000" / "Moved.ome.zarr").is_dir()


def test_register_adopts_the_presets_output_name(tmp_path: Path) -> None:
    """A preset names its output; the pipeline follows. An official preset calls its transform
    ``Transform`` (where Slicer looks for it), and ``register`` must not rename it ``DVF``."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    reference = sitk.ReadImage(str(moving))
    app = reg.ImpactRegKonfAIApp()

    def named_transform(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "Transform.mha", (2.0, 0.0, 0.0), reference)
        return "Transform", {"P000": out / "Transform.mha"}

    app._infer_preset = named_transform  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)

    case = out / "P000"
    assert (case / "Transform.mha").is_file() and (case / "Moved.mha").is_file()
    assert not (case / "DVF.mha").exists()


def test_a_moved_store_is_written_as_a_pyramid(tmp_path: Path) -> None:
    """Its moving came as a multi-level store; one level made a viewer load the full resolution to show it."""
    ome_zarr = pytest.importorskip("konfai.utils.ome_zarr")
    volume = np.zeros((8, 8, 600), dtype=np.float32)
    moving = tmp_path / "moving.ome.zarr"
    ome_zarr.write_ome_zarr(moving, volume[None], spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(fixed))
    _stub_infer(app := reg.ImpactRegKonfAIApp(), fixed, {"A": (0.0, 0.0, 0.0)})
    app.register(["A"], [fixed], [moving], output=tmp_path / "Output", quiet=True)

    assert ome_zarr.get_ome_zarr_info(tmp_path / "Output" / "P000" / "Moved.ome.zarr")["n_levels"] == 3
    (applied,) = app.apply(tmp_path / "Output" / "P000" / "DVF.mha", fixed, [moving], tmp_path / "Applied")
    assert ome_zarr.get_ome_zarr_info(applied)["n_levels"] == 3


def test_a_transform_file_is_one_by_what_it_holds(tmp_path: Path) -> None:
    """ITK writes images to ``.h5`` too: such a field was read as a transform file."""
    field = sitk.GetImageFromArray(np.zeros((4, 4, 4, 3)), isVector=True)
    for name in ("Affine.h5", "Affine.tfm", "Affine.itk.txt"):
        sitk.WriteTransform(sitk.AffineTransform(3), str(tmp_path / name))
        assert reg._is_transform_file(tmp_path / name) and not reg._is_field(tmp_path / name)
    for name in ("Field.h5", "Field.v2.mha"):
        sitk.WriteImage(field, str(tmp_path / name))
        assert not reg._is_transform_file(tmp_path / name) and reg._is_field(tmp_path / name)


def test_register_reads_a_dicom_series_as_the_moving(tmp_path: Path) -> None:
    """A DICOM series is a DIRECTORY carrying no extension, so its backend cannot be read off a name.
    Staged as ``mha`` (the default a formless name falls back to) konfai was handed a directory of
    slices to read as one image."""
    pytest.importorskip("pydicom")
    from konfai.utils import dicom

    series = tmp_path / "SERIES"
    series.mkdir()
    volume = np.arange(8**3, dtype=np.int16).reshape(8, 8, 8)
    dicom.write_dicom_series(series, volume[None], origin=(0.0, 0.0, 0.0), spacing=(1.0, 1.0, 1.0))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    assert reg.token_of(series) == "dicom"

    reference = sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32))
    app = reg.ImpactRegKonfAIApp()

    def field_only(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "DVF.mha", (2.0, 0.0, 0.0), reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app._infer_preset = field_only  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [series], output=out)

    case = out / "P000"
    assert (case / "DVF.mha").is_file()
    # The moved image takes the moving's form: a series in, a series out.
    assert (case / "Moved").is_dir() and list((case / "Moved").glob("*.dcm"))


def test_register_reads_a_moving_whose_stem_carries_a_dot(tmp_path: Path) -> None:
    """End to end on the name that used to kill the run before the first read."""
    moving = tmp_path / "patient.v2.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    reference = sitk.ReadImage(str(moving))
    app = reg.ImpactRegKonfAIApp()

    def field_only(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "DVF.mha", (2.0, 0.0, 0.0), reference)
        return "DVF", {"P000": out / "DVF.mha"}

    app._infer_preset = field_only  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)

    case = out / "P000"
    assert (case / "DVF.mha").is_file()
    # The moved image takes the moving's FORM, not its whole tail of dots: moved(p) = moving(p + d),
    # d = +2 along x on a unit grid, moving = z*64 + y*8 + x.
    moved = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "Moved.mha")))
    assert moved[0, 0, 0] == pytest.approx(2.0)
    assert moved[1, 1, 0] == pytest.approx(74.0)


def test_register_refuses_presets_that_name_their_output_differently(tmp_path: Path) -> None:
    """An ensemble folds one group: members that disagree on its name are refused, not renamed."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    reference = sitk.ReadImage(str(moving))
    app = reg.ImpactRegKonfAIApp()
    group_by_preset = {"A": "DVF", "B": "Transform"}

    def mixed(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        group = group_by_preset[preset]
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / f"{group}.mha", (2.0, 0.0, 0.0), reference)
        return group, {"P000": out / f"{group}.mha"}

    app._infer_preset = mixed  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="named their output differently"):
        app.register(["A", "B"], [fixed], [moving], output=tmp_path / "Output")


def test_register_refuses_an_input_in_a_case_directory_it_writes(tmp_path: Path) -> None:
    """Chaining ``-m Out/P000/Moved.mha -o Out`` deleted that moved image before reading it."""
    out = tmp_path / "Output"
    (out / "P000").mkdir(parents=True)
    fixed, moving = tmp_path / "fixed.mha", out / "P000" / "Moved.mha"
    for path in (fixed, moving):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(path))
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a preset ran")  # type: ignore[method-assign]

    with pytest.raises(KonfAIError, match="another -o"):
        app.register(["FireANTs"], [fixed], [moving], output=out)
    assert moving.is_file()


def test_register_checks_its_presets_and_inputs_before_any_preset_runs(tmp_path: Path) -> None:
    """A typo, a count mismatch or a mixed group failed only once the presets before it had run, for hours."""
    ome_zarr = pytest.importorskip("konfai.utils.ome_zarr")
    volume = np.zeros((8, 8, 8), dtype=np.float32)
    images = {name: tmp_path / f"{name}.mha" for name in ("fixed", "fixed2", "moving")}
    for path in images.values():
        sitk.WriteImage(sitk.GetImageFromArray(volume), str(path))
    store = tmp_path / "moving2.ome.zarr"
    ome_zarr.write_ome_zarr(store, volume[None], spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a preset ran")  # type: ignore[method-assign]
    fixed, moving = [images["fixed"]], [images["moving"]]

    refused = (
        (["FireANT"], "Did you mean 'FireANTs'"),
        (["A", "B", "A"], "listed twice"),
        (["A#b", "A_b"], "'A#b' and 'A_b' would share the work folder 'A_b'"),
    )
    for presets, pattern in refused:
        with pytest.raises(KonfAIError, match=pattern):
            app.register(presets, fixed, moving, output=tmp_path / "Output")
    with pytest.raises(KonfAIError, match="Moving input expands to 1 volume"):
        app.register(["A"], [images["fixed"], images["fixed2"]], moving, output=tmp_path / "Output")
    with pytest.raises(KonfAIError, match=r"mix storage forms \(.mha, .ome.zarr\)"):
        app.register(["A"], [images["fixed"], images["fixed2"]], [images["moving"], store], output=tmp_path / "Out")


@pytest.mark.parametrize(
    ("name", "array", "vector", "message"),
    [
        ("flat.mha", np.zeros((8, 8), dtype=np.float32), False, "mix 2-D images and 3-D volumes"),
        ("rgb.mha", np.zeros((8, 8, 8, 3), dtype=np.uint8), True, "single-channel"),
        ("series.nii.gz", np.zeros((2, 8, 8, 8), dtype=np.float32), False, "single-channel"),
    ],
)
def test_register_refuses_what_is_not_a_scalar_image_or_mixes_kinds(
    tmp_path: Path, name: str, array, vector: bool, message: str
) -> None:
    """A colour volume or a time series failed deep inside an engine, after the presets before it."""
    fixed, moving = tmp_path / "fixed.mha", tmp_path / name
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    sitk.WriteImage(sitk.GetImageFromArray(array, isVector=vector), str(moving))
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a preset ran")  # type: ignore[method-assign]

    with pytest.raises(KonfAIError, match=message):
        app.register(["A"], [fixed], [moving], output=tmp_path / "Output", quiet=True)


@pytest.mark.parametrize("color", [False, True])
def test_register_names_the_command_of_an_app_of_2d_images(tmp_path: Path, color: bool) -> None:
    (tmp_path / "apps" / "Matcher").mkdir(parents=True)
    (tmp_path / "apps" / "Matcher" / "app.json").write_text(json.dumps({"task": "registration", "dimensions": [2]}))
    image = tmp_path / "image.png"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 3)[: 2 + color], np.uint8), isVector=color), str(image))
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a preset ran")  # type: ignore[method-assign]

    with pytest.raises(KonfAIError, match=r"konfai-apps infer .*Matcher -i FIXED -i MOVING"):
        app.register([f"{tmp_path / 'apps'}:Matcher"], [image], [image], output=tmp_path / "Output", quiet=True)


def test_register_refuses_a_store_of_several_time_points(tmp_path: Path) -> None:
    """The refusal is KonfAI's, before a preset runs, and for a store replaced since this process read it too."""
    ngff_zarr = pytest.importorskip("ngff_zarr")
    for name, times in (("series", 2), ("one", 1)):
        image = ngff_zarr.to_ngff_image(
            np.zeros((times, 8, 8, 8), dtype=np.float32),
            dims=["t", "z", "y", "x"],
            scale=dict.fromkeys("tzyx", 1.0),
            translation=dict.fromkeys("tzyx", 0.0),
        )
        ngff_zarr.to_ngff_zarr(str(tmp_path / f"{name}.ome.zarr"), ngff_zarr.to_multiscales(image, scale_factors=[]))
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a preset ran")  # type: ignore[method-assign]

    one, headers = tmp_path / "one.ome.zarr", tmp_path / "headers"
    assert app._headers({"Fixed": [one]}, headers)[0]["Fixed"][0] == [1, 8, 8, 8]  # one time point is an image
    with pytest.raises(KonfAIError, match="holds 2 time points"):
        app.register(["A"], [tmp_path / "series.ome.zarr"], [one], output=tmp_path / "O", quiet=True)
    shutil.rmtree(one)
    shutil.copytree(tmp_path / "series.ome.zarr", one)
    with pytest.raises(KonfAIError, match="holds 2 time points"):
        app.register(["A"], [one], [one], output=tmp_path / "O", quiet=True)


def test_case_order_is_numeric_past_p999() -> None:
    """`sorted` alone puts P1000 before P101 and pairs the wrong moving unit."""
    assert sorted(["P101", "P1000", "P099"], key=reg._case_key) == ["P099", "P101", "P1000"]


def test_a_pair_of_very_different_physical_sizes_is_warned_of(capsys: pytest.CaptureFixture) -> None:
    """A store in micrometres against a file whose numbers mean millimetres registered to nothing, silently."""

    def case(spacing: float) -> dict:
        header = ([1, 50, 680, 535], [spacing] * 3, [0.0] * 3, np.eye(3).ravel().tolist())
        return {"Fixed": ([1, 50, 680, 535], [0.0002] * 3, *header[2:]), "Moving": header}

    reg._warn_of_other_units([case(0.2)], quiet=False)
    assert "x1e+03 or more in physical size" in capsys.readouterr().out
    reg._warn_of_other_units([case(0.0002), case(0.001)], quiet=False)  # the same size, and a five times larger field
    reg._warn_of_other_units([case(0.2)], quiet=True)
    assert not capsys.readouterr().out

    def pair(fixed: dict, moving: dict) -> dict:
        return {"Fixed": tuple(fixed.values()), "Moving": tuple(moving.values())}

    def header(shape: list[int], spacing: float, direction: np.ndarray) -> dict:
        return {"shape": shape, "spacing": [spacing] * 3, "origin": [0.0] * 3, "direction": direction.ravel().tolist()}

    # The sizes are compared along the physical axes: the moving grid swaps x and z, 20 times larger on each of them.
    swap = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    reg._warn_of_other_units(
        [pair(header([1, 25, 500, 500], 1.0, np.eye(3)), header([1, 10000, 10000, 500], 1.0, swap))], quiet=False
    )
    assert "x20 or more" in capsys.readouterr().out
    # Exactly 20 times apart, whatever the rounding: 0.7 / 0.035 is 19.999999999999996.
    reg._warn_of_other_units(
        [pair(header([1, 10, 10, 10], 0.035, np.eye(3)), header([1, 10, 10, 10], 0.7, np.eye(3)))], quiet=False
    )
    assert "x20 or more" in capsys.readouterr().out


def test_register_refuses_a_preset_output_named_moved(tmp_path: Path) -> None:
    """The derived image is written under 'Moved'; a preset using that name would be deleted by
    its own derivation's stale-output purge."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))

    reference = sitk.ReadImage(str(moving))
    app = reg.ImpactRegKonfAIApp()

    def named_moved(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        _write_dvf(out / "Moved.mha", (2.0, 0.0, 0.0), reference)
        return "Moved", {"P000": out / "Moved.mha"}

    app._infer_preset = named_moved  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Moved"):
        app.register(["FireANTs"], [fixed], [moving], output=tmp_path / "Output")


def test_find_output_group_discovers_the_one_group(tmp_path: Path) -> None:
    """konfai-apps writes ``<run>/<group>/<case>/…``; the group is the one directory holding cases."""
    (tmp_path / "reg" / "Transform" / "P000").mkdir(parents=True)
    assert reg._find_output_group(tmp_path) == "Transform"


def test_find_output_group_refuses_more_than_one(tmp_path: Path) -> None:
    (tmp_path / "reg" / "DVF" / "P000").mkdir(parents=True)
    (tmp_path / "reg" / "Moved" / "P000").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="exactly one output group"):
        reg._find_output_group(tmp_path)


def test_stage_group_replaces_an_existing_link(tmp_path: Path) -> None:
    """Re-staging the same case points the link at the new source instead of raising."""
    first, second = tmp_path / "a.mha", tmp_path / "b.mha"
    for path in (first, second):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((2, 2, 2), dtype=np.float32)), str(path))

    reg._stage_group(tmp_path / "stage", "DVF", {"P000": first})
    spec = reg._stage_group(tmp_path / "stage", "DVF", {"P000": second})

    root = Path(spec.rpartition(":")[0])
    assert (root / "P000" / "DVF.mha").resolve() == second.resolve()


def test_infer_preset_runs_this_interpreters_konfai_apps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_preset_output
) -> None:
    """Not the konfai-apps first on PATH, which an unactivated environment lacks or another environment shadows.
    The engines stage their files in the work dir, its TMPDIR."""
    captured: dict = {}

    def fake_run(command, **kwargs):
        captured.update(command=list(command), env=kwargs["env"])
        write_preset_output(Path(command[command.index("-o") + 1]) / "reg" / "DVF" / "P000")

    monkeypatch.setattr(reg.subprocess, "run", fake_run)
    monkeypatch.setenv("TMPDIR", str(tmp_path / "system"))
    app, arguments = reg.ImpactRegKonfAIApp(), ([tmp_path / "f.mha"], [tmp_path / "m.mha"], [], [])
    app._infer_preset(
        "A", *arguments, tmp_path, [], None, True, tta=2, config_overrides=["seed=1", "cc_kernel=7"], max_voxels=1000
    )

    command, env = captured["command"], captured["env"]
    assert command[:4] == [sys.executable, "-m", "konfai_apps", "infer"]
    assert command[command.index("--tta") + 1] == "2"
    assert [command[index + 1] for index, token in enumerate(command) if token == "--set"] == ["seed=1", "cc_kernel=7"]
    # konfai-apps' own option: a --set of Patch.max_voxels was refused, the presets not declaring it.
    assert command[command.index("--max-voxels") + 1] == "1000"
    assert env["TMPDIR"] == str(tmp_path)


def test_the_preset_command_is_one_konfai_apps_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_preset_output
) -> None:
    """The command impact-reg builds, parsed by konfai-apps' real CLI into the real KonfAIApp.infer, and its --set
    applied to a preset config: a flag or a --set konfai-apps refuses fails here, not in a user's run (a --set of
    Patch.max_voxels passed every test that faked the subprocess and failed every sized run)."""
    import inspect

    from konfai_apps import app as app_module
    from konfai_apps import cli as apps_cli
    from konfai_apps.app_repository import check_overrides

    captured: dict = {}
    monkeypatch.setattr(
        reg.subprocess,
        "run",
        lambda command, **kwargs: (
            captured.update(command=list(command))
            or write_preset_output(Path(command[command.index("-o") + 1]) / "reg" / "DVF" / "P000")
        ),
    )
    app, arguments = reg.ImpactRegKonfAIApp(), ([tmp_path / "f.mha"], [tmp_path / "m.mha"], [], [])
    app._infer_preset("A", *arguments, tmp_path, [0], None, True, tta=2, config_overrides=["seed=1"], max_voxels=1000)

    received: dict = {}

    class _App:
        def __init__(self, *args) -> None:
            pass

        def infer(self, **kwargs) -> None:
            inspect.signature(app_module.KonfAIApp.infer).bind(None, **kwargs)
            received.update(kwargs)

    monkeypatch.setattr(app_module, "KonfAIApp", _App)
    monkeypatch.setattr(sys, "argv", ["konfai-apps", *captured["command"][3:]])
    apps_cli.main_apps()

    assert received["max_voxels"] == 1000 and received["gpu"] == [0] and received["tta"] == 2
    config = {
        "Predictor": {
            "Model": {"classpath": "impact_reg_konfai.models.fireants:RegistrationNet", "RegistrationNet": {}},
            "Dataset": {"Patch": {"patch_size": [0, 0, 0], "mode": "resample"}},
        }
    }
    check_overrides(config, received["config_overrides"])


def test_a_failed_preset_ends_on_one_message_and_keeps_its_logs_where_it_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The preset printed its traceback, then register added a CalledProcessError of its whole argv, and deleted
    the work dir the messages pointed into. A run that succeeds leaves nothing behind."""
    fixed, moving = tmp_path / "fixed.mha", tmp_path / "moving.mha"
    for path in (fixed, moving):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(path))

    def failing(command, **kwargs):
        raise subprocess.CalledProcessError(3, command)

    monkeypatch.setattr(reg.subprocess, "run", failing)
    with pytest.raises(KonfAIError, match=r"preset 'A' failed \(exit 3\)") as error:
        reg.ImpactRegKonfAIApp().register(
            ["A"], [fixed], [moving], output=tmp_path / "Output", tmp_dir=tmp_path / "tmp"
        )

    (work,) = (tmp_path / "tmp").iterdir()
    assert error.value.__suppress_context__ and f"kept in {work / 'A'}" in str(error.value)
    assert f"intermediates and logs kept in {work}" in capsys.readouterr().err


def test_register_stages_beside_its_output_and_hands_the_presets_its_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The system temporary directory is often a tmpfs, where the volume-sized work dir filled RAM: it is beside the
    output now, on the results' disk, and says where. A directory input reaches the presets as the volumes it held
    when the run started: walked again, it would list the work dir, here inside it."""
    fixed, moving_dir = tmp_path / "fixed.mha", tmp_path / "moving"
    moving_dir.mkdir()
    for path in (fixed, moving_dir / "m.mha"):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(path))
    output, seen = moving_dir / "Output", {}

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        seen.update(work=Path(work), moving=list(moving_images))
        out = Path(work) / name / "P000"
        out.mkdir(parents=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (0.0, 0.0, 0.0), sitk.ReadImage(str(fixed)))}

    monkeypatch.setattr(reg.shutil, "disk_usage", lambda path: type("Usage", (), {"free": 1000})())
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(["A"], [fixed], [moving_dir], output=output, fields_only=True)

    assert seen["work"].parent == moving_dir and seen["work"].name.startswith(".Output.")
    assert seen["moving"] == [moving_dir / "m.mha"] and not seen["work"].exists()
    console = capsys.readouterr()
    assert f"intermediates in {seen['work']}" in console.out and "may stage up to" in console.err


_CONFIG = """Predictor:
  Model:
    classpath: impact_reg_konfai.models.fireants:RegistrationNet
    RegistrationNet:
      seed: 42
      {own}
      outputs_criterions: None
  Dataset:
    batch_size: 1
"""


def _preset(name: str, config: str) -> None:
    """A registration preset of ``config``."""
    (Path(reg.IMPACT_REG_KONFAI_REPO) / name / "Prediction.yml").write_text(config, encoding="utf-8")


def test_set_is_scoped_per_preset_and_checked_before_any_preset_runs(tmp_path: Path) -> None:
    """Engines name one knob differently, and an ensemble failed on the first member lacking the key, as a
    CalledProcessError, after the members before it had run."""
    repo = Path(reg.IMPACT_REG_KONFAI_REPO)
    for name, own in (("A", "deformable_iterations: [200, 100, 50]"), ("B", "max_iterations: 0")):
        config = _CONFIG.format(own=own)
        if name == "B":  # an elastix preset: FireANTs' knobs are not its model's
            config = config.replace("models.fireants:", "models.elastix:").replace("      seed: 42\n", "")
        (repo / name / "Prediction.yml").write_text(config, encoding="utf-8")

    common = ["Predictor.Dataset.batch_size=2"]
    shares = reg._preset_overrides(["A", "B"], ["A:deformable_iterations=[1, 1, 1]", "A:seed=3", *common])
    assert shares == {"A": ["deformable_iterations=[1, 1, 1]", "seed=3", *common], "B": common}
    with pytest.raises(KonfAIError, match=r"B: .*'deformable_iterations' does not exist"):
        reg._preset_overrides(["A", "B"], ["deformable_iterations=[1, 1, 1]"])
    with pytest.raises(KonfAIError, match="names the preset 'C'"):
        reg._preset_overrides(["A", "B"], ["C:max_iterations=1"])

    fixed, moving = tmp_path / "fixed.mha", tmp_path / "moving.mha"
    for path in (fixed, moving):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(path))
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a preset ran")  # type: ignore[method-assign]
    with pytest.raises(KonfAIError, match="Did you mean 'max_iterations'"):
        app.register(["A", "B"], [fixed], [moving], output=tmp_path / "Output", config_overrides=["B:max_iteration=5"])


def test_set_takes_a_model_argument_the_preset_leaves_at_its_default() -> None:
    """``presets NAME`` lists every argument of the preset's model, and konfai-apps sets one the preset leaves out
    (``moments_init`` of FireANTs): register refused it before anything ran."""
    _preset("A", _CONFIG.format(own="deformable_iterations: [200, 100, 50]"))

    assert reg._preset_overrides(["A"], ["moments_init=com"]) == {"A": ["moments_init=com"]}
    with pytest.raises(KonfAIError, match="Did you mean 'moments_init'"):
        reg._preset_overrides(["A"], ["moment_init=com"])


def test_an_app_preset_s_set_goes_first_in_its_share() -> None:
    """APP#PRESET: the preset's --set lead its share, so the app runs bare and nothing applies them twice; two presets
    of one engine ensemble, each scoped by its reference."""
    _preset("A", _CONFIG.format(own="deformable_iterations: [200, 100, 50]"))
    manifest_file = Path(reg.IMPACT_REG_KONFAI_REPO) / "A" / "app.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["presets"] = {
        "fast": {"description": "", "set": ["deformable_iterations=[10, 10, 10]"]},
        "affine": {"description": "", "set": ["linear_method=rigid_affine"]},
    }
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    shares = reg._preset_overrides(["A#fast", "A#affine"], ["A#fast:seed=3"])
    assert shares == {
        "A#fast": ["deformable_iterations=[10, 10, 10]", "seed=3"],
        "A#affine": ["linear_method=rigid_affine"],
    }
    with pytest.raises(KonfAIError, match="Did you mean 'fast'"):
        reg._preset_overrides(["A#fats"], [])

    # a preset that never runs in tiles has no tile pass, so a pair too large is resampled instead
    manifest["presets"]["whole"] = {"description": "", "set": [], "tiles": False}
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")
    assert reg._tile_pass("A#whole", ["seed=3"]) is None


def test_a_hugging_face_app_s_preset_may_be_the_user_s_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A preset saved with ``konfai-apps preset save`` lives in the user's presets file, not the app's ``app.json``:
    konfai-apps runs it, so impact-reg takes its --set and its tiling choice alike."""
    local = Path(reg.IMPACT_REG_KONFAI_REPO)
    _preset("A", _CONFIG.format(own=""))
    monkeypatch.setattr(reg, "IMPACT_REG_KONFAI_REPO", "org/engines@main")
    monkeypatch.setattr(reg, "app_file", lambda repo, app, filename: local / app / filename)
    monkeypatch.setenv("KONFAI_PRESETS_DIR", str(tmp_path))
    (tmp_path / "org" / "engines").mkdir(parents=True)
    (tmp_path / "org" / "engines" / "A.json").write_text(
        json.dumps({"mine": {"description": "", "set": ["seed=7"], "tiles": False}}), encoding="utf-8"
    )

    assert reg._app_preset_sets("A#mine") == ["seed=7"]
    assert reg._tile_pass("A#mine", []) is None

    # one the app publishes too is refused, as konfai-apps refuses it: the app runs bare, its --set from here
    manifest = json.loads((local / "A" / "app.json").read_text())
    manifest["presets"] = {"mine": {"description": "", "set": ["seed=1"]}}
    (local / "A" / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AppRepositoryError, match="publishes too"):
        reg._app_preset_sets("A#mine")


def test_an_app_preset_runs_its_app_bare_with_the_run_s_own_choices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_preset_output
) -> None:
    captured: dict = {}

    def fake_run(command, **kwargs):
        captured.update(command=list(command))
        write_preset_output(Path(command[command.index("-o") + 1]) / "reg" / "DVF" / "P000")

    monkeypatch.setattr(reg.subprocess, "run", fake_run)
    app, arguments = reg.ImpactRegKonfAIApp(), ([tmp_path / "f.mha"], [tmp_path / "m.mha"], [], [])
    app._run_args = ["--output-format", "omezarr", "--seed", "7"]
    app._infer_preset("A#fast", *arguments, tmp_path, [], None, True, config_overrides=["seed=1"])
    command = captured["command"]
    assert command[4] == reg.app_id(reg.IMPACT_REG_KONFAI_REPO, "A")
    assert command[command.index("--output-format") + 1] == "omezarr" and command[command.index("--seed") + 1] == "7"


def test_the_tile_pass_runs_the_stages_its_engine_keeps_for_a_tile_whatever_the_set() -> None:
    """``linear_method`` is what makes the FireANTs tile pass the deformable stage alone: forwarded to the tiles, an
    override of it brought a linear stage back into every tile, and the blended field tore. The engine's lines come
    after the share, so they win; a preset whose every stage moves the pair whole has no tile pass."""
    _preset("A", _CONFIG.format(own="deformable_iterations: [200, 100, 50]"))

    share = ["seed=3", "linear_method=rigid"]
    assert reg._tile_pass("A", share) == [*share, "linear_method=none", "Predictor.Dataset.Patch.mode=tile"]
    assert reg._tile_pass("A", ["deformable_method=none"]) is None


def test_each_engine_keeps_the_stages_that_read_the_pair_locally() -> None:
    """ConvexAdam's coarse stage, FireANTs' linear one and elastix's linear maps move the pair whole: the global pass
    runs them, a tile the others."""
    from impact_reg_konfai.models import elastix, fireants

    assert fireants.tile_pass({}, str) == ["linear_method=none"]
    assert fireants.tile_pass({"deformable_method": "none"}, str) is None
    maps = {"Rigid.txt": '(Transform "EulerTransform")', "BSpline.txt": '(Transform "BSplineTransform")'}
    assert elastix.tile_pass({"parameter_maps": [*maps]}, maps.get) == [
        'parameter_maps=["BSpline.txt"]',
        "moments_init=cof",
    ]
    assert elastix.tile_pass({"parameter_maps": ["Rigid.txt"]}, maps.get) is None


def test_a_convexadam_tile_runs_the_fine_stage_with_its_own_models() -> None:
    """The coarse stage leaves the tile pass, and its entry of ``levels`` with it."""
    pytest.importorskip("itk")
    from impact_reg_konfai.models import convexadam

    assert convexadam.tile_pass({}, str) == ['stages=["fine"]', "moments_init=none"]
    assert convexadam.tile_pass({"stages": ["coarse"]}, str) is None
    levels = {"0": {"models": {"0": {"ref": "coarse.pt"}}}, "1": {"models": {"0": {"ref": "fine.pt"}}}}
    assert convexadam.tile_pass({"levels": levels}, str)[2] == f"levels={json.dumps({'0': levels['1']})}"


def test_set_reaches_a_field_of_a_feature_model_the_preset_does_not_write() -> None:
    """A preset writes the fields of a feature model it sets: feature_normalization, which the FireANTs presets write
    and the ConvexAdam ones do not, could be swept on the first and not on the second."""
    # A feature model's fields, feature_normalization left out.
    models = (
        "models:\n        '0':\n          ref: VBoussot/impact-torchscript-models:TS/M730.pt\n"
        "          layers_mask: '1'"
    )
    (Path(reg.IMPACT_REG_KONFAI_REPO) / "A" / "Prediction.yml").write_text(_CONFIG.format(own=models), encoding="utf-8")

    name = "Predictor.Model.RegistrationNet.models.0.feature_normalization"
    assert reg._preset_overrides(["A"], [f"{name}=l2"]) == {"A": [f"{name}=l2"]}
    with pytest.raises(KonfAIError, match="Did you mean 'feature_normalization'"):
        reg._preset_overrides(["A"], ["Predictor.Model.RegistrationNet.models.0.feature_normalisation=l2"])
    with pytest.raises(KonfAIError, match="is not one of"):
        reg._preset_overrides(["A"], [f"{name}=L2"])


def test_register_records_the_overrides_each_pass_took(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """register.json lists the --set each pass took: the tile pass's ends with what its engine and KonfAI set."""
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    moving = _ramp(tmp_path / "moving.mha", 16)
    _preset("P", _CONFIG.format(own="deformable_iterations: [200, 100, 50]"))
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1150})
    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: int(
            1000 * 1150 / (vram_cost if gpu is not None else ram_cost)
        ),
    )

    def fake_run(command, **kwargs):
        out = Path(command[command.index("-o") + 1]) / "reg" / "DVF" / "P000"
        out.mkdir(parents=True)
        _write_dvf(out / "DVF.mha", (0.0, 0.0, 0.0), sitk.ReadImage(command[command.index("-i") + 1]))

    monkeypatch.setattr(reg.subprocess, "run", fake_run)
    overrides = ["seed=3", "linear_method=rigid"]
    reg.ImpactRegKonfAIApp().register(
        ["P"],
        [fixed],
        [moving],
        output=tmp_path / "Output",
        config_overrides=overrides,
        max_voxels=1000,
        out_of_core="tiled",
        quiet=True,
        fields_only=True,
    )

    record = json.loads((tmp_path / "Output" / "register.json").read_text(encoding="utf-8"))
    assert record["overrides"] == overrides
    tile = [*overrides, "linear_method=none", "Predictor.Dataset.Patch.mode=tile"]
    assert record["applied"] == {"P_global": overrides, "P_tiles": tile}


def test_a_scope_comes_before_the_name_and_the_colon_of_a_value_is_none() -> None:
    name = "Predictor.Model.RegistrationNet.models.0.ref=VBoussot/impact-torchscript-models:TS/M730.pt"
    assert reg._scope(f"A:{name}", ["A"]) == ("A", name)
    assert reg._scope("ref=repo:TS/M730.pt", ["A"]) == (None, "ref=repo:TS/M730.pt")
    with pytest.raises(KonfAIError, match="names the preset 'C'"):
        reg._scope("C:seed=3", ["A"])


def test_a_preset_named_as_konfai_apps_names_an_app_is_read_from_its_own_repository(monkeypatch) -> None:
    # <repository>[@<revision>]:<App>[#<preset>] is an app of its repository; a bare name, a preset of the presets'
    assert reg._located("me/Apps@v1:Reg") == ("me/Apps@v1", "Reg")
    assert reg._located(r"C:\presets:Reg") == (r"C:\presets", "Reg")  # a folder of presets, its drive's colon first
    assert reg._located("A") == (reg.IMPACT_REG_KONFAI_REPO, "A")
    # its --set: the whole id is the scope, not what comes before its first colon
    assert reg._scope("me/Apps:Reg:iterations=2", ["A", "me/Apps:Reg"]) == ("me/Apps:Reg", "iterations=2")
    # an unknown one is refused against its own repository's listing
    monkeypatch.setattr(reg, "_manifest", lambda app: {})
    monkeypatch.setattr(reg, "app_names", lambda repository, force_update: ["Reg"] if repository == "me/Apps" else [])
    reg._check_presets(["me/Apps:Reg#fast"])
    with pytest.raises(KonfAIError, match="no preset 'Rge' in me/Apps"):
        reg._check_presets(["me/Apps:Rge"])


def test_a_listing_that_cannot_be_read_leaves_the_next_presets_checked(monkeypatch) -> None:
    def names(repository, force_update):
        if repository == "me/Apps":
            return ["Reg"]
        raise OSError("offline")

    monkeypatch.setattr(reg, "_manifest", lambda app: {})
    monkeypatch.setattr(reg, "app_names", names)
    with pytest.raises(KonfAIError, match="no preset 'Rge' in me/Apps"):
        reg._check_presets(["private/Apps:Reg", "me/Apps:Rge"])


def test_every_preset_s_inputs_and_the_output_are_checked_before_the_first_runs(
    tmp_path: Path, monkeypatch, write_preset_output
) -> None:
    taken = {"Masked": ["Fixed", "Moving", "FixedMask", "MovingMask"], "Bare": ["Fixed", "Moving"]}
    for name in taken:
        _app_json(name)
    monkeypatch.setattr(
        reg,
        "_manifest",
        lambda preset: {"inputs": {name: {"required": not name.endswith("Mask")} for name in taken[preset]}},
    )
    monkeypatch.setattr(reg, "_preset_overrides", lambda presets, *_: {preset: [] for preset in presets})
    ran: list[list[str]] = []

    def fake_run(command, **kwargs):
        ran.append(command)
        write_preset_output(Path(command[command.index("-o") + 1]) / "reg" / "DVF" / "P000")

    monkeypatch.setattr(reg.subprocess, "run", fake_run)
    image = tmp_path / "image.mha"
    sitk.WriteImage(sitk.Image(4, 4, 4, sitk.sitkFloat32), str(image))
    (tmp_path / "file").touch()

    def register(presets: list[str], output: str = "out") -> None:
        app = reg.ImpactRegKonfAIApp()
        app.register(presets, [image], [image], [image], output=tmp_path / output, fields_only=True, quiet=True)

    with pytest.raises(AppRepositoryError, match="3 inputs were given, and 'Bare' takes Fixed, Moving"):
        register(["Bare"])
    with pytest.raises(AppRepositoryError, match="cannot be written to"):
        register(["Masked", "Bare"], "file")
    assert not ran
    register(["Masked", "Bare"])
    assert [command.count("-i") for command in ran] == [3, 2]


def test_apply_names_the_file_it_lacks_before_it_makes_a_folder(tmp_path: Path) -> None:
    held, absent, out = tmp_path / "image.mha", tmp_path / "absent.h5", tmp_path / "out"
    sitk.WriteImage(sitk.Image(4, 4, 4, sitk.sitkFloat32), str(held))
    for transform, fixed in ((absent, held), (held, absent)):
        with pytest.raises(KonfAIError, match=re.escape(f"'{absent}' does not exist")):
            reg.ImpactRegKonfAIApp().apply(transform, fixed, [held], output=out)
    assert not out.exists()


def test_a_preset_s_config_is_read_with_its_includes(tmp_path: Path) -> None:
    (tmp_path / "Reg").mkdir()
    (tmp_path / "Reg" / "Prediction.yml").write_text("Predictor:\n  Model: !include Model.yml\n", encoding="utf-8")
    (tmp_path / "Reg" / "Model.yml").write_text("classpath: m\n", encoding="utf-8")

    assert reg._preset_config(f"{tmp_path}:Reg") == {"Predictor": {"Model": {"classpath": "m"}}}


def test_register_records_which_input_became_which_case_and_sums_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """The cases are named by position and the run ended on KonfAI lines naming a deleted work dir: the record says
    which input each case came from, and the summary where its results are."""
    monkeypatch.chdir(tmp_path)
    fixed, moving = (
        [tmp_path / "fixed_a.mha", tmp_path / "fixed_b.mha"],
        [tmp_path / "moving_a.mha", tmp_path / "moving_b.mha"],
    )
    for path in (*fixed, *moving):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(path))
    reference = sitk.ReadImage(str(fixed[0]))

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        fields = {}
        for index in range(len(moving_images)):
            case = Path(work) / name / f"P{index:03d}"
            case.mkdir(parents=True)
            fields[case.name] = _write_dvf(case / "DVF.mha", (0.0, 0.0, 0.0), reference)
        return "DVF", fields

    _app_json("A", "Engine A")
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(["A"], fixed[:1], moving[:1], output=tmp_path / "Output", config_overrides=None)

    summary = capsys.readouterr().out.split("[ImpactReg] Registration completed in ")[1]
    assert "Preset:    A (Engine A)" in summary and f"Moving:    {Path('moving_a.mha')}" in summary
    assert (
        f"Transform: {Path('Output/P000/DVF.mha')}" in summary
        and f"Moved:     {Path('Output/P000/Moved.mha')}" in summary
    )

    app.register(["A"], fixed, moving, output=tmp_path / "Output", quiet=True)
    assert capsys.readouterr().out == "", "-q prints nothing, KonfAI's own lines included"
    record = json.loads((tmp_path / "Output" / "register.json").read_text(encoding="utf-8"))
    assert record["presets"] == ["A"] and record["cases"]["P001"] == {
        "fixed": str(fixed[1]),
        "moving": str(moving[1]),
        "transform": str(Path("P001/DVF.mha")),
        "moved": str(Path("P001/Moved.mha")),
    }
    assert record["revisions"] == {"A": None}, "a local folder has no revision"

    commit, cache = "c" * 40, tmp_path / "hub" / "models--me--Presets"
    (cache / "refs").mkdir(parents=True)
    (cache / "refs" / "v2").write_text(commit, encoding="utf-8")
    shutil.copytree(reg.IMPACT_REG_KONFAI_REPO, cache / "snapshots" / commit)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache.parent))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setattr(reg, "IMPACT_REG_KONFAI_REPO", "me/Presets@v2")
    app.register(["A"], fixed[:1], moving[:1], output=tmp_path / "Hub", quiet=True)
    record = json.loads((tmp_path / "Hub" / "register.json").read_text(encoding="utf-8"))
    assert record["repository"] == "me/Presets@v2" and record["revisions"] == {"A": commit}


# --------------------------------------------------------------------------- native tiles


def _ramp(path: Path, side: int) -> Path:
    """moving(z, y, x) = 256 z + 16 y + x on a 1 mm grid, so a displacement reads back as a value."""
    grid = np.mgrid[0:side, 0:side, 0:side].astype(np.float32)
    sitk.WriteImage(sitk.GetImageFromArray(256 * grid[0] + 16 * grid[1] + grid[2]), str(path))
    return path


def test_max_voxels_pins_the_tiles_too(monkeypatch: pytest.MonkeyPatch) -> None:
    # A tile holds what the pair registered whole would take, whatever the device: one plan on every machine.
    manifest = {"vram_bytes_per_voxel": 1150, "tiling": {"vram_bytes_per_voxel": 575}}
    assert reg._plan(manifest, [0], 1000) == (1000, 2000)
    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: int(
            1150 * 575 * 10 / (vram_cost if gpu is not None else ram_cost)
        ),
    )
    assert reg._plan(manifest, [0], None) == (5750, 11500)


def test_every_preset_is_sized_from_both_costs_it_declares(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each pass goes to KonfAI's max_voxels with the VRAM and the RAM cost its preset declares, whatever the device:
    a GPU run is bound by the host too; a tile at the costs of the whole pass where ``tiling`` declares none."""
    asked: list = []
    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: asked.append((vram_cost, ram_cost, gpu)) or 10**6,
    )
    manifest = {"vram_bytes_per_voxel": 100, "ram_bytes_per_voxel": 40}
    assert reg._plan(manifest, [], None) == (10**6, 10**6) and asked == [(100.0, 40.0, None)] * 2
    assert reg._plan(manifest, [2], None) == (10**6, 10**6) and asked[-1] == (100.0, 40.0, 2)


def test_a_run_on_several_cards_is_sized_from_the_smallest(monkeypatch: pytest.MonkeyPatch) -> None:
    free = {0: 900, 1: 300}
    monkeypatch.setattr("konfai.utils.vram.max_voxels", lambda vram, ram, gpu, remote_server=None: free[gpu])
    assert reg._plan({"vram_bytes_per_voxel": 100}, [0, 1], None) == (300, 300)


def test_a_pair_too_large_runs_its_global_stages_resampled_then_native_tiles_and_composes_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    moving = _ramp(tmp_path / "moving.mha", 16)
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1150})
    monkeypatch.setattr(reg, "_tile_pass", lambda preset, share: [*share, "Predictor.Dataset.Patch.mode=tile"])
    seen: dict = {}

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        grid = sitk.ReadImage(str(fixed_images[0]))
        out = Path(work) / kwargs["label"] / "P000"
        out.mkdir(parents=True, exist_ok=True)
        if kwargs["label"] == "P_global":
            seen["global"], seen["global_cap"] = grid.GetSize(), kwargs["max_voxels"]
            return "DVF", {"P000": _write_dvf(out / "DVF.mha", (2.0, 0.0, 0.0), grid)}  # +2 mm along x
        seen["tile"], seen["tile_cap"] = grid.GetSize(), kwargs["max_voxels"]
        seen["prewarped"] = sitk.GetArrayFromImage(sitk.ReadImage(str(moving_images[0])))
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (1.0, 0.0, 0.0), grid)}  # +1 mm more, on native tiles

    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: int(
            1000 * 1150 / (vram_cost if gpu is not None else ram_cost)
        ),
    )
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(["P"], [fixed], [moving], output=tmp_path / "Output", max_voxels=1000, out_of_core="tiled", quiet=True)

    # Both passes get the native pair: KonfAI resamples the global one (mode: resample) and cuts the tiles (mode: tile)
    # to the voxels the card holds.
    assert seen["global"] == seen["tile"] == (16, 16, 16)
    assert seen["global_cap"] == seen["tile_cap"] == 1000
    plans = json.loads((tmp_path / "Output" / "register.json").read_text())["plans"]
    assert plans == {"P": {"whole_voxels": 1000, "tile_voxels": 1000}}
    # the tiles registered the moving already moved by the global stages: 2 mm further along x
    np.testing.assert_allclose(seen["prewarped"][5, 6, 7], 256 * 5 + 16 * 6 + 7 + 2, atol=1e-3)
    field = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "Output" / "P000" / "DVF.mha")))
    np.testing.assert_allclose(field[5, 6, 7], (3.0, 0.0, 0.0), atol=1e-4)  # the two composed
    moved = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "Output" / "P000" / "Moved.mha")))
    np.testing.assert_allclose(moved[5, 6, 7], 256 * 5 + 16 * 6 + 7 + 3, atol=1e-3)


@pytest.mark.parametrize("cards", [0, 1])
def test_what_is_resampled_beside_a_server_takes_the_cards_of_this_machine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int
) -> None:
    # --gpu names the server's card: the grids and the moved image, made here, asked a machine without one for it once
    # the server had registered.
    given, run = {}, reg._run_transform

    def transform(name, datasets, chains, work, gpu, cpu, quiet) -> None:
        given[name] = gpu
        run(name, datasets, chains, work, [], cpu, quiet)

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, gpu, *args, **kwargs):
        assert gpu == [0]  # the server's
        out = Path(work) / kwargs["label"] / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (1.0, 0.0, 0.0), sitk.ReadImage(str(fixed_images[0])))}

    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1150})
    monkeypatch.setattr(reg, "_tile_pass", lambda preset, share: [*share, "Predictor.Dataset.Patch.mode=tile"])
    monkeypatch.setattr(reg, "_run_transform", transform)
    monkeypatch.setattr("torch.cuda.device_count", lambda: cards)
    fixed, moving = _ramp(tmp_path / "fixed.mha", 16), _ramp(tmp_path / "moving.mha", 16)
    app = reg.ImpactRegKonfAIApp(remote_server=RemoteServer("gpu-box", 8000, None))
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(
        ["P"], [fixed], [moving], output=tmp_path / "Output", gpu=[0], max_voxels=1000, out_of_core="tiled", quiet=True
    )
    assert len(given) == 4 and all(gpu == [0][:cards] for gpu in given.values()), given


def test_the_tiles_get_a_fixed_mask_on_the_fixed_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """KonfAI cuts every group of a case at the same voxels: a fixed mask on another grid than the fixed image reached
    the tiles as it came, and KonfAI refused them once the whole global pass had run."""
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    moving = _ramp(tmp_path / "moving.mha", 16)
    mask = sitk.GetImageFromArray(np.ones((8, 8, 8), dtype=np.uint8))
    mask.SetSpacing((2.0, 2.0, 2.0))  # the fixed extent at 2 mm
    sitk.WriteImage(mask, str(tmp_path / "mask.mha"))
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1150})
    monkeypatch.setattr(reg, "_tile_pass", lambda preset, share: [*share, "Predictor.Dataset.Patch.mode=tile"])
    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: int(
            1000 * 1150 / (vram_cost if gpu is not None else ram_cost)
        ),
    )
    seen: dict = {}

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        if kwargs["label"] == "P_tiles":
            seen["mask"] = sitk.ReadImage(str(fixed_masks[0]))
        out = Path(work) / kwargs["label"] / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (0.0, 0.0, 0.0), sitk.ReadImage(str(fixed_images[0])))}

    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(
        ["P"],
        [fixed],
        [moving],
        fixed_masks=[tmp_path / "mask.mha"],
        output=tmp_path / "Output",
        max_voxels=1000,
        out_of_core="tiled",
        quiet=True,
        fields_only=True,
    )
    assert seen["mask"].GetSize() == (16, 16, 16) and seen["mask"].GetSpacing() == (1.0, 1.0, 1.0)


def test_the_tiled_route_refuses_a_preset_with_no_cost_to_size_its_tiles_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    monkeypatch.setattr(reg, "_manifest", lambda preset: {})
    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = lambda *args, **kwargs: pytest.fail("a refused route ran a pass")  # type: ignore[method-assign]
    with pytest.raises(KonfAIError, match="has no tile pass"):
        app.register(
            ["P"], [fixed], [_ramp(tmp_path / "moving.mha", 16)], output=tmp_path / "Output", out_of_core="tiled"
        )


# --------------------------------------------------------------------------- one grid where KonfAI patches or flips


@pytest.mark.parametrize(
    ("flags", "allowed", "onto_fixed"),
    [
        ({}, 0, False),  # registered whole: the moving as it came, its field of view and resolution kept
        ({"tta": 2}, 2, True),  # test-time flips
        ({"tta": 2}, 0, False),  # asked, and the app allows none: registered as without --tta
        # the global pass on the pair as it came, coarse; its tiles on the moving it pre-warped onto the fixed grid
        ({"max_voxels": 500, "out_of_core": "tiled"}, 0, False),
    ],
)
def test_a_pair_on_two_grids_is_patched_or_flipped_only_on_the_fixed_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags, allowed, onto_fixed
) -> None:
    """KonfAI cuts each image into patches by voxel index and hands every patch the case's geometry: a moving on
    another grid had each patch registered against another region of the fixed. It now goes onto the fixed grid
    first, through the identity, where it would be patched or flipped as it came, and nowhere else."""
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((12, 12, 12), dtype=np.float32)), str(fixed))
    moving = _ramp(tmp_path / "moving.mha", 10)
    image = sitk.ReadImage(str(moving))
    image.SetSpacing((1.25, 1.25, 1.25))
    image.SetOrigin((-2.0, 1.0, 0.0))
    sitk.WriteImage(image, str(moving))
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1150, "tta": allowed})
    monkeypatch.setattr(reg, "_tile_pass", lambda preset, share: [*share, "Predictor.Dataset.Patch.mode=tile"])
    seen: list = []

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        seen.append(sitk.ReadImage(str(moving_images[0])))
        assert args[3] == min(flags.get("tta", 0), allowed)
        grid = sitk.ReadImage(str(fixed_images[0]))
        out = Path(work) / (kwargs.get("label") or name) / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (0.0, 0.0, 0.0), grid)}

    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(["P"], [fixed], [moving], output=tmp_path / "Output", quiet=True, fields_only=True, **flags)

    first = seen[0]  # the moving the first pass saw: whole, flipped, cut in tiles, or coarse for a global pass
    face = np.array(first.GetOrigin()) - np.array(first.GetSpacing()) / 2
    np.testing.assert_allclose(face, (-0.5, -0.5, -0.5) if onto_fixed else (-2.625, 0.375, -0.625), atol=1e-6)
    if onto_fixed:
        patched = first
        # The identity: fixed voxel (x, y, z) = 1 mm steps from the origin reads the moving at that point.
        z, y, x = 4, 5, 6
        index = [(x + 2.0) / 1.25, (y - 1.0) / 1.25, z / 1.25]
        expected = 256 * index[2] + 16 * index[1] + index[0]
        np.testing.assert_allclose(sitk.GetArrayFromImage(patched)[z, y, x], expected, atol=1e-3)


def test_a_uint8_moving_is_interpolated_linearly(tmp_path: Path) -> None:
    """KonfAI takes a uint8 image for a label map and resamples it with nearest neighbour when nothing says
    otherwise: 8-bit microscopy, ultrasound or exported MR came out blocky, half a voxel off."""
    ramp = np.broadcast_to(20 * np.arange(8, dtype=np.uint8), (8, 8, 8)).copy()  # 20 x along x
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(ramp), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, fixed, {"P": (0.5, 0.0, 0.0)})
    app.register(["P"], [fixed], [moving], output=tmp_path / "Output", quiet=True)

    moved = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "Output" / "P000" / "Moved.mha")))
    np.testing.assert_allclose(moved[4, 4, 2:6], [50, 70, 90, 110])  # 20 (x + 0.5), where nearest gave 20 (x + 1)


def _x_field(path: Path, size: int, spacing: float, dx) -> Path:
    """A field ``dx(x)`` along x on a cube of ``size`` voxels of ``spacing``, its outer faces those of the 1 mm
    grid of 16 voxels at the origin (the coarse copies are extent-aligned), as an image or a transform file."""
    x = (np.arange(size) + 0.5) * spacing - 0.5
    field = np.zeros((size, size, size, 3), np.float64)
    field[..., 0] = dx(x)[None, None, :]
    image = sitk.GetImageFromArray(field, isVector=True)
    image.SetSpacing([spacing] * 3)
    image.SetOrigin([(spacing - 1) / 2] * 3)
    if path.suffix == ".h5":
        sitk.WriteTransform(sitk.DisplacementFieldTransform(image), str(path))
    else:
        sitk.WriteImage(image, str(path))
    return path


def _stored_field(path: Path) -> sitk.Image:
    """The displacement field a preset stored, from a transform file or a field image."""
    if path.suffix == ".h5":
        return sitk.DisplacementFieldTransform(sitk.ReadTransform(str(path))).GetDisplacementField()
    return read_displacement_field(path)


@pytest.mark.parametrize("form", [".mha", ".h5"])
def test_the_tiles_field_goes_first_and_the_global_one_is_read_where_it_lands(tmp_path: Path, form: str) -> None:
    """``D(x) = D_tiles(x) + D_global(x + D_tiles(x))``: with a global field that varies (0.1 x) the order shows,
    which two constant fields commute past. Past the coarse grid's face the global field is its edge value, not
    the resampling's fill of 0 that dropped the whole global displacement in a shell along the faces."""
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    coarse = _x_field(tmp_path / f"global{form}", 4, 4.0, lambda x: 0.1 * x)  # on a 4 mm grid
    tiles = _x_field(tmp_path / f"tiles{form}", 16, 1.0, np.ones_like)  # +1 mm along x
    work = tmp_path / "work"
    work.mkdir()

    composed = reg.ImpactRegKonfAIApp()._compose(
        {"P000": tiles}, {"P000": coarse}, {"P000": fixed}, "DVF", [8] * 6, work, [], 1, True
    )["P000"]

    assert composed.suffix == form
    field = sitk.GetArrayFromImage(_stored_field(composed))[8, 8, :, 0]
    np.testing.assert_allclose(field[2:13], 1 + 0.1 * (np.arange(2, 13) + 1), atol=1e-4)  # not 0.1 x + 1
    assert field[15] == pytest.approx(1 + 0.1 * 13.5, abs=1e-4)  # the global field's edge value, where 1.0 was read


def test_the_global_field_is_padded_past_the_coarse_grid_and_the_longest_tile_displacement(tmp_path: Path) -> None:
    """The global field comes back on the native grid (KonfAI's mode: resample): its edge is sized in millimetres, at
    least 8 voxels of the grid the global pass ran on, and past the tiles' longest displacement."""
    tiles = _x_field(tmp_path / "tiles.mha", 16, 1.0, lambda x: 0.5 * x)  # up to 7.5 mm along x
    assert field_reach(*reg._field(tiles, tmp_path / "work")) == pytest.approx(7.5)
    from konfai.data.transform.resample import coarse_spacing

    headers = [{"Fixed": ([1, 32, 64, 64], [0.5, 0.5, 1.0], [0.0] * 3, [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0])}]
    goal = coarse_spacing([32, 64, 64], [0.5, 0.5, 1.0], 8**3)[0]  # 32 mm cube at 8^3 voxels: about 4 mm
    assert 3.5 < goal <= 4.0
    # Eight coarse voxels, in fixed voxels of 0.5 mm along x and y and 1 mm along z.
    assert reg._compose_padding(headers, 8**3, 1.0) == [math.ceil(8 * goal / 0.5)] * 4 + [math.ceil(8 * goal)] * 2
    # A tile reaching 40 mm: 40 mm and one coarse voxel.
    assert reg._compose_padding(headers, 8**3, 40.0) == [math.ceil((40 + goal) / 0.5)] * 4 + [math.ceil(40 + goal)] * 2


def test_register_derives_the_moved_image_from_a_transform_file(tmp_path: Path) -> None:
    """Every published preset writes ``Transform.h5`` (an ITK displacement-field transform), where the stubs above
    write images: the moved image must come out of the transform file as well."""
    moving = _ramp(tmp_path / "moving.mha", 8)
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    app = reg.ImpactRegKonfAIApp()

    def transform(preset, fixed_i, moving_i, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "Transform", {"P000": _x_field(out / "Transform.h5", 8, 1.0, lambda x: np.full_like(x, 2.0))}

    app._infer_preset = transform  # type: ignore[method-assign]
    app.register(["P"], [fixed], [moving], output=tmp_path / "Output", quiet=True)

    moved = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "Output" / "P000" / "Moved.mha")))
    np.testing.assert_allclose(moved[1, 2, 3], 256 * 1 + 16 * 2 + 3 + 2, atol=1e-4)  # moving(x + 2 mm)
    assert (tmp_path / "Output" / "P000" / "Transform.h5").is_file()


def test_a_pass_out_of_gpu_memory_ends_the_run_and_the_global_pass_runs_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """KonfAI resamples or cuts a pass that runs out of GPU memory and runs it again; the exit code that reaches
    ImpactReg means it could not go smaller, and the run ends there."""
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    moving = _ramp(tmp_path / "moving.mha", 16)
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1})
    monkeypatch.setattr(reg, "_tile_pass", lambda preset, share: [*share, "Predictor.Dataset.Patch.mode=tile"])
    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: int(1000 / (vram_cost if gpu is not None else ram_cost)),
    )
    calls: list = []

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        calls.append(kwargs.get("label"))
        if kwargs.get("label") == "P_tiles":
            raise reg.KonfAIError("ImpactReg", "ran out of GPU memory")
        out = Path(work) / kwargs.get("label", name) / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (1.0, 0.0, 0.0), sitk.ReadImage(str(fixed_images[0])))}

    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    with pytest.raises(reg.KonfAIError, match="out of GPU memory"):
        app.register(
            ["P"], [fixed], [moving], output=tmp_path / "Output", quiet=True, fields_only=True, out_of_core="tiled"
        )
    assert calls == ["P_global", "P_tiles"]


@pytest.mark.parametrize(
    ("choice", "engine", "sampled", "tiled"),
    [
        ("auto", "fireants", [1], False),  # the case over the budget sampled, the other whole
        ("auto", None, [], False),  # an engine the sampled route does not drive: whole, on a pair resampled to fit
        ("whole", "fireants", [], False),
        ("tiled", "fireants", [], True),
        ("sampled", "fireants", [0, 1], False),  # the case that fits too
    ],
)
def test_each_route_places_every_case(monkeypatch: pytest.MonkeyPatch, choice, engine, sampled, tiled) -> None:
    monkeypatch.setattr(reg, "_tile_pass", lambda preset, share: ["Predictor.Dataset.Patch.mode=tile"])
    monkeypatch.setattr(reg, "_sampled_engine", lambda preset, overrides=(): engine)
    route = reg._route(choice, "P", [10, 1000], (100, 50))
    assert (route.sampled, route.tile is not None, route.budget, route.tile_budget) == (sampled, tiled, 100, 50)


def test_a_pass_konfai_resampled_is_refused_whole_and_told_by_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1})
    app = reg.ImpactRegKonfAIApp()
    caps: list = []

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        caps.append(kwargs.get("max_voxels"))
        app._ran[name] = [{"rank": 0, "mode": "resample", "resample_voxels": 1512}]  # an out-of-memory coarsened it
        out = Path(work) / name / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (0.0, 0.0, 0.0), sitk.ReadImage(str(fixed_images[0])))}

    app._infer_preset = preset  # type: ignore[method-assign]
    moving = _ramp(tmp_path / "moving.mha", 16)
    with pytest.raises(KonfAIError, match="does not fit the device whole"):
        app.register(["P"], [fixed], [moving], output=tmp_path / "Output", out_of_core="whole")
    assert caps == [16**3]  # held on its native grid

    capfd.readouterr()
    app.register(["P"], [fixed], [moving], output=tmp_path / "Auto", quiet=True, fields_only=True)
    assert (
        "[ImpactReg] WARNING: P: the pair does not fit the device whole; KonfAI resampled it to at most 1,512 voxels."
        in capfd.readouterr().err
    )


def test_a_pair_that_fits_is_registered_whole_under_its_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((16, 16, 16), dtype=np.float32)), str(fixed))
    moving = _ramp(tmp_path / "moving.mha", 16)
    monkeypatch.setattr(reg, "_manifest", lambda preset: {"ram_bytes_per_voxel": 1})
    monkeypatch.setattr(
        "konfai.utils.vram.max_voxels",
        lambda vram_cost, ram_cost, gpu, remote_server=None: int(10**6 / (vram_cost if gpu is not None else ram_cost)),
    )
    calls: list = []

    def preset(name, fixed_images, moving_images, fixed_masks, moving_masks, work, *args, **kwargs):
        calls.append((kwargs.get("label"), kwargs.get("max_voxels")))
        out = Path(work) / name / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "DVF", {"P000": _write_dvf(out / "DVF.mha", (1.0, 0.0, 0.0), sitk.ReadImage(str(fixed_images[0])))}

    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(["P"], [fixed], [moving], output=tmp_path / "Output", quiet=True, fields_only=True)
    # One pass, capped where an out-of-memory it could not see coming would still be resampled.
    assert calls == [(None, 10**6)]


def test_a_preset_out_of_gpu_memory_raises_its_own_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from konfai.utils.errors import EXIT_OUT_OF_MEMORY

    def out_of_memory(command, **kwargs):
        raise subprocess.CalledProcessError(EXIT_OUT_OF_MEMORY, command)

    monkeypatch.setattr(reg.subprocess, "run", out_of_memory)
    app, arguments = reg.ImpactRegKonfAIApp(), ([tmp_path / "f.mha"], [tmp_path / "m.mha"], [], [])
    with pytest.raises(reg.KonfAIError, match="ran out of GPU memory"):
        app._infer_preset("A", *arguments, tmp_path, [], None, True)


def _write_affine(path: Path, translation: tuple[float, float, float]) -> Path:
    """A linear transform as a linear preset writes it (its native form): an ITK AffineTransform file, or an
    RFC-5 affine store (the shift along x in millimetres, the store's unit)."""
    affine = sitk.AffineTransform(3)
    affine.SetTranslation(translation)
    if path.suffix == ".h5":
        sitk.WriteTransform(affine, str(path))
    else:
        from konfai.utils.ome_zarr import write_ome_zarr_affine

        write_ome_zarr_affine(path, affine, {"OMEUnits": "millimeter millimeter millimeter"})
    return path


@pytest.mark.parametrize("name", ["Transform.h5", "Transform.ome.zarr"])
def test_register_derives_the_moved_image_through_an_affine(tmp_path: Path, name: str) -> None:
    """A preset that writes its transform as an affine is complete too: the moved image is the moving image resampled
    through the affine, on the fixed grid, the one the affine has none of its own."""
    if name.endswith(".zarr"):
        pytest.importorskip("ngff_zarr")
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.arange(8**3, dtype=np.float32).reshape(8, 8, 8)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    app = reg.ImpactRegKonfAIApp()

    def affine_only(preset, fixed, moving, fixed_masks, moving_masks, work, *args, **kwargs):
        out = Path(work) / preset / "P000"
        out.mkdir(parents=True, exist_ok=True)
        return "Transform", {"P000": _write_affine(out / name, (2.0, 0.0, 0.0))}

    app._infer_preset = affine_only  # type: ignore[method-assign]
    out = tmp_path / "Output"
    app.register(["FireANTs"], [fixed], [moving], output=out)

    case = out / "P000"
    assert (case / name).exists() and not reg._is_field(case / name)
    moved = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "Moved.mha")))
    np.testing.assert_allclose(moved[0, 0, 0], 2.0, atol=1e-6)  # moving is z*64 + y*8 + x, shifted by +2 along x
    np.testing.assert_allclose(moved[1, 1, 0], 74.0, atol=1e-6)
    record = json.loads((out / "register.json").read_text(encoding="utf-8"))
    assert record["cases"]["P000"]["transform"].replace("\\", "/") == f"P000/{name}"  # Windows writes backslashes


@pytest.mark.parametrize("name", ["DVF.mha", "Transform.h5"])
def test_the_fill_is_the_value_of_a_warped_image_outside_the_moving_one(tmp_path: Path, name: str) -> None:
    """``fill`` reaches the moved image, through a field and through an affine, and what apply warps; a label map holds
    0 there all the same."""
    ones = sitk.GetImageFromArray(np.ones((8, 8, 8), dtype=np.int16))
    fixed, moving, out = tmp_path / "fixed.mha", tmp_path / "moving.mha", tmp_path / "Output"
    for path in (fixed, moving):
        sitk.WriteImage(ones, str(path))

    def preset(preset, fixed, moving, fixed_masks, moving_masks, work, *args, **kwargs):
        path = Path(work) / preset / "P000" / name
        path.parent.mkdir(parents=True)
        shift = (6.0, 0.0, 0.0)
        return path.stem, {
            "P000": _write_dvf(path, shift, ones) if path.suffix == ".mha" else _write_affine(path, shift)
        }

    app = reg.ImpactRegKonfAIApp()
    app._infer_preset = preset  # type: ignore[method-assign]
    app.register(["A"], [fixed], [moving], output=out, quiet=True, fill=-1000)
    (image,) = app.apply(out / "P000" / name, fixed, [moving], tmp_path / "Image", quiet=True, fill=-1000)
    (labels,) = app.apply(out / "P000" / name, fixed, [moving], tmp_path / "Labels", True, quiet=True, fill=-1000)
    for path, outside in ((out / "P000" / "Moved.mha", -1000), (image, -1000), (labels, 0)):
        np.testing.assert_array_equal(sitk.GetArrayFromImage(sitk.ReadImage(str(path)))[0, 0], [1, 1] + [outside] * 6)


def test_an_averaged_affine_preset_writes_its_field(tmp_path: Path) -> None:
    """An ensemble and a test-time augmentation average fields: a preset declaring an affine (or elastix's native
    B-spline) runs there and writes its field, its runs told so; alone, it keeps its native form."""
    (Path(reg.IMPACT_REG_KONFAI_REPO) / "A" / "Prediction.yml").write_text(
        "Predictor:\n  Model:\n    classpath: impact_reg_konfai.models.elastix:RegistrationNet\n"
        "    RegistrationNet:\n      transform_type: native\n",
        encoding="utf-8",
    )
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"A": (1.0, 0.0, 0.0), "B": (3.0, 0.0, 0.0)})
    out = tmp_path / "Output"

    app.register(["A", "B"], [fixed], [moving], output=out, quiet=True)
    assert app._dense and (out / "P000" / "Moved.mha").is_file()
    app.register(["A"], [fixed], [moving], output=out, quiet=True)
    assert not app._dense


def test_uncertainty_says_when_it_kept_no_stack(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """One preset and no TTA has no members to stack: the run says so rather than leave ``uncertainty`` a missing file."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"A": (1.0, 0.0, 0.0)})

    app.register(["A"], [fixed], [moving], output=tmp_path / "Output", uncertainty=True, fields_only=True)

    assert not any((tmp_path / "Output" / "P000").glob("InferenceStack*"))
    assert "kept no stack for P000" in capsys.readouterr().err


def test_a_rerun_leaves_no_stack_of_an_earlier_transform(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stack of the earlier run's members beside this run's transform would be measured as its uncertainty; a rerun
    that fails to publish its transform leaves the earlier one and its stack standing."""
    moving = tmp_path / "moving.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(moving))
    fixed = tmp_path / "fixed.mha"
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((8, 8, 8), dtype=np.float32)), str(fixed))
    app = reg.ImpactRegKonfAIApp()
    _stub_infer(app, moving, {"A": (1.0, 0.0, 0.0)})
    case = tmp_path / "Output" / "P000"
    case.mkdir(parents=True)
    (case / "InferenceStack.mha").write_text("an earlier run", encoding="utf-8")

    def full(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(reg, "_copy_output", full)
        with pytest.raises(OSError, match="disk full"):
            app.register(["A"], [fixed], [moving], output=tmp_path / "Output", quiet=True, fields_only=True)
    assert (case / "InferenceStack.mha").exists()

    app.register(["A"], [fixed], [moving], output=tmp_path / "Output", quiet=True, fields_only=True)

    assert not (case / "InferenceStack.mha").exists()
