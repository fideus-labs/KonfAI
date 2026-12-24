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

"""Ensembles of app references: every member of every run reduced into the output, slab by slab, and kept as one
stack under -uncertainty."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

from konfai.data.transform.ensemble import MEMBERS_ATTRIBUTE  # noqa: E402
from konfai.utils.dataset import Attribute, Dataset  # noqa: E402
from konfai.utils.errors import CaseReadError  # noqa: E402
from konfai_apps import ensemble  # noqa: E402
from konfai_apps.errors import AppRepositoryError  # noqa: E402


@pytest.fixture(autouse=True)
def _thin_slabs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ensemble, "SLAB_PLANES", 3)  # several slabs on the small volumes below


def _image(array: np.ndarray, path: Path, vector: bool = False) -> Path:
    image = sitk.GetImageFromArray(array, isVector=vector)
    image.SetSpacing((1.5, 1.0, 2.0))
    image.SetOrigin((3.0, -2.0, 1.0))
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    return path


def test_a_combination_stopped_as_it_is_published_leaves_the_earlier_one(tmp_path: Path, monkeypatch) -> None:
    member = _image(np.zeros((4, 3, 3), np.float32), tmp_path / "run" / "P000" / "Output.mha")
    output = _image(np.ones((4, 3, 3), np.float32), tmp_path / "out" / "P000" / "Output.mha")
    before = output.read_bytes()
    for name in ("rename", "replace"):

        def stopped(source, target, move=getattr(os, name)) -> None:
            if Path(target) == output:
                raise KeyboardInterrupt
            move(source, target)

        monkeypatch.setattr(os, name, stopped)
    with pytest.raises(KeyboardInterrupt):
        ensemble.combine([member], "Mean", output, "mha")
    assert output.read_bytes() == before


@pytest.mark.parametrize("header, pixels", [("mhd", ".raw"), ("hdr", ".img")])
def test_a_combination_run_again_replaces_the_header_and_the_pixels(tmp_path: Path, header: str, pixels: str) -> None:
    output = tmp_path / "out" / "P000" / f"Output.{header}"
    for value in (1.0, 2.0):
        member = _image(np.full((4, 3, 3), value, np.float32), tmp_path / "run" / "P000" / "Output.mha")
        ensemble.combine([member], "Mean", output, header, output.with_name(f"InferenceStack.{header}"))
        assert sorted(path.suffix for path in output.parent.iterdir()) == sorted([f".{header}", pixels] * 2)
        assert (sitk.GetArrayFromImage(sitk.ReadImage(str(output))) == value).all()


def test_outputs_and_a_stack_average_their_members(tmp_path: Path) -> None:
    """Two runs of one member and one of two (its stack): the output is the mean of the four, the stack holds them in
    the runs' order, and its header says four."""
    rng = np.random.default_rng(0)
    a, b, c, d = (rng.normal(size=(7, 5, 4)).astype(np.float32) for _ in range(4))
    one = _image(a, tmp_path / "r0" / "P000" / "Output.mha")
    two = _image(b, tmp_path / "r1" / "P000" / "Output.mha")
    stack_path = tmp_path / "r2" / "P000" / "InferenceStack.mha"
    _image(np.stack([c, d], -1), stack_path, vector=True)  # a stack written before the count: a member a channel

    counts = ensemble.combine(
        [one, two, stack_path],
        "Mean",
        tmp_path / "out" / "P000" / "Output.mha",
        "mha",
        tmp_path / "out" / "P000" / "InferenceStack.mha",
    )

    assert counts == [1, 1, 2]
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "out/P000/Output.mha"))), (a + b + c + d) / 4, atol=1e-6
    )
    stack, header = Dataset(str(tmp_path / "out"), "mha").read_data("InferenceStack", "P000")
    assert list(stack.shape) == [4, 7, 5, 4] and int(float(header[MEMBERS_ATTRIBUTE])) == 4
    np.testing.assert_allclose(stack[3], d, atol=1e-6)


def test_fields_average_into_a_transform_file_and_stack_their_components(tmp_path: Path) -> None:
    """Two displacement fields written as ITK transform files: the output is their mean, a transform SimpleITK reads;
    the stack holds six channels, two members of three."""
    rng = np.random.default_rng(1)
    fields = [rng.normal(size=(6, 5, 4, 3)) for _ in range(2)]
    paths = []
    for index, values in enumerate(fields):
        image = sitk.GetImageFromArray(values, isVector=True)
        image.SetSpacing((1.5, 1.0, 2.0))
        path = tmp_path / f"r{index}" / "P000" / "Transform.h5"
        path.parent.mkdir(parents=True)
        sitk.WriteTransform(sitk.DisplacementFieldTransform(image), str(path))
        paths.append(path)

    ensemble.combine(
        paths,
        "Mean",
        tmp_path / "out" / "P000" / "Transform.h5",
        "itktransform",
        tmp_path / "out" / "P000" / "InferenceStack.mha",
    )

    mean = sitk.DisplacementFieldTransform(sitk.ReadTransform(str(tmp_path / "out/P000/Transform.h5")))
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(mean.GetDisplacementField()), (fields[0] + fields[1]) / 2, atol=1e-5
    )
    stack, header = Dataset(str(tmp_path / "out"), "mha").read_data("InferenceStack", "P000")
    assert list(stack.shape) == [6, 6, 5, 4] and int(float(header[MEMBERS_ATTRIBUTE])) == 2


def test_an_output_of_several_files_moves_into_place_whole(tmp_path: Path) -> None:
    """A MetaImage output is a header and its data file: both reach the case folder, so the output reads back."""
    rng = np.random.default_rng(2)
    a, b = (rng.normal(size=(7, 5, 4)).astype(np.float32) for _ in range(2))
    sources = [_image(a, tmp_path / "r0" / "Output.mha"), _image(b, tmp_path / "r1" / "Output.mha")]

    ensemble.combine(sources, "Mean", tmp_path / "out" / "P000" / "Output.mhd", "mhd")

    assert sorted(path.suffix for path in (tmp_path / "out" / "P000").iterdir()) == [".mhd", ".raw"]
    written = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "out" / "P000" / "Output.mhd")))
    np.testing.assert_allclose(written, (a + b) / 2, atol=1e-6)


@pytest.mark.parametrize("operator", ["Vote", "Mean"])
def test_label_maps_vote_whatever_the_operator(tmp_path: Path, operator: str) -> None:
    """Label maps (integer voxels) are voted under the operator an app declares for its probabilities too: a mean of
    labels 2 and 5 is no label, and the output keeps the labels' type."""
    labels = [np.full((4, 3, 3), value, dtype=np.uint8) for value in (2, 2, 5)]
    paths = [_image(array, tmp_path / f"r{i}" / "P000" / "Seg.nii.gz") for i, array in enumerate(labels)]
    ensemble.combine(paths, operator, tmp_path / "out" / "P000" / "Seg.nii.gz", "nii.gz")
    image = sitk.ReadImage(str(tmp_path / "out/P000/Seg.nii.gz"))
    assert image.GetPixelID() == sitk.sitkUInt8 and np.all(sitk.GetArrayFromImage(image) == 2)


def test_members_on_two_grids_are_refused(tmp_path: Path) -> None:
    one = _image(np.zeros((4, 3, 3), np.float32), tmp_path / "r0" / "P000" / "Output.mha")
    two = _image(np.zeros((5, 3, 3), np.float32), tmp_path / "r1" / "P000" / "Output.mha")
    with pytest.raises(AppRepositoryError, match="same grid"):
        ensemble.combine([one, two], "Mean", tmp_path / "out" / "P000" / "Output.mha", "mha")


def test_members_with_the_same_shape_on_two_grids_are_refused(tmp_path: Path) -> None:
    """The same shape is not the same grid: a member 100 mm away holds other points, and is not averaged."""
    one = _image(np.zeros((4, 3, 3), np.float32), tmp_path / "r0" / "P000" / "Output.mha")
    two = _image(np.zeros((4, 3, 3), np.float32), tmp_path / "r1" / "P000" / "Output.mha")
    moved = sitk.ReadImage(str(two))
    moved.SetOrigin((103.0, -2.0, 1.0))
    sitk.WriteImage(moved, str(two))
    with pytest.raises(AppRepositoryError, match="another grid"):
        ensemble.combine([one, two], "Mean", tmp_path / "out" / "P000" / "Output.mha", "mha")


def test_a_store_whose_folder_has_no_suffix_is_read_as_a_store(tmp_path: Path) -> None:
    pytest.importorskip("zarr")
    Dataset(str(tmp_path), "omezarr").write("CT", "P000", sitk.Image([5, 4, 3], sitk.sitkInt16) + 7)
    store = (tmp_path / "P000" / "CT.ome.zarr").rename(tmp_path / "P000" / "CT")
    dataset, group, case = ensemble.entry_of(store)
    assert np.all(dataset.read_data(group, case)[0] == 7)


def test_a_store_and_a_stack_of_another_format_share_a_case_folder(tmp_path: Path) -> None:
    """An OME-Zarr output beside its MetaImage stack, as an app that names its stack ``:mha`` leaves them under
    ``--output-format omezarr``: each file is read in its own format, and the members are the stacks'."""
    pytest.importorskip("zarr")
    values = {"A": (1.0, 2.0), "B": (3.0, 6.0)}

    class App:
        def __init__(self, name: str) -> None:
            self.name = name

        def infer(self, output: Path, **_: object) -> None:
            case = output / "App" / "Output" / "P000"
            members = np.stack([np.full((4, 3, 3), value, np.float32) for value in values[self.name]], -1)
            _image(members, case / "InferenceStack.mha", vector=True)
            image = _image(members.mean(-1), tmp_path / f"{self.name}.mha")
            Dataset(str(case.parent), "omezarr").write("Output", "P000", sitk.ReadImage(str(image)))

    ct = _image(np.zeros((4, 3, 3), np.float32), tmp_path / "ct.mha")
    out = tmp_path / "out"
    ensemble.infer_references(["A", "B"], App, out, "Mean", True, lambda _: None, inputs=[[ct]])

    case = out / "Output" / "P000"
    assert sorted(path.name for path in case.iterdir()) == ["InferenceStack.ome.zarr", "Output.ome.zarr"]
    for name, expected in {"Output": [3.0], "InferenceStack": [1.0, 2.0, 3.0, 6.0]}.items():
        dataset, group, held = ensemble.entry_of(case / f"{name}.ome.zarr")
        np.testing.assert_allclose(dataset.read_data(group, held)[0].mean((1, 2, 3)), expected)


@pytest.mark.parametrize("stack_token", ["mha", "h5"])
def test_an_hdf5_output_is_combined_into_one_store(tmp_path: Path, stack_token: str) -> None:
    """``--output-format h5``: a member's run writes one store of every case, its stacks in it or beside it; so does the
    ensemble, whose store keeps the cases it held."""
    pytest.importorskip("h5py")
    values = {"A": (1.0, 2.0), "B": (3.0, 6.0)}
    grid = Attribute({"Origin": np.zeros(3), "Spacing": np.ones(3), "Direction": np.eye(3).ravel()})
    counted = Attribute(grid)
    counted[MEMBERS_ATTRIBUTE] = 2

    class App:
        def __init__(self, name: str) -> None:
            self.name = name

        def infer(self, output: Path, **_: object) -> None:
            root = output / "App" / "Output"
            for index, case in enumerate(("P000", "P001")):
                members = np.stack([np.full((4, 3, 3), value + index, np.float32) for value in values[self.name]])
                Dataset(root, "h5").write("sCT", case, members.mean(0, keepdims=True), grid)
                Dataset(root, stack_token).write("InferenceStack", case, members, counted)

    out = tmp_path / "out"
    Dataset(out / "Output", "h5").write("sCT", "earlier", np.zeros((1, 4, 3, 3), np.float32), Attribute())
    inputs = [[_image(np.zeros((4, 3, 3), np.float32), tmp_path / f"{name}.mha") for name in "ab"]]
    ensemble.infer_references(["A", "B"], App, out, "Mean", True, lambda _: None, inputs=inputs)

    written = Dataset(out / "Output", "h5")
    assert written.get_names("sCT") == ["P000", "P001", "earlier"]
    for index, case in enumerate(("P000", "P001")):
        np.testing.assert_allclose(written.read_data("sCT", case)[0], 3.0 + index)
        stack, header = Dataset(out / "Output", "mha").read_data("InferenceStack", case)
        assert int(float(header[MEMBERS_ATTRIBUTE])) == 4
        np.testing.assert_allclose(stack[:, 0, 0, 0], np.array([1.0, 2.0, 3.0, 6.0]) + index)


def test_an_ensemble_whose_runs_wrote_nothing_it_reads_is_refused(tmp_path: Path) -> None:
    given: dict[str, list] = {}

    class App:
        def __init__(self, name: str) -> None:
            self.name = name

        def infer(self, inputs: list, output: Path, **_: object) -> None:
            given[self.name] = inputs
            _image(np.zeros((4, 3, 3), np.float32), output / "App" / "Nested" / "Output" / "P000" / "sCT.mha")

    ct = _image(np.zeros((4, 3, 3), np.float32), tmp_path / "ct.mha")
    with pytest.raises(AppRepositoryError, match="wrote no output to combine"):
        ensemble.infer_references(
            ["A", "B"], App, tmp_path / "out", "Mean", False, lambda _: None, {"A": 2, "B": 1}, inputs=[[ct], [ct]]
        )
    assert given == {"A": [[ct], [ct]], "B": [[ct]]}


def test_a_run_hands_over_its_stack_where_it_wrote_one(tmp_path: Path) -> None:
    """members_of: an output and, beside it, a stack: the members are the stack's; without one, the output."""
    case = tmp_path / "run" / "App" / "Output" / "P000"
    _image(np.zeros((4, 3, 3), np.float32), case / "Output.mha")
    alone = tmp_path / "run" / "App" / "Output" / "P001"
    _image(np.zeros((4, 3, 3), np.float32), alone / "Output.mha")
    _image(np.zeros((4, 3, 3, 2), np.float32), case / "InferenceStack.mha", vector=True)

    found = ensemble.members_of(tmp_path / "run")

    assert found[("Output", "P000", "Output")] == (case / "Output.mha", case / "InferenceStack.mha")
    assert found[("Output", "P001", "Output")] == (alone / "Output.mha", alone / "Output.mha")
    # a second output beside the stack: nothing says which of the two the stack's members are
    _image(np.zeros((4, 3, 3), np.float32), case / "Other.mha")
    with pytest.raises(AppRepositoryError, match="2 outputs and one stack"):
        ensemble.members_of(tmp_path / "run")


def test_the_checkpoints_an_app_runs_by_default_are_members(tmp_path: Path) -> None:
    """An app whose config ensembles two checkpoints, run with no -ensemble: each member run still hands over its
    stack, so a vote or a median sees both checkpoints, and the record names them."""
    rng = np.random.default_rng(1)
    members = {name: rng.normal(size=(2, 4, 3, 3)).astype(np.float32) for name in ("A", "B")}

    class App:
        def __init__(self, name: str) -> None:
            self.name = name

        def infer(self, output: Path, uncertainty: bool, **_: object) -> None:
            case = output / "App" / "Output" / "P000"
            _image(members[self.name].mean(0), case / "Output.mha")
            if uncertainty:
                _image(np.moveaxis(members[self.name], 0, -1), case / "InferenceStack.mha", vector=True)

    _image(np.zeros((4, 3, 3), np.float32), tmp_path / "ct.mha")
    out = tmp_path / "out"
    ensemble.infer_references(["A", "B"], App, out, "Median", False, lambda _: None, inputs=[[tmp_path / "ct.mha"]])

    output = sitk.GetArrayFromImage(sitk.ReadImage(str(out / "Output" / "P000" / "Output.mha")))
    np.testing.assert_allclose(output, np.median(np.concatenate(list(members.values())), 0), atol=1e-6)
    journal = [json.loads(line) for line in (out / "konfai-session.jsonl").read_text(encoding="utf-8").splitlines()]
    assert journal[0]["data"]["members"] == ["A [1/2]", "A [2/2]", "B [1/2]", "B [2/2]"]
    assert [entry["type"] for entry in journal[1:]] == ["Image", "Object", "Prediction", "Image"]
    assert journal[3]["data"]["outputs"]["Output"]["path"] == "Output/P000/Output.mha"


def test_a_case_a_member_sets_aside_is_left_out_and_named_once_the_others_are_combined(tmp_path: Path) -> None:
    """Two members over two cases, the second set aside by one of them: the first is combined and written, the second
    left out of every member's combination, and the run then refused naming it."""

    class App:
        def __init__(self, name: str) -> None:
            self.name = name

        def infer(self, output: Path, **_: object) -> None:
            for case in ("P000",) if self.name == "B" else ("P000", "P001"):
                _image(
                    np.full((4, 3, 3), 1.0 if self.name == "A" else 3.0, np.float32),
                    output / "App/Output" / case / "Output.mha",
                )
            if self.name == "B":
                raise CaseReadError.of_prediction(["P001"], 2)

    inputs = [_image(np.zeros((4, 3, 3), np.float32), tmp_path / f"{name}.mha") for name in ("a", "b")]
    out = tmp_path / "out"
    with pytest.raises(CaseReadError, match="have no prediction: P001") as raised:
        ensemble.infer_references(["A", "B"], App, out, "Mean", False, lambda _: None, inputs=[inputs])
    assert "infer" not in [entry.name for entry in raised.traceback]  # the member's run is freed before the next one's

    assert [path.parent.name for path in out.rglob("Output.mha")] == ["P000"]
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk.ReadImage(str(out / "Output/P000/Output.mha"))), 2.0)


def test_a_dicom_output_s_stack_is_a_metaimage() -> None:
    """A DICOM series has no form: its stack is written as MetaImage, with its suffix, not as a bare ``InferenceStack``."""
    assert ensemble.stack_file("") == "InferenceStack.mha"
