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

import errno
import itertools
import json
import os
import shutil
import types
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import konfai_apps.app as app_module
import numpy as np
import pytest
import SimpleITK as sitk
from konfai.utils.dataset import Dataset
from konfai.utils.errors import CaseReadError
from konfai_apps.app_repository import (
    DataEntry,
    LocalAppRepositoryFromDirectory,
    VolumeType,
    _parse_input_default,
    _parse_needs,
    inputs_taken,
)
from konfai_apps.ensemble import infer_references
from konfai_apps.errors import AppMetadataError, AppRepositoryError
from multipart_support import stub_remote_submission


def test_run_distributed_app_uses_requested_workspace_and_restores_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    user_dir = tmp_path / "user"
    run_dir = tmp_path / "workspace"
    user_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(user_dir)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)

    visited: dict[str, Path] = {}

    @app_module.run_distributed_app
    def wrapped(tmp_dir: Path) -> None:
        visited["cwd"] = Path.cwd()
        (Path.cwd() / "result.txt").write_text("ok", encoding="utf-8")

    wrapped(tmp_dir=run_dir)

    assert visited["cwd"] == run_dir
    assert Path.cwd() == user_dir
    assert (run_dir / "result.txt").read_text(encoding="utf-8") == "ok"


def test_an_app_does_not_read_the_model_py_of_the_app_before_it(tmp_path: Path) -> None:
    """Two apps in one process (``needs``), each with a ``model.py``: the second imports its own."""
    import importlib

    @app_module.run_distributed_app
    def run(tmp_dir: Path, name: str, seen: list[str]) -> None:
        Path("model.py").write_text(f"NAME = {name!r}\n")
        importlib.invalidate_caches()
        seen.append(importlib.import_module("model").NAME)

    seen: list[str] = []
    run(tmp_path / "first", "first", seen)
    run(tmp_path / "second", "second", seen)
    assert seen == ["first", "second"]


def test_an_app_run_holds_the_working_directory_against_another_thread(tmp_path: Path) -> None:
    """Two runs on two threads would change the process's working directory under each other: the second is refused,
    and so is a session, while a run nested in the first, on its thread, goes through."""
    import threading

    from konfai.utils.errors import ConfigError

    inside, release, refused = threading.Event(), threading.Event(), []

    @app_module.run_distributed_app
    def nested(tmp_dir: Path) -> None:
        pass

    @app_module.run_distributed_app
    def first(tmp_dir: Path) -> None:
        nested(tmp_dir=tmp_path / "nested")
        inside.set()
        release.wait(30)

    @app_module.run_distributed_app
    def second(tmp_dir: Path) -> None:
        pass

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "nested").mkdir()
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(held=nullcontext, get_needs=dict)  # type: ignore[attr-defined]
    thread = threading.Thread(target=first, kwargs={"tmp_dir": tmp_path / "a"})
    thread.start()
    try:
        assert inside.wait(30)
        for start in (lambda: second(tmp_dir=tmp_path / "b"), lambda: app.session(gpu=[]).__enter__()):
            try:
                start()
            except ConfigError as error:
                refused.append(error)
    finally:
        release.set()
        thread.join(30)
    assert len(refused) == 2
    second(tmp_dir=tmp_path / "b")  # free again once the first returned


def test_run_distributed_app_cleans_auto_created_temporary_workspace(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    user_dir = tmp_path / "user"
    auto_root = tmp_path / "temp_root"
    auto_dir = auto_root / "konfai_test_auto_workspace"
    auto_root.mkdir()
    auto_dir.mkdir(exist_ok=True)
    user_dir.mkdir()
    monkeypatch.chdir(user_dir)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)
    monkeypatch.setattr(app_module.tempfile, "gettempdir", lambda: str(auto_root))
    monkeypatch.setattr(app_module.tempfile, "mkdtemp", lambda prefix: str(auto_dir))

    visited: dict[str, Path] = {}

    @app_module.run_distributed_app
    def wrapped() -> None:
        visited["cwd"] = Path.cwd()
        (Path.cwd() / "result.txt").write_text("ok", encoding="utf-8")

    wrapped()

    assert os.path.normcase(os.path.realpath(visited["cwd"])) == os.path.normcase(os.path.realpath(auto_dir))
    assert Path.cwd() == user_dir
    assert auto_dir.exists() is False


def test_run_distributed_app_removes_auto_created_workspace_when_a_path_does_not_resolve(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    auto_dir = tmp_path / "konfai_test_auto_workspace"
    auto_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)
    monkeypatch.setattr(app_module.tempfile, "mkdtemp", lambda prefix: str(auto_dir))
    # Path.resolve refuses a NUL byte on POSIX and accepts it on Windows: the refusal is staged instead.
    resolve = Path.resolve

    def refusing(self: Path, strict: bool = False) -> Path:
        if self.name == "unresolvable.mha":
            raise ValueError("this path does not resolve")
        return resolve(self, strict)

    monkeypatch.setattr(Path, "resolve", refusing)

    @app_module.run_distributed_app
    def wrapped(inputs: list[list[str]]) -> None:
        raise AssertionError("never reached: the input path does not resolve")

    with pytest.raises(ValueError):
        wrapped(inputs=[["unresolvable.mha"]])

    assert auto_dir.exists() is False


def test_run_distributed_app_restores_cwd_after_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    user_dir = tmp_path / "user"
    run_dir = tmp_path / "workspace"
    user_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(user_dir)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)

    @app_module.run_distributed_app
    def wrapped(tmp_dir: Path) -> None:
        raise KeyboardInterrupt

    with pytest.raises(SystemExit) as excinfo:
        wrapped(tmp_dir=run_dir)

    assert excinfo.value.code == 130
    assert Path.cwd() == user_dir
    assert "Manual interruption" in capsys.readouterr().out


def test_a_refusal_of_the_workflow_an_app_runs_reaches_its_python_caller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An app action runs a KonfAI workflow in process: that workflow's designed refusal reaches the app's
    Python caller as the KonfAIError, not as a SystemExit, and the workspace is still restored."""
    from konfai.evaluator import evaluate
    from konfai.utils.errors import ConfigError

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)

    @app_module.run_distributed_app
    def evaluate_app(tmp_dir: Path) -> None:
        evaluate(evaluations_file="Nope.yml")

    with pytest.raises(ConfigError, match="does not exist"):
        evaluate_app(tmp_dir=tmp_path / "workspace")
    assert Path.cwd() == tmp_path


def test_run_distributed_app_resolves_relative_output_before_chdir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    user_dir = tmp_path / "user"
    run_dir = tmp_path / "workspace"
    user_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(user_dir)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)

    seen: dict[str, Path] = {}

    @app_module.run_distributed_app
    def wrapped(output: Path, tmp_dir: Path) -> None:
        seen["output"] = output
        seen["cwd"] = Path.cwd()
        output.mkdir(parents=True, exist_ok=True)
        (output / "artifact.txt").write_text("ok", encoding="utf-8")

    wrapped(output=Path("Results"), tmp_dir=run_dir)

    assert seen["cwd"] == run_dir
    assert seen["output"] == (user_dir / "Results")
    assert (user_dir / "Results" / "artifact.txt").read_text(encoding="utf-8") == "ok"


def test_run_distributed_app_resolves_relative_inputs_before_chdir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    user_dir = tmp_path / "user"
    run_dir = tmp_path / "workspace"
    user_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(user_dir)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)

    seen: dict[str, object] = {}

    @app_module.run_distributed_app
    def wrapped(inputs: list[list[Path]], mask: list[list[Path]] | None, dataset: Path, tmp_dir: Path) -> None:
        seen["inputs"] = inputs
        seen["mask"] = mask
        seen["dataset"] = dataset

    wrapped(
        inputs=[[Path("a.mha")], [Path("b.mha")]],
        mask=None,
        dataset=Path("Dataset"),
        tmp_dir=run_dir,
    )

    assert seen["inputs"] == [[user_dir / "a.mha"], [user_dir / "b.mha"]]
    assert seen["mask"] is None
    assert seen["dataset"] == user_dir / "Dataset"


def test_run_distributed_app_refuses_an_unknown_keyword(tmp_path: Path) -> None:
    called: list[int] = []

    @app_module.run_distributed_app
    def wrapped(ensemble: int = 0, tmp_dir: Path | None = None) -> None:
        called.append(ensemble)

    with pytest.raises(TypeError, match="ensembel"):
        wrapped(ensembel=5, tmp_dir=tmp_path)
    assert called == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("patient.1.nii.gz", ".nii.gz"),
        ("scan.mha", ".mha"),
        ("a.b.c.nrrd", ".nrrd"),
        ("volume.nii", ".nii"),
    ],
)
def test_storage_form_handles_multi_dot_names(name: str, expected: str) -> None:
    assert app_module.storage_form(Path(name)) == expected


def test_dataset_writer_preserves_registered_extension_for_multidot_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "patient.1.nii.gz").write_bytes(b"volume")
    monkeypatch.chdir(tmp_path)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[data_dir]])

    volume = tmp_path / "Dataset" / "P000" / "Volume_0.nii.gz"
    assert volume.is_symlink() or volume.exists()
    assert Path(os.readlink(volume)).name == "patient.1.nii.gz"


def test_dataset_staging_replaces_its_own_and_is_invisible_to_the_reader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A staging an earlier run left in a caller-owned workspace is konfai-apps' own: the next run
    replaces it, its marker lists as no case, and the cleanup removes it."""
    _write_volume(tmp_path / "input.mha")
    monkeypatch.chdir(tmp_path)
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)

    app._write_inputs_to_dataset([[tmp_path / "input.mha"]])
    app._write_inputs_to_dataset([[tmp_path / "input.mha"]])

    assert Dataset("Dataset", "mha").get_names("Volume_0") == ["P000"]
    app._clear_dataset()
    assert not (tmp_path / "Dataset").exists()


def _refuse_symlinks(monkeypatch: pytest.MonkeyPatch) -> None:
    """What Windows without developer mode answers to ``os.symlink``."""

    def refused(*_args: object, **_kwargs: object) -> None:
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(app_module.os, "symlink", refused)


def test_a_refused_symlink_shares_the_inputs_data_instead_of_copying_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Where symbolic links are refused, an input file and a fine-tune dataset directory are staged
    through hard links: nothing is written twice, and removing the staging leaves the inputs."""
    _refuse_symlinks(monkeypatch)
    volume = tmp_path / "case.mha"
    _write_volume(volume)
    cohort = tmp_path / "cohort"
    (cohort / "P0").mkdir(parents=True)
    _write_volume(cohort / "P0" / "CT.mha")
    monkeypatch.chdir(tmp_path)
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)

    app._write_inputs_to_dataset([[volume]])
    app_module.symlink(cohort, tmp_path / "staged")

    assert (tmp_path / "Dataset" / "P000" / "Volume_0.mha").samefile(volume)
    assert not (tmp_path / "staged").is_symlink()
    assert (tmp_path / "staged" / "P0" / "CT.mha").samefile(cohort / "P0" / "CT.mha")
    app._clear_dataset()
    shutil.rmtree(tmp_path / "staged")
    assert sitk.GetArrayFromImage(sitk.ReadImage(str(volume))).max() == 7
    assert (cohort / "P0" / "CT.mha").is_file()


def test_an_input_that_cannot_be_linked_either_is_copied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Across volumes, or on a filesystem without hard links, the input is copied."""
    _refuse_symlinks(monkeypatch)

    def cross_device(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(app_module.os, "link", cross_device)
    volume = tmp_path / "case.mha"
    volume.write_bytes(b"volume")
    staged = tmp_path / "Dataset" / "P000" / "Volume_0.mha"

    app_module.symlink(volume, staged)

    assert staged.read_bytes() == b"volume"
    assert not staged.samefile(volume)


def _write_volume(path: Path, shape: tuple[int, int, int] = (4, 5, 6), value: int = 7) -> None:
    sitk.WriteImage(sitk.GetImageFromArray(np.full(shape, value, dtype=np.int16)), str(path))


def _app_with_inputs(inputs: dict[str, DataEntry]) -> "app_module.KonfAIApp":
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(  # type: ignore[attr-defined]
        held=nullcontext, get_inputs=lambda: inputs, get_name=lambda: "demo", get_default_tta=lambda: 0
    )
    return app


def test_fill_optional_inputs_generates_declared_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _write_volume(data / "fixed.mha")
    _write_volume(data / "moving.mha", shape=(3, 3, 3))
    monkeypatch.chdir(tmp_path)

    app = _app_with_inputs(
        {
            "Fixed": DataEntry("Fixed", VolumeType.VOLUME, True),
            "Moving": DataEntry("Moving", VolumeType.VOLUME, True),
            "FixedMask": DataEntry("Fixed mask", VolumeType.SEGMENTATION, False, default="ones"),
            "EmptyMask": DataEntry("Empty mask", VolumeType.SEGMENTATION, False, default="zeros"),
        }
    )
    app._write_inputs_to_dataset([[data / "fixed.mha"], [data / "moving.mha"]])
    app._fill_optional_inputs(2)

    case = tmp_path / "Dataset" / "P000"
    fixed_shape = sitk.GetArrayFromImage(sitk.ReadImage(str(case / "Volume_0.mha"))).shape
    # each optional input is synthesised per its declared default, shaped/geo-referenced like Volume_0
    for i, expected in ((2, 1), (3, 0)):
        volume = case / f"Volume_{i}.mha"
        assert volume.exists()
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(volume)))
        assert arr.shape == fixed_shape
        assert np.array_equal(arr, np.full_like(arr, expected))


def test_optional_defaults_leave_out_a_case_whose_header_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # the run sets such a case aside and names it: preparing defaults does not stop the others first
    data = tmp_path / "data"
    data.mkdir()
    _write_volume(data / "a.mha")
    (data / "b.mha").write_bytes(b"ObjectType = Image\nNDims = 3\nElementDataFile = gone.raw\n")
    monkeypatch.chdir(tmp_path)
    app = _app_with_inputs(
        {
            "Image": DataEntry("Image", VolumeType.VOLUME, True),
            "Mask": DataEntry("Mask", VolumeType.SEGMENTATION, False, default="ones"),
        }
    )
    app._write_inputs_to_dataset([[data / "a.mha", data / "b.mha"]])
    app._fill_optional_inputs(1)
    assert (tmp_path / "Dataset" / "P000" / "Volume_1.mha").exists()
    assert not list((tmp_path / "Dataset" / "P001").glob("Volume_1*"))


@pytest.mark.parametrize("value", [None, "ones", "zeros"])
def test_parse_input_default_accepts_known_values(value: str | None) -> None:
    assert _parse_input_default("FixedMask", value) == value


def test_parse_input_default_rejects_unknown_value() -> None:
    with pytest.raises(AppMetadataError, match="default"):
        _parse_input_default("FixedMask", "whole")


def test_parse_input_default_rejects_default_on_required_input() -> None:
    # `default` is optional-input-only (a required input is never auto-filled), so declaring both is a
    # contradiction that _fill_optional_inputs would silently drop: reject it at load time instead.
    with pytest.raises(AppMetadataError, match="only valid for optional inputs"):
        _parse_input_default("Fixed", "ones", required=True)


def test_fill_optional_inputs_leaves_input_without_default_absent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _write_volume(data / "fixed.mha")
    monkeypatch.chdir(tmp_path)

    # An optional input that declares no `default` must NOT be synthesised (it is simply left absent).
    app = _app_with_inputs(
        {
            "Fixed": DataEntry("Fixed", VolumeType.VOLUME, True),
            "Prior": DataEntry("Optional prior", VolumeType.VOLUME, False),
        }
    )
    app._write_inputs_to_dataset([[data / "fixed.mha"]])
    app._fill_optional_inputs(1)

    assert not (tmp_path / "Dataset" / "P000" / "Volume_1.mha").exists()


def test_inputs_in_different_storage_forms_each_resolve_from_their_own_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # A directory dataset's backend is detected from its first case: an OME-Zarr moving staged beside a
    # .mha fixed flipped the one ./Dataset root to OME-Zarr, and Volume_0 stopped resolving ('Group
    # source not found'). Each backend now has its root, and the config reads both.
    from konfai.utils.dataset import Attribute, Dataset
    from konfai.utils.utils import split_path_spec
    from ruamel.yaml import YAML

    data = tmp_path / "data"
    data.mkdir()
    _write_volume(data / "fixed.mha", value=7)
    geometry = Attribute({"Origin": np.zeros(3), "Spacing": np.ones(3), "Direction": np.eye(3).flatten()})
    Dataset(str(data / "stores"), "omezarr").write("moving", "case", np.full((1, 3, 3, 3), 5, np.int16), geometry)
    store = next((data / "stores").rglob("*.ome.zarr"))
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor:\n  Dataset:\n    dataset_filenames:\n    - ./Dataset/:mha\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[data / "fixed.mha"], [store]])
    app._declare_dataset_roots(str(config))

    entries = YAML().load(config)["Predictor"]["Dataset"]["dataset_filenames"]
    assert entries == ["./Dataset/:mha", "./Dataset_omezarr/:omezarr"]
    for entry, group, value in ((entries[0], "Volume_0", 7), (entries[1], "Volume_1", 5)):
        filename, _, file_format = split_path_spec(entry)
        dataset = Dataset(filename, file_format)
        assert dataset.get_names(group) == ["P000"]
        assert np.all(dataset.read_data(group, "P000")[0] == value)


def test_optional_defaults_follow_each_case_into_the_root_of_its_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # One input folder holding a .mha case and an OME-Zarr case stages them in two roots; a default
    # written into ./Dataset alone would leave the OME-Zarr case without it, and the case would drop out.
    from konfai.utils.dataset import Attribute, Dataset

    cases = tmp_path / "cases"
    cases.mkdir()
    _write_volume(cases / "a.mha")
    geometry = Attribute({"Origin": np.zeros(3), "Spacing": np.ones(3), "Direction": np.eye(3).flatten()})
    Dataset(str(tmp_path / "stores"), "omezarr").write("b", "case", np.full((1, 3, 3, 3), 5, np.int16), geometry)
    (tmp_path / "stores" / "case" / "b.ome.zarr").rename(cases / "b.ome.zarr")
    monkeypatch.chdir(tmp_path)

    app = _app_with_inputs(
        {
            "Image": DataEntry("Image", VolumeType.VOLUME, True),
            "Mask": DataEntry("Mask", VolumeType.SEGMENTATION, False, default="ones"),
        }
    )
    app._write_inputs_to_dataset([[cases]])
    app._fill_optional_inputs(1)

    assert Dataset("Dataset", "mha").get_names("Volume_1") == ["P000"]
    assert Dataset("Dataset_omezarr", "omezarr").get_names("Volume_1") == ["P001"]


def test_optional_defaults_of_a_case_read_in_place_land_in_the_dataset_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A case named in the remote manifest has no root of its own: its defaults are sized from the store's
    header, read through the URI, and written into ./Dataset, where the roots meet on the case name."""
    fsspec = pytest.importorskip("fsspec")
    pytest.importorskip("ngff_zarr")
    from konfai.utils.dataset import Attribute, Dataset
    from konfai.utils.dataset.ome_zarr_file import _forget_resolved_paths
    from konfai.utils.ome_zarr import write_ome_zarr

    fs = fsspec.filesystem("memory")
    fs.store.clear()
    fs.pseudo_dirs.clear()
    fs.pseudo_dirs.append("")
    _forget_resolved_paths()
    geometry = Attribute({"Origin": np.zeros(3), "Spacing": np.ones(3), "Direction": np.eye(3).flatten()})
    write_ome_zarr(
        "memory://cohort/x/fused.ome.zarr",
        np.full((1, 3, 4, 5), 5, np.int16),
        spacing=[1.0, 1.0, 1.0],
        origin=[0.0, 0.0, 0.0],
        attributes=dict(geometry),
    )
    monkeypatch.chdir(tmp_path)

    app = _app_with_inputs(
        {
            "Image": DataEntry("Image", VolumeType.VOLUME, True),
            "Mask": DataEntry("Mask", VolumeType.SEGMENTATION, False, default="ones"),
        }
    )
    app._write_inputs_to_dataset([["memory://cohort/x/fused.ome.zarr"]])
    app._fill_optional_inputs(1)

    assert Dataset("Dataset/.konfai-apps-remote.yml", "omezarr").get_names("Volume_0") == ["P000"]
    masks = Dataset("Dataset", "mha")
    assert masks.get_names("Volume_1") == ["P000"]
    assert masks.get_infos("Volume_1", "P000")[0] == [1, 3, 4, 5]


def test_declare_dataset_roots_carries_the_level_and_names_the_remote_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The extra store roots read at the level ./Dataset's entry declares (a default sized at @1 is unreadable
    at @0; a file format has no level), and the remote manifest is one more root, declared like them."""
    from ruamel.yaml import YAML

    config = tmp_path / "Prediction.yml"
    config.write_text(
        "Predictor:\n  Dataset:\n    dataset_filenames:\n    - ./Dataset/:i:omezarr@1\n", encoding="utf-8"
    )
    (tmp_path / "Dataset").mkdir()
    (tmp_path / "Dataset" / ".konfai-apps-remote.yml").write_text(
        "P000:\n  Volume_0: s3://bucket/x.ome.zarr\n", encoding="utf-8"
    )
    (tmp_path / "Dataset_mha").mkdir()
    monkeypatch.chdir(tmp_path)

    app_module.KonfAIApp._declare_dataset_roots(str(config))

    assert YAML().load(config)["Predictor"]["Dataset"]["dataset_filenames"] == [
        "./Dataset/:i:omezarr@1",
        "./Dataset_mha/:i:mha",
        "./Dataset/.konfai-apps-remote.yml:i:omezarr@1",
    ]


def test_run_distributed_app_keeps_a_uri_input_as_it_is(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A URI names a store the core reads in place; resolved as a path it would read '<cwd>/s3:/bucket/...'."""
    user_dir = tmp_path / "user"
    run_dir = tmp_path / "workspace"
    user_dir.mkdir()
    run_dir.mkdir()
    monkeypatch.chdir(user_dir)
    monkeypatch.setattr(app_module, "MinimalLog", nullcontext)
    seen: dict[str, object] = {}

    @app_module.run_distributed_app
    def wrapped(inputs: list[list[Path | str]], tmp_dir: Path) -> None:
        seen["inputs"] = inputs

    wrapped(inputs=[["s3://bucket/x/fused.ome.zarr", "scan.mha"]], tmp_dir=run_dir)

    assert seen["inputs"] == [["s3://bucket/x/fused.ome.zarr", user_dir / "scan.mha"]]


def test_dataset_entry_reads_the_entry_of_any_workflow_section(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An evaluation config declares its entry under ``Evaluator``, a prediction's under ``Predictor``: the token and
    the level of ./Dataset's entry are read wherever the file keeps it."""
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "Evaluation.yml"
    config.write_text("Evaluator:\n  Dataset:\n    dataset_filenames:\n    - ./Dataset/:omezarr@2\n", encoding="utf-8")

    assert app_module.KonfAIApp._dataset_entry(str(config), Path("Dataset")) == ("omezarr", 2)
    assert app_module.KonfAIApp._dataset_entry(str(config), Path("Elsewhere")) == ("mha", 0)


def test_dataset_entry_reads_an_included_dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dataset.yml").write_text("dataset_filenames:\n- ./Dataset/:omezarr@2\n", encoding="utf-8")
    config = tmp_path / "Evaluation.yml"
    config.write_text("Evaluator:\n  Dataset: !include dataset.yml\n", encoding="utf-8")

    assert app_module.KonfAIApp._dataset_entry(str(config), Path("Dataset")) == ("omezarr", 2)


def test_a_default_mask_is_sized_at_the_level_the_evaluation_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``eval`` without --mask writes a mask of ones per case; on a pyramid read at @1 it is the level-1 shape,
    which is why the config is installed before the mask is sized."""
    pytest.importorskip("ngff_zarr")
    from konfai.utils.dataset import Dataset
    from konfai.utils.ome_zarr import write_ome_zarr

    store = tmp_path / "image.ome.zarr"
    write_ome_zarr(
        str(store),
        np.zeros((1, 8, 8, 8), np.float32),
        spacing=[1.0, 1.0, 1.0],
        origin=[0.0, 0.0, 0.0],
        scale_factors=[2],
    )
    monkeypatch.chdir(tmp_path)
    Path("Evaluation.yml").write_text(
        "Evaluator:\n  Dataset:\n    dataset_filenames:\n    - ./Dataset/:omezarr@1\n", encoding="utf-8"
    )
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[store]])

    app._write_mask_or_default(None, "Evaluation.yml")

    assert Dataset("Dataset", "omezarr@1").get_infos("Mask_0", "P000")[0] == [1, 4, 4, 4]


def test_a_default_in_an_extra_root_is_sized_at_the_level_that_root_is_then_read_at(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A pyramid staged beside a flat case lands in ./Dataset_omezarr, declared at ./Dataset's level once the
    defaults are sized: sized before that, its mask was the level-0 shape, and unreadable at @1."""
    pytest.importorskip("ngff_zarr")
    from konfai.utils.dataset import Dataset
    from konfai.utils.ome_zarr import write_ome_zarr
    from ruamel.yaml import YAML

    cases = tmp_path / "cases"
    cases.mkdir()
    _write_volume(cases / "a.mha")
    write_ome_zarr(
        str(cases / "b.ome.zarr"),
        np.zeros((1, 8, 8, 8), np.float32),
        spacing=[1.0, 1.0, 1.0],
        origin=[0.0, 0.0, 0.0],
        scale_factors=[2],
    )
    monkeypatch.chdir(tmp_path)
    Path("Evaluation.yml").write_text(
        "Evaluator:\n  Dataset:\n    dataset_filenames:\n    - ./Dataset/:omezarr@1\n", encoding="utf-8"
    )
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[cases]])

    app._write_mask_or_default(None, "Evaluation.yml")

    assert (
        "./Dataset_omezarr/:omezarr@1"
        in YAML().load(Path("Evaluation.yml"))["Evaluator"]["Dataset"]["dataset_filenames"]
    )
    assert Dataset("Dataset_omezarr", "omezarr@1").get_infos("Mask_0", "P001")[0] == [1, 4, 4, 4]


def test_a_default_of_a_case_read_in_place_is_written_as_the_store_the_config_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every input read in place, the config reading ./Dataset as ':omezarr@1': the default mask is the only thing
    in ./Dataset, so it is written as a store at that level, the one form that token reads."""
    pytest.importorskip("ngff_zarr")
    from konfai.utils.dataset import Dataset
    from konfai.utils.ome_zarr import write_ome_zarr

    store = tmp_path / "image.ome.zarr"
    write_ome_zarr(
        str(store),
        np.zeros((1, 8, 8, 8), np.float32),
        spacing=[1.0, 1.0, 1.0],
        origin=[0.0, 0.0, 0.0],
        scale_factors=[2],
    )
    monkeypatch.chdir(tmp_path)
    Path("Evaluation.yml").write_text(
        "Evaluator:\n  Dataset:\n    dataset_filenames:\n    - ./Dataset/:omezarr@1\n", encoding="utf-8"
    )
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[f"file://{store.as_posix()}"]])

    app._write_mask_or_default(None, "Evaluation.yml")

    assert not (tmp_path / "Dataset" / "P000" / "Volume_0.ome.zarr").exists()
    assert Dataset("Dataset", "omezarr@1").get_infos("Mask_0", "P000")[0] == [1, 4, 4, 4]


def test_write_mask_or_default_reads_header_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    _write_volume(data / "fixed.mha", shape=(4, 5, 6))
    monkeypatch.chdir(tmp_path)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[data / "fixed.mha"]])

    # The default mask must be sized from the header (get_infos), never a full pixel read.
    def _forbid_read_data(*args: object, **kwargs: object) -> None:
        raise AssertionError("default mask must not read the whole volume")

    monkeypatch.setattr(app_module.Dataset, "read_data", _forbid_read_data)
    app._write_mask_or_default(None, "Evaluation.yml")

    mask = tmp_path / "Dataset" / "P000" / "Mask_0.mha"
    assert mask.exists()
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(mask)))
    assert arr.shape == (4, 5, 6)
    assert np.array_equal(arr, np.ones_like(arr))


def test_default_mask_of_a_three_channel_volume_takes_its_grid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A three-channel 3-D prediction against a three-channel reference is an image pair, not a field: the default
    mask is one channel of ones on its grid (a registration's field, beside a fixed image, defers to the image)."""
    data = tmp_path / "data"
    data.mkdir()
    for name in ("pred.mha", "ref.mha"):
        sitk.WriteImage(sitk.GetImageFromArray(np.zeros((4, 5, 6, 3), np.float32), isVector=True), str(data / name))
    monkeypatch.chdir(tmp_path)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[data / "pred.mha"]])
    app._stage_groups([[data / "ref.mha"]], "Reference")
    app._write_mask_or_default(None, "Evaluation.yml")

    mask = sitk.ReadImage(str(tmp_path / "Dataset" / "P000" / "Mask_0.mha"))
    assert mask.GetSize() == (6, 5, 4) and mask.GetNumberOfComponentsPerPixel() == 1


class _FakeSseResponse:
    def __init__(self, lines: list[str], status_code: int = 200) -> None:
        self._lines = lines
        self.status_code = status_code

    def raise_for_status(self) -> None:
        return None

    def iter_lines(self, decode_unicode: bool = False):  # type: ignore[no-untyped-def]
        yield from self._lines

    def __enter__(self) -> "_FakeSseResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _stub_client(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> "app_module.KonfAIAppClient":
    client = app_module.KonfAIAppClient.__new__(app_module.KonfAIAppClient)
    client.remote_server = types.SimpleNamespace(  # type: ignore[attr-defined]
        get_url=lambda: "http://server",
        get_headers=lambda: {},
        verify=True,
    )
    monkeypatch.setattr(app_module.requests, "get", lambda *a, **k: _FakeSseResponse(lines))
    return client


def test_stream_logs_stops_at_the_error_marker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The job's result, not its log, says whether it failed or was refused."""
    client = _stub_client(monkeypatch, ["data: hello", "data: __ERROR__ boom happened", "data: after"])

    client.stream_logs("job123")
    out = capsys.readouterr().out
    assert "hello" in out and "after" not in out


def test_stream_logs_returns_on_done_marker(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client = _stub_client(monkeypatch, ["data: hello", "data: __DONE__"])

    client.stream_logs("job123")

    assert "hello" in capsys.readouterr().out


def _scramble_directory_scans(monkeypatch: pytest.MonkeyPatch, reversed_dir_names: set[str]) -> None:
    """Force `Path.rglob` to enumerate the given directories in reverse name order."""
    original_rglob = Path.rglob

    def scrambled_rglob(self: Path, pattern: str):  # type: ignore[no-untyped-def]
        entries = list(original_rglob(self, pattern))
        return iter(sorted(entries, reverse=self.name in reversed_dir_names))

    monkeypatch.setattr(Path, "rglob", scrambled_rglob)


def _case_name(link: Path) -> str:
    return Path(os.readlink(link)).name.split(".")[0]


def test_list_input_units_returns_directory_scan_in_sorted_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in ("case_b", "case_c", "case_a"):
        (data_dir / f"{name}.nii.gz").write_bytes(b"volume")
    _scramble_directory_scans(monkeypatch, {"data"})

    files = [file for file, _ in app_module.KonfAIApp._list_input_units([data_dir])]

    assert [f.name for f in files] == ["case_a.nii.gz", "case_b.nii.gz", "case_c.nii.gz"]


def test_list_input_units_preserves_explicit_file_order(tmp_path: Path) -> None:
    first = tmp_path / "case_b.nii.gz"
    second = tmp_path / "case_a.nii.gz"
    first.write_bytes(b"volume")
    second.write_bytes(b"volume")

    files = [file for file, _ in app_module.KonfAIApp._list_input_units([first, second])]

    assert files == [first, second]


def test_dataset_writers_pair_cases_by_sorted_name_across_directories(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    preds = tmp_path / "preds"
    refs = tmp_path / "refs"
    masks = tmp_path / "masks"
    for directory in (preds, refs, masks):
        directory.mkdir()
        for name in ("case_b", "case_c", "case_a"):
            (directory / f"{name}.nii.gz").write_bytes(b"volume")
    _scramble_directory_scans(monkeypatch, {"refs", "masks"})
    monkeypatch.chdir(tmp_path)

    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app._write_inputs_to_dataset([[preds]])
    app._stage_groups([[refs]], "Reference")
    app._write_mask_or_default([[masks]], "Evaluation.yml")

    cases = sorted(path for path in (tmp_path / "Dataset").iterdir() if path.is_dir())
    assert [c.name for c in cases] == ["P000", "P001", "P002"]
    assert [_case_name(c / "Volume_0.nii.gz") for c in cases] == ["case_a", "case_b", "case_c"]
    for case in cases:
        assert _case_name(case / "Volume_0.nii.gz") == _case_name(case / "Reference_0.nii.gz")
        assert _case_name(case / "Volume_0.nii.gz") == _case_name(case / "Mask_0.nii.gz")


def test_run_remote_job_encodes_group_boundaries_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    first = tmp_path / "a.nii.gz"
    second = tmp_path / "b.nii.gz"
    first.write_bytes(b"a")
    second.write_bytes(b"b")

    captured = stub_remote_submission(monkeypatch)
    client = captured["client"]

    # Two multi-channel groups of one file each -> "1,1", files sent in order.
    client.infer(inputs=[[first], [second]], output=tmp_path / "out")

    assert captured["data"]["inputs_groups"] == "1,1"
    field_names = [key for key, _ in captured["files"]]
    assert field_names == ["inputs", "inputs"]
    sent_names = [name for _, (name, _handle) in captured["files"]]
    assert sent_names == ["a.nii.gz", "b.nii.gz"]


def test_a_remote_inference_carries_the_need_for_a_field(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The server runs a job in its own environment: a caller that averages or composes the output (an ensemble's
    member, a tile) has the request say so, and only then."""
    from konfai.utils.dataset import DENSE_TRANSFORMS_ENV

    source = tmp_path / "a.nii.gz"
    source.write_bytes(b"a")
    captured = stub_remote_submission(monkeypatch)
    monkeypatch.delenv(DENSE_TRANSFORMS_ENV, raising=False)
    captured["client"].infer(inputs=[[source]], output=tmp_path / "out")
    assert "dense_transforms" not in captured["data"]
    monkeypatch.setenv(DENSE_TRANSFORMS_ENV, "1")
    captured["client"].infer(inputs=[[source]], output=tmp_path / "out")
    assert captured["data"]["dense_transforms"] in ("True", "true", True)


def test_run_remote_job_counts_directory_expansion_in_group_sizes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "cohort"
    data_dir.mkdir()
    (data_dir / "case_a.nii.gz").write_bytes(b"a")
    (data_dir / "case_b.nii.gz").write_bytes(b"b")

    captured = stub_remote_submission(monkeypatch)
    client = captured["client"]

    # A single group holding a directory expands to two files -> "2".
    client.infer(inputs=[[data_dir]], output=tmp_path / "out")

    assert captured["data"]["inputs_groups"] == "2"
    field_names = [key for key, _ in captured["files"]]
    assert field_names == ["inputs", "inputs"]
    sent_names = sorted(name for _, (name, _handle) in captured["files"])
    assert sent_names == ["case_a.nii.gz", "case_b.nii.gz"]


def test_run_remote_job_packs_directory_volume_as_single_unit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    series = tmp_path / "series"
    series.mkdir()
    (series / "s0.dcm").write_bytes(b"")
    (series / "s1.dcm").write_bytes(b"")

    captured = stub_remote_submission(monkeypatch)
    client = captured["client"]

    # A DICOM series directory travels as ONE zipped unit, not two slice files.
    client.infer(inputs=[[series]], output=tmp_path / "out")

    assert captured["data"]["inputs_groups"] == "1"
    sent_names = [name for _, (name, _handle) in captured["files"]]
    assert sent_names == ["unit_0.konfaidir.zip"]


def test_run_remote_job_encodes_gpu_ids_as_csv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    volume = tmp_path / "a.nii.gz"
    volume.write_bytes(b"a")

    captured = stub_remote_submission(monkeypatch)
    client = captured["client"]

    client.infer(inputs=[[volume]], output=tmp_path / "out", gpu=[0, 1])

    # A multi-GPU selection travels as a single CSV field so the server keeps every id.
    assert captured["data"]["gpu"] == "0,1"


def test_run_remote_job_encodes_empty_gpu_selection_as_empty_string(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    volume = tmp_path / "a.nii.gz"
    volume.write_bytes(b"a")

    captured = stub_remote_submission(monkeypatch)
    client = captured["client"]

    client.infer(inputs=[[volume]], output=tmp_path / "out")

    # No explicit GPU selection encodes as an empty string (auto mode on the server).
    assert captured["data"]["gpu"] == ""


def test_run_remote_job_packs_dataset_directory_as_single_zip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import zipfile

    dataset = tmp_path / "cohort"
    (dataset / "P000").mkdir(parents=True)
    (dataset / "P000" / "Volume_0.mha").write_bytes(b"v0")
    (dataset / "P000" / "Volume_1.mha").write_bytes(b"v1")

    captured = stub_remote_submission(monkeypatch)
    captured["client"].fine_tune(dataset=dataset, output=tmp_path / "out")

    # The dataset directory travels as exactly one zip file field, never as text.
    dataset_fields = [entry for field, entry in captured["files"] if field == "dataset"]
    assert len(dataset_fields) == 1
    filename, payload = dataset_fields[0]
    assert filename == "dataset.zip"
    with zipfile.ZipFile(payload) as zf:
        names = set(zf.namelist())
    assert {"P000/Volume_0.mha", "P000/Volume_1.mha"} <= names
    assert "dataset" not in captured["data"]
    assert "inputs_groups" not in captured["data"]


def test_a_caller_owned_workspace_hands_over_the_maps_a_criterion_saves(tmp_path: Path, monkeypatch) -> None:
    # With a caller-owned workspace the metrics go straight to ``output``, but a criterion such as
    # MAESaveMap writes its map at its own ``./Evaluations/...`` path, inside the workspace the caller then
    # deletes (impact-reg-konfai eval did, and its maps never reached the Slicer panel).
    workspace, output = tmp_path / "work", tmp_path / "out"
    saved = workspace / "Evaluations" / "ImpactReg" / "Output" / "P000"
    saved.mkdir(parents=True)
    (saved / "MAE_map.mha").write_bytes(b"map")
    (output / "ImpactReg").mkdir(parents=True)
    (output / "ImpactReg" / "Metric_TRAIN.json").write_text("{}")
    monkeypatch.chdir(workspace)

    app_module.KonfAIApp._collect_result(output, workspace, "Evaluations")

    assert (output / "ImpactReg" / "Output" / "P000" / "MAE_map.mha").read_bytes() == b"map"
    assert (output / "ImpactReg" / "Metric_TRAIN.json").read_text() == "{}"


def test_a_workspace_holding_the_output_is_not_copied_into_itself(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "Evaluations" / "Run").mkdir(parents=True)
    (tmp_path / "Evaluations" / "Run" / "Metric_TRAIN.json").write_text("{}")
    monkeypatch.chdir(tmp_path)

    app_module.KonfAIApp._collect_result(tmp_path / "Evaluations", tmp_path, "Evaluations")
    app_module.KonfAIApp._collect_result(tmp_path / "Evaluations" / "Run", tmp_path, "Evaluations")

    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        "Evaluations/Run/Metric_TRAIN.json"
    ]


def _needed(infer: Callable[[str, list[list[Path]], Path], None]) -> type[app_module.KonfAIApp]:
    """An app another needs, reading a CT and writing a Seg: its infer is ``infer(app_id, inputs, output)``."""

    class Needed(app_module.KonfAIApp):
        def __init__(self, app_id: str, download: bool, force_update: bool) -> None:
            self.app_id = app_id
            self.app_repository = types.SimpleNamespace(
                get_inputs=lambda: {"Volume": DataEntry("CT", VolumeType.VOLUME, True)},
                get_outputs=lambda: {"Segmentation": DataEntry("Seg", VolumeType.SEGMENTATION, True)},
            )

        def infer(self, inputs: list[list[Path]], output: Path, **_: object) -> None:
            infer(self.app_id, inputs, output)

    return Needed


@pytest.mark.parametrize("refused", [False, True])
def test_an_app_runs_the_app_it_needs_first_and_reads_its_output_as_a_group(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, refused: bool
) -> None:
    """``needs: {total: <app>}``: the needed app runs on the same inputs (as many as it declares), and its output
    of each case is staged beside that case's inputs as ``total``, where a stage (``Crop: {source: total}``) reads it.
    A case it sets aside is taken out of the staging, so that the run predicts the others, and its refusal is
    returned."""
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a", "b"):
        _write_volume(data / f"{name}.mha")
    monkeypatch.chdir(tmp_path)
    ran: list[tuple[str, list[list[Path]]]] = []
    refusal = CaseReadError.of_prediction(["P001"], 2)

    def infer(app_id: str, inputs: list[list[Path]], output: Path) -> None:
        ran.append((app_id, inputs))
        for i in range(1 if refused else 2):
            (output / "Run" / f"P00{i}").mkdir(parents=True)
            _write_volume(output / "Run" / f"P00{i}" / "Segmentation.mha", value=i + 1)
            _write_volume(output / "Run" / f"P00{i}" / "Segmentation.z.mha", value=9)  # another output
            _write_volume(output / "Run" / f"P00{i}" / "Other.mha")
        if refused:
            raise refusal

    app = _app_with_inputs({})
    app.app_repository.get_needs = lambda: {"total": "/apps/Total6mm"}  # type: ignore[attr-defined]
    inputs: list[list[Path | str]] = [[data / "a.mha", data / "b.mha"], [data / "a.mha", data / "b.mha"]]
    app._write_inputs_to_dataset(inputs)
    app._name_remote_entry("s3://bucket/P001.ome.zarr", "P001", "Volume_2")  # a store read in place
    monkeypatch.setattr(app_module, "KonfAIApp", _needed(infer))

    assert app._run_needs(inputs, ["P000", "P001"], [], 1, True) is (refusal if refused else None)
    assert refusal.__traceback__ is None  # it would hold the needed app's run, network included, while this one runs
    assert ran == [("/apps/Total6mm", [[data / "a.mha", data / "b.mha"]])]
    staged = [tmp_path / "Dataset" / f"P00{i}" / "total.mha" for i in range(2)]
    assert (sitk.GetArrayFromImage(sitk.ReadImage(str(staged[0]))) == 1).all()
    assert staged[1].exists() is not refused
    assert (tmp_path / "Dataset" / "P001").exists() is not refused  # its inputs too: no case missing its source
    assert ("P001" in app._remote_manifest()) is not refused
    assert (tmp_path / "Dataset" / "P000" / "Volume_0.mha").exists()


def test_two_apps_needed_that_each_set_a_case_aside_are_refused_naming_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "data").mkdir()
    inputs: list[list[Path | str]] = [[tmp_path / "data" / "a.mha", tmp_path / "data" / "b.mha"]]
    for path in inputs[0]:
        _write_volume(Path(path))
    monkeypatch.chdir(tmp_path)

    def infer(app_id: str, inputs: list[list[Path]], output: Path) -> None:
        written, set_aside = ("P001", "P000") if app_id == "/apps/A" else ("P000", "P001")
        (output / "Run" / written).mkdir(parents=True)
        _write_volume(output / "Run" / written / "Segmentation.mha")
        raise CaseReadError.of_prediction([set_aside], 2)

    app = _app_with_inputs({})
    app.app_repository.get_needs = lambda: {"a": "/apps/A", "b": "/apps/B"}  # type: ignore[attr-defined]
    app._write_inputs_to_dataset(inputs)
    (tmp_path / "Needs" / "a" / "Run" / "P000").mkdir(parents=True)  # what an earlier run made of P000
    _write_volume(tmp_path / "Needs" / "a" / "Run" / "P000" / "Segmentation.mha")
    monkeypatch.setattr(app_module, "KonfAIApp", _needed(infer))

    refusal = app._run_needs(inputs, ["P000", "P001"], [], 1, True)

    assert refusal is not None and refusal.cases == ("P000", "P001")
    assert not list((tmp_path / "Dataset" / "P000").glob("a.*"))  # a case set aside is staged nothing


def test_a_run_whose_needed_apps_set_every_case_aside_predicts_nothing_and_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import konfai.predictor

    _write_volume(tmp_path / "a.mha")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "Prediction.yml").write_text("Predictor: {train_name: Run}\n")  # as installed
    app = _app_with_inputs({})
    app.app_repository.install_inference = lambda *_, **__: []  # type: ignore[attr-defined]
    app.app_repository.record = lambda _: {}  # type: ignore[attr-defined]
    monkeypatch.setattr(app, "_run_needs", lambda *_: CaseReadError.of_prediction(["P000"], 1))
    monkeypatch.setattr(app, "_fill_optional_inputs", lambda *_: None)
    monkeypatch.setattr(app, "_declare_dataset_roots", lambda *_: None)
    monkeypatch.setattr(konfai.predictor, "predict", lambda *_, **__: pytest.fail("predicted with no source"))

    with pytest.raises(CaseReadError) as raised:
        app.infer([[tmp_path / "a.mha"]], tmp_path / "Out", tmp_dir=tmp_path / "work", quiet=True)

    assert raised.value.cases == ("P000",)


@pytest.mark.parametrize(("asked", "made"), [(None, 3), (0, 0), (2, 2)])
def test_a_run_that_names_no_copies_makes_the_app_s_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, asked: int | None, made: int
) -> None:
    _write_volume(tmp_path / "a.mha")
    app = _app_with_inputs({})
    app.app_repository.get_default_tta = lambda: 3  # type: ignore[attr-defined]
    monkeypatch.setattr(app, "_run_needs", lambda *_: None)
    copies: list[int] = []

    def install_inference(tta: int, *_, **__) -> list[Path]:
        copies.append(tta)
        raise RuntimeError("installed")

    app.app_repository.install_inference = install_inference  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="installed"):
        app.infer([[tmp_path / "a.mha"]], tmp_path / "Out", tta=asked, tmp_dir=tmp_path / "work", quiet=True)
    assert copies == [made]


def test_a_refused_run_journals_the_records_it_wrote(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import konfai.predictor
    from konfai_apps.interactive import JOURNAL, read_journal

    for name in ("a", "b"):
        _write_volume(tmp_path / f"{name}.mha")
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "Prediction.yml").write_text("Predictor: {train_name: Run}\n")  # as installed
    record = tmp_path / "Prediction.yml"
    record.write_text("Predictor: {}\n")
    app = _app_with_inputs({})
    app.app_repository.install_inference = lambda *_, **__: []  # type: ignore[attr-defined]
    app.app_repository.record = lambda _: {}  # type: ignore[attr-defined]
    monkeypatch.setattr(app, "_run_needs", lambda *_: None)
    monkeypatch.setattr(app, "_fill_optional_inputs", lambda *_: None)
    monkeypatch.setattr(app, "_declare_dataset_roots", lambda *_: None)

    def predict(*_, **__):
        raise CaseReadError.of_prediction(["P001"], 2, [record])

    monkeypatch.setattr(konfai.predictor, "predict", predict)

    with pytest.raises(CaseReadError):
        app.infer([[tmp_path / "a.mha", tmp_path / "b.mha"]], tmp_path / "Out", tmp_dir=tmp_path / "work", quiet=True)

    predictions = [event for event in read_journal(tmp_path / "Out" / JOURNAL) if event["type"] == "Prediction"]
    assert set(predictions[0]["data"]["records"]) == {"Prediction.yml"}  # P000's, written before the refusal


def test_a_run_and_the_apps_it_needs_are_refused_naming_every_case_they_set_aside() -> None:
    refusal = app_module.merged_refusal(
        [CaseReadError.of_prediction(["P001"], 3), None, CaseReadError.of_prediction(["P002", "P001"], 3)]
    )

    assert refusal is not None and refusal.cases == ("P001", "P002")
    assert "2 of 3 case(s) could not be read and have no prediction: P001, P002." in str(refusal)


def test_a_session_hands_the_app_it_needs_its_points_as_a_fiducial_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Points given to a session reach the app it needs as infer takes them: a .fcsv, in LPS."""
    from konfai.utils.dataset.landmarks import read_landmarks

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Needs").mkdir()
    _write_volume(tmp_path / "a.mha")
    _write_volume(tmp_path / "seg.mha", value=3)
    handed: list[object] = []

    class Worker:
        def predict(self, files: list[str]) -> dict[str, Path]:
            handed.extend(read_landmarks(Path(file)) if file.endswith(".fcsv") else Path(file).name for file in files)
            return {"Segmentation": tmp_path / "seg.mha"}

    session = app_module.AppSession.__new__(app_module.AppSession)
    session._caller_dir, session._needed = str(tmp_path), {}
    clicked = (np.array([[1.0, 2.0, 3.0]]), ["positive"])
    values, _ = session._need("total", Worker(), 2, "Segmentation", ["a.mha", clicked])
    assert (values == 3).all() and handed[0] == "a.mha"
    points, kinds = handed[1]  # type: ignore[misc]
    assert points.tolist() == [[1.0, 2.0, 3.0]] and kinds == ["positive"]


def test_a_session_runs_the_app_it_needs_again_on_a_folder_volume_rewritten_in_place(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A folder's own size and time do not follow its files (an OME-Zarr chunk rewritten in place): what the app it
    needs made of it is not kept for the next prediction."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Needs").mkdir()
    (tmp_path / "store.ome.zarr" / "0").mkdir(parents=True)
    _write_volume(tmp_path / "seg.mha")
    ran: list[list[str]] = []

    class Worker:
        def predict(self, files: list[str]) -> dict[str, Path]:
            ran.append(files)
            return {"Segmentation": tmp_path / "seg.mha"}

    session = app_module.AppSession.__new__(app_module.AppSession)
    session._caller_dir, session._needed = str(tmp_path), {}
    for chunk in (b"a", b"b"):
        (tmp_path / "store.ome.zarr" / "0" / "0").write_bytes(chunk)
        session._need("total", Worker(), 1, "Segmentation", ["store.ome.zarr"])

    assert len(ran) == 2


def test_an_app_that_needs_itself_through_another_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A needs B, which needs A: the cycle is named, before a third app is fetched, and nothing is left running."""
    from konfai_apps.errors import AppRepositoryError

    monkeypatch.chdir(tmp_path)

    class Needed(app_module.KonfAIApp):
        def __init__(self, app_id: str, download: bool, force_update: bool) -> None:
            other = "/apps/A" if app_id == "/apps/B" else "/apps/B"
            self.app_repository = types.SimpleNamespace(
                get_needs=lambda: {"back": other}, get_inputs=lambda: {}, get_outputs=lambda: {}
            )

        def infer(self, inputs: list[list[Path]], output: Path, **_: object) -> None:
            self._run_needs(inputs, [], [], 1, True)

    monkeypatch.setattr(app_module, "KonfAIApp", Needed)
    with pytest.raises(AppRepositoryError, match="/apps/B -> /apps/A -> /apps/B"):
        Needed("/apps/A", False, False)._run_needs([[]], [], [], 1, True)
    from konfai_apps.interactive import NEEDS_CHAIN

    assert NEEDS_CHAIN not in os.environ


def test_a_session_whose_needs_meet_an_app_already_run_as_a_need_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A session runs each app it needs in a process of its own, which names the apps run as needs above it: an app
    met again there is a cycle, named before any worker starts."""
    from konfai_apps.errors import AppRepositoryError
    from konfai_apps.interactive import NEEDS_CHAIN

    monkeypatch.chdir(tmp_path)
    # a Hugging Face app's id holds ':' (repo:app): the chain names it whole
    monkeypatch.setenv(NEEDS_CHAIN, json.dumps(["VB/repo:B", "/apps/A"]))
    app = app_module.KonfAIApp.__new__(app_module.KonfAIApp)
    app.app_repository = types.SimpleNamespace(get_needs=lambda: {"back": "VB/repo:B"})  # type: ignore[attr-defined]
    with pytest.raises(AppRepositoryError, match="VB/repo:B -> /apps/A -> VB/repo:B"), app.session(gpu=[]):
        pass


def test_needs_names_a_sibling_by_its_bare_name(tmp_path: Path) -> None:
    repository = LocalAppRepositoryFromDirectory.__new__(LocalAppRepositoryFromDirectory)
    repository._app_directory = tmp_path
    repository._needs = {"total": "Total6mm", "body": "VBoussot/Other:Body", "mask": "/opt/apps/Mask"}

    assert repository.get_needs() == {
        "total": str(tmp_path / "Total6mm"),
        "body": "VBoussot/Other:Body",
        "mask": "/opt/apps/Mask",  # a path, not a sibling's name
    }


@pytest.mark.parametrize("needs", [["total"], {"total": ""}, {"total": 3}])
def test_parse_needs_refuses_what_is_not_a_group_to_app_map(needs: object) -> None:
    with pytest.raises(AppMetadataError, match="'needs' must map each group"):
        _parse_needs(needs)


def test_an_unreadable_header_of_an_earlier_run_does_not_stop_the_listing_of_this_one_s(tmp_path: Path) -> None:
    for path in ("P000/Seg.mha", "P999/Seg.mhd"):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).touch()
    assert app_module.case_volumes(tmp_path, 1) == {"P000": [tmp_path / "P000" / "Seg.mha"]}


def test_a_run_s_volumes_are_its_files_its_stores_whole_and_a_case_held_in_one_file(tmp_path: Path) -> None:
    files = (
        "Out/P000/Seg.mha",
        "Out/P000/P002.mha",
        "Out/P000/Field.ome.zarr/zarr.json",
        "Out/P000/Field.ome.zarr/0/c/0",
    )
    for path in (*files, "Out/P001.h5", "Out/P002/A.hdr", "Out/P002/A.img", "Out/other/P002.nii.gz"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    found = app_module.case_volumes(tmp_path / "Out", 3)
    assert {case: [path.name for path in paths] for case, paths in found.items()} == {
        "P000": ["Field.ome.zarr", "P002.mha", "Seg.mha"],  # an output group named as another case stays its case's
        "P001": ["P001.h5"],
        "P002": ["A.hdr", "P002.nii.gz"],  # an Analyze pair is one volume
    }
    assert app_module.case_volumes(tmp_path / "Out" / "P000", 1)["P000"] == found["P000"]  # a case's own folder
    (tmp_path / "P000" / "P001").mkdir(parents=True)
    (tmp_path / "P000" / "P001" / "Seg.mha").touch()  # an output folder named after a case holds the others'
    assert app_module.case_volumes(tmp_path / "P000", 2) == {
        "P000": [],
        "P001": [tmp_path / "P000" / "P001" / "Seg.mha"],
    }


def test_results_reach_an_output_folder_of_another_user_and_leave_it_its_permissions(
    tmp_path: Path, monkeypatch
) -> None:
    """A folder another user owns takes files, not a mode nor a date."""
    (output := tmp_path / "out").mkdir(mode=0o700)
    (tmp_path / "Predictions" / "Out" / "P000").mkdir(parents=True)
    (tmp_path / "Predictions" / "Out" / "P000" / "a.mha").write_bytes(b"map")
    (tmp_path / "Predictions" / "a.json").write_bytes(b"{}")
    mode = output.stat().st_mode
    monkeypatch.chdir(tmp_path)

    def refused(source, target, **_: object) -> None:
        raise PermissionError(1, "Operation not permitted", str(target))

    monkeypatch.setattr(app_module.shutil, "copystat", refused)
    app_module.KonfAIApp._collect_result(output, None, "Predictions")

    assert (output / "Out" / "P000" / "a.mha").read_bytes() == b"map" and (output / "a.json").read_bytes() == b"{}"
    assert output.stat().st_mode == mode


def test_a_run_is_refused_before_it_starts_when_its_output_or_its_inputs_cannot_serve(
    tmp_path: Path, monkeypatch
) -> None:
    volume = [tmp_path / "a.mha"]
    app = _app_with_inputs(
        {name: DataEntry(name, VolumeType.VOLUME, name != "Mask") for name in ("Fixed", "Moving", "Mask")}
    )
    for given in ([volume * 2], [volume] * 4):
        with pytest.raises(
            AppRepositoryError, match=r"inputs were given, and 'demo' takes Fixed, Moving, Mask \(optional\)"
        ):
            app.infer(given, output=tmp_path / "out")

    client = app_module.KonfAIAppClient.__new__(app_module.KonfAIAppClient)
    runs = [
        lambda output: app.infer([volume] * 2, output=output),
        lambda output: client.infer([volume] * 2, output=output),
        lambda output: infer_references([], None, output, "Mean", False, None, inputs=[volume] * 2),
    ]
    (tmp_path / "file").touch()
    for run in runs:
        with pytest.raises(AppRepositoryError, match="cannot be written to"):
            run(tmp_path / "file")
    monkeypatch.setattr(app_module.os, "access", lambda path, mode: mode == os.W_OK)  # one that cannot be entered
    (tmp_path / "locked").mkdir(mode=0)
    for run, output in itertools.product(runs, (tmp_path / "out", tmp_path / "locked" / "out")):
        with pytest.raises(AppRepositoryError, match="cannot be written to"):
            run(output)
    (tmp_path / "locked").chmod(0o700)


def test_an_ensemble_gives_each_app_the_inputs_it_takes_and_is_refused_before_its_first_run(
    capsys: pytest.CaptureFixture,
) -> None:
    assert inputs_taken({}, 2) == {}
    registration = {"Fixed": True, "Moving": True, "FixedMask": False, "MovingMask": False}
    apps = {"masked": registration, "bare": {"Fixed": True, "Moving": True}, "unknown": {}}
    assert inputs_taken(apps, 4) == {"masked": 4, "bare": 2, "unknown": 4}
    assert capsys.readouterr().out == "[KonfAI-Apps] 'bare' takes the first 2 of the 4 inputs.\n"
    assert inputs_taken(apps, 2) == {"masked": 2, "bare": 2, "unknown": 2}
    with pytest.raises(AppRepositoryError, match="1 inputs were given, and 'masked' takes Fixed"):
        inputs_taken(apps, 1)
    del apps["unknown"]
    with pytest.raises(AppRepositoryError, match="5 inputs were given, and 'masked' takes Fixed"):
        inputs_taken(apps, 5)
    # the inputs are taken in the order declared: one given fills the optional first, not the required second
    with pytest.raises(AppRepositoryError, match=r"1 inputs were given, and 'late' takes Mask \(optional\), Image"):
        inputs_taken({"late": {"Mask": False, "Image": True}}, 1)


def test_a_session_refuses_the_inputs_its_app_does_not_take() -> None:
    session = app_module.AppSession.__new__(app_module.AppSession)
    session._core = types.SimpleNamespace(from_output={"Volume_2": "Mask"})
    session._name = "demo"
    session._declared = {name: DataEntry(name, VolumeType.VOLUME, True) for name in ("Image", "Points", "Previous")}
    for given in (1, 4):  # the last input is read from the output held
        with pytest.raises(AppRepositoryError, match=f"{given} inputs were given, and 'demo' takes Image, Points"):
            session._groups([None] * given, "case")


def test_an_unreachable_server_is_named_in_one_sentence_after_its_error(monkeypatch) -> None:
    monkeypatch.setattr(app_module, "check_server", lambda server: (False, "Connection refused"))
    with pytest.raises(app_module.KonfAIAppClientError, match=r"Connection refused\. Unable to connect"):
        app_module.KonfAIAppClient("demo", None)


def test_a_workspace_copied_inside_itself_is_copied_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    for folder in ("configs", "tuned"):  # tuned: what an earlier run left there
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{folder}.yml").touch()
    app_module._copy_workspace(tmp_path.resolve() / "tuned", lambda file: True)
    copied = sorted(path.relative_to(tmp_path / "tuned").as_posix() for path in (tmp_path / "tuned").rglob("*.yml"))
    assert copied == ["configs/configs.yml", "tuned.yml"]
