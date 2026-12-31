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

import contextlib
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from konfai.utils.runtime import save_weights
from konfai_apps import app_repository as app_repository_module
from konfai_apps.errors import AppMetadataError, AppRepositoryError
from ruamel.yaml import YAML


@pytest.fixture(autouse=True)
def _a_process_that_never_read_the_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Each test runs as a process that has not read the Hub yet, over a Hugging Face cache of its own."""
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    app_repository_module._release_tag.cache_clear()


def test_get_app_repository_info_rejects_missing_required_metadata_keys(tmp_path: Path) -> None:
    app_dir = tmp_path / "broken_app"
    app_dir.mkdir()
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Broken App",
                "short_description": "Missing full description",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AppMetadataError, match=r"Missing keys in app\.json") as refused:
        app_repository_module.get_app_repository_info(str(app_dir), False)
    assert "description" in str(refused.value)


def test_an_app_json_output_names_a_group_its_prediction_writes(tmp_path: Path) -> None:
    """An app.json output is the group its Prediction.yml writes, the file infer names: another name is refused."""
    app_dir = tmp_path / "Seg"
    app_dir.mkdir()
    slot = {"display_name": "Segmentation", "volume_type": "SEGMENTATION", "required": True}
    metadata = {"display_name": "Seg", "description": "d", "short_description": "s", "tta": 0, "mc_dropout": 0}
    (app_dir / "app.json").write_text(json.dumps(metadata | {"outputs": {"Segmentation": slot}}), encoding="utf-8")
    (app_dir / "Prediction.yml").write_text(
        "Predictor:\n  outputs_dataset:\n    Head:\n      OutputDataset:\n        group: Output\n", encoding="utf-8"
    )
    with pytest.raises(
        AppMetadataError, match=r"declares the output\(s\) Segmentation, and its Prediction\.yml writes"
    ):
        app_repository_module.LocalAppRepositoryFromDirectory(tmp_path, "Seg")

    (app_dir / "app.json").write_text(json.dumps(metadata | {"outputs": {"Output": slot}}), encoding="utf-8")
    assert list(app_repository_module.LocalAppRepositoryFromDirectory(tmp_path, "Seg").get_outputs()) == ["Output"]


def test_the_outputs_of_a_prediction_config_that_includes_a_file_are_read_without_it(tmp_path: Path) -> None:
    """A config may name a block another file holds (``!include``, which the app's run reads): its outputs are read
    without that file."""
    config = tmp_path / "Prediction.yml"
    config.write_text(
        "Predictor:\n  Model: !include model.yml\n  outputs_dataset:\n    Head:\n      OutputDataset:\n"
        "        group: Output\n",
        encoding="utf-8",
    )

    assert app_repository_module.written_outputs(config) == {"Output": (str(Path("name", "Dataset")), "mha")}
    # outputs another file holds bind as if written in place, at each level the config guide allows
    (tmp_path / "outputs.yml").write_text("Head:\n  OutputDataset:\n    group: Seg\n", encoding="utf-8")
    (tmp_path / "head.yml").write_text("OutputDataset:\n  group: Seg\n", encoding="utf-8")
    (tmp_path / "output.yml").write_text("group: Seg\n", encoding="utf-8")
    for outputs in (
        "!include outputs.yml",
        "\n    Head: !include head.yml",
        "\n    Head:\n      OutputDataset: !include output.yml",
    ):
        config.write_text(f"Predictor:\n  Model: !include model.yml\n  outputs_dataset: {outputs}\n", encoding="utf-8")
        assert app_repository_module.written_outputs(config) == {"Seg": (str(Path("name", "Dataset")), "mha")}


def test_the_outputs_of_an_included_predictor_are_read_and_a_linked_config_s_includes_beside_the_link(
    tmp_path: Path,
) -> None:
    """The Predictor block may be another file's, as KonfAI reads it; and a config that is a link (a Hugging Face
    snapshot's, to its blob) names its includes beside the link, not the blob."""
    seg = {"Seg": (str(Path("name", "Dataset")), "mha")}
    (tmp_path / "predictor.yml").write_text("outputs_dataset:\n  Head:\n    OutputDataset:\n      group: Seg\n")
    (tmp_path / "Prediction.yml").write_text("Predictor: !include predictor.yml\n", encoding="utf-8")
    assert app_repository_module.written_outputs(tmp_path / "Prediction.yml") == seg

    blobs, snapshot = tmp_path / "blobs", tmp_path / "snapshots" / "rev"
    blobs.mkdir()
    snapshot.mkdir(parents=True)
    (blobs / "a").write_text("Predictor:\n  outputs_dataset: !include outputs.yml\n", encoding="utf-8")
    (blobs / "b").write_text("Head:\n  OutputDataset:\n    group: Seg\n", encoding="utf-8")
    try:  # relative, in the system's separators (a Windows link to "../../blobs/a" opens on nothing), as the Hub's
        (snapshot / "Prediction.yml").symlink_to(Path("..", "..", "blobs", "a"))
        (snapshot / "outputs.yml").symlink_to(Path("..", "..", "blobs", "b"))
    except OSError as error:  # Windows without the privilege to make one: the Hub then copies, no link to follow
        pytest.skip(f"This system makes no symbolic link here: {error}")
    assert app_repository_module.written_outputs(snapshot / "Prediction.yml") == seg


def test_get_app_repository_info_supports_local_directory(tmp_path: Path) -> None:
    app_dir = tmp_path / "demo_app"
    app_dir.mkdir()
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local test app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )

    repo = app_repository_module.get_app_repository_info(str(app_dir), False)

    assert isinstance(repo, app_repository_module.LocalAppRepositoryFromDirectory)
    assert repo.get_display_name() == "Demo App"
    assert repo.get_description() == "Local test app"


def test_a_relative_local_app_path_still_names_the_app_after_a_chdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run chdirs into its workspace before it reads the app's files: './demo_app' then named nothing
    # and the run died on a misleading 'Prediction.yml not found'.
    app_root = tmp_path / "demo_app"
    _write_app_with_requirements(app_root, "")
    (app_root / "Prediction.yml").write_text("Predictor: {}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    repo = app_repository_module.get_app_repository_info("./demo_app", False)

    monkeypatch.chdir(tmp_path.parent)

    assert repo._download("Prediction.yml").is_file()


def test_get_app_repository_info_prefers_windows_local_path_over_hf_identifier(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app_dir = tmp_path / "demo_app"
    app_dir.mkdir()
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local test app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )

    win_path = r"C:\Users\runneradmin\demo_app"

    monkeypatch.setattr(
        app_repository_module, "_resolve_local_app_path", lambda app_id: app_dir if app_id == win_path else None
    )
    monkeypatch.setattr(
        app_repository_module,
        "LocalAppRepositoryFromHF",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Should not resolve Windows local paths as HF repos")
        ),
    )

    repo = app_repository_module.get_app_repository_info(win_path, False)

    assert isinstance(repo, app_repository_module.LocalAppRepositoryFromDirectory)
    assert repo.get_name() == str(app_dir)


def test_local_hf_get_filenames_returns_relative_files_and_ignores_folders(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyFolder:
        def __init__(self, path: str) -> None:
            self.path = path

    class DummyFile:
        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setattr(app_repository_module, "RepoFolder", DummyFolder)
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "_list_repo_tree",
        staticmethod(
            lambda repo_id, app_name: [
                DummyFolder("demo_app/assets"),
                DummyFile("demo_app/app.json"),
                DummyFile("demo_app/Inference.yml"),
                DummyFile("demo_app/assets/preprocess.py"),
            ]
        ),
    )

    filenames = app_repository_module.LocalAppRepositoryFromHF.get_filenames("org/demo", "demo_app", True)

    assert filenames == ["Inference.yml", "app.json", "assets/preprocess.py"]


def test_is_app_repo_requires_root_app_json() -> None:
    assert app_repository_module.is_app_repo(["Inference.yml", "app.json", "weights/model.safetensors"])
    assert not app_repository_module.is_app_repo(["docs/app.json", "Inference.yml"])


@pytest.mark.parametrize(
    ("version", "tags", "expected"),
    [("1.9.0", ["v1.8.6", "v1.9.0"], "v1.9.0"), ("1.9.0", ["v1.8.6"], None), ("1.9.1.dev3+g1234", ["v1.9.1"], None)],
    ids=["tagged", "untagged", "development-build"],
)
def test_an_unpinned_hf_app_takes_the_bundle_tagged_for_this_release(
    monkeypatch: pytest.MonkeyPatch, version: str, tags: list[str], expected: str | None
) -> None:
    """A bundle's configs follow KonfAI, so `main` breaks older releases (batch_size: 0 crashed
    konfai 1.8.5). A release takes the revision tagged with its own version; a development build or a
    repository without that tag keeps `main`, and an explicit @rev always wins."""
    monkeypatch.setattr(app_repository_module.importlib.metadata, "version", lambda name: version)
    refs = SimpleNamespace(tags=[SimpleNamespace(name=tag) for tag in tags])
    monkeypatch.setattr(app_repository_module, "HfApi", lambda: SimpleNamespace(list_repo_refs=lambda repo_id: refs))
    split = app_repository_module.split_repo_reference

    assert split("org/demo") == ("org/demo", expected)
    assert split("org/demo@refs/pr/1") == ("org/demo", "refs/pr/1")


def test_offline_an_unpinned_hf_app_takes_the_release_tag_a_run_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def offline(repo_id: str) -> None:
        raise ConnectionError("offline")

    monkeypatch.setattr(app_repository_module.importlib.metadata, "version", lambda name: "1.9.0")
    monkeypatch.setattr(app_repository_module, "HfApi", lambda: SimpleNamespace(list_repo_refs=offline))
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path))
    split = app_repository_module.split_repo_reference

    assert split("org/demo") == ("org/demo", None)
    app_repository_module._release_tag.cache_clear()  # a new process
    (tmp_path / "models--org--demo" / "refs").mkdir(parents=True)
    (tmp_path / "models--org--demo" / "refs" / "v1.9.0").write_text("0123abcd", encoding="utf-8")
    assert split("org/demo") == ("org/demo", "v1.9.0")


_DEMO_APP_JSON = json.dumps(
    {"display_name": "Demo", "description": "HF test app", "short_description": "Demo", "tta": 0, "mc_dropout": 0}
)
_HUB_FILES = [
    "CBCT/app.json",
    "CBCT/Prediction.yml",
    "MR/app.json",
    "MR/model.safetensors",
    "SAM2.1_Small.pt",
    "docs/a.md",
]


def _demo_hub(hub, files: list[str], cached: list[str]) -> Path:
    """`org/demo` on `hub` holding `files`, its cache holding `cached`; returns the cache's snapshot folder."""
    for name in files:
        (hub.root / "org/demo" / name).parent.mkdir(parents=True, exist_ok=True)
        (hub.root / "org/demo" / name).write_text(
            _DEMO_APP_JSON if name.endswith("app.json") else "x", encoding="utf-8"
        )
    for name in cached:
        hub.fetch("org/demo", name)
    return hub.snapshot("org/demo")


def test_an_hf_catalogue_lists_every_app_of_the_hub_and_downloads_their_files_but_the_checkpoints(hub) -> None:
    """A cache filled by one app's run is not the repository's list: online, every app folder of the Hub is
    listed, and its files but the checkpoints land in the cache the catalogue summaries read."""
    snapshot = _demo_hub(hub, _HUB_FILES, ["CBCT/app.json"])

    assert app_repository_module.get_available_apps_on_hf_repo("org/demo") == ["CBCT", "MR"]
    assert sorted(app_repository_module.get_downloaded_apps_on_hf_repo("org/demo")) == ["CBCT", "MR"]
    assert (snapshot / "MR" / "app.json").is_file() and not (snapshot / "MR" / "model.safetensors").exists()


def test_a_file_of_an_app_is_found_when_the_cache_holds_its_manifest_only(hub) -> None:
    _demo_hub(hub, _HUB_FILES, ["CBCT/app.json"])
    app = app_repository_module.LocalAppRepositoryFromHF("org/demo", "CBCT", False)

    assert (found := app.app_file("Prediction.yml")) is not None and found.is_file()
    assert app.app_file("Evaluation.yml") is None


def test_an_hf_catalog_fetches_the_readme_and_no_file_named_after_it(hub) -> None:
    snapshot = _demo_hub(hub, [*_HUB_FILES, "README.md", "README.md.backup"], [])

    app_repository_module.get_available_apps_on_hf_repo("org/demo")

    assert (snapshot / "README.md").is_file() and not (snapshot / "README.md.backup").exists()


def test_a_repository_that_moved_is_read_again_and_keeps_the_checkpoints_it_did_not_change(hub) -> None:
    """Only the manifests changed: the list follows them, and an app that ran offline keeps its checkpoint."""
    files = ["CT/app.json", "CT/model.safetensors", "CT/small.pt", "MR/app.json", "MR/model.safetensors"]
    old = _demo_hub(hub, files, ["CT/app.json", "MR/app.json"])
    for app in ("CT", "MR"):
        blob = old.parents[1] / "blobs" / f"sha-{app}"
        blob.parent.mkdir(exist_ok=True)
        blob.write_text("x", encoding="utf-8")
        (old / app / "model.safetensors").symlink_to(blob)
        (hub.root / "org/demo" / app / "app.json").write_text('{"legacy": true}', encoding="utf-8")
    (old.parents[1] / "blobs" / "CT-small.pt").write_text("x", encoding="utf-8")  # held by git, not by LFS
    hub.COMMIT = "4567cdef" * 5
    hub.sha256 = {"CT/model.safetensors": "sha-CT", "MR/model.safetensors": "another"}

    assert app_repository_module.get_available_apps_on_hf_repo("org/demo") == []
    new = old.parent / ("4567cdef" * 5)
    assert (new / "CT" / "model.safetensors").exists() and (new / "CT" / "small.pt").exists()
    assert not (new / "MR" / "model.safetensors").exists()


def test_a_current_cache_links_a_checkpoint_it_holds_and_does_not_show(hub) -> None:
    """The cache holds the checkpoint's content but not its link (a link that failed): the listing links it."""
    snapshot = _demo_hub(hub, _HUB_FILES, ["CBCT/app.json", "CBCT/Prediction.yml", "MR/app.json"])
    hub.sha256 = {"MR/model.safetensors": "sha-MR"}
    (snapshot.parents[1] / "blobs").mkdir()
    (snapshot.parents[1] / "blobs" / "sha-MR").write_text("x", encoding="utf-8")

    app_repository_module.get_available_apps_on_hf_repo("org/demo")

    assert (snapshot / "MR" / "model.safetensors").is_file()


def test_a_refresh_cut_short_leaves_the_cache_on_the_commit_it_had(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    """The ref moves to the listed commit once its files are all there: until then, an offline read keeps the old."""
    old = _demo_hub(hub, _HUB_FILES, ["CBCT/app.json", "CBCT/Prediction.yml", "MR/app.json"])
    hub.COMMIT = "4567cdef" * 5
    fetch = hub.fetch

    def cut(repo_id: str, filename: str, revision: str | None = None) -> str:
        if filename == "MR/app.json":  # the last file fetched
            raise OSError("connection lost")
        return fetch(repo_id, filename, revision)

    monkeypatch.setattr(hub, "fetch", cut)
    assert app_repository_module.get_available_apps_on_hf_repo("org/demo") == ["CBCT", "MR"]
    assert (old.parents[1] / "refs" / "main").read_text(encoding="utf-8") == old.name

    monkeypatch.setattr(hub, "fetch", fetch)
    app_repository_module.get_available_apps_on_hf_repo("org/demo")
    assert (old.parents[1] / "refs" / "main").read_text(encoding="utf-8") == hub.COMMIT


@pytest.mark.parametrize("offline", [False, True])
def test_a_legacy_app_is_no_longer_listed_and_still_resolves(
    monkeypatch: pytest.MonkeyPatch, hub, offline: bool
) -> None:
    snapshot = _demo_hub(hub, _HUB_FILES, [])
    assert app_repository_module.get_available_apps_on_hf_repo("org/demo") == ["CBCT", "MR"]  # fills the cache
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_OFFLINE", offline)
    (snapshot / "CBCT" / "app.json").write_text('{"legacy": true}', encoding="utf-8")

    assert app_repository_module.get_available_apps_on_hf_repo("org/demo") == ["MR"]
    assert sorted(app_repository_module.get_downloaded_apps_on_hf_repo("org/demo")) == ["CBCT", "MR"]


@pytest.mark.parametrize(
    "readme, card",
    [
        (
            "---\ntitle: Demo\nshort_description: 3 apps\ntags: [ct]\n---\n# Demo",
            {"title": "Demo", "short_description": "3 apps"},
        ),
        ("# No front matter", {}),
        ("---\ntitle: [\n---\n", {}),
        ("---\njust text\n---\n", {}),
    ],
)
def test_the_card_of_an_hf_repository_is_its_readmes_front_matter(hub, readme: str, card: dict[str, str]) -> None:
    snapshot = _demo_hub(hub, ["CBCT/app.json"], ["CBCT/app.json"])
    assert app_repository_module.get_card_of_hf_repo("org/demo") == {}
    (snapshot / "README.md").write_text(readme, encoding="utf-8")
    assert app_repository_module.get_card_of_hf_repo("org/demo") == card


def test_the_previews_of_an_app_are_the_pictures_its_folder_ships(tmp_path: Path) -> None:
    app = tmp_path / "CT"
    app.mkdir()
    (app / "app.json").write_text(_DEMO_APP_JSON, encoding="utf-8")
    assert app_repository_module.LocalAppRepositoryFromDirectory(tmp_path, "CT").get_previews() == {}
    for name in ("preview.png", "preview.webp", "preview_input.png", "preview.txt"):
        (app / name).write_bytes(b"")
    previews = app_repository_module.LocalAppRepositoryFromDirectory(tmp_path, "CT").get_previews()
    assert {name: path.name for name, path in previews.items()} == {
        "preview": "preview.webp",
        "preview_input": "preview_input.png",
    }


def test_offline_an_hf_catalogue_lists_what_the_cache_holds(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    _demo_hub(hub, _HUB_FILES, ["CBCT/app.json"])
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_OFFLINE", True)

    assert app_repository_module.get_available_apps_on_hf_repo("org/demo") == ["CBCT"]
    with pytest.raises(AppRepositoryError, match="nothing is cached"):
        app_repository_module.get_available_apps_on_hf_repo("org/other")


@pytest.mark.parametrize(
    ("operation", "whole"),
    [
        (lambda repo, out: repo.export_app(out), True),
        (lambda repo, out: repo.download_app(), False),
    ],
    ids=["export_app", "download_app"],
)
def test_a_whole_hf_app_includes_the_files_its_cache_lacks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hub, operation, whole: bool
) -> None:
    """An export takes the whole app, checkpoints included, even when the cache holds only the files an earlier
    resolution fetched. `--download` keeps to the cached files: Slicer passes it on a first run, and the run fetches
    the checkpoints it selected."""
    snapshot = _demo_hub(hub, _HUB_FILES, ["MR/app.json"])
    fetched: list[str] = []

    def download(repo_id: str, filename: str, force_update: bool, app_name=None, listed=None) -> Path:
        fetched.append(filename)
        path = snapshot / filename
        if not path.exists():
            path.write_text("x", encoding="utf-8")
        return path

    monkeypatch.setattr(app_repository_module.LocalAppRepositoryFromHF, "download", staticmethod(download))
    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", False)

    operation(repo, tmp_path / "export")

    assert ("MR/model.safetensors" in fetched) is whole


def test_check_finds_the_weights_a_hub_app_has_not_fetched_yet(hub) -> None:
    from konfai_apps.check import weights_faults

    snapshot = _demo_hub(hub, _HUB_FILES, ["MR/app.json"])
    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", False)

    assert weights_faults(repo, ["model.safetensors"], snapshot / "MR") == ""
    assert weights_faults(repo, ["model", "lost"], snapshot / "MR") == "not in the app: lost"


def test_an_hf_app_names_its_files_relative_to_its_folder(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    """As in a directory app, a file name is relative to the app folder: one that starts like the app's name, or
    a subfolder named like the app, is still read under it."""
    names = ["coarse.safetensors", "coarse/w.safetensors"]
    snapshot = _demo_hub(hub, ["coarse/app.json", *(f"coarse/{name}" for name in names)], ["coarse/app.json"])
    fetched: list[str] = []

    def download(repo_id: str, filename: str, force_update: bool, app_name=None, listed=None) -> Path:
        fetched.append(filename)
        return snapshot / filename

    monkeypatch.setattr(app_repository_module.LocalAppRepositoryFromHF, "download", staticmethod(download))
    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "coarse", False)
    fetched.clear()

    repo._download(names[0])
    repo.download_files(names, False)

    assert fetched == ["coarse/coarse.safetensors", "coarse/coarse.safetensors", "coarse/coarse/w.safetensors"]


def test_a_nested_hf_app_syncs_its_own_folder(hub) -> None:
    snapshot = _demo_hub(hub, ["a/b/app.json", "a/b/z.yml", "a/other.yml"], [])

    app_repository_module.LocalAppRepositoryFromHF("org/demo", "a/b", True)._download("app.json")

    assert (snapshot / "a" / "b" / "z.yml").is_file() and not (snapshot / "a" / "other.yml").exists()


def test_an_hf_app_leaves_what_only_konfai_edge_reads(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    """web/ holds KonfAI Edge's programs, engine and weights, and an export its graphs, as heavy as the weights: listing
    the repository's apps, resolving one and reading its configs fetch none of it. A graph the export's manifest does
    not name is the app's own, and so is every graph beside a manifest that is no export's."""
    edge = ["web/prediction.json", "web/MR_model.bpk", "model.onnx", "model_1.onnx", "model_1.onnx.data"]
    edge = [f"MR/{name}" for name in [*edge, "model.Net.step.onnx"]]
    own = ["MR/manifest.json", "MR/models/prior.onnx", "MR/model_prior.onnx", "CBCT/manifest.json", "CBCT/model.onnx"]
    snapshot = _demo_hub(hub, ["MR/app.json", "CBCT/app.json", *edge, *own], ["MR/app.json"])
    manifest = {"model": "model.onnx", "members": {"b.pt": "model_1"}, "forward": {"graphs": {"Net": "model.Net.step"}}}
    (hub.root / "org/demo/MR/manifest.json").write_text(json.dumps({"konfai_edge_manifest": 1, **manifest}))
    (hub.root / "org/demo/CBCT/manifest.json").write_text(json.dumps({"model": "model.onnx"}))
    download = app_repository_module.LocalAppRepositoryFromHF.download
    fetched: list[str] = []
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "download",
        staticmethod(lambda *args: fetched.append(args[1]) or download(*args)),
    )

    for app in ("MR", "CBCT"):  # each resolved from the Hub first, then listed with the others
        app_repository_module.LocalAppRepositoryFromHF("org/demo", app, True).download_config_file()
        app_repository_module.get_available_apps_on_hf_repo("org/demo", force_update=True)

    assert not set(fetched) & set(edge) and set(own) <= set(fetched)
    assert not [name for name in edge if (snapshot / name).exists()]
    assert all((snapshot / name).is_file() for name in own)


def test_a_local_app_leaves_out_the_graphs_its_app_json_declares_alone(tmp_path: Path) -> None:
    """A folder is the app's author's: the graph beside its export's manifest may be read by its code."""
    app_root = _write_app_with_two_checkpoints(tmp_path, declare=True)
    (app_root / "manifest.json").write_text(json.dumps({"konfai_edge_manifest": 1, "model": "model.onnx"}))
    (app_root / "model.onnx").write_bytes(b"onnx")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    assert {"manifest.json", "model.onnx"} <= {path.name for path in repo.download_config_file()}


@pytest.mark.parametrize("force_update", [False, True])
def test_an_hf_app_is_listed_once_a_resolution_and_never_offline(
    monkeypatch: pytest.MonkeyPatch, hub, force_update: bool
) -> None:
    """The reads of a run share one listing of the Hub, ``force_update`` too (each file it refreshed took its own);
    offline, the cache is all there is and the Hub is not asked."""
    _demo_hub(hub, ["MR/app.json", "MR/params.txt", "MR/model.safetensors", "MR/pre.py"], ["MR/app.json"])
    listed = []
    get_filenames = app_repository_module.LocalAppRepositoryFromHF.get_filenames
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_filenames",
        staticmethod(lambda *a: listed.append(a[2]) or get_filenames(*a)),
    )
    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", force_update)

    for _ in range(2):
        repo.download_config_file()
        repo.download_files(["params.txt", "model.safetensors", "pre.py"], force_update)
    assert listed.count(True) == 1

    listed.clear()
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_OFFLINE", True)
    offline = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", False)
    offline.download_config_file()
    offline.download_files(["params.txt", "model.safetensors", "pre.py"], False)
    assert True not in listed


@pytest.mark.parametrize("force_update", [False, True])
def test_an_hf_app_kept_open_moves_to_another_commit_as_a_whole_a_minute_on(
    monkeypatch: pytest.MonkeyPatch, hub, force_update: bool
) -> None:
    """For a minute its reads are of one commit, whatever moves. Then an app under ``force_update`` follows the Hub,
    and another one the cache, once a reader has refreshed it: it downloads no update unasked."""
    files = ["MR/app.json", "MR/README.md"]
    _demo_hub(hub, files, files)
    now = [0.0]
    monkeypatch.setattr(app_repository_module, "time", SimpleNamespace(time=lambda: now[0]))
    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", force_update)
    first, hub.COMMIT = hub.COMMIT, "4567cdef" * 5
    (hub.root / "org/demo/MR/README.md").write_text("moved", encoding="utf-8")
    manifest = {**json.loads(_DEMO_APP_JSON), "display_name": "Moved"}
    (hub.root / "org/demo/MR/app.json").write_text(json.dumps(manifest), encoding="utf-8")

    def read(seconds: int) -> tuple:
        now[0] += seconds
        repo.download_config_file()
        return repo.get_revision(), repo._download("README.md").read_text(encoding="utf-8"), repo.get_display_name()

    before, after = (first, "x", json.loads(_DEMO_APP_JSON)["display_name"]), (hub.COMMIT, "moved", "Moved")
    assert read(0) == before
    if not force_update:
        assert read(61) == before
        app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", True)
        assert read(0) == before
    assert read(61) == after
    assert repo.get_name() == "org/demo:MR"


def test_every_stage_of_a_pipeline_reads_one_commit(monkeypatch: pytest.MonkeyPatch, hub, tmp_path: Path) -> None:
    import konfai_apps.app as app_module
    from konfai_apps.interactive import journal_run

    _demo_hub(hub, ["MR/app.json"], [])
    now = [0.0]
    monkeypatch.setattr(app_repository_module, "time", SimpleNamespace(time=lambda: now[0]))
    read: list[str | None] = []

    class App(app_module.KonfAIApp):
        def __init__(self) -> None:
            self.app_repository = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", True)

        def infer(self, **kwargs) -> None:
            self.evaluate()
            hub.COMMIT, now[0] = "4567cdef" * 5, 61.0  # the inference lasts, the repository moves
            journal_run(kwargs["output"], {}, kwargs["inputs"], [])  # what a run leaves, and the pipeline reads

        def evaluate(self, *args) -> None:
            with self.app_repository.held():
                read.append(self.app_repository.get_revision())

    (tmp_path / "ct.mha").touch()
    App().pipeline([[tmp_path / "ct.mha"]], [[tmp_path / "ct.mha"]], tmp_path / "out", uncertainty=False, gpu=[])
    assert len(read) == 2 and len(set(read)) == 1


def test_an_hf_app_whose_next_commit_does_not_load_stays_at_its_own(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    _demo_hub(hub, ["MR/app.json"], [])
    now = [0.0]
    monkeypatch.setattr(app_repository_module, "time", SimpleNamespace(time=lambda: now[0]))
    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", True)
    first, hub.COMMIT, now[0] = hub.COMMIT, "4567cdef" * 5, 61.0
    (hub.root / "org/demo/MR/app.json").write_text('{"requirements_no_deps": ["next"]}', encoding="utf-8")

    with pytest.raises(AppMetadataError, match="Missing keys"):
        repo.download_config_file()

    assert "requirements_no_deps" not in repo._manifest
    assert repo.get_revision() == first


def test_an_hf_app_longer_than_a_minute_to_download_opens(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    _demo_hub(hub, ["MR/app.json"], [])
    now = [0.0]
    monkeypatch.setattr(app_repository_module, "time", SimpleNamespace(time=lambda: now[0]))
    fetch = hub.fetch

    def slow(*args) -> str:
        now[0] += 61
        return fetch(*args)

    monkeypatch.setattr(hub, "fetch", slow)

    assert app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", False).get_revision() == hub.COMMIT


def test_an_hf_app_named_at_a_commit_stays_at_it(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    _demo_hub(hub, ["MR/app.json"], [])
    now = [0.0]
    monkeypatch.setattr(app_repository_module, "time", SimpleNamespace(time=lambda: now[0]))
    first = hub.COMMIT
    repo = app_repository_module.LocalAppRepositoryFromHF(f"org/demo@{first}", "MR", True)
    hub.COMMIT, now[0] = "4567cdef" * 5, 61.0

    repo.download_config_file()

    assert repo.get_revision() == first


def test_a_run_reads_its_app_at_one_commit_however_long_it_takes(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    from konfai_apps import app as app_module

    _demo_hub(hub, ["MR/app.json"], [])
    now = [0.0]
    monkeypatch.setattr(app_repository_module, "time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(app_module, "MinimalLog", contextlib.nullcontext)
    first = hub.COMMIT

    class App:
        app_repository = app_repository_module.LocalAppRepositoryFromHF("org/demo", "MR", True)

        @app_module.run_distributed_app
        def infer(self, tmp_dir: Path | None = None) -> None:
            hub.COMMIT, now[0] = "4567cdef" * 5, 61.0
            self.app_repository.download_config_file()
            assert self.app_repository.get_revision() == first

    App().infer()

    App.app_repository.download_config_file()
    assert App.app_repository.get_revision() == hub.COMMIT


def test_an_hf_app_whose_cache_holds_only_its_manifest_still_gives_its_configs(hub) -> None:
    """A catalogue that read ``app.json`` alone left the rest of the app on the Hub: its configs are fetched from
    there, so ``--output-format`` and ``--seed`` find the config they set."""
    _demo_hub(hub, _HUB_FILES, ["CBCT/app.json"])

    configs = app_repository_module.LocalAppRepositoryFromHF("org/demo", "CBCT", False).download_config_file()

    assert sorted(path.name for path in configs) == ["Prediction.yml", "app.json"]


@pytest.mark.parametrize("entry", ["listing", "download"])
def test_a_sync_cut_short_leaves_no_manifest_over_partial_files(
    monkeypatch: pytest.MonkeyPatch, hub, entry: str
) -> None:
    """A cache-first read takes a cached app.json for the whole app: it lands after the files beside it."""
    snapshot = _demo_hub(hub, ["MR/app.json", "MR/z.yml"], [])
    fetch = hub.fetch

    def cut(repo_id: str, filename: str, revision: str | None = None) -> str:
        if filename == "MR/z.yml":
            raise OSError("connection lost")
        return fetch(repo_id, filename, revision)

    monkeypatch.setattr(hub, "fetch", cut)
    with pytest.raises(AppRepositoryError):
        if entry == "listing":
            app_repository_module.get_available_apps_on_hf_repo("org/demo")
        else:
            app_repository_module.LocalAppRepositoryFromHF.download("org/demo", "MR/app.json", True)

    assert not (snapshot / "MR" / "app.json").exists()


def test_a_snapshot_the_hub_did_not_complete_moves_no_ref(monkeypatch: pytest.MonkeyPatch, hub) -> None:
    """Out of reach once it has listed, the Hub leaves huggingface_hub to answer with what the cache holds of the
    commit: the cache stays on the one it had."""
    old = _demo_hub(hub, ["MR/app.json", "MR/z.yml"], ["MR/app.json", "MR/z.yml"])
    hub.COMMIT = "4567cdef" * 5
    fetch = hub.fetch
    monkeypatch.setattr(
        hub, "fetch", lambda repo, name, commit: name.endswith("app.json") and fetch(repo, name, commit)
    )
    monkeypatch.setattr(app_repository_module.LocalAppRepositoryFromHF, "get_filenames", lambda *args: ["z.yml"])

    with pytest.raises(AppRepositoryError, match="did not give"):
        app_repository_module.LocalAppRepositoryFromHF.download("org/demo", "MR/app.json", True)

    assert (old.parents[1] / "refs" / "main").read_text(encoding="utf-8") == old.name
    assert not (hub.snapshot("org/demo") / "MR" / "app.json").exists()


def test_local_hf_download_syncs_non_model_files_for_current_revision(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class DummyFolder:
        def __init__(self, path: str) -> None:
            self.path = path

    class DummyFile:
        def __init__(self, path: str) -> None:
            self.path = path

    snapshot_dir = tmp_path / "snapshot"
    (snapshot_dir / "demo_app").mkdir(parents=True)

    calls: dict[str, object] = {}

    monkeypatch.setattr(app_repository_module, "RepoFolder", DummyFolder)
    monkeypatch.setattr(app_repository_module.shutil, "rmtree", lambda path: calls.setdefault("removed", str(path)))
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "_list_repo_tree",
        staticmethod(
            lambda repo_id, app_name: [
                DummyFile("demo_app/app.json"),
                DummyFile("demo_app/Inference.yml"),
                DummyFolder("demo_app/assets"),
                DummyFile("demo_app/assets/preprocess.py"),
                DummyFile("demo_app/model.safetensors"),
                DummyFolder("demo_app/web"),
                DummyFile("demo_app/web/prediction.json"),
                DummyFile("demo_app/web/demo_app_model.bpk"),
            ]
        ),
    )

    def fake_snapshot_download(**kwargs):
        calls.setdefault("snapshot", []).append(kwargs)
        for name in kwargs["allow_patterns"]:
            (snapshot_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot_dir / name).touch()
        return str(snapshot_dir)

    monkeypatch.setattr(app_repository_module, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(
        app_repository_module, "_commit_of", lambda repo_id, revision: {"refs/pr/1": "4567cdef"}[revision]
    )
    monkeypatch.setattr(app_repository_module.constants, "HF_HUB_CACHE", str(tmp_path / "cache"))

    result = app_repository_module.LocalAppRepositoryFromHF.download(
        "org/demo@refs/pr/1",
        "demo_app/Inference.yml",
        True,
    )

    assert result == snapshot_dir / "demo_app" / "Inference.yml"
    assert "removed" not in calls
    assert calls["snapshot"] == [
        {
            "repo_id": "org/demo",
            "repo_type": "model",
            "revision": "4567cdef",
            "allow_patterns": patterns,
        }
        for patterns in (["demo_app/Inference.yml", "demo_app/assets/preprocess.py"], ["demo_app/app.json"])
    ]
    assert (tmp_path / "cache/models--org--demo/refs/refs/pr/1").read_text() == "4567cdef"


def test_local_hf_initial_model_availability_comes_from_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app_json = tmp_path / "app.json"
    app_json.write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "HF test app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["model.safetensors"],
            }
        ),
        encoding="utf-8",
    )
    inference_yml = tmp_path / "Inference.yml"
    inference_yml.write_text("Predictor: {}\n", encoding="utf-8")

    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_filenames",
        staticmethod(lambda repo_id, app_name, force_update: ["Inference.yml", "app.json", "model.safetensors"]),
    )
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_cached_filenames",
        staticmethod(lambda repo_id, app_name: ["Inference.yml", "app.json"]),
    )

    def fake_download(repo_id: str, filename: str, force_update: bool, app_name=None, listed=None) -> Path:
        if filename.endswith("app.json"):
            return app_json
        if filename.endswith("Inference.yml"):
            return inference_yml
        return tmp_path / Path(filename).name

    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "download",
        staticmethod(fake_download),
    )

    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "demo_app", True)

    assert repo.get_checkpoints_name() == ["model.safetensors"]
    assert repo.get_checkpoints_name_available() == []


@pytest.mark.parametrize(
    ("declared", "files", "available"),
    [
        ("model.safetensors", ["weights/model.safetensors"], ["model.safetensors"]),
        ("model.pt", ["model.pt"], ["model.pt"]),  # a bundle exported before safetensors
    ],
)
def test_local_hf_nested_cached_model_is_reported_available(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    declared: str,
    files: list[str],
    available: list[str],
) -> None:
    app_json = tmp_path / "app.json"
    app_json.write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "HF test app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
                "models": [declared],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_filenames",
        staticmethod(lambda repo_id, app_name, force_update: ["Inference.yml", "app.json", *files]),
    )
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_cached_filenames",
        staticmethod(lambda repo_id, app_name: ["Inference.yml", "app.json", *files]),
    )
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "download",
        staticmethod(lambda repo_id, filename, force_update, app_name=None, listed=None: app_json),
    )

    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "demo_app", True)

    assert repo.get_checkpoints_name_available() == available


def test_local_hf_download_inference_refreshes_selected_remote_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    app_json = tmp_path / "app.json"
    app_json.write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "HF test app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["CV_0.safetensors"],
            }
        ),
        encoding="utf-8",
    )
    inference_yml = tmp_path / "Inference.yml"
    inference_yml.write_text("Predictor: {}\n", encoding="utf-8")

    get_filenames_calls: list[bool] = []

    def fake_get_filenames(repo_id: str, app_name: str, force_update: bool) -> list[str]:
        get_filenames_calls.append(force_update)
        if force_update:
            return ["CV_0.safetensors", "Inference.yml", "app.json"]
        return ["Inference.yml", "app.json"]

    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_filenames",
        staticmethod(fake_get_filenames),
    )
    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "get_cached_filenames",
        staticmethod(lambda repo_id, app_name: ["Inference.yml", "app.json"]),
    )

    def fake_download(repo_id: str, filename: str, force_update: bool, app_name=None, listed=None) -> Path:
        if filename.endswith("app.json"):
            return app_json
        if filename.endswith("Inference.yml"):
            return inference_yml
        return tmp_path / Path(filename).name

    monkeypatch.setattr(
        app_repository_module.LocalAppRepositoryFromHF,
        "download",
        staticmethod(fake_download),
    )

    repo = app_repository_module.LocalAppRepositoryFromHF("org/demo", "demo_app", False)

    models_path, prediction_path, codes_path = repo.download_inference(1, ["CV_0"], "Inference.yml")

    assert models_path == [tmp_path / "CV_0.safetensors"]
    assert prediction_path == inference_yml
    # download_inference must stage every non-model bundle file (so assets like elastix parameter maps
    # are available in the run workspace, as the apps docs promise).
    assert codes_path == [("Inference.yml", inference_yml), ("app.json", app_json)]
    assert get_filenames_calls == [True]  # the cache read first, the Hub listed once for the missing model


@pytest.mark.parametrize(
    ("config_batch_size", "forced_batch_size", "batch_size"), [(1, None, 1), (0, None, 0), (0, 4, 4)]
)
def test_local_directory_install_inference_preserves_nested_python_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config_batch_size: int,
    forced_batch_size: int | None,
    batch_size: int,
) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    (app_root / "pkg").mkdir(parents=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local nested app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["model.safetensors"],
            }
        ),
        encoding="utf-8",
    )
    (app_root / "Inference.yml").write_text(
        "Predictor:\n  Dataset:\n    augmentations: {}\n    Patch:\n      patch_size: [1, 1, 1]\n"
        f"    batch_size: {config_batch_size}\n",
        encoding="utf-8",
    )
    (app_root / "model.safetensors").write_text("weights", encoding="utf-8")
    (app_root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (app_root / "pkg" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")

    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    repo.install_inference(
        number_of_augmentation=0,
        number_of_model=1,
        name_of_models=[],
        number_of_mc_dropout=0,
        uncertainty=True,
        prediction_file="Inference.yml",
        forced_batch_size=forced_batch_size,
    )

    assert (workspace / "pkg" / "__init__.py").exists()
    assert (workspace / "pkg" / "helper.py").exists()
    # The app's config decides its batch (0 measures it on the GPU) unless one is forced.
    assert YAML().load(Path("Inference.yml"))["Predictor"]["Dataset"]["batch_size"] == batch_size


def test_local_directory_nested_uncertainty_file_is_detected(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    (app_root / "qa").mkdir(parents=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local nested app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )
    (app_root / "qa" / "Uncertainty.yml").write_text("Predictor: {}\n", encoding="utf-8")

    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    assert repo.has_capabilities() == (False, False, True)


def test_install_evaluation_stages_non_python_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    app_root.mkdir(parents=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local eval app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )
    (app_root / "Evaluation.yml").write_text("Evaluator: {}\n", encoding="utf-8")
    (app_root / "labels.csv").write_text("id,name\n1,liver\n", encoding="utf-8")
    (app_root / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (app_root / "model.safetensors").write_text("weights", encoding="utf-8")

    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    repo.install_evaluation("Evaluation.yml")

    assert (workspace / "Evaluation.yml").exists()
    assert (workspace / "labels.csv").exists()
    assert (workspace / "helper.py").exists()
    assert not (workspace / "model.safetensors").exists()


def test_install_uncertainty_stages_non_python_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    app_root.mkdir(parents=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local uncertainty app",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )
    (app_root / "configs").mkdir()  # nothing else lies there: the install makes the folder
    (app_root / "configs" / "Uncertainty.yml").write_text("Predictor: {}\n", encoding="utf-8")
    (app_root / "lookup.json").write_text("{}\n", encoding="utf-8")
    (app_root / "model.safetensors").write_text("weights", encoding="utf-8")

    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    repo.install_uncertainty("configs/Uncertainty.yml")

    assert (workspace / "configs" / "Uncertainty.yml").exists()
    assert (workspace / "lookup.json").exists()
    assert not (workspace / "model.safetensors").exists()


def _write_two_checkpoint_app(app_root: Path) -> None:
    app_root.mkdir(parents=True, exist_ok=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local app with two checkpoints",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["CV_0.safetensors", "CV_1.safetensors"],
            }
        ),
        encoding="utf-8",
    )
    (app_root / "Config.yml").write_text(
        "Trainer:\n  epochs: 100\n  it_validation: 2500\n  train_name: FT_0\n",
        encoding="utf-8",
    )
    (app_root / "CV_0.safetensors").write_text("weights-0", encoding="utf-8")
    (app_root / "CV_1.safetensors").write_text("weights-1", encoding="utf-8")


def _install_fine_tune(
    app_root: Path,
    workspace: Path,
    name_of_models: list[str],
    overrides: list[str] | None = None,
    batch_size: int | None = None,
) -> list[tuple[str, Path]]:
    workspace.mkdir(parents=True, exist_ok=True)
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    return repo.install_fine_tune(
        config_file="Config.yml",
        path=workspace,
        display_name="Fine Tuned",
        epochs=3,
        it_validation=5,
        name_of_models=name_of_models,
        overrides=overrides,
        batch_size=batch_size,
    )


def test_install_fine_tune_sets_the_epochs_of_an_included_trainer(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    (app_root / "trainer.yml").write_text(
        (app_root / "Config.yml").read_text().replace("Trainer:\n  ", "").replace("\n  ", "\n")
    )
    (app_root / "Config.yml").write_text("Trainer: !include trainer.yml\n", encoding="utf-8")

    _install_fine_tune(app_root, tmp_path / "workspace", [])

    from konfai.utils.config import _load_tree

    trainer = _load_tree(tmp_path / "workspace" / "Config.yml")["Trainer"]
    assert (trainer["epochs"], trainer["it_validation"], trainer["train_name"]) == (3, 5, "FT_0")


def test_install_fine_tune_keeps_the_app_s_own_config_and_the_caller_s(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    config, mine = (app_root / "Config.yml").read_text(encoding="utf-8"), tmp_path / "mine.yml"
    mine.write_text(config, encoding="utf-8")

    with pytest.raises(AppRepositoryError, match="leaves the run's workspace"):
        app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name).install_fine_tune(
            str(mine), tmp_path / "workspace", "FT", 3, 5, []
        )
    with pytest.raises(AppRepositoryError, match="the app's own config"):
        app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name).install_fine_tune(
            "Config.yml", app_root, "FT", 3, 5, []
        )

    assert (app_root / "Config.yml").read_text(encoding="utf-8") == config == mine.read_text(encoding="utf-8")


def test_a_config_is_not_copied_onto_itself(tmp_path: Path) -> None:
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor: {}\n", encoding="utf-8")
    with pytest.raises(AppRepositoryError, match="the app's own config"):
        app_repository_module._copy_config(config, config)
    assert config.read_text(encoding="utf-8") == "Predictor: {}\n"


def test_install_fine_tune_never_falls_back_past_the_first_declared_weights(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    (app_root / "CV_0.safetensors").unlink()
    (app_root / "other.safetensors").write_text("weights", encoding="utf-8")

    with pytest.raises(AppRepositoryError, match="CV_0"):
        _install_fine_tune(app_root, tmp_path / "workspace", [])


def test_install_fine_tune_prefers_safetensors_and_reads_a_pt(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    (app_root / "CV_0.pt").write_text("weights", encoding="utf-8")

    assert [name for name, _ in _install_fine_tune(app_root, tmp_path / "both", [])] == ["CV_0.safetensors"]
    (app_root / "CV_0.safetensors").unlink()
    assert [name for name, _ in _install_fine_tune(app_root, tmp_path / "pt", [])] == ["CV_0.pt"]


def test_install_fine_tune_defaults_to_first_checkpoint(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    workspace = tmp_path / "workspace"

    models = _install_fine_tune(app_root, workspace, [])

    assert [name for name, _ in models] == ["CV_0.safetensors"]
    assert models[0][1] == app_root / "CV_0.safetensors"
    # Shared assets are installed but checkpoints are not copied into the workspace by install.
    assert (workspace / "app.json").exists()
    assert (workspace / "Config.yml").exists()
    assert not (workspace / "CV_0.safetensors").exists()

    metadata = json.loads((workspace / "app.json").read_text(encoding="utf-8"))
    assert metadata["display_name"] == "Fine Tuned"
    assert metadata["models"] == ["CV_0.safetensors"]

    with open(workspace / "Config.yml") as file:
        config = YAML().load(file)
    assert config["Trainer"]["epochs"] == 3
    assert config["Trainer"]["it_validation"] == 5


def test_install_fine_tune_keeps_what_the_app_needs_reachable(tmp_path: Path) -> None:
    """The tuned app is written elsewhere: a need named as a sibling becomes the source app's sibling."""
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    metadata = json.loads((app_root / "app.json").read_text(encoding="utf-8"))
    metadata["needs"] = {"total": "total_app", "other": "org/apps:other_app"}
    (app_root / "app.json").write_text(json.dumps(metadata), encoding="utf-8")
    workspace = tmp_path / "workspace"

    _install_fine_tune(app_root, workspace, [])

    needs = json.loads((workspace / "app.json").read_text(encoding="utf-8"))["needs"]
    assert needs == {"total": str(tmp_path / "repo" / "total_app"), "other": "org/apps:other_app"}


def test_install_fine_tune_applies_model_and_dotted_overrides(tmp_path: Path) -> None:
    """A bare ``--set`` resolves into ``Trainer.Model.<Class>``; a dotted one hits the config root."""
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    # A training config with a model block, so a bare-name override has a Trainer.Model.<Class> to land in.
    (app_root / "Config.yml").write_text(
        "Trainer:\n"
        "  epochs: 100\n"
        "  it_validation: 2500\n"
        "  train_name: FT_0\n"
        "  Model:\n"
        "    classpath: net:UNet\n"
        "    UNet:\n"
        "      iterations: 100\n"
        "  Dataset:\n"
        "    batch_size: 1\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"

    _install_fine_tune(app_root, workspace, [], overrides=["iterations=300", "Trainer.Dataset.batch_size=4"])

    with open(workspace / "Config.yml") as file:
        config = YAML().load(file)
    assert config["Trainer"]["Model"]["UNet"]["iterations"] == 300
    assert config["Trainer"]["Dataset"]["batch_size"] == 4
    # The epochs/it_validation rewrite still applies alongside the overrides.
    assert config["Trainer"]["epochs"] == 3
    assert config["Trainer"]["it_validation"] == 5


def test_install_fine_tune_writes_the_batch_size_beside_epochs(tmp_path: Path) -> None:
    """The batch size is a training knob like epochs, not a model tunable: it is first-class, and it
    lands under Trainer.Dataset where the trainer reads it."""
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    (app_root / "Config.yml").write_text(
        "Trainer:\n  epochs: 100\n  it_validation: 2500\n  train_name: FT_0\n  Dataset:\n    batch_size: 32\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"

    _install_fine_tune(app_root, workspace, [], batch_size=4)

    with open(workspace / "Config.yml") as file:
        config = YAML().load(file)
    assert config["Trainer"]["Dataset"]["batch_size"] == 4


@pytest.mark.parametrize("batch_size", [0, -2])
def test_install_fine_tune_refuses_a_non_positive_batch_size(tmp_path: Path, batch_size: int) -> None:
    """Zero and negative values reach here from the CLI, the remote transport, and the Python API
    alike: refuse before anything is installed, not once the trainer builds its DataLoader."""
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    workspace = tmp_path / "workspace"

    with pytest.raises(AppRepositoryError, match="positive"):
        _install_fine_tune(app_root, workspace, [], batch_size=batch_size)
    assert not workspace.exists() or not any(workspace.iterdir())


def test_install_fine_tune_refuses_a_batch_size_with_no_dataset_block(tmp_path: Path) -> None:
    """A config with no Trainer.Dataset cannot take a batch size: refuse and name the block, instead of
    silently adding a key the trainer never reads."""
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)  # its Config.yml has no Dataset block
    workspace = tmp_path / "workspace"

    with pytest.raises(AppRepositoryError, match=r"Trainer\.Dataset"):
        _install_fine_tune(app_root, workspace, [], batch_size=4)


def test_a_bare_set_name_that_is_not_a_model_parameter_points_at_the_dotted_form(tmp_path: Path) -> None:
    """`--set batch_size=4` failed a real fine-tune with a message that never said which spelling would
    have worked: the error must name the dotted-path form."""
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    (app_root / "Config.yml").write_text(
        "Trainer:\n"
        "  epochs: 100\n"
        "  it_validation: 2500\n"
        "  train_name: FT_0\n"
        "  Model:\n"
        "    classpath: net:UNet\n"
        "    UNet:\n"
        "      iterations: 100\n"
        "  Dataset:\n"
        "    batch_size: 1\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"

    with pytest.raises(AppRepositoryError, match="dotted path"):
        _install_fine_tune(app_root, workspace, [], overrides=["batch_size=4"])


def test_install_fine_tune_selects_requested_checkpoint(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    workspace = tmp_path / "workspace"

    models = _install_fine_tune(app_root, workspace, ["CV_1"])

    assert [name for name, _ in models] == ["CV_1.safetensors"]
    metadata = json.loads((workspace / "app.json").read_text(encoding="utf-8"))
    assert metadata["models"] == ["CV_1.safetensors"]


def test_install_fine_tune_selects_multiple_checkpoints(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    workspace = tmp_path / "workspace"

    models = _install_fine_tune(app_root, workspace, ["CV_0", "CV_1"])

    assert [name for name, _ in models] == ["CV_0.safetensors", "CV_1.safetensors"]
    metadata = json.loads((workspace / "app.json").read_text(encoding="utf-8"))
    assert metadata["models"] == ["CV_0.safetensors", "CV_1.safetensors"]


def test_install_fine_tune_rejects_unknown_checkpoint(tmp_path: Path) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_two_checkpoint_app(app_root)
    workspace = tmp_path / "workspace"

    with pytest.raises(AppRepositoryError):
        _install_fine_tune(app_root, workspace, ["CV_9"])


def _write_app_with_requirements(app_root: Path, requirements: str) -> None:
    app_root.mkdir(parents=True, exist_ok=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Demo App",
                "description": "Local app with requirements",
                "short_description": "Demo",
                "tta": 0,
                "mc_dropout": 0,
            }
        ),
        encoding="utf-8",
    )
    (app_root / "requirements.txt").write_text(requirements, encoding="utf-8")


def test_a_clipped_tta_request_is_said(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # app.json 'tta' caps the copies: every IMPACT-Reg preset declares 0, and '--tta 2' ran none, silently.
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(app_root, "")
    config = tmp_path / "Prediction.yml"
    config.write_text(
        "Predictor:\n  Dataset:\n    augmentations:\n      DataAugmentation_0:\n        nb: 2\n", encoding="utf-8"
    )
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    repo._set_number_of_augmentation(str(config), 2)

    assert "2 test-time augmentation(s) asked, but app 'demo_app' allows 0" in capsys.readouterr().out
    assert YAML().load(config)["Predictor"]["Dataset"]["augmentations"] == {}


def test_a_config_is_edited_in_utf_8_whatever_the_locale(tmp_path: Path) -> None:
    import os
    import subprocess

    _write_app_with_requirements(tmp_path / "repo" / "demo_app", "")
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor:\n  Dataset:  # coupe étudiée\n    batch_size: 1\n", encoding="utf-8")
    edit = (
        "import sys; from pathlib import Path; from konfai_apps.app_repository import LocalAppRepositoryFromDirectory;"
        "LocalAppRepositoryFromDirectory(Path(sys.argv[1]), 'demo_app')"
        "._set_patch_size_and_batch_size(sys.argv[2], batch_size=4)"
    )
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    subprocess.run([sys.executable, "-c", edit, str(tmp_path / "repo"), str(config)], env=env, check=True)
    assert config.read_text(encoding="utf-8").replace("batch_size: 4", "batch_size: 1") == (
        "Predictor:\n  Dataset:  # coupe étudiée\n    batch_size: 1\n"
    )


def _capture_pip(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the pip subprocess by one that records its command and succeeds."""
    captured: list[list[str]] = []

    class _Pip:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            captured.append(command)
            self.stdout: list[str] = []
            self.returncode = 0

        def __enter__(self) -> "_Pip":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(app_repository_module.subprocess, "Popen", _Pip)
    # An environment with pip, whichever one runs the suite (an 'uv venv' has none).
    monkeypatch.setattr(app_repository_module.importlib.util, "find_spec", lambda name: object())
    return captured


def test_install_requirements_runs_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(app_root, "konfai-nonexistent-xyz==1.2.3\n")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    captured = _capture_pip(monkeypatch)

    repo._install_requirements(repo._get_filenames())

    assert len(captured) == 1
    assert captured[0][:5] == [sys.executable, "-m", "pip", "install", "-c"]
    assert captured[0][6:] == ["konfai-nonexistent-xyz==1.2.3"]


def test_a_requirement_of_another_python_is_neither_refused_nor_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(
        app_root, "konfai>=99; python_version < '3.0'\nkonfai-nonexistent-xyz; python_version < '3.0'\n"
    )
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    captured = _capture_pip(monkeypatch)
    repo._install_requirements(repo._get_filenames())
    assert captured == []


def test_install_requirements_go_through_uv_in_an_environment_without_pip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 'uv venv' makes an environment without pip: every preset needing a package failed in it, at its first run.
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(app_root, "konfai-nonexistent-xyz==1.2.3\n")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    for env in ("KONFAI_APPS_INSTALL_REQUIREMENTS", "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.delenv("PIP_NO_INDEX", raising=False)
    captured = _capture_pip(monkeypatch)
    monkeypatch.setattr(app_repository_module.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(app_repository_module.shutil, "which", lambda name: "/bin/uv" if name == "uv" else None)

    repo._install_requirements(repo._get_filenames())

    assert captured[0][:6] == ["/bin/uv", "pip", "install", "--python", sys.executable, "-c"]
    assert captured[0][-1] == "konfai-nonexistent-xyz==1.2.3"

    # A private or offline source set for pip alone: uv would reach another index than the one set.
    monkeypatch.delenv("UV_INDEX_URL", raising=False)
    monkeypatch.setenv("PIP_INDEX_URL", "https://user:token@private.example/simple")
    with pytest.raises(AppRepositoryError, match="does not read PIP_INDEX_URL") as refused:
        app_repository_module._installer()
    assert "token" not in str(refused.value)
    monkeypatch.setenv("UV_INDEX_URL", "https://private.example/simple")  # uv's own setup is the operator's
    assert app_repository_module._installer() == ["/bin/uv", "pip", "install", "--python", sys.executable]

    monkeypatch.setattr(app_repository_module.shutil, "which", lambda name: None)
    with pytest.raises(AppRepositoryError, match="no pip and no uv"):
        repo._install_requirements(repo._get_filenames())


def test_install_requirements_opt_out_is_a_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(app_root, "konfai-nonexistent-xyz==1.2.3\n")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    calls = _capture_pip(monkeypatch)

    repo._install_requirements(repo._get_filenames())

    assert calls == []


def test_install_requirements_skips_protected_and_non_pep508_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(
        app_root,
        "\n".join(
            [
                "# comment line",
                "-r other-requirements.txt",
                "--extra-index-url https://example.com/simple",
                "git+https://github.com/foo/bar.git#egg=bar",
                "torch==1.0.0",
                "konfai>=0.0",
                "konfai-nonexistent-xyz==1.2.3",
            ]
        )
        + "\n",
    )
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    captured = _capture_pip(monkeypatch)

    repo._install_requirements(repo._get_filenames())

    assert len(captured) == 1
    cmd = captured[0]
    assert cmd[6:] == ["konfai-nonexistent-xyz==1.2.3"]
    assert "torch==1.0.0" not in cmd
    assert "konfai>=0.0" not in cmd


def test_install_requirements_installs_a_core_package_the_environment_lacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither konfai nor konfai-apps brings torchvision: an app that names it gets it, beside the torch in place."""
    _write_app_with_requirements(tmp_path / "repo" / "demo_app", "torch>=99\ntorchvision>=0.17\n")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(tmp_path / "repo", "demo_app")
    held = {"torch": "2.9.1", "konfai": "1.9.2"}
    installs: list[tuple] = []
    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    monkeypatch.setattr(app_repository_module, "installed_version", lambda name, absent: held.get(name, absent))
    monkeypatch.setattr(repo, "_pip_install", lambda *given: installs.append(given))

    repo._install_requirements(repo._get_filenames())

    assert installs == [(["torchvision>=0.17"], [], ["konfai==1.9.2", "torch==2.9.1"])]


def test_install_requirements_protects_against_non_canonical_spellings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pip resolves 'konfai_apps' / 'Torch' to the same projects as 'konfai-apps' / 'torch', so the guard
    # must canonicalize (PEP 503) rather than str.lower(): otherwise these spellings slip past and pip
    # would downgrade a protected core package.
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(
        app_root,
        "\n".join(["konfai_apps>=0.0", "Torch==1.0.0", "konfai-nonexistent-xyz==1.2.3"]) + "\n",
    )
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    captured = _capture_pip(monkeypatch)

    repo._install_requirements(repo._get_filenames())

    assert len(captured) == 1
    assert captured[0][6:] == ["konfai-nonexistent-xyz==1.2.3"]


def test_an_app_that_needs_another_konfai_is_refused_with_the_version_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    app_root = tmp_path / "repo" / "demo_app"
    monkeypatch.setattr(app_repository_module.importlib.metadata, "version", lambda name: "1.9.2.dev5")
    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    captured = _capture_pip(monkeypatch)

    # A working tree's build meets the floor of the release it leads to, and a line that is met prints nothing.
    _write_app_with_requirements(app_root, "konfai>=1.9.2\nKonfai_Apps>=1.9.2\n")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    repo._install_requirements(repo._get_filenames())
    assert captured == [] and "Skipping" not in capsys.readouterr().out

    _write_app_with_requirements(app_root, "konfai-apps>=1.9.3\n")
    with pytest.raises(AppRepositoryError, match=r"requires 'konfai-apps>=1\.9\.3', and konfai-apps 1\.9\.2\.dev5"):
        repo._install_requirements(repo._get_filenames())
    assert captured == []


def test_install_requirements_refuses_a_dependency_that_would_replace_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # itk-impact pins torch==2.14.* for its C++ ABI: resolving it next to another torch made pip swap
    # the torch the process had already imported. A real pip run, offline, on a local wheel that pins
    # torch the same way: the constraint on the installed torch turns the swap into a refusal naming it.
    import importlib.metadata
    import zipfile

    pytest.importorskip("pip", reason="a real pip run: an environment without pip installs through uv")
    links = tmp_path / "links"
    links.mkdir()
    with zipfile.ZipFile(links / "konfai_probe_dep-1.0-py3-none-any.whl", "w") as wheel:
        info = "konfai_probe_dep-1.0.dist-info"
        wheel.writestr(
            f"{info}/METADATA",
            "Metadata-Version: 2.1\nName: konfai-probe-dep\nVersion: 1.0\nRequires-Dist: torch==0.0.1\n",
        )
        wheel.writestr(
            f"{info}/WHEEL", "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        wheel.writestr(f"{info}/RECORD", "")
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(app_root, "konfai-probe-dep\n")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(links))
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")

    with pytest.raises(AppRepositoryError) as refusal:
        repo._install_requirements(repo._get_filenames())

    torch_version = importlib.metadata.version("torch")
    assert "konfai-probe-dep 1.0 depends on torch==0.0.1" in str(refusal.value)
    assert f"torch=={torch_version}" in str(refusal.value)
    assert importlib.metadata.version("torch") == torch_version


def _local_repo_with_config(tmp_path: Path, config: str) -> tuple[object, Path]:
    app_root = tmp_path / "repo" / "demo_app"
    app_root.mkdir(parents=True)
    (app_root / "app.json").write_text(
        json.dumps(
            {"display_name": "Demo", "description": "Demo", "short_description": "Demo", "tta": 0, "mc_dropout": 0}
        ),
        encoding="utf-8",
    )
    prediction = app_root / "Prediction.yml"
    prediction.write_text(config, encoding="utf-8")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    return repo, prediction


def test_the_patch_size_hint_reads_an_included_dataset(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, "Predictor:\n  Dataset: !include dataset.yml\n")
    (prediction.parent / "dataset.yml").write_text("Patch:\n  patch_size: [32, 48, 64]\n", encoding="utf-8")

    assert repo.get_patch_size() == [32, 48, 64]


def test_the_prediction_gets_the_cost_app_json_declares_for_its_patch_mode(tmp_path: Path) -> None:
    """Run in tiles, the prediction takes the tiling figures, else the app's own; an explicit value in the config
    stays, and tiling holds nothing else."""
    manifest = {"vram_bytes_per_voxel": 1150, "ram_bytes_per_voxel": 900, "tiling": {"vram_bytes_per_voxel": 620}}
    assert app_repository_module.pass_cost(manifest) == {"vram": 1150.0, "ram": 900.0}
    assert app_repository_module.pass_cost(manifest, tiled=True) == {"vram": 620.0, "ram": 900.0}
    assert app_repository_module.pass_cost({}, tiled=True) == {}
    nulled = {**manifest, "tiling": {"vram_bytes_per_voxel": None}}
    assert app_repository_module.pass_cost(nulled, tiled=True) == {"vram": 1150.0, "ram": 900.0}
    with pytest.raises(AppRepositoryError, match=r"'tiling' in app\.json holds"):
        app_repository_module.pass_cost({"tiling": {"vram": 620}})

    # a Patch without mode runs in tiles; a config that states every default states an unset cost
    for mode, vram, unset in (("resample", 1150, ""), ("tile", 620, "None"), (None, 620, "null")):
        _, prediction = _local_repo_with_config(
            tmp_path / str(mode),
            "Predictor:\n  Dataset:\n    Patch:\n"
            + ("" if mode is None else f"      mode: {mode}\n")
            + (f"      vram_bytes_per_voxel: {unset}\n" if unset else "")
            + "      ram_bytes_per_voxel: 10\n",
        )
        app_json = prediction.with_name("app.json")
        app_json.write_text(json.dumps({**json.loads(app_json.read_text()), **manifest}), encoding="utf-8")
        repo = app_repository_module.LocalAppRepositoryFromDirectory(prediction.parent.parent, prediction.parent.name)
        repo._set_pass_cost(str(prediction))
        patch = YAML().load(prediction.read_text())["Predictor"]["Dataset"]["Patch"]
        assert patch["vram_bytes_per_voxel"] == vram and patch["ram_bytes_per_voxel"] == 10


@pytest.mark.parametrize("tiled", ["Predictor.Dataset.Patch.mode=tile", "patch_mode=tile"])
def test_a_set_that_runs_the_prediction_in_tiles_takes_the_tile_cost_and_an_explicit_one_wins(
    tmp_path: Path, tiled: str
) -> None:
    """The costs follow the patch mode the --set leave, by its path or a name app.json's ``parameters`` gives it, and
    a --set of a cost the config leaves out sets it."""
    _, prediction = _local_repo_with_config(tmp_path, "Predictor:\n  Dataset:\n    Patch:\n      mode: resample\n")
    manifest = {
        "vram_bytes_per_voxel": 1150,
        "ram_bytes_per_voxel": 900,
        "tiling": {"vram_bytes_per_voxel": 620},
        "parameters": {"patch_mode": "Predictor.Dataset.Patch.mode"},
    }
    app_json = prediction.with_name("app.json")
    app_json.write_text(json.dumps({**json.loads(app_json.read_text()), **manifest}), encoding="utf-8")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(prediction.parent.parent, prediction.parent.name)
    overrides = [tiled, "Predictor.Dataset.Patch.ram_bytes_per_voxel=400"]
    repo._set_pass_cost(str(prediction), overrides)  # install_inference's order
    repo._apply_config_overrides(str(prediction), overrides)
    patch = YAML().load(prediction.read_text())["Predictor"]["Dataset"]["Patch"]
    assert patch == {"mode": "tile", "vram_bytes_per_voxel": 620, "ram_bytes_per_voxel": 400}


_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    RegistrationNet:\n"
    "      iterations: 150\n"
    "      learning_rate: 0.2\n"
    "      linear: true\n"
    "      subset_features: []\n"
)


def test_apply_config_overrides_patches_typed_values(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, _CONFIG)
    repo._apply_config_overrides(
        str(prediction),
        [
            "iterations=300",  # bare model-parameter name (the common form)
            "Predictor.Model.RegistrationNet.learning_rate=0.05",  # full dotted path still works
            "linear=false",
            "subset_features=[0, 1, 2]",
        ],
    )
    net = YAML().load(prediction.read_text())["Predictor"]["Model"]["RegistrationNet"]
    assert net["iterations"] == 300 and isinstance(net["iterations"], int)
    assert float(net["learning_rate"]) == 0.05
    assert net["linear"] is False
    assert list(net["subset_features"]) == [0, 1, 2]


def test_apply_config_overrides_keeps_a_bitmask_string_with_leading_zeros(tmp_path: Path) -> None:
    # YAML reads '01' as 1: layers_mask=01 silently selected feature layer 0 instead of layer 1.
    repo, prediction = _local_repo_with_config(tmp_path, _CONFIG + "      layers_mask: '1'\n      name: x\n")
    repo._apply_config_overrides(str(prediction), ["layers_mask=0000001", "name=10", "iterations=0300"])

    net = YAML().load(prediction.read_text())["Predictor"]["Model"]["RegistrationNet"]
    assert net["layers_mask"] == "0000001"
    assert net["name"] == 10  # no text lost: the binder reads it into the parameter's type
    assert net["iterations"] == 300  # an integer key stays an integer


def test_apply_config_overrides_noop_when_empty(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, _CONFIG)
    before = prediction.read_text()
    repo._apply_config_overrides(str(prediction), None)
    repo._apply_config_overrides(str(prediction), [])
    assert prediction.read_text() == before


@pytest.mark.parametrize(
    "override",
    [
        "does_not_exist=1",  # unknown bare model parameter
        "Predictor.Model.RegistrationNet.does_not_exist=1",  # unknown leaf key (dotted)
        "Predictor.Missing.iterations=1",  # unknown intermediate key (dotted)
        "no_equals_sign",  # not NAME=VALUE
    ],
)
def test_apply_config_overrides_rejects_bad_override(tmp_path: Path, override: str) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, _CONFIG)
    with pytest.raises(AppRepositoryError):
        repo._apply_config_overrides(str(prediction), [override])


_MODEL_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    classpath: Model:RegistrationNet\n"
    "    RegistrationNet:\n"
    "      iterations: 150\n"  # int -> tunable
    "      learning_rate: 0.2\n"  # float -> tunable
    "      linear: true\n"  # bool -> tunable
    "      voxel_size: [3.0, 3.0, 3.0]\n"  # list[float] -> tunable
    "      pca: [0]\n"  # list[int] -> tunable
    "      subset_features: []\n"  # empty list -> tunable ("list"; compound name, not locked)
    "      distance: [L1]\n"  # list[str] -> tunable
    "      models: [repo:MIND.pt]\n"  # list[str] -> tunable (feature-model choice)
    "      mode: bilinear\n"  # str -> tunable
    "      num_channels: 1\n"  # int -> tunable (config exposes it; hardcode in Model.py to hide it)
    "      channels: [1, 32, 64]\n"  # list[int] -> tunable (idem: hardcode the architecture to hide it)
    "      layers_mask: [true, false]\n"  # list[bool] -> tunable (which model layers to use)
    "      outputs_criterions: None\n"  # structural -> excluded
    "      disabled_option: None\n"  # KonfAI None string -> kept as written: only structural keys are excluded
    "      optimizer:\n"  # structural nested mapping -> excluded
    "        AdamW: {}\n"
)


# A typed model module: the constructor's annotations ARE the constraint declaration.
# No `from __future__ import annotations`: get_parameters reads runtime annotation objects.
_TYPED_MODEL_PY = (
    "from typing import Annotated, Literal\n"
    "from konfai.utils.config import Choices, Range\n"
    "\n\n"
    "class RegistrationNet:\n"
    "    def __init__(\n"
    "        self,\n"
    "        mode: Literal['Static', 'Jacobian'] = 'Static',\n"
    "        spatial_samples: Annotated[int, Range(0, 100000)] = 0,\n"
    "        ref: Annotated[str, Choices(lambda: ['a:x.pt', 'b:y.pt'])] = '',\n"
    "        note: str = '',\n"
    "    ) -> None:\n"
    "        pass\n"
)

_TYPED_MODEL_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    classpath: Model:RegistrationNet\n"
    "    RegistrationNet:\n"
    "      mode: Jacobian\n"
    "      spatial_samples: 2000\n"
    "      ref: a:x.pt\n"
    "      note: hello\n"
)


def test_get_parameters_values_are_the_clean_model_block(tmp_path: Path) -> None:
    # `values` is the model block minus structural wiring: a JSON-clean tree the CLI edits via --set.
    repo, _prediction = _local_repo_with_config(tmp_path, _MODEL_CONFIG)
    result = repo.get_parameters()

    values = result["values"]
    assert values["iterations"] == 150 and isinstance(values["iterations"], int)
    assert values["voxel_size"] == [3.0, 3.0, 3.0]  # nested list -> plain python
    assert values["mode"] == "bilinear"
    assert values["disabled_option"] == "None"  # generic: no value is filtered, only structural KEYS are
    for structural in ("outputs_criterions", "optimizer"):
        assert structural not in values
    # No typed Model.py present -> constraints degrade to empty (an optional UI hint, never fatal).
    assert result["constraints"] == {}


def test_get_parameters_reads_a_model_an_included_block_holds(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, "Predictor:\n  Model: !include model.yml\n")
    model = _MODEL_CONFIG.replace("Predictor:\n  Model:\n", "").replace("\n  ", "\n")
    (prediction.parent / "model.yml").write_text(model.removeprefix("  "), encoding="utf-8")

    assert repo.get_parameters()["values"]["iterations"] == 150


def test_get_parameters_constraints_read_from_model_types(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, _TYPED_MODEL_CONFIG)
    (prediction.parent / "Model.py").write_text(_TYPED_MODEL_PY, encoding="utf-8")
    result = repo.get_parameters()

    assert result["values"] == {"mode": "Jacobian", "spatial_samples": 2000, "ref": "a:x.pt", "note": "hello"}
    # Constraints come from the constructor TYPES: Literal -> choices, Range -> min/max, Choices resolver run
    # by the app (so nothing is fetched here); an untyped field (`note`) simply carries no constraint.
    assert result["constraints"] == {
        "mode": {"choices": ["Static", "Jacobian"]},
        "spatial_samples": {"min": 0, "max": 100000},
        "ref": {"choices": ["a:x.pt", "b:y.pt"]},
    }


_STAGE_MODEL_PY = (
    "from typing import Annotated\n"
    "from konfai.utils.config import Range\n"
    "\n\n"
    "class Net:\n"
    "    def __init__(self, iterations: int = 10) -> None:\n"
    "        pass\n"
    "\n\n"
    "class CentreCrop:\n"
    "    def __init__(self, shape: Annotated[list[int], Range(1, 512)] = [192, 192, 192], fill: float = 0.0) -> None:\n"
    "        pass\n"
)

_STAGE_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    classpath: Model:Net\n"
    "    Net:\n"
    "      iterations: 10\n"
    "  Dataset:\n"
    "    groups_src:\n"
    "      Volume_0:\n"
    "        groups_dest:\n"
    "          Volume:\n"
    "            transforms:\n"
    "              Model:CentreCrop:\n"
    "                shape: [160, 192, 160]\n"
)

_CROP_PATH = "Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.Model:CentreCrop.shape"


def _stage_repo(tmp_path: Path, parameters: dict[str, str]) -> tuple[object, Path]:
    _, prediction = _local_repo_with_config(tmp_path, _STAGE_CONFIG)
    (prediction.parent / "Model.py").write_text(_STAGE_MODEL_PY, encoding="utf-8")
    manifest = json.loads((prediction.parent / "app.json").read_text())
    (prediction.parent / "app.json").write_text(json.dumps({**manifest, "parameters": parameters}), encoding="utf-8")
    return app_repository_module.LocalAppRepositoryFromDirectory(prediction.parent.parent, "demo_app"), prediction


def test_a_declared_transform_stage_parameter_is_listed_constrained_and_set(tmp_path: Path) -> None:
    repo, prediction = _stage_repo(tmp_path, {"crop_shape": _CROP_PATH})
    assert repo.get_parameters() == {
        "values": {"iterations": 10, "crop_shape": [160, 192, 160]},
        "constraints": {"crop_shape": {"min": 1, "max": 512}},
    }
    repo._apply_config_overrides(str(prediction), ["crop_shape=[192, 224, 192]"])
    stage = YAML().load(prediction.read_text())["Predictor"]["Dataset"]["groups_src"]["Volume_0"]["groups_dest"]
    assert stage["Volume"]["transforms"]["Model:CentreCrop"]["shape"] == [192, 224, 192]
    with pytest.raises(AppRepositoryError, match="outside its range"):
        repo._apply_config_overrides(str(prediction), ["crop_shape=[0, 224, 192]"])
    # SlicerKonfAI's round trip: the value it read, edited and spelled as --set, saved as a local app and read back.
    repo.export_app(tmp_path / "saved" / "Tuned", config_overrides=["crop_shape=[128, 128, 128]"])
    saved = app_repository_module.LocalAppRepositoryFromDirectory(tmp_path / "saved", "Tuned")
    assert saved.get_parameters()["values"]["crop_shape"] == [128, 128, 128]


@pytest.mark.parametrize(
    "parameters, refusal",
    [({"iterations": _CROP_PATH}, "the model takes too"), ({"crop_shape": _CROP_PATH + "s"}, "does not have")],
)
def test_a_declared_parameter_clashing_or_missing_is_refused(tmp_path: Path, parameters: dict, refusal: str) -> None:
    repo, prediction = _stage_repo(tmp_path, parameters)
    with pytest.raises(AppMetadataError, match=refusal):
        repo.get_parameters()
    with pytest.raises(AppMetadataError, match=refusal):
        repo._apply_config_overrides(str(prediction), [f"{next(iter(parameters))}=[1, 1, 1]"])


def test_apply_config_overrides_refuses_a_value_outside_its_range(tmp_path: Path) -> None:
    # Range bounds were UI hints only: Slicer applied them, the CLI let a negative or huge value through.
    repo, prediction = _local_repo_with_config(tmp_path, _TYPED_MODEL_CONFIG)
    (prediction.parent / "Model.py").write_text(_TYPED_MODEL_PY, encoding="utf-8")

    repo._apply_config_overrides(str(prediction), ["spatial_samples=100000"])
    for override in ("spatial_samples=-3", "spatial_samples=100001"):
        with pytest.raises(AppRepositoryError, match="outside its range"):
            repo._apply_config_overrides(str(prediction), [override])


# A model whose feature models are a dict of dataclass entries, as the IMPACT-Reg engines declare theirs (ModelSpec),
# and whose optimizer is a loader: its block holds the arguments of another callable, not the loader's own.
_NESTED_MODEL_PY = (
    "from dataclasses import dataclass\n"
    "from typing import Annotated, Literal\n"
    "from konfai.utils.config import Range\n"
    "\n\n"
    "@dataclass\n"
    "class Spec:\n"
    "    ref: str\n"
    "    layers_mask: str = '1'\n"
    "    pca: Annotated[int, Range(0, 100)] = 0\n"
    "    norm: Literal['none', 'l2'] = 'none'\n"
    "\n\n"
    "class Loader:\n"
    "    def __init__(self, name: str = 'AdamW') -> None:\n"
    "        self.name = name\n"
    "\n\n"
    "class RegistrationNet:\n"
    "    def __init__(\n"
    "        self,\n"
    "        spatial_samples: Annotated[int, Range(0, 100000)] = 0,\n"
    "        models: dict[str, Spec] = {},\n"
    "        optimizer: Loader = Loader(),\n"
    "    ) -> None:\n"
    "        pass\n"
)

_NESTED_MODEL_CONFIG = (
    "Predictor:\n"
    "  Model:\n"
    "    classpath: Model:RegistrationNet\n"
    "    RegistrationNet:\n"
    "      spatial_samples: 2000\n"
    "      models:\n"
    "        '0':\n"
    "          ref: a:x.pt\n"
    "      optimizer:\n"
    "        lr: 0.001\n"
)


def _nested_repo(tmp_path: Path) -> tuple[object, Path]:
    repo, prediction = _local_repo_with_config(tmp_path, _NESTED_MODEL_CONFIG)
    (prediction.parent / "Model.py").write_text(_NESTED_MODEL_PY, encoding="utf-8")
    return repo, prediction


def _net(prediction: Path) -> dict:
    return YAML().load(prediction.read_text())["Predictor"]["Model"]["RegistrationNet"]


def test_a_dotted_set_is_checked_as_its_bare_name_is(tmp_path: Path) -> None:
    # The dotted spelling of a model parameter skipped the range check of its bare name: iterations=-1 was refused,
    # Predictor.Model.RegistrationNet.iterations=-1 written into the config.
    repo, prediction = _nested_repo(tmp_path)
    repo._apply_config_overrides(str(prediction), ["Predictor.Model.RegistrationNet.spatial_samples=100000"])
    with pytest.raises(AppRepositoryError, match="outside its range"):
        repo._apply_config_overrides(str(prediction), ["Predictor.Model.RegistrationNet.spatial_samples=-3"])


def test_set_adds_a_field_the_model_declares_where_the_config_leaves_it_out(tmp_path: Path) -> None:
    # A preset writes the fields of a feature model it sets, not all of them: a field it leaves at its default
    # (feature_normalization in the ConvexAdam presets) could only be tuned by replacing the whole models block.
    repo, prediction = _nested_repo(tmp_path)
    repo._apply_config_overrides(str(prediction), ["Predictor.Model.RegistrationNet.models.0.norm=l2"])
    assert _net(prediction)["models"]["0"] == {"ref": "a:x.pt", "norm": "l2"}
    with pytest.raises(AppRepositoryError, match="Did you mean 'norm'"):
        repo._apply_config_overrides(str(prediction), ["Predictor.Model.RegistrationNet.models.0.nrom=l2"])


def test_a_nested_model_parameter_is_dotted_from_the_model(tmp_path: Path) -> None:
    # Predictor.Model.RegistrationNet.models.0.norm=l2 was the only spelling: a dotted name now starts at the model,
    # checked as the full path is, and a path from the config root keeps working.
    repo, prediction = _nested_repo(tmp_path)
    repo._apply_config_overrides(str(prediction), ["models.0.norm=l2", "optimizer.lr=0.01"])
    net = _net(prediction)
    assert net["models"]["0"]["norm"] == "l2" and net["optimizer"]["lr"] == 0.01
    with pytest.raises(AppRepositoryError, match="Did you mean 'norm'"):
        repo._apply_config_overrides(str(prediction), ["models.0.nrom=l2"])
    with pytest.raises(AppRepositoryError, match="outside its range"):
        repo._apply_config_overrides(str(prediction), ["models.0.pca=-5"])
    repo._apply_config_overrides(str(prediction), ["Predictor.Model.RegistrationNet.models.0.norm=none"])
    assert _net(prediction)["models"]["0"]["norm"] == "none"


@pytest.mark.parametrize(
    "override",
    [
        "Predictor.Model.RegistrationNet.models.0.pca=-5",  # out of its Range, which the binder reads as a hint
        "Predictor.Model.RegistrationNet.models.0.norm=L2",  # not a choice: the binder refused it once the run started
        "models={0: {ref: 'a:x.pt'}}",  # an integer key: the binder refused it once the run started
        "models={'0': {ref: 'a:x.pt', nrom: l2}}",  # a field Spec lacks: bound as its default, with a warning only
        "models={'0': {ref: 'a:x.pt', layers_mask: 01}}",  # YAML reads the bitmask as 1: the wrong layer, silently
        "Predictor.Model.RegistrationNet.models.1={layers_mask: '1'}",  # an entry without the ref it requires
    ],
)
def test_set_refuses_a_nested_value_the_run_would_refuse_or_misread(tmp_path: Path, override: str) -> None:
    repo, prediction = _nested_repo(tmp_path)
    before = prediction.read_text()
    with pytest.raises(AppRepositoryError):
        repo._apply_config_overrides(str(prediction), [override])
    assert prediction.read_text() == before


def test_set_adds_a_models_entry_and_keeps_a_declared_string_as_given(tmp_path: Path) -> None:
    repo, prediction = _nested_repo(tmp_path)
    repo._apply_config_overrides(
        str(prediction),
        [
            "Predictor.Model.RegistrationNet.models.1={ref: 'b:y.pt', layers_mask: '01'}",  # a second feature model
            "Predictor.Model.RegistrationNet.models.0.layers_mask=01",  # a declared string the config leaves out
        ],
    )
    models = _net(prediction)["models"]
    assert models["1"] == {"ref": "b:y.pt", "layers_mask": "01"} and models["0"]["layers_mask"] == "01"
    # SlicerKonfAI's spelling: the whole block as a flow mapping, every key and string quoted.
    repo._apply_config_overrides(
        str(prediction), ['models={"0": {"ref": "a:x.pt", "layers_mask": "01", "norm": "l2"}}']
    )
    assert _net(prediction)["models"] == {"0": {"ref": "a:x.pt", "layers_mask": "01", "norm": "l2"}}


def test_set_leaves_a_loader_block_to_the_binder(tmp_path: Path) -> None:
    # An optimizer block holds the torch optimizer's arguments, not the fields of its loader: it is not checked
    # against them, and a key inside it must exist, as before.
    repo, prediction = _nested_repo(tmp_path)
    repo._apply_config_overrides(
        str(prediction), ["optimizer={lr: 0.1}", "Predictor.Model.RegistrationNet.optimizer.lr=0.01"]
    )
    assert _net(prediction)["optimizer"] == {"lr": 0.01}
    with pytest.raises(AppRepositoryError, match="does not exist"):
        repo._apply_config_overrides(str(prediction), ["Predictor.Model.RegistrationNet.optimizer.betas=[0.9, 0.99]"])


class _FirstNet:
    def __init__(self, iterations: int = 1) -> None:
        pass


class _LastNet:
    def __init__(self, iterations: int = 1, steps: int = 1) -> None:
        pass


def test_set_applies_in_its_order_its_model_keys_checked_against_the_class_the_run_builds() -> None:
    # A --set of the classpath went first, whatever its place: a later one replacing the Model block undid it.
    classes = {"first:Net": _FirstNet, "last:Net": _LastNet}

    def model_class(config) -> type | None:
        return classes.get(config["Predictor"]["Model"]["classpath"])

    def config() -> dict:
        return {"Predictor": {"Model": {"classpath": "first:Net", "Net": {"iterations": 1}}}}

    data = config()
    app_repository_module.apply_overrides(
        data,
        ["Predictor.Model={classpath: 'other:Net', Net: {iterations: 2}}", "Predictor.Model.classpath=last:Net"],
        model_class,
    )
    assert data["Predictor"]["Model"] == {"classpath": "last:Net", "Net": {"iterations": 2}}
    data = config()
    app_repository_module.apply_overrides(data, ["steps=3", "Predictor.Model.classpath=last:Net"], model_class)
    assert data["Predictor"]["Model"]["Net"]["steps"] == 3
    with pytest.raises(AppRepositoryError, match="'steps' does not exist"):
        app_repository_module.apply_overrides(
            config(),
            ["Predictor.Model.classpath=last:Net", "steps=3", "Predictor.Model.classpath=first:Net"],
            model_class,
        )
    # A model parameter set after the --set that makes the model's block lands in it, checked against its class.
    data = {"Predictor": {"Model": {"classpath": "first:Net"}}}
    app_repository_module.apply_overrides(
        data, ["Predictor.Model={classpath: 'first:Net', Net: {iterations: 1}}", "iterations=2"], model_class
    )
    assert data["Predictor"]["Model"]["Net"] == {"iterations": 2}
    # A bare name after a --set replacing the model block is checked against the class of the new block.
    with pytest.raises(AppRepositoryError, match="iterations"):
        app_repository_module.apply_overrides(
            config(), ["Predictor.Model={classpath: 'last:Net', Other: {iterations: 1}}", "iterations=abc"], model_class
        )


def test_set_refuses_a_value_that_is_not_yaml(tmp_path: Path) -> None:
    # A malformed value ended the run on a ruamel traceback.
    repo, prediction = _nested_repo(tmp_path)
    with pytest.raises(AppRepositoryError, match="is not YAML"):
        repo._apply_config_overrides(str(prediction), ["spatial_samples=[1, 2"])


def test_get_parameters_constraints_from_an_installed_package_classpath(tmp_path: Path) -> None:
    """A preset that keeps only config + weights points its classpath at an INSTALLED package module (its
    requirements provide it), not a bundled .py. get_parameters must still read the constraints/descriptions
    from that module's typed signature: otherwise moving the model code out of the bundle would silently
    strip an agent's whole parameter surface."""
    import importlib
    import sys

    module_name = "konfai_test_pkg_model_xyz"
    pkg_dir = tmp_path / "site"
    pkg_dir.mkdir()
    (pkg_dir / f"{module_name}.py").write_text(_TYPED_MODEL_PY, encoding="utf-8")
    config = _TYPED_MODEL_CONFIG.replace(
        "classpath: Model:RegistrationNet", f"classpath: {module_name}:RegistrationNet"
    )

    sys.path.insert(0, str(pkg_dir))
    importlib.invalidate_caches()
    try:
        repo, _prediction = _local_repo_with_config(tmp_path, config)  # NOTE: no Model.py written into the bundle
        result = repo.get_parameters()
    finally:
        sys.path.remove(str(pkg_dir))
        sys.modules.pop(module_name, None)

    # Same constraints as the bundle-local case: the classpath resolved to the installed module.
    assert result["constraints"] == {
        "mode": {"choices": ["Static", "Jacobian"]},
        "spatial_samples": {"min": 0, "max": 100000},
        "ref": {"choices": ["a:x.pt", "b:y.pt"]},
    }


def test_export_app_materialises_local_copy_with_overrides(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, _MODEL_CONFIG)
    (prediction.parent / "model.safetensors").write_text("weights", encoding="utf-8")

    dest = tmp_path / "exported" / "MyTunedApp"
    repo.export_app(
        dest,
        display_name="My Tuned App",
        config_overrides=["iterations=777"],  # bare model-parameter name
    )

    assert (dest / "Prediction.yml").is_file()
    assert (dest / "model.safetensors").is_file()  # checkpoints come along
    assert json.loads((dest / "app.json").read_text())["display_name"] == "My Tuned App"

    # Reopen the export as a local app: the tuned default is baked in.
    exported = app_repository_module.LocalAppRepositoryFromDirectory(dest.parent, dest.name)
    assert exported.get_parameters()["values"]["iterations"] == 777


def test_the_tuned_values_reach_an_included_model_in_a_copy(tmp_path: Path) -> None:
    repo, config = _local_repo_with_config(tmp_path, "Predictor:\n  Model: !include model.yml\n")
    block = config.with_name("model.yml")
    block.write_text("classpath: torch.nn:Dropout\nDropout:\n  p: 0.5\n", encoding="utf-8")

    repo.export_app(tmp_path / "copy", config_overrides=["p=0.25"])

    exported = YAML().load(tmp_path / "copy" / "Prediction.yml")
    assert exported["Predictor"]["Model"]["Dropout"]["p"] == 0.25
    assert "!include model.yml" in config.read_text(encoding="utf-8") and "p: 0.5" in block.read_text(encoding="utf-8")


def test_export_app_keeps_to_the_checkpoints_asked(tmp_path: Path) -> None:
    # A nested export reads one fold: another, which the Hub may not serve, is not fetched.
    repo, prediction = _local_repo_with_config(tmp_path, _MODEL_CONFIG)
    for name in ("fold_0.safetensors", "fold_1.safetensors", "fold.v2.pt"):
        (prediction.parent / name).write_text("weights", encoding="utf-8")

    cases = ((["fold_0"], {"fold_0.safetensors"}), (["./fold_1"], {"fold_1.safetensors"}))
    for asked, kept in (*cases, (["fold.v2.safetensors"], {"fold.v2.pt"})):
        dest = tmp_path / "exported" / asked[0]
        repo.export_app(dest, checkpoints=asked)
        assert {path.name for path in dest.iterdir() if path.suffix in (".safetensors", ".pt")} == kept
        assert (dest / "Prediction.yml").is_file()
    # a weight in a folder is named with it, and a weight of the same name at the root is another
    (prediction.parent / "weights").mkdir()
    (prediction.parent / "weights" / "fold_0.safetensors").write_text("weights", encoding="utf-8")
    repo.export_app(tmp_path / "nested", checkpoints=["./weights/fold_0"])
    assert (tmp_path / "nested" / "weights" / "fold_0.safetensors").is_file()
    assert not (tmp_path / "nested" / "fold_0.safetensors").exists()


def _remote_info_payload(**overrides) -> dict:
    payload = {
        "app": "demo/app",
        "available": True,
        "display_name": "Demo",
        "description": "demo",
        "short_description": "demo",
        "checkpoints_name": ["m.safetensors"],
        "checkpoints_name_available": ["m.safetensors"],
        "maximum_tta": 0,
        "mc_dropout": 0,
        "has_capabilities": [True, False, False],
        "inputs": {"Volume_0": {"display_name": "MR", "volume_type": "VOLUME", "required": True}},
        "outputs": {"sCT": {"display_name": "sCT", "volume_type": "VOLUME", "required": True}},
        "inputs_evaluations": {},
        "inputs_uncertainties": {},
        "task": None,
        "finetunable": True,
    }
    payload.update(overrides)
    return payload


def _remote_repo_from_payload(monkeypatch: pytest.MonkeyPatch, payload: dict):
    class _Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return payload

    monkeypatch.setattr(app_repository_module.requests, "get", lambda *args, **kwargs: _Response())

    class _Server:
        timeout = 5
        verify = True

        def get_url(self) -> str:
            return "http://127.0.0.1:1"

        def get_headers(self) -> dict:
            return {}

    return app_repository_module.AppRepositoryInfoFromRemoteServer(_Server(), "demo/app")


def test_remote_repository_reads_the_uncertainty_tabs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The uncertainty tabs come as the evaluation tabs do: by tab and config, the references each takes beside the
    stack."""
    tabs = {
        "Map": {"Uncertainty.yml": {}},
        "Landmarks": {
            "Uncertainty_with_fid.yml": {
                "FixedFid": {"display_name": "Fixed landmarks", "volume_type": "FIDUCIALS", "required": True}
            }
        },
    }
    repo = _remote_repo_from_payload(monkeypatch, _remote_info_payload(inputs_uncertainties=tabs))
    got = {(key.display_name, key.evaluation_file): entries for key, entries in repo.get_uncertainties_inputs().items()}
    assert got[("Map", "Uncertainty.yml")] == {}
    fid = got[("Landmarks", "Uncertainty_with_fid.yml")]["FixedFid"]
    assert fid.volume_type == app_repository_module.VolumeType.FIDUCIALS and fid.required


@pytest.mark.parametrize("task", ["registration", None])
def test_remote_repository_relays_the_task(monkeypatch: pytest.MonkeyPatch, task: str | None) -> None:
    """The task as the server sends it; None from an app that declares none."""
    assert _remote_repo_from_payload(monkeypatch, _remote_info_payload(task=task)).get_task() == task


def test_a_server_older_than_the_client_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _remote_info_payload()
    del payload["task"], payload["finetunable"]
    with pytest.raises(AppRepositoryError, match="sends no finetunable, task for app 'demo/app'"):
        _remote_repo_from_payload(monkeypatch, payload)


@pytest.mark.parametrize("sent", [{"patch_size": [96, 96, 96]}, {"patch_size": None}, {}])
def test_remote_repository_relays_the_patch_size(monkeypatch: pytest.MonkeyPatch, sent: dict) -> None:
    repo = _remote_repo_from_payload(monkeypatch, _remote_info_payload(**sent))
    assert repo.get_patch_size() == sent.get("patch_size")


def test_remote_repository_relays_the_server_reported_finetunable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Remote fine-tune runs on the user's server, so the server (which resolves the actual bundle)
    # is the source of truth; the adapter must relay its answer, not hardcode False.
    repo = _remote_repo_from_payload(monkeypatch, _remote_info_payload(finetunable=False))
    assert repo.is_finetunable() is False

    repo = _remote_repo_from_payload(monkeypatch, _remote_info_payload(finetunable=True))
    assert repo.is_finetunable() is True


def test_local_finetunable_requires_a_root_level_config_yml(tmp_path: Path) -> None:
    # install_fine_tune resolves 'path / Config.yml' flat, so a nested training/Config.yml must NOT
    # report finetunable (it would advertise a fine-tune that fails at install).
    app_dir = tmp_path / "flat"
    app_dir.mkdir()
    (app_dir / "app.json").write_text(
        json.dumps(
            {
                "display_name": "Flat",
                "description": "d",
                "short_description": "d",
                "tta": 0,
                "mc_dropout": 0,
                "models": ["m.safetensors"],
                "inputs": {},
                "outputs": {},
            }
        ),
        encoding="utf-8",
    )
    (app_dir / "m.safetensors").write_bytes(b"")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_dir.parent, app_dir.name)
    assert repo.is_finetunable() is False

    (app_dir / "training").mkdir()
    (app_dir / "training" / "Config.yml").write_text("Trainer: {}\n", encoding="utf-8")
    assert repo.is_finetunable() is False

    (app_dir / "Config.yml").write_text("Trainer: {}\n", encoding="utf-8")
    assert repo.is_finetunable() is True


def test_export_copies_a_yaml_model_and_it_resolves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # An app whose model is a declarative `.yml` (classpath: X.yml) instead of a Model.py must
    # carry that .yml through export, and the copied config must still resolve+build the model
    # (the .yml is looked up next to Prediction.yml). Locks the "apps handle YAML models" path.
    repo, prediction = _local_repo_with_config(tmp_path, "Predictor:\n  Model:\n    classpath: UNetSeg.yml\n")
    (prediction.parent / "UNetSeg.yml").write_text(
        "name: UNetSeg\n"
        "network:\n  in_channels: 1\n  dim: 2\n"
        "modules:\n  - name: Conv\n    type: Conv\n"
        "    args: {dim: 2, in_channels: 1, out_channels: 3, kernel_size: 1}\n",
        encoding="utf-8",
    )

    dest = tmp_path / "exported" / "SegApp"
    repo.export_app(dest, display_name="Seg App")

    # The model .yml travels with the bundle and the classpath is unchanged.
    assert (dest / "UNetSeg.yml").is_file()
    assert "UNetSeg.yml" in (dest / "Prediction.yml").read_text(encoding="utf-8")

    # The exported config resolves and builds the model (relative to the copied Prediction.yml).
    from konfai.network.network import ModelLoader, Network

    monkeypatch.setenv("KONFAI_config_file", str(dest / "Prediction.yml"))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setenv("KONFAI_ROOT", "Predictor")
    model = ModelLoader("UNetSeg.yml").get_model(train=False)
    assert isinstance(model, Network)


def _write_app_with_two_checkpoints(root: Path, declare: bool) -> Path:
    app_root = root / "apps" / "Repacked"
    app_root.mkdir(parents=True)
    metadata = {
        "display_name": "Repacked",
        "description": "d",
        "short_description": "s",
        "tta": 0,
        "mc_dropout": 0,
    }
    if declare:
        metadata["models"] = ["new.safetensors"]
    (app_root / "app.json").write_text(json.dumps(metadata))
    (app_root / "Prediction.yml").write_text("Predictor: {}\n")
    (app_root / "first.safetensors").write_bytes(b"first")
    (app_root / "new.safetensors").write_bytes(b"new")
    return app_root


def test_default_inference_takes_the_checkpoints_app_json_declares(tmp_path: Path, monkeypatch) -> None:
    """A repackaged bundle can hold the previous export's checkpoint beside the declared one; the
    default inference once enumerated the .safetensors files and picked the old one."""
    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    app_root = _write_app_with_two_checkpoints(tmp_path, declare=True)
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    models_path, _prediction, _codes = repo.download_inference(1, [], "Prediction.yml")
    assert [path.name for path in models_path] == ["new.safetensors"]
    with pytest.raises(app_repository_module.AppRepositoryError, match="declares 1"):
        repo.download_inference(2, [], "Prediction.yml")


def test_a_run_of_fewer_checkpoints_fetches_only_those(tmp_path: Path, monkeypatch) -> None:
    """A declared checkpoint the run does not ask for is not looked for: offline, its absence fails nothing."""
    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    app_root = _write_app_with_two_checkpoints(tmp_path, declare=True)
    manifest = json.loads((app_root / "app.json").read_text())
    (app_root / "app.json").write_text(json.dumps({**manifest, "models": ["new.safetensors", "absent.safetensors"]}))
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)

    def offline() -> None:
        raise AppRepositoryError("offline")

    monkeypatch.setattr(repo, "_refreshed_filenames", offline)

    models_path, _prediction, _codes = repo.download_inference(1, [], "Prediction.yml")

    assert [path.name for path in models_path] == ["new.safetensors"]


def test_legacy_metadata_without_models_still_enumerates_the_checkpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    app_root = _write_app_with_two_checkpoints(tmp_path, declare=False)
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    models_path, _prediction, _codes = repo.download_inference(2, [], "Prediction.yml")
    assert sorted(path.name for path in models_path) == ["first.safetensors", "new.safetensors"]


def test_native_inference_leaves_the_declared_portable_assets_in_the_repository(tmp_path: Path, monkeypatch) -> None:
    """A bundle that also ships its ONNX export copied model.onnx and its tensor data into every
    native run's workspace; the files app.json declares under portable_assets are the portable
    runtime's and stay behind. A bundle that declares none keeps the inclusive contract."""
    monkeypatch.setenv("KONFAI_APPS_INSTALL_REQUIREMENTS", "0")
    app_root = _write_app_with_two_checkpoints(tmp_path, declare=True)
    (app_root / "model.onnx").write_bytes(b"onnx")
    (app_root / "model.onnx.data").write_bytes(b"tensors")
    (app_root / "lookup.json").write_text("{}")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    _models, _prediction, assets = repo.download_inference(1, [], "Prediction.yml")
    assert {name for name, _path in assets} >= {"model.onnx", "model.onnx.data", "lookup.json"}

    metadata = json.loads((app_root / "app.json").read_text())
    metadata["portable_assets"] = ["model.onnx", "model.onnx.data"]
    (app_root / "app.json").write_text(json.dumps(metadata))
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    _models, _prediction, assets = repo.download_inference(1, [], "Prediction.yml")
    names = {name for name, _path in assets}
    assert "lookup.json" in names and not names & {"model.onnx", "model.onnx.data"}

    # an evaluation, an uncertainty and a client fetch the same files
    (app_root / "Evaluation.yml").write_text("Evaluator: {}\n")
    (app_root / "Uncertainty.yml").write_text("Evaluator: {}\n")
    fetched = {path.name for path in repo.download_config_file()}
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    repo.install_evaluation("Evaluation.yml")
    repo.install_uncertainty("Uncertainty.yml")
    fetched |= {path.name for path in workspace.iterdir()}
    assert "lookup.json" in fetched and not fetched & {"model.onnx", "model.onnx.data"}


def test_a_bundle_with_a_declared_helper_package_imports_it_from_a_fresh_workspace(tmp_path: Path) -> None:
    # The relocatable-bundle contract: the helper package declared at export time reaches the run
    # workspace with the rest of the bundle, and Model.py imports it in a process that knows
    # nothing of the workspace the bundle was packaged from.
    import subprocess

    from konfai_apps.bundle import assemble_bundle

    source = tmp_path / "source"
    (source / "helpers").mkdir(parents=True)
    (source / "helpers" / "__init__.py").write_text("")
    (source / "helpers" / "util.py").write_text("SCALE = 3\n", encoding="utf-8")
    (source / "Model.py").write_text("from helpers.util import SCALE\n\nVALUE = SCALE * 2\n", encoding="utf-8")
    (source / "Prediction.yml").write_text("Predictor:\n  Model:\n    classpath: Model:Net\n", encoding="utf-8")
    save_weights({"Model": {"Net": {"weight": torch.zeros(1)}}}, source / "CV_0.safetensors")
    (source / "app.json").write_text(
        json.dumps(
            {"display_name": "Demo", "description": "Demo", "short_description": "Demo", "tta": 0, "mc_dropout": 0}
        ),
        encoding="utf-8",
    )
    bundle = assemble_bundle(
        "Relocatable",
        tmp_path / "bundles",
        source / "app.json",
        [str(source / "Prediction.yml")],
        [str(source / "CV_0.safetensors")],
        model_py=str(source / "Model.py"),
        support_files={"helpers": "helpers"},
        support_root=source,
    )

    repo = app_repository_module.LocalAppRepositoryFromDirectory(bundle.parent, bundle.name)
    _, _, codes = repo.download_inference(1, [], "Prediction.yml")
    assert {name for name, _ in codes} >= {"Model.py", "helpers/__init__.py", "helpers/util.py"}

    workspace = tmp_path / "run"
    workspace.mkdir()
    for name, path in codes:  # what install_inference does with the same list
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_bytes(path.read_bytes())
    completed = subprocess.run(
        [sys.executable, "-c", "import Model; print(Model.VALUE)"],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert completed.stdout.strip() == "6"


@pytest.mark.parametrize(
    ("prediction_file", "uncertainty", "has_alternate", "expected"),
    [
        ("Prediction.yml", True, True, "stack"),
        ("Prediction.yml", True, False, "standard"),
        ("Prediction.yml", False, True, "standard"),
        ("Custom.yml", True, True, "custom"),
    ],
)
def test_install_inference_selects_the_uncertainty_config_only_for_a_default_uncertainty_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prediction_file: str,
    uncertainty: bool,
    has_alternate: bool,
    expected: str,
) -> None:
    app_root = _write_app_with_two_checkpoints(tmp_path, declare=True)
    configs = {"Prediction.yml": "standard", "Custom.yml": "custom"}
    if has_alternate:
        configs["Prediction_uncertainty.yml"] = "stack"
    for name, train_name in configs.items():
        (app_root / name).write_text(
            f"Predictor:\n  train_name: {train_name}\n  Dataset:\n    augmentations: {{}}\n  outputs_dataset: {{}}\n"
        )
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    repo.install_inference(0, 1, [], 0, uncertainty, prediction_file)

    assert YAML().load(Path(prediction_file))["Predictor"]["train_name"] == expected


def test_disabling_uncertainty_drops_the_replaced_reduction_block(tmp_path: Path) -> None:
    """Uncertainty off swaps the output reduction to Mean: the old operator's argument block goes with
    it, else the run warns of a key nothing reads (`OutputDataset.Concat`)."""
    prediction = tmp_path / "Prediction.yml"
    prediction.write_text(
        "Predictor:\n"
        "  combine: Concat\n"
        "  outputs_dataset:\n"
        "    Tanh:\n"
        "      OutputDataset:\n"
        "        reduction: Concat\n"
        "        Concat: {}\n"
        "        after_reduction_transforms:\n"
        "          InferenceStack:\n"
        "            mode: mean\n"
    )
    app_repository_module.LocalAppRepository._disable_uncertainty(None, str(prediction))  # type: ignore[arg-type]

    with open(prediction) as file:
        output = YAML().load(file)["Predictor"]["outputs_dataset"]["Tanh"]["OutputDataset"]
    assert output["reduction"] == "Mean"
    assert "Concat" not in output
    assert "InferenceStack" not in output["after_reduction_transforms"]


def test_disabling_uncertainty_leaves_a_config_without_outputs(tmp_path: Path) -> None:
    """A run measuring a network output only declares no outputs_dataset: nothing to disable."""
    prediction = tmp_path / "Prediction.yml"
    prediction.write_text("Predictor:\n  train_name: run\n")
    app_repository_module.LocalAppRepository._disable_uncertainty(None, str(prediction))  # type: ignore[arg-type]
    assert prediction.read_text() == "Predictor:\n  train_name: run\n"


def test_uncertainty_off_leaves_out_a_stack_an_included_chain_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {
        "Prediction.yml": "Predictor:\n  Dataset:\n    batch_size: 1\n  outputs_dataset:\n    Tanh:\n      OutputDataset:\n"
        "        after_reduction_transforms: !include stages.yml\n",
        "stages.yml": "InferenceStack:\n  mode: mean\n",
    }
    workspace = _installed(tmp_path, monkeypatch, files, uncertainty=False)
    from konfai.utils.config import _load_tree

    output = _load_tree(workspace / "Prediction.yml")["Predictor"]["outputs_dataset"]["Tanh"]["OutputDataset"]
    assert "InferenceStack" not in (output.get("after_reduction_transforms") or {})


def test_a_preset_tunes_a_model_an_included_block_holds(tmp_path: Path) -> None:
    repo, prediction = _local_repo_with_config(tmp_path, "Predictor:\n  Model: !include model.yml\n")
    model = _TYPED_MODEL_CONFIG.replace("Predictor:\n  Model:\n", "").replace("\n  ", "\n")
    (prediction.parent / "model.yml").write_text(model.removeprefix("  "), encoding="utf-8")
    (prediction.parent / "Model.py").write_text(_TYPED_MODEL_PY, encoding="utf-8")

    repo._check(["note=tuned"], "preset 'p'")
    with pytest.raises(AppRepositoryError):  # a typo is still refused
        repo._check(["nte=tuned"], "preset 'p'")


def test_a_model_argument_the_preset_leaves_out_is_still_tunable(tmp_path: Path) -> None:
    # A preset's YAML lists the knobs it sets; the others keep their defaults and must stay reachable by --set
    # and shown by get_parameters (FireANTs' moments_init, linear_method, mode... are absent from its presets).
    config = _TYPED_MODEL_CONFIG.replace("      note: hello\n", "")
    repo, prediction = _local_repo_with_config(tmp_path, config)
    (prediction.parent / "Model.py").write_text(_TYPED_MODEL_PY, encoding="utf-8")

    assert repo.get_parameters()["values"]["note"] == ""
    repo._apply_config_overrides(str(prediction), ["note=tuned"])
    assert YAML().load(prediction.read_text())["Predictor"]["Model"]["RegistrationNet"]["note"] == "tuned"
    with pytest.raises(AppRepositoryError):  # a typo is still refused
        repo._apply_config_overrides(str(prediction), ["noet=tuned"])


def test_install_requirements_installs_the_no_deps_ones_without_their_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # FireANTs pins a SimpleITK that has no wheel for recent Pythons: its preset lists it under requirements_no_deps,
    # and what it needs in requirements.txt.
    app_root = tmp_path / "repo" / "demo_app"
    _write_app_with_requirements(app_root, "konfai-nonexistent-dep==1.0\n")
    manifest = json.loads((app_root / "app.json").read_text(encoding="utf-8"))
    manifest["requirements_no_deps"] = ["konfai-nonexistent-pinned>=1.5,<1.6"]
    (app_root / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    monkeypatch.delenv("KONFAI_APPS_INSTALL_REQUIREMENTS", raising=False)
    captured = _capture_pip(monkeypatch)

    repo._install_requirements(repo._get_filenames())

    assert [command[4] for command in captured] == ["-c", "--no-deps"]
    assert captured[0][-1] == "konfai-nonexistent-dep==1.0" and captured[1][-1] == "konfai-nonexistent-pinned>=1.5,<1.6"


def test_max_voxels_lands_in_the_prediction_patch(tmp_path: Path) -> None:
    """--max-voxels writes Patch.max_voxels, which a --set could not: the key is KonfAI's, not the app config's."""
    from konfai_apps.remote_options import collect_remote_options

    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor:\n  Dataset:\n    Patch:\n      patch_size: [0, 0, 0]\n    batch_size: 1\n")
    app_repository_module.LocalAppRepository._set_patch_size_and_batch_size(None, str(config), max_voxels=5000)

    assert YAML(typ="safe").load(config.read_text())["Predictor"]["Dataset"]["Patch"]["max_voxels"] == 5000

    # The least size of the config's free axes leaves with them, and stays with a patch size that is the config's own.
    config.write_text("Predictor:\n  Dataset:\n    Patch: {patch_size: [1, 0, 0], min_size: [1, 288, 288]}\n")
    for patch_size, kept in (([1, 0, 0], [1, 288, 288]), ([1, 96, 96], None)):
        app_repository_module.LocalAppRepository._set_patch_size_and_batch_size(None, str(config), patch_size)
        patch = YAML(typ="safe").load(config.read_text())["Predictor"]["Dataset"]["Patch"]
        assert patch["patch_size"] == patch_size and patch.get("min_size") == kept
    assert collect_remote_options("infer", {"max_voxels": 5000}) == {"max_voxels": 5000}


@pytest.mark.parametrize("budget", [{"max_voxels": 5000}, {"patch_size": [96]}])
def test_a_budget_over_a_patch_that_is_no_mapping_is_refused(tmp_path: Path, budget: dict) -> None:
    config = tmp_path / "Prediction.yml"
    config.write_text("Predictor:\n  Dataset:\n    Patch: None\n    batch_size: 1\n")

    with pytest.raises(AppRepositoryError, match=f"no mapping to hold '{next(iter(budget))}'"):
        app_repository_module.LocalAppRepository._set_patch_size_and_batch_size(None, str(config), **budget)


@pytest.mark.parametrize(
    ("app_id", "url", "verify"),
    [
        ("gpu-box:8000:demo|tok", "http://gpu-box:8000", True),
        ("https://gpu-box:8000:demo|tok", "https://gpu-box:8000", "/ca.pem"),
    ],
)
def test_a_remote_identifier_names_its_scheme(monkeypatch: pytest.MonkeyPatch, app_id, url, verify) -> None:
    """``https://`` before ``host:port:app`` reaches the server over HTTPS, checked against KONFAI_API_CA_CERT;
    without it the server is HTTP whatever that variable holds."""
    seen: dict = {}
    monkeypatch.setattr(
        app_repository_module.AppRepositoryInfoFromRemoteServer,
        "__init__",
        lambda self, remote, name: seen.update(remote=remote, name=name),
    )
    monkeypatch.setenv("KONFAI_API_CA_CERT", "/ca.pem")

    app_repository_module.get_app_repository_info(app_id, False)

    remote = seen["remote"]
    assert (remote.get_url(), remote.verify, remote.token, seen["name"]) == (url, verify, "tok", "demo")


def _installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, str], manifest: dict | None = None, **kwargs
) -> Path:
    """A weightless app holding ``files``, installed by ``install_inference`` into a workspace it returns."""
    app_root = tmp_path / "repo" / "demo_app"
    for name, text in files.items():
        (app_root / name).parent.mkdir(parents=True, exist_ok=True)
        (app_root / name).write_text(text, encoding="utf-8")
    base = {
        "display_name": "Demo",
        "description": "Demo",
        "short_description": "Demo",
        "tta": 0,
        "mc_dropout": 0,
        "models": [],
    }
    (app_root / "app.json").write_text(json.dumps({**base, **(manifest or {})}), encoding="utf-8")
    repo = app_repository_module.LocalAppRepositoryFromDirectory(app_root.parent, app_root.name)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    arguments = {
        "number_of_augmentation": 0,
        "number_of_model": 0,
        "name_of_models": [],
        "number_of_mc_dropout": 0,
        "uncertainty": True,
        "prediction_file": "Prediction.yml",
    }
    repo.install_inference(**{**arguments, **kwargs})
    return workspace


def test_a_set_replacing_the_whole_patch_keeps_the_app_costs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = "Predictor:\n  Dataset:\n    augmentations: {}\n    Patch:\n      mode: resample\n"
    workspace = _installed(
        tmp_path,
        monkeypatch,
        {"Prediction.yml": config},
        {"vram_bytes_per_voxel": 1150, "tiling": {"vram_bytes_per_voxel": 620}},
        config_overrides=["Predictor.Dataset.Patch={mode: tile, patch_size: [8, 8, 8]}"],
    )
    patch = YAML().load(workspace / "Prediction.yml")["Predictor"]["Dataset"]["Patch"]
    assert patch == {"mode": "tile", "patch_size": [8, 8, 8], "vram_bytes_per_voxel": 620}


def test_the_copy_count_is_set_on_a_list_of_augmentation_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = (
        "Predictor:\n  Dataset:\n    augmentations:\n      - DataAugmentation_0:\n"
        "          data_augmentations: {Flip: {}}\n          nb: 1\n"
    )
    workspace = _installed(tmp_path, monkeypatch, {"Prediction.yml": config}, {"tta": 4}, number_of_augmentation=3)
    augmentations = YAML().load(workspace / "Prediction.yml")["Predictor"]["Dataset"]["augmentations"]
    assert augmentations[0]["DataAugmentation_0"]["nb"] == 3


@pytest.mark.parametrize("default", [-1, 5, "2", True, None])
def test_an_app_s_own_copies_are_among_those_it_allows(tmp_path: Path, default: object) -> None:
    manifest = {"display_name": "D", "description": "d", "short_description": "d", "tta": 4, "mc_dropout": 0}
    (tmp_path / "demo").mkdir()

    def info(**said: object) -> app_repository_module.LocalAppRepositoryFromDirectory:
        (tmp_path / "demo" / "app.json").write_text(json.dumps({**manifest, **said}), encoding="utf-8")
        return app_repository_module.LocalAppRepositoryFromDirectory(tmp_path, "demo")

    assert info().get_default_tta() == 0
    assert info(default_tta=4).get_default_tta() == 4
    with pytest.raises(app_repository_module.AppMetadataError, match="from 0 to 'tta' \\(4\\)"):
        info(default_tta=default)


def test_a_config_that_states_no_augmentations_runs_as_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = "Predictor:\n  Dataset:\n    augmentations: None\n"
    workspace = _installed(tmp_path, monkeypatch, {"Prediction.yml": config}, number_of_augmentation=0)
    assert (workspace / "Prediction.yml").read_text(encoding="utf-8") == config


def test_an_included_dataset_without_augmentations_runs_without_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = {"Prediction.yml": "Predictor:\n  Dataset: !include dataset.yml\n", "dataset.yml": "batch_size: 1\n"}
    workspace = _installed(tmp_path, monkeypatch, files)
    from konfai.utils.config import _load_tree

    assert dict(_load_tree(workspace / "Prediction.yml")["Predictor"]["Dataset"]) == {"batch_size": 1}


@pytest.mark.parametrize(
    "prediction_file", ["/nonexistent-konfai/Prediction.yml", "../Prediction.yml", "a/../../Prediction.yml"]
)
def test_an_install_refuses_a_config_path_out_of_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prediction_file: str
) -> None:
    with pytest.raises(AppRepositoryError, match="leaves the run's workspace"):
        _installed(tmp_path, monkeypatch, {"Prediction.yml": "Predictor: {}\n"}, prediction_file=prediction_file)


def test_a_read_only_app_installs_twice_and_takes_its_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import stat

    app = tmp_path / "repo" / "demo_app"
    workspace = _installed(
        tmp_path,
        monkeypatch,
        {
            "Prediction.yml": "Predictor:\n  Dataset:\n    batch_size: 1\n",
            "Evaluation.yml": "Evaluator: {}\n",
            "stage.py": "",
        },
    )
    for name in ("Prediction.yml", "stage.py"):  # what the first install wrote, writable then
        (workspace / name).unlink()
    for file in app.iterdir():
        os.chmod(file, stat.S_IRUSR)
    try:
        repo = app_repository_module.LocalAppRepositoryFromDirectory(app.parent, "demo_app")
        for _ in range(2):
            repo.install_evaluation("Evaluation.yml")
            repo.install_inference(0, 0, [], 0, True, "Prediction.yml", forced_batch_size=4)
    finally:
        for file in app.iterdir():
            os.chmod(file, stat.S_IRUSR | stat.S_IWUSR)
    assert YAML().load(workspace / "Prediction.yml")["Predictor"]["Dataset"]["batch_size"] == 4


def test_an_install_reaches_a_block_the_config_includes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The workspace copy holds its included blocks in place: a forced batch size lands in the included Dataset."""
    files = {
        "Prediction.yml": "Predictor:\n  Dataset: !include dataset.yml\n",
        "dataset.yml": "batch_size: 3\nPatch:\n  patch_size: [8, 8, 8]\n",
    }
    workspace = _installed(tmp_path, monkeypatch, files, forced_batch_size=5)
    from konfai.utils.config import _load_tree

    assert _load_tree(workspace / "Prediction.yml")["Predictor"]["Dataset"]["batch_size"] == 5
    assert (workspace / "dataset.yml").read_text(encoding="utf-8").startswith("batch_size: 3")


def test_a_remote_app_s_configs_come_in_a_folder_of_their_own(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Two reads of the same app (two clients) unpack apart, and nothing another left in a shared folder joins them."""
    import io
    import zipfile

    repo = _remote_repo_from_payload(monkeypatch, _remote_info_payload())
    repo._remote_server.host, repo._remote_server.port = "127.0.0.1", 1
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.writestr("Prediction.yml", "Predictor: {}\n")

    class _Zip:
        content = archive.getvalue()

        def raise_for_status(self) -> None:
            pass

    monkeypatch.setattr(app_repository_module.requests, "get", lambda *args, **kwargs: _Zip())
    monkeypatch.setattr(app_repository_module.tempfile, "tempdir", str(tmp_path))
    (tmp_path / "stale.yml").write_text("x")  # what a shared folder would carry

    first, second = repo.download_config_file(), repo.download_config_file()

    assert [path.name for path in first] == ["Prediction.yml"] == [path.name for path in second]
    assert first[0].parent != second[0].parent


def test_a_config_found_in_a_subfolder_keeps_its_includes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = {
        "configs/Prediction.yml": "Predictor:\n  Dataset: !include dataset.yml\n",
        "configs/dataset.yml": "batch_size: 3\n",
    }
    workspace = _installed(tmp_path, monkeypatch, files)
    from konfai.utils.config import _yaml

    with open(workspace / "Prediction.yml") as file:
        assert _yaml().load(file)["Predictor"]["Dataset"]["batch_size"] == 3


def test_a_string_annotation_is_resolved_and_its_value_checked_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A class whose module writes `from __future__ import annotations` annotates as text: the --set checks its values
    # and get_parameters reads its constraints as the binder, which resolves the text, binds them.
    (tmp_path / "textual_net.py").write_text(
        "from __future__ import annotations\n\nfrom typing import Annotated, Literal\n\n"
        "from konfai.utils.config import Range\n\n\nclass TextualNet:\n"
        "    def __init__(self, mode: Literal['a', 'b'] = 'a', size: Annotated[int, Range(1, 8)] = 2) -> None:\n"
        "        pass\n\n\nclass Node:\n"
        "    def __init__(self, kind: Literal['x', 'y'] = 'x', children: dict[str, Node] = {}) -> None:\n"
        "        pass\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    from textual_net import Node, TextualNet

    def config() -> dict:
        return {"Predictor": {"Model": {"classpath": "textual_net:TextualNet", "TextualNet": {"mode": "a"}}}}

    with pytest.raises(AppRepositoryError, match="'c' is not one of"):
        app_repository_module.apply_overrides(config(), ["mode=c"], lambda config: TextualNet)
    with pytest.raises(AppRepositoryError, match="9 is outside its range"):
        app_repository_module.apply_overrides(config(), ["size=9"], lambda config: TextualNet)
    data = config()
    app_repository_module.apply_overrides(data, ["mode=b", "size=3"], lambda config: TextualNet)
    assert data["Predictor"]["Model"]["TextualNet"] == {"mode": "b", "size": 3}
    assert app_repository_module._constraints_of_class(TextualNet) == {
        "mode": {"choices": ["a", "b"]},
        "size": {"min": 1, "max": 8},
    }
    # resolved, a recursive config names itself: read once, not without end
    assert app_repository_module._constraints_of_class(Node) == {"kind": {"choices": ["x", "y"]}}


_SERVED = {
    "Predictor": {
        "Model": {
            "classpath": "module:Net",
            "Net": {
                "iterations": 10,
                "loss": "torch:nn:L1Loss",
                "models": {"0": {"ref": "Owner/features:MIND/R1.pt"}},
                "page": "https://example.org/features",
            },
        },
        "Dataset": {"Patch": {"mode": "resample"}},
        "outputs_dataset": {"out": {"OutputDataset": {"dataset_filename": "./Predictions/Out:mha"}}},
    }
}
#: Its app.json: the model files the app fetches on its first run.
_MANIFEST = {"model_files": [{"repo_id": "Owner/more-features", "revision": "0a1b", "filename": "TS/M730.pt"}]}


def test_a_server_takes_the_model_s_parameters_and_what_the_run_options_stand_for() -> None:
    app_repository_module.check_client_overrides(
        _SERVED,
        [
            "Predictor.manual_seed=3",
            "Predictor.Dataset.Patch.mode=tile",
            "Predictor.outputs_dataset.out.OutputDataset.dataset_filename=./Predictions/Out:nii.gz",
            "iterations=300",
            "models.0.layers_mask=01",
            "resolutions={0: {iterations: 3}}",
            "loss=torch:nn:L1Loss",
            "criteria.torch:nn:L1Loss.weight=1",
            "models.0.ref=Owner/features:TS/M730.pt",
            'models={"0": {"ref": "Owner/more-features:TS/M730.pt", "layers_mask": "01"}}',
            "parameter_maps=[Parameters_Rigid.txt, ParameterMap_Static.txt]",
            """parameter_overrides=['Interpolator="BSplineInterpolatorFloat"']""",
        ],
        _MANIFEST,
    )


@pytest.mark.parametrize(
    "override",
    [
        "Predictor.Dataset.batch_size=2",
        ".Predictor.Dataset.batch_size=2",
        "Predictor.Model.classpath=other:Net",
        "Predictor.manual_seed={a: 1}",
        "Predictor.outputs_dataset.out.OutputDataset.group=Field",
        "Predictor.outputs_dataset.out.OutputDataset.dataset_filename=/elsewhere/Out:mha",
        "Predictor.outputs_dataset.other.OutputDataset.dataset_filename=./Predictions/Out:mha",
    ],
)
def test_a_server_refuses_a_set_by_a_path_from_the_config_root(override: str) -> None:
    with pytest.raises(AppRepositoryError, match="path from the config root"):
        app_repository_module.check_client_overrides(_SERVED, [override], _MANIFEST)


@pytest.mark.parametrize(
    "override",
    [
        "models.0.ref=Other/features:TS/M730.pt",  # another repository
        "models.0.ref=Owner/features@main:TS/M730.pt",  # a revision the app does not name
        "models.0.ref=Owner/features:../other/model.pt",
        "models.0.ref=Owner/features:/srv/models/model.pt",
        "models.0.ref=https://elsewhere.example/model.pt",  # the config names "https", and no address but its own
        'models={"0": {"ref": "Other/features:TS/M730.pt"}}',  # in a mapping
        "loss=os:system",  # another module
        "loss=torch:os:system",
        "loss=torch:nn:MSELoss",  # another class of a module the config names
        "loss=module:Other",
        'criteria={"os:system": {}}',  # a key is a classpath too
        "criteria.os:system.weight=1",  # and so is a component of the name
        "models.0.ref=/srv/models/model.pt",
        "models.0.ref=Input/inputs/g0/model.pt",  # where a job keeps what its client uploaded
        r"models.0.ref=Input\inputs\g0\model.pt",
        r"models.0.ref=C:\models\model.pt",
        "models.0.ref=..",
        "models.0.ref=~root",
        "models.0.ref=!!binary L3Nydi9tb2RlbC5wdA==",  # /srv/model.pt, as bytes
        "parameter_maps=!!set {/srv/Parameters.txt: null}",  # a collection that is no list
        "parameter_maps=[Parameters_Rigid.txt, /srv/Parameters.txt]",  # in a list
        """parameter_overrides=['ImpactModelsPath0="/srv/models/model.pt"']""",
    ],
)
def test_a_server_refuses_a_set_that_names_what_the_app_does_not_ship(override: str) -> None:
    with pytest.raises(AppRepositoryError, match="does not ship"):
        app_repository_module.check_client_overrides(_SERVED, [override], _MANIFEST)


@pytest.mark.parametrize(
    "override",
    [
        # get_module, as konfai.metric.measure.impact imports it, called with the client's own arguments
        'outputs_criterions={out: {targets_criterions: {t: {criterions_loader: {"impact.get_module":'
        " {classpath: x, default_classpath: smtplib}}}}}}",
        "outputs_criterions.out.targets_criterions.t.criterions_loader.IMPACTReg.loss=impact.get_module",
        "generator={outputs_criterions: {}}",
    ],
)
def test_a_server_s_prediction_takes_no_criterion_of_a_client(override: str) -> None:
    with pytest.raises(AppRepositoryError, match="no 'outputs_criterions' in a prediction"):
        app_repository_module.check_client_overrides(_SERVED, [override], _MANIFEST)


def test_what_a_server_refuses_stays_a_set_of_this_machine() -> None:
    """What a server refuses of a client, the resolver of every local ``--set`` applies: an app's own ``set``, a
    session's ``config_overrides``, ``infer --set``."""
    elsewhere = "Predictor.outputs_dataset.out.OutputDataset.dataset_filename=/elsewhere/Out:mha"
    refused = [elsewhere, "loss=os:system", "models.0.ref=/srv/models/model.pt"]
    for override in refused:
        with pytest.raises(AppRepositoryError):
            app_repository_module.check_client_overrides(_SERVED, [override], _MANIFEST)
    data = copy.deepcopy(_SERVED)
    app_repository_module.apply_overrides(data, refused, lambda config: None)
    assert data["Predictor"]["outputs_dataset"]["out"]["OutputDataset"]["dataset_filename"] == "/elsewhere/Out:mha"
    assert data["Predictor"]["Model"]["Net"]["loss"] == "os:system"
    assert data["Predictor"]["Model"]["Net"]["models"]["0"]["ref"] == "/srv/models/model.pt"


def test_a_server_s_fine_tune_takes_no_mapping() -> None:
    data = {"Trainer": {"Model": {"classpath": "module:Net", "Net": {"outputs_criterions": {}}}}}
    app_repository_module.check_client_overrides(data, ["lr=0.1", "channels=[1, 2]"], {}, training=True)
    for override in ("outputs_criterions={out: {}}", "schedulers=[{Cosine: {}}]", ".={}"):
        with pytest.raises(AppRepositoryError, match="no mapping"):
            app_repository_module.check_client_overrides(data, [override], {}, training=True)


def test_reading_an_app_s_model_leaves_none_of_its_modules_to_the_next_app(tmp_path: Path) -> None:
    metadata = {"display_name": "N", "description": "N", "short_description": "N", "tta": 0, "mc_dropout": 0}
    widths = {}
    for name, width in (("a", 2), ("b", 3)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "app.json").write_text(json.dumps(metadata), encoding="utf-8")
        (tmp_path / name / "blocks_of_an_app.py").write_text(f"WIDTH = {width}\n", encoding="utf-8")
        (tmp_path / name / "model.py").write_text(
            "from blocks_of_an_app import WIDTH\n\n\nclass Net:\n    width = WIDTH\n", encoding="utf-8"
        )
        app = app_repository_module.LocalAppRepositoryFromDirectory(tmp_path, name)
        widths[name] = app._import_model_class("model", "Net", ["model.py"]).width
    assert widths == {"a": 2, "b": 3}
    assert "blocks_of_an_app" not in sys.modules
