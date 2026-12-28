# Copyright (c) 2026 Valentin Boussot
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

"""Test bootstrap for the standalone `konfai-apps` package.

These tests live in a subpackage of the monorepo, so we add both the repo root
and the standalone package root to `sys.path` to support local `pytest`
invocations without requiring a prior editable install.
"""

import codecs
import locale
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
KONFAI_APPS_ROOT = REPO_ROOT / "konfai-apps"

for path in (REPO_ROOT, KONFAI_APPS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture
def ascii_locale():
    """The locale's encoding set to ASCII: a file opened without an encoding takes it, as it takes the
    ANSI code page on Windows, and any character outside it fails there the same way."""
    if sys.flags.utf8_mode:
        pytest.skip("UTF-8 mode ignores the locale's encoding")
    previous = locale.setlocale(locale.LC_CTYPE)
    locale.setlocale(locale.LC_CTYPE, "C")
    try:
        if codecs.lookup(locale.getencoding()).name == "utf-8":
            pytest.skip("this platform's C locale is UTF-8")
        yield
    finally:
        locale.setlocale(locale.LC_CTYPE, previous)


class _HubFolder(SimpleNamespace):
    pass


class FakeHub:
    """The Hugging Face Hub serving ``root/<repo_id>/<path>``, a download landing in ``cache`` as huggingface_hub lays
    it out: a snapshot per commit, ``refs/main`` naming :attr:`COMMIT`. :attr:`sha256` names the files LFS holds, by
    their content's hash; git holds the others."""

    COMMIT = "0123abcd" * 5

    def __init__(self, root: Path, cache: Path) -> None:
        self.root, self.cache = root, cache
        self.sha256: dict[str, str] = {}

    def snapshot(self, repo_id: str, revision: str | None = None) -> Path:
        return self.cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / (revision or self.COMMIT)

    def commit(self, revision: str | None) -> str:
        """The commit ``revision`` names: itself when it is one, :attr:`COMMIT` for a branch or a tag."""
        return revision if revision and re.fullmatch(r"[0-9a-f]{40}", revision) else self.COMMIT

    def resolve(self, repo_id: str, revision: str | None) -> str:
        """The commit a download at ``revision`` reads. As huggingface_hub, a branch or a tag records it in ``refs``
        before any file is there; a commit records nothing."""
        commit = self.commit(revision)
        if commit != revision:
            refs = self.cache / f"models--{repo_id.replace('/', '--')}" / "refs"
            refs.mkdir(parents=True, exist_ok=True)
            (refs / (revision or "main")).write_text(commit, encoding="utf-8")
        return commit

    def fetch(self, repo_id: str, filename: str, revision: str | None = None) -> str:
        """``filename`` of ``repo_id`` downloaded at ``revision`` (``main`` by default): its path in the cache."""
        commit = self.resolve(repo_id, revision)
        path = self.snapshot(repo_id, commit) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.root / repo_id / filename, path)
        return str(path)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeHub:
    """konfai-apps reading a :class:`FakeHub`; a read of its cache alone (``local_files_only``) is huggingface_hub's."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from konfai_apps import app_repository

    fake = FakeHub(tmp_path / "hub_repositories", tmp_path / "hub")

    def list_repo_tree(repo_id, path_in_repo=None, recursive=False, revision=None, repo_type=None):
        base = fake.root / repo_id
        entries = sorted((base / (path_in_repo or "")).glob("**/*" if recursive else "*"))
        return iter(
            (_HubFolder if e.is_dir() else SimpleNamespace)(path=e.relative_to(base).as_posix()) for e in entries
        )

    def model_info(repo_id, revision=None, files_metadata=False):
        base = fake.root / repo_id
        names = [f.relative_to(base).as_posix() for f in base.rglob("*") if f.is_file()]
        return SimpleNamespace(
            sha=fake.commit(revision),
            siblings=[
                SimpleNamespace(
                    rfilename=name,
                    lfs=SimpleNamespace(sha256=fake.sha256[name]) if name in fake.sha256 else None,
                    blob_id=name.replace("/", "-"),
                )
                for name in names
            ],
        )

    def snapshot(repo_id, revision=None, allow_patterns=(), local_files_only=False, **kwargs):
        if local_files_only:
            return snapshot_download(repo_id, revision=revision, local_files_only=True, **kwargs)
        commit = fake.resolve(repo_id, revision)
        for name in allow_patterns:
            fake.fetch(repo_id, name, commit)
        return str(fake.snapshot(repo_id, commit))

    def download(repo_id, filename, revision=None, local_files_only=False, **kwargs):
        if local_files_only:
            return hf_hub_download(
                repo_id=repo_id, filename=filename, revision=revision, local_files_only=True, **kwargs
            )
        return fake.fetch(repo_id, filename, revision)

    monkeypatch.setattr(app_repository.constants, "HF_HUB_CACHE", str(fake.cache))
    monkeypatch.setattr(app_repository, "_release_tag", lambda repo_id: None)
    monkeypatch.setattr(app_repository, "RepoFolder", _HubFolder)
    monkeypatch.setattr(
        app_repository, "HfApi", lambda: SimpleNamespace(list_repo_tree=list_repo_tree, model_info=model_info)
    )
    monkeypatch.setattr(app_repository, "snapshot_download", snapshot)
    monkeypatch.setattr(app_repository, "hf_hub_download", download)
    return fake
