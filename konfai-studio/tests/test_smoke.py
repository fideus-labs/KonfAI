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

"""Smoke tests: the package imports, the CLI is wired, the BFF answers, and it serves the built front."""

from pathlib import Path

import pytest

pytest.importorskip("fastapi")
import konfai_studio
from konfai_studio.server import WEB_DIR, app
from starlette.testclient import TestClient


def test_package_imports() -> None:
    assert konfai_studio.__file__


def test_cli_entrypoint_is_callable() -> None:
    from konfai_studio.cli import main

    assert callable(main)


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200


def test_serves_the_built_frontend() -> None:
    """The wheel must ship the built front (``web/index.html``); serving "/" is that guarantee.

    Skips only when the front has not been built in this tree (a source checkout without ``npm run
    build``); the release wheel always carries it, and CI builds it before the test.
    """
    if not (Path(WEB_DIR) / "index.html").is_file():
        pytest.skip("frontend not built in this tree (run `npm --prefix frontend run build`)")
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers.get("content-type", "")


def test_an_unbuilt_front_names_the_build_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import konfai_studio.server as server

    monkeypatch.setattr(server, "WEB_DIR", tmp_path)
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 503
    assert "npm --prefix konfai-studio/frontend run build" in response.json()["detail"]


def test_a_workspace_created_outside_studio_joins_the_rail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """konfai-mcp creates workspaces from the command line too. Adopted only at startup, one appeared
    nowhere in a running Studio, and no amount of clicking would reveal it."""
    from konfai_studio.registry import _Registry

    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path))
    registry = _Registry()
    registry.load()
    assert registry.names() == []

    (tmp_path / "sessions" / "made-elsewhere").mkdir(parents=True)

    assert registry.names() == ["made-elsewhere"]


def test_a_certfile_without_its_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Half a TLS pair cannot serve; uvicorn would fail after the sockets are already claimed: refuse
    at the CLI, where the message can still name the missing flag."""
    from konfai_studio.cli import main

    monkeypatch.setattr("sys.argv", ["konfai-studio", "--ssl-certfile", "studio.crt"])
    with pytest.raises(SystemExit):
        main()


def test_an_empty_tls_flag_is_refused_not_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unset shell variable in the documented one-liner passes ''; uvicorn treats '' as no-TLS, so
    accepting it would bring the server up in plain HTTP with the token on the wire."""
    from konfai_studio.cli import main

    monkeypatch.setattr("sys.argv", ["konfai-studio", "--ssl-certfile", "", "--ssl-keyfile", ""])
    with pytest.raises(SystemExit):
        main()


def test_a_catalogue_that_could_not_be_read_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    """An App Zoo with no app and a konfai-mcp that did not answer are two different screens."""
    import konfai_studio.server as server

    async def unreachable(*_: object) -> tuple[bool, str]:
        return False, "[Errno 2] No such file or directory: 'konfai-mcp'"

    monkeypatch.setattr(server, "call_mcp_tool", unreachable)
    with TestClient(app) as client:
        answer = client.get("/api/apps").json()
    assert answer["ok"] is False and answer["apps"] == [] and "konfai-mcp" in answer["detail"]


def test_an_hf_app_picture_comes_from_what_the_catalogue_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio serves each picture in its own process: a Hugging Face app's is read from what the catalogue
    downloaded, never downloaded itself, even when the Hub does not answer."""
    import importlib.metadata
    import json
    from types import SimpleNamespace

    from huggingface_hub import constants
    from konfai_apps import app_repository

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    app_repository._release_tag.cache_clear()  # Studio's process never listed a repository
    installed = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: "1.9.0" if name == "konfai-apps" else installed(name)
    )
    calls: list[str] = []

    def hub(name: str, local=None):  # a Hub that does not answer; what the cache holds is still read
        def call(*args, local_files_only: bool = False, **kwargs):
            if local_files_only:
                return local(*args, local_files_only=True, **kwargs)
            calls.append(name)
            raise ConnectionError("the Hub does not answer")

        return call

    for name in ("hf_hub_download", "snapshot_download"):
        monkeypatch.setattr(app_repository, name, hub(name, getattr(app_repository, name)))
    monkeypatch.setattr(
        app_repository, "HfApi", lambda: SimpleNamespace(list_repo_tree=hub("tree"), list_repo_refs=hub("refs"))
    )

    # What a catalogue left: the app files of main but the checkpoint.
    commit = "0123abcd" * 5
    snapshot = tmp_path / "hub" / "models--org--seg" / "snapshots" / commit
    manifest = {"display_name": "CT", "description": "CT", "short_description": "CT", "tta": 0, "mc_dropout": 0}
    for name, text in {"CT/app.json": json.dumps(manifest), "CT/preview.webp": "webp"}.items():
        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
        (snapshot / name).write_text(text, encoding="utf-8")
    (snapshot.parent.parent / "refs").mkdir()
    (snapshot.parent.parent / "refs" / "main").write_text(commit, encoding="utf-8")

    with TestClient(app) as client:
        response = client.get("/api/apps/picture", params={"ref": "org/seg:CT"})
        outside = client.get("/api/apps/picture", params={"ref": "org/seg:CT", "name": "app.json"})
    assert (response.status_code, response.content) == (200, b"webp")
    assert outside.status_code == 404  # the pictures of the contract, not the files of the app
    assert "hf_hub_download" not in calls and "snapshot_download" not in calls


def test_the_deploy_pane_reads_an_apps_web_folder_and_nothing_outside_it(tmp_path: Path) -> None:
    import json

    pytest.importorskip("konfai_apps")
    manifest = {"display_name": "CT", "description": "CT", "short_description": "CT", "tta": 0, "mc_dropout": 0}
    (tmp_path / "CT").mkdir()
    (tmp_path / "CT" / "app.json").write_text(json.dumps(manifest), encoding="utf-8")
    ref = str(tmp_path / "CT")
    with TestClient(app) as client:
        refused = client.get("/api/apps/web", params={"ref": ref})
        assert refused.status_code == 404 and "no in-browser build" in refused.json()["detail"]

        entry = {"name": "CT", "engine": "konfai-edge", "runtime": "CT/engine", "variants": [{"weights": "CT"}]}
        (tmp_path / "web" / "CT").mkdir(parents=True)
        (tmp_path / "web" / "catalog.json").write_text(json.dumps({"format": 1, "apps": [entry]}), encoding="utf-8")
        (tmp_path / "web" / "CT" / "prediction.json").write_text("{}", encoding="utf-8")
        assert client.get("/api/apps/web", params={"ref": ref}).json() == entry
        served = client.get("/api/apps/web/file", params={"ref": ref, "path": "CT/prediction.json"})
        assert (served.status_code, served.text) == (200, "{}")
        assert client.get("/api/apps/web/file", params={"ref": ref, "path": "CT/model_0.bpk"}).status_code == 404
        for outside in ("../CT/app.json", "/etc/passwd", "CT//prediction.json", "CT\\prediction.json"):
            assert client.get("/api/apps/web/file", params={"ref": ref, "path": outside}).status_code == 400
