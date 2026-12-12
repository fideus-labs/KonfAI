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

"""FidLab's routes: the experiments a checkout records, read as they are, and a run started through fabro."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from konfai_studio import server
from starlette.testclient import TestClient

STATE = {
    "plan": {"method": "reg@Preset", "family": "lung", "budget": {"evaluations": 4, "gpu_seconds": 3600}},
    "baseline": "h0",
    "history": ["h0", "h1"],
    "spent": {"evaluations": 2, "gpu_seconds": 900.0},
    "datasets": {"LungCT": 10},
    "noise": {"main": {"LungCT": "tre"}, "thresholds": {"LungCT": {"tre": 0.5, "folds": 0.001}}},
    "labels": {
        "h2": {"alias": "coarse", "round": 1, "set": ["grid=8"], "gpu_seconds": 400.0},
        "h1": {
            "alias": "smooth",
            "round": 1,
            "set": ["weight=2"],
            "gpu_seconds": 500.0,
            "datasets": {"LungCT": {"tre": 1.5, "folds": 0.0}},
            "vs_baseline": {
                "main": {"gain": 3.0, "interval": [1.0, 5.0], "p_better": 0.99, "p_worse": 0.0},
                "datasets": {"LungCT": {"measure": "tre", "delta": 1.5, "p_better": 0.99, "p_worse": 0.0}},
            },
        },
    },
}


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "experiments" / "2026-12-01-lung"
    (folder / "results").mkdir(parents=True)
    (folder / "rounds").mkdir()
    (folder / "rounds" / "1.json").write_text("{}")
    (folder / "results" / "history.json").write_text("[]")  # a list beside the numbered rounds: not a state
    (folder / "results" / "1.json").write_text(json.dumps(STATE))
    (folder / "request.md").write_text("# request")
    (folder / "protocol.md").write_text("# protocol")
    (tmp_path / "experiments" / "study.0").mkdir()
    monkeypatch.setenv("KONFAI_STUDIO_FIDLAB", str(tmp_path))
    return tmp_path


def test_without_a_checkout_studio_shows_nothing_of_fidlab(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KONFAI_STUDIO_FIDLAB", raising=False)
    client = TestClient(server.app)
    assert client.get("/api/fidlab").json() == {"configured": False, "experiments": []}
    assert client.get("/api/fidlab/experiment", params={"name": "x"}).status_code == 404
    assert client.post("/api/fidlab/runs", json={"experiment": "x", "goal": "g"}).status_code == 404


def test_an_experiment_is_read_as_its_folder_records_it(lab: Path) -> None:
    client = TestClient(server.app)
    listed = client.get("/api/fidlab").json()
    assert [e["name"] for e in listed["experiments"]] == ["2026-12-01-lung", "study.0"]
    assert listed["experiments"][0]["stage"] == "rounds" and listed["experiments"][1]["stage"] is None

    page = client.get("/api/fidlab/experiment", params={"name": "2026-12-01-lung"}).json()
    assert page["method"] == "reg@Preset" and page["steps"]["noise"] and not page["steps"]["report"]
    assert page["noise"] == {"LungCT": {"measure": "tre", "threshold": 0.5}}
    smooth = next(t for t in page["tries"] if t["alias"] == "smooth")
    assert smooth["main"]["gain"] == 3.0 and smooth["datasets"]["LungCT"]["value"] == 1.5
    assert page["history"][-1] == smooth["label"] and page["documents"] == {
        "request": "# request",
        "protocol": "# protocol",
    }

    for outside in ("../experiments/2026-12-01-lung", "..", ".git", "a/b"):
        assert client.get("/api/fidlab/experiment", params={"name": outside}).status_code == 404


@pytest.mark.skipif(sys.platform == "win32", reason="the fake fabro is a shell script")
def test_a_run_goes_through_fabro_and_never_approves_its_own_gates(lab: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fabro = lab / "fabro"
    fabro.write_text('#!/bin/sh\n[ "$1" = run ] || exit 3\nprintf "%s\\n" "$@" > "$PWD/argv"\necho 01RUN\n')
    fabro.chmod(0o755)
    monkeypatch.setenv("PATH", f"{lab}{os.pathsep}{os.environ['PATH']}")
    client = TestClient(server.app)

    started = client.post("/api/fidlab/runs", json={"experiment": "2026-12-06-new", "goal": "--tune the lung preset"})
    assert started.json() == {"experiment": "2026-12-06-new", "run": "01RUN"}
    argv = (lab / "argv").read_text().splitlines()
    assert argv[:2] == ["run", "research"] and "experiment=2026-12-06-new" in argv
    assert "--goal=--tune the lung preset" in argv and "--auto-approve" not in argv

    refused = {"2026-12-01-lung": 409, "../x": 400, "-I": 400}
    for name, status in refused.items():
        assert client.post("/api/fidlab/runs", json={"experiment": name, "goal": "g"}).status_code == status
    assert client.post("/api/fidlab/runs", json={"experiment": "ok", "goal": " "}).status_code == 400

    fabro.write_text("#!/bin/sh\necho 'no server at 127.0.0.1:32276' >&2\nexit 1\n")
    down = client.post("/api/fidlab/runs", json={"experiment": "2026-12-06-other", "goal": "g"})
    assert down.status_code == 502 and "no server" in down.json()["detail"]
