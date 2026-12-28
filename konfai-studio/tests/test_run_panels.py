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

"""What the right panel reads off disk: which runs it can compare, and how it names and scores them.

A run's outputs land in a different place for each kind, and these panels are where that difference
shows: the leaderboard ranks evaluations, so the config diff beside it has to find an evaluation's
config, and the scores table has to tell two evaluations of the same app apart.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import SimpleITK

pytest.importorskip("fastapi")
from konfai_studio import server
from konfai_studio.server import _read_eval_metrics
from starlette.testclient import TestClient


@pytest.fixture(autouse=True)
def workspace(tmp_path: Path) -> Path:
    session = tmp_path / "sessions" / "exp"
    session.mkdir(parents=True)
    return session


def metric_file(run_dir: Path, *, directions: dict[str, str], means: dict[str, float], cases: int = 1) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "Metric_TRAIN.json").write_text(
        json.dumps(
            {
                "case": {name: {f"P{i:03d}": value for i in range(cases)} for name, value in means.items()},
                "aggregates": {name: {"mean": value, "std": 0.0} for name, value in means.items()},
                "directions": directions,
            }
        ),
        encoding="utf-8",
    )


def directions_of(runs: list[dict[str, Any]], metric: str) -> set[str]:
    return {row["direction"] for run in runs for row in run["metrics"] if row["name"] == metric}


def test_two_runs_the_leaderboard_ranks_are_diffed_by_their_configs(workspace: Path) -> None:
    """The panel offers to diff the configs of any two runs it ranks, a job record or not."""
    for run, epochs in (("RUN_A", 1), ("RUN_B", 2)):
        config = workspace / "Statistics" / run / "Config_0.yml"
        config.parent.mkdir(parents=True)
        config.write_text(f"Trainer:\n  epochs: {epochs}\n", encoding="utf-8")

    with TestClient(server.app) as client:
        runs = {"session": "exp", "run_a": "RUN_A"}
        diff = client.get("/api/run/config_diff", params={**runs, "run_b": "RUN_B"}).json()
        refused = client.get("/api/run/config_diff", params={**runs, "run_b": "Statistics/RUN_B"}).json()

    assert diff["ok"] is True and diff["identical"] is False and "+  epochs: 2" in diff["diff"]
    assert refused == {"ok": False, "detail": "no config snapshot found for 'Statistics/RUN_B'"}


def test_a_metric_whose_name_carries_no_component_is_kept(workspace: Path) -> None:
    """Component rows are folded into their parent by stripping the last ``:`` segment. A name with no
    separator matched itself, so a metric declared as a bare word vanished from the table."""
    metric_file(workspace / "Evaluations" / "run", directions={"Dice": "max"}, means={"Dice": 0.9})

    assert [row["name"] for run in _read_eval_metrics("exp") for row in run["metrics"]] == ["Dice"]


def test_a_component_row_is_still_folded_into_its_parent(workspace: Path) -> None:
    metric_file(
        workspace / "Evaluations" / "run",
        directions={"out:tgt:Dice": "max"},
        means={"out:tgt:Dice": 0.9, "out:tgt:Dice:1": 0.8, "out:tgt:Dice:2": 1.0},
    )

    assert [row["name"] for run in _read_eval_metrics("exp") for row in run["metrics"]] == ["out:tgt:Dice"]


# --- how the scores table names and scores runs ------------------------------------------------------


def test_two_evaluations_of_one_app_are_told_apart(workspace: Path) -> None:
    """Named after their parent directory, every evaluation of ImpactSynth read 'ImpactSynth': four
    different runs stacked as four indistinguishable cards. The trial directory tells them apart, and
    it is the name konfai-mcp ranks them under, so the table and the leaderboard beside it agree."""
    for job in ("eval_MR-9afa86c0", "eval_MR-071a5900"):
        metric_file(workspace / "AppEvaluations" / job / "ImpactSynth", directions={"MAE": "min"}, means={"MAE": 1.0})

    assert {run["run"] for run in _read_eval_metrics("exp")} == {"eval_MR-9afa86c0", "eval_MR-071a5900"}


def test_a_session_root_evaluation_keeps_its_plain_name(workspace: Path) -> None:
    """The output root names the KIND, which the panel already says; only what identifies the run stays."""
    metric_file(workspace / "Evaluations" / "ImpactSynth", directions={"MAE": "min"}, means={"MAE": 1.0})

    assert [run["run"] for run in _read_eval_metrics("exp")] == ["ImpactSynth"]


def test_a_region_scout_measured_is_no_run(workspace: Path) -> None:
    """Scout keeps the evaluation of each region it measures under the session: the leaderboard ranks none."""
    region = workspace / "Scout" / "demo" / "work" / "konfai" / "m001" / "Evaluations" / "region"
    metric_file(region, directions={"Dice": "max"}, means={"Dice": 0.1})
    metric_file(workspace / "Evaluations" / "run", directions={"Dice": "max"}, means={"Dice": 0.9})

    assert [run["run"] for run in _read_eval_metrics("exp")] == ["run"]


def test_one_metric_has_one_direction_across_the_whole_session(workspace: Path) -> None:
    """A direction is a property of the criterion, not of the run. Runs predating a criterion's
    `maximize` flag declared the opposite, so the same PSNR read '↓' on one card and '↑' on the next,
    each contradicting the leaderboard beside them."""
    old = workspace / "AppEvaluations" / "eval_old" / "ImpactSynth"
    new = workspace / "AppEvaluations" / "eval_new" / "ImpactSynth"
    metric_file(old, directions={"PSNR": "min"}, means={"PSNR": 30.0})
    metric_file(new, directions={"PSNR": "max"}, means={"PSNR": 35.0})
    # The newest declaration wins. Explicit distinct mtimes: touch() can land both files on the
    # same filesystem timestamp, and a tie reads the wrong direction first.
    os.utime(old / "Metric_TRAIN.json", (1_000_000_000, 1_000_000_000))
    os.utime(new / "Metric_TRAIN.json", (1_000_000_100, 1_000_000_100))

    assert directions_of(_read_eval_metrics("exp"), "PSNR") == {"max"}


def test_a_metric_carries_the_median_konfai_writes(workspace: Path) -> None:
    from konfai.evaluator import Statistics

    metric_file(workspace / "Evaluations" / "run", directions={"Dice": "max"}, means={"Dice": 0.9})
    path = workspace / "Evaluations" / "run" / "Metric_TRAIN.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["aggregates"]["Dice"] = Statistics.get_statistic([0.5, 0.8, 0.9])
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert _read_eval_metrics("exp")[0]["metrics"][0]["50pc"] == 0.8


# --- what a deleted session, and a started TensorBoard, owe the caller ---------------------------------


def test_a_workspace_that_survives_deletion_is_not_forgotten(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Forgetting a directory that is still there makes the session reappear on the next listing,
    which reads as a delete that silently did nothing."""
    import konfai_studio.paths as paths
    from konfai_studio.registry import _Registry

    registry = _Registry()
    registry.load()
    assert registry.names() == ["exp"]

    monkeypatch.setattr(paths.shutil, "rmtree", lambda *a, **k: None)  # a delete that cannot complete
    assert asyncio.run(registry.remove("exp")) is False
    assert registry.names() == ["exp"]


def test_a_run_without_a_log_yet_shows_no_images_of_another(workspace: Path) -> None:
    from konfai_studio.tensorboard import _tb_image_dir

    (workspace / "Statistics" / "before" / "tb").mkdir(parents=True)

    assert _tb_image_dir("exp", "Statistics/before") is not None
    assert _tb_image_dir("exp", "") is None


def test_two_requests_share_one_tensorboard(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from konfai_studio import tensorboard

    (workspace / "Statistics" / "run" / "tb").mkdir(parents=True)
    started: list[Any] = []

    class Proc:
        def __init__(self, *_: object, **__: object) -> None:
            started.append(self)

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            return None

    async def twice() -> list[dict[str, Any]]:
        return await asyncio.gather(tensorboard.tensorboard_link("exp"), tensorboard.tensorboard_link("exp"))

    monkeypatch.setattr(tensorboard.shutil, "which", lambda _: "tensorboard")
    monkeypatch.setattr(tensorboard.subprocess, "Popen", Proc)
    monkeypatch.setattr(tensorboard, "_answers", lambda proc, port: time.sleep(0.1) is None)
    try:
        first, second = asyncio.run(twice())
        assert first["ok"] and first == second and len(started) == 1
    finally:
        tensorboard.reap_tb_servers()


def test_what_a_long_list_leaves_out_is_counted(workspace: Path) -> None:
    (workspace / "Checkpoints" / "run").mkdir(parents=True)
    for n in range(510):
        (workspace / "Checkpoints" / "run" / f"{n:03d}.pt").touch()

    with TestClient(server.app) as client:
        listed = client.get("/api/experiment/ls", params={"session": "exp", "path": "Checkpoints/run"}).json()
        browsed = client.get("/api/browse", params={"path": str(workspace / "Checkpoints" / "run")}).json()
        held = client.get("/api/experiment", params={"session": "exp"}).json()["checkpoints"]

    assert (len(listed["files"]), listed["unlisted"]) == (len(browsed["files"]), browsed["unlisted"]) == (500, 10)
    assert len(held) == 510


def test_tensorboard_waits_for_its_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """Popen returns long before the port listens, and a URL handed over early opens a browser error
    page that only a reload clears."""
    from konfai_studio.tensorboard import _answers

    class Proc:
        def poll(self) -> None:
            return None

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    port = server.getsockname()[1]

    assert _answers(Proc(), port, timeout=0.3) is False  # bound but not listening
    server.listen(1)
    assert _answers(Proc(), port, timeout=2.0) is True
    server.close()


def test_tensorboard_gives_up_when_the_process_dies(monkeypatch: pytest.MonkeyPatch) -> None:
    from konfai_studio.tensorboard import _answers

    class Dead:
        def poll(self) -> int:
            return 1

    assert _answers(Dead(), 1, timeout=5.0) is False  # returns at once, not after the timeout


def test_health_survives_a_tool_registry_that_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """The front paints the whole status bar 'offline' when /api/health fails, and the tool count is a
    caption on it: counting must never be able to take the bar down."""
    server._tool_count.cache_clear()
    monkeypatch.setattr(server.asyncio, "run", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no registry")))
    with TestClient(server.app) as client:
        payload = client.get("/api/health").json()

    assert payload["status"] == "ok" and payload["tools"] == 0
    server._tool_count.cache_clear()


def test_saving_a_config_that_changed_underneath_is_refused(workspace: Path) -> None:
    """The agent and every workflow write configs too (KonfAI resolves defaults back into the file).
    An editor opened before that write holds a stale text, and Save would put it back."""
    config = workspace / "Config.yml"
    config.write_text("Trainer:\n  epochs: 10\n", encoding="utf-8")
    opened = config.read_text(encoding="utf-8")

    with TestClient(server.app) as client:
        edit = {"session": "exp", "name": "Config.yml", "content": "Trainer:\n  epochs: 99\n"}
        assert client.post("/api/config/save", json={**edit, "base": opened}).status_code == 200
        assert config.read_text(encoding="utf-8") == edit["content"]

        config.write_text("Trainer:\n  epochs: 50\n", encoding="utf-8")  # the agent edits it meanwhile
        refused = client.post("/api/config/save", json={**edit, "base": opened})
        assert refused.status_code == 409
        assert config.read_text(encoding="utf-8") == "Trainer:\n  epochs: 50\n"  # the agent's edit survives

        # A caller that sends no base is saying it has not read the file: unconditional, as before.
        assert client.post("/api/config/save", json=edit).status_code == 200


def test_the_rail_reads_a_run_the_way_its_panel_does(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relaunch appends to the log the finished record owns. The panel calls that running; a rail dot
    saying 'done' next to it is the interface contradicting itself."""
    log = workspace / "Statistics" / "MR2CT" / "log_0.txt"
    log.parent.mkdir(parents=True)
    log.write_text("Training : 12% 6/50\n", encoding="utf-8")
    job = workspace / ".konfai_mcp" / "jobs" / "job-1"
    job.mkdir(parents=True)
    (job / "job.json").write_text(
        json.dumps(
            {
                "job_id": "job-1",
                "kind": "train",
                "run_name": "MR2CT",
                "runtime_log_path": str(log),
                "status": "done",
                "created_at": 1000.0,
                "finished_at": 1100.0,  # long over; the log above was written just now
                "pid": os.getpid(),
            }
        ),
        encoding="utf-8",
    )

    with TestClient(server.app) as client:
        assert client.get("/api/sessions/status").json()["statuses"]["exp"] == "running"


def test_an_export_refuses_to_merge_into_an_app_bundle(workspace: Path, tmp_path: Path) -> None:
    """Bundle and export both write <chosen folder>/<experiment>, so aiming them at one place merged an
    export into the bundle: the result stopped being a usable bundle and nothing said so."""
    (workspace / "Config.yml").write_text("Trainer: {}\n", encoding="utf-8")
    out = tmp_path / "shared"
    (out / "exp").mkdir(parents=True)
    (out / "exp" / "app.json").write_text('{"name": "exp"}', encoding="utf-8")

    with TestClient(server.app) as client:
        payload = client.post("/api/sessions/export", json={"session": "exp", "output": str(out)}).json()

    assert payload["ok"] is False and "app bundle" in payload["result"]
    assert sorted(p.name for p in (out / "exp").iterdir()) == ["app.json"]  # nothing was copied over it

    fresh = tmp_path / "clean"
    with TestClient(server.app) as client:
        ok = client.post("/api/sessions/export", json={"session": "exp", "output": str(fresh)}).json()

    assert ok["ok"] is True and (fresh / "exp" / "Config.yml").is_file()


def _sent_volume(path: Path) -> Any:
    with TestClient(server.app) as client:
        return client.get("/files/volume", params={"path": str(path)})


@pytest.mark.parametrize("compressed", [False, True])
def test_a_volume_whose_pixels_are_apart_is_sent_as_one_file(tmp_path: Path, compressed: bool) -> None:
    image = SimpleITK.GetImageFromArray(np.arange(24, dtype=np.int16).reshape(2, 3, 4))
    image.SetSpacing((1.0, 2.0, 3.0))
    SimpleITK.WriteImage(image, tmp_path / "CT.mhd", compressed)
    alone = tmp_path / "alone" / "CT.mha"  # away from the pixels
    alone.parent.mkdir()
    alone.write_bytes(_sent_volume(tmp_path / "CT.mhd").content)
    sent = SimpleITK.ReadImage(alone)
    assert sent.GetSpacing() == image.GetSpacing()
    assert np.array_equal(SimpleITK.GetArrayFromImage(sent), SimpleITK.GetArrayFromImage(image))


@pytest.mark.parametrize(
    "pixels",
    [
        "../other.raw",
        "../../other",
        "{root}/other.raw",
        "in/CT.raw",
        "LIST",
        "CT_%d.raw",
        "Config.yml",
        "no.raw",
    ],
)
def test_a_volume_header_opens_no_file_but_the_pixels_beside_it(tmp_path: Path, pixels: str) -> None:
    case = tmp_path / "case"
    (case / "in").mkdir(parents=True)
    for file in ("other.raw", "case/in/CT.raw", "case/LIST", "case/CT_%d.raw", "case/Config.yml"):
        (tmp_path / file).write_text("not for the viewer", encoding="utf-8")
    pixels = pixels.format(root=tmp_path)
    (case / "CT.mhd").write_text(f"NDims = 1\nDimSize = 2\nElementDataFile = {pixels}\n", encoding="utf-8")
    answer = _sent_volume(case / "CT.mhd")
    assert (answer.status_code, pixels in answer.json()["detail"]) == (415, True)


def test_a_volume_linked_file_by_file_is_sent_with_its_pixels(tmp_path: Path) -> None:
    (tmp_path / "links").mkdir()
    for name, content in (("CT.mhd", b"DimSize = 2\nElementDataFile = CT.raw\n"), ("CT.raw", b"\1\2")):
        (tmp_path / name).write_bytes(content)
        (tmp_path / "links" / name).symlink_to(tmp_path / name)
    assert _sent_volume(tmp_path / "links" / "CT.mhd").content == b"DimSize = 2\nElementDataFile = LOCAL\n\1\2"


def test_a_volume_that_skips_the_start_of_its_pixels_is_refused(tmp_path: Path) -> None:
    (tmp_path / "CT.raw").write_bytes(b"\0\0\1\2")
    (tmp_path / "CT.mhd").write_text("DimSize = 2\nHeaderSize = 2\nElementDataFile = CT.raw\n", encoding="utf-8")
    answer = _sent_volume(tmp_path / "CT.mhd")
    assert (answer.status_code, "HeaderSize" in answer.json()["detail"]) == (415, True)
