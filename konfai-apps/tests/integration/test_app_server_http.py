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

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

# Before importing anything that pulls in FastAPI (app_server, the TestClient): a module-level import runs
# at collection, so pytestmark would skip too late and collection would error when FastAPI is absent.
pytest.importorskip("fastapi")

import konfai_apps.app_server as app_server
from fastapi.testclient import TestClient


def _make_job(job_id: str, status: str, zip_path: Path | None = None) -> app_server.Job:
    job = app_server.Job(
        job_id=job_id,
        app_name="demo",
        run_dir=Path(f"/tmp/{job_id}"),
        input_dir=Path(f"/tmp/{job_id}_in"),
        output_dir=Path(f"/tmp/{job_id}_out"),
        zip_path=zip_path or Path(f"/tmp/{job_id}.zip"),
    )
    job.status = status
    return job


@pytest.fixture
def client() -> TestClient:
    with TestClient(app_server.app) as test_client:
        yield test_client


def test_health_endpoint_enforces_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KONFAI_API_TOKEN", "secret")

    with TestClient(app_server.app) as client:
        missing = client.get("/health")
        wrong = client.get("/health", headers={"Authorization": "Bearer wrong"})
        ok = client.get("/health", headers={"Authorization": "Bearer secret"})

    assert missing.status_code == 401
    assert missing.json()["detail"] == "Missing bearer token"
    assert wrong.status_code == 401
    assert wrong.json()["detail"] == "Invalid token"
    assert ok.status_code == 200
    assert ok.json() == {"status": "ok"}


def test_available_devices_endpoint_returns_visible_gpu_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setattr(app_server.konfai, "get_available_devices", lambda: ([0, 2], ["GPU0", "GPU2"]))

    with TestClient(app_server.app) as client:
        response = client.get("/available_devices")

    assert response.status_code == 200
    assert response.json() == {"devices_index": [0, 2], "devices_name": ["GPU0", "GPU2"]}


def test_job_endpoints_report_unknown_job_as_404(client: TestClient) -> None:
    status_response = client.get("/jobs/missing")
    result_response = client.get("/jobs/missing/result")

    assert status_response.status_code == 404
    assert status_response.json()["detail"] == "Unknown job_id"
    assert result_response.status_code == 404
    assert result_response.json()["detail"] == "Unknown job_id"


def test_job_result_endpoint_reports_pending_and_done_jobs(
    client: TestClient,
    tmp_path: Path,
) -> None:
    previous_jobs = dict(app_server.JOBS)
    pending_job = _make_job("pending", "running")
    zip_path = tmp_path / "result.zip"
    zip_path.write_bytes(b"PK\x03\x04demo")
    done_job = _make_job("done", "done", zip_path=zip_path)
    app_server.JOBS.clear()
    app_server.JOBS[pending_job.job_id] = pending_job
    app_server.JOBS[done_job.job_id] = done_job

    try:
        pending = client.get(f"/jobs/{pending_job.job_id}/result")
        done = client.get(f"/jobs/{done_job.job_id}/result")
    finally:
        app_server.JOBS.clear()
        app_server.JOBS.update(previous_jobs)

    assert pending.status_code == 202
    assert pending.json() == {"job_id": "pending", "status": "running"}
    assert done.status_code == 200
    assert done.content == b"PK\x03\x04demo"
    assert done.headers["content-type"] == "application/zip"


@pytest.fixture
def submit(monkeypatch: pytest.MonkeyPatch):
    """POST a job with its execution stubbed; yields the client and the ``(job, cmd)`` pairs it scheduled."""
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setattr(app_server, "_APPS", ["demo"])
    scheduled: list[tuple[app_server.Job, list[str]]] = []

    def record_start_job(job, cmd, requested_gpus):  # type: ignore[no-untyped-def]
        scheduled.append((job, cmd))

        async def _noop() -> None:
            return None

        return _noop()

    monkeypatch.setattr(app_server, "start_job", record_start_job)
    with TestClient(app_server.app) as test_client:
        yield test_client, scheduled
    for job, _ in scheduled:
        shutil.rmtree(job.run_dir, ignore_errors=True)
        app_server.SERVER_STATE.jobs.pop(job.job_id, None)


_EMPTY_ZIP = b"PK\x05\x06" + b"\0" * 18

# Endpoint -> the uploads and group sizes it requires.
_UPLOADS: dict[str, tuple[list, dict[str, str]]] = {
    "infer": ([("inputs", ("a.nii.gz", b"v"))], {"inputs_groups": "1"}),
    "evaluate": (
        [("inputs", ("a.nii.gz", b"v")), ("gt", ("b.nii.gz", b"v"))],
        {"inputs_groups": "1", "gt_groups": "1"},
    ),
    "uncertainty": ([("inputs", ("a.nii.gz", b"v"))], {"inputs_groups": "1"}),
    "pipeline": (
        [("inputs", ("a.nii.gz", b"v")), ("gt", ("b.nii.gz", b"v"))],
        {"inputs_groups": "1", "gt_groups": "1"},
    ),
    "fine_tune": ([("dataset", ("d.zip", _EMPTY_ZIP))], {}),
}


def _post(client: TestClient, endpoint: str, **fields: str):  # type: ignore[no-untyped-def]
    files, groups = _UPLOADS[endpoint]
    return client.post(f"/apps/demo/{endpoint}", files=files, data={**groups, **fields})


def test_a_run_job_runs_the_runner_an_installed_package_registers(submit, monkeypatch: pytest.MonkeyPatch) -> None:
    # A client names a runner; the server runs the module:function its environment registers under that name, and
    # nothing else: an unknown name is 404, an argument that would be an option of the job 422.
    import importlib.metadata
    import os
    import subprocess
    import sys

    client, scheduled = submit
    installed = [importlib.metadata.EntryPoint("sampled", "pkg.remote:main", "konfai_apps.runners")]
    monkeypatch.setattr(
        importlib.metadata, "entry_points", lambda group: installed if group == "konfai_apps.runners" else []
    )
    files = [("inputs", ("a.mha", b"v")), ("inputs", ("b.mha", b"v"))]
    fields = {"inputs_groups": "1,1", "runner": "sampled", "runner_args": ["samples=2", "set=iterations=3"]}

    assert client.post("/apps/demo/run", files=files, data=fields).status_code == 200
    cmd = scheduled[-1][1]
    assert cmd[:5] == [sys.executable, "-m", "konfai_apps.runner", "pkg.remote:main", "demo"]
    assert cmd[5:9] == ["--arg", "samples=2", "--arg", "set=iterations=3"]
    assert cmd.count("--inputs") == 2 and "--output" in cmd
    assert client.post("/apps/demo/run", files=files, data={**fields, "runner": "other"}).status_code == 404
    assert (
        client.post("/apps/demo/run", files=files, data={**fields, "runner_args": ["--output=/etc"]}).status_code == 422
    )
    # The job's interpreter imports the konfai_apps under test.
    root = str(Path(app_server.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([root, os.environ.get("PYTHONPATH", "")])}
    called = subprocess.run(
        [sys.executable, "-m", "konfai_apps.runner", "builtins:print", "a", "b"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert called.stdout.strip() == "['a', 'b']", called.stderr


@pytest.mark.parametrize(
    ("endpoint", "field"), [("infer", "ensemble_models"), ("pipeline", "ensemble_models"), ("fine_tune", "models")]
)
def test_a_model_list_entry_cannot_add_an_option_to_the_job_command(submit, endpoint: str, field: str) -> None:
    client, scheduled = submit

    response = _post(client, endpoint, **{field: "fold_0,--inputs,/etc/hostname"})

    assert response.status_code == 422, [cmd for _, cmd in scheduled]
    assert field in response.json()["detail"]
    assert scheduled == []


@pytest.mark.parametrize(
    ("endpoint", "field"),
    [
        ("infer", "prediction_file"),
        ("evaluate", "evaluation_file"),
        ("uncertainty", "uncertainty_file"),
        ("pipeline", "prediction_file"),
        ("pipeline", "evaluation_file"),
        ("pipeline", "uncertainty_file"),
        ("fine_tune", "config_file"),
    ],
)
@pytest.mark.parametrize("value", ["/srv/apps/Other/App.yml", "../../App.yml", "sub/../../App.yml"])
def test_a_config_file_field_cannot_leave_the_job_workspace(submit, endpoint: str, field: str, value: str) -> None:
    client, scheduled = submit

    response = _post(client, endpoint, **{field: value})

    assert response.status_code == 422, [cmd for _, cmd in scheduled]
    assert field in response.json()["detail"]
    assert scheduled == []


@pytest.mark.parametrize("value", ["Prediction_tile.yml", "configs/Prediction.yml"])
def test_a_config_file_named_inside_the_app_still_reaches_the_job(submit, value: str) -> None:
    client, scheduled = submit

    response = _post(client, "infer", prediction_file=value, ensemble_models="fold_0, CV_1.pt")

    assert response.status_code == 200
    cmd = scheduled[0][1]
    assert cmd[cmd.index("--prediction_file") + 1] == value
    assert cmd[cmd.index("--ensemble_models") + 1 : cmd.index("--ensemble_models") + 3] == ["fold_0", "CV_1.pt"]


@pytest.mark.parametrize("groups", [None, "", "one", "1", "3", "0,2", "-1,3"])
def test_group_sizes_that_do_not_cover_the_uploads_are_refused(submit, groups: str | None) -> None:
    client, scheduled = submit
    files = [("inputs", ("a.nii.gz", b"v")), ("inputs", ("b.nii.gz", b"v"))]
    data = {} if groups is None else {"inputs_groups": groups}

    response = client.post("/apps/demo/infer", files=files, data=data)

    assert response.status_code == 422, [cmd for _, cmd in scheduled]
    assert scheduled == []
    assert app_server.JOBS == {}


@pytest.mark.parametrize(
    ("script", "status", "error"),
    [
        (
            "from konfai_apps.cli import _exit_on_refusal\n"
            "from konfai.utils.errors import ConfigError\n"
            "with _exit_on_refusal():\n"
            "    raise ConfigError(\"Invalid value 'many' for field 'epochs'.\")",
            422,
            "[Config] Invalid value 'many' for field 'epochs'.",
        ),
        ("import sys; sys.exit(3)", 500, "Subprocess failed (exit code 3)"),
    ],
    ids=["refusal", "crash"],
)
def test_a_refused_job_answers_its_refusal_and_a_crash_its_exit_code(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str, status: int, error: str
) -> None:
    """A designed refusal in the job's process reaches the client as its message, a 422; a crash stays
    a 500 naming the exit code. The refusal was 'Subprocess failed (exit code 1)' and a 500 too."""
    import sys

    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.delenv("KONFAI_DEBUG", raising=False)
    job = _make_job("refused", "queued")
    job.run_dir = tmp_path
    previous_jobs = dict(app_server.JOBS)
    app_server.JOBS.clear()
    app_server.JOBS[job.job_id] = job
    try:
        app_server._run_job_sync(job, [sys.executable, "-c", script])
        result = client.get(f"/jobs/{job.job_id}/result")
    finally:
        app_server.JOBS.clear()
        app_server.JOBS.update(previous_jobs)

    assert result.status_code == status
    assert result.json()["error"] == error


def test_a_session_is_refused_before_any_worker_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setattr(app_server, "_APPS", ["demo"])
    image = {"image": ("image.mha", b"not an image")}
    with TestClient(app_server.app) as client:
        assert client.post("/apps/other/sessions", files=image).status_code == 404
        assert client.post("/apps/demo/sessions", files=image, data={"gpu": "99"}).status_code == 400
        assert client.post("/apps/demo/sessions", files=image, data={"gpu": ""}).status_code == 422
        # A few compressed bytes declaring a volume far larger than the server's memory: refused from the header.
        header = b"ObjectType = Image\nNDims = 3\nDimSize = 4096 4096 4096\nElementType = MET_UCHAR\n"
        huge = header + b"CompressedData = True\nCompressedDataSize = 8\nElementDataFile = LOCAL\n" + bytes(8)
        assert client.post("/apps/demo/sessions", files={"image": ("image.mha", huge)}).status_code == 413
        assert client.post("/sessions/unknown/predict").status_code == 404
        assert client.delete("/sessions/unknown").status_code == 404
        monkeypatch.setattr(app_server, "MAX_SESSIONS", 0)
        assert client.post("/apps/demo/sessions", files=image).status_code == 429
        assert not app_server.SERVER_STATE.sessions


def test_an_idle_session_is_closed_with_its_worker_and_its_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    run_dir = tmp_path / "session"
    run_dir.mkdir()
    session = app_server.Session("idle", run_dir, worker, None)
    session.last_used -= app_server.SESSION_IDLE_SECONDS + 1
    monkeypatch.setitem(app_server.SERVER_STATE.sessions, "idle", session)
    asyncio.run(app_server._close_idle_sessions())
    assert "idle" not in app_server.SERVER_STATE.sessions
    assert worker.poll() is not None
    assert not run_dir.exists()


def test_a_prediction_past_its_deadline_closes_its_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setattr(app_server, "SESSION_PREDICT_SECONDS", 0.5)
    stuck = "import sys, time; sys.stdin.readline(); time.sleep(600)"  # takes the request, never answers
    worker = subprocess.Popen(
        [sys.executable, "-c", stuck], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True
    )
    run_dir = tmp_path / "session"
    run_dir.mkdir()
    with TestClient(app_server.app) as client:
        monkeypatch.setitem(
            app_server.SERVER_STATE.sessions, "stuck", app_server.Session("stuck", run_dir, worker, None)
        )
        response = client.post("/sessions/stuck/predict")
        assert response.status_code == 504
        assert "stuck" not in app_server.SERVER_STATE.sessions
        assert worker.poll() is not None


def test_a_local_app_named_relatively_reaches_the_session_worker_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The worker runs in the session's folder: a path relative to the server's would name nothing there.
    (tmp_path / "models" / "demo").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert app_server._worker_app("./models/demo#fast") == f"{tmp_path / 'models' / 'demo'}#fast"
    assert app_server._worker_app("VBoussot/ImpactSynth:MR") == "VBoussot/ImpactSynth:MR"
