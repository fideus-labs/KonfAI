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
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

# Before importing anything that pulls in FastAPI (app_server, the TestClient): a module-level import runs
# at collection, so pytestmark would skip too late and collection would error when FastAPI is absent.
pytest.importorskip("fastapi")

import konfai_apps.app_server as app_server
from fastapi.testclient import TestClient
from konfai_apps.interactive import event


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
    previous_jobs = dict(app_server.SERVER_STATE.jobs)
    pending_job = _make_job("pending", "running")
    zip_path = tmp_path / "result.zip"
    zip_path.write_bytes(b"PK\x03\x04demo")
    done_job = _make_job("done", "done", zip_path=zip_path)
    app_server.SERVER_STATE.jobs.clear()
    app_server.SERVER_STATE.jobs[pending_job.job_id] = pending_job
    app_server.SERVER_STATE.jobs[done_job.job_id] = done_job
    killed_job = _make_job("killed", "running")
    app_server.SERVER_STATE.jobs[killed_job.job_id] = killed_job

    try:
        assert client.post(f"/jobs/{killed_job.job_id}/kill").json()["status"] == "killed"
        killed = client.get(f"/jobs/{killed_job.job_id}/result")
        pending = client.get(f"/jobs/{pending_job.job_id}/result")
        done = client.get(f"/jobs/{done_job.job_id}/result")
    finally:
        app_server.SERVER_STATE.jobs.clear()
        app_server.SERVER_STATE.jobs.update(previous_jobs)

    assert pending.status_code == 202
    assert pending.json() == {"job_id": "pending", "status": "running"}
    assert (killed.status_code, killed.json()["error"]) == (500, "Killed by user")
    assert done.status_code == 200
    assert done.content == b"PK\x03\x04demo"
    assert done.headers["content-type"] == "application/zip"


def test_a_second_log_stream_of_a_job_is_refused_with_its_own_status(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One log stream a job: the refusal is a 429, so it leaves before the 200 a stream starts with."""
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    job = _make_job("streamed", "running")
    job.log_q.put_nowait("__DONE__")
    monkeypatch.setitem(app_server.SERVER_STATE.jobs, job.job_id, job)
    monkeypatch.setattr(app_server.SERVER_STATE, "active_sse_jobs", {job.job_id})  # a stream of the job is open

    refused = client.get(f"/jobs/{job.job_id}/logs")
    app_server.SERVER_STATE.active_sse_jobs.clear()
    stream = client.get(f"/jobs/{job.job_id}/logs")

    assert refused.status_code == 429
    assert refused.json()["detail"] == "Log stream already open for this job"
    assert stream.status_code == 200
    assert "data: __DONE__" in stream.text
    assert not app_server.SERVER_STATE.active_sse_jobs  # the stream gave its place back
    assert app_server.SERVER_STATE.active_sse_global == 0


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


@pytest.mark.parametrize("endpoint", ["infer", "pipeline"])
def test_a_job_names_its_checkpoints_or_counts_them(submit, endpoint: str) -> None:
    client, scheduled = submit

    assert _post(client, endpoint, ensemble_models="CV_0,CV_1").status_code == 200
    assert _post(client, endpoint, ensemble="3").status_code == 200

    (_, named), (_, counted) = scheduled
    assert named[named.index("--ensemble-models") :][:3] == ["--ensemble-models", "CV_0", "CV_1"]
    assert "--ensemble" not in named  # the command refuses the two together
    assert counted[counted.index("--ensemble") + 1] == "3" and "--ensemble-models" not in counted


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
    assert cmd[cmd.index("--prediction-file") + 1] == value
    assert cmd[cmd.index("--ensemble-models") + 1 : cmd.index("--ensemble-models") + 3] == ["fold_0", "CV_1.pt"]


@pytest.mark.parametrize("groups", [None, "", "one", "1", "3", "0,2", "-1,3"])
def test_group_sizes_that_do_not_cover_the_uploads_are_refused(submit, groups: str | None) -> None:
    client, scheduled = submit
    files = [("inputs", ("a.nii.gz", b"v")), ("inputs", ("b.nii.gz", b"v"))]
    data = {} if groups is None else {"inputs_groups": groups}

    response = client.post("/apps/demo/infer", files=files, data=data)

    assert response.status_code == 422, [cmd for _, cmd in scheduled]
    assert scheduled == []
    assert app_server.SERVER_STATE.jobs == {}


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
    job = _finished(tmp_path, script, monkeypatch)

    result = client.get(f"/jobs/{job.job_id}/result")

    assert result.status_code == status
    assert result.json()["error"] == error


def _finished(tmp_path: Path, script: str, monkeypatch: pytest.MonkeyPatch) -> app_server.Job:
    """A listed job whose process ran ``script`` to its end, in the job's run directory ``tmp_path``."""
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.delenv("KONFAI_DEBUG", raising=False)
    job = _make_job("ran", "queued", tmp_path / "result.zip")
    job.run_dir, job.output_dir = tmp_path, tmp_path / "Output"
    job.output_dir.mkdir()  # as the server makes it
    monkeypatch.setitem(app_server.SERVER_STATE.jobs, job.job_id, job)
    app_server._run_job_sync(job, [sys.executable, "-c", script])
    return job


_REFUSE_A_LOT = (
    "import pathlib\n"
    "from konfai.utils.errors import CaseReadError\n"
    "from konfai_apps.cli import _exit_on_refusal\n"
    "pathlib.Path('Output', 'P000.mha').write_bytes(b'x')\n"
    "with _exit_on_refusal():\n"
    "    raise CaseReadError.of_prediction(['P001'], 2)"
)


def test_a_refused_lot_answers_its_refusal_and_serves_the_cases_it_wrote_apart(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal is the JSON 422 every client reads, naming the cases set aside; the cases written before it are a
    ZIP of their own, which ``written=true`` asks for."""
    job = _finished(tmp_path, _REFUSE_A_LOT, monkeypatch)

    refusal = client.get(f"/jobs/{job.job_id}/result").json()
    written = client.get(f"/jobs/{job.job_id}/result", params={"written": True})

    assert (refusal["cases"], refusal["total"], refusal["written"]) == (["P001"], 2, True)
    assert written.status_code == 200
    assert zipfile.ZipFile(io.BytesIO(written.content)).namelist() == ["P000.mha"]


def test_a_result_asked_for_as_its_job_ends_is_answered_from_one_reading_of_the_job(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its worker publishes the refused job, archive made, right after the first reading of its state: the answer is
    that reading's, not the refused job's archive served as a result."""
    job = _finished(tmp_path, _REFUSE_A_LOT, monkeypatch)

    class Publishing(app_server.Job):
        def __getattribute__(self, name: str) -> object:
            value = super().__getattribute__(name)
            if name == "status" and value == "running":
                object.__setattr__(self, "status", "error")
            return value

    job.__class__, job.status = Publishing, "running"

    assert client.get(f"/jobs/{job.job_id}/result").status_code == 202


def test_a_refused_lot_ends_its_log_once_the_cases_it_wrote_are_zipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A client reads the result once the log ends, and waits for it a bounded time: the archive is made before."""
    logged: list[tuple[str, bool]] = []
    monkeypatch.setattr(app_server, "emit_log", lambda job, line: logged.append((line, job.zip_path.exists())))

    _finished(tmp_path, _REFUSE_A_LOT, monkeypatch)

    assert [zipped for line, zipped in logged if line.startswith("__")] == [True, True]


@pytest.mark.parametrize(
    ("script", "cases"),
    [("import pathlib\npathlib.Path('Output', 'P000.mha').write_bytes(b'x')", []), (_REFUSE_A_LOT, ["P001"])],
    ids=["done", "refused"],
)
def test_a_job_whose_archive_fails_answers_its_failure_and_keeps_no_partial_result(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str, cases: list[str]
) -> None:
    """An archive cut short is a failure of the server's (a refused job's cases kept to say what it set aside)."""

    def full_disk(*args: object, **kwargs: object) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(zipfile.ZipFile, "write", full_disk)
        job = _finished(tmp_path, script, monkeypatch)

    result = client.get(f"/jobs/{job.job_id}/result")
    assert result.status_code == 500 and "No space left on device" in result.json()["error"]
    assert result.json()["cases"] == cases
    assert not job.zip_path.exists()


def test_a_session_is_refused_before_any_worker_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    monkeypatch.setattr(app_server, "_APPS", ["demo"])
    with TestClient(app_server.app) as client:
        assert client.post("/apps/other/sessions").status_code == 404
        assert client.post("/apps/demo/sessions", data={"gpu": "99"}).status_code == 400
        assert client.post("/sessions/unknown/events", data={"event": "{}"}).status_code == 404
        assert client.get("/sessions/unknown/files/out.mha").status_code == 404
        assert client.delete("/sessions/unknown").status_code == 404
        monkeypatch.setattr(app_server, "MAX_SESSIONS", 0)
        assert client.post("/apps/demo/sessions").status_code == 429
        assert not app_server.SERVER_STATE.sessions


def test_an_event_names_only_the_files_sent_with_it_and_none_too_large(tmp_path: Path) -> None:
    from fastapi import HTTPException

    def named(data: dict, saved: dict[str, Path]) -> object:
        return app_server._named({"type": "Image", "data": data}, saved)

    sent = tmp_path / "image.mha"
    small = b"ObjectType = Image\nNDims = 3\nDimSize = 2 2 2\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n"
    sent.write_bytes(small + bytes(8))
    assert named({"uri": "image.mha"}, {"image.mha": sent}) == {"type": "Image", "data": {"uri": str(sent)}}
    for data in ({"uri": "/etc/passwd"}, {"inputs": [{"image": "i"}, {"file": "../image.mha"}]}):
        with pytest.raises(HTTPException) as refused:
            named(data, {"image.mha": sent})  # a file of the server's: never read for a client
        assert refused.value.status_code == 422
    # A few compressed bytes declaring a volume far larger than the server's memory: refused from the header.
    header = b"ObjectType = Image\nNDims = 3\nDimSize = 4096 4096 4096\nElementType = MET_UCHAR\n"
    sent.write_bytes(header + b"CompressedData = True\nCompressedDataSize = 8\nElementDataFile = LOCAL\n" + bytes(8))
    with pytest.raises(HTTPException) as refused:
        named({"uri": "image.mha"}, {"image.mha": sent})
    assert refused.value.status_code == 413
    # A header naming a file of the server's for its data, however it hides it, or a format that may: refused.
    other = tmp_path / "image.tif"
    other.write_bytes(b"II*\x00")
    for name, body in (
        ("image.mha", small.replace(b"LOCAL", b"/etc/hostname")),
        (
            "image.mha",
            small.replace(b"ElementDataFile = LOCAL", b"ElementDataFileX = LOCAL\nElementDataFile = /etc/hostname"),
        ),
        (
            "image.mha",
            small.replace(b"ElementDataFile = LOCAL", b"elementdatafile = LOCAL\nElementDataFile: /etc/hostname"),
        ),
        (
            "image.mha",
            small.replace(b"ElementDataFile = LOCAL", b"ElementDataFile\x00 = /etc/hostname\nElementDataFile = LOCAL"),
        ),
        ("image.mha", small.replace(b"ElementDataFile = LOCAL", b"ElementDataFile  = /etc/hostname")),
        ("image.tif", None),
    ):
        path = other if body is None else sent
        if body is not None:
            sent.write_bytes(body + bytes(8))
        with pytest.raises(HTTPException) as refused:
            named({"uri": name}, {name: path})
        assert refused.value.status_code == 422
    # What SimpleITK writes, compressed or not, is taken.
    import SimpleITK as sitk

    written = sitk.Image([3, 4, 5], sitk.sitkFloat32)
    written.SetMetaData("dim[0]_0", "3")  # a NIfTI's header item, kept in a MetaImage
    for compressed in (False, True):
        sitk.WriteImage(written, str(sent), compressed)
        assert named({"uri": "image.mha"}, {"image.mha": sent})["data"]["uri"] == str(sent)
    # The same event sent again: its files where they went the first time.
    same = {"id": "0190a0e0-0000-7000-8000-000000000000"}
    assert app_server._folder_of(same) == app_server._folder_of(dict(same)) != app_server._folder_of({})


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
        asked = event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]})
        response = client.post("/sessions/stuck/events", data={"event": json.dumps(asked)})
        assert response.status_code == 504
        assert "stuck" not in app_server.SERVER_STATE.sessions
        assert worker.poll() is not None


def test_an_older_prediction_sent_again_keeps_the_last_ones_outputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A worker answering each Object with a Prediction in a folder of its own, and an event sent again with its first
    # answer, as a session does: the last prediction's outputs stay, whatever is sent again. A Session starts it
    # again: it has taken nothing else.
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    fake = (
        "import json, os, sys\n"
        "seen = {}\n"
        "for line in sys.stdin:\n"
        "    sent = json.loads(line)\n"
        "    if sent['type'] == 'Session':\n"
        "        seen = {sent['id']: sent}\n"
        "    elif sent['id'] not in seen:\n"
        "        name = sent['id'][-12:]\n"
        "        os.makedirs(os.path.join('out', name))\n"
        "        path = sent['path'] + '/predictions/' + name\n"
        "        seen[sent['id']] = {'type': 'Prediction', 'path': path, 'data': {'cause': sent['id'], 'outputs': {}}}\n"
        "    print('konfai-session:', json.dumps(seen[sent['id']]), flush=True)\n"
    )
    run_dir = tmp_path / "session"
    (run_dir / "out").mkdir(parents=True)
    worker = subprocess.Popen(
        [sys.executable, "-c", fake],
        cwd=run_dir,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    a, b = (event("Object", "add", f"/images/i/objects/{name}", {"inputs": [{"image": "i"}]}) for name in "ab")
    try:
        with TestClient(app_server.app) as client:
            monkeypatch.setitem(app_server.SERVER_STATE.sessions, "s", app_server.Session("s", run_dir, worker, None))
            answers = [
                client.post("/sessions/s/events", data={"event": json.dumps(sent)}).json() for sent in (a, b, a, b)
            ]
            assert [answer["data"]["cause"] for answer in answers] == [a["id"], b["id"], a["id"], b["id"]]
            assert (run_dir / "out" / b["id"][-12:]).is_dir() and not (run_dir / "out" / a["id"][-12:]).exists()
            # The earlier one says its files went, the last one still has its own.
            assert answers[2]["data"]["error"] == "its files went with a later prediction"
            assert "error" not in answers[3]["data"]
            restart = event("Session", "add", "/session", {})
            assert client.post("/sessions/s/events", data={"event": json.dumps(restart)}).json()["id"] == restart["id"]
            again = client.post("/sessions/s/events", data={"event": json.dumps(a)}).json()
            assert "error" not in again["data"] and (run_dir / "out" / a["id"][-12:]).is_dir()
    finally:
        worker.kill()
        worker.wait()


def test_an_earlier_prediction_sent_again_says_none_of_its_output_events_once_its_files_went(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An incremental session's event sent again (``every``) after a later prediction removed its files: none of its
    output events is said again (applied, a description makes the output anew, of zeros); the last one's all are."""
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    fake = (
        "import json, os, sys\n"
        "seen = {}\n"
        "for line in sys.stdin:\n"
        "    sent = json.loads(line)\n"
        "    if sent['id'] not in seen:\n"
        "        name, cause, output = sent['id'][-12:], {'cause': sent['id']}, sent['path'] + '/outputs/Mask'\n"
        "        os.makedirs(os.path.join('out', name))\n"
        "        seen[sent['id']] = [{'type': kind, 'path': output, 'data': cause} for kind in ('OutputDescription',"
        " 'OutputUpdate')]\n"
        "        path = sent['path'] + '/predictions/' + name\n"
        "        seen[sent['id']].append({'type': 'Prediction', 'path': path, 'data': {**cause, 'outputs': {}}})\n"
        "    for said in seen[sent['id']]:\n"
        "        print('konfai-session:', json.dumps(said), flush=True)\n"
    )
    run_dir = tmp_path / "session"
    (run_dir / "out").mkdir(parents=True)
    worker = subprocess.Popen(
        [sys.executable, "-c", fake],
        cwd=run_dir,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    a, b = (event("Object", "add", f"/images/i/objects/{name}", {"inputs": [{"image": "i"}]}) for name in "ab")
    try:
        with TestClient(app_server.app) as client:
            monkeypatch.setitem(app_server.SERVER_STATE.sessions, "s", app_server.Session("s", run_dir, worker, None))
            said = [
                client.post("/sessions/s/events", data={"event": json.dumps(sent), "every": "true"}).json()
                for sent in (a, b, a, b)
            ]
    finally:
        worker.kill()
        worker.wait()

    whole = ["OutputDescription", "OutputUpdate", "Prediction"]
    assert [[entry["type"] for entry in answer] for answer in said] == [whole, whole, ["Prediction"], whole]


def test_a_session_file_whose_compression_fails_leaves_no_partial_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("KONFAI_API_TOKEN", raising=False)
    run_dir = tmp_path / "session"
    (run_dir / "out").mkdir(parents=True)
    (run_dir / "out" / "Mask.mha").write_bytes(b"x")

    def full_disk(path: Path, target: Path) -> Path:
        target.write_bytes(b"part")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(app_server, "_compressed", full_disk)
    with TestClient(app_server.app, raise_server_exceptions=False) as client:
        app_server.SERVER_STATE.sessions["s"] = app_server.Session("s", run_dir, None, None)  # type: ignore[arg-type]
        try:
            assert client.get("/sessions/s/files/Mask.mha").status_code == 500
        finally:
            app_server.SERVER_STATE.sessions.pop("s")

    assert [path.name for path in run_dir.iterdir()] == ["out"]  # nor the copy it was compressing


def test_a_local_app_named_relatively_reaches_the_session_worker_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The worker runs in the session's folder: a path relative to the server's would name nothing there.
    (tmp_path / "models" / "demo").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    assert app_server._worker_app("./models/demo#fast") == f"{tmp_path / 'models' / 'demo'}#fast"
    assert app_server._worker_app("VBoussot/ImpactSynth:MR") == "VBoussot/ImpactSynth:MR"


@pytest.mark.parametrize(("endpoint", "stores"), [("infer", "save_upload_groups"), ("fine_tune", "extract_zip_safely")])
def test_an_upload_is_stored_off_the_event_loop(
    submit, monkeypatch: pytest.MonkeyPatch, endpoint: str, stores: str
) -> None:
    """On it, the server answers no one else while it copies or extracts gigabytes."""
    client, scheduled = submit
    store = getattr(app_server, stores)

    def off_the_loop(*args):  # type: ignore[no-untyped-def]
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        return store(*args)

    monkeypatch.setattr(app_server, stores, off_the_loop)

    assert _post(client, endpoint).status_code == 200
    assert len(scheduled) == 1


def test_a_local_app_named_relatively_reaches_its_job_whole(
    submit, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client, scheduled = submit
    (tmp_path / "demo").mkdir()
    monkeypatch.chdir(tmp_path)

    assert _post(client, "infer").status_code == 200

    assert scheduled[0][1][:3] == ["konfai-apps", "infer", str(tmp_path / "demo")]
