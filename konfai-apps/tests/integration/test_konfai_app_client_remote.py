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

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from konfai import RemoteServer, check_server
from konfai.utils.runtime import save_weights

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parents[3]
KONFAI_APPS_ROOT = REPO_ROOT / "konfai-apps"
ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
APP_ASSETS_DIR = ASSETS_DIR / "AppClientRemote" / "TinySynthesisApp"
WORKFLOW_ASSETS_DIR = REPO_ROOT / "tests" / "assets" / "Workflows"
SimpleITK = pytest.importorskip("SimpleITK")
# The server subprocess runs under this interpreter (`sys.executable` + PYTHONPATH), so the server
# stack has to be importable here or `konfai-apps-server` exits before it can bind the port.
pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")


@dataclass
class RunningAppServer:
    process: subprocess.Popen[str]
    port: int
    token: str
    env: dict[str, str]
    app_id: str


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_image(path: Path) -> None:
    image = SimpleITK.GetImageFromArray(torch.linspace(-1, 1, 16 * 16, dtype=torch.float32).reshape(1, 16, 16).numpy())
    image.SetSpacing((1.0, 1.0, 1.0))
    image = SimpleITK.Cast(image, SimpleITK.sitkFloat32)
    SimpleITK.WriteImage(image, str(path))


def _entrypoint_command(bin_dir: Path, name: str) -> list[str]:
    script = bin_dir / name
    if not script.exists():
        raise AssertionError(f"Missing CLI script in test bin dir: {name}")
    return [sys.executable, str(script)]


def _write_cli_entrypoints(bin_dir: Path) -> None:
    def write_script(name: str, target: str) -> None:
        script = bin_dir / name
        script.write_text(
            f"#!{sys.executable}\n"
            "import runpy, sys\n"
            f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
            f"sys.path.insert(0, {str(KONFAI_APPS_ROOT)!r})\n"
            f"from konfai_apps.cli import {target} as _entry\n"
            "if __name__ == '__main__':\n"
            "    _entry()\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        (bin_dir / f"{name}.cmd").write_text(
            f'@"{sys.executable}" "{script}" %*\r\n',
            encoding="utf-8",
        )

    write_script("konfai-apps", "main_apps")
    write_script("konfai-apps-server", "main_apps_server")


def _write_local_synthesis_app(app_dir: Path) -> None:
    app_dir.mkdir(parents=True, exist_ok=True)
    for asset in APP_ASSETS_DIR.iterdir():
        if asset.is_file():
            shutil.copy2(asset, app_dir / asset.name)
    shutil.copy2(WORKFLOW_ASSETS_DIR / "TinySynth.py", app_dir / "TinySynth.py")

    spec = importlib.util.spec_from_file_location("TinySynth", app_dir / "TinySynth.py")
    if spec is None or spec.loader is None:
        raise AssertionError("Failed to load TinySynth test module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TinySynthNet()
    save_weights({"Model": model.network_states()}, app_dir / "tiny.safetensors")


def _subprocess_env(bin_dir: Path, token: str) -> dict[str, str]:
    env = os.environ.copy()
    pythonpath = env.get("PYTHONPATH")
    package_paths = f"{KONFAI_APPS_ROOT}{os.pathsep}{REPO_ROOT}"
    env["PYTHONPATH"] = package_paths if not pythonpath else f"{package_paths}{os.pathsep}{pythonpath}"
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    env["KONFAI_API_TOKEN"] = token
    return env


@pytest.fixture
def running_app_server(tmp_path: Path) -> Generator[RunningAppServer]:
    token = "secret"
    port = _free_port()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_cli_entrypoints(bin_dir)

    app_dir = tmp_path / "TinySynthesisApp"
    _write_local_synthesis_app(app_dir)

    apps_config = tmp_path / "apps.json"
    apps_config.write_text(json.dumps({"apps": [str(app_dir)]}), encoding="utf-8")

    env = _subprocess_env(bin_dir, token)
    server_command = [
        *_entrypoint_command(bin_dir, "konfai-apps-server"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--token",
        token,
        "--apps",
        str(apps_config),
    ]
    process = subprocess.Popen(
        server_command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    remote = RemoteServer("127.0.0.1", port, token)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = process.stdout.read() if process.stdout is not None else ""
            raise AssertionError(f"konfai-apps-server exited early with code {process.returncode}\n{output}")
        ok, _ = check_server(remote, timeout_s=0.2)
        if ok:
            break
        time.sleep(0.1)
    else:
        process.terminate()
        output = process.stdout.read() if process.stdout is not None else ""
        process.wait(timeout=10)
        raise AssertionError(f"konfai-apps-server did not become ready\n{output}")

    try:
        yield RunningAppServer(
            process=process,
            port=port,
            token=token,
            env=env,
            app_id=str(app_dir),
        )
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def test_main_apps_remote_infer_roundtrip_against_main_apps_server(
    running_app_server: RunningAppServer,
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "input.mha"
    _write_image(input_path)
    output_dir = tmp_path / "output"

    command = [
        *_entrypoint_command(Path(running_app_server.env["PATH"].split(os.pathsep)[0]), "konfai-apps"),
        "infer",
        running_app_server.app_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(running_app_server.port),
        "--token",
        running_app_server.token,
        "-i",
        str(input_path),
        "-o",
        str(output_dir),
        "--cpu",
        "1",
        "--prediction-file",
        "Prediction.yml",
    ]

    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=running_app_server.env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, (
        f"Remote CLI roundtrip failed.\n\nSTDOUT:\n{result.stdout}\n\nSTDERR:\n{result.stderr}"
    )
    assert "Remote job" in result.stdout
    assert "Result written to" in result.stdout
    predicted = sorted(output_dir.rglob("sCT.mha"))
    assert predicted, f"No synthesized output produced.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    # Its journal names the file the client sent, not the server's upload of it: a replay here reads it.
    from konfai_apps.interactive import JOURNAL, read_journal

    added = [e for e in read_journal(output_dir / JOURNAL) if e["type"] == "Image" and e["kind"] == "add"]
    assert [e["data"]["uri"] for e in added] == [str(input_path)]


def test_a_remote_lot_writes_the_cases_it_reads_and_is_refused_naming_the_others(
    running_app_server: RunningAppServer, tmp_path: Path
) -> None:
    """Two inputs, the second unreadable: the client writes the case the server wrote, then raises the refusal a
    local run raises, naming the other (an ensemble's member leaves that case out of the combination)."""
    from konfai.utils.errors import CaseReadError
    from konfai_apps.app import KonfAIAppClient

    inputs = [tmp_path / "input_0.mha", tmp_path / "input_1.mha"]
    _write_image(inputs[0])
    inputs[1].write_bytes(b"not an image\n")
    server = RemoteServer("127.0.0.1", running_app_server.port, running_app_server.token)

    with pytest.raises(CaseReadError) as refused:
        KonfAIAppClient(running_app_server.app_id, server).infer([inputs], tmp_path / "output", cpu=1, quiet=True)

    assert (refused.value.cases, refused.value.total) == (("P001",), 2)
    assert sorted(path.parent.name for path in (tmp_path / "output").rglob("sCT.mha")) == ["P000"]


def test_a_remote_batch_journal_replays_here_with_the_files_the_client_gave(
    running_app_server: RunningAppServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python client given a relative folder of inputs, its output inside it: the journal it downloads names the
    file it sent, absolute, and a replay run from another folder reads it."""
    from konfai_apps.app import KonfAIAppClient
    from konfai_apps.interactive import JOURNAL, replay

    (tmp_path / "data").mkdir()
    _write_image(tmp_path / "data" / "input.mha")
    monkeypatch.chdir(tmp_path)
    server = RemoteServer("127.0.0.1", running_app_server.port, running_app_server.token)
    ran = tmp_path / "data" / "Output"  # listed before input.mha, were the folder read again after the run
    KonfAIAppClient(running_app_server.app_id, server).infer([["data"]], ran, cpu=1, quiet=True)
    monkeypatch.chdir(ran)
    report = replay(ran / JOURNAL, tmp_path / "replayed", [])
    assert [row["outcome"] for row in report["predictions"]] == ["identical"]


def _session(env: dict[str, str], output: Path, *args: str) -> subprocess.Popen[str]:
    """``konfai-apps infer <app> --session -o output``, started: its Session event read."""
    process = subprocess.Popen(
        [sys.executable, "-m", "konfai_apps", "infer", args[0], "--session", "-o", str(output), *args[1:]],
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert _answer(process)["type"] == "Session"
    except BaseException:
        process.kill()
        process.wait()
        raise
    return process


def _answer(process: subprocess.Popen[str]) -> dict:
    """The session's next message, its log skipped."""
    assert process.stdout is not None
    log = []
    for line in process.stdout:
        if line.startswith("konfai-session:"):
            return json.loads(line.removeprefix("konfai-session:"))
        log.append(line)
    raise AssertionError("the session stopped:\n" + "".join(log))


def test_an_interactive_session_predicts_on_the_server_as_in_the_process(
    running_app_server: RunningAppServer, tmp_path: Path
) -> None:
    # The same events, twice, to a session held in the process and to one held by the server: the same predictions.
    from konfai_apps.interactive import ask, event

    image = tmp_path / "input.mha"
    _write_image(image)
    remote = ["--host", "127.0.0.1", "--port", str(running_app_server.port), "--token", running_app_server.token]
    predictions = {}
    for mode, options in (("process", []), ("server", remote)):
        session = _session(running_app_server.env, tmp_path / mode, running_app_server.app_id, *options)
        assert session.stdin is not None
        try:
            log: list[str] = []
            assert "refused" not in ask(
                session.stdin, session.stdout, event("Image", "add", "/images/i", {"uri": str(image)}), log
            )
            for step, (name, kind) in enumerate((("o", "add"), ("o", "update"), ("o2", "add")), 1):  # two objects
                asked = event("Object", kind, f"/images/i/objects/{name}", {"inputs": [{"image": "i"}]})
                answer = ask(session.stdin, session.stdout, asked, log)
                assert answer["type"] == "Prediction" and answer["data"]["cause"] == asked["id"], (mode, answer)
                (written,) = answer["data"]["outputs"].values()
                prediction = SimpleITK.ReadImage(str(tmp_path / mode / written["path"]))
                predictions[mode, step] = SimpleITK.GetArrayFromImage(prediction)
            session.stdin.close()
            assert session.wait(timeout=60) == 0
        finally:
            if session.poll() is None:
                session.kill()
                session.wait()
    reference = predictions["process", 1]
    assert reference.size and all((prediction == reference).all() for prediction in predictions.values())


def test_a_closed_session_is_gone_from_the_server(running_app_server: RunningAppServer, tmp_path: Path) -> None:
    from konfai_apps.interactive import RemoteRunner

    image = tmp_path / "input.mha"
    _write_image(image)
    server = RemoteServer("127.0.0.1", running_app_server.port, running_app_server.token)
    runner = RemoteRunner(server, running_app_server.app_id, [], tmp_path)
    runner.open()
    assert "hash" in runner.image("i", image)  # the server's identity of the image: the hash of its values
    held = runner.session_id
    runner.reset()
    with pytest.raises(RuntimeError, match="404"):
        runner._call("DELETE", f"/sessions/{held}", 30)
    with pytest.raises(RuntimeError, match="404"):
        runner._call("POST", f"/apps/{running_app_server.app_id}-not-served/sessions", 30)


def test_a_session_event_starts_the_server_s_session_again_and_another_once_it_is_closed(
    running_app_server: RunningAppServer, tmp_path: Path
) -> None:
    from konfai_apps.interactive import Events, RemoteRunner, event

    server = RemoteServer("127.0.0.1", running_app_server.port, running_app_server.token)
    runner = RemoteRunner(server, running_app_server.app_id, [], tmp_path / "out")
    session = Events(runner, tmp_path / "out")
    session.start()
    held = runner.session_id
    session.handle(json.dumps(event("Session", "add", "/session", {"incremental": True})))
    assert runner.session_id == held and session.relay
    runner._call("DELETE", f"/sessions/{held}", 30)
    session.handle(json.dumps(event("Session", "add", "/session", {})))
    assert runner.session_id not in (None, held)
    session.close()


def test_a_session_the_server_closed_ends_and_a_session_event_opens_another(
    running_app_server: RunningAppServer, tmp_path: Path
) -> None:
    # Closed idle, its worker stopped or the server restarted: the prediction fails, which ends the session; a Session
    # event opens one again, its image sent again.
    from konfai_apps.interactive import JOURNAL, Events, RemoteRunner, event, read_journal

    image = tmp_path / "input.mha"
    _write_image(image)
    server = RemoteServer("127.0.0.1", running_app_server.port, running_app_server.token)
    runner = RemoteRunner(server, running_app_server.app_id, [], tmp_path / "out")
    session = Events(runner, tmp_path / "out")
    session.start()
    added = event("Image", "add", "/images/i", {"uri": str(image)})
    asked = event("Object", "add", "/images/i/objects/o", {"inputs": [{"image": "i"}]})
    session.handle(json.dumps(added))
    session.handle(json.dumps(asked))
    runner._call("DELETE", f"/sessions/{runner.session_id}", 30)
    session.handle(json.dumps(event("Object", "update", "/images/i/objects/o", {"inputs": [{"image": "i"}]})))
    session.handle(json.dumps(event("Session", "add", "/session", {})))
    session.handle(json.dumps({**added, "id": event("Image", "add", "/images/i", {})["id"]}))
    session.handle(json.dumps({**asked, "id": event("Object", "add", "/images/i/objects/o", {})["id"]}))
    session.close()
    predictions = [entry for entry in read_journal(tmp_path / "out" / JOURNAL) if entry["type"] == "Prediction"]
    assert ["error" in prediction["data"] for prediction in predictions] == [False, True, False]
    first, again = (
        SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(tmp_path / "out" / written["path"])))
        for prediction in (predictions[0], predictions[2])
        for written in prediction["data"]["outputs"].values()
    )
    assert (first == again).all()


def test_an_incremental_session_through_the_server_rebuilds_what_a_dense_one_writes(
    running_app_server: RunningAppServer, tmp_path: Path
) -> None:
    # The server's session runs the incremental events and answers each with every event it said, the files fetched:
    # the client's copy, from those events alone, is what a dense session on the same server writes, bit for bit; a
    # prediction that changes nothing says no box.
    from konfai.utils.dataset import image_to_data
    from konfai_apps.interactive import JOURNAL, Events, RemoteRunner, _differ, event, read_journal, rebuild

    image = tmp_path / "input.mha"
    _write_image(image)
    server = RemoteServer("127.0.0.1", running_app_server.port, running_app_server.token)
    added = event("Image", "add", "/images/i", {"uri": str(image)})
    asked = [event("Object", kind, "/images/i/objects/o", {"inputs": [{"image": "i"}]}) for kind in ("add", "update")]
    journals = {}
    for folder in ("dense", "incremental"):
        session = Events(RemoteRunner(server, running_app_server.app_id, [], tmp_path / folder), tmp_path / folder)
        session.start(event("Session", "add", "/session", {"incremental": folder == "incremental"}))
        for sent in (added, *asked):
            session.handle(json.dumps(sent))
        session.close()
        journals[folder] = read_journal(tmp_path / folder / JOURNAL)
    said = [entry["type"] for entry in journals["incremental"] if entry["type"] not in ("Session", "Image", "Object")]
    assert said == [
        "PredictionStarted",
        "OutputDescription",
        "OutputUpdate",
        "Prediction",
        "PredictionStarted",
        "Prediction",
    ]
    built = rebuild(journals["incremental"], tmp_path / "incremental", {sent["id"] for sent in asked})
    for prediction in (entry for entry in journals["dense"] if entry["type"] == "Prediction"):
        for group, written in prediction["data"]["outputs"].items():
            expected = image_to_data(SimpleITK.ReadImage(str(tmp_path / "dense" / written["path"])))
            assert _differ(built[prediction["data"]["cause"]][group], expected) == {"identical": True}


def test_a_remote_session_sends_each_file_by_its_name_and_names_its_app_whole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # An Object's files go by their names; its Prediction's outputs and records are fetched; an app's #preset is part of
    # its path; the object is added once, then updated.
    from konfai_apps.interactive import RemoteRunner

    calls = []
    prediction = {
        "type": "Prediction",
        "path": "/images/i/objects/o/predictions/p",
        "data": {
            "outputs": {"Mask": {"path": "p/Run/Dataset/P000/Mask.mha", "hash": "h"}},
            "records": {"Prediction.yml": "r"},
        },
    }

    def call(method: str, path: str, timeout: float, **kwargs: Any) -> SimpleNamespace:
        data = kwargs.get("data") or {}
        fields = data.fields if hasattr(data, "fields") else list(data.items())  # an event's body is streamed
        event = next((value for key, value in fields if key == "event"), None)
        sent = json.loads(event) if event else None
        calls.append((path, sent, [value[0] for key, value in fields if key == "files"]))
        body = {"session_id": "s", "session": {"data": {}}} if path.endswith("/sessions") else prediction
        return SimpleNamespace(json=lambda: body, content=b"fetched")

    out = tmp_path / "out"
    (out / "inputs").mkdir(parents=True)
    for name in ("a.mha", "b.mha"):
        (out / "inputs" / name).write_bytes(b"mask")
    runner = RemoteRunner(RemoteServer("127.0.0.1", 1, None), "demo#fast", [], out)
    monkeypatch.setattr(runner, "_call", call)
    runner.open()
    inputs = [{"image": "i"}, {"file": "inputs/a.mha", "hash": "a"}, {"file": "inputs/b.mha", "hash": "b"}]
    outputs, records = runner.predict(inputs, out / "p", "/images/i/objects/o")
    runner.predict(inputs, out / "q", "/images/i/objects/o")
    assert calls[0][0] == "/apps/demo%23fast/sessions"
    assert calls[1][1]["kind"] == "add" and calls[4][1]["kind"] == "update"
    assert calls[1][1]["data"]["inputs"] == [{"image": "i"}, {"file": "a.mha"}, {"file": "b.mha"}]
    assert calls[1][2] == ["a.mha", "b.mha"]
    assert [call[0] for call in calls[2:4]] == [
        "/sessions/s/files/p/Run/Dataset/P000/Mask.mha",
        "/sessions/s/files/records/r.yml",
    ]
    assert outputs == {"Mask": {"path": "p/Run/Dataset/P000/Mask.mha", "hash": "h"}}
    assert (out / outputs["Mask"]["path"]).read_bytes() == b"fetched" and records[0].name == "Prediction.yml"
