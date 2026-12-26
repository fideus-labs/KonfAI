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

"""A chat turn end to end through the BFF, with a scripted agent in place of the LLM.

The agent here does what the real tools do (it writes to the workspace), because that is where the
next turn's state comes from. So these cover the orchestration no prompt can guarantee: what rides into
a turn, what is derived from what the turn actually achieved, and what comes back out of it.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

pytest.importorskip("fastapi")
from konfai_studio import server as bff
from konfai_studio.agent import make_agent, with_volume_events
from konfai_studio.registry import _Registry
from konfai_studio.workflow import state_line
from starlette.testclient import TestClient

CONFIG = """
Trainer:
  Dataset:
    dataset_filenames:
    - /data/pelvis:a:.mha
    groups_src:
      CT:
        groups_dest:
          CT:
            is_input: true
      Label:
        groups_dest:
          Label:
            is_input: false
"""


class _ScriptedAgent:
    """Stands in for the LLM: emits fixed events and, like the real tools, leaves its traces on disk."""

    def __init__(self) -> None:
        self.script: list[dict[str, Any]] = []
        self.effect: Callable[[], None] | None = None  # what its "tools" wrote this turn
        self.messages: list[str] = []

    async def __aenter__(self) -> _ScriptedAgent:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def send(self, message: str) -> AsyncIterator[dict[str, Any]]:
        self.messages.append(message)
        if self.effect is not None:
            self.effect()

        async def scripted() -> AsyncIterator[dict[str, Any]]:
            for event in self.script:
                yield event

        # Through the real pipeline, exactly as the live agents are: it is what splits the reply from the
        # moves block it ends with, so a test that bypassed it would prove nothing about the buttons.
        async for event in with_volume_events(scripted()):
            yield event


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, _ScriptedAgent, Path]]:
    """A Studio BFF on a throwaway workspace, driven by the scripted agent."""
    monkeypatch.setenv("KONFAI_STUDIO_LLM", "openai")  # no LLM call for titles or extra suggestions
    session = tmp_path / "sessions" / "exp"
    session.mkdir(parents=True)
    agent = _ScriptedAgent()
    registry = _Registry()
    monkeypatch.setattr(bff, "_reg", registry)
    monkeypatch.setattr(registry, "agent", lambda name: _ready(agent))
    with TestClient(bff.app) as client:
        yield client, agent, session


async def _ready(agent: _ScriptedAgent) -> _ScriptedAgent:
    return agent


def turn(client: TestClient, message: str, session: str = "exp") -> list[dict[str, Any]]:
    with client.stream("POST", "/api/chat", json={"message": message, "session": session}) as response:
        assert response.status_code == 200
        return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


def of_type(events: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    found = [event for event in events if event.get("type") == kind]
    assert found, f"the turn emitted no {kind!r} event"
    return found[0]


def record_job(session: Path, **fields: Any) -> None:
    """Write a job record exactly where konfai-mcp writes it, so the BFF reads a real one."""
    job_dir = session / ".konfai_mcp" / "jobs" / str(fields.get("job_id", "job-1"))
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = {"job_id": "job-1", "kind": "train", "status": "done", "run_name": "run_01", "created_at": 1.0}
    (job_dir / "job.json").write_text(json.dumps({**payload, **fields}), encoding="utf-8")


TEXT_ONLY = [{"type": "text", "text": "ok"}, {"type": "done"}]


def test_the_chosen_effort_reaches_the_agent_and_never_outlives_its_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KONFAI_STUDIO_LLM", "claude-code")
    registry = _Registry()
    monkeypatch.setattr(bff, "_reg", registry)
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "konfai_studio.registry.make_agent", lambda name, **options: built.append(options) or _ScriptedAgent()
    )
    with TestClient(bff.app) as client:
        assert client.post("/api/llm", json={"effort": "max"}).json()["effort"] == "max"
        asyncio.run(registry.agent("exp"))
        assert built[-1]["effort"] == "max"

        assert client.post("/api/llm", json={"effort": "ultra"}).status_code == 400
        # The API assistants stop at high: an effort they do not offer is dropped with the backend change.
        assert client.post("/api/llm", json={"brain": "openai"}).json()["effort"] == ""
        asyncio.run(registry.agent("exp"))
        assert built[-1]["effort"] is None


@pytest.mark.parametrize("while_streaming", [True, False])
def test_a_turn_the_browser_left_is_not_answered_in_the_next(
    monkeypatch: pytest.MonkeyPatch, while_streaming: bool
) -> None:
    """A page reloaded mid-answer closes the stream between two frames, or cancels it while the agent works."""

    class _Conversation(_ScriptedAgent):
        """As the SDK client does, hands the messages a turn left unread to the next one."""

        def __init__(self) -> None:
            super().__init__()
            self.unread: list[str | None] = []

        async def send(self, message: str) -> AsyncIterator[dict[str, Any]]:
            self.unread += [f"about {message.splitlines()[-1]}", "the end", None]
            while (text := self.unread.pop(0)) is not None:
                yield {"type": "text", "text": text}
                await asyncio.sleep(0.05)
            yield {"type": "done"}

    monkeypatch.setenv("KONFAI_STUDIO_LLM", "openai")
    monkeypatch.setattr(bff, "_reg", _Registry())
    monkeypatch.setattr("konfai_studio.registry.make_agent", lambda *_, **__: _Conversation())

    async def frames(message: str) -> Any:
        return (await bff.chat(bff.ChatRequest(message=message, session="exp"))).body_iterator

    async def two_turns() -> str:
        left = await frames("one")
        await anext(left)
        if while_streaming:
            await left.aclose()
        else:
            waiting = asyncio.ensure_future(anext(left))
            await asyncio.sleep(0)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
        return "".join([frame async for frame in await frames("two")])

    assert "about two" in asyncio.run(two_turns())


def test_a_first_turn_cut_short_leaves_a_conversation_to_resume() -> None:
    sdk = pytest.importorskip("claude_agent_sdk")
    from konfai_studio.agent import ClaudeCodeAgent

    async def query(message: str) -> None: ...

    async def receive() -> AsyncIterator[Any]:
        yield sdk.AssistantMessage(content=[sdk.TextBlock("hi")], model="m", session_id="conversation-7")

    kept: list[str] = []
    agent = ClaudeCodeAgent("default", on_session_id=kept.append)
    agent._client = SimpleNamespace(query=query, receive_response=receive)  # type: ignore[assignment]

    async def cut() -> None:
        await anext(agent.send("hello"))

    asyncio.run(cut())
    assert kept == ["conversation-7"]


def test_a_tool_call_cut_at_the_token_limit_is_not_kept_without_its_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from konfai_studio.agent import AnthropicBackend

    text, call = {"type": "text", "text": "I launch it."}, {"type": "tool_use", "id": "t1", "name": "run_train"}
    content = [SimpleNamespace(type=block["type"], model_dump=lambda block=block: block) for block in (text, call)]

    class _Stream:
        async def __aenter__(self) -> _Stream:
            return self

        async def __aexit__(self, *exc: object) -> None: ...

        @property
        async def text_stream(self) -> AsyncIterator[str]:
            yield text["text"]

        async def get_final_message(self) -> SimpleNamespace:
            return SimpleNamespace(content=content, stop_reason="max_tokens")

    client = SimpleNamespace(messages=SimpleNamespace(stream=lambda **_: _Stream()))
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(AsyncAnthropic=lambda: client, APIError=RuntimeError))

    async def answer() -> list[dict[str, Any]]:
        return [event async for event in backend.send("train it")]

    backend = AnthropicBackend([], None, "model")  # type: ignore[arg-type]
    assert "max_tokens" in asyncio.run(answer())[-1]["message"]
    assert backend._history == [{"role": "user", "content": "train it"}, {"role": "assistant", "content": [text]}]


@pytest.mark.parametrize("written", ['{"config": "Conf', '["Config.yml"]'])
def test_a_tool_call_whose_arguments_cannot_be_read_is_asked_again_and_not_run(
    monkeypatch: pytest.MonkeyPatch, written: str
) -> None:
    from konfai_studio.agent import OpenAIBackend

    call = SimpleNamespace(index=0, id="c1", function=SimpleNamespace(name="run_train", arguments=written))
    answers = [SimpleNamespace(content="", tool_calls=[call]), SimpleNamespace(content="I ask again.", tool_calls=None)]
    ran: list[Any] = []

    async def create(**_: Any) -> AsyncIterator[SimpleNamespace]:
        async def chunks() -> AsyncIterator[SimpleNamespace]:
            yield SimpleNamespace(choices=[SimpleNamespace(delta=answers.pop(0))])

        return chunks()

    async def run(name: str, args: dict[str, Any]) -> tuple[bool, str]:
        ran.append((name, args))
        return True, "launched"

    async def answer() -> list[dict[str, Any]]:
        return [event async for event in backend.send("train it")]

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=lambda **_: client))
    backend = OpenAIBackend([], run, "model")
    assert asyncio.run(answer())[-1] == {"type": "done"}
    _, _, asked, result, _ = backend._history
    assert ran == [] and asked["tool_calls"][0]["function"]["arguments"] == "{}"
    assert result["tool_call_id"] == "c1" and "make the call again" in result["content"]


def test_deleting_an_experiment_stops_its_job_first_and_leaves_every_other_file(
    studio: tuple[TestClient, _ScriptedAgent, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, session = studio
    for file in ("sessions/other/Config.yml", "data/ct.mha", "sessions/exp/Checkpoints/run_01/last.pt"):
        (tmp_path / file).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / file).touch()
    (session / "Dataset").symlink_to(tmp_path / "data")
    job = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    record_job(session, status="running", pid=job.pid, proc_create_time=psutil.Process(job.pid).create_time())

    async def unreachable(*_: Any) -> tuple[bool, str]:
        return False, "konfai-mcp did not answer"

    async def cancel(name: str, tool: str, args: dict[str, Any]) -> tuple[bool, str]:
        assert (name, tool, args["job_id"], session.is_dir()) == ("exp", "cancel_job", "job-1", True)
        job.kill()
        job.wait()
        return True, ""

    try:
        monkeypatch.setattr("konfai_studio.registry.call_mcp_tool", unreachable, raising=False)
        refused = client.post("/api/sessions/delete", json={"name": "exp"})
        assert refused.status_code == 409 and "did not answer" in refused.json()["detail"]
        assert (session / "Checkpoints" / "run_01" / "last.pt").is_file()

        monkeypatch.setattr("konfai_studio.registry.call_mcp_tool", cancel, raising=False)
        before = {path for path in tmp_path.rglob("*") if session not in (path, *path.parents)}
        deleted = client.post("/api/sessions/delete", json={"name": "exp"}).json()
    finally:
        job.kill()
        job.wait()

    assert deleted["removed"] and deleted["sessions"] == ["other"]
    assert not session.exists()
    assert before <= set(tmp_path.rglob("*"))


def test_a_fresh_experiment_is_told_to_start_at_the_data(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    client, agent, _ = studio
    agent.script = TEXT_ONLY

    events = turn(client, "here is my data")

    assert agent.messages[0].startswith("[state] stage=dataset_inspection\n[now] Inspect the dataset")
    assert of_type(events, "state")["stage"] == "dataset_inspection"
    assert of_type(events, "next_prompts")["prompts"][0]["label"] == "Inspect dataset"


def test_the_next_turn_carries_what_the_last_one_achieved_not_what_it_said(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """The state is re-read from the workspace, so it reflects the config the turn really wrote."""
    client, agent, session = studio
    agent.script = TEXT_ONLY
    agent.effect = lambda: (session / "Config.yml").write_text(CONFIG, encoding="utf-8")
    turn(client, "set up a segmentation on /data/pelvis")

    agent.effect = None
    turn(client, "what does patch size mean?")

    second = agent.messages[1]
    # Rooted without a drive, the config's path names the session's drive on Windows.
    assert second.startswith(f"[state] stage=configuration dataset={(session / '/data/pelvis').resolve()}")
    assert "groups=CT/Label" in second
    assert "[now] Validate the config" in second
    assert "set up a segmentation" not in second  # the previous turn is never replayed
    assert len(second.splitlines()[0]) < 200


def test_a_backend_change_keeps_only_a_model_the_new_backend_lists(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """Decided by the server, so every answer of /api/llm holds a model of its backend, whichever the page reads."""
    client, _, _ = studio
    assert client.post("/api/llm", json={"model": "llama3"}).json()["model"] == "llama3"
    assert client.post("/api/llm", json={"brain": "anthropic"}).json()["model"] == ""
    listed = bff._CLAUDE_MODELS[1]["id"]
    assert client.post("/api/llm", json={"model": listed}).json()["model"] == listed
    assert client.post("/api/llm", json={"brain": "claude-code"}).json()["model"] == listed
    assert client.post("/api/llm", json={"brain": "openai"}).json()["model"] == ""


def test_a_changed_backend_or_key_is_taken_at_the_next_turn_and_cuts_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KONFAI_STUDIO_LLM_API_KEY", "old")
    registry = _Registry()
    monkeypatch.setattr(bff, "_reg", registry)
    closed: list[_ScriptedAgent] = []

    class _Agent(_ScriptedAgent):
        async def __aexit__(self, *exc: object) -> None:
            closed.append(self)

    monkeypatch.setattr("konfai_studio.registry.make_agent", lambda *_, **__: _Agent())
    with TestClient(bff.app) as client:
        for change in ({"local_api_key": "new"}, {"brain": "openai"}, {"brain": "anthropic"}):
            answering = asyncio.run(registry.agent("exp"))
            client.post("/api/llm", json=change)
            assert answering not in closed
            assert asyncio.run(registry.agent("exp")) is not answering and answering in closed


def test_a_backend_changed_while_an_agent_is_built_is_taken_at_the_next_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KONFAI_STUDIO_LLM", "anthropic")
    registry = _Registry()
    built: list[str] = []

    class _Agent(_ScriptedAgent):
        async def __aenter__(self) -> _Agent:
            registry.set_brain("openai")
            return self

    def make(*_: Any, brain: str, **__: Any) -> _Agent:
        built.append(brain)
        return _Agent()

    monkeypatch.setattr("konfai_studio.registry.make_agent", make)
    for _ in range(3):
        asyncio.run(registry.agent("exp"))
    assert built == ["anthropic", "openai"]


def test_reading_and_copying_an_experiment_leaves_the_server_free(
    studio: tuple[TestClient, _ScriptedAgent, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, session = studio
    (session / "Checkpoints").mkdir()
    called: list[str] = []
    blocked: list[str] = []

    def watch(owner: Any, name: str) -> None:
        real = getattr(owner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            called.append(name)
            with suppress(RuntimeError):
                asyncio.get_running_loop()
                blocked.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)

    watch(bff, "state_for")
    watch(bff, "_latest_job")
    watch(bff, "metric_files")
    watch(bff.shutil, "copytree")
    watch(sys.modules[_Registry.__module__], "_delete_workspace")

    turn(client, "hello")
    for route in ("experiment?session=exp", "sessions/status", "evaluations?session=exp"):
        assert client.get(f"/api/{route}").status_code == 200
    assert client.post("/api/sessions/export", json={"session": "exp", "output": str(tmp_path / "out")}).json()["ok"]
    assert client.post("/api/sessions/delete", json={"name": "exp"}).json()["removed"]

    assert set(called) == {"state_for", "_latest_job", "metric_files", "copytree", "_delete_workspace"}
    assert blocked == []


def test_a_live_request_reaches_only_the_training_the_page_showed(
    studio: tuple[TestClient, _ScriptedAgent, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A request confirmed for a training that ended is not applied to the one that started meanwhile, a RESUME
    of the same run included: the page names the job the live feed gave it."""
    client, _, session = studio
    record_job(session, job_id="job-1", run_name="B", status="done", created_at=1.0)
    record_job(session, job_id="job-2", run_name="B", status="running", created_at=2.0)
    sent: list[dict[str, Any]] = []

    async def control(name: str, tool: str, args: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        sent.append(args)
        return True, "", {"ok": True, "revision": 1}

    monkeypatch.setattr(bff, "_mcp_json", control)
    request = {"session": "exp", "stop_after_epoch": True}
    refused = client.post("/api/job/tunables", json={**request, "job": "job-1"}).json()
    assert refused["ok"] is False and "no longer" in refused["detail"] and sent == []
    assert client.post("/api/job/tunables", json={**request, "job": "job-2"}).json()["ok"] is True
    assert sent == [{"job_id": "job-2", "source": "studio-panel", "stop_after_epoch": True}]
    # A loss is set by its path in the run's config; null, which removes one, reaches the tool.
    losses = {"Trainer.Model.UNet.outputs_criterions.Out.targets_criterions.SEG.criterions_loader.Dice": None}
    client.post("/api/job/tunables", json={"session": "exp", "set_parameters": losses})
    assert sent[1:] == [{"job_id": "job-2", "source": "studio-panel", "set_parameters": losses}]


def test_the_page_reads_what_a_running_training_is_set_to(
    studio: tuple[TestClient, _ScriptedAgent, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, session = studio
    assert client.get("/api/job/settings", params={"session": "exp"}).json()["ok"] is False
    record_job(session, job_id="job-1", run_name="B", status="running", created_at=1.0)
    answers = {
        "control_training": {"ok": True, "settings": {"Trainer.it_validation": 5}},
        "list_components": {"components": [{"name": "Dice", "config_reference": "Dice"}]},
    }

    asked: list[str] = []

    async def tool(name: str, tool: str, args: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        asked.append(tool)
        await asyncio.sleep(0.05)
        assert len(asked) == 2  # each starts a konfai-mcp process: together, not one after the other
        return True, "", answers[tool]

    monkeypatch.setattr(bff, "_mcp_json", tool)
    read = client.get("/api/job/settings", params={"session": "exp"}).json()
    assert read == {"ok": True, "settings": {"Trainer.it_validation": 5}, "criteria": ["Dice"]}


def test_a_launched_job_is_reported_as_open_not_as_a_result(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """The turn claims success in words; the job record says it is still running, and the record wins."""
    client, agent, session = studio
    agent.script = [{"type": "text", "text": "Training finished successfully!"}, {"type": "done"}]
    agent.effect = lambda: record_job(session, status="running", pid=os.getpid())

    events = turn(client, "train it")

    state = of_type(events, "state")
    assert state["stage"] == "running"
    assert of_type(events, "next_prompts")["prompts"][0]["label"] == "Get job status"
    turn(client, "and?")
    assert "[now] Job job-1 is still open" in agent.messages[1]


def test_a_finished_run_that_wrote_nothing_is_not_a_success(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    client, agent, session = studio
    agent.script = TEXT_ONLY
    agent.effect = lambda: record_job(session, kind="prediction", status="done")

    events = turn(client, "predict")

    state = of_type(events, "state")
    assert state["stage"] == "failed" and state["diagnosis"]["kind"] == "missing_outputs"


def test_a_failed_run_comes_back_diagnosed_with_its_correction(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    client, agent, session = studio
    agent.script = TEXT_ONLY
    agent.effect = lambda: record_job(session, status="error", error="torch.cuda.OutOfMemoryError: CUDA out of memory")

    events = turn(client, "train it")

    assert of_type(events, "state")["diagnosis"]["kind"] == "out_of_memory"
    assert of_type(events, "next_prompts")["prompts"][0]["label"] == "Read job log"
    turn(client, "why?")
    assert "[now] run_01 failed: the run ran out of memory" in agent.messages[1]
    assert "lower the patch size" in agent.messages[1]


def test_training_hands_over_to_prediction(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    """A trained model is not the end of the workflow, and the bar says what follows."""
    client, agent, session = studio
    agent.script = TEXT_ONLY
    agent.effect = lambda: (
        record_job(session, status="done"),
        (session / "Checkpoints" / "run_01").mkdir(parents=True),
    )

    events = turn(client, "train it")

    assert of_type(events, "state")["stage"] == "checkpoint_selection"
    labels = [prompt["label"] for prompt in of_type(events, "next_prompts")["prompts"]]
    assert labels[0] == "Run prediction"


def test_the_assistant_writes_its_own_buttons_at_the_end_of_its_reply(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """The buttons come out of the reply itself: no second model call, and no wait after the answer.
    The block is stripped from what the user reads and becomes the bar."""
    client, agent, session = studio
    agent.script = [
        {"type": "text", "text": "Training finished. Which do you want next?\n\n<<NEXT"},
        {"type": "text", "text": ">>\nPredict The 40 CT Cases :: Run run_01's best checkpoint on /data/pelvis."},
        {"type": "text", "text": "\nCompare With The App :: Compare run_01 against TotalSegmentator.\n"},
        {"type": "done"},
    ]
    agent.effect = lambda: (session / "Checkpoints" / "run_01").mkdir(parents=True)

    events = turn(client, "train it")

    shown = "".join(event["text"] for event in events if event.get("type") == "text")
    assert shown.strip() == "Training finished. Which do you want next?"  # the marker never reaches the user
    assert "<<NEXT" not in shown and "::" not in shown

    rounds = [event["prompts"] for event in events if event.get("type") == "next_prompts"]
    assert len(rounds) == 1, "the buttons must not be shown twice and change under the user"
    assert [move["label"] for move in rounds[0]] == ["Predict The 40 CT Cases", "Compare With The App"]
    assert rounds[0][0]["prompt"] == "Run run_01's best checkpoint on /data/pelvis."


def test_a_silent_llm_still_leaves_a_usable_bar(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    """The fixture's brain has no side channel for proposals, so every button here is the derived one."""
    client, agent, session = studio
    agent.script = TEXT_ONLY
    agent.effect = lambda: (session / "Checkpoints" / "run_01").mkdir(parents=True)

    prompts = of_type(turn(client, "train it"), "next_prompts")["prompts"]

    assert [prompt["label"] for prompt in prompts][:3] == [
        "Run prediction",
        "Read training curves",
        "Package app from session",
    ]
    dataset = str((session / "/data/pelvis").resolve())
    assert all(dataset in p["prompt"] or "run_01" in p["prompt"] for p in prompts)


def test_a_correction_typed_mid_turn_cuts_the_turn_short(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    """Typing while it works is a correction, so the turn is interrupted rather than left to finish
    everything it had planned. The correction itself is sent by the front, as the next turn."""
    client, agent, _ = studio
    cut: list[str] = []
    agent.interrupt = lambda: _true(cut)  # type: ignore[attr-defined]
    bff._reg.register("exp")
    bff._reg._sessions["exp"].agent = agent  # what a live turn leaves behind

    assert client.post("/api/chat/interrupt", json={"session": "exp"}).json() == {"ok": True}
    assert cut == ["interrupted"]


def test_interrupting_a_backend_that_cannot_is_not_an_error(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    """An API brain has no interrupt channel: the front is told so, and falls back to queueing."""
    client, _agent, _ = studio
    assert client.post("/api/chat/interrupt", json={"session": "exp"}).json() == {"ok": False}


async def _true(seen: list[str]) -> bool:
    seen.append("interrupted")
    return True


def test_every_turn_ends_with_a_state_and_a_move(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    client, agent, _ = studio
    for script in (TEXT_ONLY, [{"type": "done"}], []):
        agent.script = script
        events = turn(client, "go on")
        assert of_type(events, "state")["stage"]
        assert of_type(events, "next_prompts")["prompts"]


def test_a_broken_turn_still_says_where_the_experiment_stands(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """An LLM that dies mid-turn must not leave the user staring at an error with nothing to click."""
    client, agent, _ = studio

    async def explode(message: str) -> AsyncIterator[dict[str, Any]]:
        agent.messages.append(message)
        raise RuntimeError("the model went away")
        yield {}  # pragma: no cover - unreachable, marks this an async generator

    agent.send = explode  # type: ignore[method-assign]
    events = turn(client, "go")

    assert of_type(events, "error")["message"] == "the model went away"
    assert of_type(events, "state")["stage"] == "dataset_inspection"
    assert of_type(events, "next_prompts")["prompts"]


def test_the_state_and_the_moves_survive_a_reload(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    client, _agent, session = studio
    (session / "Config.yml").write_text(CONFIG, encoding="utf-8")

    payload = client.get("/api/experiment?session=exp").json()

    assert payload["workflow"]["stage"] == "configuration"
    assert payload["moves"][0]["label"] == "Check config"


# --- the front the browser is given ------------------------------------------------------------------


def test_the_index_is_never_cached_and_the_assets_always_are(studio: tuple[TestClient, _ScriptedAgent, Path]) -> None:
    """index.html is what names the fingerprinted bundle, so a cached one pins the browser to the
    previous build: an updated Studio silently serving the old front. The assets it names carry a hash,
    so their bytes never change and they can be cached for a year."""
    client, _agent, _ = studio
    from konfai_studio.server import WEB_DIR

    if not (WEB_DIR / "index.html").is_file():
        pytest.skip("front not built in this tree")
    index = client.get("/")
    assert "no-cache" in index.headers.get("cache-control", ""), "a cached index pins the old front"

    built = sorted((WEB_DIR / "assets").glob("*.js")) if (WEB_DIR / "assets").is_dir() else []
    if not built:
        pytest.skip("front not built in this tree")

    index = client.get("/")
    assert "no-cache" in index.headers.get("cache-control", ""), "a cached index pins the old front"
    asset = client.get(f"/assets/{built[0].name}")
    assert "immutable" in asset.headers.get("cache-control", "")


def test_an_interrupted_turn_keeps_the_buttons_that_still_apply(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """A turn cut short writes no moves block. Falling straight back to the generic fill-in throws away
    the last real ones, they still apply while the experiment has not moved."""
    client, agent, _ = studio
    agent.script = [
        {"type": "text", "text": "Which do you want?\n<<NEXT>>\nDo MR To CT :: Fine-tune the MR->CT app.\n"},
        {"type": "done"},
    ]
    first = of_type(turn(client, "inspect it"), "next_prompts")["prompts"]
    assert first[0]["label"] == "Do MR To CT"

    agent.script = [{"type": "done"}]  # interrupted: no text, no block
    kept = of_type(turn(client, "wait"), "next_prompts")["prompts"]

    assert kept[0]["label"] == "Do MR To CT", "the assistant's own moves survive a turn that wrote none"


def test_a_question_is_not_padded_with_tool_named_buttons(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """When the reply asks a question its moves ARE the options. A derived "Run train" beside them answers
    a question nobody asked, and launches the config the reply just said was wrong."""
    client, agent, session = studio
    agent.script = [
        {"type": "text", "text": "That patch cannot work. Which do you want?\n<<NEXT>>\n"},
        {"type": "text", "text": "Keep 2.5D :: Set patch_size to [1, 512, 512] in run_01.\n"},
        {"type": "text", "text": "Go 3D :: Switch run_01 to a 3D model.\n"},
        {"type": "done"},
    ]
    agent.effect = lambda: (session / "Checkpoints" / "run_01").mkdir(parents=True)

    prompts = of_type(turn(client, "use a huge patch"), "next_prompts")["prompts"]

    assert [move["label"] for move in prompts] == ["Keep 2.5D", "Go 3D"]


def test_remembered_buttons_are_dropped_once_the_experiment_moves(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """They describe a state. Once a job has run, they are stale and the derived moves are more honest."""
    client, agent, session = studio
    agent.script = [
        {"type": "text", "text": "ok\n<<NEXT>>\nInspect The Data :: Inspect /data/pelvis.\n"},
        {"type": "done"},
    ]
    turn(client, "hello")

    agent.script = [{"type": "done"}]
    agent.effect = lambda: record_job(session, status="running", pid=os.getpid())
    moved = of_type(turn(client, "and now"), "next_prompts")["prompts"]

    assert "Inspect The Data" not in [move["label"] for move in moved]
    assert moved[0]["label"] == "Get job status"


def test_the_transcript_is_served_to_a_browser_that_missed_the_turns(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """The browser stores its transcript in localStorage, per device. The server records what it
    streamed, so a second browser has something to adopt instead of an empty chat."""
    client, agent, _session = studio
    agent.script = [{"type": "text", "text": "bonjour "}, {"type": "text", "text": "toi"}, {"type": "done"}]
    turn(client, "salut")

    history = client.get("/api/chat/history", params={"session": "exp"}).json()["messages"]

    assert history[-2] == {"role": "user", "text": "salut"}
    assert history[-1]["role"] == "assistant"
    assert history[-1]["parts"] == [{"kind": "text", "text": "bonjour toi"}]


def test_the_transcript_survives_the_agent_resetting_the_workspace(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """initialize_session(overwrite=True) legitimately rmtrees the konfai-mcp workspace. The chat
    history lives outside it, so a turn whose tools reset the workspace no longer erases the
    conversation that led there (seen live: every experiment lost its opening turns this way), and a
    fresh workspace no longer looks non-empty because of a transcript."""
    client, agent, session = studio
    agent.script = [{"type": "text", "text": "inspected"}, {"type": "done"}]
    turn(client, "inspect my dataset")
    assert not (session / "transcript.json").exists(), "the transcript must not sit in the mcp workspace"

    shutil.rmtree(session)  # what initialize_session(overwrite=True) does mid-turn
    session.mkdir(parents=True)
    agent.script = [{"type": "text", "text": "trained"}, {"type": "done"}]
    turn(client, "now train")

    history = client.get("/api/chat/history", params={"session": "exp"}).json()["messages"]
    assert [m.get("text") or m["parts"][0]["text"] for m in history] == [
        "inspect my dataset",
        "inspected",
        "now train",
        "trained",
    ]


def test_an_interrupted_tool_is_recorded_as_cut_not_left_running(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """A stream that dies before the tool answers still leaves a turn on disk, with the tool marked
    interrupted, not spinning forever on whichever browser reloads it."""
    client, agent, _session = studio
    agent.script = [
        {"type": "text", "text": "je lance"},
        {"type": "tool_call", "name": "run_train", "input": {"config": "Config.yml"}},
    ]
    turn(client, "va")

    history = client.get("/api/chat/history", params={"session": "exp"}).json()["messages"]

    tool = history[-1]["parts"][-1]
    assert tool["kind"] == "tool" and tool["name"] == "run_train"
    assert tool["status"] == "error" and tool["preview"] == "interrupted"


def test_a_jobless_experiment_still_appears_in_the_status_poll(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """The status poll is also how a browser discovers an experiment created elsewhere; one that has not
    run anything yet must not be invisible for exactly as long as it is being configured."""
    client, _agent, _session = studio

    statuses = client.get("/api/sessions/status").json()["statuses"]

    assert statuses == {"exp": ""}


def test_the_bar_keeps_the_assistants_own_buttons_until_the_experiment_moves(
    studio: tuple[TestClient, _ScriptedAgent, Path],
) -> None:
    """The bar re-reads this endpoint on a reload, and now also when a job starts or ends. Its answer has
    to be the one a turn would give: the assistant's own buttons name what it just described, and the
    derived list is the fill-in for when they no longer describe where the experiment stands."""
    client, _agent, _session = studio
    own = [{"label": "Look at the sCT", "prompt": "Open the synthetic CT next to the real one."}]

    bff._reg.remember_moves("exp", own, state_line(bff._state("exp")))
    assert [move["label"] for move in client.get("/api/experiment", params={"session": "exp"}).json()["moves"]] == [
        "Look at the sCT"
    ]

    bff._reg.remember_moves("exp", own, "a state this experiment has left")
    labels = [move["label"] for move in client.get("/api/experiment", params={"session": "exp"}).json()["moves"]]
    assert labels and "Look at the sCT" not in labels


def test_a_transcript_is_resumed_only_by_the_backend_that_wrote_it(tmp_path: Path) -> None:
    """Switching brain rebuilds the agent, which reloads the saved conversation. The Anthropic and
    OpenAI backends do not share a message schema, so resuming across a switch would fail the next turn
    rather than continue it: the transcript carries the backend that wrote it, and only it resumes."""
    from konfai_studio.agent import _saved_history

    path = tmp_path / "history.json"
    messages = [{"role": "user", "content": "segment these CT volumes"}]
    path.write_text(json.dumps({"backend": "anthropic", "messages": messages}), encoding="utf-8")

    assert _saved_history(path, "anthropic") == messages
    assert _saved_history(path, "openai") is None
    assert _saved_history(tmp_path / "absent.json", "anthropic") is None

    path.write_text("{ not json", encoding="utf-8")
    assert _saved_history(path, "anthropic") is None


def test_the_newest_message_carries_the_cache_breakpoint_and_the_stored_history_none() -> None:
    """The Claude API rereads a conversation from its cache up to a breakpoint: one on the newest block covers
    everything before it. Left in the stored history they would pile up past the four a request takes."""
    from konfai_studio.agent import _with_cache_breakpoint

    marker = {"type": "ephemeral"}
    result = {"type": "tool_result", "tool_use_id": "t1", "content": "{}"}
    history = [
        {"role": "user", "content": "segment these CT volumes"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "list_apps", "input": {}}]},
        {"role": "user", "content": [result]},
    ]

    sent = _with_cache_breakpoint(history)
    assert sent[:2] == history[:2]
    assert sent[2]["content"] == [{**result, "cache_control": marker}]
    assert "cache_control" not in json.dumps(history)

    opening = _with_cache_breakpoint(history[:1])
    assert opening[0]["content"] == [{"type": "text", "text": "segment these CT volumes", "cache_control": marker}]


def test_a_brain_that_is_not_one_of_the_three_is_refused_with_their_names() -> None:
    with pytest.raises(RuntimeError, match="'claude-code', 'anthropic', or 'openai'"):
        make_agent("default", brain="ollama")


def test_a_local_backend_is_never_asked_for_a_model_nobody_named() -> None:
    with pytest.raises(RuntimeError, match="KONFAI_STUDIO_MODEL"):
        make_agent("default", brain="openai")


def test_the_claude_code_brain_names_the_built_in_tools_it_keeps() -> None:
    """A list of refused tools goes stale as Claude Code adds some. The ones Studio names read, and never write
    or run: the file or the paper's page a user attaches still reaches the assistant."""
    pytest.importorskip("claude_agent_sdk")
    from konfai_studio.agent import ClaudeCodeAgent

    tools = set(ClaudeCodeAgent("default")._client.options.tools)

    assert {"Read", "WebFetch"} <= tools
    assert not tools & {"Bash", "Write", "Edit", "NotebookEdit", "Agent", "Task", "ToolSearch"}
