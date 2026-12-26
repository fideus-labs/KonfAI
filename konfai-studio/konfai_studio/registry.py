# SPDX-License-Identifier: Apache-2.0
"""One agent per task (konfai-mcp session). ``_Registry`` holds one ``SessionState`` per task, and
``sessions.json`` one object per task."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from fastapi import HTTPException
from konfai_mcp.experiment_state import ACTIVE_STATUS
from konfai_mcp.server_jobs import job_process_alive

from .agent import _brain_name, call_mcp_tool, make_agent
from .jobs import _all_jobs
from .paths import _delete_workspace, _sane_session, _sessions_file, _sessions_root, _studio_session_dir


def _valid_device(value: str) -> str:
    """Normalise a device selection to 'auto', 'cpu', or a CSV of GPU indices ('0' / '0,1'); '' if invalid."""
    value = value.strip()
    if value in {"auto", "cpu"}:
        return value
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return ",".join(parts) if parts and all(p.isdigit() for p in parts) else ""


@dataclass
class SessionState:
    """Everything the registry keys per task: its title, whether the LLM/user named it, the Claude Code
    transcript id (resume-on-restart), its dataset path, its compute device, the live agent, the turn
    lock, and whether the agent must be rebuilt on next use."""

    title: str | None = None
    named: bool = False  # title set by the LLM/user (final)
    sdk_id: str | None = None
    dataset: str = ""
    device: str | None = None  # None = use the registry default
    agent: Any = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stale: bool = False
    # The last buttons the assistant wrote itself, with the state they were written for. A turn that is
    # interrupted writes none, and the generic fallback is a poorer answer than what still applies.
    moves: list[dict[str, str]] = field(default_factory=list)
    moves_state: str = ""


# What sessions.json keeps of a task, beside its name.
_SAVED = ("title", "named", "sdk_id", "dataset", "device")


class _Registry:
    """One agent per task (konfai-mcp session). Agents are created lazily and run concurrently;
    a per-session lock serialises turns within a task, never across tasks."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._order: list[str] = []  # creation order; names() returns it newest-first
        self._create = asyncio.Lock()
        self._brain = _brain_name(None)
        self._model = os.environ.get("KONFAI_STUDIO_MODEL", "")
        self._effort = ""  # how hard the model works on a turn; "" leaves it to the model

    def adopt_workspaces(self) -> None:
        """Take in any konfai-mcp workspace directory not already tracked.

        Run on load AND on every listing: a workspace created outside Studio (konfai-mcp on the command
        line, a colleague's copy dropped in) otherwise stayed invisible until the next restart, which is
        not a state a user can guess their way out of."""
        sessions_dir = _sessions_root()
        if not sessions_dir.is_dir():
            return
        for child in sorted(sessions_dir.iterdir()):
            if child.is_dir() and not child.name.startswith(".") and child.name not in self._sessions:
                self._sessions[child.name] = SessionState()

    def names(self) -> list[str]:
        """Experiments newest-first (creation order reversed); any untracked ids trail, sorted."""
        self.adopt_workspaces()
        return [n for n in reversed(self._order) if n in self._sessions] + self._unordered()

    def _unordered(self) -> list[str]:
        """The tasks no creation order holds, sorted."""
        return sorted(self._sessions.keys() - set(self._order))

    def title(self, name: str) -> str:
        state = self._sessions.get(name)
        return state.title if state is not None and state.title is not None else name

    def titles(self) -> dict[str, str]:
        return {name: self.title(name) for name in self._sessions}

    def is_untitled(self, name: str) -> bool:
        """A session the LLM has not named yet: its title is still the id or a placeholder."""
        state = self._sessions.get(name)
        return not (state is not None and state.named)

    def set_title(self, name: str, title: str) -> None:
        state = self._sessions.setdefault(name, SessionState())
        state.title = title
        state.named = True
        self._save()

    def new_experiment(self) -> str:
        """Allocate a fresh, stable experiment id (its konfai-mcp workspace); the LLM titles it later."""
        n = 1
        while f"experiment-{n}" in self._sessions:
            n += 1
        name = f"experiment-{n}"
        self.register(name, "New experiment")
        return name

    def register(self, name: str, title: str | None = None) -> None:
        is_new = name not in self._order
        state = self._sessions.setdefault(name, SessionState())
        if is_new:
            self._order.append(name)
        if title and not state.named:
            state.title = title
        if is_new:
            self._save()

    def lock(self, name: str) -> asyncio.Lock:
        return self._sessions.setdefault(name, SessionState()).lock

    def brain(self) -> str:
        return self._brain

    def _choose(self, attribute: str, value: str) -> None:
        """Change the LLM, its model or its effort for future turns. Existing agents are marked stale and
        rebuilt on their next turn (under the session lock, so a streaming turn is never torn down
        mid-flight). A conversation survives a change of model or effort: the backend that holds the
        transcript stays."""
        if value != getattr(self, attribute):
            setattr(self, attribute, value)
            self.rebuild_agents()
            self._save()

    def rebuild_agents(self) -> None:
        """Have every task build its agent again on its next turn: each captured its brain and credentials when it
        was built."""
        for name in self._sessions:
            self.invalidate(name)

    def set_brain(self, brain: str) -> None:
        self._choose("_brain", brain)

    def model(self) -> str:
        return self._model

    def set_model(self, model: str) -> None:
        """Pin the LLM model ('' = the backend's default)."""
        self._choose("_model", model)

    def effort(self) -> str:
        return self._effort

    def set_effort(self, effort: str) -> None:
        """Set how hard the model works on a turn ('' = the model's own default)."""
        self._choose("_effort", effort)

    def device(self, name: str) -> str:
        """The task's compute device: 'auto' until one is chosen."""
        state = self._sessions.get(name)
        return state.device if state is not None and state.device else "auto"

    def devices(self) -> dict[str, str]:
        return {n: s.device for n, s in self._sessions.items() if s.device}

    def set_device(self, name: str, device: str) -> None:
        """Preferred compute device(s) for a task's jobs ('auto', 'cpu', or GPU indices '0'/'0,1'). Applied
        as a per-turn directive to the agent: no rebuild, so switching device keeps the conversation intact."""
        value = _valid_device(device) or "auto"
        state = self._sessions.setdefault(name, SessionState())
        if state.device != value:
            state.device = value
            self._save()

    def _set_sdk_id(self, name: str, sdk_id: str) -> None:
        state = self._sessions.get(name)
        if state is not None and sdk_id and state.sdk_id != sdk_id:
            state.sdk_id = sdk_id
            self._save()

    def dataset(self, name: str) -> str:
        state = self._sessions.get(name)
        return state.dataset if state is not None else ""

    def datasets(self) -> dict[str, str]:
        return {n: s.dataset for n, s in self._sessions.items() if s.dataset}

    def set_dataset(self, name: str, path: str) -> None:
        state = self._sessions.setdefault(name, SessionState())
        if path and state.dataset != path:
            state.dataset = path
            self._save()

    async def interrupt(self, name: str) -> bool:
        """Cut a task's running turn short. False when it has no live agent, or a backend that cannot."""
        state = self._sessions.get(name)
        agent = state.agent if state is not None else None
        stop = getattr(agent, "interrupt", None)
        return bool(await stop()) if stop is not None else False

    def remember_moves(self, name: str, moves: list[dict[str, str]], state: str) -> None:
        """Keep the assistant's own buttons and the state they described, for a turn that writes none."""
        session = self._sessions.setdefault(name, SessionState())
        session.moves, session.moves_state = moves, state

    def recall_moves(self, name: str, state: str) -> list[dict[str, str]]:
        """Those buttons back, but only while they still describe where the experiment stands."""
        session = self._sessions.get(name)
        return list(session.moves) if session is not None and session.moves_state == state else []

    def invalidate(self, name: str) -> None:
        """Mark an agent for rebuild on its next use. A stream error can leave the SDK client unusable, so
        reusing it hangs the next turn; the rebuild resumes the transcript, so the conversation continues."""
        state = self._sessions.get(name)
        if state is not None:  # an agent still being built is marked too: it captured what was set before
            state.stale = True

    @staticmethod
    async def _close_agent(state: SessionState) -> None:
        """Drop a task's agent. A failing close keeps neither its replacement nor the task's deletion from going on."""
        agent, state.agent = state.agent, None
        if agent is not None:
            with suppress(Exception):
                await agent.__aexit__(None, None, None)

    async def agent(self, name: str) -> Any:
        self.register(name)
        state = self._sessions[name]
        async with self._create:
            if state.stale:
                state.stale = False
                await self._close_agent(state)
            if state.agent is None:
                state.agent = await make_agent(
                    name,
                    brain=self._brain,
                    model=self._model or None,
                    effort=self._effort or None,
                    resume=state.sdk_id,
                    on_session_id=partial(self._set_sdk_id, name),
                    history_file=_studio_session_dir(name) / "history.json",
                ).__aenter__()
        return state.agent

    @staticmethod
    async def _stop_jobs(name: str) -> None:
        """Stop the jobs of a task: each runs in a process of its own, which outlives the agent and would write its
        workspace again. One that cannot be stopped refuses the deletion."""
        for job in _all_jobs(name):
            process = job.get("pid"), job.get("proc_create_time")
            if job.get("status") in ACTIVE_STATUS and job_process_alive(*process):
                _, detail = await call_mcp_tool(name, "cancel_job", {"job_id": job["job_id"], "wait_s": 5})
                if job_process_alive(*process):
                    raise HTTPException(409, f"job {job['job_id']} could not be stopped, nothing is deleted: {detail}")

    async def remove(self, name: str) -> bool:
        """Delete a task and its workspace. No task is special: a fresh draft is always one click away.
        The session lock is held so a streaming turn is never torn down mid-flight."""
        await self._stop_jobs(name)  # before the lock: a turn may hold it until its job ends
        async with self.lock(name):
            state = self._sessions.get(name)
            if state is not None:
                await self._close_agent(state)
            await self._stop_jobs(name)  # what that turn launched since
            if not await asyncio.to_thread(_delete_workspace, name):
                return False  # still on disk: the next listing would adopt it straight back
        self._sessions.pop(name, None)
        if name in self._order:
            self._order.remove(name)
        self._save()
        return True

    async def close(self) -> None:
        """Drop every live agent, keeping the tasks: Studio stops."""
        # Under the lock agent() builds with, over a snapshot: a registration landing during one of
        # the awaits would resize the dict mid-iteration and leave the remaining agents undropped.
        async with self._create:
            for state in list(self._sessions.values()):
                await self._close_agent(state)

    def load(self) -> None:
        """Restore the tasks from disk and surface any konfai-mcp workspace directory, so a restart keeps
        every task the user started (their jobs and configs already live on disk)."""
        path = _sessions_file()
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                for entry in data["sessions"]:
                    # _session_dir() sanitizes: an unsanitized name would be a workspace no other path touches.
                    name = _sane_session(entry["name"])
                    self._sessions[name] = SessionState(**{key: entry[key] for key in _SAVED})
                brain, model, effort = data["brain"], data["model"], data["effort"]
                # The environment Studio was started with wins, and a model saved for another backend is not its own.
                if brain == self._brain or not os.environ.get("KONFAI_STUDIO_LLM"):
                    self._brain, self._model, self._effort = brain, self._model or model, effort
            except (OSError, ValueError, LookupError, TypeError, AttributeError) as error:
                raise RuntimeError(
                    f"{path} is not a sessions file of this KonfAI Studio (one written before 1.9.2, or a damaged "
                    "one): delete it or move it away. Studio then lists the experiments it finds on disk, under "
                    "their ids."
                ) from error
        self._order = list(self._sessions)
        self.adopt_workspaces()
        self._order += self._unordered()

    def _save(self) -> None:
        target = _sessions_file()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "sessions": [
                    {"name": name, **{key: getattr(self._sessions[name], key) for key in _SAVED}}
                    for name in (*self._order, *self._unordered())
                ],
                "brain": self._brain,
                "model": self._model,
                "effort": self._effort,
            }
            target.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass
