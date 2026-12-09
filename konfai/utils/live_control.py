# Copyright (c) 2025 Valentin Boussot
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

"""Live control channel for a running training job.

A training loop tails a ``control.json`` written into its run directory by an external steerer (the KonfAI
MCP server / Studio) to change tunables (learning rate, validation interval, the last epoch) mid-run without a
restart. Each write carries an incrementing ``revision`` so a change is consumed exactly once, and may name its
``source``, ``[<who>, <RFC 3339 time>]`` as an app session's events do; the trainer applies it at a DDP poll
boundary, answers it with one line of the run's log (``answer``) and records what changed, with the request and
the source that caused it, into the run's config snapshot.
"""

import json
import os
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil


def sender(request: dict[str, Any]) -> list[str] | None:
    """Who sent ``request`` and when, ``[<who>, <RFC 3339 time>]``, or None when it names nobody."""
    source = request.get("source")
    return [str(part) for part in source[:2]] if isinstance(source, list) and source else None


def answer(
    revision: int,
    it: int,
    changes: list[dict[str, Any]],
    refusal: str | None = None,
    who: str | None = None,
    when: str | None = None,
) -> str:
    """The log line a trainer answers request ``revision`` with: who sent it and when, as the request said them,
    then what it changed, nothing, or why it refused. A ``when`` that is not an ISO 8601 time is left out."""
    told = "; ".join(f"{change['key']} {change['from']} -> {change['to']}" for change in changes)
    said = f"refused, {refusal}" if refusal else told or "nothing to change"
    sent = f" from {'-'.join(who.split())}" if who and who.split() else ""
    if sent and when:
        with suppress(ValueError):
            sent += f" ({datetime.fromisoformat(when).isoformat()})"
    return f"[KonfAI] Live control #{revision}{sent} at iteration {it}: {said}"


class LiveControl:
    """Reads a run's control file and yields each new revision's tunables exactly once.

    The file shape is ``{"revision": <int>, "<key>": <value>, ...}``; ``take()`` returns the tunables (minus
    ``revision``) only when a strictly newer revision has appeared since the last call, so a persisted control
    file is not re-applied on every poll.
    """

    def __init__(self, control_path: Path):
        self.control_path = control_path
        #: The revision of the last request taken, which its answer names. A request written before the job's
        #: process was created was for an earlier run of this name, whose directory a RESUME shares: it is not
        #: taken again. One written since was sent while this run was starting: the first poll takes it, in a
        #: rank the launcher spawned later too (``KONFAI_JOB_STARTED``).
        self.revision = self._written().get("revision", 0)
        started = float(os.environ.get("KONFAI_JOB_STARTED") or psutil.Process().create_time())
        with suppress(OSError):
            if self.revision and control_path.stat().st_mtime >= started:
                self.revision -= 1

    def _written(self) -> dict[str, Any]:
        """The control file's request, empty when the file is missing, unreadable or malformed: steering is
        best-effort, never fatal."""
        try:
            data = json.loads(self.control_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) and isinstance(data.get("revision", 0), int) else {}

    def take(self) -> dict[str, Any] | None:
        """The pending tunables if a newer revision was written since the last take, else ``None``."""
        data = self._written()
        if data.get("revision", 0) <= self.revision:
            return None
        self.revision = data["revision"]
        return {key: value for key, value in data.items() if key != "revision"}
