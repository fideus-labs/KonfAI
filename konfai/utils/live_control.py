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

A training loop reads a ``control.json`` written into its run directory by an external steerer (the KonfAI
MCP server / Studio) to change a run without a restart. A request sets keys of the run's config,
``set_parameters: {dotted path: value}`` (``None`` removes the key; ``SETTING`` says which ones), with ``lr`` for the
rate of every optimizer no path names and ``it_validation`` for the validation interval; ``stop_after_epoch`` ends the
run with the epoch under way. Each write carries an incrementing ``revision`` so a change is consumed exactly once, and
may name its ``source``, ``[<who>, <RFC 3339 time>]`` as an app session's events do. The trainer applies it at a DDP
poll boundary, answers it with one line of the run's log holding the answer as JSON (``LiveControl.answer``, read back
by ``parse_answer``), keeps the last revision it answered beside the request, and records what changed into the
run's config snapshot. A request is fresh when its revision is past the last one answered, so a RESUME, which
shares the run directory, never takes again what a run before it answered.
"""

import json
import re
from collections.abc import Iterator, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

from konfai.utils.config import _escape_key_component

_ANSWER = "[KonfAI] Live control "

#: The config keys a live request sets: the validation interval, a network's learning rate, and anything of its
#: criteria. Everything else is bound when the run starts.
SETTING = re.compile(
    r"Trainer\.(it_validation|Model\.(?P<network>.+?)\.(optimizer\.(?P<lr>lr)|(?P<criteria>outputs_criterions)(\..+)?))"
)


def settings(config: Mapping[str, Any], path: str = "") -> Iterator[tuple[str, Any]]:
    """The dotted path and the value of what a live request may set in a run's ``config``, one criterion an entry."""
    for key, value in config.items():
        here = f"{path}{_escape_key_component(str(key))}"
        setting = SETTING.fullmatch(here)
        if setting and (not setting["criteria"] or path.endswith(".criterions_loader.")):
            yield here, value
        elif isinstance(value, Mapping):
            yield from settings(value, f"{here}.")


def request(control_path: Path) -> dict[str, Any]:
    """The request ``control_path`` holds, empty when the file is missing, unreadable or malformed: steering is
    best-effort, never fatal."""
    try:
        data = json.loads(control_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # not JSON, or not UTF-8
        return {}
    return data if isinstance(data, dict) and isinstance(data.get("revision", 0), int) else {}


def merged(older: Mapping[str, Any], newer: Mapping[str, Any]) -> dict[str, Any]:
    """The request that asks for both, ``newer`` last: a trainer reads the last request only, so one it has not
    answered travels on in the next. What sets a block again sets all it holds, and ``lr`` and ``it_validation`` what a
    path had set."""
    parameters = dict(newer.get("set_parameters") or {})
    held = {
        key: value
        for key, value in (older.get("set_parameters") or {}).items()
        if not any(key == path or key.startswith(f"{path}.") for path in parameters)
        and not ("lr" in newer and key.endswith(".optimizer.lr"))
        and not ("it_validation" in newer and key == "Trainer.it_validation")
    }
    kept = {key: value for key, value in older.items() if key not in ("revision", "source", "set_parameters")}
    return kept | dict(newer) | ({"set_parameters": held | parameters} if held or parameters else {})


def answered(control_path: Path) -> int:
    """The last revision a run answered, 0 before any answer."""
    try:
        return int(control_path.with_name("control.answered").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0


def parse_answer(line: str) -> dict[str, Any] | None:
    """The answer a log line holds (``LiveControl.answer``), or None when it holds none."""
    _, found, said = line.partition(_ANSWER)
    try:
        return json.loads(said) if found else None
    except json.JSONDecodeError:
        return None


class LiveControl:
    """Reads a run's control file and yields each new revision's tunables exactly once."""

    def __init__(self, control_path: Path):
        self.control_path = control_path
        #: The revision of the last request taken, which its answer names.
        self.revision = answered(control_path)

    def take(self) -> dict[str, Any] | None:
        """The pending tunables (minus ``revision``) if a newer revision was written since the last take, else
        ``None``."""
        data = request(self.control_path)
        if data.get("revision", 0) <= self.revision:
            return None
        self.revision = data["revision"]
        return {key: value for key, value in data.items() if key != "revision"}

    def answer(self, it: int, changes: list[dict[str, Any]], refusal: str | None, pending: dict[str, Any]) -> str:
        """Mark the request taken last as answered, and return the log line saying what it changed, nothing, or
        why it refused, with who sent it and when, as the request said them."""
        source = pending.get("source")
        who, when = [*source, None, None][:2] if isinstance(source, list) else (None, None)
        with suppress(OSError):  # steering never stops a run
            self.control_path.with_name("control.answered").write_text(str(self.revision), encoding="utf-8")
        said = {
            "revision": self.revision,
            "source": who,
            "sent": when,
            "it": it,
            "changes": [{key: change[key] for key in ("key", "from", "to")} for change in changes],
            "refused": refusal,
        }
        return _ANSWER + json.dumps(said)
