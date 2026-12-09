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

"""The live-control channel yields each new revision's tunables exactly once, and never crashes on junk."""

import json
import os
from pathlib import Path

import psutil
from konfai.utils.live_control import LiveControl


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_missing_file_is_nothing_pending(tmp_path: Path) -> None:
    assert LiveControl(tmp_path / "control.json").take() is None


def test_a_new_revision_is_taken_once(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    live = LiveControl(control)
    _write(control, {"revision": 1, "lr": 1e-4, "it_validation": 5})

    assert live.take() == {"lr": 1e-4, "it_validation": 5}
    assert live.take() is None  # same revision -> already applied


def test_a_higher_revision_is_taken_again(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    live = LiveControl(control)
    _write(control, {"revision": 1, "lr": 1e-4})
    live.take()
    _write(control, {"revision": 2, "lr": 5e-5})

    assert live.take() == {"lr": 5e-5}


def test_a_stale_or_equal_revision_is_ignored(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    live = LiveControl(control)
    _write(control, {"revision": 3, "it_validation": 2})
    live.take()
    _write(control, {"revision": 2, "it_validation": 9})  # lower than last seen

    assert live.take() is None


def test_a_request_written_before_the_run_started_is_not_taken(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    _write(control, {"revision": 4, "stop_after_epoch": True})  # sent to the run a RESUME continues
    os.utime(control, (1, 1))

    live = LiveControl(control)

    assert live.take() is None
    _write(control, {"revision": 5, "lr": 1e-4})
    assert live.take() == {"lr": 1e-4}
    assert live.revision == 5


def test_a_request_written_while_the_run_was_starting_is_taken_at_the_first_poll(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    _write(control, {"revision": 4, "lr": 1e-4})  # after this process started, before its trainer was built

    live = LiveControl(control)

    assert live.take() == {"lr": 1e-4}
    assert live.take() is None


def test_a_rank_spawned_after_a_request_still_takes_it(tmp_path: Path, monkeypatch) -> None:
    control = tmp_path / "control.json"
    _write(control, {"revision": 4, "lr": 1e-4})  # after the job started, before this rank was spawned
    created = psutil.Process().create_time()
    os.utime(control, (created - 5, created - 5))
    monkeypatch.setenv("KONFAI_JOB_STARTED", str(created - 10))

    assert LiveControl(control).take() == {"lr": 1e-4}


def test_malformed_or_non_dict_content_is_nothing_pending(tmp_path: Path) -> None:
    control = tmp_path / "control.json"
    live = LiveControl(control)
    control.write_text("not json{", encoding="utf-8")
    assert live.take() is None
    control.write_text("[1, 2, 3]", encoding="utf-8")
    assert live.take() is None
