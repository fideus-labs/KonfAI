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

"""WORKFLOW_SPECS is the single source of workflow-kind identity: the static Literal aliases must match
it, and every workflow it names loads and builds."""

from pathlib import Path
from typing import get_args

import pytest
from konfai_mcp import runner, server_support
from konfai_mcp.workflows import (
    JOB_KINDS,
    WORKFLOW_SPECS,
    JobKind,
    WorkflowKind,
)


def test_literal_aliases_match_the_table() -> None:
    # A job kind is either a workflow kind or a konfai-apps kind (run_app_* / fine_tune_app), never else.
    assert set(get_args(WorkflowKind)) == set(WORKFLOW_SPECS)
    assert set(get_args(JobKind)) == set(JOB_KINDS)


def test_an_example_holding_every_workflow_config_loads_every_workflow(tmp_path: Path) -> None:
    template = tmp_path / "Everything"
    template.mkdir()
    for spec in WORKFLOW_SPECS.values():
        (template / spec.config_file).write_text(f"{spec.root_key}: {{}}\n", encoding="utf-8")

    assert set(server_support.load_template_configs(tmp_path, "Everything")) == set(WORKFLOW_SPECS)


def test_every_workflow_command_builds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for module, builder in (
        ("konfai.trainer", "build_train"),
        ("konfai.predictor", "build_predict"),
        ("konfai.evaluator", "build_evaluate"),
        ("konfai.transformer", "build_transform"),
    ):
        monkeypatch.setattr(f"{module}.{builder}", lambda builder=builder, **_: builder)

    for spec in WORKFLOW_SPECS.values():
        assert runner._build_workflow(spec.command, str(tmp_path / spec.config_file)).startswith("build_")
