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
import sys
from collections.abc import Callable
from importlib.metadata import entry_points
from pathlib import Path
from types import ModuleType

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

import konfai_mcp.server_support as server_support  # noqa: E402
from konfai_mcp.config_io import _lint_config_data  # noqa: E402
from konfai_mcp.file_io import read_text_tail  # noqa: E402
from konfai_mcp.workspace import WorkspaceLayout  # noqa: E402


def test_workspace_layout_resolves_paths_inside_session_workspace(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    workspace = layout.ensure_session_workspace()

    assert workspace == tmp_path / "sessions" / "default"
    assert layout.config_path("train") == workspace / "Config.yml"
    assert layout.resolve_workspace_relative_path("nested/file.txt") == workspace / "nested" / "file.txt"
    assert layout.job_state_path("job1") == workspace / ".konfai_mcp" / "jobs" / "job1" / "job.json"

    with pytest.raises(ValueError, match="escapes"):
        layout.resolve_workspace_relative_path("../outside.txt")


def test_workspace_layout_ignores_top_level_dataset_dirs(tmp_path: Path) -> None:
    layout = WorkspaceLayout(tmp_path)
    dataset_dir = tmp_path / "Dataset"
    case_dir = dataset_dir / "CASE_001"
    case_dir.mkdir(parents=True)
    (case_dir / "CT.mha").write_text("", encoding="utf-8")

    assert layout.available_sessions() == []
    assert layout.workspace_dir() == tmp_path / "sessions" / "default"
    assert layout.session_workspace_exists() is False


def test_workspace_layout_uses_session_from_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KONFAI_MCP_SESSION", "challenge round 1")
    layout = WorkspaceLayout(tmp_path)

    assert layout.current_session == "challenge_round_1"
    assert layout.session_dir() == tmp_path / "sessions" / "challenge_round_1"


def test_template_helpers_load_existing_example() -> None:
    examples_root = Path(__file__).resolve().parents[2] / "examples"

    assert "Synthesis" in server_support.available_templates(examples_root)
    summary = server_support.template_summary(examples_root, "Synthesis")
    assert "Config.yml" in summary["yaml_files"]

    configs = server_support.load_template_configs(examples_root, "Synthesis")
    groups = server_support.template_groups(configs)
    assert "train" in groups
    assert "MR" in groups["train"]


def test_classpath_local_file_resolution() -> None:
    assert server_support._classpath_local_file("UNet.yml") == "UNet.yml"
    assert server_support._classpath_local_file("Model:Gan") == "Model.py"
    assert server_support._classpath_local_file("Model.Generator") == "Model.py"
    # Importable konfai paths resolve to a name that does not exist in a template dir.
    assert server_support._classpath_local_file("segmentation.UNet.UNet") == "segmentation.py"


def test_copy_template_subset_pulls_in_referenced_yaml_model(tmp_path: Path) -> None:
    examples_root = Path(__file__).resolve().parents[2] / "examples"
    template = server_support.template_dir(examples_root, "Segmentation")

    copied, skipped_python = server_support.copy_template_subset(
        tmp_path,
        template,
        overwrite=True,
        workflows=["train"],
    )

    # The declarative ``UNet.yml`` model is referenced by Config.yml and must come along,
    # even without include_support_files.
    assert "Config.yml" in copied
    assert "UNet.yml" in copied
    assert (tmp_path / "UNet.yml").exists()
    assert "Evaluation.yml" not in copied
    assert skipped_python == []  # a fully-declarative example seeds runnable with no warning


def test_copy_template_subset_keeps_python_models_opt_in(tmp_path: Path) -> None:
    examples_root = Path(__file__).resolve().parents[2] / "examples"
    template = server_support.template_dir(examples_root, "Synthesis")

    copied, skipped_python = server_support.copy_template_subset(
        tmp_path,
        template,
        overwrite=True,
        workflows=["train"],
    )

    # Synthesis references a local ``Model.py``; Python models stay opt-in, but the omission
    # must be REPORTED: the seeded config cannot resolve without them.
    assert "Config.yml" in copied
    assert "Model.py" not in copied
    assert not (tmp_path / "Model.py").exists()
    assert "Model.py" in skipped_python

    # A stage's file is named by the stage's key.
    _, skipped_python = server_support.copy_template_subset(
        tmp_path, template, overwrite=True, workflows=["prediction"]
    )
    assert "UnNormalize.py" in skipped_python


def test_a_yaml_models_name_and_dimension_are_read_from_its_block() -> None:
    examples_root = Path(__file__).resolve().parents[2] / "examples"
    summary = server_support.template_guidance_summary(examples_root, "Segmentation")["config_summaries"]["train"]
    assert (summary["model_classpath"], summary["model_name"], summary["model_dim"]) == ("UNet.yml", "UNet", 2)

    # A Python model's name is the end of its classpath: the session's module is not imported for it.
    python_model = {"classpath": "Model:Net", "Net": {"dim": 3}}
    assert server_support.model_block(python_model) == ("Net", {"dim": 3})
    assert server_support.model_block({"classpath": "default|UNet.yml"}) == ("UNet", {})
    assert server_support.model_block({"classpath": "default|Missing.yml"}) == ("Missing", {})


def test_the_konfai_mcp_command_runs_the_package_main() -> None:
    commands = entry_points(group="console_scripts", name="konfai-mcp")
    assert {command.value for command in commands} == {"konfai_mcp:main"}


def test_prediction_default_outputs_criterions_lint() -> None:
    # A Predictor Model without an explicit outputs_criterions binds KonfAI's default, which references
    # target group 'Labels'; if the dataset does not load 'Labels', prediction raises MeasureError.
    trap = {
        "Predictor": {
            "Model": {"classpath": "Model:MyNet", "MyNet": {}},
            "Dataset": {"groups_src": {"CT": {"groups_dest": {"CT": {}}}}},
        }
    }
    assert [w["code"] for w in _lint_config_data(trap)] == ["prediction_default_outputs_criterions"]

    # Silent when the trap cannot occur: explicit outputs_criterions, a .yml model builder (defaults to
    # None), a loaded 'Labels' group, or a non-prediction root.
    dataset = {"groups_src": {"CT": {"groups_dest": {"CT": {}}}}}
    for safe in (
        {"Predictor": {"Model": {"classpath": "Model:MyNet", "MyNet": {"outputs_criterions": {}}}, "Dataset": dataset}},
        {"Predictor": {"Model": {"classpath": "UNet.yml", "UNet": {}}, "Dataset": dataset}},
        {
            "Predictor": {
                "Model": {"classpath": "Model:MyNet", "MyNet": {}},
                "Dataset": {"groups_src": {"CT": {"groups_dest": {"Labels": {}}}}},
            }
        },
        {"Trainer": {"Model": {"classpath": "Model:MyNet", "MyNet": {}}, "Dataset": dataset}},
    ):
        assert "prediction_default_outputs_criterions" not in {w["code"] for w in _lint_config_data(safe)}


def test_a_local_signature_keeps_every_kind_of_parameter(tmp_path: Path) -> None:
    source = tmp_path / "Model.py"
    source.write_text(
        "class Net:\n    def __init__(self, in_channels, /, *shape, dim=3, **options):\n        pass\n",
        encoding="utf-8",
    )

    summary = server_support.summarize_local_python_object(source, "Net")

    assert summary["signature"] == "Net(in_channels, /, *shape, dim=3, **options)"
    assert summary["defaults"] == {"dim": 3}


def test_a_log_tail_keeps_a_character_that_two_read_blocks_share(tmp_path: Path) -> None:
    bar = "\u2588" * 4000
    (tmp_path / "job.log").write_text(bar, encoding="utf-8")

    assert read_text_tail(tmp_path / "job.log", max_lines=1) == bar


def test_a_log_tail_returns_whole_lines(tmp_path: Path) -> None:
    (tmp_path / "job.log").write_text("first\n" + "x" * 10000 + "\n", encoding="utf-8")

    assert read_text_tail(tmp_path / "job.log", max_lines=1) == "x" * 10000


def test_summarize_signature_resolves_config_reference_form() -> None:
    # The YAML classpath 'segmentation.UNet.UNet' is not importable as-is; the resolver retries via the
    # builtin mapping instead of failing with "No module named 'segmentation'".
    resolved = server_support.summarize_classpath_signature("segmentation.UNet.UNet")
    assert resolved["ok"] is True
    assert resolved["resolved_classpath"] == "konfai.models.python.segmentation.UNet:UNet"
    assert resolved["parameters"]
    # A genuinely-unknown model still fails with the original limitation.
    bad = server_support.summarize_classpath_signature("segmentation.UNet.NoSuchModel")
    assert bad["ok"] is False


def test_round_floats_trims_precision_and_is_opt_outable(monkeypatch) -> None:
    payload = {"mae": 7717.17822265625, "n": [0.00046867796724351746], "count": 3, "flag": True, "name": "x"}
    rounded = server_support.round_floats(payload)
    assert rounded["mae"] == 7717.18
    assert rounded["n"][0] == 0.000468678
    assert rounded["count"] == 3 and rounded["flag"] is True and rounded["name"] == "x"

    monkeypatch.setattr(server_support, "ROUND_SIGNIFICANT_FIGURES", None)
    assert server_support.round_floats({"mae": 7717.17822265625})["mae"] == 7717.17822265625


def test_inspect_signature_summarizes_a_catalog_yaml_model() -> None:
    # The agent flow: list_components surfaces 'default|<Name>.yml' -> inspect_object_signature must
    # explain it (hyperparameters, loss-attachable named outputs, how to adapt) without importing it
    # as a Python module and without instantiating the model.
    sig = server_support.summarize_classpath_signature("default|VGG16.yml")
    assert sig["ok"] is True
    assert sig["source"] == "yaml_catalog"
    assert [p["name"] for p in sig["parameters"]] == ["dim", "in_channels", "widths"]
    assert sig["terminal_leaves"] == [f"Block_{i}:Out" for i in range(5)]
    assert "outputs_criterions" in sig["how_to_adapt"]
    assert "write_session_file" in sig["how_to_adapt"]  # the structural-edit path is advertised
    assert sig["yaml_content"].startswith("#")

    # Deep-supervision heads resolve to their producing leaf (the outputs_criterions key).
    unet = server_support.summarize_classpath_signature("default|UNet.yml")
    assert "UNetBlock_0:Head:Argmax" in unet["terminal_leaves"]

    with pytest.raises(ValueError, match="Available catalog models"):
        server_support.summarize_classpath_signature("default|DoesNotExist.yml")


def test_the_outputs_of_a_yaml_model_go_through_the_networks_it_declares(tmp_path: Path) -> None:
    path = tmp_path / "Gan.yml"
    path.write_text(
        """
networks:
  Discriminator:
    modules: [{name: Conv, type: Conv}, {name: Head, modules: [{name: Conv, type: Conv}]}]
modules:
  - {name: Discriminator_B, network: Discriminator, in_branch: [1], out_branch: [-1]}
""",
        encoding="utf-8",
    )
    assert server_support.summarize_yaml_model_signature("Gan.yml", path)["terminal_leaves"] == [
        "Discriminator_B:Head:Conv"
    ]


@pytest.mark.usefixtures("workspace_root")
def test_read_back_tools_and_workspace_jail(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            await client.call_tool(
                "write_session_file",
                {"relative_path": "Loss.py", "content": "class MyLoss:\n    pass"},
            )

            read_back = await client.call_tool("read_file", {"path": "Loss.py"})
            data = read_back.structured_content
            assert "class MyLoss" in data["content"]
            assert data["relative_path"] == "Loss.py"
            assert data["truncated"] is False

            paged = await client.call_tool("read_file", {"path": "Loss.py", "max_chars": 5, "offset": 6})
            paged_data = paged.structured_content
            assert paged_data["content"] == "MyLos"
            assert paged_data["truncated"] is True

            absolute_inside = await client.call_tool("read_file", {"path": data["path"]})
            assert "class MyLoss" in absolute_inside.structured_content["content"]

            with pytest.raises(Exception, match="escapes the session workspace"):
                await client.call_tool("read_file", {"path": "../outside.txt"})

            template = await client.call_tool("read_file", {"path": "Config.yml", "template": "Segmentation"})
            assert "Trainer" in template.structured_content["content"]

            with pytest.raises(Exception, match="Invalid template"):
                await client.call_tool("read_file", {"path": "README.md", "template": "../konfai-mcp"})

            with pytest.raises(Exception, match="Invalid template filename"):
                await client.call_tool("read_file", {"path": "../Config.yml", "template": "Segmentation"})

    asyncio.run(scenario())
