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
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from konfai_mcp.capabilities import describe_config_schema, describe_konfai_capabilities  # noqa: E402
from konfai_mcp.catalog import COMPONENT_KINDS  # noqa: E402


def test_describe_konfai_capabilities_is_a_router_not_a_workflow() -> None:
    payload = describe_konfai_capabilities()
    assert payload["components"]["discover"] == "list_components(kind)"
    assert "monai.losses:DiceLoss" in payload["extension_model"]["external_libraries"]
    # Surfaces the safe vs human-confirmation boundary.
    assert payload["safe_actions"]
    assert payload["risky_actions_prefer_human_confirmation"]


def test_the_overview_names_every_kind_list_components_accepts() -> None:
    assert describe_konfai_capabilities()["components"]["kinds"] == COMPONENT_KINDS


def test_describe_config_schema_returns_the_block_a_config_is_validated_against() -> None:
    root = describe_config_schema("train")
    assert root["yaml_path"] == ["Trainer"]
    keys = root["schema"]["properties"]
    assert {"Model", "Dataset", "EarlyStopping", "train_name"} <= set(keys)
    assert keys["train_name"]["default"] == "TRAIN_01" and keys["epochs"]["default"] == 100


def test_describe_config_schema_reads_a_nested_block_by_its_yaml_keys() -> None:
    patch = describe_config_schema("train", path="Dataset.Patch")
    assert patch["yaml_path"] == ["Trainer", "Dataset", "Patch"]
    assert "patch_size" in patch["schema"]["properties"]

    # A name the config chooses (here a source group) is a key like the others.
    group = describe_config_schema("train", path="Dataset.groups_src.CT")
    assert "groups_dest" in group["schema"]["properties"]

    with pytest.raises(ValueError, match="No key 'Nope' under Trainer.Dataset"):
        describe_config_schema("train", path="Dataset.Nope")


def test_describe_config_schema_covers_all_workflows_and_rejects_unknown() -> None:
    assert describe_config_schema("prediction")["yaml_path"] == ["Predictor"]
    assert describe_config_schema("evaluation")["yaml_path"] == ["Evaluator"]
    assert describe_config_schema("transform")["yaml_path"] == ["Transformer"]
    with pytest.raises(ValueError, match="Unknown workflow"):
        describe_config_schema("inference")


@pytest.mark.usefixtures("workspace_root")
def test_the_schema_tool_reads_a_block_by_its_yaml_path(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            root = await client.call_tool("describe_config_schema", {"workflow": "train"})
            assert {"Model", "train_name"} <= set(root.structured_content["schema"]["properties"])

            drilled = await client.call_tool("describe_config_schema", {"workflow": "train", "path": "Model"})
            assert drilled.structured_content["yaml_path"] == ["Trainer", "Model"]
            assert "classpath" in drilled.structured_content["schema"]["properties"]

            with pytest.raises(Exception, match="No key 'Nope' under Trainer"):
                await client.call_tool("describe_config_schema", {"workflow": "train", "path": "Nope"})

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_describe_model_outputs_enumerates_module_paths(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    pytest.importorskip("SimpleITK")
    from mcp_test_helpers import create_segmentation_dataset
    from ruamel.yaml import YAML

    yaml = YAML()
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            created = await client.call_tool(
                "initialize_session",
                {"from_example": "Segmentation", "overwrite": True, "workflows": ["train"]},
            )
            session_dir = Path(created.structured_content["path"])
            create_segmentation_dataset(session_dir / "Dataset")
            config = yaml.load((session_dir / "Config.yml").read_text(encoding="utf-8"))
            config["Trainer"]["Dataset"]["Patch"]["patch_size"] = [1, 32, 32]
            config["Trainer"]["Model"]["UNet"]["parameters"]["channels"] = [1, 4, 8, 16, 32]
            stream = io.StringIO()
            yaml.dump(config, stream)
            await client.call_tool(
                "write_workflow_config", {"workflow": "train", "content": stream.getvalue(), "overwrite": True}
            )

            outputs = await client.call_tool("describe_model_outputs", {"workflow": "train"})
            payload = outputs.structured_content
            assert payload["ok"] is True
            networks = payload["networks"]
            assert networks, "at least one Network must be discovered"
            paths = [entry["path"] for entries in networks.values() for entry in entries]
            assert paths and any("." in path for path in paths)
            assert any(entry["terminal"] for entries in networks.values() for entry in entries)

    asyncio.run(scenario())
