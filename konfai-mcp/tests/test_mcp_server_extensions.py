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
import importlib
import importlib.metadata as _metadata
import inspect
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from konfai_mcp import extensions  # noqa: E402
from konfai_mcp.extensions import (  # noqa: E402
    EXTENSION_POINTS,
    _select_distribution,
    check_external_dependency,
    describe_extension_points,
)
from konfai_mcp.server_support import summarize_classpath_signature  # noqa: E402


def test_describe_extension_points_lists_all_kinds() -> None:
    payload = describe_extension_points()
    assert set(payload["kinds"]) == set(EXTENSION_POINTS)
    assert "external_library" in payload["yaml_reference_syntax"]
    # The external classpath syntax (the thing the rest of the surface hides) must be surfaced.
    assert ":" in payload["yaml_reference_syntax"]["external_library"]


def test_describe_extension_points_single_kind() -> None:
    loss = describe_extension_points("loss")["extension_point"]
    assert loss["base_class"] == "konfai.metric.measure:Criterion"
    # The MinimalModel gotcha must be surfaced for models.
    assert "MinimalModel" in describe_extension_points("model")["extension_point"]["gotcha"]


@pytest.mark.parametrize("kind", ["transform", "augmentation"])
def test_an_extension_point_gives_the_signatures_to_write(kind: str) -> None:
    point = describe_extension_points(kind)["extension_point"]
    module, _, name = point["base_class"].partition(":")
    base = getattr(importlib.import_module(module), name)
    for method in base.__abstractmethods__:
        signature = f"{method}({', '.join(inspect.signature(getattr(base, method)).parameters)})"
        assert any(line.startswith(signature) for line in point["required_methods"]), signature


def test_pretrained_weights_are_described_by_the_config_block_that_loads_them() -> None:
    location = describe_extension_points("pretrained")["extension_point"]["config_location"]
    assert "Trainer.Model.pretrained_from" in location


def test_describe_extension_points_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError, match="Unknown extension kind"):
        describe_extension_points("widget")


def test_check_external_dependency_reports_installed_and_missing() -> None:
    torch_dep = check_external_dependency("torch")
    assert torch_dep["installed"] is True
    assert torch_dep["version"]
    assert torch_dep["is_konfai_dependency"] is True
    assert torch_dep["install_hint"] is None

    # A package that will never exist: the missing-report shape must not depend on what the
    # local dev env happens to carry (monai, for instance, is installed locally as a test oracle).
    missing = check_external_dependency("nonexistent_konfai_test_pkg.losses:DiceLoss")
    assert missing["installed"] is False
    assert missing["inspect_classpath"] == "nonexistent_konfai_test_pkg.losses:DiceLoss"
    assert missing["is_konfai_dependency"] is False


def test_a_name_of_the_session_or_of_konfai_is_no_package_to_install(tmp_path: Path) -> None:
    """``pip install Loss`` would fetch whatever package a stranger published under the user's file name."""
    (tmp_path / "Loss.py").write_text("raise RuntimeError('never imported here')\n", encoding="utf-8")

    for classpath in ("Loss:MyDice", "Dice", "Standardize", "segmentation.UNet.UNet", "default|UNet.yml", "ConvBlock"):
        own = check_external_dependency(classpath, tmp_path)
        assert own["installed"] is True and own["install_hint"] is None, classpath
        assert "nothing to install" in own["caution"], classpath
    assert check_external_dependency("Dice", tmp_path)["inspect_classpath"] == "konfai.metric.measure:Dice"


def test_an_install_hint_names_only_a_package_konfai_itself_requires(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extensions._util, "find_spec", lambda name: None)
    requirements = ["monai<1.6; extra == 'monai'", "segmentation-models-pytorch; extra == 'smp'"]
    monkeypatch.setattr(extensions._metadata, "requires", lambda name: requirements)

    assert check_external_dependency("monai.losses:DiceLoss")["install_hint"] == 'pip install "monai<1.6"'
    smp = check_external_dependency("segmentation_models_pytorch:Unet")
    assert smp["install_hint"] == 'pip install "segmentation-models-pytorch"'
    for module in ("skimage", "cv2", "sklearn.metrics:f1_score", "Loss:MyDice"):
        hint = check_external_dependency(module)["install_hint"]
        assert "pip install" not in hint and "documentation" in hint, module


def test_select_distribution_prefers_name_match_and_handles_single() -> None:
    assert _select_distribution("Foo_Bar", ["baz", "foo-bar"]) == "foo-bar"
    assert _select_distribution("solo", ["only-dist"]) == "only-dist"
    assert _select_distribution("missing", []) == "missing"


def test_check_external_dependency_resolves_namespace_by_owning_wheel() -> None:
    candidates = _metadata.packages_distributions().get("itk", [])
    if len(candidates) <= 1 or "itk-core" not in candidates:
        pytest.skip("environment does not split the 'itk' namespace across multiple wheels")
    payload = check_external_dependency("itk")
    # The base 'itk' import is shipped by itk-core, NOT by whichever sibling wheel sorts first.
    assert payload["distribution"] == "itk-core"


def test_inspect_distinguishes_konfai_component_from_foreign_class() -> None:
    dice = summarize_classpath_signature("konfai.metric.measure:Dice", workspace_dir=MODULE_ROOT)
    assert dice["ok"] is True
    assert dice["konfai_base"] == "criterion"
    assert "konfai.metric.measure.Criterion" in dice["bases"]
    assert dice["forward"] and dice["forward"].startswith("forward(")

    median = summarize_classpath_signature("konfai.data.reduction:Median", workspace_dir=MODULE_ROOT)
    assert median["konfai_base"] == "reduction"

    l1 = summarize_classpath_signature("torch:nn:L1Loss", workspace_dir=MODULE_ROOT)
    assert l1["ok"] is True
    assert l1["konfai_base"] is None
    assert l1["forward"] and "input" in l1["forward"]
    assert l1["integration_hint"]


def test_a_bare_name_no_kind_lists_points_at_the_tool_that_lists_them() -> None:
    assert summarize_classpath_signature("Resample", workspace_dir=MODULE_ROOT)["ok"] is True
    with pytest.raises(ValueError, match="list_components"):
        summarize_classpath_signature("ResampleToResolution", workspace_dir=MODULE_ROOT)


@pytest.mark.usefixtures("workspace_root")
def test_component_smoke_tests(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    mcp_server = load_mcp_server()

    good = (
        "from konfai.data.transform import Transform\n"
        "\n"
        "\n"
        "class Doubler(Transform):\n"
        "    def __init__(self) -> None:\n"
        "        super().__init__()\n"
        "\n"
        "    def transform_shape(self, group_src, name, shape, cache_attribute):\n"
        "        return list(shape)\n"
        "\n"
        "    def __call__(self, name, tensor, cache_attribute):\n"
        "        return tensor * 2\n"
    )
    bad = good.replace("class Doubler", "class Liar").replace("return list(shape)", "return [s + 1 for s in shape]")

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            await client.call_tool("write_session_file", {"relative_path": "MyTransform.py", "content": good})
            await client.call_tool("write_session_file", {"relative_path": "BadTransform.py", "content": bad})

            ok = await client.call_tool("check_component", {"classpath": "MyTransform:Doubler", "kind": "transform"})
            ok_data = ok.structured_content
            assert ok_data["ok"] is True
            assert ok_data["predicted_shape"] == ok_data["actual_shape"]

            broken = await client.call_tool("check_component", {"classpath": "BadTransform:Liar", "kind": "transform"})
            broken_data = broken.structured_content
            assert broken_data["ok"] is False
            assert broken_data["predicted_shape"] != broken_data["actual_shape"]
            assert "write_session_file" in broken_data["next_actions"]

            loss = await client.call_tool("check_component", {"classpath": "torch.nn:MSELoss", "kind": "criterion"})
            loss_data = loss.structured_content
            assert loss_data["ok"] is True
            assert loss_data["behaves_as"] == "loss"
            assert loss_data["backward_ok"] is True

    asyncio.run(scenario())
