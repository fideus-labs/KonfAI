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

"""An app that runs an external tool: what reaches the tool's engine, and what comes back."""

import sys

import pytest
import torch

sitk = pytest.importorskip("SimpleITK")

from konfai.network import external  # noqa: E402
from konfai.network.external import ExternalNet, ExternalTool  # noqa: E402
from konfai.utils.budget import host_memory_limit  # noqa: E402
from konfai.utils.dataset import Attribute  # noqa: E402
from konfai.utils.errors import KonfAIError  # noqa: E402
from oracle_support import geometry  # noqa: E402


def _geometry() -> Attribute:
    return geometry((3.0, -1.0, 7.0), (0.5, 0.5, 2.0))


def test_the_engine_gets_each_branch_as_an_image_with_its_geometry_and_a_mask_of_ones_as_none() -> None:
    seen = []

    def engine(image, mask, other_mask, device):
        seen.append((image, mask, other_mask, device))
        return sitk.GetArrayFromImage(image)[None] * 2

    volume = torch.rand(2, 1, 4, 5, 6)
    partial = (volume > 0.5).float()
    out = ExternalTool(engine, masks=(1, 2))(
        volume, torch.ones_like(volume), partial, attributes=[[_geometry()] * 2] * 3
    )

    image, mask, other_mask, device = seen[0]
    assert len(seen) == 2 and device == -1 and mask is None and other_mask is not None
    assert image.GetSpacing() == (0.5, 0.5, 2.0) and image.GetOrigin() == (3.0, -1.0, 7.0)
    assert torch.allclose(out, volume * 2)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the data limit binds on Linux")
def test_a_program_the_engine_starts_is_not_held_to_the_rank_s_budget() -> None:
    """A rank on the host holds itself to its budget by its data limit, which a program it starts inherits: the
    authors' tool gets what the machine has free, and the rank its own limit back."""
    import resource
    import subprocess  # nosec B404

    child = [sys.executable, "-c", "import resource; print(resource.getrlimit(resource.RLIMIT_DATA)[0])"]
    seen = []

    def engine(image, device):
        seen.append(int(subprocess.run(child, capture_output=True, text=True, check=True).stdout))  # nosec B603
        return sitk.GetArrayFromImage(image)[None]

    with host_memory_limit(256 << 20):
        held = resource.getrlimit(resource.RLIMIT_DATA)
        ExternalTool(engine)(torch.rand(1, 1, 4, 5, 6), attributes=[[_geometry()]])
        assert resource.getrlimit(resource.RLIMIT_DATA) == held
    assert seen[0] == resource.RLIM_INFINITY or seen[0] > held[0]


def test_the_app_s_one_output_carries_the_task_s_name() -> None:
    net = ExternalNet(lambda image, mask, device: None, 2, (1,), "Segmentation", 3)
    assert isinstance(net["Segmentation"], ExternalTool) and net.full_precision_outputs


def test_without_simpleitk_the_tool_fails_at_its_making_with_the_install_hint(monkeypatch) -> None:
    monkeypatch.setattr(external, "sitk", None)
    with pytest.raises(KonfAIError, match=r"konfai\[itk\]"):
        ExternalTool(lambda image, device: image)
