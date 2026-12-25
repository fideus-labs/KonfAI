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

"""Python package for the IMPACT-Reg KonfAI app wrapper."""

import os

#: How a case registers (``--out-of-core``): auto, whole where it fits the device and sampled where it does not (a
#: preset of another engine than elastix, ConvexAdam and FireANTs: tiled where it declares a tile pass, else whole on
#: a resampled pair); whole, in one piece on its native grid; tiled, a global pass on the pair resampled to fit, then
#: the deformable stage on native tiles; sampled, at native resolution, by boxes.
ROUTES = ("auto", "whole", "tiled", "sampled")

#: Where the presets are resolved from: ``KONFAI_IMPACTREG_REPO`` when set (a local directory of preset folders,
#: for development and offline use, or a Hugging Face ``<repo>[@<revision>]``), else ``VBoussot/ImpactReg``, read as
#: konfai-apps reads any app: at the tag of its own release. Here rather than in ``impact_reg``: reading it imports no torch.
PRESETS_REPO = os.environ.get("KONFAI_IMPACTREG_REPO", "VBoussot/ImpactReg")
