# Copyright (c) 2025-2026 Valentin Boussot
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

import torch
from konfai.data.transform import LocalityKind, Transform
from konfai.utils.dataset import Attribute


class UnNormalize(Transform):
    # Per voxel: a prediction's patches or slabs go through it without the whole volume.
    locality = LocalityKind.POINTWISE

    def __init__(self) -> None:
        super().__init__()
        # The CT Clip bounds of Config.yml, which its Normalize mapped to [-1, 1]: keep them equal.
        self.v_min = -1024
        self.v_max = 3071

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return (tensor + 1) / 2 * (self.v_max - self.v_min) + self.v_min
