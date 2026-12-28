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

import torch
from konfai.network import blocks, network
from konfai.utils.errors import ConfigError


class UnetCPP1Layers(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        config = blocks.BlockConfig(activation="LeakyReLU;0.01", norm_mode="INSTANCE_AFFINE")
        self.DownConvBlock_0 = blocks.ConvBlock(1, 32, [config] * 2, dim=3)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.DownConvBlock_0(tensor)


class Adaptation(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.Encoder_1 = UnetCPP1Layers()
        self.ToFeatures = blocks.ToFeatures(3)
        self.FCT_1 = torch.nn.Linear(32, 32, bias=True)
        # Static configuration: freeze the encoder, train the projection head.
        # Set once here rather than on every forward (a per-call side effect).
        self.Encoder_1.requires_grad_(False)
        self.FCT_1.requires_grad_(True)

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        # One pass over the images stacked on the batch axis: every layer acts per sample.
        return self.FCT_1(self.ToFeatures(self.Encoder_1(torch.cat(tensors, dim=0))))


class Part(torch.nn.Module):
    """The ``index``-th of ``parts`` equal slices of a batch."""

    def __init__(self, index: int, parts: int) -> None:
        super().__init__()
        self.index = index
        self.parts = parts

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.chunk(self.parts, dim=0)[self.index]


class Triplet(network.ModuleArgsDict):
    """The three images of a triplet embedded by one ``Adaptation``, each embedding a named output
    (``Model:Anchor``, ``Model:Positive``, ``Model:Negative``) a criterion can address."""

    def __init__(self) -> None:
        super().__init__()
        self.add_module("Embedding", Adaptation(), in_branch=[0, 1, 2], out_branch=["Embedding"])
        for index, name in enumerate(("Anchor", "Positive", "Negative")):
            self.add_module(name, Part(index, 3), in_branch=["Embedding"], out_branch=[name])


class Representation(network.Network):
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {
            "default|ReduceLROnPlateau": network.LRSchedulersLoader(0)
        },
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"default": network.TargetCriterionsLoader()},
        dim: int = 3,
    ):
        if dim != 3:
            # Adaptation is Conv3d/InstanceNorm3d-hardcoded: another dim constructs fine but
            # crashes at forward, so reject it up front.
            raise ConfigError(f"Representation supports dim=3 only, got dim={dim}.")
        super().__init__(
            in_channels=1,
            optimizer=optimizer,
            schedulers=schedulers,
            outputs_criterions=outputs_criterions,
            dim=dim,
            init_type="kaiming",
        )
        self.add_module("Model", Triplet(), in_branch=[0, 1, 2])
