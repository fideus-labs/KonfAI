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

"""Tests for individual building blocks in ``konfai.network.blocks``."""

import pytest
import torch
from konfai.network.blocks import (
    BlockConfig,
    ClipNormalize,
    LatentDistribution,
    MultiHeadSelfAttention,
    ResBlock,
    ResNetBasicBlock,
    Select,
    Unsqueeze,
)
from konfai.utils.model_builder import list_registered_modules


def test_vae_latent_uses_gaussian_noise():
    """LatentDistributionZ must sample N(0,1), not U[0,1]."""
    layer = LatentDistribution.LatentDistributionZ()
    mu = torch.zeros(200_000)
    log_std = torch.zeros(200_000)
    z = layer(mu, log_std)  # == epsilon
    assert abs(float(z.mean())) < 0.05, "mean should be ~0"
    assert abs(float(z.std()) - 1.0) < 0.05, "std should be ~1 (Gaussian), not ~0.29 (uniform)"


def test_a_strided_residual_block_of_equal_channels_strides_its_skip_too():
    block = ResBlock(8, 8, [BlockConfig(stride=2), BlockConfig()], dim=3)
    assert block(torch.randn(1, 8, 8, 8, 8)).shape == (1, 8, 4, 4, 4)


def test_unsqueeze_forward_accepts_tensor():
    """Unsqueeze.forward(tensor) must work on a single tensor."""
    assert Unsqueeze(dim=1)(torch.randn(3, 4)).shape == (3, 1, 4)


def test_select_squeezes_size_one_dims_by_size():
    """Select must squeeze dimensions whose size is 1, not the dim at index 1."""
    out = Select([slice(0, 1), slice(None), slice(None)])(torch.randn(1, 5, 6))
    assert out.shape == (5, 6)
    # a tensor with no size-1 dims is unchanged
    out2 = Select([slice(None), slice(None)])(torch.randn(4, 5))
    assert out2.shape == (4, 5)


def test_clip_normalize_is_the_identity_until_a_checkpoint_states_it() -> None:
    # A checkpoint fills the four scalars and a model is built before one is loaded. Left as
    # uninitialised memory they can hold clip_min above clip_max, so the clamp flattens every input
    # onto one value and the node returns zeros for anything: silently, with no NaN to notice.
    from konfai.network.blocks import ClipNormalize

    volume = torch.tensor([[-1000.0, 0.0, 1000.0]])
    assert torch.equal(ClipNormalize()(volume), volume)


def test_clip_normalize_takes_what_a_checkpoint_states() -> None:
    from konfai.network.blocks import ClipNormalize

    node = ClipNormalize()
    node.load_state_dict(
        {
            "clip_min": torch.tensor([-200.0]),
            "clip_max": torch.tensor([200.0]),
            "mean": torch.tensor([0.0]),
            "std": torch.tensor([100.0]),
        }
    )
    got = node(torch.tensor([[-1000.0, 0.0, 1000.0]]))
    assert torch.equal(got, torch.tensor([[-2.0, 0.0, 2.0]]))


def test_multi_head_self_attention_rejects_zero_heads() -> None:
    # num_heads=0 must not reach the modulo before the divisibility check: a bare
    # ZeroDivisionError says nothing about the config that caused it.
    with pytest.raises(ValueError, match="num_heads"):
        MultiHeadSelfAttention(64, 0)


def test_resnet_basic_block_rejects_a_downsample_it_cannot_honour() -> None:
    # Disabling the projection while the block changes channel count leaves the residual Add two
    # tensors of different shapes: a graph built to crash, caught here at construction instead.
    with pytest.raises(ValueError, match="downsample=False"):
        ResNetBasicBlock(8, 16, dim=2, downsample=False)


# --------------------------------------------------------------------------- #
# The ClipNormalize registry block: checkpoint-restored clip + standardize.
# --------------------------------------------------------------------------- #
def test_clip_normalize_is_registered_and_parameter_free() -> None:
    assert "ClipNormalize" in list_registered_modules()
    block = ClipNormalize()
    assert list(block.parameters()) == []  # buffers only, nothing learnable


def test_clip_normalize_restores_constants_from_the_checkpoint() -> None:
    # A per-checkpoint CT window: clip to [-1024, 276], then (x - mean) / std.
    block = ClipNormalize()
    block.load_state_dict(
        {
            "clip_min": torch.tensor([-1024.0]),
            "clip_max": torch.tensor([276.0]),
            "mean": torch.tensor([-370.0]),
            "std": torch.tensor([436.6]),
        }
    )
    x = torch.tensor([[-2000.0, -370.0, 276.0, 1000.0]])
    out = block(x)
    expected = (torch.clamp(x, -1024.0, 276.0) - (-370.0)) / 436.6
    assert torch.allclose(out, expected, atol=1e-4)
    # The clamp is active: the +1000 input is pulled down to the clip_max before standardizing.
    assert out[0, 3].item() == expected[0, 3].item()
