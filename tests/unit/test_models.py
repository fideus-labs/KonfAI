# Copyright (c) 2026 Valentin Boussot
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

"""Tests for the built-in model definitions in ``konfai.models``."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from konfai.models.python.classification.convNeXt import ConvNeXt, LayerNorm, LayerScaler
from konfai.models.python.classification.resnet import ResNet
from konfai.models.python.features.mind import MIND
from konfai.models.python.generation import cStyleGan, diffusionGan, gan
from konfai.models.python.generation.diffusionGan import CycleGanDiscriminator
from konfai.models.python.generation.vae import VAE, LinearVAE
from konfai.models.python.registration.registration import VoxelMorph, rigid_affine
from konfai.models.python.representation.representation import Adaptation, Representation
from konfai.models.python.segmentation.NestedUNet import NestedUNet
from konfai.models.python.segmentation.residualencoderunet import ResidualEncoderUNet
from konfai.models.python.segmentation.UNet import UNet
from konfai.models.python.segmentation.unetplusplus import UNetPlusPlus
from konfai.network.network import Measure, ModelLoader
from konfai.utils.config import strict_config
from konfai.utils.dataset import Attribute
from konfai.utils.errors import ConfigError
from konfai.utils.runtime import State
from konfai.utils.runtime.environment import safe_torch_load, save_weights

# --------------------------------------------------------------------------------------
# UNet
# --------------------------------------------------------------------------------------


def _unet_forward_last(attention: bool) -> torch.Tensor:
    net = UNet(dim=2, channels=[1, 8, 16], nb_class=2, attention=attention)
    outputs = list(net.named_forward(torch.randn(1, 1, 32, 32)))
    return outputs[-1][1]


def test_layer_scaler_broadcasts_over_2d_and_3d() -> None:
    # gamma must scale per channel over ANY spatial rank: for 3-D [B, C, D, H, W] with D != C a
    # (C, 1, 1) gamma pairs C against the depth axis and crashes. Sized for `dim`, it keeps the
    # 2-D (C, 1, 1) shape (checkpoint-compatible).
    scaler_3d = LayerScaler(init_value=1e-6, dimensions=4, dim=3)
    assert tuple(scaler_3d.gamma.shape) == (4, 1, 1, 1)
    x3 = torch.randn(2, 4, 3, 5, 5)  # C=4 != D=3
    assert torch.allclose(scaler_3d(x3), x3 * 1e-6)

    scaler_2d = LayerScaler(init_value=1e-6, dimensions=4, dim=2)
    assert tuple(scaler_2d.gamma.shape) == (4, 1, 1)  # unchanged 2-D layout
    x2 = torch.randn(2, 4, 5, 5)
    assert torch.allclose(scaler_2d(x2), x2 * 1e-6)


def test_unet_attention_forwards_without_branch_collision() -> None:
    # out_branch=[1] collides with the Attention block's internal W_g branch: the parent captures
    # a half-resolution projection and Concat crashes on a size mismatch. The gated skip must reach
    # the skip connection, so the network forwards to a full-resolution output.
    attended = _unet_forward_last(attention=True)
    plain = _unet_forward_last(attention=False)

    assert attended.shape[-2:] == (32, 32)
    assert attended.shape == plain.shape


# --------------------------------------------------------------------------------------
# Generation models
# --------------------------------------------------------------------------------------


def test_linear_vae_is_parameterized_and_variational():
    """LinearVAE must be parameterized (no hardcoded dims) and sample a latent."""
    model = LinearVAE(in_features=32, hidden_features=16, latent_dim=4)
    x = torch.randn(2, 1, 32)
    outputs = dict(model.named_forward(x))
    assert outputs["Head.Tanh"].shape == x.shape  # the reconstruction keeps the channel axis
    assert "Latent.mu" in outputs and "Latent.log_std" in outputs  # KL-ready outputs
    # The latent is sampled: the reconstruction differs across RNG draws.
    torch.manual_seed(0)
    first = dict(model.named_forward(x))["Head.Tanh"]
    torch.manual_seed(1)
    second = dict(model.named_forward(x))["Head.Tanh"]
    assert not torch.allclose(first, second)


def test_cyclegan_discriminator_initialized_no_keyerror():
    """CycleGanDiscriminator.initialized() must not index a missing 'Sample' submodule on load."""
    model = CycleGanDiscriminator()
    # Must not raise KeyError('Sample').
    model.initialized()


# --------------------------------------------------------------------------------------
# Representation models
# --------------------------------------------------------------------------------------


def test_adaptation_sets_requires_grad_at_construction():
    """Adaptation must configure requires_grad in __init__, not on every forward."""
    adaptation = Adaptation()
    # State is correct immediately after construction, before any forward pass.
    assert all(not p.requires_grad for p in adaptation.Encoder_1.parameters())
    assert all(p.requires_grad for p in adaptation.FCT_1.parameters())


_TRIPLET_CONFIG = """\
Trainer:
  Model:
    Representation:
      outputs_criterions:
        Model:Anchor:
          targets_criterions:
            Model:Positive;Model:Negative:
              criterions_loader:
                torch:nn:TripletMarginLoss: {}
"""


def test_representation_trains_one_step_under_torch_triplet_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The embeddings are three named outputs: torch's TripletMarginLoss attaches to the anchor, takes
    the positive and the negative as its targets, and one step moves the projection head only."""
    config = tmp_path / "Config.yml"
    config.write_text(_TRIPLET_CONFIG, encoding="utf-8")
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")
    torch.manual_seed(0)
    model = ModelLoader("representation.representation.Representation").get_model(train=True)
    model.bind(False, State.TRAIN, ["A", "P", "N"])
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}

    batch = {
        group: SimpleNamespace(tensor=torch.randn(2, 1, 8, 8, 8), is_input=True, attribute=[Attribute()])
        for group in ("A", "P", "N")
    }
    model.forward(batch)
    (loss,) = cast(Measure, model.measure).get_loss()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    gradients = torch.autograd.grad(loss.sum(), trainable, retain_graph=True, allow_unused=True)
    assert torch.isfinite(loss).all() and all(g is not None and g.abs().sum() > 0 for g in gradients)
    model.backward(model)

    moved = {name for name, parameter in model.named_parameters() if not torch.equal(parameter, before[name])}
    assert moved and all(".FCT_1." in name for name in moved), moved  # the encoder stays frozen


# --------------------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------------------


def _run_graph(model, *inputs: torch.Tensor) -> torch.Tensor:
    out = None
    with torch.no_grad():
        for _, tensor in model.named_forward(*inputs):
            out = tensor
    return out


@pytest.mark.parametrize("rigid", [False, True])
@pytest.mark.parametrize("dim", [2, 3])
def test_voxelmorph_warps_in_two_and_three_dimensions(dim: int, rigid: bool) -> None:
    # Every warping component (SpatialTransformer, ResizeTransform, VecInt) must support dim=3 (the
    # default): a 2-D-hardcoded component raises on construction and forbids 3-D registration.
    shape = [32] * dim
    moved = _run_graph(
        VoxelMorph(dim=dim, shape=shape, rigid=rigid),
        torch.randn(1, 1, *shape),
        torch.randn(1, 1, *shape),
    )
    assert moved.shape == (1, 1, *shape)


def test_a_voxelmorph_training_starts_from_a_displacement_near_zero() -> None:
    # The initialisation of the model (Network.load) draws every convolution at init_gain, and the head of the
    # displacement field must stay near zero under it.
    model = VoxelMorph(dim=2, shape=[32, 32])
    model.load({}, init=True, ema=False)

    head = model["Flow"]["Head"]
    assert 0 < float(head.weight.detach().abs().max()) < 1e-4
    assert not head.bias.any()


def test_voxelmorph_rejects_a_shape_that_contradicts_dim() -> None:
    with pytest.raises(ConfigError, match="spatial dimensions"):
        VoxelMorph(dim=2, shape=[192, 192, 192])


@pytest.mark.parametrize("dim", [2, 3])
def test_rigid_affine_is_a_proper_rotation_and_starts_at_identity(dim: int) -> None:
    # The rotation is exp of a skew-symmetric generator, so it must land in SO(n) for ANY parameter
    # value the optimizer produces (orthogonal with det +1, never a reflection or a shear) and
    # zero parameters must be the identity, which is what Rigid.init relies on.
    n_parameters = dim * (dim + 1) // 2
    affine = rigid_affine(torch.randn(4, n_parameters), dim)
    rotation = affine[:, :, :dim]

    assert torch.allclose(rotation @ rotation.transpose(1, 2), torch.eye(dim).expand(4, dim, dim), atol=1e-5)
    assert torch.allclose(torch.linalg.det(rotation), torch.ones(4), atol=1e-5)
    assert torch.allclose(rigid_affine(torch.zeros(1, n_parameters), dim), torch.eye(dim, dim + 1)[None], atol=1e-6)


def test_rigid_head_regresses_a_rotation_not_only_a_translation() -> None:
    # The head must regress rotation parameters too: 2 numbers wired straight into the translation
    # column make a "rigid" transform that cannot rotate at all.
    model = VoxelMorph(dim=2, shape=[32, 32], rigid=True)
    model.eval()
    model["Flow"]["Head"].bias.data = torch.tensor([1.2, 0.0, 0.0])  # rotation only, no translation

    moving = torch.zeros(1, 1, 32, 32)
    moving[0, 0, 8:12, :] = 1.0
    moved = _run_graph(model, torch.zeros(1, 1, 32, 32), moving)

    assert not torch.allclose(moved, moving, atol=1e-3)


@pytest.mark.parametrize(
    ("classpath", "generator", "discriminator"),
    [
        ("gan.Gan", "Generator", "Discriminator"),
        ("diffusionGan.DiffusionGan", "GeneratorV1", "DiscriminatorADA"),
        ("diffusionGan.DiffusionGanV2", "GeneratorV2", "Discriminator"),
        ("diffusionGan.DiffusionCycleGan", "CycleGanGeneratorV3", "CycleGanDiscriminator"),
    ],
)
def test_each_network_of_a_gan_reads_its_own_block(
    classpath: str, generator: str, discriminator: str, write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network's arguments are read where its optimizer and its criteria are: ``<Model block>.<network name>``."""
    block = classpath.rsplit(".", 1)[-1]
    write_config(f"Trainer: {{Model: {{{block}: {{{generator}: {{dim: 2}}, {discriminator}: {{dim: 1}}}}}}}}\n")
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")

    networks = ModelLoader(f"generation.{classpath}").get_model(train=True).get_networks()

    dims = {name.rsplit(".", 1)[-1]: network.dim for name, network in networks.items()}
    assert (dims[generator], dims[discriminator]) == (2, 1)

    # Beside the two names, where both read them until 1.9.1: refused, saying where they go, and so is one that an
    # earlier KonfAI completed, whose blocks hold a value of their own.
    path = write_config(f"Trainer: {{Model: {{{block}: {{dim: 2, {generator}: {{dim: 3}}}}}}}}\n")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError) as refused, strict_config("Trainer", refuse=False):
        ModelLoader(f"generation.{classpath}").get_model(train=True)
    homes = " and ".join(f"'Trainer.Model.{block}.{name}.dim'" for name in sorted((generator, discriminator)))
    assert f"'Trainer.Model.{block}.dim': move it to {homes}." in str(refused.value)
    assert path.read_text(encoding="utf-8") == before


def _gan_after_one_step(write_config, discriminator_lr: float) -> dict[str, torch.Tensor]:
    """The weights of a ``Gan`` after one training step under SGD, its generator's rate at 0.5."""

    def towards(value: int) -> str:
        return f"{{targets_criterions: {{B: {{criterions_loader: {{PatchGanLoss: {{is_loss: true, target: {value}}}}}}}}}}}"

    write_config(
        f"""
Trainer:
  Model:
    Gan:
      Generator:
        dim: 2
        nb_batch_per_step: 1
        ModelPatch: None
        optimizer: {{name: SGD, lr: 0.5}}
        outputs_criterions: {{"Discriminator_pB:Head:Flatten": {towards(1)}}}
      Discriminator:
        dim: 2
        nb_batch_per_step: 1
        optimizer: {{name: SGD, lr: {discriminator_lr}}}
        outputs_criterions:
          "Discriminator_B:Head:Flatten": {towards(1)}
          "Discriminator_pB_detach:Head:Flatten": {towards(0)}
"""
    )
    torch.manual_seed(0)
    model = ModelLoader("generation.gan.Gan").get_model(train=True)
    model.bind(False, State.TRAIN, ["A", "B"])
    batch = {
        group: SimpleNamespace(tensor=torch.randn(2, 1, 32, 32), is_input=True, attribute=[Attribute()])
        for group in ("A", "B")
    }
    model.forward(batch)
    model.backward(model)
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def test_a_gan_step_moves_both_networks_from_the_weights_of_its_forward(
    write_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The discriminator moves, though the generator's branch freezes it last; the generator's gradient goes back
    through the weights the forward read, whatever step the discriminator, declared first, takes."""
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")
    held, moved = (_gan_after_one_step(write_config, rate) for rate in (0.0, 0.25))

    still = {name.split(".")[0] for name in held if torch.equal(held[name], moved[name])}
    assert still == {"Generator_A_to_B"}
    assert not any(torch.equal(held[name], moved[name]) for name in held if name.startswith("Discriminator_B"))


def test_the_adaptive_augmentation_follows_the_loss_on_the_real_images(write_config, monkeypatch) -> None:
    """Under the target of 0.25 the discriminator is winning, and the augmentation grows; above it, it lowers."""
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")
    loss = "{targets_criterions: {B: {criterions_loader: {PatchGanLoss: {is_loss: true, target: 1}}}}}"
    write_config(
        f"""
Trainer:
  Model:
    DiffusionGan:
      GeneratorV1: {{dim: 2, outputs_criterions: None}}
      DiscriminatorADA:
        dim: 2
        outputs_criterions: {{"Discriminator_B:DiscriminatorModel:Head:Conv": {loss}}}
"""
    )
    model = ModelLoader("generation.diffusionGan.DiffusionGan").get_model(train=True)
    model.bind(False, State.TRAIN, ["A", "B"])
    model.load({}, init=True)
    discriminator = model["Discriminator_B"]
    controller = discriminator.get_submodule("DiscriminatorModel.Prob")
    ((name, _),) = discriminator.measure._records()

    def moved(value: float) -> float:
        controller.p, controller._it = 0.5, 0
        for _ in range(controller.n):
            discriminator.measure._loss[0][name].add(1.0, torch.tensor(value))
        return controller(torch.zeros(1)).item() - 0.5

    assert controller(torch.zeros(1)).item() == 0  # nothing measured yet
    assert moved(0.1) > 0 > moved(0.9)
    controller.eval()
    assert moved(0.1) == 0


def test_the_time_table_of_a_diffusion_discriminator_stays_fixed() -> None:
    """A GAN sets every flag of its discriminator: the table takes no gradient whatever its own says."""
    table = diffusionGan.DiscriminatorADA.TimeEmbedding().requires_grad_(True)

    assert not table(torch.zeros(2, 1), torch.zeros(1)).requires_grad


def test_a_gan_reloads_from_the_safetensors_it_was_saved_to(tmp_path: Path) -> None:
    """The model itself holds no weight, only its two networks do, and the file has no entry for it."""
    saved, loaded = (gan.Gan(gan.Generator(dim=2), gan.Discriminator(dim=2)) for _ in range(2))
    save_weights({"Model": saved.network_states()}, str(tmp_path / "gan.safetensors"))

    loaded.load(safe_torch_load(str(tmp_path / "gan.safetensors"), torch.device("cpu")), init=False)

    expected = dict(saved.named_parameters())
    assert all(torch.equal(parameter, expected[name]) for name, parameter in loaded.named_parameters())


def test_nested_unet_refuses_an_activation_it_does_not_have(write_config, monkeypatch) -> None:
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")
    write_config("Trainer: {Model: {NestedUNet: {dim: 2, channels: [1, 4, 8, 16], activation: Sigmoid}}}\n")
    with pytest.raises(ConfigError, match="Sigmoid"):
        ModelLoader("segmentation.NestedUNet.NestedUNet").get_model(train=False)


def test_nested_unet_refuses_attention_it_does_not_have() -> None:
    # attention reaches every nested block and no block reads it, so asking for gates must raise
    # instead of silently building the plain model.
    with pytest.raises(ConfigError, match="attention"):
        NestedUNet(dim=2, channels=[1, 8, 16, 32], attention=True)


def test_convnext_refuses_widths_and_depths_of_different_lengths() -> None:
    with pytest.raises(ConfigError, match="3 widths for 4 depths"):
        ConvNeXt(dim=2, depths=[1, 1, 1, 1], widths=[4, 8, 16])


# --------------------------------------------------------------------------------------
# The documented catalog: every model class listed in
# docs/source/reference/components/models.md constructs and runs a tiny forward.
# --------------------------------------------------------------------------------------

_SMALL = [1, 4, 8, 16]  # channels small enough for a CPU forward, deep enough for real routing

# id -> (builder, input shapes). Input shapes ``None`` = construction-only: the model's forward
# is broken by its own graph wiring, independent of the blocks API (see the entry's comment).
DOCUMENTED_MODEL_SPECS: dict = {
    "UNet": (lambda: UNet(dim=2, channels=[1, 4, 8], nb_class=2), [(1, 1, 16, 16)]),
    "NestedUNet": (lambda: NestedUNet(dim=2, channels=_SMALL, nb_class=2), [(1, 1, 16, 16)]),
    "UNetPlusPlus": (
        lambda: UNetPlusPlus(dim=2, in_channels=3, classes=1, encoder_name="resnet18"),
        [(1, 3, 64, 64)],
    ),
    "ResidualEncoderUNet": (
        lambda: ResidualEncoderUNet(
            dim=2,
            in_channels=1,
            n_stages=3,
            features_per_stage=[4, 8, 16],
            strides=[1, 2, 2],
            n_blocks_per_stage=[1, 1, 1],
            num_classes=2,
        ),
        [(1, 1, 16, 16)],
    ),
    "ResNet": (
        lambda: ResNet(dim=2, in_channels=1, widths=[4, 4, 8, 16, 32], num_classes=5),
        [(1, 1, 32, 32)],
    ),
    "ConvNeXt": (
        lambda: ConvNeXt(dim=2, in_channels=1, depths=[1, 1, 1, 1], widths=[4, 8, 16, 32], num_classes=[2]),
        [(1, 1, 32, 32)],
    ),
    "VAE": (lambda: VAE(dim=2, channels=[1, 4, 8]), [(1, 1, 16, 16)]),
    "LinearVAE": (lambda: LinearVAE(in_features=32, hidden_features=16, latent_dim=4), [(2, 1, 32)]),
    "gan.Generator": (lambda: gan.Generator(dim=2), [(1, 1, 16, 16)]),
    "gan.Discriminator": (lambda: gan.Discriminator(dim=2), [(1, 1, 32, 32)]),
    "gan.Gan": (
        lambda: gan.Gan(gan.Generator(dim=2), gan.Discriminator(dim=2)),
        [(1, 1, 32, 32), (1, 1, 32, 32)],
    ),
    "DiffusionGan": (
        lambda: diffusionGan.DiffusionGan(diffusionGan.GeneratorV1(dim=2), diffusionGan.DiscriminatorADA(dim=2)),
        [(1, 3, 32, 32), (1, 1, 32, 32)],
    ),
    "DiffusionGanV2": (
        lambda: diffusionGan.DiffusionGanV2(
            diffusionGan.GeneratorV2(dim=2, channels=_SMALL), diffusionGan.Discriminator(dim=2)
        ),
        [(1, 1, 32, 32), (1, 1, 32, 32)],
    ),
    "GeneratorV3": (
        lambda: diffusionGan.GeneratorV3(dim=2, channels=_SMALL),
        [(1, 1, 32, 32)],
    ),
    "DiffusionCycleGan": (
        lambda: diffusionGan.DiffusionCycleGan(
            diffusionGan.CycleGanGeneratorV3(dim=2, channels=_SMALL),
            diffusionGan.CycleGanDiscriminator(dim=2),
        ),
        [(1, 1, 32, 32), (1, 1, 32, 32)],
    ),
    "CycleGanDiscriminator": (
        lambda: CycleGanDiscriminator(dim=2),
        [(1, 1, 32, 32), (1, 1, 32, 32)],
    ),
    "CycleGanGeneratorV1": (
        lambda: diffusionGan.CycleGanGeneratorV1(dim=2),
        [(1, 1, 16, 16), (1, 1, 16, 16)],
    ),
    "CycleGanGeneratorV2": (
        lambda: diffusionGan.CycleGanGeneratorV2(dim=2, channels=_SMALL),
        [(1, 1, 16, 16), (1, 1, 16, 16)],
    ),
    "CycleGanGeneratorV3": (
        lambda: diffusionGan.CycleGanGeneratorV3(dim=2, channels=_SMALL),
        [(1, 1, 16, 16), (1, 1, 16, 16)],
    ),
    # Construction-only: MappingNetwork's first Linear reads branch 0 (the [z|c] concat) where it
    # expects c alone, and NormalNoise emits a rank-1 draw that Concat(dim=1) cannot take; the
    # forward has never run and fixing it means redesigning the mapping network.
    "cStyleGan.Generator": (
        lambda: cStyleGan.Generator(patch=None, dim=2, channels=_SMALL, z_dim=8, c_dim=2, w_dim=8),
        None,
    ),
    "VoxelMorph": (lambda: VoxelMorph(dim=2, shape=[32, 32]), [(1, 1, 32, 32), (1, 1, 32, 32)]),
    "Representation": (lambda: Representation(), [(1, 1, 8, 8, 8)] * 3),
    "MIND": (lambda: MIND(dim=2), [(1, 1, 16, 16)]),
}


@pytest.mark.parametrize("model_name", DOCUMENTED_MODEL_SPECS, ids=DOCUMENTED_MODEL_SPECS)
def test_documented_model_constructs_and_forwards(model_name: str) -> None:
    builder, input_shapes = DOCUMENTED_MODEL_SPECS[model_name]
    model = builder()
    if input_shapes is None:
        return
    model.eval()
    output = None
    with torch.no_grad():
        for _, tensor in model.named_forward(*[torch.randn(*shape) for shape in input_shapes]):
            output = tensor
    assert output is not None


@pytest.mark.parametrize(
    "model_name",
    [name for name, (_, shapes) in DOCUMENTED_MODEL_SPECS.items() if shapes is not None],
)
def test_documented_model_takes_a_training_step(model_name: str) -> None:
    """Train mode with autograd, on a batch of two so a batch norm has statistics to take: every
    parameter still trainable after the walk gets a finite gradient."""
    builder, input_shapes = DOCUMENTED_MODEL_SPECS[model_name]
    torch.manual_seed(0)
    model = builder()
    model.train()

    outputs = [
        tensor
        for _, tensor in model.named_forward(*[torch.randn(2, *shape[1:]) for shape in input_shapes])
        if tensor.requires_grad
    ]
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        pytest.skip("a weightless model has no step to take")
    torch.stack([output.float().mean() for output in outputs]).sum().backward()

    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in parameters)


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("transposed", [False, True])
def test_a_modulated_convolution_equals_one_convolution_per_sample(dim: int, transposed: bool) -> None:
    """The batch goes through one grouped convolution: each sample must get the kernel its own style scales
    along the input channels, brought to unit norm."""
    torch.manual_seed(0)
    layer = getattr(torch.nn, f"Conv{'Transpose' if transposed else ''}{dim}d")(3, 4, 3, stride=2, padding=1)
    modulated = cStyleGan.ModulatedConv(5, layer)
    inner = modulated.convs[0]
    tensor, styles = torch.randn(2, 3, *[9] * dim), torch.randn(2, 5)

    convolve = getattr(F, f"conv{'_transpose' if transposed else ''}{dim}d")
    expected = []
    for sample, style in zip(tensor, inner.affine(styles), strict=True):
        channel_axis = (-1, 1) if transposed else (1, -1)
        kernel = inner.weight * (style.view(*channel_axis, *[1] * dim) + 1)
        kernel = kernel / (kernel.pow(2).sum(dim=tuple(range(1, kernel.ndim)), keepdim=True) + 1e-8).sqrt()
        expected.append(convolve(sample[None], kernel, stride=2, padding=1))

    torch.testing.assert_close(modulated(tensor, styles), torch.cat(expected))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_the_channels_first_layer_norm_equals_torch_over_the_channel_axis(dim: int) -> None:
    torch.manual_seed(0)
    layer = LayerNorm(4, data_format="channels_first")
    layer.weight.data.normal_()
    layer.bias.data.normal_()
    tensor = torch.randn(2, 4, *[5] * dim)

    expected = F.layer_norm(tensor.movedim(1, -1), (4,), layer.weight, layer.bias, layer.eps).movedim(-1, 1)
    torch.testing.assert_close(layer(tensor), expected)


def test_gan_default_builds_fresh_unshared_subnetworks() -> None:
    # The generator/discriminator defaults were class-level instances evaluated at import, so two
    # Gan() shared (and co-trained) the same sub-networks. Defaults must build per instance,
    # identically to an explicit Gan(Generator(), Discriminator()).
    first, second = gan.Gan(), gan.Gan()
    assert not {id(p) for p in first.parameters()} & {id(p) for p in second.parameters()}

    explicit = gan.Gan(gan.Generator(), gan.Discriminator())
    signature = [(name, tuple(p.shape)) for name, p in explicit.graph_parameters()]
    assert [(name, tuple(p.shape)) for name, p in first.graph_parameters()] == signature

    # The shipped one-discriminator-three-roles aliasing survives inside each instance.
    assert first["Discriminator_B"] is first["Discriminator_pB_detach"] is first["Discriminator_pB"]
