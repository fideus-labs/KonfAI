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

"""A training on two ranks learns what one process learns from their two batches held as one."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from harness import run_workflow, write_image

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.name == "nt", reason="several ranks need a process group"),
]

SimpleITK = pytest.importorskip("SimpleITK")

MODELS = """
import torch
from konfai.network import blocks, network
from konfai.utils.config import config


@config()
class Net(network.Network):
    # No criterion reads its head Aux: weights that take no gradient.
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {"default|ReduceLROnPlateau": network.LRSchedulersLoader(0)},
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {"default": network.TargetCriterionsLoader()},
        nb_batch_per_step: int = 1,
    ) -> None:
        super().__init__(
            in_channels=1,
            optimizer=optimizer,
            schedulers=schedulers,
            outputs_criterions=outputs_criterions,
            nb_batch_per_step=nb_batch_per_step,
            dim=2,
        )
        self.add_module("Conv", torch.nn.Conv2d(1, 4, 3, padding=1))
        self.add_module("Aux", torch.nn.Conv2d(4, 1, 1), out_branch=[-1])
        self.add_module("Act", torch.nn.Tanh())
        self.add_module("Head", torch.nn.Conv2d(4, 1, 3, padding=1))


@config()
class Generator(Net):
    pass


@config()
class Discriminator(Net):
    pass


@config()
class Gan(network.Network):
    def __init__(self, generator: Generator = Generator(), discriminator: Discriminator = Discriminator()) -> None:
        super().__init__(in_channels=1, dim=2)
        self.add_module("G", generator, out_branch=["fake"])
        self.add_module("D_real", discriminator, in_branch=[1], out_branch=[-1], requires_grad=True)
        self.add_module("detach", blocks.Detach(), in_branch=["fake"], out_branch=["held"])
        self.add_module("D_held", discriminator, in_branch=["held"], out_branch=[-1])
        self.add_module("D_fake", discriminator, in_branch=["fake"], out_branch=[-1], requires_grad=False)
"""

CONFIG = """
Trainer:
  Model:
    classpath: Models:{model}
    {model}: {arguments}
  Dataset:
    groups_src:
      A: {{groups_dest: {{A: {{transforms: None, patch_transforms: None, is_input: true}}}}}}
      B: {{groups_dest: {{B: {{transforms: None, patch_transforms: None, is_input: true}}}}}}
    augmentations: None
    Patch: {{patch_size: [1, 16, 16], overlap: None}}
    dataset_filenames: ["./Dataset/:a:mha"]
    batch_size: {batch_size}
    validation: None
  train_name: RANKS
  manual_seed: 7
  epochs: 4
  it_validation: 1
  ema_decay: 0.5
  save_checkpoint_mode: ALL
  EarlyStopping: None
"""

#: The mean loss of the two ranks stops falling by the threshold one step before the first rank's own does.
PLATEAU = "schedulers: {ReduceLROnPlateau: {nb_step: 0, patience: 0, threshold: 0.0016}}, "


def _criterion(name: str, **arguments: object) -> str:
    listed = "".join(f", {key}: {value}" for key, value in arguments.items())
    return f"{{targets_criterions: {{B: {{criterions_loader: {{{name}: {{is_loss: true{listed}}}}}}}}}}}"


def _network(cadence: int, schedule: str = "", **criteria: str) -> str:
    read = ", ".join(f"'{output}': {criterion}" for output, criterion in criteria.items())
    settings = f"optimizer: {{name: SGD, lr: 0.1}}, nb_batch_per_step: {cadence}, {schedule}"
    return f"{{{settings}outputs_criterions: {{{read}}}}}"


def _gan(generator: int, discriminator: int) -> str:
    """The discriminator goes back twice a step, and its second loss is not there at the first."""
    judge = _network(
        discriminator,
        **{
            "D_real:Head": _criterion("PatchGanLoss", target=1),
            "D_held:Head": _criterion("PatchGanLoss", target=0, group=1, start=1),
        },
    )
    drawn = _network(generator, **{"D_fake:Head": _criterion("PatchGanLoss", target=1)})
    return f"{{Generator: {drawn}, Discriminator: {judge}}}"


def _train(root: Path, model: str, arguments: str, ranks: int) -> dict[str, torch.Tensor]:
    """The weights of the run's last checkpoint, its EMA copy's included."""
    run = root / f"ranks_{ranks}"
    run.mkdir()
    (run / "Dataset").symlink_to(root / "Dataset")
    (run / "Models.py").write_text(MODELS, encoding="utf-8")
    config = CONFIG.format(model=model, arguments=arguments, batch_size=2 // ranks)
    (run / "Config.yml").write_text(config, encoding="utf-8")
    call = f"from konfai.trainer import train; train(gpu=[], cpu={ranks}, quiet=True, tensorboard=False)"
    run_workflow([sys.executable, "-c", f"if __name__ == '__main__':\n    {call}"], cwd=run, timeout=180)
    last = run / "Checkpoints" / "RANKS" / "resume_latest.pt"
    state = torch.load(last, map_location="cpu", weights_only=False)  # nosec B614 - written by this test
    assert state["it"] == 4
    return {
        f"{copy}.{network}.{name}": tensor
        for copy in ("Model", "Model_EMA")
        for network, weights in state[copy].items()
        for name, tensor in weights.items()
    }


@pytest.mark.parametrize(
    ("model", "arguments", "moved"),
    [
        pytest.param("Net", _network(1, Head=_criterion("MSE")), 4, id="network"),
        pytest.param("Net", _network(2, Head=_criterion("MSE")), 4, id="network-accumulated"),
        pytest.param("Net", _network(1, PLATEAU, Head=_criterion("MSE")), 4, id="network-plateau"),
        pytest.param("Gan", _gan(1, 1), 8, id="gan"),
        pytest.param("Gan", _gan(1, 2), 8, id="gan-two-cadences"),
    ],
)
def test_two_ranks_learn_what_one_process_learns_from_both_batches(
    tmp_path: Path, model: str, arguments: str, moved: int
) -> None:
    generator = np.random.default_rng(0)
    for case in ("C0", "C1"):
        (tmp_path / "Dataset" / case).mkdir(parents=True)
        for group in "AB":
            image = generator.normal(size=(1, 16, 16)).astype(np.float32)
            write_image(tmp_path / "Dataset" / case / f"{group}.mha", image, SimpleITK.sitkFloat32)

    whole, shared = (_train(tmp_path, model, arguments, ranks) for ranks in (1, 2))

    # The EMA copy starts from the weights the run started from: what differs from it has learned.
    learned = [name for name in whole if name.startswith("Model.") and not name.count("Aux")]
    assert sum(not torch.equal(whole[name], whole[name.replace("Model.", "Model_EMA.")]) for name in learned) == moved
    for name, weight in whole.items():
        torch.testing.assert_close(
            shared[name], weight, rtol=1e-5, atol=1e-6, msg=lambda text, name=name: f"{name}: {text}"
        )
