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


"""Loading a model from its classpath or YAML, and the wrapper the workflows run."""

import os
from functools import partial
from pathlib import Path
from typing import Any

import torch

from konfai import konfai_root
from konfai.data.data_manager import BatchSample
from konfai.data.patching import ModelPatch
from konfai.network.network.loaders import LRSchedulersLoader, OptimizerLoader, TargetCriterionsLoader
from konfai.network.network.network import MinimalModel, Network
from konfai.utils.clock import SweepClock
from konfai.utils.config import apply_config, beside, config
from konfai.utils.errors import ConfigError
from konfai.utils.pretrained import PretrainedFrom
from konfai.utils.utils import closest, get_module, module_attribute


@config("Model")
class ModelLoader:
    """Instantiate the root model graph declared in the active configuration.

    ``graphs`` names sub-networks of the model by their module path, as ``outputs_criterions`` does
    (``Segmentation:image_encoder``): KonfAI Edge runs each as a graph of its own (:func:`konfai.export.export_graphs`),
    and the app's extension runs the forward that calls them. KonfAI itself runs the forward as it is.
    """

    def __init__(
        self,
        classpath: str = "default|segmentation.UNet.UNet",
        allow_head_resize: bool = False,
        pretrained_from: PretrainedFrom | None = None,
        graphs: list[str] | None = None,
    ) -> None:
        self.classpath = classpath
        self.allow_head_resize = allow_head_resize
        self.pretrained_from = pretrained_from
        self.graphs = graphs or []

    def _apply_options(self, model: Network) -> Network:
        # The loader can only ENABLE the head resize: a model class that opted in through its own
        # constructor keeps it when the config default (False) says nothing.
        if self.allow_head_resize:
            for module in model.modules():
                if isinstance(module, Network):
                    module.allow_head_resize = True
        # Consumed by Network.load: a fresh (checkpoint-less) TRAIN load seeds the initialized graph
        # from the reference; a checkpoint's own weights always win over it.
        model.pretrained_source = self.pretrained_from
        for path in self.graphs:  # a path that names no module is refused before anything runs
            graph_module(model, path)
        return model

    def _yaml_path(self) -> Path | None:
        raw_path = self.classpath.split("|", maxsplit=1)[-1]
        if Path(raw_path).suffix.lower() not in {".yaml", ".yml"}:
            return None
        if self.classpath.startswith("default|"):
            # 'default|<Name>.yml' selects a model from the shipped catalog (konfai/models/yaml),
            # the declarative counterpart of 'default|segmentation.UNet.UNet' for Python classes. The
            # catalog is a flat directory, so the name must be a bare filename: reject any path
            # separator or '..' that would resolve outside the shipped catalog.
            import konfai.models.yaml as yaml_catalog

            if Path(raw_path).name != raw_path:
                raise ConfigError(
                    f"Invalid catalog model '{raw_path}'.",
                    "A 'default|<Name>.yml' name must be a bare filename from the shipped catalog "
                    "(no path separators). Use a plain path for a model file of your own.",
                )
            path = Path(str(yaml_catalog.__file__)).parent / raw_path
            if not path.is_file():
                available = sorted(entry.name for entry in path.parent.glob("*.yml"))
                raise ConfigError(
                    f"Unknown catalog model '{raw_path}'.",
                    f"Available catalog models: {available}. "
                    "Use 'default|<Name>.yml' for a shipped model or a plain path for your own file.",
                )
        else:
            path = Path(raw_path)
            config_file = os.environ.get("KONFAI_config_file")
            if not path.is_absolute() and config_file:
                path = beside(config_file, raw_path) / path
        return path.resolve()

    def block_name(self) -> str:
        """The key of the ``Model`` section the model's arguments are read under, as :meth:`get_model` binds them: a
        YAML model's file stem, else the config key its class declares (``@config``), else the class's name."""
        yaml_path = self._yaml_path()
        if yaml_path is not None:
            return yaml_path.stem
        module, name = get_module(self.classpath, "konfai.models.python")
        return str(getattr(module_attribute(module, name), "_key", name))

    def get_model(
        self,
        train: bool = True,
        konfai_args: str | None = None,
        konfai_without=[
            "optimizer",
            "schedulers",
            "nb_batch_per_step",
            "init_type",
            "init_gain",
        ],
    ) -> Network:
        if not konfai_args:
            konfai_args = f"{konfai_root()}.Model"
        yaml_path = self._yaml_path()
        if yaml_path is not None:
            from konfai.utils.model_builder import build_model_from_yaml, declared_networks

            block = f"{konfai_args}.{yaml_path.stem}"
            without = [] if train else konfai_without
            nested = declared_networks(yaml_path)

            def settings(
                optimizer: OptimizerLoader | None = OptimizerLoader(),
                schedulers: dict[str, LRSchedulersLoader] | None = None,
                outputs_criterions: dict[str, TargetCriterionsLoader] | None = None,
                patch: ModelPatch | None = None,
            ) -> dict[str, Any]:
                return {
                    "optimizer": optimizer,
                    "schedulers": schedulers,
                    "outputs_criterions": outputs_criterions,
                    "patch": patch,
                }

            def builder(parameters: dict[str, Any] | None = None) -> Network:
                # The networks of a model step their own weights: the model itself has an optimizer if its block asks.
                bound = partial(settings, optimizer=None) if nested else settings
                own = apply_config(block)(bound)(konfai_without=without)
                if nested and own["optimizer"] and not own["outputs_criterions"]:
                    places = " or ".join(f"'{block}.{name}.optimizer'" for name in nested)
                    raise ConfigError(
                        f"'{block}.optimizer' would step nothing: the model has no criterion of its own.",
                        f"Move it to {places}, or remove it.",
                    )
                return build_model_from_yaml(
                    yaml_path=yaml_path,
                    parameters=parameters,
                    networks={
                        name: apply_config(f"{block}.{name}")(settings)(konfai_without=without) for name in nested
                    },
                    **own,
                )

            model = apply_config(block)(builder)(konfai_without=without)
            model._config_block = yaml_path.stem
            return self._apply_options(model)

        classpath = self.classpath
        module, name = get_module(classpath, "konfai.models.python")
        cls = module_attribute(module, name)
        if not hasattr(cls, "_key"):
            konfai_args += "." + name

        model = apply_config(konfai_args)(cls)(konfai_without=konfai_without if not train else [])
        if not isinstance(model, Network):
            model = apply_config(konfai_args)(partial(MinimalModel, model))(
                konfai_without=[*konfai_without, "model"] if not train else []
            )
            model.set_name(name)

        model._config_block = getattr(cls, "_key", name)
        return self._apply_options(model)


def graph_module(model: torch.nn.Module, path: str) -> torch.nn.Module:
    """The sub-network a ``Model.graphs`` path names, its module path as ``outputs_criterions`` writes it
    (``Segmentation:image_encoder``); refused naming the closest paths when it names none."""
    try:
        return model.get_submodule(path.replace(":", "."))
    except AttributeError:
        paths = [name.replace(".", ":") for name, _ in model.named_modules() if name]
        raise ConfigError(
            f"Model.graphs names '{path}', which is no module of the model{closest(path, paths)}.",
            "Name each sub-network by its module path, its parents' names joined with ':'.",
        ) from None


class Model:
    """High-level model wrapper combining networks, criteria, and execution state."""

    def __init__(self, model: Network) -> None:
        self.module = model

    def train(self):
        self.module.train()

    def eval(self):
        self.module.eval()

    def __call__(
        self,
        batch_sample: BatchSample,
        output_layers: list[str] = [],
        clock: SweepClock | None = None,
    ) -> Any:
        # Passed only when given: the predictor's ModelComposite has a forward of its own, without it.
        if clock is None:
            return self.module(batch_sample, output_layers)
        return self.module(batch_sample, output_layers, clock=clock)
