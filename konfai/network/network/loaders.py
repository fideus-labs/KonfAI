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


"""The config-bound loaders of optimizers, schedulers and criteria."""

import importlib
import inspect
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch

from konfai import konfai_root
from konfai.metric.schedulers import Scheduler
from konfai.network.network.base import batched_step
from konfai.utils.config import Config, _escape_key_component, apply_config, config, write_back
from konfai.utils.errors import MeasureError, TrainerError
from konfai.utils.utils import get_module, module_attribute


@config("optimizer")
class OptimizerLoader:
    """Configuration-aware factory for PyTorch optimizers."""

    def __init__(self, name: str = "AdamW") -> None:
        self.name = name

    def get_optimizer(self, key: str, parameter: Iterator[torch.nn.parameter.Parameter]) -> torch.optim.Optimizer:
        parameters = list(parameter)
        optimizer_class = getattr(importlib.import_module("torch.optim"), self.name)
        return apply_config(f"{konfai_root()}.Model.{key}.optimizer")(batched_step(optimizer_class, parameters))(
            parameters
        )


class LRSchedulersLoader:
    """Configuration-aware factory for learning-rate schedulers."""

    def __init__(self, nb_step: int = 0) -> None:
        self.nb_step = nb_step

    def getschedulers(
        self, key: str, scheduler_classname: str, optimizer: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler.LRScheduler:
        for m in ["torch.optim.lr_scheduler", "konfai.metric.schedulers"]:
            module, name = get_module(scheduler_classname, m)
            if hasattr(module, name):
                return apply_config(f"{konfai_root()}.Model.{key}.schedulers.{scheduler_classname}")(
                    getattr(module, name)
                )(optimizer)
        raise TrainerError(
            f"Unknown scheduler {scheduler_classname}, tried importing from: 'torch.optim.lr_scheduler' and "
            "'konfai.metric.schedulers', but no valid match was found. "
            "Check your YAML config or scheduler name spelling."
        )


class LossSchedulersLoader:
    """Factory for scalar schedulers attached to losses and metrics."""

    def __init__(self, nb_step: int = 0) -> None:
        self.nb_step = nb_step

    def getschedulers(self, key: str, scheduler_classname: str) -> Scheduler:
        return apply_config(f"{key}.{scheduler_classname}")(
            getattr(importlib.import_module("konfai.metric.schedulers"), scheduler_classname)
        )()


#: Criteria built already, by the config key of each: what a build keeps instead of building it again.
Kept = Mapping[str, torch.nn.Module]


def build_configured_criterions(
    criterions_loader: dict[str, Any],
    config_key_prefix: str,
    configure_attr: Callable[[str, Any], None] | None = None,
    kept: Kept | None = None,
) -> dict[torch.nn.Module, Any]:
    """Instantiate the criteria a ``criterions_loader`` mapping names, each bound from
    ``<config_key_prefix>.criterions_loader.<classpath>`` unless ``kept`` holds it; ``configure_attr``
    (classpath, attribute) enriches the attribute before its criterion is built."""
    criterions = {}
    for module_classpath, criterions_attr in criterions_loader.items():
        module, name = get_module(module_classpath, "konfai.metric.measure")
        if configure_attr is not None:
            configure_attr(module_classpath, criterions_attr)
        key = f"{config_key_prefix}.criterions_loader.{_escape_key_component(module_classpath)}"
        criterion = (kept or {}).get(key)
        if criterion is None:
            criterion = apply_config(key)(module_attribute(module, name))()
        else:
            with Config(key) as block:  # its arguments are the ones it was built with: read, so none is unknown
                for argument in list(block.config):
                    block.get_value(argument, None)
        criterions[criterion] = criterions_attr
    return criterions


class CriterionsAttr:
    """Metadata describing how a criterion is applied within the model graph."""

    def __init__(
        self,
        schedulers: dict[str, LossSchedulersLoader] = {"default|Constant": LossSchedulersLoader(0)},
        is_loss: bool | None = None,
        group: int = 0,
        start: int = 0,
        stop: int | None = None,
        accumulation: bool = False,
    ) -> None:
        self.schedulersLoader = schedulers
        # ``None`` leaves the role to the criterion (``Criterion.default_is_loss``): ``settle_role`` decides
        # it once the criterion is built.
        self.is_loss = True if is_loss is None else is_loss
        self._role_given = is_loss is not None
        self.start = start
        self.stop = stop
        self.group = group
        self.accumulation = accumulation
        self.schedulers: dict[Scheduler, int] = {}
        #: The config key of the criterion this describes, set once it is built, and the name of its record.
        self.key = self.name = ""

    @classmethod
    def own_arguments(cls, block: Mapping[str, Any] | None) -> dict[str, Any]:
        """What builds the criterion of a config block, its role included, which some compute by: the rest of the
        block says how it is applied."""
        applied = inspect.signature(cls).parameters.keys() - {"is_loss"}
        return {name: value for name, value in (block or {}).items() if name not in applied}

    def runs(self, it: int) -> bool:
        """Whether the criterion is computed at iteration ``it``: from ``start``, to ``stop`` included."""
        return self.start <= it and (self.stop is None or it <= self.stop)

    def settle_role(self, criterion: torch.nn.Module, key: str) -> None:
        """Take the criterion's own role when the config at ``key`` wrote no ``is_loss``, and write it back;
        refuse ``is_loss: true`` on a criterion that has no loss form."""
        self.key = key
        loss_capable = getattr(criterion, "loss_capable", True)
        if not self._role_given:
            self.is_loss = loss_capable and getattr(criterion, "default_is_loss", True)
            self._role_given = True
            write_back(key, "is_loss", self.is_loss)
        elif self.is_loss and not loss_capable:
            name = criterion.__class__.__name__
            raise MeasureError(
                f"{name} is a metric, not a loss: 'is_loss: true' at '{key}' would train the network to lower it.",
                f"Write 'is_loss: false' there, or leave 'is_loss' out: {name} is a metric by default.",
            )
        if hasattr(criterion, "as_loss"):
            setattr(criterion, "as_loss", self.is_loss)  # noqa: B010 -- Module.__setattr__ is Tensor-typed


class CriterionsLoader:
    """Instantiate the criteria attached to one output/target pair."""

    def __init__(
        self,
        criterions_loader: dict[str, CriterionsAttr] = {"default|torch:nn:CrossEntropyLoss|Dice|NCC": CriterionsAttr()},
    ) -> None:
        self.criterions_loader = criterions_loader

    def get_criterions(
        self, model_classname: str, output_group: str, target_group: str, kept: Kept | None = None
    ) -> dict[torch.nn.Module, CriterionsAttr]:
        key = (
            f"{konfai_root()}.Model.{model_classname}.outputs_criterions."
            f"{_escape_key_component(output_group)}.targets_criterions.{_escape_key_component(target_group)}"
        )

        def configure_attr(module_classpath: str, criterions_attr: CriterionsAttr) -> None:
            criterions_attr.schedulers = {}
            for (
                scheduler_classname,
                schedulers,
            ) in criterions_attr.schedulersLoader.items():
                criterions_attr.schedulers[
                    schedulers.getschedulers(
                        f"{key}.criterions_loader.{_escape_key_component(module_classpath)}.schedulers",
                        scheduler_classname,
                    )
                ] = schedulers.nb_step

        criterions = build_configured_criterions(self.criterions_loader, key, configure_attr, kept)
        for (module_classpath, criterions_attr), criterion in zip(
            self.criterions_loader.items(), criterions, strict=True
        ):
            criterions_attr.settle_role(criterion, f"{key}.criterions_loader.{_escape_key_component(module_classpath)}")
        return criterions


class TargetCriterionsLoader:
    """Resolve criteria for all targets associated with one model output."""

    def __init__(
        self,
        targets_criterions: dict[str, CriterionsLoader] = {"Labels": CriterionsLoader()},
    ) -> None:
        self.targets_criterions = targets_criterions

    def get_targets_criterions(
        self, output_group: str, model_classname: str, kept: Kept | None = None
    ) -> dict[str, dict[torch.nn.Module, CriterionsAttr]]:
        targets_criterions = {}
        for target_group, criterions_loader in self.targets_criterions.items():
            targets_criterions[target_group] = criterions_loader.get_criterions(
                model_classname, output_group, target_group, kept
            )
        return targets_criterions


def outputs_criterions_of(model_classname: str) -> dict[str, TargetCriterionsLoader]:
    """The ``outputs_criterions`` the config file gives a network, bound outside its constructor."""
    key = f"{konfai_root()}.Model.{model_classname}.outputs_criterions"
    with Config(key) as block:
        outputs = list(block.config)
    return {
        output: apply_config(f"{key}.{_escape_key_component(output)}")(TargetCriterionsLoader)() for output in outputs
    }
