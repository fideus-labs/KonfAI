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


"""The routed module graph and the Network built on it."""

import inspect
import itertools
import logging
import os
import warnings
from abc import ABC
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from functools import cache, partial
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from konfai import konfai_root
from konfai.data.data_manager import BatchSample
from konfai.data.patching import Accumulator, ModelPatch
from konfai.network.network.base import (
    NetState,
    PatchIndexed,
    accumulator_owner,
    is_accumulated,
    mark_accumulated,
    strip_accumulated,
)
from konfai.network.network.loaders import (
    CriterionsAttr,
    LRSchedulersLoader,
    OptimizerLoader,
    TargetCriterionsLoader,
    outputs_criterions_of,
)
from konfai.network.network.measure import Measure
from konfai.utils.clock import SweepClock
from konfai.utils.config import value_at
from konfai.utils.dataset import Attribute
from konfai.utils.errors import ConfigError, KonfAIWarning, NamedKonfAIError
from konfai.utils.on_demand import held
from konfai.utils.runtime import State, get_device
from konfai.utils.utils import env_flag

if TYPE_CHECKING:
    from konfai.utils.pretrained import PretrainedFrom

_log = logging.getLogger(__name__)


class StateMismatchError(RuntimeError):
    """The strict load's refusal: the tensors a state lacks, holds in excess, or holds in another shape."""


def _leaf_spatial_stride(module: torch.nn.Module) -> list[int] | None:
    """Per-axis stride of a leaf that shrinks the grid (a ``Conv``, ``MaxPool`` or ``AvgPool``), else
    ``None``. ``ConvTranspose``/``Upsample`` grow the grid and read ``None``. ``AvgPool`` IS counted as
    a downsampler, and the branch-aware trace merges parallel paths by their per-axis MAX."""
    if isinstance(
        module,
        (
            torch.nn.MaxPool1d,
            torch.nn.MaxPool2d,
            torch.nn.MaxPool3d,
            torch.nn.AvgPool1d,
            torch.nn.AvgPool2d,
            torch.nn.AvgPool3d,
        ),
    ):
        stride: int | tuple[int, ...] = module.stride if module.stride is not None else module.kernel_size
    elif isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
        stride = module.stride
    else:
        return None
    name = type(module).__name__
    ndim = 3 if name.endswith("3d") else 2 if name.endswith("2d") else 1
    return [int(s) for s in (stride if isinstance(stride, (tuple, list)) else [stride] * ndim)]


def _flat_downsampling(module: torch.nn.Module | None, ndim: int) -> list[int]:
    """Product of every strided ``Conv``/``MaxPool`` inside ``module`` (itself included), each
    trailing-aligned to ``ndim``: a leaf of lower dimensionality acts on the LAST axes. This is the factor
    for an OPAQUE child, whose internal graph the branch trace cannot see; the flat product over-counts a
    parallel strided shortcut, and over-padding is safe where under-counting crashes skip reassembly."""
    factor = [1] * ndim
    if module is None:  # an absent child (a NONE norm): named_forward skips it
        return factor
    for leaf in module.modules():
        stride = _leaf_spatial_stride(leaf)
        if stride is None:
            continue
        offset = ndim - len(stride)
        for axis, size in enumerate(stride):
            if axis + offset >= 0:
                factor[axis + offset] *= size
    return factor


def _channels_last(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` in the channels-last layout of its rank, untouched when it has none (a vector, a plane)."""
    if tensor.dim() == 4:
        return tensor.contiguous(memory_format=torch.channels_last)
    if tensor.dim() == 5:
        return tensor.contiguous(memory_format=torch.channels_last_3d)
    return tensor


class ModuleArgsDict(torch.nn.Module, ABC):
    """Named module graph container supporting KonfAI branch routing metadata."""

    class ModuleArgs:
        def __init__(
            self,
            in_branch: list[str],
            out_branch: list[str],
            pretrained: bool,
            alias: list[str],
            requires_grad: bool | None,
            training: None | bool,
        ) -> None:
            super().__init__()
            self.alias = alias
            self.pretrained = pretrained
            self.in_branch = in_branch
            self.out_branch = out_branch
            self.in_channels: int | None = None
            self.out_channels: int | None = None
            self.requires_grad = requires_grad
            self.isCheckpoint = False
            self.isGPU_Checkpoint = False
            self.gpu = "cpu"
            self.training = training
            self._isEnd = False

    def __init__(self) -> None:
        super().__init__()
        #: Whether this graph's convolutions run channels-last: set by :meth:`Network.set_channels_last`.
        self._channels_last = False
        self._modulesArgs: dict[str, ModuleArgsDict.ModuleArgs] = {}
        self._training = NetState.TRAIN

    def __repr__(self):
        extra_lines = []

        extra_repr = self.extra_repr()
        if extra_repr:
            extra_lines = extra_repr.split("\n")

        child_lines = []

        for key, module in self._modules.items():
            mod_str = repr(module).replace("\n", "\n  ")
            desc = ""
            if self._modulesArgs[key].in_branch != ["0"] or self._modulesArgs[key].out_branch != ["0"]:
                desc += f", {self._modulesArgs[key].in_branch}->{self._modulesArgs[key].out_branch}"
            if not self._modulesArgs[key].pretrained:
                desc += ", pretrained=False"
            if self._modulesArgs[key].alias:
                desc += f", alias={self._modulesArgs[key].alias}"
            desc += f", in_channels={self._modulesArgs[key].in_channels}"
            desc += f", out_channels={self._modulesArgs[key].out_channels}"
            desc += f", is_end={self._modulesArgs[key]._isEnd}"
            desc += f", isInCheckpoint={self._modulesArgs[key].isCheckpoint}"
            desc += f", isInGPU_Checkpoint={self._modulesArgs[key].isGPU_Checkpoint}"
            desc += f", requires_grad={self._modulesArgs[key].requires_grad}"
            desc += f", device={self._modulesArgs[key].gpu}"

            child_lines.append(f"({key}{desc}) {mod_str}")

        lines = extra_lines + child_lines

        desc = ""
        if lines:
            if len(extra_lines) == 1 and not child_lines:
                desc += extra_lines[0]
            else:
                desc += "\n  " + "\n  ".join(lines) + "\n"

        return f"{self._get_name()}({desc})"

    def __getitem__(self, key: str) -> torch.nn.Module:
        module = self._modules[key]
        if not module:
            raise ValueError(f"Module '{key}' is None or missing in self._modules")
        return module

    def keys(self) -> Iterable[str]:
        return self._modules.keys()

    def items(self) -> Iterable[tuple[str, torch.nn.Module | None]]:
        return self._modules.items()

    def values(self) -> Iterable[torch.nn.Module | None]:
        return self._modules.values()

    def add_module(
        self,
        name: str,
        module: torch.nn.Module | None,
        in_branch: Sequence[int | str] = [0],
        out_branch: Sequence[int | str] = [0],
        pretrained: bool = True,
        alias: list[str] = [],
        requires_grad: bool | None = None,
        training: None | bool = None,
    ) -> None:
        super().add_module(name, module)
        self._modulesArgs[name] = ModuleArgsDict.ModuleArgs(
            [str(value) for value in in_branch],
            [str(value) for value in out_branch],
            pretrained,
            alias,
            requires_grad,
            training,
        )

    def get_mapping(self):
        results: dict[str, str] = {}
        for name, module_args in self._modulesArgs.items():
            module = self._modules[name]
            if module is None:  # an absent child (a NONE norm) holds no weight to map
                continue
            if isinstance(module, ModuleArgsDict):
                if len(module_args.alias):
                    count = dict.fromkeys(set(module.get_mapping().values()), 0)
                    if len(count):
                        for k, v in module.get_mapping().items():
                            if count[v] >= len(module_args.alias):
                                raise ConfigError(
                                    f"Module '{name}' declares {len(module_args.alias)} alias(es) but its graph "
                                    f"maps at least {count[v] + 1} entries onto '{v}'.",
                                    "Alias lists are positional: one alias per mapped occurrence. Extend the "
                                    "'alias' list of add_module to cover every occurrence.",
                                )
                            alias_name = module_args.alias[count[v]]
                            if k == "":
                                results.update({alias_name: name + "." + v})
                            else:
                                results.update({alias_name + "." + k: name + "." + v})
                            count[v] += 1
                    else:
                        for alias in module_args.alias:
                            results.update({alias: name})
                else:
                    results.update({k: name + "." + v for k, v in module.get_mapping().items()})
            else:
                for alias in module_args.alias:
                    results[alias] = name
        return results

    @staticmethod
    def init_func(module: torch.nn.Module, init_type: str, init_gain: float):
        if not isinstance(module, Network):
            if isinstance(module, ModuleArgsDict):
                module.init(init_type, init_gain)
            elif isinstance(module, torch.nn.modules.conv._ConvNd) or isinstance(module, torch.nn.Linear):
                if init_type == "normal":
                    torch.nn.init.normal_(module.weight, 0.0, init_gain)
                elif init_type == "xavier":
                    torch.nn.init.xavier_normal_(module.weight, gain=init_gain)
                elif init_type == "kaiming":
                    torch.nn.init.kaiming_normal_(module.weight, a=0, mode="fan_in")
                elif init_type == "orthogonal":
                    torch.nn.init.orthogonal_(module.weight, gain=init_gain)
                elif init_type == "trunc_normal":
                    torch.nn.init.trunc_normal_(module.weight, std=init_gain)
                else:
                    raise NotImplementedError(f"Initialization method {init_type} is not implemented")
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0.0)

            elif isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                if module.weight is not None:
                    # Normalization gamma must center on 1, not 0 (the pix2pix convention).
                    torch.nn.init.normal_(module.weight, 1.0, std=init_gain)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0.0)

    def init(self, init_type: str, init_gain: float):
        for module in self._modules.values():
            if module is not None:
                ModuleArgsDict.init_func(module, init_type, init_gain)

    def _runs(self, name: str) -> bool:
        """Whether the module ``name`` runs in this graph's state: a ``training`` flag gates it to one."""
        training = self._modulesArgs[name].training
        return training is None or (
            not (training and self._training == NetState.PREDICTION)
            and not (not training and self._training == NetState.TRAIN)
        )

    def _resolve_reads(
        self,
        name: str,
        module: torch.nn.Module | None,
        branchs: dict[str, torch.Tensor],
        inputs: tuple[torch.Tensor, ...],
    ) -> list[str]:
        """The branches module ``name`` reads, each one in ``branchs`` once this returns.

        A named branch nobody produced is refused. A numeric one falls back to the first input inside
        a block (extra indices are legitimate scratch wiring, an attention gate), but at a network's
        own level it is a missing input: refused, unless the module is itself a network and the
        missing inputs are its last ones, which it is then called without (its own graph applies this
        same rule to what it reads)."""
        reads = list(self._modulesArgs[name].in_branch)
        missing = [ib for ib in reads if ib not in branchs]
        for ib in missing:
            if not ib.lstrip("-").isdigit():
                # Named from the graph: the walk has let go of the branches no later module reads.
                known = {str(index) for index in range(len(inputs))}
                for earlier in itertools.takewhile(lambda other: other != name, self.keys()):
                    known.update(self._modulesArgs[earlier].out_branch if self._runs(earlier) else ())
                raise ConfigError(
                    f"Module '{name}' reads branch '{ib}', which no earlier module has produced.",
                    f"Known branches here: {sorted(known)}. A named branch must be written "
                    "(out_branch) by a module that runs earlier; check the label for a typo "
                    "and the producer's training gate.",
                )
        absent = [ib for ib in missing if isinstance(self, Network) and int(ib) >= len(inputs)]
        if absent:
            trailing = reads[len(reads) - len(absent) :] == absent
            if not (isinstance(module, Network) and trailing and len(absent) < len(reads)):
                raise ConfigError(
                    f"Module '{name}' of '{type(self).__name__}' reads input {absent[0]}, and the network was"
                    f" given {len(inputs)} input(s).",
                    "Give the network every input its graph reads (one group per input in the config), or"
                    " gate the module to the state that has it (training).",
                )
            reads = reads[: len(reads) - len(absent)]
        for ib in missing:
            if ib not in absent:
                branchs[ib] = inputs[0]
        return reads

    def named_forward(
        self, *inputs: torch.Tensor, attributes: list[list[Attribute]] | None = None
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if len(inputs) > 0:
            if self._channels_last:
                # Once, as the graph is entered: cuDNN hands a channels-last input's output back in that layout.
                inputs = tuple(_channels_last(tensor) for tensor in inputs)
            branchs: dict[str, torch.Tensor] = {}
            attribute_branchs: dict[str, list[Attribute]] = {}
            for i, sinput in enumerate(inputs):
                branchs[str(i)] = sinput
                if attributes is not None and i < len(attributes) and attributes[i] is not None:
                    attribute_branchs[str(i)] = attributes[i]

            out = inputs[0]
            tmp: list[int | str] = []
            last_read = {
                ib: at
                for at, name in enumerate(self.keys())
                if self._runs(name)
                for ib in self._modulesArgs[name].in_branch
            }
            for at, (name, module) in enumerate(self.items()):
                # A branch that no module from here on reads is let go, so its memory is free for the next ones.
                branchs = {ib: value for ib, value in branchs.items() if last_read.get(ib, -1) >= at}
                # Reset per module: ``tmp`` tracks out_branches a nested sibling already filled via
                # inner-match. Kept across siblings, a later sibling's output would be silently dropped.
                tmp = []
                if self._runs(name):
                    requires_grad = self._modulesArgs[name].requires_grad
                    if requires_grad is not None and module:
                        module.requires_grad_(requires_grad)
                    target_gpu = self._modulesArgs[name].gpu
                    reads = self._resolve_reads(name, module, branchs, inputs)
                    # A module that reads its inputs where the loader holds them (``reads_on_host``), writing nothing
                    # into them, takes to its device the parts it needs: a session's image, shown click after click.
                    # Any other reads a case the loader left unread (``OnDemand``) whole, once.
                    for ib in () if getattr(module, "reads_on_host", False) else reads:
                        if not isinstance(module, ModuleArgsDict):
                            branchs[ib] = held(branchs[ib])
                        if target_gpu != "cpu" and str(branchs[ib].device) != f"cuda:{target_gpu}":
                            branchs[ib] = branchs[ib].to(
                                int(target_gpu),
                                non_blocking=branchs[ib].device.type == "cpu",
                            )

                    if self._modulesArgs[name].isCheckpoint:
                        out = cast(
                            torch.Tensor,
                            checkpoint(
                                module,
                                *[branchs[i] for i in reads],
                                use_reentrant=False,
                            ),
                        )
                        for ob in self._modulesArgs[name].out_branch:
                            branchs[ob] = out
                        yield name, out
                    else:
                        if isinstance(module, ModuleArgsDict):
                            for k, out in module.named_forward(
                                *[branchs[i] for i in reads],
                                attributes=(
                                    [attribute_branchs.get(i, [Attribute()]) for i in reads]
                                    if attribute_branchs
                                    else None
                                ),
                            ):
                                for ob in self._modulesArgs[name].out_branch:
                                    if ob in module._modulesArgs[strip_accumulated(k.split(".")[0])].out_branch:
                                        tmp.append(ob)
                                        branchs[ob] = out
                                yield name + "." + k, out
                            for ob in self._modulesArgs[name].out_branch:
                                if ob not in tmp:
                                    branchs[ob] = out
                        elif isinstance(module, torch.nn.Module):
                            if getattr(module, "accepts_attributes", False):
                                out = module(
                                    *[branchs[i] for i in reads],
                                    attributes=[attribute_branchs.get(i, [Attribute()]) for i in reads],
                                )
                            else:
                                out = module(*[branchs[i] for i in reads])
                            for ob in self._modulesArgs[name].out_branch:
                                branchs[ob] = out
                            yield name, out
            del branchs

    def forward(self, *input: torch.Tensor) -> torch.Tensor:
        _v: torch.Tensor | tuple[torch.Tensor, ...] = input
        for _, _v in self.named_forward(*input):
            pass
        return cast(torch.Tensor, _v)

    def graph_parameters(self, pretrained: bool = False) -> Iterator[tuple[str, torch.nn.parameter.Parameter]]:
        """The routed graph's trainable parameters, named by dotted module path, honoring the graph
        metadata where ``named_parameters`` does not: a module gated off by ``training=False`` is
        skipped, and ``pretrained=True`` keeps only the modules declared ``pretrained=False``."""
        for name, module_args in self._modulesArgs.items():
            module = self._modules[name]
            if isinstance(module, ModuleArgsDict):
                for k, v in module.graph_parameters(pretrained=pretrained):
                    yield name + "." + k, v
            elif isinstance(module, torch.nn.Module):
                if not pretrained or not module_args.pretrained:
                    if module_args.training is None or module_args.training:
                        for k, v in module.named_parameters():
                            yield name + "." + k, v

    def named_module_args_dict(self) -> Iterator[tuple[str, torch.nn.Module | None, ModuleArgs]]:
        for name, module in self._modules.items():
            yield name, module, self._modulesArgs[name]
            if isinstance(module, ModuleArgsDict):
                for k, v, u in module.named_module_args_dict():
                    yield name + "." + k, v, u

    def _requires_grad(self, keys: Iterable[str]) -> None:
        """Set the flags the graph declares, up to the last module ``keys`` names, each layer or patch of one."""
        remaining = {strip_accumulated(key) for key in keys}
        for name, module, args in self.named_module_args_dict():
            requires_grad = args.requires_grad
            if requires_grad is not None and module is not None:
                module.requires_grad_(requires_grad)
            if name in remaining:
                remaining.remove(name)
                if not remaining:
                    break

    def _trace_downsampling(self, seeds: list[list[int]], seen: list[list[int]]) -> list[int]:
        """Propagate the per-axis downsampling factor through the branch register, recording each branch
        value in ``seen``. Parallel branches accumulate from the SAME seed and merge at their ``Add``
        without multiplying. A child that is NOT a routed block is opaque and contributes its flat internal
        product (``_flat_downsampling``).

        ``seeds`` are this block's input factors, one per positional input, and an unwritten branch falls
        back to the first, as ``named_forward`` seeds it. A module downsamples along its FIRST input
        branch; the others only route. Returns the last output's factor.
        """
        branches: dict[str, list[int]] = {str(i): seed for i, seed in enumerate(seeds)}
        default = seeds[0]
        out_f = default
        for name, module in self.items():
            module_args = self._modulesArgs[name]
            in_factors = [branches.get(in_branch, default) for in_branch in module_args.in_branch]
            if isinstance(module, ModuleArgsDict):
                out_f = module._trace_downsampling(in_factors, seen)
            else:
                out_f = [a * b for a, b in zip(in_factors[0], _flat_downsampling(module, len(default)), strict=True)]
            for out_branch in module_args.out_branch:
                branches[out_branch] = out_f
            seen.append(out_f)
        return out_f


class OutputsGroup(list):
    """Container describing one model output and its source modules. It carries the OWNING network, not
    just its measure: criteria are scheduled on the owner's ``_it``, the counter its backward advances,
    which a composite root never steps."""

    def __init__(self, network: "Network") -> None:
        self.layers: dict[str, torch.Tensor] = {}
        self.network = network
        # init_outputs_group only builds groups for networks that own a measure.
        self.measure: Measure = network.measure  # type: ignore[assignment]

    def add_layer(self, name: str, layer: torch.Tensor):
        self.layers[name] = layer

    def is_done(self):
        return len(self) == len(self.layers)

    def clear(self):
        self.layers.clear()


@cache
def _takes_key_and_root(function: Callable) -> tuple[bool, bool]:
    """Whether a function ``Network._apply_network`` runs takes ``key`` and ``root``: a property of the
    function, read once, where every network of every step would otherwise read its signature."""
    parameters = inspect.signature(function).parameters
    return "key" in parameters, "root" in parameters


class Network(ModuleArgsDict, ABC):
    """Base class for KonfAI networks participating in a routed model graph."""

    #: Whether the constructor sets the weights for good (pretrained, or fixed): ``load`` then never draws them again,
    #: at the root of the graph or nested in it.
    owns_initialisation: ClassVar[bool] = False

    def _apply_network(
        self,
        networks: dict[str, "Network"],
        key: str,
        function: Callable,
        *args,
        root: "Network | None" = None,
        **kwargs,
    ) -> dict[str, object]:
        # The first caller in the recursion is the root graph; thread it (and the dotted key) down so a
        # nested network can address the whole graph (a GAN generator's loss on a discriminator module).
        root = root if root is not None else self
        results: dict[str, object] = {}
        for module in self.values():
            if isinstance(module, Network):
                name = module.get_name()
                known = networks.get(name)
                if known is module:
                    # The same object under several module names (a GAN's shared discriminator) runs once.
                    continue
                if known is not None:
                    raise ConfigError(
                        f"Two distinct networks share the name '{name}' in the graph of '{root.get_name()}'.",
                        "The name is the checkpoint key: a collision cannot be saved or resumed "
                        "correctly. Give one of them its own name with set_name().",
                    )
                networks[name] = module
                for k, v in module._apply_network(
                    networks,
                    key + "." + name,
                    function,
                    *args,
                    root=root,
                    **kwargs,
                ).items():
                    results.update({self.get_name() + "." + k: v})
        takes_key, takes_root = _takes_key_and_root(function)
        if takes_key:
            function = partial(function, key=key)
        if takes_root:
            function = partial(function, root=root)

        results[self.get_name()] = function(self, *args, **kwargs)
        return results

    def _function_network(function: Callable):  # type: ignore[misc]
        def new_function(self: Self, *args, **kwargs) -> dict[str, object]:
            return self._apply_network({}, self.get_name(), function, *args, **kwargs)

        return new_function

    def __init__(
        self,
        in_channels: int = 1,
        optimizer: OptimizerLoader | None = None,
        schedulers: dict[str, LRSchedulersLoader] | None = None,
        outputs_criterions: dict[str, TargetCriterionsLoader] | None = None,
        patch: ModelPatch | None = None,
        nb_batch_per_step: int = 1,
        init_type: str = "normal",
        init_gain: float = 0.02,
        dim: int = 3,
        allow_head_resize: bool = False,
    ) -> None:
        super().__init__()
        self.name = self.__class__.__name__
        self.in_channels = in_channels
        self.optimizerLoader = optimizer
        self.optimizer: torch.optim.Optimizer | None = None

        self.lr_schedulers_loader = schedulers
        self.schedulers: dict[torch.optim.lr_scheduler.LRScheduler, int] = {}

        self.outputs_criterions_loader = outputs_criterions
        self.measure: Measure | None = None

        self.patch = patch

        self.nb_batch_per_step = nb_batch_per_step
        self.init_type = init_type
        self.init_gain = init_gain
        self.dim = dim
        #: Opt-in: a checkpoint head whose out-channels mismatch may be re-initialized and overlap-copied.
        self.allow_head_resize = allow_head_resize
        #: Set on the root by ModelLoader when ``Model.pretrained_from`` is declared: a checkpoint-less
        #: load seeds the initialized graph from the external reference.
        self.pretrained_source: PretrainedFrom | None = None
        self._it = 0
        self._nb_lr_update = 0
        #: The compiled graph walk ``get_layers`` reads, set by :meth:`compile_walk`.
        self._walk: Callable[[list[torch.Tensor], tuple[str, ...]], list[tuple[str, torch.Tensor]]] | None = None
        self.outputsGroup: list[OutputsGroup] = []
        #: Set on the root by ModelLoader: the key of its block in the config's ``Model``, its own name when empty.
        self._config_block = ""
        #: The dataset's destination groups the root was bound to, which a criterion added live may read.
        self._group_dest: list[str] = []

    def config_block(self, key: str) -> str:
        """The key, in the config's ``Model``, of the network the root's walk names ``key``: a YAML model is configured
        under its file's name, and its ``name`` may be another."""
        return self._config_block + key.removeprefix(self.get_name()) if self._config_block else key

    @_function_network
    def network_states(self) -> OrderedDict:
        """Per-network flat state, keyed by ``get_name()`` (dotted for nested networks): the
        checkpoint's ``Model`` entry. The decorated call returns ``dict[str, OrderedDict]``."""
        return self.state_dict()

    def state_dict(  # type: ignore[override]
        self, *, destination: OrderedDict | None = None, prefix: str = "", keep_vars: bool = False
    ) -> OrderedDict:
        """This network's own flat state under the torch signature, skipping nested ``Network``
        children: each owns its optimizer/state and is saved under its own ``network_states`` key."""
        if destination is None:
            destination = OrderedDict()
            destination._metadata = OrderedDict()  # type: ignore[attr-defined]
        local_metadata = {"version": self._version}
        if hasattr(destination, "_metadata"):
            # As torch.nn.Module.state_dict records it: version-aware modules read it back at load.
            destination._metadata[prefix[:-1]] = local_metadata  # type: ignore[attr-defined]
        self._save_to_state_dict(destination, prefix, keep_vars)
        for name, module in self._modules.items():
            if module is not None:
                if not isinstance(module, Network):
                    module.state_dict(destination=destination, prefix=prefix + name + ".", keep_vars=keep_vars)
        for hook in self._state_dict_hooks.values():
            hook_result = hook(self, destination, prefix, local_metadata)
            if hook_result is not None:
                destination = hook_result
        return destination

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]):  # type: ignore[override]  # always strict
        missing_keys: list[str] = []
        unexpected_keys: list[str] = []
        error_msgs: list[str] = []

        metadata = getattr(state_dict, "_metadata", None)
        # A plain copy: as a KEY the metadata would be collected as an unexpected key by the strict load.
        state_dict = state_dict.copy()

        def load(module: torch.nn.Module, prefix=""):
            local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
            module._load_from_state_dict(
                state_dict,
                prefix,
                local_metadata,
                True,
                missing_keys,
                unexpected_keys,
                error_msgs,
            )
            for name, child in module._modules.items():
                if child is not None:
                    # As state_dict: a network a network holds loads under its own key, one a plain module holds here.
                    if not (isinstance(child, Network) and isinstance(module, Network)):
                        weight_key = prefix + name + ".weight"
                        if (
                            isinstance(child, (torch.nn.modules.conv._ConvNd, torch.nn.Linear))
                            and weight_key in state_dict
                        ):
                            current_size = child.weight.shape[0]
                            last_size = state_dict[weight_key].shape[0]

                            # Without allow_head_resize the mismatch falls through to the strict load and raises.
                            if current_size != last_size and self.allow_head_resize:
                                _log.warning(
                                    "The size of '%s' has changed from %s to %s: re-initialised and "
                                    "overlap-copied (allow_head_resize).",
                                    prefix + name,
                                    last_size,
                                    current_size,
                                )
                                ModuleArgsDict.init_func(child, self.init_type, self.init_gain)

                                bias_key = prefix + name + ".bias"
                                # Copy the overlap only: slicing both sides by min(current, last) covers a
                                # checkpoint that is smaller as well as one that is larger.
                                overlap = min(current_size, last_size)
                                with torch.no_grad():
                                    child.weight[:overlap] = state_dict[weight_key][:overlap]
                                    if child.bias is not None and bias_key in state_dict:
                                        child.bias[:overlap] = state_dict[bias_key][:overlap]
                                # Skip the normal load for this resized leaf, but keep loading its siblings.
                                continue
                        load(child, prefix + name + ".")  # noqa: F821  (deleted once it has run)

        load(self)
        del load  # it calls itself: a cycle, which holds the checkpoint's tensors until the collector runs

        if len(unexpected_keys) > 0:
            formatted_keys = ", ".join(f'"{k}"' for k in unexpected_keys)
            error_msgs.insert(
                0,
                f"Unexpected key(s) in state_dict: {formatted_keys}.",
            )
        if len(missing_keys) > 0:
            formatted_keys = ", ".join(f'"{k}"' for k in missing_keys)
            error_msgs.insert(
                0,
                f"Missing key(s) in state_dict: {formatted_keys}.",
            )

        if len(error_msgs) > 0:
            formatted_errors = "\n\t".join(error_msgs)
            raise StateMismatchError(
                f"Error(s) in loading state_dict for {self.__class__.__name__}:\n\t{formatted_errors}",
            )

    def graph_apply(self, fn: Callable[[torch.nn.Module], None]) -> None:
        """
        Apply ``fn`` to each non-``Network`` child module and finally to ``self``.

        Nested ``Network`` instances are skipped: each owns its own state, so a fan-out over the graph
        applies ``fn`` per network, never twice through a parent.
        """
        for module in self.children():
            if not isinstance(module, Network):
                module.apply(fn)
        fn(self)

    @_function_network
    def load(
        self,
        state_dict: dict[str, Any],
        init: bool = True,
        ema: bool = False,
        override_lr: float | None = None,
        key: str | None = None,
    ):
        # `checkpoint_save` writes the optimizer/iteration/LR-schedule state under the network's DOTTED path
        # (its get_networks() key, e.g. "Gan.Generator"), which `_apply_network` injects as `key` here.
        state_key = key if key is not None else self.get_name()
        if init and not self.owns_initialisation:
            self.graph_apply(
                partial(
                    ModuleArgsDict.init_func,
                    init_type=self.init_type,
                    init_gain=self.init_gain,
                )
            )
        name = "Model"
        if ema:
            if name + "_EMA" in state_dict:
                name += "_EMA"
        if name in state_dict:
            value = state_dict[name]
            model_state_dict_tmp: dict[str, torch.Tensor] = {}
            if isinstance(value, dict):
                by_name = {k.split(".")[-1]: v for k, v in value.items()}
                # A model made of networks alone holds no weight, and a safetensors file no entry for it.
                if self.get_name() not in by_name and self.state_dict():
                    raise ConfigError(
                        f"The checkpoint holds no weights for the network '{self.get_name()}': "
                        f"its networks are {sorted(value)}.",
                        "A checkpoint entry is keyed by the network's name: the class name of a Python model, "
                        "the 'name' (else the file name) of a YAML model. Load it into the model that wrote it.",
                    )
                model_state_dict_tmp = by_name.get(self.get_name(), {})
            modules_name = self.get_mapping()
            model_state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()

            def remap(path: str) -> str:
                # Segment-aligned: alias 'layer1' must not claim a module 'layer10', and only the leading
                # prefix is rewritten. Of the matches the longest wins: a nested alias 'p.a1' beats 'p'.
                candidates = [(a, b) for a, b in modules_name.items() if path == a or path.startswith(a + ".")]
                if not candidates:
                    return path
                a, b = max(candidates, key=lambda item: len(item[0]))
                return b + path[len(a) :]

            for alias in model_state_dict_tmp.keys():
                prefix = ".".join(alias.split(".")[:-1])
                model_state_dict[remap(prefix) + alias[len(prefix) :]] = model_state_dict_tmp[alias]
            source_metadata = getattr(model_state_dict_tmp, "_metadata", None)
            if source_metadata is not None:
                # Keys are module paths: remapped like the tensors so version-aware modules find their entry.
                model_state_dict._metadata = OrderedDict(  # type: ignore[attr-defined]
                    (remap(path), meta) for path, meta in source_metadata.items()
                )
            self.load_state_dict(model_state_dict)
        elif self.pretrained_source is not None and not ema:
            # A fresh TRAIN carries no checkpoint entry: the declared reference seeds the graph the init
            # above randomized.
            self.pretrained_source.seed(self)
        if f"{state_key}_optimizer_state_dict" in state_dict and self.optimizer:
            self.optimizer.load_state_dict(state_dict[f"{state_key}_optimizer_state_dict"])
        elif f"{state_key}_it" in state_dict and self.optimizer and not ema:  # weights alone start a new training
            _log.warning(
                "Checkpoint '%s' holds no optimizer state: a new optimizer starts at the learning rate of the config,"
                " or of --lr.",
                state_key,
            )
        if f"{state_key}_it" in state_dict:
            _it = state_dict.get(f"{state_key}_it")
            if isinstance(_it, int):
                self._it = _it
        if f"{state_key}_nb_lr_update" in state_dict:
            _nb_lr_update = state_dict.get(f"{state_key}_nb_lr_update")
            if isinstance(_nb_lr_update, int):
                self._nb_lr_update = _nb_lr_update

        restored = self._load_schedule_states(state_dict, state_key)
        if override_lr is not None:
            self.rebase_lr(override_lr)
        else:
            for scheduler in self.schedulers:
                if scheduler not in restored:
                    # No scheduler state: the counter places a step schedule, not a plateau's history.
                    scheduler.last_epoch = self._nb_lr_update
        self.initialized()

    def _named_schedulers(self) -> Iterator[tuple[str, torch.optim.lr_scheduler.LRScheduler]]:
        """Stable occurrence names within this network's ordered scheduler chain."""
        occurrences: dict[str, int] = {}
        for scheduler in self.schedulers:
            name = type(scheduler).__name__
            occurrences[name] = occurrences.get(name, 0) + 1
            occurrence = occurrences[name]
            yield name if occurrence == 1 else f"{name}#{occurrence}", scheduler

    def schedule_states(self) -> dict[str, Any]:
        """This network's scheduler/scaler state, with a distinct identity for each occurrence."""
        states: dict[str, Any] = {
            "schedulers": {name: scheduler.state_dict() for name, scheduler in self._named_schedulers()},
        }
        scaler = getattr(self, "scaler", None)
        if scaler is not None and scaler.is_enabled():
            states["scaler"] = scaler.state_dict()
        return states

    def _load_schedule_states(
        self, state_dict: dict[str, Any], state_key: str
    ) -> set[torch.optim.lr_scheduler.LRScheduler]:
        """Restore the schedulers (and the scaler) saved under ``state_key``; the schedulers restored."""
        states = state_dict.get(f"{state_key}_schedulers_state_dict")
        restored: set[torch.optim.lr_scheduler.LRScheduler] = set()
        if not isinstance(states, dict):
            return restored
        saved = states.get("schedulers", {})
        named = list(self._named_schedulers())
        for name, scheduler in named:
            state = saved.get(name)
            if state is not None:
                scheduler.load_state_dict(state)
                restored.add(scheduler)
        missing = [name for name, scheduler in named if scheduler not in restored]
        if missing:
            _log.warning(
                "Checkpoint '%s' holds no state for scheduler(s) %s: resumed from the update count, "
                "which places a step schedule but not a plateau's history.",
                state_key,
                missing,
            )
        scaler = getattr(self, "scaler", None)
        scaler_state = states.get("scaler")
        if scaler is not None and scaler.is_enabled() and scaler_state:
            scaler.load_state_dict(scaler_state)
        return restored

    def _compute_channels_trace(
        self,
        module: ModuleArgsDict,
        in_channels: int,
        gradient_checkpoints: list[str] | None,
        gpu_checkpoints: list[str] | None,
        name: str | None = None,
        out_channels: int | None = None,
    ) -> tuple[int, int | None]:

        for k1, v1 in module.items():
            if isinstance(v1, ModuleArgsDict):
                for t in module._modulesArgs[k1].out_branch:
                    last = None
                    for k2, _ in v1.items():
                        if t in v1._modulesArgs[k2].out_branch:
                            last = k2
                    if last is not None:
                        v1._modulesArgs[last]._isEnd = True
                    else:
                        v1._modulesArgs[k2]._isEnd = True

        for k, v in module.items():
            in_channels = getattr(v, "in_channels", None) or in_channels
            in_channels = getattr(v, "in_features", None) or in_channels
            key = name + "." + k if name else k

            if gradient_checkpoints:
                if key in gradient_checkpoints:
                    module._modulesArgs[k].isCheckpoint = True

            if gpu_checkpoints:
                if key in gpu_checkpoints:
                    module._modulesArgs[k].isGPU_Checkpoint = True

            module._modulesArgs[k].in_channels = in_channels

            if isinstance(v, ModuleArgsDict):
                in_channels, out_channels = self._compute_channels_trace(
                    v, in_channels, gradient_checkpoints, gpu_checkpoints, key, out_channels
                )

            out_channels = getattr(v, "out_channels", None) or out_channels
            out_channels = getattr(v, "out_features", None) or out_channels

            module._modulesArgs[k].out_channels = out_channels

            in_channels = out_channels if out_channels is not None else in_channels

        return in_channels, out_channels

    def downsampling_factor(self) -> list[int] | None:
        """Per-axis factor the input spatial size must be a multiple of, or ``None`` if the graph never
        downsamples.

        An encoder/decoder graph (U-Net) only reassembles its skip connections when the input divides
        evenly at every level. The factor is traced through the branch register: a strided ``Conv`` or
        ``MaxPool`` or ``AvgPool`` multiplies the branch it writes, ``ConvTranspose``/``Upsample`` pass
        through, and a residual block's strided shortcut counts ONCE: parallel paths merge by their
        per-axis maximum, so a shortcut's ``AvgPool`` beside a strided main path adds nothing. Used to
        size a free (``0``) patch axis to a valid extent (padded up, cropped back after the forward).
        """
        # The graph's spatial rank = the WIDEST strided leaf; strides align to that rank's trailing axes.
        ndim = max((len(s) for s in map(_leaf_spatial_stride, self.modules()) if s is not None), default=0)
        if ndim == 0:
            return None
        seen: list[list[int]] = []
        self._trace_downsampling([[1] * ndim], seen)
        factor = [max((f[axis] for f in seen), default=1) for axis in range(ndim)]
        return factor if any(f > 1 for f in factor) else None

    def convolved_axes(self) -> int:
        """The fewest spatial axes a convolution or a pooling of the network works on, 0 without any."""
        # ponytail: read off the modules, so a forward that calls ``F.conv3d`` itself is not seen
        return min((len(s) for s in map(_leaf_spatial_stride, self.modules()) if s is not None), default=0)

    @_function_network
    def init(self, autocast: bool, state: State, group_dest: list[str], key: str, root: "Network") -> None:
        key = root.config_block(key)
        if self.outputs_criterions_loader:
            self.measure = Measure(key, self.outputs_criterions_loader)
            # Validate the criterion targets against the ROOT graph, where runtime matching also happens:
            # a nested network's loss may address a module that exists only in the root's namespace.
            self.measure.init(root, group_dest)
        if self.patch is not None:
            self.patch.init(f"{konfai_root()}.Model.{key}.Patch")
            combine = self.patch.patch_combine
            if state != State.PREDICTION and getattr(combine, "float16_sums", False):
                raise ConfigError(
                    f"'{type(combine).__name__}' blends the patches of '{key}' in float16, where a gradient overflows:"
                    " a model does not train through it.",
                    "Train with 'patch_combine: Gaussian', and keep this blend for the prediction.",
                )
        if state != State.PREDICTION:
            self.scaler = torch.amp.GradScaler("cuda", enabled=autocast)
            if self.measure is not None:
                self.measure.scaler = self.scaler
            weights = [parameter for _, parameter in self.graph_parameters()]
            if self.optimizerLoader and weights:  # none: a network of constants (MIND) in a model that trains
                self.optimizer = self.optimizerLoader.get_optimizer(key, iter(weights))
                self.optimizer.zero_grad()

            if self.lr_schedulers_loader and self.optimizer:
                for schedulers_classname, schedulers in self.lr_schedulers_loader.items():
                    self.schedulers[schedulers.getschedulers(key, schedulers_classname, self.optimizer)] = (
                        schedulers.nb_step
                    )

    def initialized(self):
        pass

    def _accumulate(self, accumulators: dict[str, Accumulator], i: int, name: str, output_layer: torch.Tensor) -> None:
        """Hand patch ``i`` of an end module's output to that module's accumulator."""
        if self.patch and self._modulesArgs[name]._isEnd:
            if name not in accumulators:
                accumulators[name] = Accumulator(
                    self.patch.get_patch_slices(),
                    self.patch.patch_size,
                    self.patch.patch_combine,
                    sweep_axis=self.patch.get_sweep_axis(),
                    placement=self.patch.placement,
                )
            accumulators[name].add_layer(i, output_layer)

    def named_forward(
        self, *inputs: torch.Tensor, attributes: list[list[Attribute]] | None = None
    ) -> Iterator[tuple[str, torch.Tensor]]:
        if self.patch:
            self.patch.load(list(inputs[0].shape[2:]))
            accumulators: dict[str, Accumulator] = {}

            buffer: list[tuple[str, torch.Tensor]] = []
            for i, patch_input in enumerate(self.patch.disassemble(*inputs)):
                for name, output_layer in super().named_forward(*patch_input, attributes=attributes):
                    yield mark_accumulated(name), output_layer
                    buffer.append((name.split(".")[0], output_layer))
                    if len(buffer) == 2:
                        if buffer[0][0] != buffer[1][0]:
                            self._accumulate(accumulators, i, *buffer[0])
                        buffer.pop(0)
                self._accumulate(accumulators, i, *buffer[0])
                # The leftover entry must not leak into the next patch iteration: the name-transition
                # branch above would re-add patch i's end-module output at index i+1.
                buffer.clear()
            for name, accumulator in accumulators.items():
                yield name, accumulator.assemble()
        else:
            for name, output_layer in super().named_forward(*inputs, attributes=attributes):
                yield name, output_layer

    def compile_walk(self) -> str | None:
        """Compile the graph walk :meth:`get_layers` reads: the tensor path alone, the criteria, the
        clocks and the patch assembly staying eager. Answers ``None`` once compiled, else why the walk
        stays eager: a network cutting its input into patches (a ModelPatch) assembles them in Python
        between modules, and a module reading attributes is handed objects rebuilt for every batch,
        which the compiled walk would recompile on."""
        if any(isinstance(module, Network) and module.patch for module in self.modules()):
            return "a network of the graph declares a ModelPatch"
        if any(getattr(module, "accepts_attributes", False) for module in self.modules()):
            return "a module of the graph reads attributes"
        self._walk = torch.compile(self._requested_outputs)
        return None

    def _requested_outputs(self, inputs: list[torch.Tensor], wanted: tuple[str, ...]) -> list[tuple[str, torch.Tensor]]:
        """The ``wanted`` outputs of one walk, in execution order, the walk left once the last is out."""
        found: list[tuple[str, torch.Tensor]] = []
        left = set(wanted)
        for name, output in self.named_forward(*inputs):
            if name in left:
                found.append((name, output))
                left.discard(name)
                if not left:
                    break
        return found

    def _compiled_walk(self, inputs: list[torch.Tensor], wanted: tuple[str, ...]) -> list[tuple[str, torch.Tensor]]:
        """The compiled walk, or the eager one from the first compilation that fails (no Triton, an operation
        the backend lacks): the run goes on as without ``torch_compile``, and says so once."""
        from torch._dynamo.exc import TorchDynamoException

        try:
            return cast(Callable, self._walk)(inputs, wanted)
        except TorchDynamoException as error:
            warnings.warn(
                f"torch_compile could not compile the model ({type(error).__name__}): it runs uncompiled.",
                KonfAIWarning,
                stacklevel=2,
            )
            self._walk = None
            return self._requested_outputs(inputs, wanted)

    def get_layers(
        self,
        inputs: list[torch.Tensor],
        layers_name: list[str],
        attributes: list[list[Attribute]] | None = None,
    ) -> Iterator[tuple[str, torch.Tensor, PatchIndexed | None]]:
        layers_name = layers_name.copy()
        output_layer_accumulator: dict[str, Accumulator] = {}
        output_layer_patch_indexed: dict[str, PatchIndexed] = {}
        it = 0
        debug = env_flag("KONFAI_DEBUG", False)
        walk = (
            self._compiled_walk(inputs, tuple(layers_name))
            if self._walk is not None and not debug
            else self.named_forward(*inputs, attributes=attributes)
        )
        for name_tmp, output_layer in walk:
            name = strip_accumulated(name_tmp)
            it += 1
            if name in layers_name or name_tmp in layers_name:
                if is_accumulated(name_tmp):
                    if name not in output_layer_patch_indexed:
                        network_name = accumulator_owner(name_tmp)
                        module: torch.nn.Module = self
                        network: Network | None = None
                        if network_name == "":
                            network = self
                        else:
                            for n in name.split("."):
                                module = cast(ModuleArgsDict, module)[n]
                                if isinstance(module, Network) and n == network_name:
                                    network = module
                                    break

                        if network and network.patch:
                            output_layer_patch_indexed[name] = PatchIndexed(network.patch, 0)

                    if name not in output_layer_accumulator:
                        output_layer_accumulator[name] = Accumulator(
                            output_layer_patch_indexed[name].patch.get_patch_slices(0),
                            output_layer_patch_indexed[name].patch.patch_size,
                            output_layer_patch_indexed[name].patch.patch_combine,
                            sweep_axis=output_layer_patch_indexed[name].patch.get_sweep_axis(),
                            placement=output_layer_patch_indexed[name].patch.placement,
                        )

                    if name_tmp in layers_name:
                        output_layer_accumulator[name].add_layer(output_layer_patch_indexed[name].index, output_layer)
                        output_layer_patch_indexed[name].index += 1
                        if output_layer_accumulator[name].is_full():
                            output_layer = output_layer_accumulator[name].assemble()
                            output_layer_accumulator.pop(name)
                            output_layer_patch_indexed.pop(name)
                            layers_name.remove(name_tmp)
                            yield name_tmp, output_layer, None

                if name in layers_name:
                    if is_accumulated(name_tmp):
                        yield name, output_layer, output_layer_patch_indexed[name]
                        output_layer_patch_indexed[name].index += 1
                        if output_layer_patch_indexed[name].is_full():
                            output_layer_patch_indexed.pop(name)
                            layers_name.remove(name)
                    else:
                        layers_name.remove(name)
                        yield name, output_layer, None

            if not len(layers_name):
                break

    def bind(
        self,
        autocast: bool,
        state: State,
        group_dest: list[str],
        gradient_checkpoints: list[str] | None = None,
        gpu_checkpoints: list[str] | None = None,
    ) -> None:
        """Wire the root model to the dataset's destination groups for ``state``: every network's
        criteria and patch, the output groups the measures address, and the channel trace the
        checkpoints are placed on."""
        self.init(autocast, state, group_dest)
        self._group_dest = group_dest
        if state != State.PREDICTION:
            self._refuse_idle({name: network.measure for name, network in self.get_networks().items()})
        self.init_outputs_group()
        self._compute_channels_trace(self, self.in_channels, gradient_checkpoints, gpu_checkpoints)

    def _refuse_idle(self, measures: dict[str, Measure | None]) -> None:
        """Refuse the ``measures`` of the networks under which no weight would change: a graph with no optimizer or no
        loss would run every epoch without a step. The error names the key."""
        block = f"{os.environ.get('KONFAI_ROOT', 'Trainer')}.Model.{self.config_block(self.get_name())}"
        networks = self.get_networks()
        if all(network.optimizer is None for network in networks.values()):
            raise ConfigError(
                f"No optimizer resolved for '{self.get_name()}': nothing would train.",
                f"Give '{block}.optimizer' (for instance "
                "'optimizer: {name: AdamW}'), or remove the key to take the default.",
            )
        losses = [
            networks[name]
            for name, measure in measures.items()
            if measure is not None and any(attr.is_loss for _, attr in measure.criteria())
        ]
        if not losses:
            raise ConfigError(
                f"'{self.get_name()}' attaches no training loss: no criterion has 'is_loss: true', "
                "so no weight would change.",
                f"Declare one under '{block}.outputs_criterions.<output>"
                ".targets_criterions.<target>.criterions_loader.<Criterion>' with 'is_loss: true'.",
            )
        for network in losses:
            if next(network.graph_parameters(), None) is None:
                raise ConfigError(
                    f"'{network.get_name()}' has a training loss and no weight to train.",
                    "Declare the criterion on the network it trains, naming the output by its path in the model.",
                )
        # A network steps on its own losses with its own optimizer (_backward).
        if all(network.optimizer is None for network in losses):
            raise ConfigError(
                f"No network of '{self.get_name()}' holds both an optimizer and a training loss: nothing would train.",
                "Give the optimizer and the 'is_loss: true' criterion to the same network.",
            )

    @_function_network
    def _measure_of(self, config: dict, amended: dict, group_dest: list[str], key: str, root: "Network"):
        """The measure the ``amended`` config, the one bound from, gives this network. A criterion whose own arguments
        are those of ``config``, the one it was built from, is kept: a loss network is not loaded again for a weight."""
        key = root.config_block(key)
        current = [] if self.measure is None else list(self.measure.criteria())
        kept = {
            attr.key: criterion
            for criterion, attr in current
            if CriterionsAttr.own_arguments(value_at(config, attr.key))
            == CriterionsAttr.own_arguments(value_at(amended, attr.key))
        }
        measure = None
        # "None", as the binder writes it for a network without criteria
        if isinstance(value_at(amended, f"{konfai_root()}.Model.{key}.outputs_criterions"), Mapping):
            measure = Measure(key, outputs_criterions_of(key), kept)
        before, after = (
            {criterion for criterion, _ in held if getattr(criterion, "accepts_init", False)}
            for held in (current, measure.criteria() if measure is not None else ())
        )
        for criterion in before ^ after:
            raise ConfigError(
                f"{type(criterion).__name__} adds a module to the network: a run keeps the one it started with."
            )
        if measure is not None:
            measure.init(root, group_dest)
        return measure

    def measures_of(self, config: dict, amended: dict) -> dict[str, Measure | None]:
        """The measure the ``amended`` config of a run gives each network, for :meth:`take_measures`. An amendment that
        leaves nothing to train, or that no criterion can be built from, raises and changes no network."""
        measures = cast(dict[str, Measure | None], self._measure_of(config, amended, self._group_dest))
        self._refuse_idle(measures)
        return measures

    def take_measures(self, measures: dict[str, Measure | None]) -> None:
        """Train on ``measures`` from now on, each continuing the history of the criteria it keeps. A plateau schedule
        whose sum gains or loses one looks for its best again."""
        for name, network in self.get_networks().items():
            previous, network.measure = network.measure, measures[name]
            if network.measure is not None:
                network.measure.scaler = network.scaler
                if previous is None or not network.measure.inherit(previous):
                    for scheduler in network.schedulers:
                        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                            scheduler._reset()
        self.init_outputs_group()

    def init_outputs_group(self):
        self.outputsGroup = []  # built afresh: a model kept across predictions is bound again
        for network in self.get_networks().values():
            if not network.measure:
                continue
            for output_name in network.measure.outputs_criterions.keys():
                outputs_group = OutputsGroup(network)
                outputs_group.append(output_name)
                for targets_group in network.measure.outputs_criterions[output_name].keys():
                    # Each model output a target group names, once: the group completes when every
                    # name it lists has run.
                    for target in targets_group.split(";"):
                        if ":" in target and target.replace(":", ".") not in outputs_group:
                            outputs_group.append(target.replace(":", "."))

                self.outputsGroup.append(outputs_group)

    def forward(  # type: ignore[override]  # the graph consumes a BatchSample, not the block's tensors
        self,
        batch_sample: BatchSample,
        output_layers: list[str] = [],
        clock: SweepClock | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        """The graph walk over ``batch_sample``, its criteria evaluated as their output groups complete.
        ``clock`` charges the criteria to its ``criteria`` phase, apart from the walk."""
        if not len(self.outputsGroup) and not len(output_layers):
            return []

        self.reset_loss()
        try:
            return self._forward(batch_sample, output_layers, clock)
        finally:
            self.release_targets()

    def _forward(
        self, batch_sample: BatchSample, output_layers: list[str], clock: SweepClock | None
    ) -> list[tuple[str, torch.Tensor]]:
        results = []
        measure_output_layers = set()
        for _outputs_group in self.outputsGroup:
            for name in _outputs_group:
                measure_output_layers.add(name)

        for name, layer, patch_indexed in self.get_layers(
            [batch_data_item.tensor for batch_data_item in batch_sample.values() if batch_data_item.is_input],
            list(set(list(measure_output_layers) + output_layers)),
            attributes=[
                batch_data_item.attribute for batch_data_item in batch_sample.values() if batch_data_item.is_input
            ],
        ):
            outputs_group = [outputs_group for outputs_group in self.outputsGroup if name in outputs_group]

            if len(outputs_group) > 0:
                if patch_indexed is None:
                    batch_data_with_attribute = {
                        k: (batch_data_item.tensor, batch_data_item.attribute)
                        for k, batch_data_item in batch_sample.items()
                    }
                    nb = 1
                else:
                    batch_data_with_attribute = {
                        k: (
                            patch_indexed.patch.get_data(batch_data_item.tensor, patch_indexed.index, 0, False),
                            batch_data_item.attribute,
                        )
                        for k, batch_data_item in batch_sample.items()
                    }
                    nb = patch_indexed.patch.get_size(0)

                for output_group in outputs_group:
                    output_group.add_layer(name, layer)
                    if output_group.is_done():
                        batch_data_with_attribute.update(
                            {
                                k.replace(".", ":"): (batch_data_item, [Attribute()])
                                for k, batch_data_item in output_group.layers.items()
                                if k != output_group[0]
                            }
                        )
                        with clock.phase("criteria") if clock is not None else nullcontext():
                            output_group.measure.update(
                                output_group[0],
                                output_group.layers[output_group[0]],
                                batch_data_with_attribute,
                                output_group.network._it,
                                nb,
                                self.training,
                            )
                        output_group.clear()
            if name in output_layers:
                results.append((name, layer))
        return results

    @_function_network
    def reset_loss(self):
        if self.measure:
            self.measure.reset_loss()

    @_function_network
    def release_targets(self):
        if self.measure:
            self.measure.release_targets()

    def backward(self, model: Any) -> dict[str, Any]:
        """Backpropagate the graph, then step its optimizers. None steps before the last backward: a GAN's
        generator goes back through the weights its discriminator would have moved, which a fused step hides
        from torch's own check."""
        pending: list[Network] = []
        result = self._backward(pending)
        for network in pending:
            network._optimizer_step()
        return result

    def _optimizer_step(self) -> None:
        assert self.scaler is not None and self.optimizer is not None  # nosec B101 - checked by _backward
        # Once each: a module routed under two names lists its weights twice.
        parameters = list(dict.fromkeys(p for group in self.optimizer.param_groups for p in group["params"]))
        if dist.is_initialized():
            _average_gradients(parameters)
        if all(parameter.grad is None for parameter in parameters):
            return  # no criterion of this network has started: the scaler refuses a step without a gradient
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

    @_function_network
    def _backward(self, pending: list["Network"], root: "Network"):
        if self.measure:
            if self.scaler and self.optimizer:
                # The flags of a GAN's shared discriminator are the root's, where the criteria name their outputs.
                root._requires_grad(self.measure.outputs_criterions)
                for loss in self.measure.get_loss():
                    self.scaler.scale(loss / self.nb_batch_per_step).backward()

                self._it += 1
                if self._it % self.nb_batch_per_step == 0:
                    pending.append(self)

    @_function_network
    def update_lr(self):
        self._nb_lr_update += 1
        step = 0
        _scheduler = None
        for _scheduler, value in self.schedulers.items():
            if value is None or (self._nb_lr_update >= step and self._nb_lr_update < step + value):
                break
            step += value
        if _scheduler:
            if _scheduler.__class__.__name__ == "ReduceLROnPlateau":
                # The minimized values, not the reported ones: a Dice loss reports the coefficient. Of the criteria the
                # last step computed: none while one just added has no value yet.
                last = self._it - 1
                ready = self.measure if self.measure and not self.measure.filling(1, last) else None
                summed = sorted(attr.name for _, attr in ready.criteria() if attr.runs(last)) if ready else []
                if ready and summed:
                    plateau = cast(Any, _scheduler)
                    if getattr(plateau, "summed", summed) != summed:  # in the state a checkpoint keeps of it
                        plateau._reset()
                    plateau.summed = summed
                    losses = ready.get_last_losses(0)
                    loss = torch.tensor(sum(losses[name] for name in summed), dtype=torch.float64)
                    if dist.is_initialized():
                        # The mean of the ranks': on losses of their own, their rates part, then their weights.
                        loss = loss.to(next(self.parameters()).device) / dist.get_world_size()
                        dist.all_reduce(loss)
                    plateau.step(loss.item())
            else:
                _scheduler.step()

    def rebase_lr(self, new_lr: float) -> None:
        """Set this one network's optimizer LR to ``new_lr`` and rebase its schedulers onto it (base_lrs /
        initial_lr / _last_lr) with last_epoch reset: what a live change and a RESUME with ``--lr`` do."""
        if self.optimizer is not None:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = new_lr
                param_group["initial_lr"] = new_lr
        for scheduler in self.schedulers:
            sched: Any = scheduler
            if hasattr(sched, "base_lrs"):
                sched.base_lrs = [new_lr for _ in sched.base_lrs]
            if hasattr(sched, "initial_lr"):
                sched.initial_lr = new_lr
            sched.last_epoch = 0
            if hasattr(sched, "first_step"):  # PolyLRScheduler's current_step: the new rate is the start of its decay
                sched.first_step = 0
            if hasattr(sched, "_last_lr"):
                sched._last_lr = [new_lr for _ in sched._last_lr]

    @_function_network
    def get_networks(self) -> Self:
        return self

    @staticmethod
    def set_channels_last(module: ModuleArgsDict) -> ModuleArgsDict:
        """Lay the graph's convolution weights out channels-last, and its inputs as they enter. cuDNN
        picks its kernels by layout, and the kernels it picks differ numerically. Off by default."""
        for tensor in (*module.parameters(), *module.buffers()):
            tensor.data = _channels_last(tensor.data)  # a 4-D and a 5-D weight each take their own layout
        for submodule in module.modules():
            if isinstance(submodule, ModuleArgsDict):
                submodule._channels_last = True
        return module

    def get_name(self) -> str:
        return self.name

    def set_name(self, name: str) -> Self:
        self.name = name
        return self

    def set_state(self, state: NetState):
        for module in self.modules():
            if isinstance(module, ModuleArgsDict):
                module._training = state


def _average_gradients(parameters: list[torch.nn.Parameter]) -> None:
    """Average the gradients of a step over the ranks. DDP's reducer does not fit the graph: it starts from the tensors
    ``forward`` returns, and a training graph returns none, or wants every weight in every loss, where a head may have
    no criterion and a criterion may start later."""
    holding = torch.tensor([parameter.grad is not None for parameter in parameters], device=parameters[0].device).int()
    dist.all_reduce(holding)
    alike: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for parameter, ranks in zip(parameters, holding.tolist(), strict=True):
        if ranks:
            if parameter.grad is None:  # this rank's batch gave the weight no gradient, another's did
                parameter.grad = torch.zeros_like(parameter)
            alike.setdefault((parameter.device, parameter.dtype), []).append(parameter.grad)
    for gradients in alike.values():  # in one exchange: one per weight takes 1.2 to 1.3 times as long on two cards
        flat = torch.cat([gradient.flatten() for gradient in gradients]).div_(dist.get_world_size())
        dist.all_reduce(flat)
        for gradient, mean in zip(gradients, flat.split([gradient.numel() for gradient in gradients]), strict=True):
            gradient.copy_(mean.view_as(gradient))


def place_graph(module: ModuleArgsDict, device: int, _counter: list[int] | None = None):
    """Place each module of the routed graph on its GPU, starting at ``device``: a model-parallel
    ``gpu_checkpoints`` split moves the rest of the graph to the next index. A function, not a ``Network``
    method, so no child name is reserved and ``Network.to`` stays torch's."""
    # `_counter` is a single-element box holding the next GPU index, shared by reference through the
    # recursion so model-parallel `isGPU_Checkpoint` splits advance it, fresh at `device` per call.
    if _counter is None:
        _counter = [device]
    for k, v in module.items():
        if module._modulesArgs[k].gpu == "cpu":
            if module._modulesArgs[k].isGPU_Checkpoint:
                _counter[0] += 1
            module._modulesArgs[k].gpu = str(get_device(_counter[0]))
            if isinstance(v, ModuleArgsDict):
                place_graph(v, _counter[0], _counter)
            elif v is not None:
                v.to(get_device(_counter[0]))
    if isinstance(module, Network) and module.optimizer is not None:
        # A parameter's optimizer state goes where the parameter went: a gpu_checkpoints split spreads them.
        for parameter, state in module.optimizer.state.items():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(parameter.device)
    return module


def stock_loader(model: Network) -> bool:
    """Whether ``model`` loads through ``Network.load``: a class that overrides ``load`` owns its format."""
    return getattr(type(model), "load", None) in (Network.load, MinimalModel.load)


def load_checkpoint(
    model: Network, state: dict[str, Any], source: Any, refusal: type[NamedKonfAIError], **options: Any
) -> None:
    """``model.load(state, **options)``, which is silent on a state without weights and bare on one of another
    architecture: both are refused by their ``source``. A model without a parameter loads nothing."""
    named = "The in-memory checkpoint" if isinstance(source, dict) else f"Checkpoint '{source}'"
    if "Model" not in state and stock_loader(model) and any(True for _ in model.parameters()):
        raise refusal(
            f"{named} holds no 'Model' entry (top-level keys: {sorted(map(str, state))[:12]}): not a KonfAI checkpoint,"
            f" so '{model.get_name()}' would keep its constructor weights.",
            "Give a checkpoint a KonfAI TRAIN wrote, or a model class whose 'load' reads this format. "
            "To load EMA weights alone, export their network entries under 'Model'.",
        )
    try:
        model.load(state, **options)
    except StateMismatchError as error:
        raise refusal(
            f"{named} does not fit the model this configuration builds.",
            str(error),
            f"{refusal.TYPE}.Model.{model.config_block(model.get_name())} must declare the architecture the checkpoint"
            " was trained with: the same parameters as in the training Config.yml.",
        ) from error


class MinimalModel(Network):
    """Small wrapper exposing a single network as a full KonfAI model graph.

    The wrapped model arrives fully constructed, possibly carrying pretrained weights, so ``load`` never
    re-initializes: ``init_func`` over every descendant would destroy them. Checkpoint loading is
    unaffected.
    """

    owns_initialisation = True  # the wrapped model arrives constructed, possibly pretrained

    def __init__(
        self,
        model: Network,
        optimizer: OptimizerLoader = OptimizerLoader(),
        schedulers: dict[str, LRSchedulersLoader] | None = None,
        outputs_criterions: dict[str, TargetCriterionsLoader] = {"default": TargetCriterionsLoader()},
        patch: ModelPatch | None = None,
        dim: int = 3,
        nb_batch_per_step=1,
        init_type="normal",
        init_gain=0.02,
        in_channels: int = 1,
    ):
        super().__init__(
            in_channels,
            optimizer,
            schedulers,
            outputs_criterions,
            patch,
            nb_batch_per_step,
            init_type,
            init_gain,
            dim,
        )
        self.add_module("Model", model)
