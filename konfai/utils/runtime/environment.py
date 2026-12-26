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


"""The process's environment: workspace state, machine facts, devices, overwrite prompts."""

import atexit
import builtins
import contextlib
import os
import pickle  # nosec B403 - only its error class is named
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, TypedDict
from zipfile import is_zipfile

import psutil
import torch

try:
    import pynvml

    _PYNVML_AVAILABLE = True
except ImportError:
    _PYNVML_AVAILABLE = False
from konfai import (
    cuda_visible_devices,
)
from konfai.utils import State
from konfai.utils.budget import host_limit_beside_files
from konfai.utils.errors import ConfigError, KonfAIError


class ClusterKwargs(TypedDict):
    name: str
    memory: int
    num_nodes: int
    time_limit: int
    cpus_per_task: int


def description(model, model_ema=None, show_memory: bool = True, train: bool = True) -> str:
    """Return a compact human-readable runtime summary for progress bars."""

    def loss_desc(model):
        return (
            "("
            + " ".join(
                [
                    f"{name}({(network.optimizer.param_groups[0]['lr'] if network.optimizer else 0):.6f}) : "
                    + " ".join(
                        f"{k.split(':')[-1]}({w:.2f}) : {v:.6f}"
                        for (k, v), w in zip(
                            network.measure.get_last_values().items(),
                            network.measure.get_last_weights().values(),
                            strict=False,
                        )
                    )
                    for name, network in model.module.get_networks().items()
                    if network.measure is not None
                ]
            )
            + ")"
        )

    model_loss_desc = loss_desc(model)
    result = ""
    if len(model_loss_desc) > 2:
        result += f"Loss {model_loss_desc} "
    if model_ema is not None:
        model_ema_loss_desc = loss_desc(model_ema)
        if len(model_ema_loss_desc) > 2:
            result += f"Loss EMA {model_ema_loss_desc} "
    gpu_str = gpu_info()
    result += gpu_str
    if gpu_str:
        result += " | "
    if show_memory:
        result += get_memory_info()
    return result


def get_cpu_info() -> str:
    """Return current CPU utilization as a short status string."""
    # interval=None is non-blocking (utilization since the previous call).
    return f"CPU ({psutil.cpu_percent(interval=None):.2f} %)"


def get_memory_info() -> str:
    """Return current RAM usage as a short status string."""
    return f"Memory ({psutil.virtual_memory().used / 2**30:.2f}G ({psutil.virtual_memory().percent:.2f} %))"


def get_memory() -> float:
    """Return current RAM usage in GiB."""
    return psutil.virtual_memory().used / 2**30


def _materialized_config(tree: dict, root: str) -> Path:
    """A config TREE (``{root: {...}}``, the tree the YAML file would hold) written as a file under a
    scratch directory of its own; everything downstream sees an ordinary config file."""
    if list(tree) != [root]:
        raise ConfigError(
            f"A config tree for this workflow must hold exactly the '{root}' root"
            f" (found: {sorted(str(key) for key in tree)}).",
            f"Pass the same tree the YAML file would hold: {{'{root}': {{...}}}}.",
        )
    from ruamel.yaml import YAML

    scratch = Path(tempfile.mkdtemp(prefix=f"konfai_{root.lower()}_"))
    register_scratch_config(scratch)
    path = scratch / f"{root}.yml"
    with path.open("w", encoding="utf-8") as file:
        YAML().dump(tree, file)
    return path


#: The scratch config directories this process created and has not released, oldest first. A Python
#: caller's workflow releases its own when it returns; the CLI leaves them to the exit hook.
_SCRATCH_CONFIGS: list[Path] = []


def register_scratch_config(scratch: Path) -> None:
    """A scratch config directory to remove at the workflow's return, or at exit at the latest. The
    file must outlive the run (spawned ranks re-read it)."""
    _SCRATCH_CONFIGS.append(scratch)


def release_scratch_configs(mark: int) -> None:
    """Remove the scratch directories registered since ``mark`` (the registry's length then)."""
    while len(_SCRATCH_CONFIGS) > mark:
        shutil.rmtree(_SCRATCH_CONFIGS.pop(), ignore_errors=True)


atexit.register(release_scratch_configs, 0)


def configure_workflow_environment(
    *,
    config_path: Path | str | dict,
    root: str,
    state: "State | str",
    path_env: dict[str, Path | str] | None = None,
) -> None:
    """Populate the process-wide environment expected by KonfAI workflows.

    Parameters
    ----------
    config_path : Path | str | dict
        YAML configuration file used by the workflow, or the config tree itself as a dict
        (see :func:`_materialized_config`).
    root : str
        Root configuration section, for example ``Trainer`` or ``Predictor``.
    state : State | str
        Runtime state identifier exposed through ``KONFAI_STATE``.
    path_env : dict[str, Path | str] | None, optional
        Additional environment variables, exported as absolute filesystem paths.
    """
    if isinstance(config_path, dict):
        config_path = _materialized_config(config_path, root)
    # a link as itself: what the config names is looked for beside it (konfai.utils.config.beside)
    os.environ["KONFAI_config_file"] = str(Path(config_path).absolute())
    os.environ["KONFAI_ROOT"] = root
    os.environ["KONFAI_STATE"] = str(state)
    for env_name, env_path in (path_env or {}).items():
        os.environ[env_name] = str(Path(env_path).resolve())


def memory_forecast(memory_init: float, i: int, size: int) -> str:
    """Estimate final memory consumption while iterating over a dataset."""
    current_memory = get_memory()
    forecast = memory_init + ((current_memory - memory_init) * size / i) if i > 0 else memory_init
    return f"Memory forecast ({forecast:.2f}G ({forecast / (psutil.virtual_memory().total / 2**30) * 100:.2f} %))"


def nvml_ready() -> bool:
    """Whether NVML answers: a rank initializes it only when torch sees CUDA."""
    return _PYNVML_AVAILABLE and torch.cuda.is_available()


def gpu_info() -> str:
    """Return a compact status line describing visible GPU usage."""
    if not nvml_ready() or len(cuda_visible_devices()) == 0:
        return ""

    devices = [int(i) for i in cuda_visible_devices()]
    device = devices[0]

    if device < pynvml.nvmlDeviceGetCount():
        handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    else:
        return ""
    node_name = f"Node: {os.environ['SLURMD_NODENAME']} " if "SLURMD_NODENAME" in os.environ else ""
    return f"{node_name}GPU({devices}) Memory GPU ({memory.used / 1e9:.2f}G ({memory.used / memory.total * 100:.2f} %))"


def get_gpu_memory(device: int | torch.device) -> float:
    """Return current VRAM usage in GB for one device, or ``0`` on CPU."""
    if not nvml_ready():
        return 0
    if isinstance(device, torch.device):
        if str(device).startswith("cuda:"):
            device = int(str(device).replace("cuda:", ""))
        else:
            return 0
    device = cuda_visible_devices()[device]
    if device < pynvml.nvmlDeviceGetCount():
        handle = pynvml.nvmlDeviceGetHandleByIndex(device)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    else:
        return 0
    return float(memory.used) / (10**9)


class NeedDevice:
    """Mixin for objects that expose a torch device selected at runtime."""

    def __init__(self) -> None:
        super().__init__()
        # ``self.device`` is always set: an object never moved reads as CPU.
        self.device: torch.device = torch.device("cpu")

    def to(self, device: int):
        self.device = get_device(device)


def expandable_cuda_segments() -> None:
    """Let CUDA's caching allocator grow its segments in place (``expandable_segments:True``), in this process and the
    ranks it starts: a window that fits the card's live memory then does not fail on blocks it reserved but cannot
    reuse. Appended to the user's own allocator settings, ``PYTORCH_CUDA_ALLOC_CONF`` or else ``PYTORCH_ALLOC_CONF``
    (the first replaces the second when both are set), and never over an ``expandable_segments`` they set. PyTorch
    reads them when the process first initializes CUDA: a process that already has does not change."""
    alone = "PYTORCH_ALLOC_CONF" in os.environ and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    name = "PYTORCH_ALLOC_CONF" if alone else "PYTORCH_CUDA_ALLOC_CONF"
    settings = os.environ.get(name, "")
    if "expandable_segments" not in settings:
        os.environ[name] = f"{settings},expandable_segments:True" if settings else "expandable_segments:True"


def get_device(device: int):
    """Return a CUDA index or CPU device depending on availability. A run on CPU empties ``CUDA_VISIBLE_DEVICES``,
    which neither ``is_available()`` nor ``device_count()`` follows once this process has used CUDA."""
    on_cpu = os.environ.get("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available()
    return torch.device("cpu") if on_cpu or not 0 <= device < torch.cuda.device_count() else device


def checkpoint_source(entry: str | Path, error: type[KonfAIError]) -> str | Path:
    """A checkpoint named on the command line: an ``https://`` URL as given, else an existing file.

    A missing path or a directory is refused with ``error``; a directory lists the checkpoints it holds.
    """
    if isinstance(entry, str) and entry.startswith("https://"):
        return entry
    path = Path(entry)
    if path.is_dir():
        held = sorted(child.name for child in path.iterdir() if child.name.endswith((".pt", ".safetensors")))
        raise error(
            f"'{entry}' is a directory, not a checkpoint.",
            f"Name one of its checkpoints: {', '.join(held)}." if held else "It holds no '.pt' or '.safetensors' file.",
        )
    if not path.exists():
        raise error(
            f"Checkpoint '{entry}' does not exist (resolved: '{path.resolve()}').",
            "Name a '.pt' or '.safetensors' file, or an https:// URL.",
        )
    return path


def _cut_short(source: str) -> bool:
    """A zip-format checkpoint whose archive lost its end: an interrupted copy or download."""
    try:
        with open(source, "rb") as file:
            return file.read(2) == b"PK" and not is_zipfile(source)
    except OSError:
        return False


def save_weights(checkpoint: dict[str, Any], path: str | Path) -> None:
    """Write the ``Model`` weights of ``checkpoint`` as ``.safetensors``: what inference and a fine-tune read,
    without the pickle of a ``.pt``. Each tensor is named ``Model/<network>/<parameter>``; the run's scalars
    (``epoch``, ``it``, ``loss``) are kept as metadata. The optimizer and scheduler states are not written."""
    from safetensors.torch import save_file

    if "Model" not in checkpoint:
        raise KonfAIError("Checkpoint", f"'{path}': the checkpoint has no 'Model' weights to publish.")
    tensors = {
        # A copy each: safetensors refuses tensors that share storage (a tied weight).
        f"Model/{network}/{key}": value.detach().cpu().contiguous().clone()
        for network, state in checkpoint["Model"].items()
        for key, value in state.items()
    }
    metadata = {key: str(value) for key, value in checkpoint.items() if isinstance(value, int | float | str)}
    save_file(tensors, str(path), metadata=metadata)


def _weight_name(source: str, name: str) -> tuple[str, str]:
    """The network and parameter of a tensor name :func:`save_weights` wrote (``Model/<network>/<parameter>``)."""
    top, _, rest = name.partition("/")
    network, _, key = rest.partition("/")
    if top != "Model" or not network or not key:
        raise KonfAIError(
            "Checkpoint",
            f"'{source}' holds '{name}', not a KonfAI weight name ('Model/<network>/<parameter>').",
            "Write it with 'konfai-apps bundle' or konfai.utils.runtime.save_weights.",
        )
    return network, key


def check_weights(source: str | Path) -> None:
    """Refuse a ``.safetensors`` file that holds anything but KonfAI weights, reading its header only."""
    from safetensors import safe_open

    with safe_open(str(source), "pt") as file:
        for name in file.keys():
            _weight_name(str(source), name)


def _load_weights(source: str, map_location: Any) -> dict[str, Any]:
    """A ``.safetensors`` file :func:`save_weights` wrote, as the ``{"Model": {network: state_dict}}`` it holds."""
    from safetensors.torch import load_file

    # torch.load's None keeps the saved device, which a safetensors file does not record: the CPU.
    device = "cpu" if map_location is None else map_location if isinstance(map_location, int) else str(map_location)
    models: dict[str, dict[str, Any]] = {}
    for name, tensor in load_file(source, device=device).items():
        network, key = _weight_name(source, name)
        models.setdefault(network, {})[key] = tensor
    return {"Model": models}


def safe_torch_load(path_or_url: str | Path, map_location: Any, *, mmap: bool = False) -> Any:
    """Load a checkpoint from a local path or an ``https://`` URL, preferring ``weights_only=True``.

    A local ``.safetensors`` file holds weights only and is read without unpickling (:func:`save_weights`).

    A local (trusted) checkpoint falls back to ``weights_only=False`` when the safe unpickler refuses
    it. A remote ``https://`` checkpoint is untrusted and is loaded with ``weights_only=True`` only.
    ``mmap=True`` maps the tensor storages of a local zip-format checkpoint on demand; release all
    returned tensors before deleting a mapped file on platforms that require it.
    """
    source = str(path_or_url)
    if source.startswith("https://"):
        return torch.hub.load_state_dict_from_url(source, map_location=map_location, weights_only=True)
    if source.endswith(".safetensors"):
        return _load_weights(source, map_location)
    # Windows refuses to replace or delete a mapped file.
    load_options = {"mmap": True} if mmap and sys.platform != "win32" and is_zipfile(source) else {}

    # A mapped checkpoint is the file's, read on demand: beside a rank's host limit, not charged to its budget.
    with host_limit_beside_files(os.path.getsize(source)) if load_options else contextlib.nullcontext():
        try:
            return torch.load(source, map_location=map_location, weights_only=True, **load_options)
        except Exception:
            try:
                return torch.load(source, map_location=map_location, weights_only=False, **load_options)  # nosec B614
            except Exception as exc:
                # Only what says the bytes are no checkpoint, a pickle that will not load or an archive cut short:
                # anything else, the memory running out included, is raised as it is.
                if not (isinstance(exc, pickle.UnpicklingError | EOFError) or _cut_short(source)):
                    raise
                raise KonfAIError(
                    "Checkpoint",
                    f"'{source}' is not a readable checkpoint: {exc}",
                    "Pass a complete .pt written by a KonfAI run: a truncated copy or another file is refused here.",
                ) from exc


def is_interactive_session() -> bool:
    """Return whether KonfAI can safely prompt on stdin/stdout."""
    stdin = getattr(sys, "stdin", None)
    stdout = getattr(sys, "stdout", None)
    # ``stdout`` may be a Log/MinimalLog proxy without ``isatty``: a redirected stream is non-interactive.
    return bool(
        stdin
        and stdout
        and hasattr(stdin, "isatty")
        and hasattr(stdout, "isatty")
        and stdin.isatty()
        and stdout.isatty()
    )


def confirm_overwrite_or_raise(path: Path, label: str, error_cls: type[Exception]) -> None:
    """Ensure an existing output can be overwritten.

    Parameters
    ----------
    path : Path
        Existing path that would be replaced.
    label : str
        Human-readable artifact label used in the prompt and error message.
    error_cls : type[Exception]
        Raised when overwrite is disabled in a non-interactive session or declined by the user.
    """
    if os.environ.get("KONFAI_OVERWRITE") == "True":
        return

    message = f"The {label} '{path}' already exists."
    guidance = "Pass -y/--overwrite to replace it, or remove the existing outputs manually."
    if not is_interactive_session():
        raise error_cls(message, guidance)

    accept = builtins.input(f"{message} Do you want to overwrite it (yes,no) : ").strip().lower()
    if accept != "yes":
        raise error_cls(message, "Overwrite was declined.", guidance)


def clear_directory_except_logs(path: Path) -> None:
    """Remove a run directory's contents but keep its ``log_*.txt`` files: the rank-0 ``Log`` holds
    ``<dir>/log_0.txt`` open before the overwrite branch runs."""
    for child in path.iterdir():
        # Only a regular file is a live log.
        if child.is_file() and not child.is_symlink() and child.name.startswith("log_") and child.suffix == ".txt":
            continue
        # is_dir() follows symlinks: a symlink is unlinked, never rmtree'd through.
        if child.is_symlink() or not child.is_dir():
            child.unlink()
        else:
            shutil.rmtree(child)
