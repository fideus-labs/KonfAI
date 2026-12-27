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


"""The distributed runtime: one process per device, rank pools, thread budgets, the SLURM path."""

import ctypes
import gc
import hashlib
import importlib
import inspect
import multiprocessing.util
import os
import pickle  # nosec B403
import random
import shutil
import socket
import subprocess  # nosec B404
import sys
import tempfile
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

with suppress(ImportError):
    import pynvml
from konfai import (
    cuda_visible_devices,
)
from konfai.utils.budget import (
    MemoryBudget,
    available_cpus,
    format_bytes,
    host_limited,
    host_memory_limit,
    host_out_of_memory,
    node_local_ranks,
    per_rank_budget_bytes,
    set_per_rank_budget,
)
from konfai.utils.clock import StartupClock, restart_startup_clock, startup_clock
from konfai.utils.errors import ConfigError, KonfAIError
from konfai.utils.runtime.environment import ClusterKwargs, get_device, nvml_ready
from konfai.utils.runtime.logging import Log, TensorBoard
from konfai.utils.utils import env_flag, environment_variable

if TYPE_CHECKING:
    from konfai.network.network import Network

_T = TypeVar("_T")
_W = TypeVar("_W", bound="DistributedObject")

_cpu_budget_applied = False
_allocator_bounded = False
_rank_pool: ThreadPoolExecutor | None = None
_rank_pool_share = 0  # the share the pool was sized for
_rank_pool_lock = threading.Lock()


@contextmanager
def preserved_rng() -> Iterator[None]:
    """Snapshot random, numpy and torch's CPU generator, plus every CUDA generator when CUDA is already
    initialized, and put them back on exit. The gate is ``torch.cuda.is_initialized()``, never
    ``is_available()``: reading the CUDA generators must not initialize CUDA."""
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def forget_earlier_workflows() -> None:
    """Forget what an earlier workflow of this process left behind: the DICOM series and OME-Zarr stores
    it memoized (a workflow reads its inputs as they are when it starts, and another tool may have
    rewritten them in place since) and the streaming explanations it gave, which every run gives once."""
    dicom = sys.modules.get("konfai.utils.dicom")  # a process that never read DICOM memoized none
    if dicom is not None:
        dicom.forget_series()
    samples = sys.modules.get("konfai.data.data_manager.samples")  # nor explained a case
    if samples is not None:
        samples.forget_explanations()
    ome_zarr = sys.modules.get("konfai.utils.ome_zarr")
    if ome_zarr is not None:
        ome_zarr.clear_ome_zarr_cache()


#: The longest temporary directory the run's sockets fit under: an AF_UNIX path holds 107 bytes, and Python's
#: forkserver (the DataLoader workers') and torch's shared-memory manager put theirs about 40 bytes below it.
SOCKET_TMPDIR_MAX = 64


#: This process's short link, per temporary directory it stands for: multiprocessing names its own temporary directory
#: through it once for the process, so the link lives until the process ends.
_SOCKET_LINKS: dict[str, str] = {}


@contextmanager
def short_socket_tmpdir() -> Iterator[None]:
    """``TMPDIR`` for the run, a short link to the temporary directory when that one is too long for a socket path
    (:data:`SOCKET_TMPDIR_MAX`): the DataLoader workers and torch's shared-memory manager open their sockets under
    it, and a path past the AF_UNIX limit made the loader hang. The files still land in the directory it links to."""
    target = tempfile.gettempdir()
    if len(target) <= SOCKET_TMPDIR_MAX or os.name != "posix":
        yield
        return
    if target not in _SOCKET_LINKS:
        try:
            home = tempfile.mkdtemp(prefix="konfai-", dir="/tmp")  # nosec B108 - a private directory, for its short path
        except OSError:  # no writable /tmp: the long path stays
            yield
            return
        os.symlink(target, os.path.join(home, "t"))
        # Removed after multiprocessing's own temporary directory (exit priority -100), which it removes through the link.
        multiprocessing.util.Finalize(
            None, shutil.rmtree, args=(home,), kwargs={"ignore_errors": True}, exitpriority=-101
        )
        _SOCKET_LINKS[target] = os.path.join(home, "t")
    try:
        with environment_variable("TMPDIR", _SOCKET_LINKS[target]):
            tempfile.tempdir = None
            yield
    finally:
        tempfile.tempdir = None


def seed_all(seed: int) -> None:
    """Seed random, numpy and torch (``torch.manual_seed`` reaches every CUDA generator too)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def drawn_seed(*key: object) -> int:
    """The seed of ``key``: ``blake2b`` of its parts joined by ``|``, 4 bytes read big-endian. Not ``hash()``:
    string hashing is salted per process."""
    digest = hashlib.blake2b("|".join(str(part) for part in key).encode(), digest_size=4).digest()
    return int.from_bytes(digest, "big")


#: The seed of the case a prediction's forward runs on (:func:`case_seed`), while it runs one case alone.
CASE_SEED: ContextVar[int | None] = ContextVar("case_seed", default=None)


def case_seed() -> int:
    """The seed of the case a prediction's forward runs on, ``drawn_seed(manual_seed, case)`` (``manual_seed`` 0
    when the run sets none): what a model's forward of the app's own seeds its random draws from, so a run replays
    them, and KonfAI Edge, which hands an extension's forward the same seed as its ``seed`` parameter, draws the
    same.

    Raises:
        KonfAIError: outside a prediction's forward, or in a forward running several cases at once."""
    seed = CASE_SEED.get()
    if seed is None:
        raise KonfAIError(
            "Case seed",
            "Only a prediction's forward running one case has a case seed.",
            "A forward drawing from its case's seed runs one case at a time: name the sub-networks it calls under"
            " Model.graphs, as an app's own forward does, or set the Dataset's batch_size to 1.",
        )
    return seed


def cudnn_flags(manual_seed: int | None, benchmark: bool) -> tuple[bool, bool]:
    """cuDNN's ``(benchmark, deterministic)`` for a run. A seed makes it deterministic, so the run replays
    bit for bit, unless the run asks to benchmark: the fastest kernel per shape, and no replay. A run
    without a seed benchmarks either way."""
    seeded = manual_seed is not None
    return not seeded or benchmark, seeded and not benchmark


class DistributedObject(ABC):
    """Base class for the trainer, predictor, evaluator and transformer distributed workflows."""

    #: Whether the ranks talk to each other (DDP, gathers). A workflow whose ranks only share the
    #: work list sets it False and runs without a process group: no rendezvous port, no gloo/NCCL.
    uses_collectives: bool = True

    def __init__(self, name: str) -> None:
        self.dataloader: list[list[DataLoader]]
        self.manual_seed: int | None = None
        #: The seed the run's draws come from when it is not ``manual_seed``: one the workflow drew and
        #: recorded, so that ``manual_seed: <it>`` replays the run. cuDNN's flags follow ``manual_seed``.
        self.drawn_seed: int | None = None
        #: Whether cuDNN benchmarks its kernels under ``manual_seed`` too (:func:`cudnn_flags`).
        self.cudnn_benchmark = False
        self.name = name
        self.size = 1
        #: The launcher's clock, handed over before the ranks start; rank 0 reports it.
        self.startup_clock: StartupClock | None = None
        #: The memory budget the launcher resolved for the ranks it spawns, handed over as the clock is.
        self.launch_budget: MemoryBudget | None = None

    @property
    def run_seed(self) -> int | None:
        """What the run seeds its draws with: ``manual_seed``, else the seed the workflow drew."""
        return self.manual_seed if self.manual_seed is not None else self.drawn_seed

    @abstractmethod
    def setup(self, world_size: int):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, value, traceback):
        cleanup()

    @abstractmethod
    def run_process(
        self,
        world_size: int,
        global_rank: int,
        local_rank: int,
        dataloaders: list[DataLoader],
    ):
        pass

    @staticmethod
    def get_measure(
        world_size: int,
        global_rank: int,
        gpu: int,
        models: dict[str, "Network"],
        n: int,
        sync: bool = True,
    ) -> dict[str, tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]]:
        """Per network, its loss and metric tables: criterion -> (weight, reported value, minimized value),
        each value the mean over every rank's patches (``Measure.format_totals``)."""
        data: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for label, model in models.items():
            for name, network in model.get_networks().items():
                if network.measure is not None:
                    data[f"{name}{label}"] = (
                        network.measure.format_totals(True, n),
                        network.measure.format_totals(False, n),
                    )
        # `sync=False` skips the cross-rank all_gather: prediction shards have unequal batch counts, and a
        # per-batch collective would hang.
        outputs: list[Any] = synchronize_data(world_size, gpu, data) if sync else [data]
        result: dict[str, tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]] = {}
        if global_rank == 0:
            totals: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
            for output in outputs:
                for k, tables in output.items():
                    for table, entries in zip(totals.setdefault(k, ({}, {})), tables, strict=True):
                        for u, (weight, values, losses) in entries.items():
                            weight, summed_values, summed_losses = table.get(u, (weight, (0.0, 0), (0.0, 0)))
                            table[u] = (weight, _add(summed_values, values), _add(summed_losses, losses))
            result = {k: (_means(losses), _means(metrics)) for k, (losses, metrics) in totals.items()}
        return result

    def outputs(self) -> list[Path]:
        """Where a finished run left what it wrote, which the CLI names once the run ends; empty for a
        run that reports it itself."""
        return []

    @property
    def world_size(self) -> int:
        """How many ranks ``setup`` sharded the run over: one dataloader list per rank."""
        return len(self.dataloader)

    def rank_dataloaders(self, global_rank: int) -> "list[DataLoader]":
        return self.dataloader[global_rank]

    def launch_ranks(self, world_size: int) -> None:
        """Run the ranks on this machine and return once they all ended: here when a single rank runs
        inline, else one spawned process each."""
        if runs_inline(world_size):
            self(0)
            return
        dataset = getattr(self, "dataset", None)
        if world_size > 1 and dataset is not None and hasattr(dataset, "resolved_budget"):
            # An auto budget measures the node: measured once here, before the ranks hold anything, it is the
            # node's for each of them, where a rank's own measure leaves out what the others hold.
            self.launch_budget = dataset.resolved_budget()
        with tempfile.TemporaryDirectory(prefix="konfai_ranks_") as refusals:
            try:
                mp.spawn(_run_rank, args=(self, refusals), nprocs=world_size)
            except mp.ProcessRaisedException as error:
                refusal = _kept_refusal(Path(refusals) / f"{error.error_index}.pickle")
                if refusal is None:
                    raise
                raise refusal from error
            except mp.ProcessExitedException as error:
                if error.signal_name != "SIGKILL":
                    raise
                raise KonfAIError(
                    "Runtime",
                    f"Rank {error.error_index} was killed by SIGKILL, the signal the kernel's out-of-memory killer"
                    " sends: the run most likely ran out of RAM.",
                    "Give each rank less to hold (fewer ranks or DataLoader workers, a smaller memory_budget);"
                    " the kernel log (dmesg) names an out-of-memory kill.",
                ) from error

    def _bound_chunk_cache(self, world_size: int) -> None:
        """Bound the decoded-chunk cache by this rank's share of the memory budget. Set on the rank: a
        bound set by the launcher is a module global a spawned child never sees."""
        from konfai.utils.ome_zarr import bound_chunk_cache

        dataset = getattr(self, "dataset", None)
        if dataset is not None and hasattr(dataset, "resolved_budget"):
            budget = self.launch_budget or dataset.resolved_budget()
            # work_bytes and not per_rank_bytes: the resident interpreter and libraries are already paid.
            set_per_rank_budget(budget.work_bytes(node_local_ranks(world_size)))
            bound_chunk_cache()

    def _bound_allocator(self) -> None:
        """Keep a freed volume out of this rank's heap. Set on the rank, for the same reason the chunk
        cache is: a threshold the launcher sets is a process setting a spawned child never sees."""
        dataset = getattr(self, "dataset", None)
        scales = getattr(dataset, "allocation_scales", None)
        if scales is not None:
            bound_allocator_growth(*scales())

    def __call__(self, rank: int | None = None) -> None:
        world_size = self.world_size
        # A single rank has nobody to talk to. Its gloo threads also outlived the run on macOS, where the
        # process then died in SimpleITK's static destructors at exit (SIGSEGV after a finished run).
        process_group = self.uses_collectives and world_size > 1
        global_rank, local_rank = setup_gpu(world_size, rank, process_group=process_group)
        if global_rank is None or local_rank is None:
            return
        apply_cpu_thread_budget(world_size)
        self._bound_chunk_cache(world_size)
        self._bound_allocator()
        from konfai.utils.dataset.decompressed import run_scope

        on_cuda = get_device(local_rank) == local_rank
        # A rank on the host is held to its budget as a device holds one: past it, an allocation fails and the
        # rank is refused by name, where the kernel would end it without a word.
        limit = host_memory_limit(None if on_cuda else per_rank_budget_bytes(), torch.get_num_threads() + itk_threads())
        # The launcher's scope when it has one; a cluster task has none, and scopes its loader workers here.
        with run_scope(), Log(self.name, global_rank), limit:
            if nvml_ready():
                pynvml.nvmlInit()
            if self.run_seed is not None:
                seed_all((self.run_seed * world_size + global_rank) % 2**32)
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = cudnn_flags(
                self.manual_seed, self.cudnn_benchmark
            )
            dataloaders = self.rank_dataloaders(global_rank)
            if on_cuda:
                torch.cuda.set_device(local_rank)
            if global_rank == 0 and self.startup_clock is not None and (startup := self.startup_clock.report()):
                print(startup)
            try:
                self.run_process(world_size, global_rank, local_rank, dataloaders)
            except (RuntimeError, MemoryError) as error:
                limited = host_limited()
                if limited is None or not (isinstance(error, torch.cuda.OutOfMemoryError) or host_out_of_memory(error)):
                    raise
                raise KonfAIError(
                    "Runtime",
                    f"Rank {global_rank} needed more memory than its budget leaves it on the host (the process may map"
                    f" {format_bytes(limited)}): {(str(error) or type(error).__name__).splitlines()[0]}",
                    "Free memory on the machine or run on a GPU. A memory_budget declared above what the machine has"
                    " free lets the kernel's out-of-memory killer end the run instead.",
                ) from error
            finally:
                cleanup()
                if nvml_ready():
                    pynvml.nvmlShutdown()


def _run_rank(rank: int, workflow: DistributedObject, refusals: str) -> None:
    """One spawned rank. mp.spawn hands the launcher only the text of a rank's traceback: a designed
    refusal is also kept, pickled, for the launcher to raise as itself."""
    try:
        workflow(rank)
    except KonfAIError as refusal:
        with suppress(Exception), open(Path(refusals) / f"{rank}.pickle", "wb") as file:
            pickle.dump(refusal, file)
        raise


def _kept_refusal(path: Path) -> KonfAIError | None:
    """The refusal a rank kept at PATH, or None when it kept none (or none the launcher can load)."""
    try:
        with open(path, "rb") as file:
            refusal = pickle.load(file)  # nosec B301 - written by this run's own ranks
    except Exception:
        return None
    return refusal if isinstance(refusal, KonfAIError) else None


def run_distributed_app(
    func: Callable[..., _W],
) -> Callable[..., _W]:
    """Wrap a workflow factory so it executes with KonfAI runtime conventions; the wrapper returns
    the workflow it ran. A designed refusal raises ``KonfAIError`` and Ctrl+C ``KeyboardInterrupt``:
    the CLI turns them into a message and an exit status, an in-process caller catches them."""

    sig = inspect.signature(func)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> _W:
        from konfai.api import _ACTIVE, _busy  # lazy: the API imports this module

        if not _ACTIVE.acquire(blocking=False):  # the API's workflow lock, held for the run
            raise _busy(f"{func.__name__}()")
        try:
            return run(*args, **kwargs)
        finally:
            _ACTIVE.release()

    def run(*args: Any, **kwargs: Any) -> _W:
        params = sig.parameters
        # A kwarg the entrypoint does not declare is refused. Tolerated beside the signature: the cluster
        # kwargs (read from the raw kwargs below) and 'command', which only the TRAIN/RESUME entrypoint declares.
        unknown = set(kwargs) - set(params) - {"name", "memory", "num_nodes", "time_limit", "cpus_per_task", "command"}
        if unknown:
            raise ConfigError(
                f"{func.__name__}() does not accept {sorted(unknown)}.",
                f"It accepts {sorted(params)}; a cluster submission adds"
                " name/memory/num_nodes/time_limit/cpus_per_task.",
            )
        kwargs_fun = {k: v for k, v in kwargs.items() if k in params}

        bound = sig.bind_partial(*args, **kwargs_fun)
        bound.apply_defaults()
        # The cluster CLI always passes --name and the workflow signatures never declare it.
        is_cluster = "name" in kwargs
        # Build-time sizing runs before the spawn where world_size exists: the per-node rank count is
        # published in the environment for the build and restored after.
        local_ranks = len(list(bound.arguments.get("gpu") or [])) or int(bound.arguments.get("cpu") or 1)
        with environment_variable("KONFAI_LOCAL_RANKS", str(max(1, local_ranks))):
            forget_earlier_workflows()
            with restart_startup_clock().phase("build"):
                workflow = func(*args, **kwargs_fun)
            execute_distributed_object(
                workflow,
                gpu=bound.arguments.get("gpu", []),
                cpu=bound.arguments.get("cpu", 1),
                overwrite=bool(bound.arguments.get("overwrite", False)),
                quiet=bool(bound.arguments.get("quiet", False)),
                tensorboard=bool(bound.arguments.get("tensorboard", False)),
                cluster_kwargs=(
                    {
                        "name": kwargs["name"],
                        "memory": kwargs["memory"],
                        "num_nodes": kwargs["num_nodes"],
                        "time_limit": kwargs["time_limit"],
                        "cpus_per_task": kwargs.get("cpus_per_task", 1),
                    }
                    if is_cluster
                    else None
                ),
            )
            return workflow

    return wrapper


def runs_inline(world_size: int) -> bool:
    """Whether the single rank runs here instead of in a spawned child. ``KONFAI_INLINE_SINGLE_RANK``
    is the switch, default on; set it to 0 where the caller outlives the run (an embedded interpreter
    would inherit this process's CUDA context)."""
    if world_size != 1:
        return False
    return env_flag("KONFAI_INLINE_SINGLE_RANK", True)


#: The ``CUDA_VISIBLE_DEVICES`` of the first run given a GPU inline: CUDA keeps those devices in this process.
_inline_gpus: str | None = None


def _gpus_reached(asked: int) -> int:
    """How many of the ``asked`` GPUs ``CUDA_VISIBLE_DEVICES`` names the run's ranks reach. CUDA keeps, in a process,
    the devices of its first use there: that is what a rank run inline has, and not what a spawned one will. A first
    use by the caller, before any run, is not seen: its GPUs are then the ones an inline rank runs on."""
    global _inline_gpus
    if runs_inline(asked):
        if torch.cuda.device_count() < asked:
            return 0  # before CUDA is asked: a GPU this machine has not is none this process keeps
        _inline_gpus = _inline_gpus or os.environ["CUDA_VISIBLE_DEVICES"]
        kept = _inline_gpus == os.environ["CUDA_VISIBLE_DEVICES"]
        return asked if kept and torch.cuda.is_available() else 0
    if torch.cuda.is_initialized():
        count = torch.cuda._device_count_nvml()
        return asked if count < 0 else count  # NVML does not answer: left to the ranks
    return torch.cuda.device_count()


def default_gpus() -> list[int]:
    """The GPUs an app runs on when its caller names none: the visible ones, or none where this torch's CUDA cannot use
    them (a driver too old). CUDA then keeps them in this process, whose inline rank is on the first."""
    global _inline_gpus
    gpus = cuda_visible_devices()
    if not torch.cuda.is_available():
        return []
    _inline_gpus = _inline_gpus or str(gpus[0])
    return gpus


def execute_distributed_object(
    distributed_object: DistributedObject,
    *,
    gpu: list[int] | None = None,
    cpu: int | None = 1,
    overwrite: bool = False,
    quiet: bool = False,
    tensorboard: bool = False,
    cluster_kwargs: ClusterKwargs | None = None,
) -> None:
    """Execute a previously built KonfAI workflow object.

    Parameters
    ----------
    distributed_object : DistributedObject
        Configured workflow returned by a build step.
    gpu : list[int] | None, optional
        GPU ids exposed to the workflow.
    cpu : int | None, optional
        Number of CPU workers when running without GPUs.
    overwrite : bool, optional
        Whether existing outputs may be overwritten.
    quiet : bool, optional
        Whether console output should be reduced.
    tensorboard : bool, optional
        Whether TensorBoard should be started for the workflow.
    cluster_kwargs : dict[str, Any] | None, optional
        Cluster submission parameters used by ``submitit``.
    """
    gpu_ids = [] if gpu is None else list(gpu)
    cpu_workers = 1 if cpu is None else int(cpu)
    if cpu_workers < 1:
        raise ConfigError(f"cpu={cpu!r} is not a rank count.", "Pass cpu=1 or more (the CLI refuses it the same way).")
    if gpu_ids and torch.version.cuda is None and torch.version.hip is None:
        raise ConfigError(
            f"GPU {gpu_ids} was asked for, and this torch ({torch.__version__}) is built without CUDA.",
            "Replace it with a CUDA build (PyPI's Windows wheel has none:"
            " pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128),"
            " or run on CPU without --gpu.",
        )
    if tensorboard and shutil.which("tensorboard") is None:
        raise ConfigError(
            "TensorBoard was asked for (-tb), and no 'tensorboard' executable is on PATH.",
            "Install it with `pip install konfai[tensorboard]`, or run without -tb.",
        )
    if cluster_kwargs is not None and not gpu_ids:
        raise ConfigError(
            "A cluster job runs one rank per GPU of each node, and no GPU was given: it would submit zero tasks.",
            "Pass the GPU ids each node uses, e.g. --gpu 0 1 for two GPUs per node.",
        )
    if cluster_kwargs is not None:
        try:
            import submitit
        except ImportError as error:
            raise ConfigError(
                "A cluster job is submitted with submitit, which is not installed.",
                'Install it with `pip install "konfai[cluster]"`.',
            ) from error

    managed_env = [
        "CUDA_VISIBLE_DEVICES",
        "KONFAI_OVERWRITE",
        "KONFAI_CONFIG_MODE",
        "KONFAI_TENSORBOARD_PORT",
        "KONFAI_MASTER_PORT",
        "KONFAI_VERBOSE",
        "KONFAI_CLUSTER",
    ]
    previous_env = {key: os.environ.get(key) for key in managed_env}
    # The run seeds the process-wide RNGs and sets the cudnn flags; inline, that process is the caller's.
    previous_cudnn = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)

    with preserved_rng(), short_socket_tmpdir():
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join([str(i) for i in gpu_ids if i >= 0])
            # else a rank runs on CPU
            if cluster_kwargs is None and gpu_ids and (here := _gpus_reached(len(gpu_ids))) < len(gpu_ids):
                raise ConfigError(
                    f"GPU {gpu_ids} was asked for, and CUDA finds {here} of them on this machine.",
                    "Name one that `nvidia-smi -L` lists, or run on CPU without --gpu. A process that ran on the CPU or"
                    " on another GPU first keeps to it: start another"
                    # a session sets it: its rank reads the stores of this process
                    + ("." if "KONFAI_INLINE_SINGLE_RANK" in os.environ else ", or set KONFAI_INLINE_SINGLE_RANK=0."),
                )
            os.environ["KONFAI_OVERWRITE"] = str(overwrite)
            os.environ["KONFAI_CONFIG_MODE"] = "Done"
            if tensorboard:
                os.environ["KONFAI_TENSORBOARD_PORT"] = str(find_free_port())
            if "KONFAI_MASTER_PORT" not in os.environ:
                os.environ["KONFAI_MASTER_PORT"] = str(find_free_port())
            os.environ["KONFAI_VERBOSE"] = str(not quiet)

            cluster_config = cluster_kwargs
            if cluster_config is not None:
                os.environ["KONFAI_OVERWRITE"] = "True"
                os.environ["KONFAI_CLUSTER"] = "True"

            clock = startup_clock()
            with distributed_object as configured_object:
                with Log(configured_object.name, 0):
                    if configured_object.run_seed is not None:
                        seed_all(configured_object.run_seed)
                    if cluster_config is not None:
                        with clock.phase("setup"):
                            configured_object.setup(len(gpu_ids) * cluster_config["num_nodes"])
                        clock.launch()
                        configured_object.startup_clock = clock
                        executor = submitit.AutoExecutor(folder="./Cluster/")
                        executor.update_parameters(
                            name=cluster_config["name"],
                            mem_gb=cluster_config["memory"],
                            gpus_per_node=len(gpu_ids),
                            tasks_per_node=len(gpu_ids) // configured_object.size,
                            cpus_per_task=cluster_config["cpus_per_task"],
                            nodes=cluster_config["num_nodes"],
                            timeout_min=cluster_config["time_limit"],
                        )
                        with TensorBoard(configured_object.name):
                            executor.submit(configured_object)
                        return

                    world_size = len(gpu_ids)
                    if world_size == 0:
                        world_size = cpu_workers
                    if os.name == "nt" and world_size > 1 and configured_object.uses_collectives:
                        # setup_gpu opens no process group on Windows.
                        raise ConfigError(
                            f"{world_size} processes need a process group, and KonfAI opens none on Windows:"
                            " each rank would train or score only its own share.",
                            "Run with one process on Windows (--cpu 1, or a single --gpu).",
                        )
                    if not quiet:
                        # One line naming the resolved devices: omitting --gpu runs on CPU.
                        device_line = (
                            "cuda:" + ",".join(str(i) for i in gpu_ids)
                            if gpu_ids
                            else f"CPU ({cpu_workers} worker{'s' if cpu_workers > 1 else ''})"
                        )
                        print(f"[KonfAI] Running on {device_line}")
                    from konfai.utils.dataset.decompressed import run_scope

                    # The uncompressed twins of compressed entries: shared by the ranks and their loader
                    # workers, removed when the run ends, however it ends.
                    with run_scope():
                        with clock.phase("setup"):
                            configured_object.setup(world_size)
                        # Share tensors through shared-memory files, not one file descriptor per tensor (Linux's
                        # default), or a worker pickling a loaded model can exhaust the open-file limit.
                        mp.set_sharing_strategy("file_system")
                        clock.launch()
                        configured_object.startup_clock = clock
                        with TensorBoard(configured_object.name):
                            configured_object.launch_ranks(world_size)
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = previous_cudnn


def _forget_rank_pool() -> None:
    """A forked child inherits the executor's bookkeeping and none of its threads; it builds its own
    on first use."""
    global _rank_pool, _rank_pool_share, _rank_pool_lock
    _rank_pool, _rank_pool_share, _rank_pool_lock = None, 0, threading.Lock()


if hasattr(os, "register_at_fork"):  # POSIX only: a platform without fork inherits nothing to forget
    os.register_at_fork(after_in_child=_forget_rank_pool)


def rank_cpu_share(world_size: int | None = None) -> int:
    """The cores this rank may use: the node's, divided between its local ranks, or exactly
    ``OMP_NUM_THREADS`` when that is set. One number for every consumer (torch, ITK, zarr,
    :func:`rank_pool`). The world size stands in for a launcher that published no ``KONFAI_LOCAL_RANKS``.
    """
    explicit = os.environ.get("OMP_NUM_THREADS")
    if explicit:
        return max(1, int(explicit))
    return max(1, available_cpus() // node_local_ranks(world_size))


def rank_pool() -> ThreadPoolExecutor | None:
    """The rank's shared worker pool, for the host-side GIL-releasing work inside one case. ``None`` at
    a share of one, where the work stays on the calling thread."""
    global _rank_pool, _rank_pool_share
    workers = rank_cpu_share()
    with _rank_pool_lock:
        # A share that changed within the process rebuilds the pool at the new size.
        if _rank_pool is not None and _rank_pool_share != workers:
            _rank_pool.shutdown(wait=False)
            _rank_pool, _rank_pool_share = None, 0
        if workers <= 1:
            return None
        if _rank_pool is None:
            _rank_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="konfai-rank")
            _rank_pool_share = workers
    return _rank_pool


def map_over_rank_pool(work: Callable[[_T], None], items: Sequence[_T]) -> None:
    """Run ``work`` over ``items`` on the rank's pool, in the caller's thread when there is none.
    Every exception is raised, the first one first."""
    pool = rank_pool()
    if pool is None or len(items) < 2:
        for item in items:
            work(item)
        return
    for future in [pool.submit(work, item) for item in items]:
        future.result()


def return_freed_heap() -> None:
    """Hand back the heap a freed volume left behind, on every route that drops one.

    :func:`bound_allocator_growth` keeps a volume out of the heap where the run gives it the room to;
    this returns what got in anyway. One call walks the heap's top and costs nothing when there is
    nothing to give back. A no-op wherever malloc_trim is not glibc's.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def bound_allocator_growth(volume_bytes: int, loop_bytes: int) -> bool:
    """Keep a freed volume out of the heap, so the process is resident for what it HOLDS.

    Reading a case allocates a volume-sized buffer and frees it once the chain has landed its much
    smaller output. glibc raises its own mmap threshold the first time such a block is freed, so
    every later one is served from the heap, which grows to its high-water mark and never shrinks.
    Pinning the threshold also stops that adjustment, which is the growth itself.

    The threshold has to sit ABOVE what the loop allocates over and over and BELOW a volume: a batch
    buffer that crosses it takes a mapping of its own on every step, which is a cost with no matching
    gain (measured at 4 % of a run when an 8 MiB threshold fell under a 10 MiB batch). ``loop_bytes``
    is what one step allocates, ``volume_bytes`` the smallest case a read brings in. No gap between
    them, no pinning: the answer is then to leave glibc alone.

    Applied once per process, and a no-op wherever mallopt is not glibc's. Returns whether it holds.
    """
    global _allocator_bounded
    if _allocator_bounded:
        return True
    threshold = max(2 * loop_bytes, 8 * 1024 * 1024)
    if volume_bytes <= 2 * threshold:
        return False  # no room between the two: leave glibc alone rather than charge the loop
    try:
        ctypes.CDLL("libc.so.6").mallopt(-3, threshold)  # M_MMAP_THRESHOLD
    except (OSError, AttributeError):
        return False
    _allocator_bounded = True
    return True


def apply_cpu_thread_budget(world_size: int | None = None) -> None:
    """Give each rank a bounded share of the machine's cores: torch's intraop pool, ITK's, and zarr's.

    Each of the node's local ranks gets its share of :func:`available_cpus`. Torch's pool is capped at
    12; ITK's takes the share whole; zarr's async concurrency takes a third of it (at least min(cores, 4)).
    An explicit ``OMP_NUM_THREADS`` keeps authority over all of them.

    Applied once per process. On macOS torch's pool keeps its default: ``torch.set_num_threads`` after a
    parallel region can crash libomp with SIGSEGV there.
    """
    global _cpu_budget_applied
    if _cpu_budget_applied:
        return
    explicit = os.environ.get("OMP_NUM_THREADS")
    cores = rank_cpu_share(world_size)
    # The cap is torch's alone: ITK's resampler keeps scaling to the whole share.
    share = int(explicit) if explicit else min(cores, 12)
    itk_share = cores
    if not explicit and sys.platform != "darwin":
        torch.set_num_threads(share)
    try:
        import SimpleITK as sitk

        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(itk_share)
    except ImportError:
        pass
    # A third of the share: a pipelined sweep runs the decode, the assembly and the encode of three
    # regions at once. A share of a few cores keeps them all, up to four.
    concurrency = max(min(cores, 4), cores // 3)
    zarr = sys.modules.get("zarr")
    if zarr is None:  # read as zarr is imported, which a run that opens no store never pays
        os.environ["ZARR_ASYNC__CONCURRENCY"] = str(concurrency)
    elif hasattr(zarr, "config"):  # 2.x has no config object, and no async reader to share the cores with
        zarr.config.set({"async.concurrency": concurrency})
    # Marked applied only once it is: a raise above leaves the next call free to retry.
    _cpu_budget_applied = True


def itk_threads() -> int:
    """The threads ITK starts at every filter (:func:`apply_cpu_thread_budget` sizes them), 0 without SimpleITK."""
    try:
        import SimpleITK as sitk
    except ImportError:
        return 0
    return sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()


@contextmanager
def pin_gloo_to_loopback(local: bool) -> Iterator[None]:
    """Bind gloo to the loopback interface for a rendezvous whose ranks all sit on this host.

    ``local`` says whether the world is that one; off this host gloo's own resolution stands. The
    variable is taken back out of the environment once the group is up, so a later multi-node
    rendezvous or an inheriting child is not pinned to it. An explicit ``GLOO_SOCKET_IFNAME`` keeps
    authority, and a host with no loopback in ``if_nameindex`` is left to gloo's own resolution.
    """
    loopback = None
    if local and not os.environ.get("GLOO_SOCKET_IFNAME"):
        interfaces = {name for _, name in socket.if_nameindex()}
        loopback = next((name for name in ("lo", "lo0") if name in interfaces), None)
    if loopback is not None:
        os.environ["GLOO_SOCKET_IFNAME"] = loopback
    try:
        yield
    finally:
        if loopback is not None:
            os.environ.pop("GLOO_SOCKET_IFNAME", None)


def setup_gpu(world_size: int, rank: int | None = None, process_group: bool = True) -> tuple[int | None, int | None]:
    """Resolve the rank and, with ``process_group``, initialize torch distributed on it."""
    num_nodes = 1
    if rank is None:
        import submitit

        job_env = submitit.JobEnvironment()
        global_rank = job_env.global_rank
        local_rank = job_env.local_rank
        num_nodes = job_env.num_nodes
    else:
        global_rank = rank
        local_rank = rank
    if global_rank >= world_size:
        return None, None
    if os.name == "nt" or not process_group:
        return global_rank, local_rank
    # Its functions take the default group as an argument's default, read when the module is imported. torch imports it
    # with dynamo, during the run: they would then hold the group past ``cleanup``.
    importlib.import_module("torch.distributed.nn.functional")
    try:
        nodelist = os.getenv("SLURM_JOB_NODELIST")
        if nodelist is None:
            raise RuntimeError("SLURM_JOB_NODELIST is not set.")
        scontrol_path = shutil.which("scontrol")
        if scontrol_path is None:
            raise FileNotFoundError("scontrol not found in PATH")
        # `scontrol show hostnames` prints one host per line; the first is the rendezvous master.
        host_name = (
            subprocess.check_output(  # nosec B603
                [scontrol_path, "show", "hostnames", nodelist], text=True, stderr=subprocess.DEVNULL
            )
            .strip()
            .splitlines()[0]
        )
    except Exception as error:
        if num_nodes > 1:
            # localhost would put every node's ranks on a rendezvous of their own, waiting until the timeout.
            raise ConfigError(
                f"This {num_nodes}-node job cannot name its rendezvous host: {error}",
                "Make scontrol reachable on the job's PATH (a container needs the host's Slurm client),"
                " or run on one node.",
            ) from error
        host_name = "localhost"
    port = os.environ.get("KONFAI_MASTER_PORT")
    if not port:
        port = str(find_free_port())
        os.environ["KONFAI_MASTER_PORT"] = port
    if dist.is_nccl_available() and torch.cuda.is_available() and len(cuda_visible_devices()):
        torch.cuda.empty_cache()
        dist.init_process_group(
            backend="nccl",
            rank=global_rank,
            init_method=f"tcp://{host_name}:{port}",
            world_size=world_size,
        )
    else:
        if not dist.is_initialized():
            with pin_gloo_to_loopback(local=host_name == "localhost"):
                dist.init_process_group(
                    backend="gloo",
                    init_method=f"tcp://{host_name}:{port}",
                    rank=global_rank,
                    world_size=world_size,
                )
    return global_rank, local_rank


def find_free_port():
    """Reserve and return an ephemeral TCP port on the current host."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]


def cleanup():
    """Destroy the active torch distributed process group when present.

    A reference cycle the run leaves can keep the gloo process group alive past ``destroy_process_group``: the
    group's threads are then torn down at interpreter exit, where the rank hangs or aborts ("terminate called
    without an active exception"). Collecting first frees the group here, while the interpreter still runs.
    """
    if dist.is_initialized():
        gc.collect()
        dist.destroy_process_group()


def _add(total: tuple[float, int], more: tuple[float, int]) -> tuple[float, int]:
    return total[0] + more[0], total[1] + more[1]


def _ratio(total: tuple[float, int]) -> float:
    return total[0] / total[1] if total[1] else float("nan")


def _means(table: dict[str, Any]) -> dict[str, tuple[float, float, float]]:
    """(weight, reported, minimized) from (weight, reported total, minimized total)."""
    return {u: (weight, _ratio(values), _ratio(losses)) for u, (weight, values, losses) in table.items()}


def synchronize_data(world_size: int, gpu: int, data: Any) -> list[Any]:
    """Gather arbitrary Python objects across ranks when distributed is active."""
    if dist.is_initialized():
        outputs: list[Any] = [None] * world_size
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu)
        dist.all_gather_object(outputs, data)
    else:
        outputs = [data]
    return outputs
