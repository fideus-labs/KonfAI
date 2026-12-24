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


"""Runtime helpers: the workflow environment, logging, and the distributed runtime."""

from konfai.utils import State as State
from konfai.utils.runtime.distributed import DistributedObject as DistributedObject
from konfai.utils.runtime.distributed import apply_cpu_thread_budget as apply_cpu_thread_budget
from konfai.utils.runtime.distributed import bound_allocator_growth as bound_allocator_growth
from konfai.utils.runtime.distributed import case_seed as case_seed
from konfai.utils.runtime.distributed import cleanup as cleanup
from konfai.utils.runtime.distributed import default_gpus as default_gpus
from konfai.utils.runtime.distributed import drawn_seed as drawn_seed
from konfai.utils.runtime.distributed import execute_distributed_object as execute_distributed_object
from konfai.utils.runtime.distributed import find_free_port as find_free_port
from konfai.utils.runtime.distributed import map_over_rank_pool as map_over_rank_pool
from konfai.utils.runtime.distributed import pin_gloo_to_loopback as pin_gloo_to_loopback
from konfai.utils.runtime.distributed import preserved_rng as preserved_rng
from konfai.utils.runtime.distributed import rank_cpu_share as rank_cpu_share
from konfai.utils.runtime.distributed import rank_pool as rank_pool
from konfai.utils.runtime.distributed import return_freed_heap as return_freed_heap
from konfai.utils.runtime.distributed import run_distributed_app as run_distributed_app
from konfai.utils.runtime.distributed import seed_all as seed_all
from konfai.utils.runtime.distributed import setup_gpu as setup_gpu
from konfai.utils.runtime.distributed import synchronize_data as synchronize_data
from konfai.utils.runtime.environment import ClusterKwargs as ClusterKwargs
from konfai.utils.runtime.environment import NeedDevice as NeedDevice
from konfai.utils.runtime.environment import check_weights as check_weights
from konfai.utils.runtime.environment import checkpoint_source as checkpoint_source
from konfai.utils.runtime.environment import clear_directory_except_logs as clear_directory_except_logs
from konfai.utils.runtime.environment import configure_workflow_environment as configure_workflow_environment
from konfai.utils.runtime.environment import confirm_overwrite_or_raise as confirm_overwrite_or_raise
from konfai.utils.runtime.environment import description as description
from konfai.utils.runtime.environment import expandable_cuda_segments as expandable_cuda_segments
from konfai.utils.runtime.environment import get_cpu_info as get_cpu_info
from konfai.utils.runtime.environment import get_device as get_device
from konfai.utils.runtime.environment import get_gpu_memory as get_gpu_memory
from konfai.utils.runtime.environment import get_memory as get_memory
from konfai.utils.runtime.environment import get_memory_info as get_memory_info
from konfai.utils.runtime.environment import gpu_info as gpu_info
from konfai.utils.runtime.environment import is_interactive_session as is_interactive_session
from konfai.utils.runtime.environment import memory_forecast as memory_forecast
from konfai.utils.runtime.environment import safe_torch_load as safe_torch_load
from konfai.utils.runtime.environment import save_weights as save_weights
from konfai.utils.runtime.logging import ANSI_ESCAPE_RE as ANSI_ESCAPE_RE
from konfai.utils.runtime.logging import DataLog as DataLog
from konfai.utils.runtime.logging import Log as Log
from konfai.utils.runtime.logging import MinimalLog as MinimalLog
from konfai.utils.runtime.logging import NullSummaryWriter as NullSummaryWriter
from konfai.utils.runtime.logging import ProgressBar as ProgressBar
from konfai.utils.runtime.logging import TensorBoard as TensorBoard
from konfai.utils.runtime.logging import record as record

__all__ = [
    "ANSI_ESCAPE_RE",
    "ClusterKwargs",
    "DataLog",
    "DistributedObject",
    "Log",
    "MinimalLog",
    "NeedDevice",
    "NullSummaryWriter",
    "ProgressBar",
    "State",
    "TensorBoard",
    "apply_cpu_thread_budget",
    "bound_allocator_growth",
    "case_seed",
    "check_weights",
    "checkpoint_source",
    "cleanup",
    "clear_directory_except_logs",
    "configure_workflow_environment",
    "confirm_overwrite_or_raise",
    "default_gpus",
    "description",
    "drawn_seed",
    "execute_distributed_object",
    "expandable_cuda_segments",
    "find_free_port",
    "get_cpu_info",
    "get_device",
    "get_gpu_memory",
    "get_memory",
    "get_memory_info",
    "gpu_info",
    "is_interactive_session",
    "map_over_rank_pool",
    "memory_forecast",
    "pin_gloo_to_loopback",
    "preserved_rng",
    "rank_cpu_share",
    "rank_pool",
    "record",
    "return_freed_heap",
    "run_distributed_app",
    "safe_torch_load",
    "save_weights",
    "seed_all",
    "setup_gpu",
    "synchronize_data",
]
