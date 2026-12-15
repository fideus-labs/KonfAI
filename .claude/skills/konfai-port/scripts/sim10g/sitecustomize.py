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

"""A 10 GB card on a larger, shared one, as KonfAI sizes its work: NVML's and torch's free memory read as a
10240 MiB card holding its 163 MiB idle baseline plus this run's own processes (the session the run was started in).
The allocator's own ceiling is PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction (9.69 GiB, an RTX 3080).
One whole card is simulated: the first of CUDA_VISIBLE_DEVICES, an index (with CUDA_DEVICE_ORDER=PCI_BUS_ID, NVML's
order) or a GPU- UUID."""

import importlib.abc
import importlib.machinery
import os
import sys
from types import SimpleNamespace

TOTAL, BASE = 10240 << 20, 163 << 20

try:
    import pynvml

    _info, _procs = pynvml.nvmlDeviceGetMemoryInfo, pynvml.nvmlDeviceGetComputeRunningProcesses

    def _ours(handle) -> int:
        sid, used = os.getsid(0), 0
        for p in _procs(handle):
            try:
                used += (p.usedGpuMemory or 0) if os.getsid(p.pid) == sid else 0
            except OSError:
                pass
        return used

    def _sim(handle) -> tuple[int, int]:
        """(free, used) of the simulated card, never more free than the real one."""
        used = min(TOTAL, BASE + _ours(handle))
        return max(0, min(_info(handle).free, TOTAL - used)), used

    def nvmlDeviceGetMemoryInfo(handle, *args, **kwargs):
        free, used = _sim(handle)
        return SimpleNamespace(total=TOTAL, used=used, free=free)

    pynvml.nvmlDeviceGetMemoryInfo = nvmlDeviceGetMemoryInfo

    def _patch(memory) -> None:
        real = memory.mem_get_info

        def mem_get_info(device=None):
            real(device)  # opens the context, as the real call does
            pynvml.nvmlInit()
            card = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
            by_uuid = card.startswith("GPU-")
            handle = pynvml.nvmlDeviceGetHandleByUUID(card) if by_uuid else pynvml.nvmlDeviceGetHandleByIndex(int(card))
            return _sim(handle)[0], TOTAL

        memory.mem_get_info = mem_get_info

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "torch.cuda.memory":
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)  # before torch.cuda's `from .memory import *` copies it

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
except ImportError as error:  # no NVML: a process that sizes its work on the card stops rather than see the real one
    reason = str(error)

    class _Refuse(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name == "torch.cuda.memory":
                raise ImportError(f"sim10g cannot simulate a 10 GB card: {reason}")
            return None

    sys.meta_path.insert(0, _Refuse())
