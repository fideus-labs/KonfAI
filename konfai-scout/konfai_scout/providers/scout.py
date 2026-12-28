# SPDX-License-Identifier: Apache-2.0
"""Scout's own model (``provider: scout``): Qwen3.5-9B under an adapter trained to drive Scout, published on Hugging
Face (``VBoussot/Scout``) and served on this machine by vLLM as it was measured (8 bits, a window of 32 k tokens,
greedy). It starts on the GPU this process sees at the first inspection and stops with the process: the inspections
of one run pay for it once, and no image leaves the machine."""

from __future__ import annotations

import ctypes
import os
import shutil
import signal
import subprocess  # nosec B404
import tempfile
import time
import urllib.request
from pathlib import Path

from konfai.utils.runtime.distributed import find_free_port

from .base import ProviderError

ADAPTER = "Qwen3.5-9B"  # the folder of the repository holding the adapter and the chat template it was trained with
BASE = ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")  # the model under it, as it was trained on
VLLM = "0.33.0"  # the server the measures were taken with
FLAGS = (
    *("--quantization", "fp8", "--max-model-len", "32768", "--gpu-memory-utilization", "0.8", "--max-lora-rank", "64"),
    *("--limit-mm-per-prompt", '{"image":40}', "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml"),
)
STARTUP = 3600.0  # seconds a start may take: the model's download, once, on a slow line
# a repository's server, its address and the GPUs it started on, while it runs
_SERVERS: dict[str, tuple[subprocess.Popen, str, str | None]] = {}


def require_vllm() -> None:
    """Refuses where vLLM is not installed: the server of Scout's own model cannot start."""
    if shutil.which("vllm") is None:
        raise ProviderError(
            f"Scout's own model is served by vLLM: install it in an environment of its own "
            f"(`uv tool install vllm=={VLLM}`) so that `vllm` is on the PATH."
        )


def served(repository: str) -> str:
    """The adapter of ``repository`` behind an address of this machine: started at the first call, reused while it
    runs on the GPUs this process sees (one that has stopped, or runs on others, is started again) and stopped with
    this process."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    server, address, started_on = _SERVERS.get(repository, (None, "", None))
    if server is not None and server.poll() is None:
        if started_on == devices:
            return address
        server.terminate()  # asked on other GPUs: it leaves the ones it holds, before another starts
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    if devices == "":
        raise ProviderError("Scout's own model takes a GPU of 24 GB, and this process is given none.")
    require_vllm()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ProviderError(
            "Scout's own model is fetched from Hugging Face: pip install 'konfai-scout[scout]'"
        ) from error
    adapter = Path(snapshot_download(repository, allow_patterns=[f"{ADAPTER}/*"])) / ADAPTER
    port = find_free_port()
    log = tempfile.NamedTemporaryFile("w", prefix="konfai-scout-vllm-", suffix=".log", delete=False)
    print("[Scout] Starting Scout's own model: minutes, and the download of Qwen3.5-9B (19 GB) once.", flush=True)
    server = subprocess.Popen(  # nosec B603 B607
        [
            *("vllm", "serve", BASE[0], "--revision", BASE[1], "--served-model-name", "base", "--host", "127.0.0.1"),
            *("--port", str(port), "--enable-lora", "--lora-modules", f"scout={adapter}"),
            *("--chat-template", str(adapter / "chat_template.jinja"), *FLAGS),
        ],
        # a tool of its own environment: this process's Python (Slicer's, a project's) must not reach it
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")},
        stdout=log,
        stderr=subprocess.STDOUT,
        # It dies with this process, stopped or killed (PR_SET_PDEATHSIG).
        # ponytail: Linux only, and the signal follows the thread that started it; a server inspecting from
        # short-lived threads needs a watchdog instead.
        preexec_fn=lambda: ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM),
    )
    address, deadline = f"http://127.0.0.1:{port}/v1", time.monotonic() + STARTUP
    try:
        while server.poll() is None and time.monotonic() < deadline:
            try:
                urllib.request.urlopen(f"{address}/models", timeout=5).close()  # nosec B310
                _SERVERS[repository] = (server, address, devices)
                return address
            except OSError:
                time.sleep(5)
        how = "stopped while starting" if server.poll() is not None else f"did not answer within {STARTUP:.0f} s"
        tail = " | ".join(Path(log.name).read_text().splitlines()[-5:])
        raise ProviderError(f"vLLM {how} ({log.name}): {tail}")
    except BaseException:  # not left behind: interrupted, stopped or too slow to start
        server.terminate()
        raise
