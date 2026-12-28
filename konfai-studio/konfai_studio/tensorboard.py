# SPDX-License-Identifier: Apache-2.0
"""TensorBoard integration: lazy per-frame image extraction from a run's event files, and one
lazily-started ``tensorboard`` subprocess per task."""

from __future__ import annotations

import asyncio
import shutil
import socket
import subprocess  # nosec B404
import sys
import time
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from .paths import _jail, _sane_session, _session_dir

router = APIRouter()

_TB_IMAGE_HISTORY = 30  # steps kept per image tag (the slider's range); frames are fetched lazily
_TB_IMAGE_TAGS = 24
_TB_SERVERS: dict[str, dict[str, Any]] = {}  # session -> {proc, port}: one lazily-started TensorBoard per task


def reap_tb_servers() -> None:
    """Terminate the cached TensorBoard subprocesses so they don't outlive the app (shutdown/restart)."""
    for entry in _TB_SERVERS.values():
        proc = entry.get("proc")
        if proc is not None and proc.poll() is None:
            with suppress(Exception):
                proc.terminate()
    _TB_SERVERS.clear()


def _tb_image_dir(session: str, base: str) -> Path | None:
    """The TensorBoard image dir for a run, from its session-relative ``base`` ("<base>/tb", sibling of the
    run's log_0.txt). ``base`` is "Statistics/<run>" (session-root) or "<app_output>-<hash>/Statistics/<run>"
    (isolated app run), so an isolated run's images resolve under its own output subtree. Jailed: ``base``
    may contain '/', never '..'. It is "" until the run writes its log: a run without a base has no images."""
    if not base or ".." in Path(base).parts:
        return None
    one = _jail(_session_dir(session).resolve(), f"{base}/tb")
    return one if one is not None and one.is_dir() else None


@lru_cache(maxsize=8)
def _event_accumulator(tb_dir: Path, first: str) -> Any:
    """One accumulator per run: ``first``, its oldest event file, tells a run from the one that had its folder before."""
    from tensorboard.backend.event_processing.event_accumulator import IMAGES, EventAccumulator

    return EventAccumulator(str(tb_dir), size_guidance={IMAGES: _TB_IMAGE_HISTORY})


def _tb_accumulator(tb_dir: Path) -> Any | None:
    """The accumulator of a run, kept between calls: ``Reload`` reads only what was written since the last."""
    try:
        acc = _event_accumulator(tb_dir, min((file.name for file in tb_dir.iterdir()), default=""))
        acc.Reload()
        return acc
    except Exception:
        # The run was deleted or written again under it: the next call reads the folder afresh.
        _event_accumulator.cache_clear()
        return None


def _tb_previews(session: str, base: str) -> list[dict[str, Any]]:
    """A manifest of a run's TensorBoard image tags: [{label, steps:[…], step}]: the step history per
    output (Training/CT, Validation/MR, …), with NO image bytes (those are fetched per step, lazily, so a
    long history never bloats the payload). Empty if that run has no images yet."""
    tb_dir = _tb_image_dir(session, base)
    if tb_dir is None:
        return []
    acc = _tb_accumulator(tb_dir)
    if acc is None:
        return []
    out: list[dict[str, Any]] = []
    for tag in acc.Tags().get("images", [])[:_TB_IMAGE_TAGS]:
        steps = [image.step for image in acc.Images(tag)]
        if steps:
            out.append({"label": tag, "steps": steps, "step": steps[-1]})
    return out


def _tb_image_bytes(session: str, base: str, tag: str, step: int) -> bytes | None:
    """The encoded PNG for one (base, tag, step) TensorBoard image, or the latest for that tag if the step is
    gone from the kept window."""
    tb_dir = _tb_image_dir(session, base)
    if tb_dir is None:
        return None
    acc = _tb_accumulator(tb_dir)
    if acc is None:
        return None
    try:
        images = acc.Images(tag)
    except KeyError:
        return None
    if not images:
        return None
    for image in images:
        if image.step == step:
            return bytes(image.encoded_image_string)
    return bytes(images[-1].encoded_image_string)


@router.get("/api/previews")
async def previews(session: str = Query("default"), base: str = Query("")) -> dict[str, list[dict[str, Any]]]:
    return {"previews": await asyncio.to_thread(_tb_previews, _sane_session(session), base)}


@router.get("/api/preview_image")
async def preview_image(
    session: str = Query("default"), base: str = Query(""), tag: str = Query(...), step: int = Query(...)
) -> Response:
    """One TensorBoard image montage (PNG) for a (base, tag, step): the lazy per-frame fetch behind the slider."""
    data = await asyncio.to_thread(_tb_image_bytes, _sane_session(session), base, tag, step)
    if data is None:
        raise HTTPException(404, "image not found")
    return Response(content=data, media_type="image/png")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _answers(proc: subprocess.Popen[bytes], port: int, timeout: float = 20.0) -> bool:
    """Whether the server accepts a connection before it exits or ``timeout`` passes.

    Popen returns well before the port listens, and a URL handed over early opens a browser error
    page that only a manual reload clears."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        with suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=0.2):
            return True
        time.sleep(0.1)
    return False


async def _once_ready(server: dict[str, Any]) -> dict[str, Any]:
    if not await asyncio.to_thread(_answers, server["proc"], server["port"]):
        server["proc"].terminate()
        return {"ok": False, "detail": "TensorBoard did not start in time"}
    return {"ok": True, "url": f"http://127.0.0.1:{server['port']}/"}


@router.get("/api/tensorboard")
async def tensorboard_link(session: str = Query("default")) -> dict[str, Any]:
    """Ensure a TensorBoard server is running for the task's Statistics dir and return its URL: the full
    TensorBoard UI (scalars, images, histograms) for every run, alongside Studio's own live feed. One
    server per task, reused while alive, bound to 127.0.0.1 (a remote deployment must proxy the port)."""
    name = _sane_session(session)
    live = _TB_SERVERS.get(name)
    if live and live["proc"].poll() is None:
        return await _once_ready(live)
    # The session root, not Statistics/: TensorBoard recurses, so it surfaces every "*/tb" at any depth: #
    # session-root runs AND isolated app-output runs (<app_output>-<hash>/Statistics/<run>/tb) alike.
    session_root = _session_dir(name)
    if not session_root.is_dir() or not any(session_root.glob("**/tb")):
        return {"ok": False, "detail": "no TensorBoard events yet: run a training first"}
    # Look next to the running interpreter first: the server is launched as a console script, so the env's
    # bin dir may not be on PATH and shutil.which alone would miss it. Not which(path=...): on Windows it
    # searches the working directory first. A Windows console script carries the .exe suffix.
    bin_dir = Path(sys.executable).parent
    sibling = next((path for path in (bin_dir / "tensorboard", bin_dir / "tensorboard.exe") if path.is_file()), None)
    binary = str(sibling) if sibling else shutil.which("tensorboard")
    if not binary:
        return {"ok": False, "detail": "tensorboard is not installed (pip install konfai[tensorboard])"}
    port = _free_port()
    proc = subprocess.Popen(  # nosec B603 - an argv list, no shell: the installed tensorboard
        [binary, "--logdir", str(session_root), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Kept before it answers: a second request waits for this server instead of starting another.
    _TB_SERVERS[name] = {"proc": proc, "port": port}
    return await _once_ready(_TB_SERVERS[name])
