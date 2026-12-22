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

"""FastAPI server exposing KonfAI Apps as remote asynchronous jobs."""

import asyncio
import hmac
import json
import math
import os
import re
import shutil
import signal
import subprocess  # nosec B404
import sys
import tempfile
import time
import uuid
import zipfile
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field
from functools import wraps
from pathlib import Path
from threading import RLock
from typing import Annotated, Any, TextIO, TypeVar, cast

import konfai
import psutil
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.background import BackgroundTask
from starlette.types import Receive, Scope, Send

from .app_repository import get_app_repository_info
from .cli import REFUSAL_FILE_ENV
from .errors import AppMetadataError, AppRepositoryError
from .interactive import OUTPUT_EVENTS, SESSION_PREDICT_SECONDS, _compressed, ask, session_process, started
from .presets import split_preset
from .remote_options import parse_remote_options, remote_options_to_cli_args

MAX_ACTIVE_JOBS = 32
# Interactive sessions (``/apps/{app}/sessions``): each holds a worker with its model loaded, on one GPU.
MAX_SESSIONS = int(os.environ.get("KONFAI_APPS_MAX_SESSIONS", "4"))
SESSION_IDLE_SECONDS = float(os.environ.get("KONFAI_APPS_SESSION_IDLE_SECONDS", "900"))
SESSION_READY_SECONDS = 3600.0  # the worker resolves the app first: a download

_APPS_CONFIG: dict = {}
if "KONFAI_APPS_CONFIG" in os.environ:
    _APPS_CONFIG = json.loads(os.environ["KONFAI_APPS_CONFIG"])

_APPS: dict[str, list] = _APPS_CONFIG.get("apps", [])

security = HTTPBearer(auto_error=False)


def require_token(credentials: HTTPAuthorizationCredentials | None = Depends(security)):
    """
    Enforce bearer-token authentication when server auth is enabled.

    Parameters
    ----------
    credentials : HTTPAuthorizationCredentials | None, optional
        Parsed authorization header provided by FastAPI.

    Raises
    ------
    HTTPException
        If authentication is required but the request is missing a valid token.
    """
    expected = os.environ.get("KONFAI_API_TOKEN")
    if not expected:
        return

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Missing bearer token")

    if not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(status_code=401, detail="Invalid token")


protected = APIRouter(dependencies=[Depends(require_token)])


def initialize_gpu_semaphores() -> None:
    """Refresh the GPU semaphore registry from the currently visible devices."""
    SERVER_STATE.gpu_semaphores.clear()
    devices_index, _ = konfai.get_available_devices()
    for i in devices_index:
        SERVER_STATE.gpu_semaphores[int(i)] = asyncio.Semaphore(1)


def reset_sse_state() -> None:
    """Reset in-memory SSE accounting used for log streaming admission control."""
    SERVER_STATE.active_sse_global = 0
    SERVER_STATE.active_sse_jobs.clear()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize and clear process-wide server state across FastAPI lifecycles."""
    initialize_gpu_semaphores()
    reset_sse_state()
    SERVER_STATE.loop = asyncio.get_running_loop()
    reaper = asyncio.create_task(_reap_idle_sessions())
    try:
        yield
    finally:
        reaper.cancel()
        for session_id in list(SERVER_STATE.sessions):
            _stop_session(SERVER_STATE.sessions.pop(session_id))
        SERVER_STATE.loop = None
        SERVER_STATE.gpu_semaphores.clear()
        reset_sse_state()


app = FastAPI(lifespan=lifespan)


MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024  # 2GB
MAX_TOTAL_BYTES = 6 * 1024 * 1024 * 1024  # 6GB
MAX_ARCHIVE_MEMBERS = 1_000_000
MAX_DATASET_BYTES = 64 * 1024 * 1024 * 1024  # 64GB, overridden by KONFAI_APPS_MAX_DATASET_BYTES

_T = TypeVar("_T")


# Form fields naming a config file the job installs in its workspace (the job's working directory).
#: Where a job's designed refusal lands, in its run directory (``REFUSAL_FILE_ENV``).
_REFUSAL_FILE = "refusal.json"

_WORKSPACE_FILE_FIELDS = ("prediction_file", "evaluation_file", "uncertainty_file", "config_file")
# Comma-separated form fields whose entries become separate tokens of the job command.
_COMMAND_LIST_FIELDS = ("ensemble_models", "models")


def _check_job_fields(fields: dict) -> None:
    """Refuse (422) a form field that would write outside the job workspace or add an option to the job command."""
    for name in _WORKSPACE_FILE_FIELDS:
        value = fields.get(name)
        if isinstance(value, str) and (Path(value).anchor or ".." in Path(value).parts):
            raise HTTPException(422, f"'{name}' must be a relative path without '..', got '{value}'")
    for name in _COMMAND_LIST_FIELDS:
        value = fields.get(name)
        if isinstance(value, str) and any(x.strip().startswith("-") for x in value.split(",")):
            raise HTTPException(422, f"'{name}' entries must not start with '-', got '{value}'")


def split_into_groups(items: list[_T], groups: str | None) -> list[list[_T]]:
    """Re-split a flat, ordered list into consecutive groups from a size CSV.

    Refused (422) unless the sizes are positive integers adding up to ``len(items)``.
    """
    try:
        sizes = [int(s) for s in (groups or "").split(",")]
    except ValueError:
        sizes = []
    if not sizes or min(sizes) < 1 or sum(sizes) != len(items):
        raise HTTPException(
            422,
            f"Group sizes '{groups}' do not match the {len(items)} uploaded file(s): "
            "send '<name>_groups' as comma-separated positive integers adding up to the file count",
        )
    out: list[list[_T]] = []
    idx = 0
    for size in sizes:
        out.append(list(items[idx : idx + size]))
        idx += size
    return out


def save_upload_groups(
    files: list[UploadFile],
    groups: str | None,
    base: Path,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> list[list[Path]]:
    """Persist uploaded files into one ``g{i}`` subdirectory per declared group."""
    saved: list[list[Path]] = []
    total = 0
    for i, group in enumerate(split_into_groups(files, groups)):
        paths = save_uploads(group, base / f"g{i}", max_file_bytes, max_total_bytes - total)
        saved.append(paths)
        # Charge the real content bytes: a directory-volume path is a directory whose inode st_size is a
        # few dozen bytes, not the extracted store: summing st_size of the paths would let a group of
        # such volumes bypass max_total_bytes for every following group. Walk directories for their files.
        total += sum(f.stat().st_size for p in paths for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())
    return saved


def save_uploads(
    files: list[UploadFile], dst: Path, max_file_bytes: int = MAX_FILE_BYTES, max_total_bytes: int = MAX_TOTAL_BYTES
) -> list[Path]:
    """
    Persist uploaded files into a job workspace while enforcing size limits.

    Parameters
    ----------
    files : list[UploadFile]
        Uploaded files received by FastAPI.
    dst : Path
        Destination directory.
    max_file_bytes : int, optional
        Maximum allowed size per file in bytes.
    max_total_bytes : int, optional
        Maximum allowed aggregate upload size in bytes.

    Returns
    -------
    list[Path]
        Absolute paths of the saved files.

    Raises
    ------
    HTTPException
        If a file or the full upload exceeds the configured limits.
    """
    dst.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    total = 0

    try:
        for f in files:
            if not f.filename:
                continue

            if f.filename.endswith(".konfaidir.zip"):
                # A directory volume (DICOM series / OME-Zarr store) uploaded whole -> re-extract it.
                volume_dir, written = _save_directory_volume(f, dst, max_file_bytes, max_total_bytes - total)
                total += written
                out.append(volume_dir)
                continue

            p = dst / Path(f.filename).name
            if p.exists():
                # Two uploads in the same group can share a basename (e.g. every case named the same);
                # disambiguate instead of silently overwriting, which would drop a case. Order is kept
                # (out is appended in upload order), so the group boundaries still map back correctly.
                base, dot, ext = Path(f.filename).name.partition(".")
                counter = 1
                while p.exists():
                    p = dst / f"{base}_{counter}{dot}{ext}"
                    counter += 1
            written = 0

            try:
                with p.open("wb") as w:
                    while True:
                        chunk = f.file.read(1024 * 1024)
                        if not chunk:
                            break
                        written += len(chunk)
                        total += len(chunk)

                        if written > max_file_bytes:
                            raise HTTPException(413, f"File too large: {f.filename}")
                        if total > max_total_bytes:
                            raise HTTPException(413, "Total upload too large")

                        w.write(chunk)
            except Exception:
                p.unlink(missing_ok=True)
                raise

            out.append(p.resolve())
    except Exception:
        for path in out:
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        raise

    return out


def extract_zip_safely(upload: UploadFile, dest: Path) -> Path:
    """
    Persist an uploaded zip archive and extract its contents under ``dest``.

    Every archive member is validated so its resolved destination stays inside
    ``dest``; absolute paths or ``..`` traversal entries are rejected before any
    extraction happens (zip-slip protection). The archive, each member and the
    total extracted bytes are bounded by ``KONFAI_APPS_MAX_DATASET_BYTES``
    (``MAX_DATASET_BYTES`` when unset), counted while writing.

    Parameters
    ----------
    upload : UploadFile
        Uploaded zip archive.
    dest : Path
        Directory into which the archive is extracted (created if missing).

    Returns
    -------
    Path
        Resolved ``dest`` directory containing the extracted tree.

    Raises
    ------
    HTTPException
        400 if the payload is not a valid zip or contains an unsafe member path,
        413 if it exceeds the dataset bound.
    """
    max_bytes = int(os.environ.get("KONFAI_APPS_MAX_DATASET_BYTES", MAX_DATASET_BYTES))
    hint = f" (limit {max_bytes} bytes, set KONFAI_APPS_MAX_DATASET_BYTES on the server to raise it)"
    dest.mkdir(parents=True, exist_ok=True)
    dest = dest.resolve()

    fd, tmp_name = tempfile.mkstemp(suffix=".zip", dir=dest.parent)
    archive_path = Path(tmp_name)
    try:
        received = 0
        with os.fdopen(fd, "wb") as w:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                received += len(chunk)
                if received > max_bytes:
                    raise HTTPException(413, f"Dataset archive too large{hint}")
                w.write(chunk)

        try:
            _extract_zip_bounded(archive_path, dest, max_bytes, max_bytes, hint)
        except zipfile.BadZipFile as exc:
            raise HTTPException(400, "Uploaded dataset is not a valid zip archive") from exc
    finally:
        archive_path.unlink(missing_ok=True)

    return dest


def _extract_zip_bounded(
    archive_path: Path, dest: Path, max_file_bytes: int, max_total_bytes: int, hint: str = ""
) -> int:
    """Extract every member of ``archive_path`` under ``dest``, streaming each member and enforcing the size
    limits on the EXTRACTED bytes.

    A zip bomb inflates far past its on-wire size, so a limit checked on the compressed upload is no limit at
    all: the guard has to count what actually lands on disk. Every member is zip-slip checked before the first
    write. ``hint`` is appended to a 413 detail. Returns the total number of bytes written.
    """
    dest = dest.resolve()
    extracted = 0
    with zipfile.ZipFile(archive_path) as zf:
        infos = zf.infolist()
        if len(infos) > MAX_ARCHIVE_MEMBERS:
            raise HTTPException(400, "Archive contains too many members")
        targets = [(dest / info.filename).resolve() for info in infos]
        for info, target in zip(infos, targets, strict=True):
            if target != dest and dest not in target.parents:
                raise HTTPException(400, f"Unsafe path in archive: {info.filename}")
        for info, target in zip(infos, targets, strict=True):
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            member_written = 0
            with zf.open(info) as src, target.open("wb") as out:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    member_written += len(chunk)
                    extracted += len(chunk)
                    if member_written > max_file_bytes:
                        raise HTTPException(413, f"File too large in archive: {info.filename}{hint}")
                    if extracted > max_total_bytes:
                        raise HTTPException(413, f"Total upload too large{hint}")
                    out.write(chunk)
    return extracted


def _save_directory_volume(
    upload: UploadFile, dst: Path, max_file_bytes: int, max_total_bytes: int
) -> tuple[Path, int]:
    """Extract a ``<name>.konfaidir.zip`` upload into a single directory volume.

    The client zips a DICOM series / OME-Zarr store whole and marks the filename; here it is
    re-materialised as one directory (``dst/<name>``) so the KonfAI dataset backend reads it as a
    single volume rather than a bag of slices/chunks. Returns the directory and the extracted bytes.
    """
    dir_name = Path(upload.filename).name[: -len(".konfaidir.zip")] if upload.filename else ""
    if not dir_name or "/" in dir_name or "\\" in dir_name:
        raise HTTPException(400, f"Invalid directory-volume name: {upload.filename}")
    dst.mkdir(parents=True, exist_ok=True)
    dst_resolved = dst.resolve()
    target_dir = (dst_resolved / dir_name).resolve()
    # Require a fresh direct child of the group dir. This rejects '.' (target_dir would be dst itself, so
    # extraction overwrites sibling uploads and failure cleanup rmtrees the whole group) and '..'/traversal,
    # and refuses to reuse an existing entry (a name collision that would merge into another upload).
    if target_dir.parent != dst_resolved:
        raise HTTPException(400, f"Unsafe directory-volume name: {upload.filename}")
    if target_dir.exists():
        raise HTTPException(400, f"Directory-volume name collides with an existing upload: {upload.filename}")
    target_dir.mkdir(parents=True)

    fd, tmp_name = tempfile.mkstemp(suffix=".zip", dir=dst)
    archive_path = Path(tmp_name)
    written = 0
    try:
        compressed = 0
        with os.fdopen(fd, "wb") as w:
            while True:
                chunk = upload.file.read(1024 * 1024)
                if not chunk:
                    break
                compressed += len(chunk)
                # Bound the transient temp archive too: a legit store's compressed size never exceeds its
                # extracted size, so capping the download at the extracted budget rejects nothing valid.
                if compressed > max_total_bytes:
                    raise HTTPException(413, "Total upload too large")
                w.write(chunk)
        try:
            written = _extract_zip_bounded(archive_path, target_dir, max_file_bytes, max_total_bytes)
        except zipfile.BadZipFile as exc:
            raise HTTPException(400, f"Uploaded volume is not a valid zip: {upload.filename}") from exc
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise
    finally:
        archive_path.unlink(missing_ok=True)
    return target_dir, written


@dataclass
class Job:
    """
    Represents a single KonfAI job executed on the server.

    A Job encapsulates:
    - its unique identifier (`job_id`)
    - its execution workspace (`run_dir`, `input_dir`, `output_dir`)
    - its lifecycle state (`status`, `error`, `created_at`, `finished_at`)
    - the underlying subprocess (`proc`)
    - GPU scheduling information (`requested_gpus`, `assigned_gpus`)
    - a bounded log queue used for SSE streaming (`log_q`)

    Lifecycle:
        queued   -> waiting (GPU acquisition)
        waiting  -> running
        running  -> done | error | killed

    The job owns a temporary directory which is deleted after completion,
    with a grace period allowing clients to download results.
    """

    job_id: str
    app_name: str
    run_dir: Path
    input_dir: Path
    output_dir: Path
    zip_path: Path
    log_q: asyncio.Queue[str] = field(default_factory=lambda: asyncio.Queue(maxsize=10_000))
    status: str = "queued"  # queued|running|done|error
    error: str | None = None
    #: The error is a designed refusal (a config or input to fix), not a failure of the server.
    refused: bool = False
    #: The cases a refusal set aside among the ``total`` the job was given (a CaseReadError's; none for another).
    cases: list[str] = field(default_factory=list)
    total: int = 0
    proc: subprocess.Popen | None = None

    requested_gpus: list[int] | None = None  # None => auto
    assigned_gpus: list[int] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    #: Set by kill_job on a job that has no process yet (queued, waiting for a GPU): the orchestration
    #: stops before launching it and releases what it had acquired.
    cancelled: bool = False
    #: The result and workspace are kept until this time; a download renews the lease.
    retain_until: float | None = None
    #: Serialize cancellation with process creation and terminal-state publication.
    lifecycle_lock: RLock = field(default_factory=RLock, repr=False, compare=False)
    active_downloads: int = 0
    expired: bool = False


@dataclass
class AppServerState:
    """In-memory state container for the KonfAI app server runtime."""

    jobs: dict[str, Job] = field(default_factory=dict)
    sessions: dict[str, "Session"] = field(default_factory=dict)
    opening_sessions: int = 0  # sessions counted against MAX_SESSIONS while they open
    gpu_semaphores: dict[int, asyncio.Semaphore] = field(default_factory=dict)
    active_sse_global: int = 0
    active_sse_jobs: set[str] = field(default_factory=set)
    active_sse_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    loop: asyncio.AbstractEventLoop | None = None


SERVER_STATE = AppServerState()
JOBS = SERVER_STATE.jobs
GPU_SEM = SERVER_STATE.gpu_semaphores


def active_job_count() -> int:
    """Return the number of jobs currently consuming scheduling capacity."""
    return sum(1 for job in SERVER_STATE.jobs.values() if job.status in {"queued", "waiting", "running"})


def get_job_or_404(job_id: str) -> Job:
    """Return a job from the registry or raise an HTTP 404."""
    job = SERVER_STATE.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Unknown job_id")
    return job


def cleanup_pending_job(job: Job) -> None:
    """Remove a job registry entry and its workspace before background execution starts."""
    SERVER_STATE.jobs.pop(job.job_id, None)
    shutil.rmtree(job.run_dir, ignore_errors=True)


async def acquire_gpus(job: Job, requested: list[int]) -> list[int]:
    """
    Acquire GPU resources for a job.

    Two modes are supported:

    - Auto mode (requested == []):
        The job waits until *any* GPU becomes available.
        The first free GPU semaphore is acquired.

    - Explicit mode (requested = [0, 2, ...]):
        The job waits until *all* specified GPUs are free.
        Semaphores are acquired in sorted order to avoid deadlocks.

    While waiting, the job status is set to "waiting".

    Parameters
    ----------
    job : Job
        The job requesting GPU resources.
    requested : list[int]
        List of requested GPU indices. An empty list means "auto".

    Returns
    -------
    list[int]
        The list of GPU indices that were successfully acquired.

    Raises
    ------
    HTTPException
        If a requested GPU id does not exist.
    """
    if len(requested) == 0:
        job.status = "waiting"
        while True:
            if job.cancelled:
                raise JobCancelled()
            for gid, sem in SERVER_STATE.gpu_semaphores.items():
                if sem.locked() is False:
                    await sem.acquire()
                    return [gid]
            await asyncio.sleep(0.1)

    gpus = sorted({int(x) for x in requested})
    job.status = "waiting"
    for gid in gpus:
        if gid not in SERVER_STATE.gpu_semaphores:
            raise HTTPException(400, f"Unknown GPU id: {gid}")
    acquired: list[int] = []
    for gid in gpus:
        semaphore = SERVER_STATE.gpu_semaphores[gid]
        while True:
            if job.cancelled:
                release_gpus(acquired)  # a cancel while waiting on the second GPU gives the first back
                raise JobCancelled()
            try:
                await asyncio.wait_for(semaphore.acquire(), timeout=0.1)
                break
            except TimeoutError:
                continue
        acquired.append(gid)
    return gpus


class JobCancelled(Exception):
    """The job was killed while it was still waiting for a GPU: nothing to launch."""


RESULT_RETENTION_S = float(os.environ.get("KONFAI_APPS_RESULT_RETENTION", "600"))
"""Seconds a finished job's result and workspace are kept, renewed by every download that starts."""


def release_gpus(gpus: list[int]) -> None:
    """Release previously acquired GPU semaphores for a finished job."""
    for gid in gpus:
        sem = SERVER_STATE.gpu_semaphores.get(gid)
        if sem:
            try:
                sem.release()
            except ValueError:
                pass


MAX_SSE_GLOBAL = 200
SSE_HEARTBEAT_S = 15


async def sse_log_stream(job: Job):
    """
    Server-Sent Events (SSE) generator for streaming job logs.

    This stream is protected by:
    - a global limit on the number of concurrent streams
    - a per-job limit (only one active stream per job_id)
    - a heartbeat (SSE_HEARTBEAT_S) that keeps idle connections alive

    The stream yields:
        data: <log line>\n\n

    During quiet periods a ``: keepalive`` comment is emitted instead of a
    completion marker, so a long-running but silent job is never mistaken for
    a finished one.

    Termination conditions:
    - "__DONE__" log marker
    - "__ERROR__" marker
    - job reaching a terminal status (done/error/killed)
    - client disconnect

    Admission control and cleanup are guaranteed via a lock and a
    try/finally block, ensuring counters remain consistent even on
    client abort.

    Parameters
    ----------
    job : Job
        The job whose logs are streamed.
    """
    # ---- admission control ----
    async with SERVER_STATE.active_sse_lock:
        if SERVER_STATE.active_sse_global >= MAX_SSE_GLOBAL:
            raise HTTPException(429, "Too many log streams")
        if job.job_id in SERVER_STATE.active_sse_jobs:
            raise HTTPException(429, "Log stream already open for this job")
        SERVER_STATE.active_sse_global += 1
        SERVER_STATE.active_sse_jobs.add(job.job_id)

    try:
        yield f"data: [KonfAI-Apps] Remote job {job.job_id} log stream connected\n\n"

        while True:
            try:
                line = await asyncio.wait_for(job.log_q.get(), timeout=SSE_HEARTBEAT_S)
            except TimeoutError:
                # Keep the connection alive during quiet periods without signalling
                # completion. Stop only once the job itself has terminated (guards
                # against a completion marker dropped from a saturated queue).
                yield ": keepalive\n\n"
                if job.status in {"done", "error", "killed"}:
                    break
                continue

            yield f"data: {line.strip()}\n\n"

            if line == "__DONE__" or line.startswith("__ERROR__"):
                break

    except asyncio.CancelledError:
        # client disconnected
        pass

    finally:
        # ---- release admission ----
        async with SERVER_STATE.active_sse_lock:
            SERVER_STATE.active_sse_jobs.discard(job.job_id)
            SERVER_STATE.active_sse_global -= 1


@protected.get("/health")
def health():
    """Return a lightweight health-check response for the app server."""
    return {"status": "ok"}


@protected.get("/available_devices")
def get_available_devices():
    """Return the GPU ids and names visible to the server process."""
    devices_index, devices_name = konfai.get_available_devices()
    return {"devices_index": devices_index, "devices_name": devices_name}


@protected.get("/ram")
def get_ram():
    """Return current server RAM usage in gigabytes."""
    used_gb, total_gb = konfai.get_ram()
    return {"used_gb": used_gb, "total_gb": total_gb}


@protected.get("/vram")
def get_vram(devices: list[int] = Query(...)):
    """
    Return current VRAM usage for the requested GPU ids.

    Parameters
    ----------
    devices : list[int]
        GPU ids to inspect.
    """
    used_gb, total_gb = konfai.get_vram(devices)
    return {"used_gb": used_gb, "total_gb": total_gb}


def _require_configured_app(app_id: str) -> None:
    """Reject app ids outside this server's configured allowlist.

    Without this guard the repository resolver would fetch arbitrary HuggingFace repos, read arbitrary
    local directories, or reach out to arbitrary remote servers (SSRF / exfiltration) for any token
    holder. The job endpoints already enforce the same allowlist (see the job wrapper).
    """
    try:
        base = split_preset(app_id)[0]  # an allowed app, with any of its presets
    except AppRepositoryError:
        base = None  # a malformed preset name names no app of ours
    if base not in _APPS:
        raise HTTPException(404, f"Unknown app '{app_id}'")


@protected.get("/repo_apps_list")
def get_apps():
    """Return the list of app identifiers configured for this server."""
    return {"apps": _APPS}


@protected.get("/repo_apps/{app_id:path}")
def get_app_info(app_id: str):
    """
    Return metadata and declared capabilities for a configured app.

    Parameters
    ----------
    app_id : str
        App identifier as exposed by the repository configuration.
    """
    _require_configured_app(app_id)

    try:
        app = get_app_repository_info(app_id, False)
    except (AppRepositoryError, AppMetadataError):
        return {
            "app": app_id,
            "available": False,
        }

    result = {
        "app": app_id,
        "available": True,
        "display_name": app.get_display_name(),
        "description": app.get_description(),
        "short_description": app.get_short_description(),
        "task": app.get_task(),
        "checkpoints_name": app.get_checkpoints_name(),
        "checkpoints_name_available": app.get_checkpoints_name_available(),
        "maximum_tta": app.get_maximum_tta(),
        "mc_dropout": app.get_mc_dropout(),
        "patch_size": app.get_patch_size(),
        "has_capabilities": app.has_capabilities(),
        "finetunable": app.is_finetunable(),
        "presets": {name: preset.to_json() for name, preset in app.get_presets().items()},
    }
    terminology = app.get_terminology()
    if terminology is not None:
        result["terminology"] = {str(k): asdict(v) for k, v in terminology.items()}

    result["inputs"] = {k: asdict(v) for k, v in app.get_inputs().items()}
    result["outputs"] = {k: asdict(v) for k, v in app.get_outputs().items()}

    for key_name, tabs in (
        ("inputs_evaluations", app.get_evaluations_inputs()),
        ("inputs_uncertainties", app.get_uncertainties_inputs()),
    ):
        by_tab: dict[str, dict[str, dict]] = {}
        for key, entries in tabs.items():
            by_tab.setdefault(key.display_name, {})[key.evaluation_file] = {
                name: asdict(entry) for name, entry in entries.items()
            }
        result[key_name] = by_tab
    return result


@protected.get("/repo_apps_config/{app_id:path}")
def download_app_repository_configs(app_id: str, background_tasks: BackgroundTasks):
    """
    Download the configuration files of an app as a ZIP archive.
    """
    _require_configured_app(app_id)
    try:
        app = get_app_repository_info(app_id, False)
    except AppRepositoryError as exc:
        raise HTTPException(404, f"Unknown app '{app_id}'") from exc

    files = app.download_config_file()

    tmp_dir = Path(tempfile.mkdtemp(prefix="konfai_app_"))
    zip_root = tmp_dir / f"{app_id}_configs"
    zip_root.mkdir(parents=True, exist_ok=True)

    for path in files:
        shutil.copy2(path, zip_root / path.name)

    zip_path = tmp_dir / f"{app_id}_configs.zip"
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", zip_root)

    background_tasks.add_task(shutil.rmtree, tmp_dir, ignore_errors=True)

    return FileResponse(
        str(zip_path),
        media_type="application/zip",
        filename=f"{app_id}_configs.zip",
    )


def q_put_drop_oldest(q: asyncio.Queue[str], item: str) -> None:
    """
    Push a log line into a bounded queue, dropping the oldest entry if needed.

    This keeps SSE log streaming responsive even when producers are temporarily
    faster than consumers.
    """
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            return
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass


def emit_log(job: Job, line: str) -> None:
    """
    Push a log line onto a job's SSE queue safely from any thread.

    ``asyncio.Queue`` is not thread-safe. Job execution runs in a worker thread
    (and ``kill_job`` in the request thread pool), so log lines are scheduled
    onto the event loop instead of touching the queue directly.
    """
    loop = SERVER_STATE.loop
    if loop is not None:
        loop.call_soon_threadsafe(q_put_drop_oldest, job.log_q, line)
    else:
        q_put_drop_oldest(job.log_q, line)


def _run_job_sync(
    job: Job,
    cmd: list[str],
):
    """
    Execute a job synchronously in a background thread.

    This function:
    - spawns the subprocess in its own process group
    - captures stdout/stderr line-by-line
    - pushes log lines into the job log queue
    - updates job status and error fields
    - packages the output directory into a zip file on success, or on a refusal once it holds a result

    It is always executed inside `asyncio.to_thread(...)` to avoid
    blocking the event loop.

    Parameters
    ----------
    job : Job
        The job being executed.
    cmd : list[str]
        Fully resolved command line to execute.
    """
    try:
        with job.lifecycle_lock:
            if job.cancelled:
                return
            job.status = "running"
            emit_log(job, f"[KonfAI-Apps] Starting job in: {job.run_dir}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(job.run_dir),
                env={**os.environ, REFUSAL_FILE_ENV: str(job.run_dir / _REFUSAL_FILE)},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
                start_new_session=True,
            )  # nosec B603
            job.proc = proc
        if proc.stdout:
            for line in proc.stdout:
                emit_log(job, line.rstrip("\n"))

        rc = proc.wait()
        with job.lifecycle_lock:
            if job.cancelled:
                return
            if rc != 0:
                refusal = job.run_dir / _REFUSAL_FILE
                job.refused = refusal.is_file()
                if job.refused:
                    answer = json.loads(refusal.read_text(encoding="utf-8"))
                    job.error, job.cases, job.total = answer["error"], answer["cases"], answer["total"]
                else:
                    job.error = f"Subprocess failed (exit code {rc})"
                # A refusal once cases were written (a lot holding unreadable ones) keeps them for the client.
                if not job.refused or not any(job.output_dir.iterdir()):
                    job.status = "error"
                    emit_log(job, f"__ERROR__ {job.error}")
                    emit_log(job, "__DONE__")
                    return

        zip_base = job.run_dir / "result"
        zip_file = shutil.make_archive(str(zip_base), "zip", root_dir=job.output_dir)
        job.zip_path = Path(zip_file)

        with job.lifecycle_lock:
            if job.cancelled:
                return
            job.status = "error" if job.refused else "done"
            emit_log(job, f"Result zip created: {job.zip_path}")
            if job.refused:
                emit_log(job, f"__ERROR__ {job.error}")
            emit_log(job, "__DONE__")

    except Exception as e:
        job.zip_path.unlink(missing_ok=True)  # an archive cut short is no result
        with job.lifecycle_lock:
            if job.cancelled:
                return
            job.status = "error"
            job.error = str(e)
            job.refused = False  # the server's failure, not the refusal: its cases stay to say what it set aside
            emit_log(job, f"__ERROR__ {job.error}")
            emit_log(job, "__DONE__")


async def start_job(job: Job, cmd: list[str], requested_gpus: list[int] | None):
    """
    Orchestrate the full lifecycle of a job:

    1. Acquire GPU resources (auto or explicit mode)
    2. Inject the assigned GPUs into the command line
    3. Run the job in a worker thread
    4. Release GPU resources (always, even on failure)
    5. Mark completion time
    6. Wait for a grace period
    7. Delete the temporary workspace
    8. Remove the job from the registry

    This function guarantees that:
    - GPUs are never leaked
    - temporary directories are cleaned
    - the job registry remains consistent

    Parameters
    ----------
    job : Job
        The job instance.
    cmd : list[str]
        Base command line (without GPU arguments).
    requested_gpus : list[int] | None
        Requested GPU ids, or None for CPU execution.
    """
    gpus = []
    try:
        cmd2 = list(cmd)
        if requested_gpus is not None:
            gpus = await acquire_gpus(job, requested_gpus)
            job.assigned_gpus = gpus

            q_put_drop_oldest(job.log_q, f"[KonfAI-Apps] Assigned GPUs: {gpus}")

            if gpus:
                cmd2 += ["--gpu"] + [str(i) for i in gpus]

        if job.cancelled:
            raise JobCancelled()
        await asyncio.to_thread(_run_job_sync, job, cmd2)

    except JobCancelled:
        pass  # kill_job already marked it and told the log stream
    finally:
        if gpus:
            release_gpus(gpus)

        job.finished_at = time.time()
        # The lease: a download that starts renews it, so a slow or late client is not cut off.
        job.retain_until = job.finished_at + RESULT_RETENTION_S
        while True:
            with job.lifecycle_lock:
                remaining = job.retain_until - time.time()
                if remaining <= 0 and job.active_downloads == 0:
                    job.expired = True
                    break
            await asyncio.sleep(min(max(remaining, 0.1), 5.0))

        shutil.rmtree(job.run_dir, ignore_errors=True)

        SERVER_STATE.jobs.pop(job.job_id, None)


def submit_job():
    """
    Decorator factory for job-submitting endpoints.

    The wrapper produced by this decorator:

    - Enforces a global limit on active jobs
    - Creates a unique temporary workspace
    - Registers a Job object in the global registry
    - Saves uploaded files with size quotas
    - Validates the ``options`` tunables against ``REMOTE_OPTION_FIELDS`` (422 on
      an unknown key) and appends them to the command line
    - Refuses (422) a config-file field that leaves the job workspace and a model
      entry starting with ``-``
    - Builds the final command line
    - Spawns the asynchronous job execution task
    - Returns job metadata (id, URLs, and the ``accepted_options`` names)

    This provides a uniform execution model for all apps
    (infer, evaluate, pipeline, fine_tune, etc.).
    """

    def deco(fn: Callable[..., Awaitable[list[str]]]):
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            if active_job_count() >= MAX_ACTIVE_JOBS:
                raise HTTPException(429, "Server busy: too many active jobs")

            app_name = kwargs.get("app_name")
            _require_configured_app(str(app_name))

            # Validate before any workspace exists; an unknown or malformed tunable must be refused
            # loudly (422 naming it), never accepted and then ignored.
            try:
                options = parse_remote_options(fn.__name__, kwargs.get("options") or "{}")
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            _check_job_fields(kwargs)

            job_id = uuid.uuid4().hex[:12]
            run_dir = Path(tempfile.mkdtemp(prefix=f"konfai_job_{job_id}_")).resolve()
            input_dir = run_dir / "Input"
            output_dir = run_dir / "Output"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)

            job = Job(
                job_id=job_id,
                app_name=str(app_name),
                run_dir=run_dir,
                input_dir=input_dir,
                output_dir=output_dir,
                zip_path=run_dir / "result.zip",
            )
            SERVER_STATE.jobs[job_id] = job

            try:
                inputs_upload_files = kwargs.get("inputs")
                inputs = None
                if inputs_upload_files:
                    inputs = save_upload_groups(
                        inputs_upload_files, kwargs.get("inputs_groups"), job.input_dir / "inputs"
                    )

                gt_upload_files = kwargs.get("gt")
                gt = None
                if gt_upload_files:
                    gt = save_upload_groups(gt_upload_files, kwargs.get("gt_groups"), job.input_dir / "gt")

                mask_upload_files = kwargs.get("mask")
                mask = None
                if mask_upload_files:
                    mask = save_upload_groups(mask_upload_files, kwargs.get("mask_groups"), job.input_dir / "mask")

                dataset_upload = kwargs.get("dataset")
                dataset_dir = None
                if dataset_upload is not None:
                    dataset_dir = extract_zip_safely(dataset_upload, job.input_dir / "dataset")

                gpu = kwargs.get("gpu")
                cpu = kwargs.get("cpu")
                quiet = kwargs.get("quiet")

                cmd = await fn(*args, **kwargs)
                cmd += remote_options_to_cli_args(fn.__name__, options)
                cmd += ["--output", str(job.output_dir)]

                requested = [int(x) for x in (gpu or "").split(",") if x.strip()]
                if requested:
                    if not SERVER_STATE.gpu_semaphores:
                        raise HTTPException(503, "No GPU available on this server; retry with --cpu")
                    unknown = sorted({g for g in requested if g not in SERVER_STATE.gpu_semaphores})
                    if unknown:
                        raise HTTPException(400, f"Unknown GPU id(s): {unknown}")
                    gpu_list: list[int] | None = requested
                else:
                    gpu_list = sorted(SERVER_STATE.gpu_semaphores) or None

                if gpu_list is None:
                    cmd += ["--cpu", str(cpu)]

                if inputs:
                    for group in inputs:
                        cmd += ["--inputs"] + [str(p) for p in group]

                if gt:
                    for group in gt:
                        cmd += ["--gt"] + [str(p) for p in group]

                if mask:
                    for group in mask:
                        cmd += ["--mask"] + [str(p) for p in group]

                if dataset_dir is not None:
                    cmd += ["--dataset", str(dataset_dir)]

                if quiet:
                    cmd += ["--quiet"]
            except Exception:
                cleanup_pending_job(job)
                raise

            asyncio.create_task(start_job(job, cmd, gpu_list))  # noqa: RUF006

            return {
                "job_id": job_id,
                "status_url": f"/jobs/{job_id}",
                "logs_url": f"/jobs/{job_id}/logs",
                "result_url": f"/jobs/{job_id}/result",
                # Always present (even empty): its presence tells the client the tunables it sent
                # were applied; an old server omits it and the client refuses to continue.
                "accepted_options": sorted(options),
            }

        return wrapper

    return deco


@protected.post("/apps/{app_name:path}/infer")
@submit_job()
async def infer(
    app_name: str,
    inputs: Annotated[list[UploadFile], File(...)],
    inputs_groups: Annotated[str | None, Form()] = None,
    ensemble: Annotated[int, Form()] = 0,
    ensemble_models: Annotated[str, Form()] = "",  # CSV
    tta: Annotated[int, Form()] = 0,
    mc: Annotated[int, Form()] = 0,
    uncertainty: Annotated[bool, Form()] = False,
    dense_transforms: Annotated[bool, Form()] = False,
    prediction_file: Annotated[str, Form()] = "Prediction.yml",
    options: Annotated[str, Form()] = "{}",  # JSON, validated against REMOTE_OPTION_FIELDS
    gpu: Annotated[str | None, Form()] = "",  # CSV "0,1"
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """
    Submit an inference job.

    This endpoint runs `konfai-apps infer` on the server. The job is executed
    asynchronously and managed by the scheduler.

    Features:
    - Supports ensembling (by count or by explicit model list)
    - Test-time augmentation (TTA)
    - Monte-Carlo sampling (MC dropout)
    - GPU auto-allocation or explicit GPU selection
    - Isolated workspace and result packaging

    Parameters
    ----------
    app_name : str
        Name/path of the KonfAI application.
    inputs : list[UploadFile]
        Input images or volumes.
    ensemble : int
        Number of models to sample when no explicit list is provided.
    ensemble_models : str
        Comma-separated list of model identifiers.
    tta : int
        Number of test-time augmentations.
    mc : int
        Number of Monte-Carlo samples.
    prediction_file : str
        Prediction configuration file.
    gpu : str | None
        Comma-separated GPU ids, or None for auto mode.
    cpu : int
        CPU workers if GPU is not used.
    quiet : bool
        Reduce verbosity.

    Returns
    -------
    dict
        Job metadata (job_id and URLs).
    """
    ensemble_models_list = [x.strip() for x in ensemble_models.split(",") if x.strip()]
    cmd = [
        "konfai-apps",
        "infer",
        app_name,
        "--tta",
        str(tta),
        "--mc",
        str(mc),
        "--prediction_file",
        prediction_file,
    ]
    if uncertainty:
        cmd += ["-uncertainty"]
    if dense_transforms:  # the client's caller averages or composes it (DENSE_TRANSFORMS_ENV)
        cmd += ["--dense-transforms"]
    if len(ensemble_models_list) > 0:
        cmd += ["--ensemble_models", *ensemble_models_list]
    else:
        cmd += ["--ensemble", str(ensemble)]
    return cmd


@protected.post("/apps/{app_name:path}/evaluate")
@submit_job()
async def evaluate(
    app_name: str,
    inputs: Annotated[list[UploadFile], File(...)],
    gt: Annotated[list[UploadFile], File(...)] = [],
    mask: Annotated[list[UploadFile], File(...)] = [],
    inputs_groups: Annotated[str | None, Form()] = None,
    gt_groups: Annotated[str | None, Form()] = None,
    mask_groups: Annotated[str | None, Form()] = None,
    evaluation_file: Annotated[str, Form()] = "Evaluation.yml",
    options: Annotated[str, Form()] = "{}",  # JSON, validated against REMOTE_OPTION_FIELDS
    gpu: Annotated[str | None, Form()] = "",
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """
    Submit an evaluation job.

    Runs `konfai-apps eval` to compute metrics between predictions and
    ground-truth data.

    Parameters
    ----------
    app_name : str
        Application name.
    inputs : list[UploadFile]
        Predicted outputs or inputs to evaluate.
    gt : list[UploadFile]
        Ground-truth data.
    mask : list[UploadFile]
        Optional masks.
    evaluation_file : str
        Evaluation configuration file.
    gpu : str | None
        GPU selection or auto mode.
    cpu : int
        CPU workers.
    quiet : bool
        Reduce verbosity.

    Returns
    -------
    dict
        Job metadata.
    """
    cmd = [
        "konfai-apps",
        "eval",
        app_name,
        "--evaluation_file",
        evaluation_file,
    ]
    return cmd


@protected.post("/apps/{app_name:path}/uncertainty")
@submit_job()
async def uncertainty(
    app_name: str,
    inputs: Annotated[list[UploadFile], File(...)],
    gt: Annotated[list[UploadFile], File(...)] = [],
    inputs_groups: Annotated[str | None, Form()] = None,
    gt_groups: Annotated[str | None, Form()] = None,
    uncertainty_file: Annotated[str, Form()] = "Uncertainty.yml",
    options: Annotated[str, Form()] = "{}",  # JSON, validated against REMOTE_OPTION_FIELDS
    gpu: Annotated[str | None, Form()] = "",
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """
    Submit an uncertainty estimation job.

    Executes `konfai-apps uncertainty` to compute uncertainty maps or
    statistics from model outputs.

    Parameters
    ----------
    app_name : str
        Application name.
    inputs : list[UploadFile]
        Input data.
    uncertainty_file : str
        Uncertainty configuration file.
    gpu : str | None
        GPU selection or auto mode.
    cpu : int
        CPU workers.
    quiet : bool
        Reduce verbosity.

    Returns
    -------
    dict
        Job metadata.
    """
    cmd = [
        "konfai-apps",
        "uncertainty",
        app_name,
        "--uncertainty_file",
        uncertainty_file,
    ]
    return cmd


@protected.post("/apps/{app_name:path}/inspect")
@submit_job()
async def inspect(
    app_name: str,
    inputs: Annotated[list[UploadFile], File(...)],
    gt: Annotated[list[UploadFile], File(...)] = [],
    mask: Annotated[list[UploadFile], File(...)] = [],
    inputs_groups: Annotated[str | None, Form()] = None,
    gt_groups: Annotated[str | None, Form()] = None,
    mask_groups: Annotated[str | None, Form()] = None,
    options: Annotated[str, Form()] = "{}",  # JSON, validated against REMOTE_OPTION_FIELDS: provider, depth, labels
    gpu: Annotated[str | None, Form()] = "",
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """Submit an inspection job: ``konfai-apps inspect`` on what the app read then what it wrote (``inputs``) and
    its reference (``gt``, within ``mask``), read with what stays on this server (``options``' ``provider``:
    ``scout``, KonfAI Scout's own model, or ``mock``). The job's result is a report a case."""
    return ["konfai-apps", "inspect", app_name]


@protected.post("/apps/{app_name:path}/pipeline")
@submit_job()
async def pipeline(
    app_name: str,
    inputs: Annotated[list[UploadFile], File(...)],
    gt: Annotated[list[UploadFile], File(...)],
    inputs_groups: Annotated[str | None, Form()] = None,
    gt_groups: Annotated[str | None, Form()] = None,
    mask_groups: Annotated[str | None, Form()] = None,
    ensemble: Annotated[int, Form()] = 0,
    ensemble_models: Annotated[str, Form()] = "",
    tta: Annotated[int, Form()] = 0,
    mc: Annotated[int, Form()] = 0,
    prediction_file: Annotated[str, Form()] = "Prediction.yml",
    mask: Annotated[list[UploadFile] | None, File(...)] = None,
    evaluation_file: Annotated[str, Form()] = "Evaluation.yml",
    uncertainty: Annotated[bool, Form()] = True,
    uncertainty_file: Annotated[str, Form()] = "Uncertainty.yml",
    options: Annotated[str, Form()] = "{}",  # JSON, validated against REMOTE_OPTION_FIELDS
    gpu: Annotated[str | None, Form()] = "",
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """
    Submit a full end-to-end pipeline job.

    This endpoint chains:
        inference → evaluation → (optional) uncertainty estimation

    It provides a single entry point for complete experiments with
    ensembling, TTA, MC sampling, and metric computation.

    Parameters
    ----------
    app_name : str
        Application name.
    inputs : list[UploadFile]
        Input data.
    gt : list[UploadFile]
        Ground-truth data.
    ensemble : int
        Ensemble size.
    ensemble_models : str
        Explicit ensemble model list.
    tta : int
        Test-time augmentation count.
    mc : int
        Monte-Carlo samples.
    prediction_file : str
        Prediction configuration.
    mask : list[UploadFile] | None
        Optional masks.
    evaluation_file : str
        Evaluation configuration.
    uncertainty : bool
        Enable uncertainty stage.
    uncertainty_file : str
        Uncertainty configuration.
    gpu : str | None
        GPU selection or auto mode.
    cpu : int
        CPU workers.
    quiet : bool
        Reduce verbosity.

    Returns
    -------
    dict
        Job metadata.
    """
    ensemble_models_list = [x.strip() for x in ensemble_models.split(",") if x.strip()]
    cmd = [
        "konfai-apps",
        "pipeline",
        app_name,
        "--ensemble",
        str(ensemble),
        "--tta",
        str(tta),
        "--mc",
        str(mc),
        "--prediction_file",
        prediction_file,
        "--evaluation_file",
        evaluation_file,
        "--uncertainty_file",
        uncertainty_file,
    ]
    if uncertainty:
        cmd += ["-uncertainty"]
    if ensemble_models_list:
        cmd += ["--ensemble_models", *ensemble_models_list]
    return cmd


def _runner(name: str) -> str:
    """The ``module:function`` an installed package registers as runner ``name`` (entry point group
    ``konfai_apps.runners``): an app's own job that is no KonfAI workflow, such as IMPACT-Reg's sampled registration.
    Only what this server's environment installed runs, never a module a client names."""
    from importlib.metadata import entry_points

    found = {entry.name: entry.value for entry in entry_points(group="konfai_apps.runners")}
    if name not in found:
        raise HTTPException(404, f"No runner '{name}' is installed on this server.")
    return found[name]


@protected.post("/apps/{app_name:path}/run")
@submit_job()
async def run(
    app_name: str,
    runner: Annotated[str, Form()],
    inputs: Annotated[list[UploadFile], File(...)],
    inputs_groups: Annotated[str | None, Form()] = None,
    runner_args: Annotated[list[str] | None, Form()] = None,  # NAME=VALUE each, which the runner checks
    options: Annotated[str, Form()] = "{}",
    gpu: Annotated[str | None, Form()] = "",
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """Run the installed runner ``runner`` (``_runner``) on ``app_name`` and the uploaded ``inputs``: a job like the
    others, its output directory sent back as its result. ``runner_args`` reach it as ``--arg NAME=VALUE``."""

    from .remote_options import _is_override

    malformed = [arg for arg in runner_args or [] if not _is_override(arg)]
    if malformed:
        raise HTTPException(422, f"runner_args must be NAME=VALUE: {', '.join(malformed)}")
    cmd = [sys.executable, "-m", "konfai_apps.runner", _runner(runner), app_name]
    for arg in runner_args or []:
        cmd += ["--arg", arg]
    return cmd


@protected.post("/apps/{app_name:path}/fine_tune")
@submit_job()
async def fine_tune(
    app_name: str,
    dataset: Annotated[UploadFile, File(...)],
    name: Annotated[str, Form()] = "Finetune",
    epochs: Annotated[int, Form()] = 10,
    it_validation: Annotated[int, Form()] = 1000,
    models: Annotated[str, Form()] = "",  # CSV
    config_file: Annotated[str, Form()] = "Config.yml",
    lr: Annotated[float | None, Form()] = None,
    options: Annotated[str, Form()] = "{}",  # JSON, validated against REMOTE_OPTION_FIELDS
    gpu: Annotated[str | None, Form()] = "",
    cpu: Annotated[int, Form()] = 1,
    quiet: Annotated[bool, Form()] = False,
):
    """
    Submit a fine-tuning (training) job.

    Executes `konfai-apps fine-tune` to adapt a model on the provided dataset.
    The job is fully managed by the server (workspace, GPUs, logs, cleanup).

    Parameters
    ----------
    app_name : str
        Application name.
    dataset : UploadFile
        Training dataset directory packaged as a single zip archive; the server
        extracts it and passes the resulting directory to ``--dataset``.
    name : str
        Run name.
    epochs : int
        Number of training epochs.
    it_validation : int
        Validation interval.
    models : str
        Comma-separated checkpoint name(s) to fine-tune (empty = first available).
    config_file : str
        Training configuration file.
    lr : float | None
        Learning-rate override forwarded to fine-tuning (``None`` resumes the
        checkpoint learning rate).
    gpu : str | None
        GPU selection or auto mode.
    cpu : int
        CPU workers.
    quiet : bool
        Reduce verbosity.

    Returns
    -------
    dict
        Job metadata.
    """
    cmd = [
        "konfai-apps",
        "fine-tune",
        app_name,
        name,
        "--config",
        config_file,
        "--epochs",
        str(epochs),
        "--it_validation",
        str(it_validation),
    ]
    models_list = [x.strip() for x in models.split(",") if x.strip()]
    if models_list:
        cmd += ["--models", *models_list]
    if lr is not None:
        cmd += ["--lr", str(lr)]
    return cmd


@dataclass
class Session:
    """An interactive session: a worker (``konfai-apps infer <app> --session``) predicting with one app, its model
    kept loaded, the events of its protocol sent on to it."""

    session_id: str
    run_dir: Path
    proc: subprocess.Popen
    gpu: int | None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # one prediction at a time
    last_used: float = field(default_factory=time.monotonic)
    log: deque = field(default_factory=lambda: deque(maxlen=20))  # the worker's last lines, for an error
    output: Path | None = None  # the last prediction's folder, removed at the next one
    taken: set = field(default_factory=set)  # the id of every event its worker took: one sent again does nothing new
    uploads: dict = field(default_factory=dict)  # each image's upload folder, by its path, while the worker holds it


def _stop_session(session: Session) -> None:
    """Kill the session's worker and everything it started, and remove its files."""
    with suppress(ProcessLookupError, PermissionError):
        if hasattr(os, "killpg"):
            # The leader may have exited while a descendant still holds the device or the output pipe.
            if session.proc.poll() is None or _process_group_exists(session.proc.pid):
                os.killpg(session.proc.pid, signal.SIGKILL)
        elif session.proc.poll() is None:
            _kill_process_tree(session.proc)
    with suppress(subprocess.TimeoutExpired):
        session.proc.wait(10)
    shutil.rmtree(session.run_dir, ignore_errors=True)


async def _drop_session(session: Session) -> None:
    SERVER_STATE.sessions.pop(session.session_id, None)
    await asyncio.to_thread(_stop_session, session)


async def _close_idle_sessions() -> None:
    """Close the sessions nothing asked of for SESSION_IDLE_SECONDS: each holds a model on a device."""
    now = time.monotonic()
    for session in list(SERVER_STATE.sessions.values()):
        if now - session.last_used > SESSION_IDLE_SECONDS and not session.lock.locked():
            await _drop_session(session)


async def _reap_idle_sessions() -> None:
    while True:
        await asyncio.sleep(60)
        await _close_idle_sessions()


def _checked(upload: Path) -> None:
    """A file an event names, as its worker will read it: points (.fcsv), or an image that holds its data (a MetaImage
    whose ``ElementDataFile`` is ``LOCAL``, a NIfTI: no reference to a file of the server's) and whose size decoded is
    within the per-file upload limit (a small compressed file can declare a volume far larger than the memory)."""
    import SimpleITK as sitk

    name = upload.name.lower()
    if name.endswith(".fcsv"):
        return
    io = "MetaImageIO" if name.endswith(".mha") else "NiftiImageIO" if name.endswith((".nii", ".nii.gz")) else None
    if io is None:
        raise HTTPException(422, f"{upload.name}: an image is sent as a MetaImage (.mha) or a NIfTI, points as .fcsv.")
    if io == "MetaImageIO" and not _self_contained(upload):
        raise HTTPException(422, f"{upload.name}: a MetaImage sent holds its data (ElementDataFile = LOCAL).")
    reader = sitk.ImageFileReader()
    reader.SetImageIO(io)
    reader.SetFileName(str(upload))
    try:
        reader.ReadImageInformation()
    except RuntimeError as error:
        raise HTTPException(422, f"This image cannot be read: {upload.name}") from error
    components = reader.GetNumberOfComponents()
    one = sitk.Image([1] * reader.GetDimension(), reader.GetPixelIDValue(), components)
    decoded = one.GetSizeOfPixelComponent() * components * math.prod(reader.GetSize())
    if decoded > MAX_FILE_BYTES:
        raise HTTPException(413, f"{upload.name} is {decoded} bytes decoded: above the per-file upload limit.")


def _self_contained(upload: Path) -> bool:
    """Whether a MetaImage's header is plain ``Key = value`` lines of printable ASCII, none naming a data file, up to
    the ``ElementDataFile = LOCAL`` that ends it: its voxels are in it, whatever reader reads the header."""
    with open(upload, "rb") as file:
        header = file.read(1 << 16).split(b"\n")
    for line in header:
        # a key of printable ASCII without '=' (``dim[0]_0``), no space at its ends, then " = " and its value
        field = re.fullmatch(rb"([!-<>-~](?:[ !-<>-~]*[!-<>-~])?) = ([ -~]*)", line.removesuffix(b"\r"))
        if field is None:
            return False
        if field[1] == b"ElementDataFile":
            return field[2] == b"LOCAL"
        if field[1].lower() == b"elementdatafile":
            return False
    return False


def _named(sent: Any, saved: dict[str, Path]) -> Any:
    """The event sent, each file it names (an Image's ``uri``, an Object input's ``file``) one of those uploaded with
    it, by its name, checked and made its path on the server: a client names no file of the server's own."""

    def path_of(name: Any) -> str:
        if not isinstance(name, str) or name not in saved:
            raise HTTPException(422, f"The event names {name!r}: no file sent with it.")
        _checked(saved[name])
        return str(saved[name])

    data = sent.get("data") if isinstance(sent, dict) else None
    if isinstance(data, dict):  # the worker refuses what else is malformed
        if "uri" in data:
            data["uri"] = path_of(data["uri"])
        inputs = data.get("inputs")
        for item in inputs if isinstance(inputs, list) else []:
            if isinstance(item, dict) and "file" in item:
                item["file"] = path_of(item["file"])
    return sent


def _folder_of(sent: Any) -> str:
    """Where an event's files go: by its id, so that the same event sent again names the same paths."""
    with suppress(ValueError, TypeError, AttributeError, KeyError):
        return str(uuid.UUID(sent["id"]))
    return uuid.uuid4().hex  # no id: its worker refuses it


def _worker_app(app_name: str) -> str:
    """``app_name`` for the session's worker, which runs in the session's folder: a local app named by a path relative
    to the server's, made absolute; any other name as it is."""
    base, mark, preset = app_name.partition("#")
    return f"{Path(base).resolve()}{mark}{preset}" if Path(base).exists() else app_name


@protected.post("/apps/{app_name:path}/sessions")
async def open_session(
    app_name: str,
    gpu: Annotated[str, Form()] = "",  # one GPU id; empty: the first, or the CPU on a server without one
):
    """Open an interactive session: a worker that keeps ``app_name``'s model loaded and takes the events of its
    protocol (``POST /sessions/{id}/events``) until it is closed (``DELETE /sessions/{id}``) or left idle for
    ``KONFAI_APPS_SESSION_IDLE_SECONDS``. Answered with its id and its Session event."""
    _require_configured_app(app_name)
    requested = [int(x) for x in gpu.split(",") if x.strip()]
    unknown = sorted({g for g in requested if g not in SERVER_STATE.gpu_semaphores})
    if unknown:
        raise HTTPException(400, f"Unknown GPU id(s): {unknown}")
    choices = requested or sorted(SERVER_STATE.gpu_semaphores)
    device = choices[0] if choices else None
    await _close_idle_sessions()
    if len(SERVER_STATE.sessions) + SERVER_STATE.opening_sessions >= MAX_SESSIONS:
        raise HTTPException(429, "Server busy: too many open sessions")
    SERVER_STATE.opening_sessions += 1  # its place held before the first await: concurrent opens see it
    try:
        return await _open_session(app_name, device)
    finally:
        SERVER_STATE.opening_sessions -= 1


async def _open_session(app_name: str, device: int | None) -> dict[str, Any]:
    session_id = uuid.uuid4().hex[:12]
    run_dir = Path(tempfile.mkdtemp(prefix=f"konfai_session_{session_id}_")).resolve()
    session = None
    try:
        gpu = ["--gpu", str(device)] if device is not None else []
        proc = session_process(_worker_app(app_name), "out", gpu, run_dir, start_new_session=True)
        session = Session(session_id, run_dir, proc, device)
        try:
            said = await asyncio.wait_for(
                asyncio.to_thread(started, session.proc.stdout, session.log), SESSION_READY_SECONDS
            )
        except TimeoutError as error:
            raise HTTPException(504, "The session's worker did not start in time.") from error
        if said is None:
            raise HTTPException(502, "the session's worker stopped: " + " | ".join(session.log))
    except BaseException:
        if session is not None:
            await asyncio.to_thread(_stop_session, session)
        else:
            shutil.rmtree(run_dir, ignore_errors=True)
        raise
    session.last_used = time.monotonic()  # idle from now, not from before its worker started
    SERVER_STATE.sessions[session_id] = session
    return {"session_id": session_id, "session": said}


@protected.post("/sessions/{session_id}/events")
async def session_event(
    session_id: str,
    sent: Annotated[str, Form(alias="event")],
    files: Annotated[list[UploadFile] | None, File()] = None,
    every: Annotated[bool, Form()] = False,
):
    """One event of the session's protocol (:mod:`konfai_apps.interactive`) for its worker, the files it names (an
    Image's ``uri``, an Object input's ``file``) uploaded with it under those names. Answered with the worker's answer:
    the event as taken, the Prediction it caused (each output at ``GET /sessions/{id}/files/<path>``), or its
    refusal; with ``every``, the list of every event the worker said of it, the answer last (an incremental
    session's events of its outputs, each update's file at the same route)."""
    session = SERVER_STATE.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, f"Unknown session '{session_id}'")
    dispatched = False
    try:
        # One deadline from the request on: the session's lock and its device are waited for within it.
        async with asyncio.timeout(SESSION_PREDICT_SECONDS), session.lock:
            try:
                parsed = json.loads(sent)
            except json.JSONDecodeError as error:
                raise HTTPException(422, "The event is not JSON.") from error
            if not isinstance(parsed, dict):
                raise HTTPException(422, "The event is not a JSON object.")
            folder = session.run_dir / "events" / _folder_of(parsed)

            def staged() -> dict:  # off the event loop, whole: its files complete or gone
                fresh = not folder.exists()  # an event sent again: its files where they went the first time
                try:
                    saved = list(folder.iterdir()) if not fresh else save_uploads(files, folder) if files else []
                    return _named(parsed, {path.name: path for path in saved})
                except BaseException:  # refused: nothing kept that a retry would take for this event's files
                    if fresh:
                        shutil.rmtree(folder, ignore_errors=True)
                    raise

            asked = await asyncio.to_thread(staged)
            semaphore = SERVER_STATE.gpu_semaphores.get(session.gpu) if session.gpu is not None else None
            async with semaphore or nullcontext():
                stdin = cast(TextIO, session.proc.stdin)  # a pipe
                dispatched = True
                try:
                    answer = await asyncio.to_thread(ask, stdin, session.proc.stdout, asked, session.log, every)
                except (OSError, RuntimeError) as error:  # its worker stopped
                    await _drop_session(session)
                    raise HTTPException(410, f"The session's worker stopped; open a new session. {error}") from error
                except asyncio.CancelledError:
                    # Past the deadline, its worker still computes on the device: stopped before the device is freed.
                    await asyncio.shield(asyncio.to_thread(_stop_session, session))
                    raise
            session.last_used = time.monotonic()
            last = answer[-1] if every else answer
            kind = (asked.get("type"), asked.get("kind"))
            new = "refused" not in last and asked["id"] not in session.taken  # sent again: what it did is done
            if new:
                session.taken.add(asked["id"])
            if new and kind == ("Image", "add"):  # an image may be read again: its files stay while it is held
                session.uploads[asked["path"]] = folder
            if new and kind == ("Image", "remove"):
                shutil.rmtree(session.uploads.pop(asked["path"], folder), ignore_errors=True)
            if new and kind[0] == "Session":  # a session started again holds no image, and has taken nothing else
                for held in session.uploads.values():
                    shutil.rmtree(held, ignore_errors=True)
                session.uploads.clear()
                session.taken = {asked["id"]}  # as its worker, which forgets every other event's answer
            if folder not in session.uploads.values():  # an Object's files are kept by the worker
                shutil.rmtree(folder, ignore_errors=True)
            made = session.run_dir / "out" / last.get("path", "").rsplit("/", 1)[-1]
            if last.get("type") == "Prediction" and new:
                if session.output is not None:  # the last one's outputs, fetched since, go
                    shutil.rmtree(session.output, ignore_errors=True)
                session.output = made
            elif last.get("type") == "Prediction" and made != session.output:
                # An earlier prediction sent again: its files went with a later one. None of its output events is
                # said again; the error has the client resync.
                expired = {**last, "data": {**last["data"], "error": "its files went with a later prediction"}}
                said = [entry for entry in answer[:-1] if entry.get("type") not in OUTPUT_EVENTS] if every else []
                answer = [*said, expired] if every else expired
    except TimeoutError as error:
        if not dispatched:
            raise HTTPException(504, "The session's device stayed busy past the deadline; send it again.") from error
        await _drop_session(session)  # its worker is still at it
        raise HTTPException(504, "The prediction did not end in time; the session is closed.") from error
    return answer


@protected.get("/sessions/{session_id}/files/{path:path}")
async def session_file(session_id: str, path: str):
    """A file the session's worker wrote (a Prediction's output, a record), by its path in its journal; a MetaImage
    sent compressed (a mask is mostly zeros)."""
    session = SERVER_STATE.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, f"Unknown session '{session_id}'")
    root = (session.run_dir / "out").resolve()
    file = (root / path).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise HTTPException(404, f"The session has no file '{path}'")
    # Held while it is sent: a later prediction removes this one's folder. No await since the check above.
    sent = held = session.run_dir / f"held-{uuid.uuid4().hex}{file.suffix}"
    os.link(file, held)
    if file.suffix.lower() == ".mha":
        sent = session.run_dir / f"sent-{uuid.uuid4().hex}.mha"
        try:
            await asyncio.to_thread(_compressed, held, sent)
        except BaseException:
            sent.unlink(missing_ok=True)  # cut short: no response will remove it
            raise
        finally:
            held.unlink(missing_ok=True)
    return FileResponse(
        sent,
        media_type="application/octet-stream",
        filename=file.name,
        background=BackgroundTask(sent.unlink, missing_ok=True),
    )


@protected.delete("/sessions/{session_id}")
async def close_session(session_id: str):
    """Close an interactive session: its worker stopped, its model's memory freed, its files removed."""
    session = SERVER_STATE.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, f"Unknown session '{session_id}'")
    await _drop_session(session)
    return {"session_id": session_id, "status": "closed"}


@protected.get("/jobs/{job_id}")
def job_status(job_id: str):
    """
    Query the current status of a job.

    This endpoint provides lightweight polling access to the job state
    without streaming logs.

    Parameters
    ----------
    job_id : str
        Identifier of the job.

    Returns
    -------
    dict
        Dictionary containing the job identifier, status, and optional error
        message.

    Raises
    ------
    HTTPException
        If the job_id is unknown.
    """
    job = get_job_or_404(job_id)
    return {"job_id": job.job_id, "status": job.status, "error": job.error}


@protected.get("/jobs/{job_id}/logs")
async def job_logs(job_id: str):
    """
    Stream the logs of a job using Server-Sent Events (SSE).

    The stream is protected by:
    - a global limit on concurrent streams
    - a per-job limit (only one active stream per job)
    - a hard time-to-live (TTL)

    Log lines are emitted as SSE events of the form:

        data: <log line>

    The stream terminates when:
    - the job finishes (`__DONE__`)
    - an error is reported (`__ERROR__`)
    - the TTL expires
    - the client disconnects

    Parameters
    ----------
    job_id : str
        Identifier of the job.

    Returns
    -------
    StreamingResponse
        SSE stream of log lines.

    Raises
    ------
    HTTPException
        If the job does not exist or stream limits are exceeded.
    """
    job = get_job_or_404(job_id)
    return StreamingResponse(sse_log_stream(job), media_type="text/event-stream")


@protected.get("/jobs/{job_id}/result")
def job_result(job_id: str, written: bool = False):
    """
    Retrieve the result archive of a completed job.

    Behavior:

    - If the job is still running or waiting, returns HTTP 202.
    - If the job failed, returns HTTP 500 with error information; a refused one, 422 with its refusal: the ``cases``
      it set aside among the ``total`` it was given and, as ``written``, whether it wrote a result before it (its
      other cases), the ZIP that ``written=true`` returns.
    - If the job succeeded, returns the result ZIP archive.

    Parameters
    ----------
    job_id : str
        Identifier of the job.
    written : bool
        The result a refused job wrote before its refusal, instead of the refusal.

    Returns
    -------
    FileResponse | JSONResponse
        ZIP archive when the job is done, or a JSON status response otherwise.

    Raises
    ------
    HTTPException
        If the job_id is unknown.
    """
    job = get_job_or_404(job_id)
    with job.lifecycle_lock:  # one state of the job: its worker publishes its status, refusal and archive under it
        status, refused, zipped = job.status, job.refused, job.zip_path.exists()
        served = zipped and (status == "done" or (status == "error" and refused and written))
        if served:
            if job.expired:
                raise HTTPException(410, "Result retention expired")
            if job.retain_until is not None:
                job.retain_until = max(job.retain_until, time.time() + RESULT_RETENTION_S)
    if served:
        return _JobResultResponse(job)
    if status == "error":
        return JSONResponse(
            status_code=422 if refused else 500,
            content={
                "job_id": job.job_id,
                "status": status,
                "error": job.error,
                "cases": job.cases,
                "total": job.total,
                "written": zipped,
            },
        )
    return JSONResponse(status_code=202, content={"job_id": job.job_id, "status": status})


class _JobResultResponse(FileResponse):
    """Hold the result throughout the actual ASGI transfer, including disconnect cleanup."""

    def __init__(self, job: Job):
        super().__init__(str(job.zip_path), media_type="application/zip", filename="result.zip")
        self.job = job

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        with self.job.lifecycle_lock:
            if self.job.expired:
                raise HTTPException(410, "Result retention expired")
            self.job.active_downloads += 1
        try:
            await super().__call__(scope, receive, send)
        finally:
            with self.job.lifecycle_lock:
                self.job.active_downloads -= 1


def _process_group_exists(pgid: int) -> bool:
    """Whether any member remains, even after the process-group leader has exited (POSIX only)."""
    killpg = getattr(os, "killpg", None)
    if killpg is None:
        return False
    try:
        killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Kill a job and its descendants where there are no process groups (Windows).

    The descendants are listed before the leader dies: afterwards nothing ties them to the job.
    """
    try:
        descendants = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        descendants = []
    proc.kill()
    for child in descendants:
        with suppress(psutil.Error):
            child.kill()


@protected.post("/jobs/{job_id}/kill")
def kill_job(job_id: str):
    """
    Terminate a running job.

    The job subprocess is started in its own process group.
    This endpoint:

    1. Sends SIGTERM to the entire process group
    2. Waits briefly for graceful shutdown
    3. Sends SIGKILL if any process-group member remains
    4. Marks the job as killed
    5. Emits termination markers in the log stream

    Without process groups (Windows), steps 1 to 3 become killing the job and its descendants.

    This guarantees that:
    - All child processes are terminated
    - GPU resources are eventually released
    - Clients observing logs are notified

    Parameters
    ----------
    job_id : str
        Identifier of the job to terminate.
    """
    job = get_job_or_404(job_id)

    with job.lifecycle_lock:
        if job.status in {"done", "error", "killed"}:
            return {"job_id": job.job_id, "status": job.status, "message": "Job not running"}
        proc = job.proc
        # Creation and registration hold this same lock: cancellation either prevents launch or
        # owns a registered process to terminate. Publish cancellation before waiting for its exit.
        job.cancelled = True
        job.status = "killed"
        job.error = "Killed by user"
        emit_log(job, "__ERROR__ Killed by user")
        emit_log(job, "__DONE__")
    if proc is None:
        return {"job_id": job.job_id, "status": "killed", "message": "Kill requested"}

    try:
        if not hasattr(os, "killpg"):
            _kill_process_tree(proc)
            return {"job_id": job.job_id, "status": "killed", "message": "Kill requested"}
        os.killpg(proc.pid, signal.SIGTERM)

        # The leader can exit first while a descendant still owns CUDA or stdout. Reap the
        # leader when possible, but decide escalation from the whole group's existence.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            proc.poll()
            if not _process_group_exists(proc.pid):
                break
            time.sleep(0.05)

        if _process_group_exists(proc.pid):
            os.killpg(proc.pid, signal.SIGKILL)

        return {"job_id": job.job_id, "status": "killed", "message": "Kill requested"}
    except ProcessLookupError:
        return {"job_id": job.job_id, "status": "killed", "message": "Process exited during cancellation"}
    except Exception as e:
        raise HTTPException(500, f"Failed to kill job: {e}") from e


app.include_router(protected)
