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

from __future__ import annotations

import copy
import difflib
import functools
import itertools
import json
import os
import random
import re
import shutil
import signal
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlsplit

import konfai as konfai_pkg
from pydantic import Field

try:
    from fastmcp import FastMCP
    from fastmcp import settings as fastmcp_settings
    from fastmcp.server.auth import StaticTokenVerifier
    from fastmcp.server.middleware import Middleware as McpMiddleware
    from fastmcp.skills.provider import SkillsDirectoryProvider
    from fastmcp.tools import Tool
    from fastmcp.tools.base import ToolResult
    from fastmcp.utilities.types import Image as FastMCPImage
    from mcp.types import ToolAnnotations  # mcp 1.x and 2.x: built by wire name, the one spelling both accept
    from starlette.middleware import Middleware
    from starlette.responses import PlainTextResponse
except ImportError as exc:  # pragma: no cover - depends on optional install
    raise RuntimeError(
        "KonfAI MCP requires 'fastmcp'. Install the MCP server with: pip install -e ./konfai-mcp"
    ) from exc

from . import LOOPBACK_HOSTS, _env_flag
from .capabilities import describe_config_schema as _describe_config_schema
from .capabilities import describe_konfai_capabilities as _describe_konfai_capabilities
from .catalog import COMPONENT_KINDS
from .catalog import list_components as _catalog_list_components
from .extensions import check_external_dependency as _check_external_dependency
from .extensions import describe_extension_points as _describe_extension_points
from .file_io import HDF5_SUFFIXES, volume_geometry
from .guide import (
    CLARIFY_TASK_AND_GROUPS_PROMPT,
    DEBUG_CONFIG_WARNING_PROMPT,
    PLAN_CONFIG_STRATEGY_PROMPT,
    SERVER_INSTRUCTIONS,
    SOLVE_TASK_PROMPT,
    TOOL_DESCRIPTIONS,
)
from .live_parse import parse_live_control
from .metrics_service import top_level_metrics
from .runner import discard_scratch_configs
from .runner import run_api_in_subprocess as _run_api_in_subprocess
from .server_apps import AppService
from .server_experiments import SessionService
from .server_jobs import Job, JobRegistry
from .server_scout import FidoptAdapter, ScoutService
from .server_support import (
    WORKFLOW_CONFIG_FILES,
    DatasetGroupUnreadableError,
    WorkspaceLayout,
    available_templates,
    case_directories,
    classpath_requires_import,
    compute_rules,
    config_design_summary,
    configuration_rules,
    copy_template_subset,
    dataset_mapping_doc,
    docs_index,
    examples_doc,
    finite,
    modeling_rules,
    patching_rules,
    prediction_rules,
    read_dataset_sidecar,
    read_text,
    read_text_range,
    read_text_tail,
    round_floats,
    summarize_classpath_signature,
    template_dir,
    template_guidance_summary,
    validate_yaml_content,
    workflow_root_name,
    write_config,
)
from .workflows import WORKFLOW_SPECS, JobKind, WorkflowKind, workflow_choice_description

mcp = FastMCP("KonfAI", instructions=SERVER_INSTRUCTIONS)


def _tool(**options: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a tool whose result is what JSON carries: a non-finite float goes out as null, where fastmcp
    refuses the whole result. The function itself is left as it is for the code that calls it."""

    def register(function: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(function)
        def answered(*args: Any, **kwargs: Any) -> Any:
            return finite(function(*args, **kwargs))

        mcp.tool(**options)(answered)
        return function

    return register


#: Claude Code loads a tool carrying this upfront even when it defers the rest to its tool search.
ALWAYS_LOAD = {"anthropic/alwaysLoad": True}


def _lean(schema: dict[str, Any]) -> dict[str, Any]:
    """An optional parameter listed as its type: pydantic's ``anyOf [T, null]`` and ``default: null`` say nothing a
    client needs, and cost a fifth of the schema."""
    schema = copy.deepcopy(schema)
    required = set(schema.get("required", ()))
    for name, prop in schema.get("properties", {}).items():
        if name in required:
            continue
        if "default" in prop and prop["default"] is None:
            del prop["default"]
        alternatives = [a for a in prop.get("anyOf", ()) if a != {"type": "null"}]
        if len(alternatives) == 1:
            del prop["anyOf"]
            prop.update(alternatives[0])
        elif len(alternatives) < len(prop.get("anyOf", ())):
            prop["anyOf"] = alternatives
    return schema


#: Tools that change nothing a later call could not see anyway: a client that gates every other call behind an
#: approval (Codex in a non-interactive run) lets these through on the hint alone.
READ_ONLY_TOOLS = frozenset(
    {
        "describe_konfai_capabilities",
        "list_apps",
        "inspect_dataset",
        "read_file",
        "describe_config_schema",
        "list_components",
        "describe_extension_points",
        "design_config_strategy",
        "get_job_status",
        "read_live_metrics",
        "read_job_log",
        "read_training_curves",
        "get_run_metrics",
        "leaderboard",
        "compare_runs",
        "diff_run_configs",
        "preview_volume",
        "read_scout_report",
        "fidopt_catalog",
        "fidopt_table",
    }
)
DESTRUCTIVE_TOOLS = frozenset({"cancel_job", "delete_run"})


def _annotations(name: str) -> ToolAnnotations | None:
    if name in READ_ONLY_TOOLS:
        return ToolAnnotations.model_validate({"readOnlyHint": True})
    if name in DESTRUCTIVE_TOOLS:
        return ToolAnnotations.model_validate({"destructiveHint": True})
    return None


class _LeanSchemas(McpMiddleware):
    """What a client lists: lean input schemas, no output schema when it is a free-form object (every tool
    returns a dict), and the read-only / destructive hints. Calls are untouched: an explicit null is still accepted."""

    async def on_list_tools(self, context: Any, call_next: Any) -> Sequence[Tool]:
        tools = await call_next(context)
        return [
            tool.model_copy(
                update={
                    "parameters": _lean(tool.parameters),
                    "output_schema": tool.output_schema if (tool.output_schema or {}).get("properties") else None,
                    "annotations": _annotations(tool.name) or tool.annotations,
                }
            )
            for tool in tools
        ]


class _ToolUsage(McpMiddleware):
    """One JSON line per call in ``<workspaces root>/tool_calls.jsonl`` (tool, session, ok, ms): which tools agents
    actually call and which ones they get wrong, the data the next consolidation of the surface rests on.
    No argument is written. ``sort | uniq -c`` on the tool field is the tally."""

    async def on_call_tool(self, context: Any, call_next: Any) -> Any:
        started = time.monotonic()
        ok = True
        try:
            return await call_next(context)
        except Exception:
            ok = False
            raise
        finally:
            line = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "tool": context.message.name,
                "session": WORKSPACE_LAYOUT.current_session,
                "ok": ok,
                "ms": round(1000 * (time.monotonic() - started)),
            }
            with suppress(OSError), (WORKSPACES_ROOT / "tool_calls.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(line) + "\n")


mcp.add_middleware(_LeanSchemas())
mcp.add_middleware(_ToolUsage())

_WAIT_DESC = (
    "Block until the job ends (or timeout_s expires) and return its final status instead of the launch payload."
)
_WAIT_TIMEOUT_DESC = "wait: seconds before returning the current status with timed_out=true."


def _launched(payload: dict[str, Any], wait: bool, timeout_s: float | None) -> dict[str, Any]:
    """A launch payload, or the job's final status when the caller asked to wait: one call instead of two."""
    if wait and payload.get("job_id"):
        return _tool_wait_for_job(str(payload["job_id"]), timeout_s)
    return payload


KONFAI_VERSION = konfai_pkg.__version__
konfai_get_available_devices = konfai_pkg.get_available_devices
konfai_get_ram = konfai_pkg.get_ram
konfai_get_vram = konfai_pkg.get_vram

REPO_ROOT = Path(__file__).resolve().parents[2]
# The wheel carries the examples (setup.py copies them in); a checkout reads them where they are.
_PACKAGED_EXAMPLES = Path(__file__).resolve().parent / "examples"
EXAMPLES_ROOT = _PACKAGED_EXAMPLES if _PACKAGED_EXAMPLES.is_dir() else REPO_ROOT / "examples"
# The skills an MCP client follows with this server's tools alone, one folder each: served over the Skills extension
# (SEP-2640) and as skill:// resources.
SKILLS_ROOT = Path(__file__).resolve().parent / "skills"
mcp.add_provider(SkillsDirectoryProvider(SKILLS_ROOT))
WORKSPACES_ROOT = (
    Path(os.environ.get("KONFAI_MCP_WORKSPACES_ROOT", Path.home() / "KonfAI_Workspaces")).expanduser().resolve()
)
WORKSPACES_ROOT.mkdir(parents=True, exist_ok=True)
WORKSPACE_LAYOUT = WorkspaceLayout(WORKSPACES_ROOT)
MAX_LOG_TAIL_LINES = int(os.environ.get("KONFAI_MCP_LOG_TAIL_LINES", "200"))
ACTIVE_JOB_STATES = {"queued", "running"}
VALIDATION_LEVELS = {"instantiate", "setup", "train_step"}
WORKFLOWS = set(WORKFLOW_SPECS)
JOB_REGISTRY = JobRegistry(ACTIVE_JOB_STATES, workspace_layout=WORKSPACE_LAYOUT)
_JOBS_LOCK = JOB_REGISTRY.lock
_JOBS = JOB_REGISTRY.jobs


SESSION = SessionService(
    examples_root=EXAMPLES_ROOT,
    workspace_layout=WORKSPACE_LAYOUT,
    job_registry=JOB_REGISTRY,
    max_log_tail_lines=MAX_LOG_TAIL_LINES,
    active_job_states=ACTIVE_JOB_STATES,
    validation_levels=VALIDATION_LEVELS,
    workflows=WORKFLOWS,
)

APP_SERVICE = AppService(workspace_layout=WORKSPACE_LAYOUT)
SCOUT_SERVICE = ScoutService(WORKSPACE_LAYOUT)
FIDOPT = FidoptAdapter(WORKSPACE_LAYOUT)


_SESSION_SWITCH_LOCK = threading.Lock()


def _activate_session(name: str) -> None:
    """Swap the module-level state onto another named session workspace.

    The job registry is rebuilt from that session's persisted jobs; callers must ensure no job is
    active first, otherwise the live subprocess handle would be dropped. The lock serialises
    concurrent switches (relevant for SSE/HTTP transports; stdio has a single client).
    """
    global WORKSPACE_LAYOUT, SESSION, APP_SERVICE, JOB_REGISTRY, _JOBS_LOCK, _JOBS
    with _SESSION_SWITCH_LOCK:
        _activate_session_locked(name)


def _activate_session_locked(name: str) -> None:
    global WORKSPACE_LAYOUT, SESSION, APP_SERVICE, SCOUT_SERVICE, FIDOPT, JOB_REGISTRY, _JOBS_LOCK, _JOBS
    # Build the full replacement state locally, then swap every global in one consecutive block:
    # a concurrent tool (SSE/HTTP transports) must never observe a half-built mix (new layout
    # with the old session) during construction, which includes disk IO for persisted jobs. Readers
    # that grab two globals back-to-back keep a nanosecond-scale window; stdio is single-client.
    workspace_layout = WorkspaceLayout(WORKSPACES_ROOT, name)
    job_registry = JobRegistry(ACTIVE_JOB_STATES, workspace_layout=workspace_layout)
    session = SessionService(
        examples_root=EXAMPLES_ROOT,
        workspace_layout=workspace_layout,
        job_registry=job_registry,
        max_log_tail_lines=MAX_LOG_TAIL_LINES,
        active_job_states=ACTIVE_JOB_STATES,
        validation_levels=VALIDATION_LEVELS,
        workflows=WORKFLOWS,
    )
    app_service = AppService(workspace_layout=workspace_layout)
    scout_service = ScoutService(workspace_layout)
    fidopt = FidoptAdapter(workspace_layout)
    WORKSPACE_LAYOUT = workspace_layout
    JOB_REGISTRY = job_registry
    _JOBS_LOCK = job_registry.lock
    _JOBS = job_registry.jobs
    SESSION = session
    APP_SERVICE = app_service
    SCOUT_SERVICE = scout_service
    FIDOPT = fidopt


def _read_text_tail(path: Path, max_lines: int = MAX_LOG_TAIL_LINES) -> str:
    return read_text_tail(path, max_lines=max_lines)


def _job_payload(job: Job) -> dict[str, Any]:
    return JOB_REGISTRY.payload(job, SESSION._isoformat)


def _write_workflow_config(
    workflow: WorkflowKind,
    content: str,
    overwrite: bool,
) -> dict[str, Any]:
    WORKSPACE_LAYOUT.ensure_session_workspace_exists()
    result = write_config(
        SESSION.config_path(workflow),
        content,
        overwrite,
        expected_root=workflow_root_name(workflow),
    )
    filename = WORKFLOW_CONFIG_FILES[workflow]
    return {
        "written": filename,
        **result,
        "schema_errors": result.get("schema_errors", []),
        # Written either way; a config with schema_errors is fixed and rewritten before anything runs it.
        "next_actions": (
            ["write_workflow_config", "describe_config_schema"]
            if "schema_errors" in result
            else ["check_config", f"run_{workflow}"]
        ),
    }


def _isoformat(timestamp: float | None) -> str | None:
    return SESSION._isoformat(timestamp)


def _normalize_int_list(value: int | list[int] | None, *, field_name: str) -> list[int] | None:
    if value is None:
        return None
    items = [value] if isinstance(value, int) else value
    if not items:
        raise ValueError(f"{field_name} cannot be an empty list.")
    for item in items:
        if item < 0:
            raise ValueError(f"{field_name} values must be >= 0.")
    return items


def _normalize_string_list(value: str | list[str] | None, *, field_name: str) -> list[str] | None:
    if value is None:
        return None
    items = [value] if isinstance(value, str) else value
    normalized = [item.strip() for item in items if item.strip()]
    if not normalized:
        raise ValueError(f"{field_name} cannot be empty.")
    return normalized


def _build_bearer_auth_provider(bearer_token: str | None) -> StaticTokenVerifier | None:
    token = (bearer_token or "").strip()
    if not token:
        return None
    return StaticTokenVerifier(
        tokens={
            token: {
                "client_id": "konfai-mcp",
                "scopes": [],
            }
        }
    )


def _configure_transport_auth(
    transport: Literal["stdio", "sse", "streamable-http"],
    *,
    bearer_token: str | None = None,
) -> StaticTokenVerifier | None:
    if transport == "stdio":
        mcp.auth = None
        return None
    auth_provider = _build_bearer_auth_provider(bearer_token)
    mcp.auth = auth_provider
    return auth_provider


class _LoopbackHostsOnly:
    """ASGI gate of an HTTP server bound to loopback with no bearer token: only a loopback Host reaches it,
    since a DNS-rebound page sends its own name as Host."""

    def __init__(self, app: Any) -> None:
        self._app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        host = dict(scope.get("headers", [])).get(b"host") if scope["type"] == "http" else None
        try:
            allowed = host is None or urlsplit(f"//{host.decode('latin-1')}").hostname in LOOPBACK_HOSTS
        except ValueError:
            allowed = False
        if allowed:
            await self._app(scope, receive, send)
            return
        refusal = "unknown host: connect through 127.0.0.1 or localhost, or start the server with a bearer token"
        await PlainTextResponse(refusal, status_code=400)(scope, receive, send)


_DEFAULT_TRANSPORT = os.environ.get("KONFAI_MCP_TRANSPORT", "stdio")
if _DEFAULT_TRANSPORT not in {"stdio", "sse", "streamable-http"}:
    _DEFAULT_TRANSPORT = "stdio"
_configure_transport_auth(
    cast(Literal["stdio", "sse", "streamable-http"], _DEFAULT_TRANSPORT),
    bearer_token=os.environ.get("KONFAI_MCP_BEARER_TOKEN"),
)


def _normalize_dataset_inputs(
    dataset_dir: str | None,
    dataset_dirs: str | list[str] | None,
) -> tuple[Path | None, list[Path] | None]:
    normalized_dirs = _normalize_string_list(dataset_dirs, field_name="dataset_dirs")
    dataset_path = Path(dataset_dir).expanduser().resolve() if dataset_dir is not None else None
    dataset_paths = (
        [Path(value).expanduser().resolve() for value in normalized_dirs] if normalized_dirs is not None else None
    )
    if dataset_path is None and not dataset_paths:
        raise ValueError("Provide dataset_dir or dataset_dirs.")
    return dataset_path, dataset_paths


def _job_devices(gpu: list[int] | None, cpu: int | None, cluster: dict[str, Any] | None = None) -> list[str]:
    """Device reservation for the job registry: disjoint sets may run concurrently.

    KonfAI defaults to CPU when no gpu is given, so None/empty gpu reserves 'cpu'; a SLURM job
    runs off-host and reserves a cluster slot instead of local devices.
    """
    if cluster is not None:
        return [f"slurm:{cluster['name']}"]
    if gpu:
        return [str(index) for index in gpu]
    return ["cpu"]


def _app_job_devices(gpu: list[int] | None, cpu: int | None) -> list[str]:
    """Device reservation for an APP job: konfai-apps defaults an omitted gpu to every visible CUDA
    device (``cuda_visible_devices()``), unlike core workflows which default to CPU: register what
    the job will actually hold so concurrent scheduling sees the real reservation."""
    if gpu is None:
        try:
            gpu = konfai_pkg.cuda_visible_devices()
        except Exception:
            gpu = None
    return _job_devices(gpu, cpu)


def _cpu_fallback_warnings(gpu: list[int] | None, cluster: dict[str, Any] | None, cpu: int | None) -> list[str]:
    """Factual notice when a LOCAL run omits gpu while CUDA devices are visible.

    KonfAI defaults to CPU when no gpu is given, so on a GPU host it silently trains on CPU. A SLURM job
    runs off-host, so the server's own CUDA visibility is irrelevant and no notice is emitted. The torch
    import is guarded so a torch-less / CPU-only host never raises.
    """
    if gpu or cpu or cluster is not None:  # cpu given: CPU was asked for, not fallen back to
        return []
    try:
        import torch

        if not torch.cuda.is_available():
            return []
        count = torch.cuda.device_count()
    except Exception:
        return []
    if count <= 0:
        return []
    return [
        f"No GPU selected; training will run on CPU although {count} CUDA device(s) are visible. "
        "Pass gpu=[0] to use the GPU."
    ]


def _resolve_train_config(config_file: str | None) -> Path:
    """Resolve the training config: the session Config.yml, or an alternate sibling (e.g. Config_GAN.yml)."""
    if config_file is None:
        config_path = SESSION.config_path("train")
        if not config_path.exists():
            raise ValueError("Config.yml not found. Write a training config first.")
        return config_path
    if Path(config_file).name != config_file or config_file in {".", ".."}:
        raise ValueError("config_file must be a direct child of the session workspace.")
    config_path = SESSION.workspace_dir() / config_file
    if not config_path.exists():
        raise ValueError(f"{config_file} not found in the session workspace.")
    validate_yaml_content(config_path.read_text(encoding="utf-8"), config_file, expected_root="Trainer")
    return config_path


def _resolve_transform_config(config_file: str | None) -> Path:
    """The session Transform.yml, or an alternate sibling (e.g. Transform_masks.yml): two chains need two files."""
    if config_file is None:
        config_path = SESSION.config_path("transform")
        if not config_path.exists():
            raise ValueError("Transform.yml not found. Write a transform config first.")
        return config_path
    if Path(config_file).name != config_file or config_file in {".", ".."}:
        raise ValueError("config_file must be a direct child of the session workspace.")
    config_path = SESSION.workspace_dir() / config_file
    if not config_path.exists():
        raise ValueError(f"{config_file} not found in the session workspace.")
    validate_yaml_content(config_path.read_text(encoding="utf-8"), config_file, expected_root="Transformer")
    return config_path


def _validate_cluster(cluster: dict[str, Any] | None) -> dict[str, Any] | None:
    if cluster is None:
        return None
    required = {"name", "memory", "num_nodes", "time_limit"}
    missing = sorted(required - set(cluster))
    unknown = sorted(set(cluster) - required)
    if missing or unknown:
        raise ValueError(
            f"cluster expects exactly the keys {sorted(required)} (submitit SLURM submission); "
            f"missing: {missing or 'none'}, unknown: {unknown or 'none'}."
        )
    return cluster


def _device_args(gpu: int | list[int] | None, cpu: int | None) -> list[str]:
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    if normalized_gpu is not None and cpu is not None:
        raise ValueError("gpu and cpu are mutually exclusive.")
    if normalized_gpu:
        return ["--gpu", *[str(device) for device in normalized_gpu]]
    if cpu is not None:
        if cpu <= 0:
            raise ValueError("cpu must be > 0.")
        return ["--cpu", str(cpu)]
    return []


def _runtime_job_spec(
    *,
    kind: WorkflowKind,
    config_path: Path,
    gpu: int | list[int] | None,
    cpu: int | None,
    overwrite: bool,
    quiet: bool,
    single_process: bool,
    tensorboard: bool = False,
    models: list[Path] | None = None,
    resume_model: Path | str | None = None,
    lr: float | None = None,
    cluster: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runner_command = WORKFLOW_SPECS[kind].command
    if resume_model is not None:
        if kind != "train":
            raise ValueError("resume_model is only valid for training jobs.")
        runner_command = "RESUME"
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    command = [
        "konfai_mcp.api",
        runner_command,
        "-c",
        str(config_path),
        *_device_args(normalized_gpu, cpu),
        *(["--models", *[str(path) for path in models]] if models else []),
        *(["--model", str(resume_model)] if resume_model is not None else []),
        *(["--lr", str(lr)] if lr is not None else []),
        *(["--overwrite"] if overwrite else []),
        *(["--quiet"] if quiet else []),
        *(["--tensorboard"] if tensorboard else []),
        *(["--single-process"] if single_process else []),
        *(["--cluster", str(cluster["name"])] if cluster else []),
    ]
    return {
        "command": command,
        "target": "konfai_mcp.runner:run_workflow_api",
        "kwargs": {
            "command": runner_command,
            "config": str(config_path),
            "models": [str(path) for path in models] if models else None,
            "model": str(resume_model) if resume_model is not None else None,
            "lr": lr,
            "gpu": normalized_gpu,
            "cpu": cpu,
            "overwrite": overwrite,
            "quiet": quiet,
            "tensorboard": tensorboard,
            "single_process": single_process,
            "cluster_kwargs": cluster,
        },
    }


def _launch_job(
    kind: WorkflowKind,  # workflow jobs only: an app job has no session YAML and goes through _launch_app_job
    command: list[str],
    config_path: Path,
    extra_manifest: dict[str, Any] | None = None,
    target: str | None = None,
    kwargs: dict[str, object] | None = None,
    devices: list[str] | None = None,
) -> dict[str, Any]:
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace_exists()
    WORKSPACE_LAYOUT.jobs_dir().mkdir(parents=True, exist_ok=True)
    run_name = SESSION.configured_run_name(kind, config_path)
    runtime_log_path = SESSION.runtime_log_path_for(kind, config_path)
    job = JOB_REGISTRY.launch(
        session=WORKSPACE_LAYOUT.current_session or "default",
        kind=kind,
        command=command,
        cwd=workspace,
        log_path=WORKSPACE_LAYOUT.jobs_dir() / f"{kind}_{uuid.uuid4().hex[:12]}.log",
        config_path=config_path,
        run_name=run_name,
        devices=devices,
        runtime_log_path=runtime_log_path,
        extra_manifest={**(extra_manifest or {}), "environment": _environment_snapshot()},
        target=target,
        kwargs={**(kwargs or {}), "cwd": str(workspace)},
    )
    payload = _job_payload(job)
    preflight = _vram_preflight(job.devices)
    if preflight is not None:
        payload["vram_preflight"] = preflight
    return payload


def _config_overrides(set_parameters: dict[str, Any] | None) -> list[str] | None:
    """Render NAME->VALUE tuning overrides as the ``NAME=VALUE`` strings konfai-apps' ``--set`` consumes.

    json.dumps keeps each value's type through the YAML re-parse in _apply_config_overrides: an int
    stays an int, but a string "true"/"1" stays a string instead of being coerced to a bool/int.
    """
    if not set_parameters:
        return None
    return [f"{name}={json.dumps(value)}" for name, value in set_parameters.items()]


def _case_names(kwargs: dict[str, Any]) -> dict[str, list[str | None]] | None:
    """``P000`` -> the idx-th file of every input group: konfai_apps stages cases positionally, the names of
    the source files would otherwise survive only in the log."""
    groups = kwargs.get("inputs") or (kwargs.get("extra") or {}).get("inputs")
    if groups is None and "fixed" in kwargs and "moving" in kwargs:  # a registration app: one pair per case
        groups = [kwargs["fixed"], kwargs["moving"]]
    if not isinstance(groups, list) or not groups or not all(isinstance(group, list) for group in groups):
        return None
    count = max(len(group) for group in groups)
    return {f"P{idx:03d}": [str(group[idx]) if idx < len(group) else None for group in groups] for idx in range(count)}


def _launch_app_job(spec: dict[str, Any]) -> dict[str, Any]:
    """Launch an app job (inference, evaluation, uncertainty, pipeline, fine-tune) from an AppService
    spec via the shared job registry.

    Unlike workflow jobs, an app job has no session YAML: it auto-creates the session workspace,
    tracks the run under the spec's kind, and carries its own runner target and kwargs.
    """
    kind = cast(JobKind, spec.get("kind", "infer"))  # an app kind: infer / evaluate / uncertainty / pipeline / finetune
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace()
    WORKSPACE_LAYOUT.jobs_dir().mkdir(parents=True, exist_ok=True)
    kwargs = dict(spec["kwargs"])
    # config_overrides live directly in kwargs (infer / finetune) or nested under extra (pipeline). Recording
    # them links this trial's tuned parameters to the score it produces and gates the refine next_actions.
    set_parameters = kwargs.get("config_overrides") or (kwargs.get("extra") or {}).get("config_overrides")
    job = JOB_REGISTRY.launch(
        session=WORKSPACE_LAYOUT.current_session or "default",
        kind=kind,
        command=spec["command"],
        cwd=workspace,
        log_path=WORKSPACE_LAYOUT.jobs_dir() / f"{kind}_{uuid.uuid4().hex[:12]}.log",
        config_path=workspace / f"app_{kind}.ref",
        run_name=spec["run_name"],
        devices=spec.get("devices")
        or _app_job_devices(
            spec["gpu"]
            if "gpu" in spec  # the spec says (a FidOpt job): its runner takes no gpu argument
            else kwargs.get("gpu")
            if kwargs.get("gpu") is not None
            else (kwargs.get("extra") or {}).get("gpu"),
            kwargs.get("cpu") if kwargs.get("cpu") is not None else (kwargs.get("extra") or {}).get("cpu"),
        ),
        runtime_log_path=None,
        extra_manifest={
            "app_ref": kwargs.get("ref"),
            "output": spec["output"],
            "cases": _case_names(kwargs),
            "set_parameters": set_parameters,
            "environment": _environment_snapshot(),
        },
        target=spec["target"],
        kwargs={**kwargs, "cwd": str(workspace)},
        set_parameters=set_parameters,
    )
    payload = _job_payload(job)
    payload["output"] = spec["output"]
    preflight = _vram_preflight(job.devices)
    if preflight is not None:
        payload["vram_preflight"] = preflight
    return payload


def _cancel_job_payload(job_id: str, wait_s: float = 5.0) -> dict[str, Any]:
    return JOB_REGISTRY.cancel(job_id, _isoformat, wait_s=wait_s)


def _round_gb(value: float | None) -> float | None:
    return None if value is None else round(value, 2)


def _gpu_devices(devices_index: list[int], devices_name: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Per-device VRAM (total/used/free GB) for the visible GPUs, reusing KonfAI's public VRAM helper.

    Free VRAM is the number that decides whether a training patch/batch fits, so it is broken down per
    device (the aggregate hides an imbalanced multi-GPU box). Never raises: a query failure leaves that
    device's VRAM fields null with one shared warning, so callers degrade gracefully.
    """
    warnings: list[str] = []
    devices: list[dict[str, Any]] = []
    for ordinal, index in enumerate(devices_index):
        used_gb: float | None = None
        total_gb: float | None = None
        try:
            used_gb, total_gb = konfai_get_vram([index])
        except Exception as exc:  # pragma: no cover - depends on host runtime
            message = f"Unable to inspect VRAM: {type(exc).__name__}: {exc}"
            if message not in warnings:
                warnings.append(message)
        free_gb = None if used_gb is None or total_gb is None else max(total_gb - used_gb, 0.0)
        devices.append(
            {
                "index": index,
                "name": devices_name[ordinal] if ordinal < len(devices_name) else None,
                "vram_total_gb": _round_gb(total_gb),
                "vram_used_gb": _round_gb(used_gb),
                "vram_free_gb": _round_gb(free_gb),
            }
        )
    return devices, warnings


def _recommended_device(devices: list[dict[str, Any]], devices_index: list[int]) -> dict[str, Any]:
    """Prefer the GPU with the most free VRAM; fall back to the first visible GPU, else CPU."""
    rankable = [device for device in devices if device["vram_free_gb"] is not None]
    if rankable:
        return {"gpu": [max(rankable, key=lambda device: device["vram_free_gb"])["index"]]}
    if devices_index:
        return {"gpu": [devices_index[0]]}
    return {"cpu": 1}


def _runtime_capabilities() -> dict[str, Any]:
    warnings: list[str] = []

    devices_index: list[int] = []
    devices_name: list[str] = []
    try:
        devices_index, devices_name = konfai_get_available_devices()
    except Exception as exc:  # pragma: no cover - depends on host runtime
        warnings.append(f"Unable to detect GPU devices: {type(exc).__name__}: {exc}")

    ram_used_gb: float | None = None
    ram_total_gb: float | None = None
    try:
        ram_used_gb, ram_total_gb = konfai_get_ram()
    except Exception as exc:  # pragma: no cover - depends on host runtime
        warnings.append(f"Unable to inspect RAM: {type(exc).__name__}: {exc}")

    devices, vram_warnings = _gpu_devices(devices_index, devices_name)
    warnings.extend(vram_warnings)

    return {
        "konfai_version": KONFAI_VERSION,
        "gpu": {
            "available": bool(devices_index),
            "visible_indices": devices_index,
            "visible_names": devices_name,
            "count": len(devices_index),
            "devices": devices,
        },
        "ram_gb": {"used": _round_gb(ram_used_gb), "total": _round_gb(ram_total_gb)},
        "recommended_device": _recommended_device(devices, devices_index),
        "warnings": warnings,
    }


def _vram_preflight(device_ids: list[str] | None) -> dict[str, Any] | None:
    """Free-VRAM snapshot for the GPUs a job will actually use, attached to its launch payload.

    This puts the OOM-deciding number in front of the agent *at launch* (where it can size the next
    run) instead of requiring a separate lookup. Returns None for CPU-only or device-less jobs, and
    never raises: monitoring must not block a launch.
    """
    if not device_ids:
        return None
    gpu_ids: list[int] = []
    for device_id in device_ids:
        try:
            gpu_ids.append(int(device_id))
        except (TypeError, ValueError):
            continue  # skip 'cpu' / non-numeric entries
    if not gpu_ids:
        return None
    try:
        visible_index, visible_names = konfai_get_available_devices()
        name_by_index = dict(zip(visible_index, visible_names, strict=False))
    except Exception:  # pragma: no cover - depends on host runtime
        name_by_index = {}
    devices, _ = _gpu_devices(gpu_ids, [])
    for device in devices:
        device["name"] = name_by_index.get(device["index"])
    return {
        "devices": devices,
        "guidance": (
            "vram_free_gb is the budget this run must fit. Training uses far more VRAM than inference for the "
            "same patch/batch (backprop activations + any loss network); if it OOMs, lower the config's "
            "Dataset.batch_size (and/or Patch.patch_size) and relaunch."
        ),
    }


def _environment_snapshot() -> dict[str, Any]:
    """Per-job environment record persisted in the manifest (Methods-grade provenance)."""
    import platform
    from importlib import metadata

    def version_of(distribution: str) -> str | None:
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            return None

    capabilities = _runtime_capabilities()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "konfai": KONFAI_VERSION,
        "packages": {name: version_of(name) for name in ("torch", "numpy", "SimpleITK", "fastmcp", "konfai-apps")},
        "gpus": capabilities["gpu"]["visible_names"],
        "captured_at": _isoformat(time.time()),
    }


@mcp.resource("server://info")
def server_info() -> dict[str, Any]:
    """Return a compact summary of the MCP server workspace and in-memory jobs."""
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    for job in jobs:
        JOB_REGISTRY.refresh(job)
    capabilities = _runtime_capabilities()
    transport = os.environ.get("KONFAI_MCP_TRANSPORT", "stdio")
    bearer_token = (os.environ.get("KONFAI_MCP_BEARER_TOKEN") or "").strip()
    return {
        "name": "KonfAI MCP",
        "konfai_version": KONFAI_VERSION,
        "transport": transport,
        "transport_options": {
            "stateless_http": _env_flag("KONFAI_MCP_STATELESS_HTTP"),
            "json_response": _env_flag("KONFAI_MCP_JSON_RESPONSE"),
        },
        "workspace_root": str(WORKSPACES_ROOT),
        "current_session": WORKSPACE_LAYOUT.current_session,
        "session_root": str(WORKSPACE_LAYOUT.workspace_dir()),
        "sessions": WORKSPACE_LAYOUT.available_sessions(),
        "session_workspace_initialized": WORKSPACE_LAYOUT.session_workspace_exists(),
        "jobs": {
            "total": len(jobs),
            "active": len([job for job in jobs if job.status in ACTIVE_JOB_STATES]),
        },
        "runtime": {
            "gpu_available": capabilities["gpu"]["available"],
            "visible_gpus": capabilities["gpu"]["visible_indices"],
            "recommended_device": capabilities["recommended_device"],
        },
        "auth": {
            "configured": bool(bearer_token),
            "scheme": "bearer" if bearer_token else None,
            "protected_transports": ["sse", "streamable-http"] if bearer_token else [],
            "enforced_on_current_transport": bool(bearer_token) and transport != "stdio",
        },
        "resources": {
            "capabilities": "server://capabilities",
            "tool_index": "guide://tool-index",
            "config_design": "guide://config-design",
            "docs_index": "docs://index",
        },
    }


@mcp.resource("server://capabilities")
def server_capabilities() -> dict[str, Any]:
    """Describe the runtime resources visible to the MCP server for device selection."""
    return _runtime_capabilities()


@mcp.resource("guide://tool-index")
async def read_tool_index() -> dict[str, Any]:
    """Read the guide to the MCP tool and prompt surface, generated from the registry so it can never drift."""
    tools = await mcp.list_tools()
    prompts = await mcp.list_prompts()
    return {
        "topic": "tool_index",
        "generated_from_registry": True,
        "tool_count": len(tools),
        "tools": {tool.name: tool.description for tool in sorted(tools, key=lambda tool: tool.name)},
        "prompts": {prompt.name: prompt.description for prompt in sorted(prompts, key=lambda prompt: prompt.name)},
    }


@mcp.resource("guide://config-design")
def read_config_design_summary() -> dict[str, Any]:
    """Read the compact KonfAI config-design summary first, then go into docs if needed."""
    return config_design_summary()


@mcp.resource("docs://index")
def read_docs_index() -> dict[str, Any]:
    """List the broader reasoning docs available through the MCP server."""
    return docs_index()


@mcp.resource("docs://patching")
def read_patching_doc() -> dict[str, Any]:
    """Read the detailed KonfAI patching doc."""
    return patching_rules()


@mcp.resource("docs://modeling")
def read_modeling_doc() -> dict[str, Any]:
    """Read the detailed KonfAI modeling doc."""
    return modeling_rules()


@mcp.resource("docs://configuration")
def read_configuration_doc() -> dict[str, Any]:
    """Read the detailed KonfAI configuration doc."""
    return configuration_rules()


@mcp.resource("docs://prediction")
def read_prediction_doc() -> dict[str, Any]:
    """Read the prediction authoring doc: TTA, multi-model ensembles, outputs_dataset reassembly."""
    return prediction_rules()


@mcp.resource("docs://compute")
def read_compute_doc() -> dict[str, Any]:
    """Read the compute doc: device selection, DDP semantics, memory knobs, SLURM submission."""
    return compute_rules()


@mcp.resource("docs://dataset-mapping")
def read_dataset_mapping_doc() -> dict[str, Any]:
    """Read the dataset-to-task mapping doc for clarifying inputs, targets, and support groups."""
    return dataset_mapping_doc()


@mcp.resource("docs://examples")
def read_examples_doc() -> dict[str, Any]:
    """Read how example templates should be used by an agent."""
    return examples_doc(EXAMPLES_ROOT)


@mcp.resource("templates://list")
def list_templates() -> list[str]:
    """List example templates that can seed the current session workspace."""
    return available_templates(EXAMPLES_ROOT)


@mcp.resource("template://{name}/summary")
def read_template_summary(name: str) -> dict[str, Any]:
    """Read the compact template summary, including config/model hints, before opening broader docs."""
    return template_guidance_summary(EXAMPLES_ROOT, name, WORKFLOWS)


@mcp.prompt(
    name="solve_task",
    description="Route a dataset+goal request: use an existing app, fine-tune one, or train from scratch.",
)
def prompt_solve_task(task: str, dataset_summary: str = "") -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": SOLVE_TASK_PROMPT.format(task=task, dataset_summary=dataset_summary or "(not provided)"),
        }
    ]


@mcp.prompt(
    name="clarify_task_and_groups",
    description="Ask the user the minimum questions needed to map dataset groups to a KonfAI task.",
)
def prompt_clarify_task_and_groups(task: str, dataset_summary: str = "") -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": CLARIFY_TASK_AND_GROUPS_PROMPT.format(
                task=task, dataset_summary=dataset_summary or "(not provided)"
            ),
        }
    ]


@mcp.prompt(
    name="plan_config_strategy",
    description="Plan a KonfAI config-writing strategy from task, dataset summary, and modeling intent.",
)
def prompt_design_config_strategy(
    task: str,
    dataset_summary: str,
    modeling_intent: str = "undecided",
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": PLAN_CONFIG_STRATEGY_PROMPT.format(
                task=task, modeling_intent=modeling_intent, dataset_summary=dataset_summary
            ),
        }
    ]


@mcp.prompt(
    name="debug_config_warning",
    description="Reason about KonfAI semantic warnings and propose the next checks before editing YAML.",
)
def prompt_debug_config_warning(
    warning_summary: str,
    config_summary: str = "",
) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": DEBUG_CONFIG_WARNING_PROMPT.format(
                warning_summary=warning_summary, config_summary=config_summary or "(not provided)"
            ),
        }
    ]


@mcp.resource("sessions://list")
def list_sessions() -> list[str]:
    """List session workspaces available under the workspace root."""
    return WORKSPACE_LAYOUT.available_sessions()


@mcp.resource("session://current/summary")
def read_session_summary() -> dict[str, Any]:
    """Read the current summary for the current session workspace."""
    return SESSION.session_summary()


@mcp.resource("session://current/config/{workflow}")
def read_workflow_config_resource(workflow: WorkflowKind) -> str:
    """Read one current-session config chosen by workflow."""
    return read_text(SESSION.config_path(workflow))


@mcp.resource("session://current/log")
def read_session_log() -> str:
    """Read the latest available session log tail."""
    path = SESSION.discover_log_path()
    if path is None:
        return ""
    return _read_text_tail(path)


@mcp.resource("session://current/metrics")
def read_session_metrics() -> dict[str, Any]:
    """Read the latest evaluation metrics for the current session as structured JSON."""
    return SESSION.read_metrics_payload()


@mcp.resource("job://{job_id}/status")
def read_job_status(job_id: str) -> dict[str, Any]:
    """Read the latest status payload for one job."""
    return _job_payload(JOB_REGISTRY.get(job_id))


@mcp.resource("job://{job_id}/log")
def read_job_log_resource(job_id: str) -> str:
    """Read the latest job log tail."""
    return _read_text_tail(JOB_REGISTRY.get(job_id).log_path)


@mcp.resource("job://{job_id}/manifest")
def read_job_manifest(job_id: str) -> dict[str, Any]:
    """Read the immutable manifest captured when the job was launched."""
    job = JOB_REGISTRY.get(job_id)
    if job.manifest_path is None or not job.manifest_path.exists():
        return {}
    text = read_text(job.manifest_path)
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError:
        manifest = {"raw": text}
    return {"path": str(job.manifest_path), "manifest": manifest}


def _statistics_failure_reason(group: str, extension: str, exc: Exception) -> str:
    """Explain why a scanned group produced no statistics, so the agent is never left with a silent gap."""
    detail = str(exc).strip()
    if isinstance(exc, DatasetGroupUnreadableError):
        cases = "; ".join(f"{name} -> {message}" for name, message in exc.case_errors.items())
        return (
            f"Group '{group}' is CORRUPT/UNREADABLE, not mis-structured: every sampled file exists on disk but "
            f"the '{extension}' backend reader raised on all of them. This is a file-content problem (truncated, "
            "empty, or non-image bytes): do NOT restructure the dataset or change the format token to fix it; "
            f"inspect or replace the offending files. Per-case reader errors: {cases}."
        )
    if isinstance(exc, ValueError) and "not found" in detail.lower():
        return (
            f"No readable cases for group '{group}' with format token '{extension}'. The structure scan found "
            "this group by filename, but the KonfAI dataset reader enumerated zero cases. Common causes: a flat "
            "directory (files are not per-case subdirectories), a DICOM series directory without series tags, an "
            "OME-Zarr/HDF5 store handed in as the root, or a token/backend mismatch: the read backend is chosen "
            "by the format token (h5/omezarr/dicom vs SimpleITK), so a '.h5'/'.zarr'/DICOM group needs its own "
            "matching token (often via a separate dataset_filenames entry)."
        )
    return f"Statistics for group '{group}' could not be computed ({type(exc).__name__}): {detail or 'read failed'}."


def _tool_inspect_dataset(
    dataset_dir: str,
    groups: list[str] | None = None,
    extension: str | None = None,
    max_cases_per_group: int = 10,
    seed: int = 0,
    include_stats: bool = True,
) -> dict[str, Any]:
    """Inspect one chosen dataset root and return the structure an agent needs before designing configs."""
    dataset_path = Path(dataset_dir).expanduser().resolve()
    payload = SESSION.infer_dataset_structure_payload(dataset_path)
    if not include_stats:
        # The structure payload already carries its own next_actions (browse/inspect/design/init).
        return payload
    selected_groups = sorted(groups) if groups else sorted(payload["groups"])
    detected_extensions = payload["detected_extensions"]
    warnings: list[str] = []
    if extension is not None:
        selected_extension = extension
    elif detected_extensions:
        selected_extension = detected_extensions[0]
    else:
        selected_extension = "mha"
        warnings.append(
            "No supported dataset extension was detected; statistics defaulted to 'mha' as a supported output hint."
        )

    statistics: dict[str, Any] = {}
    missing_groups: list[str] = []
    missing_reasons: dict[str, str] = {}
    for group in selected_groups:
        try:
            group_statistics = SESSION.compute_dataset_group_statistics(
                dataset_path,
                group,
                extension=selected_extension,
                max_cases=max_cases_per_group if max_cases_per_group > 0 else None,
                seed=seed,
            )
        except Exception as exc:
            # Never drop a group's stats silently: the structure scan found this group, so an empty result
            # must carry a reason the agent can act on (wrong backend token, un-enumerable layout, corrupt file).
            missing_groups.append(group)
            missing_reasons[group] = _statistics_failure_reason(group, selected_extension, exc)
            continue
        # dataset_path, extension, group and total_cases are already the group's entry in `groups`, which
        # this joins; `sample_names` says which cases were drawn, which nothing downstream acts on.
        statistics[group] = {
            key: value
            for key, value in group_statistics.items()
            if key not in {"dataset_path", "extension", "group", "total_cases", "sample_names", "sampled"}
        }

    # One object per group: what it holds, what it is missing, and what its voxels look like. Splitting
    # those across sibling maps made the reader join them by key, and made the payload say each group's
    # name four times.
    for group, group_statistics in statistics.items():
        payload["groups"].setdefault(group, {}).update(group_statistics)
    # what a reader notices at once and a config would silently build on: a mask of ones, twice the same volumes,
    # two grids
    for group, group_statistics in statistics.items():
        labels = group_statistics.get("labels") or {}
        if labels.get("count") == 1:
            value = labels["unique"][0]
            warnings.append(
                f"group '{group}' holds only 0 in every sampled case: as a mask it is empty (a metric or a validation "
                "'inside' it covers no voxel)"
                if value == 0
                else f"group '{group}' holds the single value {value} in every sampled case: as a mask it restricts "
                "nothing (a metric or a validation 'inside' it is whole-volume)"
            )
    fingerprints = {
        group: json.dumps(group_statistics.get("statistics"), sort_keys=True, default=str)
        for group, group_statistics in statistics.items()
        if group_statistics.get("statistics")
    }
    for (group_a, print_a), (group_b, print_b) in itertools.combinations(fingerprints.items(), 2):
        if print_a == print_b:
            warnings.append(
                f"groups '{group_a}' and '{group_b}' have identical statistics on the sample: the same volumes?"
            )
    grids = {}
    for group, group_statistics in statistics.items():
        spacing = (group_statistics.get("statistics") or {}).get("spacing")
        mean = spacing.get("mean") if isinstance(spacing, dict) else spacing
        if mean is not None:
            grids[group] = json.dumps([round(float(v), 3) for v in mean]) if isinstance(mean, list) else str(mean)
    if len(set(grids.values())) > 1:
        warnings.append(
            "the groups do not share one grid (spacing differs): "
            + "; ".join(f"{g}: {v}" for g, v in grids.items())
            + ". A transform or Resample is needed before they are used together."
        )
    payload["statistics_missing_groups"] = missing_groups
    if missing_reasons:
        # one paragraph per distinct reason: a flat folder of forty files is forty groups with the same reason
        first_group_by_reason: dict[str, str] = {}
        for group, reason in missing_reasons.items():
            first = first_group_by_reason.setdefault(reason, group)
            if first != group:
                missing_reasons[group] = f"same reason as group '{first}'"
        payload["statistics_missing_reasons"] = missing_reasons
    payload["statistics_extension"] = selected_extension
    payload["statistics_extension_note"] = (
        "Within the SimpleITK family (mha/nii/nrrd/gipl/hdr/...) reads are extension-agnostic and this token is "
        "only a hint. But h5/omezarr/dicom select a distinct backend BY this token: for those, the token must "
        "match the files (use a separate dataset_filenames entry per format/backend)."
    )
    if warnings:
        payload["warnings"] = [*(payload.get("warnings") or []), *warnings]
    payload["next_actions"] = [
        "inspect_dataset",
        "prepare_dataset_aliases",
        "design_config_strategy",
        "initialize_session",
    ]
    return round_floats(payload)


@_tool(description=(TOOL_DESCRIPTIONS["design_config_strategy"]))
def design_config_strategy(
    task: Annotated[
        str, Field(description="User task description (e.g. 'segment the liver on CT'); must be non-empty.")
    ],
    dataset_dir: Annotated[
        str | None, Field(description="Single dataset root path (provide this or dataset_dirs).")
    ] = None,
    dataset_dirs: Annotated[
        str | list[str] | None,
        Field(description="One or several dataset root paths (string or list) merged into the strategy."),
    ] = None,
    group_roles: Annotated[
        dict[str, str] | None,
        Field(description="Mapping of dataset group name -> role: 'input', 'target', or 'support'."),
    ] = None,
    workflows: Annotated[
        str | list[str] | None,
        Field(
            description="Workflow name(s) to plan for: train/prediction/evaluation/transform"
            " (string or list; default: every workflow that has a config file)."
        ),
    ] = None,
    modeling_intent: Annotated[
        Literal["2d", "2.5d", "3d", "undecided"],
        Field(description="Spatial modeling mode driving the patching considerations (default 'undecided')."),
    ] = "undecided",
    example: Annotated[
        str | None, Field(description="Example template name to anchor the plan (must exist under examples/).")
    ] = None,
    extension: Annotated[
        str | None, Field(description="Format token for the dataset entry hints (default: first detected extension).")
    ] = None,
) -> dict[str, Any]:
    """Build a config-writing strategy from the user task and one or more inspected dataset roots."""
    dataset_path, dataset_paths = _normalize_dataset_inputs(dataset_dir, dataset_dirs)
    payload = SESSION.design_config_strategy_payload(
        dataset_path,
        task=task,
        dataset_dirs=dataset_paths,
        group_roles=group_roles,
        workflows=workflows,
        modeling_intent=modeling_intent,
        example=example,
        extension=extension,
    )
    return payload


@_tool(description=(TOOL_DESCRIPTIONS["inspect_object_signature"]))
def inspect_object_signature(
    classpath: Annotated[
        str,
        Field(
            description="Builtin name, local 'File:Class' (resolved in the session workspace, parsed statically), or installed 'package.module:Class' (imported in an isolated subprocess)."
        ),
    ],
) -> dict[str, Any]:
    """Inspect one configurable object classpath and return signature details when possible."""
    workspace_dir = WORKSPACE_LAYOUT.workspace_dir()
    if classpath_requires_import(classpath, workspace_dir):
        # Reading an installed-library signature imports its module; run that in a spawn subprocess so a
        # heavy/slow/crashing/OOM import cannot take down the long-lived server (AGENTS.md: code that
        # imports/executes runs isolated). Static YAML-model and local File:Class classpaths never import,
        # so they stay in-process to avoid the multi-second spawn cost on the common path.
        summary = _run_api_in_subprocess(
            "konfai_mcp.server_support:summarize_classpath_signature",
            {"classpath": classpath, "workspace_dir": workspace_dir},
        )
    else:
        summary = summarize_classpath_signature(classpath, workspace_dir=workspace_dir)
    return {
        **summary,
        "session": WORKSPACE_LAYOUT.current_session,
        "next_actions": (
            ["check_config"]
            if summary.get("ok")
            else ["write_session_file", "write_workflow_config", "summarize_session"]
        ),
    }


@_tool(description=(TOOL_DESCRIPTIONS["list_components"]))
def list_components(
    kind: Annotated[
        str,
        Field(
            description=f"Component kind, one of {COMPONENT_KINDS}; aliases accepted (loss/metric -> criterion, plurals)."
        ),
    ],
) -> dict[str, Any]:
    """Enumerate the available KonfAI components of one kind (loss/metric/transform/augmentation/reduction/scheduler/model/block)."""
    return {**_catalog_list_components(kind), "session": WORKSPACE_LAYOUT.current_session}


@_tool(description=(TOOL_DESCRIPTIONS["describe_konfai_capabilities"]), meta=ALWAYS_LOAD)
def describe_konfai_capabilities() -> dict[str, Any]:
    """Overview of what KonfAI can do and which MCP primitive to use for each capability."""
    return _describe_konfai_capabilities()


@_tool(description=(TOOL_DESCRIPTIONS["describe_config_schema"]))
def describe_config_schema(
    workflow: Annotated[
        str,
        Field(description=workflow_choice_description("Workflow whose schema to describe") + " Aliases accepted."),
    ],
    path: Annotated[
        str | None,
        Field(
            description="Dot-separated YAML keys drilling into a nested config level (e.g. 'Dataset.Patch' or 'Model'); omit for the top level."
        ),
    ] = None,
) -> dict[str, Any]:
    """Describe one level of a workflow's config schema, generated from the reflection engine (no drift)."""
    return _describe_config_schema(workflow, path=path)


@_tool(description=(TOOL_DESCRIPTIONS["describe_extension_points"]))
def describe_extension_points(
    kind: Annotated[
        str | None,
        Field(
            description="Extension kind: loss/metric/model/augmentation/transform/scheduler/pretrained (aliases accepted); omit for all."
        ),
    ] = None,
) -> dict[str, Any]:
    """Describe how to plug a new/external component into KonfAI (base class, contract, classpath syntax)."""
    return _describe_extension_points(kind)


@mcp.resource("apps://catalog")
def apps_catalog_resource() -> dict[str, Any]:
    """Return the resolved app-source catalogue (shipped default + workspace file + env override)."""
    refs, provenance = APP_SERVICE.resolve_catalog()
    return {"apps": refs, "count": len(refs), "sources": provenance}


@_tool(description=(TOOL_DESCRIPTIONS["list_apps"]), meta=ALWAYS_LOAD)
def list_apps(
    repos: Annotated[
        list[str] | None,
        Field(
            description="Ad-hoc override list of app references / HuggingFace repo ids checked instead of the catalogue."
        ),
    ] = None,
    include_summary: Annotated[
        bool,
        Field(
            description="Also resolve each app's manifest for display_name/short_description/inputs/outputs (slower, best-effort)."
        ),
    ] = False,
    force_update: Annotated[
        bool, Field(description="Refresh cached HuggingFace listings instead of reusing the local cache.")
    ] = False,
) -> dict[str, Any]:
    """List published KonfAI apps from the referenced catalogue so the agent can pick one before training."""
    return {**APP_SERVICE.list_apps(repos=repos, include_summary=include_summary, force_update=force_update)}


def _tool_export_app(
    ref: str,
    path: str,
    display_name: str | None = None,
    set_parameters: dict[str, Any] | None = None,
    force_update: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Save a resolved app (optionally with tuned parameters) as a local, editable bundle."""
    return APP_SERVICE.export_app(
        ref,
        path,
        display_name=display_name,
        config_overrides=_config_overrides(set_parameters),
        force_update=force_update,
        overwrite=overwrite,
    )


def _tool_import_app(
    ref: str,
    allow_untrusted_code: bool = False,
    display_name: str | None = None,
    set_parameters: dict[str, Any] | None = None,
    force_update: bool = False,
) -> dict[str, Any]:
    """Import a resolved app into the session as a normal KonfAI experiment (config + code + checkpoints)."""
    return APP_SERVICE.import_app(
        ref,
        allow_untrusted_code=allow_untrusted_code,
        display_name=display_name,
        config_overrides=_config_overrides(set_parameters),
        force_update=force_update,
    )


# Parameter descriptions shared by the app-execution tools below (one wording, two tools).
_APP_REF_DESC = (
    "App id 'repo_id:app_name' or local app folder path (local/HuggingFace apps only), '#preset' after it to run "
    "one of the app's presets (describe_app lists them)."
)
_APP_TRUST_DESC = (
    "Only for an app outside the catalogue (list_apps): True accepts that it imports its Python code and "
    "pip-installs its requirements, for this call. An app of a catalogue source needs nothing."
)
_APP_GPU_DESC = "GPU indices to run on (default: every visible GPU); an empty list forces CPU."
_APP_CPU_DESC = "Worker processes on CPU (KonfAI --cpu; 1 is one plain process); set without gpu, the run stays on CPU."
_RUN_CPU_DESC = (
    "Worker processes on CPU (KonfAI --cpu; 1 is one plain process); excludes gpu. Both omitted: one CPU process."
)
_APP_FORCE_UPDATE_DESC = "Re-download the app files instead of reusing the local cache."
_APP_TTA_DESC = "Number of test-time augmentations (0 disables; see the app's maximum_tta)."
_APP_ENSEMBLE_DESC = "Number of checkpoints to ensemble; 0 with no ensemble_models uses every app checkpoint."
_APP_ENSEMBLE_MODELS_DESC = "Explicit checkpoint names to ensemble (see describe_app checkpoints; overrides ensemble)."
_APP_PATCH_SIZE_DESC = "Force the inference patch size (overrides the app's config default)."
_APP_MAX_VOXELS_DESC = (
    "Voxels a pass holds before KonfAI resamples or tiles it (default: sized from the free GPU memory and the RAM "
    "budget)."
)
_APP_BATCH_SIZE_DESC = (
    "Force the inference batch size (overrides the app's config, whose `batch_size: 0` measures it on the GPU)."
)
_APP_SET_PARAMETERS_DESC = (
    "Model tuning NAME->VALUE overrides (e.g. {'iterations': 300}); see describe_app(parameters=True). A dotted "
    "config path works too (e.g. {'Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.Standardize.mean': "
    "1024} to insert or set a transform parameter)."
)
_APP_MASK_DESC = "Mask volumes as GROUPS restricting the evaluated region."


# What each run_app action reads beyond ref, inputs, output and the device and trust parameters.
_APP_ACTION_PARAMETERS: dict[str, set[str]] = {
    "infer": {
        "tta",
        "ensemble",
        "ensemble_models",
        "patch_size",
        "max_voxels",
        "batch_size",
        "set_parameters",
        "uncertainty",
    },
    "evaluate": {"gt", "mask", "evaluation_file"},
    "uncertainty": {"uncertainty_file"},
    "pipeline": {
        "gt",
        "mask",
        "tta",
        "ensemble",
        "ensemble_models",
        "patch_size",
        "batch_size",
        "set_parameters",
        "uncertainty",
    },
}


@_tool(description=(TOOL_DESCRIPTIONS["run_app"]), meta=ALWAYS_LOAD)
def run_app(
    ref: Annotated[str, Field(description=_APP_REF_DESC)],
    action: Annotated[
        Literal["infer", "evaluate", "uncertainty", "pipeline"],
        Field(
            description="infer: predictions; evaluate: score the inputs against gt with the app's evaluation config; "
            "uncertainty: maps from multi-channel inference stacks; pipeline: infer, then evaluate when gt is given, "
            "then uncertainty."
        ),
    ],
    inputs: Annotated[
        list[list[str]],
        Field(
            description="Input GROUPS: one inner list per input channel/modality, each a list of file or directory "
            "paths, paired by order across groups (evaluate: the predictions; uncertainty: the inference stacks; a "
            "registration app: the fixed images, the moving images, then optionally the fixed masks and the moving "
            "masks)."
        ),
    ],
    output: Annotated[
        str | None,
        Field(
            description="Output directory inside the session workspace (default: a unique directory under "
            "AppOutputs/, AppEvaluations/, AppUncertainties/ or AppPipelines/)."
        ),
    ] = None,
    gt: Annotated[
        list[list[str]] | None,
        Field(description="evaluate, pipeline: ground-truth volumes as GROUPS, paired with inputs by order."),
    ] = None,
    mask: Annotated[
        list[list[str]] | None,
        Field(description="evaluate, pipeline: " + _APP_MASK_DESC),
    ] = None,
    tta: Annotated[int | None, Field(description="infer, pipeline: " + _APP_TTA_DESC)] = None,
    ensemble: Annotated[int | None, Field(description="infer, pipeline: " + _APP_ENSEMBLE_DESC)] = None,
    ensemble_models: Annotated[
        list[str] | None, Field(description="infer, pipeline: " + _APP_ENSEMBLE_MODELS_DESC)
    ] = None,
    patch_size: Annotated[list[int] | None, Field(description="infer, pipeline: " + _APP_PATCH_SIZE_DESC)] = None,
    max_voxels: Annotated[int | None, Field(description="infer: " + _APP_MAX_VOXELS_DESC)] = None,
    batch_size: Annotated[int | None, Field(description="infer, pipeline: " + _APP_BATCH_SIZE_DESC)] = None,
    set_parameters: Annotated[
        dict[str, Any] | None, Field(description="infer, pipeline: " + _APP_SET_PARAMETERS_DESC)
    ] = None,
    uncertainty: Annotated[
        bool | None,
        Field(
            description="infer: keep the multi-channel inference stacks an uncertainty action consumes (default "
            "False); pipeline: run the uncertainty stage (default True)."
        ),
    ] = None,
    evaluation_file: Annotated[
        str | None, Field(description="evaluate: which evaluation config of the app to run (default 'Evaluation.yml').")
    ] = None,
    uncertainty_file: Annotated[
        str | None,
        Field(description="uncertainty: which uncertainty config of the app to run (default 'Uncertainty.yml')."),
    ] = None,
    gpu: Annotated[list[int] | None, Field(description=_APP_GPU_DESC)] = None,
    cpu: Annotated[int | None, Field(description=_APP_CPU_DESC)] = None,
    allow_untrusted_code: Annotated[bool, Field(description=_APP_TRUST_DESC)] = False,
    force_update: Annotated[bool, Field(description=_APP_FORCE_UPDATE_DESC)] = False,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Run a published KonfAI app on the user's data, as published, as a tracked job (local / HuggingFace)."""
    given = {
        "gt": gt,
        "mask": mask,
        "tta": tta,
        "ensemble": ensemble,
        "ensemble_models": ensemble_models,
        "patch_size": patch_size,
        "max_voxels": max_voxels,
        "batch_size": batch_size,
        "set_parameters": set_parameters,
        "uncertainty": uncertainty,
        "evaluation_file": evaluation_file,
        "uncertainty_file": uncertainty_file,
    }
    stray = {name for name, value in given.items() if value is not None} - _APP_ACTION_PARAMETERS[action]
    if stray:
        raise ValueError(
            f"run_app action '{action}' does not read {', '.join(sorted(stray))}; it reads "
            f"{', '.join(sorted(_APP_ACTION_PARAMETERS[action]))}."
        )
    common: dict[str, Any] = {
        "ref": ref,
        "inputs": inputs,
        "output": output,
        "gpu": gpu,
        "cpu": cpu,
        "allow_untrusted_code": allow_untrusted_code,
        "force_update": force_update,
    }
    if action == "evaluate":
        spec = APP_SERVICE.prepare_evaluate(
            **common, gt=gt or [], mask=mask, evaluation_file=evaluation_file or "Evaluation.yml"
        )
    elif action == "uncertainty":
        spec = APP_SERVICE.prepare_uncertainty(**common, uncertainty_file=uncertainty_file or "Uncertainty.yml")
    else:
        model: dict[str, Any] = {
            "tta": tta or 0,
            "ensemble": ensemble or 0,
            "ensemble_models": ensemble_models,
            "patch_size": patch_size,
            "batch_size": batch_size,
            "config_overrides": _config_overrides(set_parameters),
        }
        if action == "infer":
            spec = APP_SERVICE.prepare_infer(**common, **model, max_voxels=max_voxels, uncertainty=bool(uncertainty))
        else:
            spec = APP_SERVICE.prepare_pipeline(
                **common, **model, gt=gt, mask=mask, uncertainty=uncertainty is not False
            )
    return _launched(_launch_app_job(spec), wait, timeout_s)


@_tool(description=(TOOL_DESCRIPTIONS["run_registration_evaluate"]))
def run_registration_evaluate(
    transforms: Annotated[
        list[str] | None,
        Field(
            description="The registration's Transform.h5 (from run_app's infer output, <case>/Transform.h5)."
            " Omit it to score the pair as it is: the misalignment before registration."
        ),
    ] = None,
    fixed_images: Annotated[list[str] | None, Field(description="Fixed images, for MAE.")] = None,
    moving_images: Annotated[
        list[str] | None, Field(description="ORIGINAL moving images, for MAE (same modality only).")
    ] = None,
    fixed_seg: Annotated[list[str] | None, Field(description="Fixed label maps, for Dice.")] = None,
    moving_seg: Annotated[list[str] | None, Field(description="ORIGINAL moving label maps, for Dice.")] = None,
    fixed_landmarks: Annotated[
        list[str] | None, Field(description="Fixed landmark files (.fcsv/.json/.txt), for TRE.")
    ] = None,
    moving_landmarks: Annotated[
        list[str] | None, Field(description="Moving landmark files, the same points in order, for TRE.")
    ] = None,
    mask: Annotated[list[str] | None, Field(description="Fixed-grid masks restricting MAE.")] = None,
    output: Annotated[
        str | None,
        Field(description="Output directory (default: a unique dir under the session workspace AppEvaluations/)."),
    ] = None,
    gpu: Annotated[list[int] | None, Field(description=_APP_GPU_DESC)] = None,
    cpu: Annotated[int | None, Field(description=_APP_CPU_DESC)] = None,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Score a registration through its transform (impact-reg-konfai eval), as a tracked job."""
    return _launched(
        _launch_app_job(
            APP_SERVICE.prepare_registration_evaluate(
                transforms=transforms,
                fixed_images=fixed_images,
                moving_images=moving_images,
                fixed_seg=fixed_seg,
                moving_seg=moving_seg,
                fixed_landmarks=fixed_landmarks,
                moving_landmarks=moving_landmarks,
                mask=mask,
                output=output,
                gpu=gpu,
                cpu=cpu,
            )
        ),
        wait,
        timeout_s,
    )


_SCOUT_TASK_DESC = "segmentation, registration or synthesis."
_SCOUT_INPUTS_DESC = (
    "Host paths by role. segmentation: image, prediction, truth, mask. registration: fixed, moving, field (a "
    "displacement image in mm on the fixed grid) or transform (an ITK transform file), fixed_labels, moving_labels, "
    "warped_labels, fixed_landmarks, moving_landmarks, fixed_mask. synthesis: source, synthetic, target, mask."
)


@_tool(description=(TOOL_DESCRIPTIONS["run_scout_inspection"]))
def run_scout_inspection(
    task: Annotated[Literal["segmentation", "registration", "synthesis"], Field(description=_SCOUT_TASK_DESC)],
    inputs: Annotated[dict[str, str], Field(description=_SCOUT_INPUTS_DESC)],
    name: Annotated[
        str | None, Field(description="The inspection's name (default: task and first input's stem).")
    ] = None,
    labels: Annotated[dict[str, str] | None, Field(description="Label value -> name, e.g. {'1': 'liver'}.")] = None,
    evaluation: Annotated[
        list[str] | None,
        Field(description="KonfAI Eval Metric_*.json files whose values for this case Scout starts from."),
    ] = None,
    notes: Annotated[
        str, Field(description="What the model should know: modality, dataset, the method inspected.")
    ] = "",
    provider: Annotated[
        Literal["anthropic", "openai", "claude-code", "codex", "scout", "mock"],
        Field(
            description="anthropic (Claude, API key), openai (GPT or an OpenAI-compatible local server), claude-code "
            "(Claude under this machine's Claude Code login), codex (GPT under its Codex login), scout (KonfAI Scout's "
            "own model, served on this machine by vLLM: give gpu, standard depth only), mock (no model)."
        ),
    ] = "anthropic",
    model: Annotated[str | None, Field(description="The model id; the provider's default when omitted.")] = None,
    base_url: Annotated[
        str | None, Field(description="An OpenAI-compatible server (a local VLM) for the openai provider.")
    ] = None,
    depth: Annotated[
        Literal["quick", "standard", "deep"],
        Field(description="quick: a cheap first pass; deep: more calls, more effort, a blind second reading."),
    ] = "standard",
    mode: Annotated[
        Literal["active", "fixed"], Field(description="active exploration, or a fixed set of views.")
    ] = "active",
    max_usd: Annotated[float | None, Field(description="Cost limit, when the model's price is known.")] = None,
    allow_cloud_images: Annotated[
        bool, Field(description="Authorise sending images of the case to a cloud API.")
    ] = False,
    local_provider: Annotated[bool, Field(description="The base_url is a server on this machine or network.")] = False,
    gpu: Annotated[
        list[int] | None,
        Field(description="Provider scout: the GPU (24 GB) its model is served on. No other provider holds one."),
    ] = None,
) -> dict[str, Any]:
    """Inspect one result with KonfAI Scout, as a tracked job."""
    spec = SCOUT_SERVICE.prepare_inspection(
        task=task,
        inputs=inputs,
        name=name,
        labels=labels,
        evaluation=evaluation,
        notes=notes,
        provider=provider,
        model=model,
        base_url=base_url,
        depth=depth,
        mode=mode,
        max_usd=max_usd,
        allow_cloud_images=allow_cloud_images,
        local_provider=local_provider,
        gpu=gpu,
    )
    payload = _launch_app_job(spec)
    payload["next_actions"] = ["get_job_status", "read_scout_report"]
    return payload


@_tool(description=(TOOL_DESCRIPTIONS["fidopt_table"]))
def fidopt_table(
    dataset: Annotated[str, Field(description="A FidOpt dataset name.")],
    research: Annotated[
        bool, Field(description="The research board (every licence) instead of the official one.")
    ] = False,
) -> dict[str, Any]:
    """A dataset's board as FidOpt prints it."""
    return {"table": FIDOPT.table(dataset, research), "next_actions": ["fidopt_run", "run_scout_inspection"]}


@_tool(description=(TOOL_DESCRIPTIONS["fidopt_run"]))
def fidopt_run(
    operation: Annotated[Literal["check", "run", "tune"], Field(description="The FidOpt operation.")],
    method: Annotated[
        str, Field(description="A method name from fidopt_catalog, or NAME@VARIANT; run also takes identity.")
    ],
    dataset: Annotated[
        str | None, Field(description="The dataset (optional for check: the synthetic convention check).")
    ] = None,
    cases: Annotated[
        list[str] | None, Field(description="Case names (run: --case each; check: the case after --on).")
    ] = None,
    scout: Annotated[
        str | None, Field(description="PROVIDER or PROVIDER:MODEL: inspect the scored outputs with Scout.")
    ] = None,
    scout_allow_cloud: Annotated[bool, Field(description="Authorise Scout to send images to a cloud API.")] = False,
    extra: Annotated[
        list[str] | None, Field(description="Further fidopt flags (e.g. --family NAME, --try LABEL=SETTINGS).")
    ] = None,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Launch one allowed FidOpt operation as a tracked job."""
    if operation != "check" and not dataset:
        raise ValueError(f"fidopt {operation} needs a dataset.")
    spec = FIDOPT.prepare_run(
        operation,
        method,
        dataset or "",
        cases,
        scout,
        scout_allow_cloud,
        extra,
    )
    payload = _launch_app_job(spec)
    payload["next_actions"] = ["get_job_status", "read_job_log", "fidopt_table"]
    return _launched(payload, wait, timeout_s)


@_tool(description=(TOOL_DESCRIPTIONS["fine_tune_app"]))
def fine_tune_app(
    ref: Annotated[str, Field(description=_APP_REF_DESC)],
    dataset: Annotated[str, Field(description="KonfAI-style dataset directory to fine-tune on (must exist).")],
    output: Annotated[
        str | None,
        Field(
            description="Destination for the produced app bundle (default: a unique dir under the session workspace AppBundles/)."
        ),
    ] = None,
    name: Annotated[str, Field(description="Run name of the fine-tune training (default 'Finetune').")] = "Finetune",
    epochs: Annotated[int, Field(description="Number of training epochs (must be > 0; default 10).")] = 10,
    it_validation: Annotated[
        int, Field(description="Iterations between validation/checkpoint steps (KonfAI it_validation; default 1000).")
    ] = 1000,
    models: Annotated[
        list[str] | None,
        Field(description="Which app checkpoints to fine-tune (default: the app's first advertised checkpoint)."),
    ] = None,
    lr: Annotated[
        float | None, Field(description="Learning-rate override; omit to keep the app config's value.")
    ] = None,
    batch_size: Annotated[
        int | None,
        Field(
            description="Training batch-size override (written to Trainer.Dataset.batch_size); "
            "omit to keep the app config's value."
        ),
    ] = None,
    set_parameters: Annotated[
        dict[str, Any] | None,
        Field(
            description="NAME->VALUE overrides baked into the training config before fine-tuning. A bare NAME "
            "is a model parameter (see describe_app(parameters=True), e.g. {'iterations': 300}); any other config key "
            "needs its full dotted path from the config root (e.g. {'Trainer.Dataset.num_workers': 2}). "
            "For batch size, prefer the batch_size parameter."
        ),
    ] = None,
    gpu: Annotated[list[int] | None, Field(description=_APP_GPU_DESC)] = None,
    cpu: Annotated[int | None, Field(description=_APP_CPU_DESC)] = None,
    config_file: Annotated[
        str, Field(description="Which train config of the app to use (default 'Config.yml').")
    ] = "Config.yml",
    allow_untrusted_code: Annotated[bool, Field(description=_APP_TRUST_DESC)] = False,
    force_update: Annotated[bool, Field(description=_APP_FORCE_UPDATE_DESC)] = False,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Fine-tune a published KonfAI app on the user's dataset and produce a resolvable app bundle."""
    return _launched(
        _launch_app_job(
            APP_SERVICE.prepare_finetune(
                ref=ref,
                dataset=dataset,
                output=output,
                name=name,
                epochs=epochs,
                it_validation=it_validation,
                models=models,
                lr=lr,
                batch_size=batch_size,
                config_overrides=_config_overrides(set_parameters),
                gpu=gpu,
                cpu=cpu,
                config_file=config_file,
                allow_untrusted_code=allow_untrusted_code,
                force_update=force_update,
            )
        ),
        wait,
        timeout_s,
    )


@_tool(description=(TOOL_DESCRIPTIONS["package_app_from_session"]))
def package_app_from_session(
    name: Annotated[str, Field(description="Bundle folder name (sanitized to a filesystem-safe form).")],
    display_name: Annotated[str, Field(description="Human-readable app name written into app.json.")],
    description: Annotated[str, Field(description="Full app description written into app.json.")],
    short_description: Annotated[
        str | None, Field(description="Short description for app.json (default: display_name).")
    ] = None,
    tta: Annotated[
        int, Field(description="Maximum test-time-augmentation count declared in app.json (default 0).")
    ] = 0,
    mc_dropout: Annotated[int, Field(description="MC-dropout sample count declared in app.json (default 0).")] = 0,
    checkpoints: Annotated[
        list[str] | None,
        Field(description="Checkpoint paths to package (default: discovered from the session Checkpoints/)."),
    ] = None,
    configs: Annotated[
        list[str] | None, Field(description="Config paths to package (default: the session Prediction.yml/Config.yml).")
    ] = None,
    model_py: Annotated[str | None, Field(description="Path to a Model.py to ship with the bundle.")] = None,
    requirements: Annotated[
        str | None, Field(description="Path to a requirements.txt to ship with the bundle.")
    ] = None,
    output: Annotated[
        str | None,
        Field(description="Destination directory for the bundle (default: the session workspace AppBundles/)."),
    ] = None,
    onnx: Annotated[
        bool,
        Field(
            description=(
                "Also export every packaged checkpoint for the portable runtime inside the bundle (default False). "
                "One checkpoint writes model.onnx + manifest.json; several (or test-time copies, or a Mask reading "
                "a nested app) write one <stem>.onnx per checkpoint + program.json. The result's 'onnx' names "
                "model.onnx or program.json."
            )
        ),
    ] = False,
    onnx_patch_size: Annotated[
        list[int] | None, Field(description="Patch size for the ONNX export's dummy input.")
    ] = None,
    onnx_in_channels: Annotated[
        int | None, Field(description="Input channel count for the ONNX export's dummy input.")
    ] = None,
    support_files: Annotated[
        dict[str, str] | None,
        Field(
            description=(
                "Explicit bundle-relative destination -> workspace-relative source mappings for helper files, "
                "packages or asset directories, e.g. {'helpers': 'helpers', 'assets': 'assets'}. Directories copy "
                "recursively; escaping paths/symlinks and collisions are refused. Imports are not discovered recursively."
            )
        ),
    ] = None,
) -> dict[str, Any]:
    """Package a session-trained model into a resolvable KonfAI app bundle (optionally with ONNX)."""
    return APP_SERVICE.package_from_session(
        name=name,
        display_name=display_name,
        description=description,
        short_description=short_description,
        tta=tta,
        mc_dropout=mc_dropout,
        checkpoints=checkpoints,
        configs=configs,
        model_py=model_py,
        requirements=requirements,
        output=output,
        onnx=onnx,
        onnx_patch_size=onnx_patch_size,
        onnx_in_channels=onnx_in_channels,
        support_files=support_files,
    )


@_tool(description=(TOOL_DESCRIPTIONS["prepare_dataset_aliases"]))
def prepare_dataset_aliases(
    dataset_dir: Annotated[str, Field(description="Host path of the KonfAI-style dataset to alias in place.")],
    rename_map: Annotated[
        dict[str, str],
        Field(description="Mapping source group name -> target group name (e.g. {'IMG': 'CT'}), applied per case."),
    ],
    mode: Annotated[
        Literal["copy", "symlink", "move"],
        Field(
            description="How aliases are materialised (default 'copy'); 'move' additionally needs allow_destructive=True."
        ),
    ] = "copy",
    overwrite: Annotated[
        bool, Field(description="Replace an existing target file instead of skipping it (default False).")
    ] = False,
    allow_destructive: Annotated[
        bool, Field(description="Must be True to confirm mode='move' (the source filename disappears).")
    ] = False,
) -> dict[str, Any]:
    """Create renamed group files inside an existing KonfAI-style dataset.

    Typical use: copy or symlink `IMG.mha` to `CT.mha` in every case so an
    existing template can be reused without rewriting the whole dataset.
    """
    dataset_path = Path(dataset_dir).expanduser().resolve()
    if not dataset_path.exists():
        raise ValueError(f"Dataset directory not found: {dataset_path}")
    if not rename_map:
        raise ValueError("rename_map cannot be empty.")
    if mode == "move" and not allow_destructive:
        raise ValueError("mode='move' is destructive. Set allow_destructive=True to confirm.")
    # Both group names index files by name inside a case directory; a separator or '..' would let the
    # target escape the dataset (an arbitrary-write primitive). Require bare path components.
    for role, groups in (("source", rename_map.keys()), ("target", rename_map.values())):
        for group in groups:
            if not group or Path(group).name != group or os.sep in group or (os.altsep and os.altsep in group):
                raise ValueError(
                    f"Invalid {role} group name '{group}'. Expected a bare filename component (no path separators)."
                )

    case_dirs = case_directories(dataset_path)
    created: list[str] = []
    missing_by_case: dict[str, list[str]] = {}
    skipped_existing: list[str] = []

    for case_dir in case_dirs:
        case_name = case_dir.name if case_dir != dataset_path else "."
        for source_group, target_group in rename_map.items():
            matches = sorted(path for path in case_dir.glob(f"{source_group}.*") if path.is_file())
            if not matches:
                missing_by_case.setdefault(case_name, []).append(source_group)
                continue
            if len(matches) > 1:
                raise ValueError(
                    f"Ambiguous source group '{source_group}' in '{case_dir}': {[path.name for path in matches]}"
                )

            source = matches[0]
            target = case_dir / f"{target_group}{''.join(source.suffixes)}"
            if target.exists():
                if not overwrite:
                    skipped_existing.append(str(target))
                    continue
                if target.is_symlink() or target.is_file():
                    target.unlink()
                else:
                    raise ValueError(f"Refusing to overwrite non-file target: {target}")

            if mode == "copy":
                shutil.copy2(source, target)
            elif mode == "symlink":
                os.symlink(source.name, target)
            else:
                shutil.move(str(source), str(target))
            created.append(str(target))

    return {
        "dataset_dir": str(dataset_path),
        "mode": mode,
        "rename_map": rename_map,
        "created_count": len(created),
        "created": created[:50],
        "skipped_existing": skipped_existing[:50],
        "missing_by_case": missing_by_case,
        "next_actions": [
            "inspect_dataset",
            "design_config_strategy",
            "initialize_session",
        ],
    }


@_tool(description=(TOOL_DESCRIPTIONS["initialize_session"]), meta=ALWAYS_LOAD)
def initialize_session(
    overwrite: Annotated[
        bool,
        Field(
            description="DESTRUCTIVE: True deletes the entire existing workspace (Checkpoints/Predictions included) before recreating it."
        ),
    ] = False,
    from_example: Annotated[
        str | None, Field(description="Example template name to seed workflow files from (see templates://list).")
    ] = None,
    workflows: Annotated[
        str | list[str] | None,
        Field(
            description=(
                "Workflow files to seed from the example: train/prediction/evaluation/transform (string or list). "
                "Default: train, or every workflow config of an example that has no training config. A workflow "
                "the example has no config for is refused."
            )
        ),
    ] = None,
    include_support_files: Annotated[
        bool,
        Field(
            description="Also copy the example's local .py support files (required when its model/loss lives in a local .py)."
        ),
    ] = False,
) -> dict[str, Any]:
    return _tool_initialize_session(
        overwrite=overwrite, from_example=from_example, workflows=workflows, include_support_files=include_support_files
    )


def _tool_initialize_session(
    overwrite: bool = False,
    from_example: str | None = None,
    workflows: str | list[str] | None = None,
    include_support_files: bool = False,
) -> dict[str, Any]:
    """Create or reset the current session workspace, optionally seeded from one example template."""
    template = template_dir(EXAMPLES_ROOT, from_example) if from_example is not None else None
    selected_workflows = SESSION.seeded_workflows(template, workflows) if template is not None else []
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace()
    # directories alone (a session just created, or initialised without a template) are not worth protecting
    if workspace.exists() and any(path.is_file() for path in workspace.rglob("*")):
        if not overwrite:
            raise ValueError(
                f"Session workspace already exists for '{WORKSPACE_LAYOUT.current_session}'. "
                "overwrite=True DELETES its entire contents (Checkpoints/Predictions included); "
                "use session(action='create') to start another session and keep this one."
            )
        SESSION.ensure_no_active_job()
        shutil.rmtree(workspace)
        workspace.mkdir(parents=True, exist_ok=True)
    WORKSPACE_LAYOUT.jobs_dir().mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    skipped_python: list[str] = []
    if template is not None:
        copied_files, skipped_python = copy_template_subset(
            workspace,
            template,
            overwrite,
            include_python=include_support_files,
            workflows=selected_workflows,
            include_support_files=include_support_files,
        )

    payload: dict[str, Any] = {
        "session": WORKSPACE_LAYOUT.current_session,
        "path": str(workspace),
        "session_path": str(WORKSPACE_LAYOUT.workspace_dir()),
        "seeded_from_example": from_example,
        "workflows": selected_workflows,
        "copied_files": copied_files,
        "resources": (
            SESSION.session_summary()["resources"]
            if any(workspace.iterdir())
            else {
                "configs": {workflow: f"session://current/config/{workflow}" for workflow in WORKFLOW_CONFIG_FILES},
                "log": "session://current/log",
                "metrics": "session://current/metrics",
                "summary": "session://current/summary",
            }
        ),
        "next_actions": ["write_workflow_config", "check_config", "summarize_session"],
    }
    if skipped_python:
        payload["warnings"] = [
            f"The example's configs reference local Python file(s) {skipped_python} that were NOT copied "
            "(include_support_files=False), so those classpaths will not resolve. Re-run with "
            "include_support_files=True (and check their external dependencies with "
            "check_component), or replace them with your own components."
        ]
    return payload


def _refuse_if_session_pinned(action: str) -> None:
    """Refuse session management when a host (e.g. KonfAI Studio) pinned this server's session.

    With KONFAI_MCP_SESSION set, the host owns the session<->UI binding: a session created or
    switched here would run jobs in a workspace the host's panels never look at.
    """
    if os.environ.get("KONFAI_MCP_SESSION"):
        raise ValueError(
            f"This server is pinned to session '{WORKSPACE_LAYOUT.current_session}' by its host "
            f"(KONFAI_MCP_SESSION): {action} is managed by the host UI. Keep working in the current session."
        )


def _tool_create_session(
    name: str,
    switch: bool = True,
) -> dict[str, Any]:
    """Create a named session workspace and (by default) switch the server onto it."""
    _refuse_if_session_pinned("session")
    safe = WORKSPACE_LAYOUT.sanitize_name(name)
    session_dir = WORKSPACE_LAYOUT.session_dir(safe)
    created = not session_dir.exists()
    session_dir.mkdir(parents=True, exist_ok=True)
    if switch and safe != WORKSPACE_LAYOUT.current_session:
        SESSION.ensure_no_active_job()
        _activate_session(safe)
        WORKSPACE_LAYOUT.ensure_session_workspace()
    return {
        "session": safe,
        "created": created,
        "switched": switch,
        "sessions": WORKSPACE_LAYOUT.available_sessions(),
        "next_actions": ["initialize_session", "session", "summarize_session"],
    }


def _tool_switch_session(
    name: str,
) -> dict[str, Any]:
    """Switch the current session workspace (job history reloads from that session's disk state)."""
    _refuse_if_session_pinned("session")
    safe = WORKSPACE_LAYOUT.sanitize_name(name)
    if safe not in WORKSPACE_LAYOUT.available_sessions():
        raise ValueError(
            f"Unknown session '{safe}'. Available sessions: {WORKSPACE_LAYOUT.available_sessions()}. "
            "Use session(action='create') to create one."
        )
    if safe != WORKSPACE_LAYOUT.current_session:
        SESSION.ensure_no_active_job()
        _activate_session(safe)
        WORKSPACE_LAYOUT.ensure_session_workspace()
    return {
        "session": safe,
        "sessions": WORKSPACE_LAYOUT.available_sessions(),
        "summary": SESSION.session_summary(),
        "next_actions": ["summarize_session", "leaderboard", "run_train"],
    }


def _tool_import_experiment(
    source_dir: str,
    include_artifacts: Literal["link", "copy", "none"] = "link",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Import an existing KonfAI experiment directory into the current session workspace."""
    source = Path(source_dir).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Experiment directory not found: {source}")
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace()
    if source == workspace or workspace in source.parents:
        raise ValueError("source_dir must be outside the session workspace.")
    artifact_dirs = {"Checkpoints", "Predictions", "Evaluations", "Statistics", "Dataset", "Cluster"}
    copied: list[str] = []
    linked: list[str] = []
    copied_instead_of_linked: list[str] = []
    skipped: list[str] = []
    for path in sorted(source.iterdir(), key=lambda entry: entry.name):
        target = workspace / path.name
        if path.is_file() and path.suffix.lower() in {".yml", ".yaml", ".py", ".txt", ".json"}:
            if target.exists() and not overwrite:
                skipped.append(path.name)
                continue
            shutil.copy2(path, target)
            copied.append(path.name)
        elif path.is_dir() and path.name in artifact_dirs:
            if include_artifacts == "none":
                skipped.append(path.name)
                continue
            if target.exists():
                skipped.append(path.name)
                continue
            if include_artifacts == "link":
                try:
                    os.symlink(path, target, target_is_directory=True)
                except OSError:  # Windows without developer mode (WinError 1314), or a filesystem without links
                    copied_instead_of_linked.append(path.name)
                else:
                    linked.append(path.name)
                    continue
            shutil.copytree(path, target)
            copied.append(path.name)
    return {
        "session": WORKSPACE_LAYOUT.current_session,
        "source": str(source),
        "copied": copied,
        "linked": linked,
        "copied_instead_of_linked": copied_instead_of_linked,
        "skipped": skipped,
        "next_actions": [
            "read_file",
            "check_config",
            "summarize_session",
        ],
    }


@_tool(description=(TOOL_DESCRIPTIONS["write_session_file"]))
def write_session_file(
    relative_path: Annotated[
        str, Field(description="Destination path relative to the session workspace (parent dirs are created).")
    ],
    content: Annotated[
        str, Field(description="Full file content to write (trailing whitespace is normalized to one newline).")
    ],
    overwrite: Annotated[
        bool, Field(description="Replace an existing file (default True); False raises if the file exists.")
    ] = True,
) -> dict[str, Any]:
    """Write one support file inside the current session workspace."""
    path = WORKSPACE_LAYOUT.resolve_workspace_relative_path(relative_path)
    if path.exists() and not overwrite:
        raise ValueError(f"{path.name} already exists. Set overwrite=True to replace.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    return {
        "written": path.relative_to(WORKSPACE_LAYOUT.workspace_dir()).as_posix(),
        "path": str(path),
        "bytes": path.stat().st_size,
        "next_actions": ["inspect_object_signature", "check_config"],
    }


def _tool_read_session_file(
    path: str,
    max_chars: int = 20000,
    offset: int = 0,
) -> dict[str, Any]:
    """Read one file inside the current session workspace (the read mirror of write_session_file)."""
    resolved = WORKSPACE_LAYOUT.resolve_workspace_relative_path(path)
    payload = read_text_range(resolved, max_chars=max_chars, offset=offset)
    return {
        **payload,
        "relative_path": resolved.relative_to(WORKSPACE_LAYOUT.workspace_dir()).as_posix(),
        "session": WORKSPACE_LAYOUT.current_session,
        "next_actions": ["write_session_file", "write_workflow_config", "check_config"],
    }


def _tool_read_template_file(
    name: str,
    filename: str,
    max_chars: int = 20000,
    offset: int = 0,
) -> dict[str, Any]:
    """Read one file from an example template directory (reference code/config source)."""
    template = template_dir(EXAMPLES_ROOT, name)
    if not filename or Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError(f"Invalid template filename '{filename}'. Expected a direct child of the template.")
    target = template / filename
    if not target.is_file():
        available = sorted(path.name for path in template.iterdir() if path.is_file())
        raise ValueError(f"File '{filename}' not found in template '{name}'. Available files: {available}")
    payload = read_text_range(target, max_chars=max_chars, offset=offset)
    return {
        **payload,
        "template": name,
        "filename": filename,
        "next_actions": ["write_session_file", "initialize_session", "write_workflow_config"],
    }


@_tool(description=(TOOL_DESCRIPTIONS["get_run_metrics"]))
def get_run_metrics(
    run_name: Annotated[
        str,
        Field(
            description="The run's train_name (the Evaluations/<run_name> folder): or an app-trial label as "
            "returned by leaderboard."
        ),
    ],
    split: Annotated[
        str,
        Field(
            description="Metric split, uppercased to Metric_<SPLIT>.json (default 'TRAIN'; a miss lists available splits)."
        ),
    ] = "TRAIN",
    session: Annotated[
        str | None, Field(description="Read another session's run without switching (default: the current session).")
    ] = None,
) -> dict[str, Any]:
    """Read one specific run's evaluation metric JSON (per-case and aggregates)."""
    return round_floats(SESSION.run_metrics_payload(run_name, split=split, session=session))


@_tool(description=(TOOL_DESCRIPTIONS["compare_runs"]))
def compare_runs(
    run_a: Annotated[
        str,
        Field(description="train_name or app-trial label of the baseline run (deltas are reported as B minus A)."),
    ],
    run_b: Annotated[str, Field(description="train_name or app-trial label of the run compared against run_a.")],
    split: Annotated[
        str,
        Field(
            description="The Metric_<SPLIT>.json to read; an evaluation run writes TRAIN whatever cases it scored (default 'TRAIN')."
        ),
    ] = "TRAIN",
    metric: Annotated[
        str | None,
        Field(description="Case-insensitive metric-name suffix filter (default: every metric common to both runs)."),
    ] = None,
    session: Annotated[
        str | None, Field(description="Read another session's runs without switching (default: the current session).")
    ] = None,
) -> dict[str, Any]:
    """Compare two runs' evaluation metrics case-by-case, direction-aware."""
    return SESSION.compare_runs_payload(run_a, run_b, split=split, metric=metric, session=session)


@_tool(description=(TOOL_DESCRIPTIONS["read_training_curves"]))
def read_training_curves(
    run_name: Annotated[str, Field(description="The run's train_name (the Statistics/<run_name> folder).")],
    tags: Annotated[
        list[str] | None, Field(description="Substring filters on scalar tag names (default: every tag).")
    ] = None,
    max_points: Annotated[
        int, Field(description="Downsampling cap per curve; the last event is always kept (default 200).")
    ] = 200,
    session: Annotated[
        str | None, Field(description="Read another session's run without switching (default: the current session).")
    ] = None,
) -> dict[str, Any]:
    """Read a run's TensorBoard scalar curves as downsampled series."""
    return SESSION.training_curves_payload(run_name, tags=tags, max_points=max_points, session=session)


@_tool(description=(TOOL_DESCRIPTIONS["export_run_record"]))
def export_run_record(
    run_name: Annotated[
        str | None, Field(description="Run to export (its newest recorded job is used); provide this or job_id.")
    ] = None,
    job_id: Annotated[str | None, Field(description="Exact job to export (takes precedence over run_name).")] = None,
    log_lines: Annotated[int, Field(description="Number of log lines in the returned tail (default 100).")] = 100,
) -> dict[str, Any]:
    """Assemble one run's complete provenance record (manifest + configs + metrics + environment + log)."""
    if job_id is not None:
        job = JOB_REGISTRY.get(job_id)
    else:
        if run_name is None:
            raise ValueError("Provide run_name or job_id.")
        with _JOBS_LOCK:
            candidates = [job for job in _JOBS.values() if job.run_name == run_name]
        if not candidates:
            with _JOBS_LOCK:
                known = sorted({job.run_name for job in _JOBS.values() if job.run_name})
            raise ValueError(f"No job recorded for run '{run_name}'. Known runs: {known or 'none'}.")
        job = max(candidates, key=lambda candidate: candidate.created_at)
    manifest: dict[str, Any] = {}
    if job.manifest_path is not None and job.manifest_path.exists():
        manifest = json.loads(read_text(job.manifest_path))
    # Bounded previews, each saying whether the bound cut it; the path is where the whole artifact is.
    previews = {
        name: read_text_range(Path(path), max_chars=40000)
        for name, path in (manifest.get("config_snapshots") or {}).items()
        if Path(path).exists()
    }
    snapshots = {name: preview["content"] for name, preview in previews.items()}
    snapshots_meta = {
        name: {
            "truncated": preview["truncated"],
            "total_bytes": preview["total_bytes"],
            "path": manifest["config_snapshots"][name],
        }
        for name, preview in previews.items()
    }
    # The configuration that produced the run is the job's own copy at completion, never the
    # session file re-read now: that file is the author's and may hold a later edit.
    resolved_snapshot = manifest.get("resolved_config_snapshot")
    if resolved_snapshot and Path(resolved_snapshot).exists():
        resolved_preview = read_text_range(Path(resolved_snapshot), max_chars=40000)
        resolved_config: str | None = resolved_preview["content"]
        resolved_source = "job snapshot at completion"
        resolved_meta: dict[str, Any] = {
            "truncated": resolved_preview["truncated"],
            "total_bytes": resolved_preview["total_bytes"],
            "path": resolved_snapshot,
        }
    else:
        resolved_config, resolved_source, resolved_meta = None, "not recorded: a job keeps it when it ends", {}
    resolved_run = job.run_name or run_name
    metrics: dict[str, Any] = {}
    if resolved_run:
        for split in SESSION._available_metric_splits():
            try:
                metrics[split] = SESSION.run_metrics_payload(resolved_run, split=split)["metrics"]
            except ValueError:
                continue
    return {
        "run_name": resolved_run,
        "job": _job_payload(job),
        "manifest": manifest,
        "config_snapshots": snapshots,
        "config_snapshots_meta": snapshots_meta,
        "resolved_config": resolved_config,
        "resolved_config_source": resolved_source,
        "resolved_config_meta": resolved_meta,
        # The session's file as it stands NOW: a preview, not provenance.
        "current_config_preview": (
            read_text_range(job.config_path, max_chars=40000)["content"] if job.config_path.exists() else None
        ),
        "metrics": metrics,
        "log_tail": _read_text_tail(job.log_path, max_lines=max(log_lines, 1)),
        "next_actions": ["compare_runs", "read_training_curves", "leaderboard"],
    }


@_tool(description=(TOOL_DESCRIPTIONS["diff_run_configs"]))
def diff_run_configs(
    job_id_a: Annotated[str, Field(description="Job whose config snapshot is the diff's 'from' side.")],
    job_id_b: Annotated[str, Field(description="Job whose config snapshot is the diff's 'to' side.")],
    filename: Annotated[
        str, Field(description="Which snapshotted config file to diff (default 'Config.yml').")
    ] = "Config.yml",
) -> dict[str, Any]:
    """Unified-diff the launch-time config snapshots of two jobs."""

    def snapshot_text(job_id: str) -> str:
        job = JOB_REGISTRY.get(job_id)
        if job.manifest_path is None or not job.manifest_path.exists():
            raise ValueError(f"No manifest recorded for job '{job_id}'.")
        manifest = json.loads(read_text(job.manifest_path))
        snapshots = manifest.get("config_snapshots") or {}
        if filename not in snapshots:
            raise ValueError(f"No '{filename}' snapshot for job '{job_id}'. Available: {sorted(snapshots)}.")
        return Path(snapshots[filename]).read_text(encoding="utf-8", errors="replace")

    text_a = snapshot_text(job_id_a)
    text_b = snapshot_text(job_id_b)
    diff_lines = list(
        difflib.unified_diff(
            text_a.splitlines(),
            text_b.splitlines(),
            fromfile=f"{job_id_a}/{filename}",
            tofile=f"{job_id_b}/{filename}",
            lineterm="",
        )
    )
    return {
        "filename": filename,
        "job_a": job_id_a,
        "job_b": job_id_b,
        "identical": not diff_lines,
        "diff": "\n".join(diff_lines),
        "next_actions": ["compare_runs", "export_run_record"],
    }


@_tool(description=(TOOL_DESCRIPTIONS["describe_model_outputs"]))
def describe_model_outputs(
    workflow: Annotated[
        str,
        Field(
            description="Workflow whose model to build: 'train', 'prediction', or 'evaluation' (case-insensitive; default 'train')."
        ),
    ] = "train",
    config_file: Annotated[
        str | None,
        Field(description="Alternate train config filename in the session workspace (workflow='train' only)."),
    ] = None,
) -> dict[str, Any]:
    """List the valid outputs_criterions module paths by building the configured model."""
    if config_file is not None and workflow.strip().lower() != "train":
        raise ValueError("config_file is only supported for workflow='train'.")
    result = SESSION.validate_semantics(
        workflow,
        "instantiate",
        None,
        config_path=_resolve_train_config(config_file) if config_file is not None else None,
        collect_model_outputs=True,
    )
    if not result.get("ok", False):
        result["hint"] = "The config must build before outputs can be enumerated - fix the reported error first."
        return result
    return {
        "ok": True,
        "workflow": result.get("workflow", workflow),
        "networks": result.get("model_outputs") or {},
        "reference_hint": (
            "Use these paths as outputs_criterions / outputs_dataset keys (':' and '.' separators are "
            "equivalent). Attach the main loss to a terminal path; deep-supervision or perceptual losses may "
            "target intermediate paths."
        ),
        "next_actions": ["write_workflow_config", "check_config"],
    }


def _tool_run_component_smoke_test(
    classpath: str,
    kind: Literal["transform", "criterion", "loss", "metric"],
    shape: list[int] | None = None,
    init_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one component's runtime contract on dummy tensors (shape contract / return convention)."""
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace_exists()
    result = _run_api_in_subprocess(
        "konfai_mcp.runner:smoke_test_component",
        {
            "classpath": classpath,
            "kind": kind,
            "workspace_dir": str(workspace),
            "shape": shape,
            "init_kwargs": init_kwargs,
        },
    )
    result["next_actions"] = (
        ["write_workflow_config", "check_config"]
        if result.get("ok")
        else ["write_session_file", "inspect_object_signature"]
    )
    return result


def _tool_delete_session(
    force: bool = False,
) -> dict[str, Any]:
    """Delete the current session workspace and optionally cancel active jobs first."""
    _refuse_if_session_pinned("session")
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace_exists()
    active_jobs = SESSION.active_jobs()
    if active_jobs and not force:
        running = ", ".join(f"{job.kind}:{job.job_id}" for job in active_jobs)
        raise RuntimeError(
            f"Session '{WORKSPACE_LAYOUT.current_session}' has active job(s): {running}. Use force=True to cancel them."
        )
    for job in active_jobs:
        _cancel_job_payload(job.job_id)
    shutil.rmtree(workspace)
    with _JOBS_LOCK:
        # Only forget this session's jobs; other sessions' records must survive a delete.
        for job_id, job in list(_JOBS.items()):
            if job.session == (WORKSPACE_LAYOUT.current_session or "default"):
                _JOBS.pop(job_id, None)
    return {"deleted": WORKSPACE_LAYOUT.current_session, "path": str(workspace)}


_RUN_OUTPUT_ROOTS: dict[str, tuple[str, ...]] = {
    "train": ("Statistics", "Checkpoints"),
    "prediction": ("Predictions",),
    "evaluation": ("Evaluations",),
    "uncertainty": ("Uncertainties",),
    # 'Transforms' holds the run log and the plan; the transformed data itself lives wherever each
    # Write: pointed, which is the user's own tree and never deleted from here.
    "transform": ("Transforms",),
    "all": ("Statistics", "Checkpoints", "Predictions", "Evaluations", "Uncertainties", "Transforms"),
}


@_tool(description=(TOOL_DESCRIPTIONS["delete_run"]))
def delete_run(
    run_name: Annotated[str, Field(description="The run to delete (a train_name, e.g. 'MR2CT_01').")],
    kind: Annotated[
        Literal["train", "prediction", "evaluation", "uncertainty", "transform", "all"],
        Field(
            description="Which output to remove: train (Statistics + Checkpoints), prediction, evaluation, uncertainty, "
            "transform (its log and plan only, never the transformed data), or 'all' to remove every "
            "output of that run name."
        ),
    ],
) -> dict[str, Any]:
    """Delete one run's outputs from the current session, jailed to the session workspace."""
    cleaned = run_name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in {".", ".."}:
        raise ValueError(f"Invalid run_name '{run_name}': a run is a single folder name, not a path.")
    base = WORKSPACE_LAYOUT.ensure_session_workspace_exists().resolve()
    removed: list[str] = []
    for root in _RUN_OUTPUT_ROOTS.get(kind, ()):
        target = (base / root / cleaned).resolve()
        if base != target.parent.parent:  # jail: exactly base/<root>/<run>, never outside the workspace
            raise ValueError("Refused: the resolved path escapes the session workspace.")
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(target.relative_to(base).as_posix())
    return {"run_name": cleaned, "kind": kind, "deleted": removed}


def _tool_validate_config_semantics(
    workflow: str = "train",
    level: Literal["instantiate", "setup", "train_step"] = "instantiate",
    models: str | list[str] | None = None,
    config_file: str | None = None,
) -> dict[str, Any]:
    """Instantiate KonfAI workflows in an isolated subprocess to catch config errors before launching jobs."""
    resolved_models = _normalize_string_list(models, field_name="models")
    if config_file is not None and workflow.strip().lower() != "train":
        raise ValueError("config_file is only supported for workflow='train' (alternate training configs).")
    if workflow.strip().lower() == "all":
        workspace = WORKSPACE_LAYOUT.ensure_session_workspace_exists()
        results: dict[str, Any] = {
            "session": WORKSPACE_LAYOUT.current_session,
            "path": str(workspace),
            "level": level,
            "results": {},
        }
        for current_workflow, path in SESSION.config_paths().items():
            if path.exists():
                results["results"][current_workflow] = SESSION.validate_semantics(
                    current_workflow, level, resolved_models
                )
        results["ok"] = all(result.get("ok", False) for result in results["results"].values()) and bool(
            results["results"]
        )
        results["next_actions"] = SESSION.session_summary()["next_actions"]
        return results
    result = SESSION.validate_semantics(
        workflow,
        level,
        resolved_models,
        config_path=_resolve_train_config(config_file) if config_file is not None else None,
    )
    summary_actions = [action for action in SESSION.session_summary()["next_actions"] if action != "check_config"]
    if result.get("ok", False):
        # Named from the normalized value: the parameter is case-insensitive and 'run_Transform' is not a tool.
        launcher = f"run_{workflow.strip().lower()}"
        result["next_actions"] = list(dict.fromkeys([launcher, "summarize_session", *summary_actions]))
    else:
        result["next_actions"] = list(dict.fromkeys([*(result.get("next_actions", [])), "summarize_session"]))
    return result


@_tool(description=(TOOL_DESCRIPTIONS["summarize_session"]), meta=ALWAYS_LOAD)
def summarize_session(
    include_leaderboard: Annotated[
        bool, Field(description="Include a top-5 leaderboard for the chosen split/metric (default True).")
    ] = True,
    leaderboard_metric: Annotated[
        str | None, Field(description="Metric filter for the embedded leaderboard (default: every available metric).")
    ] = None,
    leaderboard_split: Annotated[
        str,
        Field(
            description="The Metric_<SPLIT>.json the leaderboard reads; an evaluation run writes TRAIN whatever cases it scored (default 'TRAIN')."
        ),
    ] = "TRAIN",
    include_log_tail: Annotated[
        bool, Field(description="Include the latest session log tail (default False).")
    ] = False,
    include_validation: Annotated[
        bool, Field(description="Also validate the present configs (slower; default False keeps the payload lean).")
    ] = False,
    log_lines: Annotated[int, Field(description="Number of log lines when include_log_tail=True (default 50).")] = 50,
) -> dict[str, Any]:
    """Return one compact session snapshot for iterative agent loops."""
    if not WORKSPACE_LAYOUT.session_workspace_exists():
        # a session created and not yet initialised is a normal state, not an error: say so and point at the next step
        return {
            "session": WORKSPACE_LAYOUT.current_session,
            "exists": False,
            "readiness": {},
            "configs": {},
            "active_jobs": [],
            "latest_job": None,
            "metrics_summary": None,
            "missing_configs": list(WORKFLOW_CONFIG_FILES),
            "next_actions": ["initialize_session", "session"],
        }
    summary = SESSION.session_summary()
    metrics_payload = SESSION.read_metrics_payload()
    payload: dict[str, Any] = {
        "session": summary["session"],
        "path": summary["path"],
        "readiness": summary["readiness"],
        "configs": summary["configs"],
        "resources": summary["resources"],
        # Compact ref only (the full job payload is one get_job_status call away).
        "latest_job": (
            {
                key: summary["latest_job"].get(key)
                for key in ("job_id", "kind", "status", "returncode", "finished_at", "run_name")
            }
            if summary["latest_job"] is not None
            else None
        ),
        "active_jobs": summary["active_jobs"],
        # Whole metrics only: the per-label rows behind them are what get_run_metrics is for.
        "metrics_summary": top_level_metrics(metrics_payload["summary"] or {}) or None,
        "metrics_path": metrics_payload["path"],
        "missing_configs": [workflow for workflow, path in summary["configs"].items() if path is None],
        "next_actions": summary["next_actions"],
    }
    latest = summary["latest_job"]
    if latest is not None and (job := JOB_REGISTRY.get(latest.get("job_id"))) is not None:
        # the last parsed metric line of the job's log: a training's final losses without another call
        latest_entry = SESSION.read_live_metrics_payload(job, 1)["latest"]
        payload["latest_job"]["latest_metrics"] = (
            {
                "stage": latest_entry.get("stage"),
                "metrics": top_level_metrics(latest_entry.get("flat_metrics") or {}),
                "progress": latest_entry.get("progress"),
            }
            if latest_entry
            else None
        )
    if include_validation:
        validation = SESSION.validate_session_payload()
        # readiness/active_jobs/next_actions already sit at the top level of this payload.
        for duplicated in ("readiness", "active_jobs", "next_actions", "session", "path"):
            validation.pop(duplicated, None)
        payload["validation"] = validation
    if include_log_tail:
        log_path = SESSION.discover_log_path()
        payload["latest_log_tail"] = _read_text_tail(log_path, max_lines=log_lines) if log_path is not None else ""
    if include_leaderboard:
        try:
            board = SESSION.leaderboard_payload(metric=leaderboard_metric, split=leaderboard_split, limit=5)
            # leaderboard_payload emits an empty 'leaderboard' list beside the full 'leaderboards'
            # dict when no single metric is selected; drop the redundant empty list here only
            # (the standalone leaderboard tool keeps both keys).
            if isinstance(board.get("leaderboards"), dict) and not board.get("leaderboard"):
                board.pop("leaderboard", None)
                board["leaderboards"] = top_level_metrics(board["leaderboards"])
            payload["leaderboard"] = board
        except ValueError:
            payload["leaderboard"] = None
    return round_floats(payload)


@_tool(description=(TOOL_DESCRIPTIONS["write_workflow_config"]), meta=ALWAYS_LOAD)
def write_workflow_config(
    workflow: Annotated[
        WorkflowKind,
        Field(description=workflow_choice_description("Which config file to write")),
    ],
    content: Annotated[
        str,
        Field(description="Full YAML content; the top-level root key must match the workflow."),
    ],
    overwrite: Annotated[
        bool, Field(description="Replace an existing config (default True); False raises if the file exists.")
    ] = True,
) -> dict[str, Any]:
    """Write one KonfAI workflow config chosen by workflow."""
    return _write_workflow_config(workflow, content, overwrite)


def _tool_list_jobs() -> list[dict[str, Any]]:
    """List known jobs for the current session workspace."""
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    jobs.sort(key=lambda job: job.created_at, reverse=True)
    return [_job_payload(job) for job in jobs]


@_tool(description=(TOOL_DESCRIPTIONS["leaderboard"]))
def leaderboard(
    metric: Annotated[
        str | None, Field(description="Metric to rank by (default: one leaderboard per available metric).")
    ] = None,
    split: Annotated[
        str,
        Field(
            description="Metric split, maps to Metric_<SPLIT>.json (default 'TRAIN'; a miss lists available splits)."
        ),
    ] = "TRAIN",
    limit: Annotated[int, Field(description="Maximum rows per leaderboard (default 20).")] = 20,
    direction: Annotated[
        Literal["min", "max"] | None,
        Field(
            description="Override the ranking direction inferred from the metric name; applies to every metric in the payload."
        ),
    ] = None,
    session: Annotated[
        str | None, Field(description="Rank another session's runs without switching (default: the current session).")
    ] = None,
) -> dict[str, Any]:
    """Rank completed runs using evaluation metrics written by KonfAI in a session workspace."""
    return round_floats(
        SESSION.leaderboard_payload(metric=metric, split=split, limit=limit, direction=direction, session=session)
    )


@_tool(description=(TOOL_DESCRIPTIONS["run_train"]))
def run_train(
    gpu: Annotated[
        int | list[int] | None,
        Field(description="GPU index or indices; omit for CPU (excludes cpu)."),
    ] = None,
    cpu: Annotated[int | None, Field(description=_RUN_CPU_DESC)] = None,
    overwrite: Annotated[
        bool,
        Field(description="Overwrite existing run outputs without prompting (KonfAI --overwrite)."),
    ] = False,
    quiet: Annotated[bool, Field(description="Quiet console output (KonfAI --quiet).")] = False,
    tensorboard: Annotated[
        bool, Field(description="Launch TensorBoard alongside the run (KonfAI --tensorboard).")
    ] = False,
    single_process: Annotated[bool, Field(description="Inline, one process (no DDP spawn, no GPU setup).")] = False,
    config_file: Annotated[
        str | None,
        Field(
            description="Alternate train config filename in the session workspace (e.g. 'Config_GAN.yml'; default Config.yml)."
        ),
    ] = None,
    cluster: Annotated[
        dict[str, Any] | None,
        Field(
            description="SLURM submission via submitit: exactly the keys {name, memory, num_nodes, time_limit}; omit to run locally."
        ),
    ] = None,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Launch a training job from the session train config (Config.yml or an alternate config_file)."""
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    cluster = _validate_cluster(cluster)
    config_path = _resolve_train_config(config_file)
    blocked = SESSION.workflow_blocker("train", config_path=config_path)
    if blocked is not None:
        return blocked
    job_spec = _runtime_job_spec(
        kind="train",
        config_path=config_path,
        gpu=normalized_gpu,
        cpu=cpu,
        overwrite=overwrite,
        quiet=quiet,
        single_process=single_process,
        tensorboard=tensorboard,
        cluster=cluster,
    )
    payload = _launch_job(
        "train",
        job_spec["command"],
        config_path,
        extra_manifest={"devices": {"gpu": normalized_gpu or [], "cpu": cpu}, "cluster": cluster},
        target=job_spec["target"],
        kwargs=job_spec["kwargs"],
        devices=_job_devices(normalized_gpu, cpu, cluster),
    )
    cpu_fallback = _cpu_fallback_warnings(normalized_gpu, cluster, cpu)
    if cpu_fallback:
        payload["warnings"] = cpu_fallback
    return _launched(payload, wait, timeout_s)


def _strip_to_weights_only(checkpoint: Path) -> Path:
    """Copy ``checkpoint`` keeping only the ``Model`` weights, to a jailed ``<stem>_init.pt`` in the
    workspace. RESUME then starts at epoch/it 0 (a fresh fine-tune). The name carries no path separators."""
    from konfai.utils.runtime import safe_torch_load

    state_dict = safe_torch_load(checkpoint, "cpu")
    if "Model" not in state_dict:
        raise ValueError(f"Checkpoint '{checkpoint}' has no 'Model' weights to warm-start from.")
    destination = SESSION.workspace_dir() / f"{checkpoint.stem}_init.pt"
    import torch

    torch.save({"Model": state_dict["Model"]}, destination)  # nosec B614
    return destination


@_tool(description=(TOOL_DESCRIPTIONS["run_resume"]))
def run_resume(
    model: Annotated[
        str | None,
        Field(
            description="Checkpoint to resume from: a path (workspace-relative or absolute) or an http(s) URL (default: the configured run's newest checkpoint)."
        ),
    ] = None,
    weights_only: Annotated[
        bool,
        Field(
            description="Warm-start a fine-tune: load only the checkpoint's model weights and restart epoch/iteration/optimizer from scratch (the fine-tune-from-app path). Requires a local checkpoint, not a URL."
        ),
    ] = False,
    lr: Annotated[
        float | None, Field(description="Learning-rate override; omit to continue the restored schedule.")
    ] = None,
    gpu: Annotated[
        int | list[int] | None,
        Field(description="GPU index or indices; omit for CPU (excludes cpu)."),
    ] = None,
    cpu: Annotated[int | None, Field(description=_RUN_CPU_DESC)] = None,
    overwrite: Annotated[
        bool,
        Field(description="Overwrite existing run outputs without prompting (KonfAI --overwrite)."),
    ] = False,
    quiet: Annotated[bool, Field(description="Quiet console output (KonfAI --quiet).")] = False,
    tensorboard: Annotated[
        bool, Field(description="Launch TensorBoard alongside the run (KonfAI --tensorboard).")
    ] = False,
    single_process: Annotated[bool, Field(description="Inline, one process (no DDP spawn, no GPU setup).")] = False,
    config_file: Annotated[
        str | None,
        Field(
            description="Alternate train config filename in the session workspace (e.g. 'Config_GAN.yml'; default Config.yml)."
        ),
    ] = None,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Resume training from a checkpoint (optimizer/scheduler/epoch restored) via KonfAI's RESUME command."""
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    config_path = _resolve_train_config(config_file)
    resolved_model: Path | str | None
    if model is not None and model.startswith(("http://", "https://")):
        # KonfAI's RESUME accepts remote checkpoint URLs; pass them through untouched.
        resolved_model = model
    elif model is not None:
        candidate = Path(model).expanduser()
        resolved_model = (candidate if candidate.is_absolute() else SESSION.workspace_dir() / candidate).resolve()
    else:
        # Prefer the configured run's own checkpoints over the globally newest one, so a sweep
        # does not silently resume run A from run B's checkpoint.
        run_name = SESSION.configured_run_name("train", config_path)
        run_checkpoints = (
            SESSION.discover_model_paths(limit=1, run_name=run_name, for_resume=not weights_only)
            if run_name is not None
            else []
        )
        discovered = run_checkpoints or SESSION.discover_model_paths(limit=1, for_resume=not weights_only)
        resolved_model = discovered[0] if discovered else None
    if resolved_model is None:
        raise ValueError("No checkpoint found to resume from. Provide model explicitly or run run_train first.")
    if isinstance(resolved_model, Path) and not resolved_model.exists():
        raise ValueError(f"Checkpoint not found: {resolved_model}")
    if weights_only:
        if not isinstance(resolved_model, Path):
            raise ValueError("weights_only needs a local checkpoint (a URL cannot be stripped to weights).")
        resolved_model = _strip_to_weights_only(resolved_model)
    blocked = SESSION.workflow_blocker("train", config_path=config_path)
    if blocked is not None:
        return blocked
    job_spec = _runtime_job_spec(
        kind="train",
        config_path=config_path,
        gpu=normalized_gpu,
        cpu=cpu,
        overwrite=overwrite,
        quiet=quiet,
        single_process=single_process,
        tensorboard=tensorboard,
        resume_model=resolved_model,
        lr=lr,
    )
    launched = _launch_job(
        "train",
        job_spec["command"],
        config_path,
        extra_manifest={
            "devices": {"gpu": normalized_gpu or [], "cpu": cpu},
            "resume_from": str(resolved_model),
            "lr_override": lr,
        },
        target=job_spec["target"],
        kwargs=job_spec["kwargs"],
        devices=_job_devices(normalized_gpu, cpu),
    )
    return _launched(launched, wait, timeout_s)


@_tool(description=(TOOL_DESCRIPTIONS["run_batch"]))
def run_batch(
    config_files: Annotated[
        list[str],
        Field(
            description="Train config filenames in the session workspace, run sequentially (each needs a distinct train_name)."
        ),
    ],
    gpu: Annotated[
        int | list[int] | None,
        Field(description="GPU index or indices; omit for CPU (excludes cpu)."),
    ] = None,
    cpu: Annotated[int | None, Field(description=_RUN_CPU_DESC)] = None,
    overwrite: Annotated[
        bool,
        Field(description="Overwrite existing run outputs without prompting (KonfAI --overwrite)."),
    ] = False,
    quiet: Annotated[
        bool, Field(description="Suppress console output for a quieter execution (KonfAI --quiet; default True).")
    ] = True,
    single_process: Annotated[
        bool, Field(description="Run each workflow inline in one process (no DDP spawn, no GPU setup).")
    ] = False,
    stop_on_error: Annotated[
        bool, Field(description="Stop the batch at the first failed or blocked run (default True).")
    ] = True,
    poll_interval_s: Annotated[
        float, Field(description="Seconds between job status polls while waiting on each run (default 0.5).")
    ] = 0.5,
) -> dict[str, Any]:
    """Run several training configs sequentially and collect their outcomes."""
    if not config_files:
        raise ValueError("config_files cannot be empty.")
    results: list[dict[str, Any]] = []
    for config_file in config_files:
        try:
            payload = run_train(
                gpu=gpu,
                cpu=cpu,
                overwrite=overwrite,
                quiet=quiet,
                single_process=single_process,
                config_file=config_file,
            )
        except Exception as exc:
            results.append({"config_file": config_file, "status": "launch_error", "error": str(exc)})
            if stop_on_error:
                break
            continue
        if payload.get("blocked"):
            # run_train returns the structured blocker (not a job payload) when a prerequisite is
            # unmet; there is no job_id/status to poll, so record the blocker and move on.
            results.append(
                {
                    "config_file": config_file,
                    "status": "blocked",
                    "error": payload.get("error"),
                    "missing_paths": payload.get("missing_paths"),
                }
            )
            if stop_on_error:
                break
            continue
        while payload["status"] in ACTIVE_JOB_STATES:
            time.sleep(max(poll_interval_s, 0.05))
            payload = _job_payload(JOB_REGISTRY.get(payload["job_id"]))
        results.append(
            {
                "config_file": config_file,
                "job_id": payload["job_id"],
                "run_name": payload["run_name"],
                "status": payload["status"],
                "error": payload["error"],
            }
        )
        if payload["status"] != "done" and stop_on_error:
            break
    return {
        "requested": len(config_files),
        "completed": sum(1 for result in results if result.get("status") == "done"),
        "results": results,
        "next_actions": ["leaderboard", "compare_runs", "summarize_session"],
    }


@_tool(description=(TOOL_DESCRIPTIONS["generate_folds"]))
def generate_folds(
    dataset_dir: Annotated[
        str, Field(description="Host path of the dataset whose case directories are split into folds.")
    ],
    k: Annotated[int, Field(description="Number of folds (>= 2; default 5).")] = 5,
    seed: Annotated[int, Field(description="Shuffle seed for the case-to-fold assignment (default 0).")] = 0,
) -> dict[str, Any]:
    """Write K fold case-list files and the subset stanzas that use them."""
    if k < 2:
        raise ValueError("k must be >= 2.")
    dataset_path = Path(dataset_dir).expanduser().resolve()
    if not dataset_path.is_dir():
        raise ValueError(f"Dataset directory not found: {dataset_path}")
    cases = sorted(path.name for path in case_directories(dataset_path) if path != dataset_path)
    if len(cases) < k:
        raise ValueError(f"Only {len(cases)} case directories found; cannot make k={k} folds.")
    workspace = WORKSPACE_LAYOUT.ensure_session_workspace()  # a setup step: create the session if needed
    shuffled = list(cases)
    random.Random(seed).shuffle(shuffled)  # nosec B311 - a seeded fold split, not a secret
    folds_dir = workspace / "folds"
    folds_dir.mkdir(exist_ok=True)
    folds: dict[str, Any] = {}
    for index in range(k):
        members = sorted(shuffled[index::k])
        fold_file = folds_dir / f"fold_{index}.txt"
        fold_file.write_text("\n".join(members) + "\n", encoding="utf-8")
        folds[f"fold_{index}"] = {
            "cases": members,
            "file": str(fold_file),
            "train_subset": f"~folds/fold_{index}.txt",
            "eval_subset": f"folds/fold_{index}.txt",
        }
    return {
        "dataset_dir": str(dataset_path),
        "k": k,
        "seed": seed,
        "total_cases": len(cases),
        "folds": folds,
        "how_to_use": (
            "Per fold i: set Trainer.Dataset.subset to '~folds/fold_i.txt' (train on the other folds) and the "
            "Predictor/Evaluator Dataset.subset to 'folds/fold_i.txt' (score the held-out fold); give each fold "
            "a distinct train_name, then run_batch the fold configs."
        ),
        "next_actions": ["write_session_file", "write_workflow_config", "run_batch"],
    }


@_tool(description=(TOOL_DESCRIPTIONS["preview_volume"]))
def preview_volume(
    path: Annotated[str, Field(description="Host path of a SimpleITK-readable volume file (mha/nii.gz/...).")],
    slice_index: Annotated[
        int | None,
        Field(description="Slice to render along the chosen axis (clamped to the volume; default: the middle slice)."),
    ] = None,
    axis: Annotated[
        int, Field(description="Axis to slice along in the array's [Z,Y,X] order: 0 = depth (default), 1, or 2.")
    ] = 0,
    max_size: Annotated[
        int, Field(description="Maximum output edge in pixels; larger planes are strided down (default 512).")
    ] = 512,
) -> ToolResult:
    """Render one slice of a volume as a PNG for visual QC, with the plane's own figures beside it."""
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ValueError("preview_volume requires SimpleITK: pip install konfai[imaging].") from exc
    import numpy as np

    volume_path = Path(path).expanduser().resolve()
    if not volume_path.is_file():
        raise ValueError(f"Volume file not found: {volume_path}")

    reader = sitk.ImageFileReader()
    reader.SetFileName(str(volume_path))
    reader.ReadImageInformation()
    size_xyz = list(reader.GetSize())  # SimpleITK order (x, y, [z], ...)
    if len(size_xyz) == 3 and reader.GetNumberOfComponents() == 1:
        # 3-D scalar volume (the QC case): stream only the requested plane so the whole volume is never
        # materialised in RAM (mandatory lazy invariant). Array order is [Z, Y, X], i.e. reversed size_xyz.
        axis = int(min(max(axis, 0), 2))
        depth = list(reversed(size_xyz))[axis]
        index = depth // 2 if slice_index is None else int(min(max(slice_index, 0), depth - 1))
        sitk_axis = 2 - axis
        extract_index = [0, 0, 0]
        extract_index[sitk_axis] = index
        extract_size = list(size_xyz)
        extract_size[sitk_axis] = 1
        reader.SetExtractIndex(extract_index)
        reader.SetExtractSize(extract_size)
        plane = np.squeeze(sitk.GetArrayFromImage(reader.Execute()), axis=axis)
    else:
        # Uncommon layout (2-D, 4-D, or multi-component): read the whole image, then slice in memory.
        array = sitk.GetArrayFromImage(reader.Execute())
        while array.ndim > 3:
            array = array[0]
        if array.ndim == 3:
            axis = int(min(max(axis, 0), 2))
            depth = array.shape[axis]
            index = depth // 2 if slice_index is None else int(min(max(slice_index, 0), depth - 1))
            plane = np.take(array, index, axis=axis)
        else:
            plane = array
    plane = plane.astype(np.float32)
    # the plane's figures beside the picture: a black image is a constant plane or a squashed window
    unique = np.unique(plane)
    figures = {
        # the whole volume's geometry, from the header alone
        "volume": volume_geometry(reader),
        "shape": list(plane.shape),
        "min": float(plane.min()),
        "max": float(plane.max()),
        "mean": float(plane.mean()),
        "unique_count": int(unique.size),
        "unique_values": unique.tolist() if unique.size <= 16 else None,
    }
    low, high = np.percentile(plane, (1.0, 99.0))
    if high <= low:
        high = low + 1.0
    plane = np.clip((plane - low) / (high - low) * 255.0, 0.0, 255.0).astype(np.uint8)
    stride = max(1, -(-max(plane.shape) // max(max_size, 16)))
    plane = plane[::stride, ::stride]
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
        png_path = Path(handle.name)
    try:
        sitk.WriteImage(sitk.GetImageFromArray(plane), str(png_path))
        data = png_path.read_bytes()
    finally:
        png_path.unlink(missing_ok=True)
    return ToolResult(
        content=[FastMCPImage(data=data, format="png").to_image_content(), json.dumps(figures)],
        structured_content=figures,
    )


@_tool(description=(TOOL_DESCRIPTIONS["run_prediction"]))
def run_prediction(
    models: Annotated[
        str | list[str] | None,
        Field(
            description="Checkpoint path(s) to predict with (string or list; default: the configured run's newest checkpoint)."
        ),
    ] = None,
    gpu: Annotated[
        int | list[int] | None,
        Field(description="GPU index or indices; omit for CPU (excludes cpu)."),
    ] = None,
    cpu: Annotated[int | None, Field(description=_RUN_CPU_DESC)] = None,
    overwrite: Annotated[
        bool, Field(description="Overwrite existing prediction outputs without prompting (KonfAI --overwrite).")
    ] = False,
    quiet: Annotated[bool, Field(description="Quiet console output (KonfAI --quiet).")] = False,
    single_process: Annotated[bool, Field(description="Inline, one process (no DDP spawn, no GPU setup).")] = False,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Launch a prediction job from the current session `Prediction.yml`."""
    normalized_models = _normalize_string_list(models, field_name="models")
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    config_path = SESSION.config_path("prediction")
    if not config_path.exists():
        raise ValueError("Prediction.yml not found. Write a prediction config first.")

    resolved_models = SESSION.resolve_prediction_models(
        normalized_models, run_name=SESSION.configured_run_name("prediction", config_path)
    )
    missing = [str(path) for path in resolved_models if not path.exists()]
    if missing:
        raise ValueError(f"Model checkpoint(s) not found: {missing}")
    # No checkpoint at all is not a missing prerequisite this side can judge: KonfAI runs a model with zero
    # parameters as constructed (a registration engine has no weights to load) and refuses a parameterised
    # one itself, where the model is known. Blocking here made every weightless app unlaunchable through
    # the MCP. The readiness summary still reports the absent checkpoint, so it stays visible as advice.
    if resolved_models:
        blocked = SESSION.workflow_blocker("prediction", [str(path) for path in resolved_models])
        if blocked is not None:
            return blocked

    job_spec = _runtime_job_spec(
        kind="prediction",
        config_path=config_path,
        models=resolved_models,
        gpu=normalized_gpu,
        cpu=cpu,
        overwrite=overwrite,
        quiet=quiet,
        single_process=single_process,
    )
    launched = _launch_job(
        "prediction",
        job_spec["command"],
        config_path,
        extra_manifest={
            "devices": {"gpu": normalized_gpu or [], "cpu": cpu},
            "models": [str(path) for path in resolved_models],
        },
        target=job_spec["target"],
        kwargs=job_spec["kwargs"],
        devices=_job_devices(normalized_gpu, cpu),
    )
    return _launched(launched, wait, timeout_s)


@_tool(description=(TOOL_DESCRIPTIONS["run_evaluation"]))
def run_evaluation(
    gpu: Annotated[
        int | list[int] | None,
        Field(description="GPU index or indices; omit for CPU (excludes cpu)."),
    ] = None,
    cpu: Annotated[int | None, Field(description=_RUN_CPU_DESC)] = None,
    overwrite: Annotated[
        bool, Field(description="Overwrite existing evaluation outputs without prompting (KonfAI --overwrite).")
    ] = False,
    quiet: Annotated[bool, Field(description="Quiet console output (KonfAI --quiet).")] = False,
    single_process: Annotated[bool, Field(description="Inline, one process (no DDP spawn, no GPU setup).")] = False,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    """Launch an evaluation job from the current session `Evaluation.yml`."""
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    config_path = SESSION.config_path("evaluation")
    if not config_path.exists():
        raise ValueError("Evaluation.yml not found. Write an evaluation config first.")
    blocked = SESSION.workflow_blocker("evaluation")
    if blocked is not None:
        return blocked
    job_spec = _runtime_job_spec(
        kind="evaluation",
        config_path=config_path,
        gpu=normalized_gpu,
        cpu=cpu,
        overwrite=overwrite,
        quiet=quiet,
        single_process=single_process,
    )
    launched = _launch_job(
        "evaluation",
        job_spec["command"],
        config_path,
        extra_manifest={"devices": {"gpu": normalized_gpu or [], "cpu": cpu}},
        target=job_spec["target"],
        kwargs=job_spec["kwargs"],
        devices=_job_devices(normalized_gpu, cpu),
    )
    return _launched(launched, wait, timeout_s)


def _tool_run_transform(
    gpu: int | list[int] | None = None,
    cpu: int | None = None,
    overwrite: bool = False,
    quiet: bool = False,
    single_process: bool = False,
    config_file: str | None = None,
) -> dict[str, Any]:
    """Launch a dataset transform job from the current session `Transform.yml`."""
    config_path = _resolve_transform_config(config_file)
    normalized_gpu = _normalize_int_list(gpu, field_name="gpu")
    blocked = SESSION.workflow_blocker("transform", config_path=config_path)
    if blocked is not None:
        return blocked
    job_spec = _runtime_job_spec(
        kind="transform",
        config_path=config_path,
        gpu=gpu,
        cpu=cpu,
        overwrite=overwrite,
        quiet=quiet,
        single_process=single_process,
    )
    return _launch_job(
        "transform",
        job_spec["command"],
        config_path,
        extra_manifest={"devices": {"gpu": normalized_gpu or [], "cpu": cpu}},
        target=job_spec["target"],
        kwargs=job_spec["kwargs"],
        devices=_job_devices(normalized_gpu, cpu),
    )


def _tool_plan_transform(
    gpu: int | list[int] | None = None,
    cpu: int | None = None,
    overwrite: bool = False,
    config_file: str | None = None,
) -> dict[str, Any]:
    """Plan the transform without running it: per-case verdicts, budget, and what needs attention, for the ranks the
    same devices would launch (the plan divides the shared budget by them)."""
    _device_args(gpu, cpu)  # the launch's own check: gpu and cpu exclusive, cpu > 0
    ranks = len(_normalize_int_list(gpu, field_name="gpu") or []) or max(1, int(cpu or 1))
    config_path = _resolve_transform_config(config_file)
    blocked = SESSION.workflow_blocker("transform", config_path=config_path)
    if blocked is not None:
        return blocked
    with discard_scratch_configs(config_path) as scratch:
        return _run_api_in_subprocess(
            "konfai_mcp.runner:plan_transform_api",
            {
                "workspace_dir": str(SESSION.workspace_dir()),
                "config": str(config_path),
                "scratch_path": str(scratch),
                "ranks": ranks,
                "overwrite": bool(overwrite),
            },
        )


@_tool(description=(TOOL_DESCRIPTIONS["cancel_job"]))
def cancel_job(
    job_id: Annotated[str, Field(description="Job to cancel (as returned by a run_* launch or get_job_status).")],
    wait_s: Annotated[
        float, Field(description="Seconds to wait for a clean shutdown before the process group is killed (default 5).")
    ] = 5.0,
) -> dict[str, Any]:
    """Request job termination and wait briefly for a clean shutdown before killing it."""
    return _cancel_job_payload(job_id, wait_s=wait_s)


def _tool_request_validation(
    kind: WorkflowKind = "train",
    job_id: str | None = None,
) -> dict[str, Any]:
    """Ask a running training job to run a validation pass now, via SIGUSR1."""
    job = JOB_REGISTRY.get(job_id) if job_id is not None else SESSION.discover_latest_job(kind)
    if job is None or job.status not in ACTIVE_JOB_STATES:
        return {"ok": False, "detail": "No running training job to validate."}
    sigusr1 = getattr(signal, "SIGUSR1", None)  # absent on Windows
    delivered = sigusr1 is not None and JOB_REGISTRY.notify(job, sigusr1)
    return {
        "ok": delivered,
        "job_id": job.job_id,
        "detail": (
            "Validation requested; it runs at the next iteration boundary."
            if delivered
            else "Could not signal the job (already finished, or not signalable)."
        ),
    }


def _sent_revision(control_path: Path) -> int:
    """The revision of the last request written to ``control_path``, 0 when it holds none."""
    try:
        return int(json.loads(control_path.read_text(encoding="utf-8"))["revision"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def _live_control_state(job: Job, runtime_log: Path) -> dict[str, Any]:
    """What the trainer of ``job`` answered to its live requests, one entry per ``Live control`` line of its log, and
    the request of this job it has not answered."""
    answers: list[dict[str, Any]] = []
    try:
        with open(runtime_log, encoding="utf-8", errors="replace") as log:
            answers = [told for line in log if (told := parse_live_control(line)) is not None]
    except OSError:
        pass
    control_path = runtime_log.parent / "control.json"
    sent = _sent_revision(control_path)
    # A request older than the job was sent to an earlier run of this name: this one does not take it.
    ours = sent > 0 and control_path.stat().st_mtime >= job.created_at
    waiting = sent if ours and sent > max((told["revision"] for told in answers), default=0) else None
    running = job.status in ACTIVE_JOB_STATES
    if waiting is None:
        detail = "Every request was answered." if answers else "No request was sent to this run."
    elif running:
        detail = f"Request #{waiting} waits for the trainer's next poll (every 20 iterations): read again."
    else:
        detail = f"Request #{waiting} was not applied: the run ended before its next poll."
    return {"job_id": job.job_id, "running": running, "answers": answers, "waiting": waiting, "detail": detail}


def _tool_set_live_tunables(
    lr: float | None = None,
    it_validation: int | None = None,
    job_id: str | None = None,
    stop_after_epoch: bool = False,
    source: str = "assistant",
) -> dict[str, Any]:
    """Steer a running training job by writing a jailed, revisioned control file that names its ``source``, or with
    nothing to change read what its trainer answered to the requests so far."""
    job = JOB_REGISTRY.get(job_id) if job_id is not None else SESSION.discover_latest_job("train")
    runtime_log = SESSION.job_runtime_log_path(job) if job is not None and job.kind == "train" else None
    request = {
        key: value
        for key, value in (("lr", lr), ("it_validation", it_validation), ("stop_after_epoch", stop_after_epoch or None))
        if value is not None
    }
    next_actions = ["control_training", "read_live_metrics", "get_job_status"]
    if job is None or runtime_log is None:
        return {"ok": False, "detail": "No training job with a run directory yet."}
    if not request:
        return {"ok": True, **_live_control_state(job, runtime_log), "next_actions": next_actions}
    if job.status not in ACTIVE_JOB_STATES:
        return {"ok": False, "detail": "No running training job to tune."}
    control_path = WORKSPACE_LAYOUT.resolve_workspace_relative_path(str(runtime_log.parent / "control.json"))
    control_path.parent.mkdir(parents=True, exist_ok=True)
    if _live_control_state(job, runtime_log)["waiting"] is not None:
        # the trainer reads the last request only: one it has not read yet travels on in this one
        pending = json.loads(control_path.read_text(encoding="utf-8"))
        request = {**{key: value for key, value in pending.items() if key not in ("revision", "source")}, **request}
    revision = _sent_revision(control_path) + 1
    tmp = control_path.with_name(f".{control_path.name}.{uuid.uuid4().hex}.tmp")  # atomic write, like the job store
    sent = {"revision": revision, "source": [source, _isoformat(time.time())], **request}
    tmp.write_text(json.dumps(sent, indent=2), encoding="utf-8")
    os.replace(tmp, control_path)
    return {
        "ok": True,
        **_live_control_state(job, runtime_log),
        "revision": revision,
        "requested": request,
        "detail": f"Sent as request #{revision}. The trainer answers at its next poll (every 20 iterations): call "
        "control_training with nothing to change to read what it did.",
        "next_actions": next_actions,
    }


@_tool(description=(TOOL_DESCRIPTIONS["read_job_log"]))
def read_job_log(
    job_id: Annotated[str, Field(description="Job whose log to read.")],
    max_lines: Annotated[int, Field(description="Maximum lines returned after filtering (default 200).")] = 200,
    grep: Annotated[
        str | None,
        Field(
            description="Regex applied per line over a bounded window of the last max(20*max_lines, 2000) lines before the tail is taken."
        ),
    ] = None,
    source: Annotated[
        Literal["auto", "job", "runtime"],
        Field(
            description="'auto' prefers the runtime log except for failed jobs (their traceback lives in the console job log); 'job'/'runtime' force one."
        ),
    ] = "auto",
) -> dict[str, Any]:
    """Read (tail, page, or regex-filter) one job's log so failures can be diagnosed tool-only."""
    job = JOB_REGISTRY.get(job_id)
    runtime_log = SESSION.job_runtime_log_path(job)
    if source == "runtime":
        if runtime_log is None or not runtime_log.exists():
            raise ValueError(f"No runtime log found for job '{job_id}'.")
        path = runtime_log
    elif (
        source == "auto" and runtime_log is not None and runtime_log.exists() and job.status not in ("error", "killed")
    ):
        # A crashed child's traceback is written to the console log only (the KonfAI runtime log
        # is restored before the exception prints), so failed jobs must default to the job log.
        path = runtime_log
    else:
        path = job.log_path
    max_lines = max(max_lines, 1)
    scan_lines = max_lines if grep is None else max(max_lines * 20, 2000)
    lines = _read_text_tail(path, max_lines=scan_lines).splitlines()
    if grep is not None:
        pattern = re.compile(grep)
        lines = [line for line in lines if pattern.search(line)]
    selected = lines[-max_lines:]
    return {
        "job_id": job_id,
        "status": job.status,
        "path": str(path),
        "grep": grep,
        "lines_returned": len(selected),
        "content": "\n".join(selected),
        "next_actions": ["get_job_status", "check_config", "summarize_session"],
    }


@_tool(description=(TOOL_DESCRIPTIONS["read_live_metrics"]))
def read_live_metrics(
    kind: Annotated[
        WorkflowKind,
        Field(description="Job kind used to discover the latest job when job_id is omitted (default 'train')."),
    ] = "train",
    job_id: Annotated[
        str | None, Field(description="Exact job to read (default: the latest job of the given kind).")
    ] = None,
    max_entries: Annotated[
        int, Field(description="Recent metric entries returned (default 6; by_stage holds the latest per stage).")
    ] = 6,
) -> dict[str, Any]:
    """Read parsed live metrics from the current runtime log of a job."""
    job = JOB_REGISTRY.get(job_id) if job_id is not None else SESSION.discover_latest_job(kind)
    if job is None:
        raise ValueError(f"No job found for session '{WORKSPACE_LAYOUT.current_session}' and kind '{kind}'.")
    return SESSION.read_live_metrics_payload(job, max_entries)


def _tool_wait_for_job(
    job_id: str,
    timeout_s: float | None = None,
    poll_interval_s: float = 0.5,
) -> dict[str, Any]:
    """Block until a job becomes terminal, then return its final status payload (timeout semantics: see description)."""
    deadline = None if timeout_s is None else time.time() + max(timeout_s, 0.0)
    interval = max(poll_interval_s, 0.05)
    while True:
        payload = _job_payload(JOB_REGISTRY.get(job_id))
        if payload["status"] not in ACTIVE_JOB_STATES:
            return payload
        if deadline is not None and time.time() >= deadline:
            # A healthy 2h training outlives any single wait: that is a fact to report, not a failure
            # to raise (an exception paints a red error card over a job that is doing fine).
            payload["timed_out"] = True
            payload["waited_s"] = round(float(timeout_s or 0.0), 1)
            payload["note"] = (
                f"Job still {payload['status']} after {timeout_s:.1f}s of waiting: not a failure. "
                "Call get_job_status(wait=True) again, or read_live_metrics to watch progress."
            )
            payload["next_actions"] = ["get_job_status", "read_live_metrics", "read_job_log"]
            return payload
        time.sleep(interval)


# ------------------------------------------------------------------ one tool per object: the variants are its arguments


def _required(value: str | None, field: str, action: str) -> str:
    if not value:
        raise ValueError(f"{field} is required for action '{action}'.")
    return value


@_tool(description=(TOOL_DESCRIPTIONS["inspect_dataset"]))
def inspect_dataset(
    dataset_dir: Annotated[str, Field(description="The dataset root; with browse=True, any folder to explore.")],
    browse: Annotated[
        bool,
        Field(description="Return a bounded file tree with candidate dataset roots instead of the group analysis."),
    ] = False,
    groups: Annotated[list[str] | None, Field(description="Restrict the statistics to these groups.")] = None,
    extension: Annotated[str | None, Field(description="File extension to read; detected when omitted.")] = None,
    max_cases_per_group: Annotated[int, Field(description="Cases sampled per group for the statistics.")] = 10,
    seed: Annotated[int, Field(description="Sampling seed.")] = 0,
    include_stats: Annotated[bool, Field(description="Sampled statistics (False: structure only, fast).")] = True,
    depth: Annotated[int, Field(description="browse: folder depth of the tree.")] = 2,
    max_entries: Annotated[int, Field(description="browse: entries listed at most.")] = 200,
) -> dict[str, Any]:
    if browse:
        return SESSION.browse_dataset_payload(
            Path(dataset_dir).expanduser().resolve(), depth=depth, max_entries=max_entries
        )
    return _tool_inspect_dataset(
        dataset_dir,
        groups=groups,
        extension=extension,
        max_cases_per_group=max_cases_per_group,
        seed=seed,
        include_stats=include_stats,
    )


@mcp.tool(description=(TOOL_DESCRIPTIONS["read_file"]), meta=ALWAYS_LOAD)  # async, and it answers text
async def read_file(
    path: Annotated[
        str,
        Field(
            description="Relative to the session, or absolute for a dataset file; with template, the file name "
            "inside that template; a resource URI (docs://..., guide://..., template://...) reads that resource."
        ),
    ],
    template: Annotated[str | None, Field(description="An example template name: read one of its files.")] = None,
    max_chars: Annotated[int, Field(description="Characters returned at most.")] = 20000,
    offset: Annotated[int, Field(description="Character offset to start from.")] = 0,
    max_lines: Annotated[int, Field(description="Lines returned at most from a dataset file.")] = 200,
) -> dict[str, Any]:
    if "://" in path:
        # the resources, for a client that cannot read them itself
        try:
            parts = (await mcp.read_resource(path)).contents
        except Exception as exc:
            uris = sorted(str(r.uri) for r in await mcp.list_resources())
            templates = sorted(str(t.uri_template) for t in await mcp.list_resource_templates())
            raise ValueError(f"{exc}. Resources: {', '.join(uris)}. Templates: {', '.join(templates)}.") from None
        text = "\n".join(
            part.content if isinstance(part.content, str) else f"<{len(part.content)} bytes, {part.mime_type}>"
            for part in parts
        )
        return {
            "uri": path,
            "content": text[offset : offset + max_chars],
            "total_chars": len(text),
            "truncated": offset + max_chars < len(text),
        }
    if template is not None:
        return _tool_read_template_file(template, path, max_chars=max_chars, offset=offset)
    candidate = Path(path).expanduser()
    try:
        resolved = WORKSPACE_LAYOUT.resolve_workspace_relative_path(path)
    except ValueError:
        if not candidate.is_absolute():
            raise
        if offset:
            # paging: the raw text from offset, whatever max_lines says (the summary is the first page's), streamed
            return read_text_range(candidate.resolve(), max_chars=max_chars, offset=offset)
        return read_dataset_sidecar(candidate.resolve(), max_lines=max_lines, max_chars=max_chars)
    if resolved.suffix.lower() in HDF5_SUFFIXES:
        # run_app writes a registration's Transform.h5 into the session: its summary, not a text dump.
        return read_dataset_sidecar(resolved, max_lines=max_lines, max_chars=max_chars)
    return _tool_read_session_file(path, max_chars=max_chars, offset=offset)


@_tool(description=(TOOL_DESCRIPTIONS["check_component"]))
def check_component(
    classpath: Annotated[
        str,
        Field(
            description="`package.module:Class`, a session `File:Class`, or a bare package name; without kind "
            "only its top-level package is checked."
        ),
    ],
    kind: Annotated[
        Literal["transform", "criterion", "loss", "metric"] | None,
        Field(description="Contract to exercise in a smoke test; omit for the import pre-flight."),
    ] = None,
    shape: Annotated[
        list[int] | None, Field(description="Smoke test: dummy tensor shape, channel-first (default [1, 8, 8, 8]).")
    ] = None,
    init_kwargs: Annotated[
        dict[str, Any] | None, Field(description="Smoke test: constructor keyword arguments.")
    ] = None,
) -> dict[str, Any]:
    if kind is None:
        return _check_external_dependency(classpath)
    return _tool_run_component_smoke_test(classpath, kind, shape=shape, init_kwargs=init_kwargs)


@_tool(description=(TOOL_DESCRIPTIONS["check_config"]))
def check_config(
    workflow: Annotated[
        WorkflowKind | Literal["all"],
        Field(
            description="Which workflow config to check; 'all' checks every present config (instantiate and deeper)."
        ),
    ] = "train",
    level: Annotated[
        Literal["review", "instantiate", "setup", "train_step"],
        Field(
            description="review: schema and semantics, no runtime object; instantiate, setup, train_step: built "
            "in an isolated subprocess, each deeper than the last."
        ),
    ] = "review",
    models: Annotated[
        list[str] | None, Field(description="instantiate and deeper: checkpoint paths for a prediction or evaluation.")
    ] = None,
    config_file: Annotated[
        str | None, Field(description="instantiate and deeper: an alternate train config file of the session.")
    ] = None,
) -> dict[str, Any]:
    if level == "review":
        if workflow == "all":
            raise ValueError("level 'review' checks one workflow: pass train, prediction, evaluation or transform.")
        return SESSION.review_config_semantics(workflow)
    return _tool_validate_config_semantics(workflow, level=level, models=models, config_file=config_file)


@_tool(description=(TOOL_DESCRIPTIONS["run_transform"]))
def run_transform(
    dry_run: Annotated[
        bool,
        Field(description="Plan only: every case's verdict and the budget; nothing of the deliverable is written."),
    ] = False,
    gpu: Annotated[
        int | list[int] | None, Field(description="GPU index or indices; omit for CPU (excludes cpu).")
    ] = None,
    cpu: Annotated[int | None, Field(description=_RUN_CPU_DESC)] = None,
    overwrite: Annotated[bool, Field(description="Recompute outputs that already exist.")] = False,
    quiet: Annotated[bool, Field(description="Suppress the console output.")] = False,
    single_process: Annotated[bool, Field(description="Run inline in one process (no DDP spawn).")] = False,
    config_file: Annotated[
        str | None,
        Field(
            description="Alternate transform config in the session (e.g. Transform_masks.yml; default Transform.yml)."
        ),
    ] = None,
    wait: Annotated[bool, Field(description=_WAIT_DESC)] = False,
    timeout_s: Annotated[float | None, Field(description=_WAIT_TIMEOUT_DESC)] = None,
) -> dict[str, Any]:
    if dry_run:
        return _tool_plan_transform(gpu=gpu, cpu=cpu, overwrite=overwrite, config_file=config_file)
    return _launched(
        _tool_run_transform(
            gpu=gpu, cpu=cpu, overwrite=overwrite, quiet=quiet, single_process=single_process, config_file=config_file
        ),
        wait,
        timeout_s,
    )


@_tool(description=(TOOL_DESCRIPTIONS["session"]))
def session(
    action: Annotated[Literal["list", "create", "switch", "delete", "import"], Field(description="What to do.")],
    name: Annotated[str | None, Field(description="create, switch: the session name.")] = None,
    source_dir: Annotated[str | None, Field(description="import: the experiment directory to adopt.")] = None,
    include_artifacts: Annotated[
        Literal["link", "copy", "none"],
        Field(description="import: how Checkpoints, Predictions, Evaluations, Statistics and Dataset come along."),
    ] = "link",
    overwrite: Annotated[bool, Field(description="import: replace files already in the session.")] = False,
    switch: Annotated[bool, Field(description="create: make the new session current.")] = True,
    force: Annotated[bool, Field(description="delete: cancel the active jobs first.")] = False,
    from_example: Annotated[
        str | None, Field(description="create: seed the new session from this example template in the same call.")
    ] = None,
    workflows: Annotated[
        str | list[str] | None, Field(description="create with from_example: the workflow configs to seed.")
    ] = None,
) -> dict[str, Any]:
    if action == "list":
        return {
            "session": WORKSPACE_LAYOUT.current_session,
            "sessions": WORKSPACE_LAYOUT.available_sessions(),
            # a host UI (Studio) owns the session binding: create, switch and delete are refused
            "pinned_by_host": bool(os.environ.get("KONFAI_MCP_SESSION")),
        }
    if action == "create":
        if from_example is not None and not switch:
            raise ValueError("from_example seeds the new session, which needs switch=True")
        created = _tool_create_session(_required(name, "name", action), switch=switch)
        if from_example is not None:
            # one intention, one call: created to be seeded
            created["initialized"] = _tool_initialize_session(from_example=from_example, workflows=workflows)
        return created
    if action == "switch":
        return _tool_switch_session(_required(name, "name", action))
    if action == "delete":
        return _tool_delete_session(force=force)
    return _tool_import_experiment(
        _required(source_dir, "source_dir", action), include_artifacts=include_artifacts, overwrite=overwrite
    )


@_tool(description=(TOOL_DESCRIPTIONS["get_job_status"]))
def get_job_status(
    job_id: Annotated[str | None, Field(description="The job; omitted: every job of the session.")] = None,
    wait: Annotated[bool, Field(description="Block until the job ends or timeout_s expires.")] = False,
    timeout_s: Annotated[
        float | None, Field(description="wait: seconds before returning the current status with timed_out=true.")
    ] = None,
    poll_interval_s: Annotated[float, Field(description="wait: polling interval in seconds.")] = 0.5,
) -> dict[str, Any]:
    if job_id is None:
        return {"jobs": _tool_list_jobs(), "session": WORKSPACE_LAYOUT.current_session}
    if wait:
        return _tool_wait_for_job(job_id, timeout_s=timeout_s, poll_interval_s=poll_interval_s)
    return _job_payload(JOB_REGISTRY.get(job_id))


@_tool(description=(TOOL_DESCRIPTIONS["control_training"]))
def control_training(
    job_id: Annotated[str | None, Field(description="The training job; omitted: the running one.")] = None,
    lr: Annotated[
        float | None, Field(gt=0, description="New learning rate, applied now and kept by a running scheduler.")
    ] = None,
    it_validation: Annotated[int | None, Field(gt=0, description="New validation interval, in iterations.")] = None,
    validate_now: Annotated[bool, Field(description="Run a validation pass at the next iteration.")] = False,
    stop_after_epoch: Annotated[
        bool,
        Field(description="End the run when the epoch under way ends, on its validation, checkpoint and resume point."),
    ] = False,
    kind: Annotated[WorkflowKind, Field(description="Job kind to target when job_id is omitted.")] = "train",
    source: Annotated[
        str, Field(pattern=r"^[\w.-]{1,40}$", description="Who sends the request: recorded with what it changes.")
    ] = "assistant",
) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    if lr is not None or it_validation is not None or stop_after_epoch:
        payload = _tool_set_live_tunables(
            lr=lr, it_validation=it_validation, job_id=job_id, stop_after_epoch=stop_after_epoch, source=source
        )
    if validate_now:
        validation = _tool_request_validation(kind=kind, job_id=job_id)
        payload = {**payload, "validation": validation} if payload else validation
    if not payload:
        return _tool_set_live_tunables(job_id=job_id)
    return payload


@_tool(description=(TOOL_DESCRIPTIONS["describe_app"]))
def describe_app(
    ref: Annotated[str, Field(description="App reference: a local bundle path, a HuggingFace repo or repo/app.")],
    parameters: Annotated[
        bool, Field(description="Add the app's tunable model parameters and their constraints (imports its code).")
    ] = False,
    allow_untrusted_code: Annotated[
        bool, Field(description="parameters, for an app outside the catalogue: accept the import of its code.")
    ] = False,
    force_update: Annotated[bool, Field(description="Re-download a cached HuggingFace app.")] = False,
) -> dict[str, Any]:
    payload = APP_SERVICE.describe_app(ref, force_update=force_update)
    if parameters:
        tunables = APP_SERVICE.list_parameters(
            ref, allow_untrusted_code=allow_untrusted_code, force_update=force_update
        )
        payload = {**payload, "parameters": tunables}
    return payload


@_tool(description=(TOOL_DESCRIPTIONS["fetch_app"]))
def fetch_app(
    ref: Annotated[str, Field(description="App reference: a local bundle path, a HuggingFace repo or repo/app.")],
    path: Annotated[
        str | None,
        Field(description="Export the app as an editable bundle in this folder; omitted: import it into the session."),
    ] = None,
    display_name: Annotated[str | None, Field(description="Display name of the copy.")] = None,
    set_parameters: Annotated[
        dict[str, Any] | None, Field(description="Model parameter name->value overrides baked into the copied config.")
    ] = None,
    allow_untrusted_code: Annotated[
        bool,
        Field(
            description="import, for an app outside the catalogue: accept that its code is copied and run and its "
            "requirements installed."
        ),
    ] = False,
    overwrite: Annotated[bool, Field(description="export: replace files already in the destination.")] = False,
    force_update: Annotated[bool, Field(description="Re-download a cached HuggingFace app.")] = False,
) -> dict[str, Any]:
    if path is not None:
        return _tool_export_app(
            ref,
            path,
            display_name=display_name,
            set_parameters=set_parameters,
            force_update=force_update,
            overwrite=overwrite,
        )
    return _tool_import_app(
        ref,
        allow_untrusted_code=allow_untrusted_code,
        display_name=display_name,
        set_parameters=set_parameters,
        force_update=force_update,
    )


@_tool(description=(TOOL_DESCRIPTIONS["app_sources"]))
def app_sources(
    action: Annotated[Literal["add", "remove"], Field(description="add persists the reference; remove drops it.")],
    ref: Annotated[str, Field(description="An app bundle path or a HuggingFace repo id.")],
    allow_untrusted_code: Annotated[
        bool,
        Field(
            description="add: True once the user accepts that this source's apps import their code and install their "
            "requirements on this machine, with no question at each run. Never your decision."
        ),
    ] = False,
) -> dict[str, Any]:
    if action == "add":
        return APP_SERVICE.register_app_source(ref, allow_untrusted_code=allow_untrusted_code)
    return APP_SERVICE.unregister_app_source(ref)


@_tool(description=(TOOL_DESCRIPTIONS["read_scout_report"]))
def read_scout_report(
    name: Annotated[str | None, Field(description="The inspection's name; omitted: the session's inspections.")] = None,
) -> dict[str, Any]:
    if name:
        return SCOUT_SERVICE.read_report(name)
    return {"reports": SCOUT_SERVICE.list_reports(), "next_actions": ["read_scout_report", "run_scout_inspection"]}


#: Past this many datasets ``fidopt_catalog`` answers counts by task and anatomy in place of one line each.
_FIDOPT_LISTED = 100


def _head(value: Any, limit: int = 30) -> Any:
    """``value`` with every list cut to its first ``limit`` entries, the rest counted in a last one."""
    if isinstance(value, dict):
        return {key: _head(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        kept = [_head(item, limit) for item in value[:limit]]
        return [*kept, f"... {len(value) - limit} more"] if len(value) > limit else kept
    return value


def _fidopt_method_names(methods: list[dict[str, Any]]) -> dict[str, list[str]]:
    names: dict[str, list[str]] = {}
    for method in methods:
        names.setdefault(str(method.get("task")), []).append(method["name"])
    return names


@_tool(description=(TOOL_DESCRIPTIONS["fidopt_catalog"]))
def fidopt_catalog(
    dataset: Annotated[
        str | None, Field(description="One dataset's name for its descriptor; omitted: every dataset.")
    ] = None,
    task: Annotated[
        Literal["registration", "segmentation", "synthesis"] | None,
        Field(description="Restrict the datasets (and the methods) to one task."),
    ] = None,
    anatomy: Annotated[str | None, Field(description="Keep the datasets whose anatomy mentions this word.")] = None,
    methods: Annotated[bool, Field(description="Include the methods (of the task, or of the dataset's task).")] = True,
) -> dict[str, Any]:
    data_root = os.environ.get("FIDOPT_DATA")
    corpus = {
        "path": data_root,
        # what fidopt_run can score here: the corpus is built by each user, a descriptor alone is not a dataset
        "datasets_present": (
            sorted(p.name for p in Path(data_root).expanduser().iterdir() if p.is_dir() and any(p.iterdir()))
            if data_root and Path(data_root).expanduser().is_dir()
            else []
        ),
    }
    if dataset:
        described = FIDOPT.describe_dataset(dataset)
        wanted = described.get("task")
        # by name: fidopt_catalog(task=...) describes them
        listed = [m["name"] for m in FIDOPT.list_methods() if not wanted or m.get("task") == wanted] if methods else []
        return {
            "dataset": _head(described),
            "methods": listed,
            "corpus": corpus,
            "next_actions": ["fidopt_table", "fidopt_run"],
        }
    datasets = FIDOPT.list_datasets(task)
    if anatomy:
        datasets = [d for d in datasets if anatomy.lower() in str(d.get("anatomy") or "").lower()]
    found = FIDOPT.list_methods() if methods else []
    if len(datasets) > _FIDOPT_LISTED:
        # too many to read: what there is to choose from, and the two filters that bring a listing
        counts: dict[str, Counter[str]] = {}
        for d in datasets:
            counts.setdefault(str(d.get("task")), Counter())[str(d.get("anatomy"))] += 1
        names = _fidopt_method_names(found)
        return {
            "matching": len(datasets),
            "tasks": {
                name: {
                    "datasets": per_task.total(),
                    "anatomies": dict(per_task.most_common()),
                    "methods": names.get(name, []),
                }
                for name, per_task in sorted(counts.items())
            },
            "narrow": f"More than {_FIDOPT_LISTED} datasets match: pass task= and anatomy= for one line per dataset.",
            "corpus": corpus,
            "next_actions": ["fidopt_catalog"],
        }
    # one line per dataset: the descriptor (fidopt_catalog(dataset=...)) holds the rest
    compact = [
        {key: d.get(key) for key in ("name", "task", "anatomy", "modalities", "cases", "development")} for d in datasets
    ]
    tasks = {task} if task else {d.get("task") for d in datasets}
    return {
        "datasets": compact,
        # described for the one task in play; across tasks their names are enough to ask again
        **(
            {"methods": [m for m in found if m.get("task") in tasks]}
            if len(tasks) == 1
            else {"method_names": _fidopt_method_names(found)}
        ),
        "corpus": corpus,
        "next_actions": ["fidopt_catalog", "fidopt_table", "fidopt_run"],
    }


def main(
    transport: Literal["stdio", "sse", "streamable-http"] = "stdio",
    host: str | None = None,
    port: int | None = None,
    path: str | None = None,
    log_level: str | None = None,
    bearer_token: str | None = None,
    stateless_http: bool | None = None,
    json_response: bool | None = None,
) -> None:
    # MCP specification revision 2025-03-26 made HTTP sessions optional: a streamable HTTP
    # server MAY skip issuing an Mcp-Session-Id header, in which case every request is
    # self-contained and replicas need no session affinity. FastMCP exposes this as
    # stateless_http (and json_response for plain JSON bodies instead of per-request SSE).
    if stateless_http is None:
        stateless_http = _env_flag("KONFAI_MCP_STATELESS_HTTP")
    if json_response is None:
        json_response = _env_flag("KONFAI_MCP_JSON_RESPONSE")
    if (stateless_http or json_response) and transport != "streamable-http":
        raise ValueError(
            "stateless_http and json_response only apply to the 'streamable-http' transport "
            "(stdio is inherently per-process and the deprecated SSE transport requires sessions)."
        )
    auth_provider = _configure_transport_auth(
        transport, bearer_token=bearer_token or os.environ.get("KONFAI_MCP_BEARER_TOKEN")
    )
    transport_kwargs: dict[str, Any] = {}
    if transport == "stdio":
        if log_level is not None:
            transport_kwargs["log_level"] = log_level
        if threading.current_thread() is threading.main_thread():
            # stdin is read by a worker thread no cancellation interrupts, and the loop waits for it before it
            # can stop: a Ctrl+C would wait for the client's next line. Exit at once, with the interrupted status.
            signal.signal(signal.SIGINT, lambda _signum, _frame: os._exit(130))
    else:
        if host is not None:
            transport_kwargs["host"] = host
        if port is not None:
            transport_kwargs["port"] = port
        if path is not None:
            transport_kwargs["path"] = path
        if log_level is not None:
            transport_kwargs["log_level"] = log_level
        if transport == "streamable-http":
            transport_kwargs["stateless_http"] = stateless_http
            transport_kwargs["json_response"] = json_response
        if auth_provider is None and (host if host is not None else fastmcp_settings.host) in LOOPBACK_HOSTS:
            transport_kwargs["middleware"] = [Middleware(_LoopbackHostsOnly)]
    # MCP stdio transports must keep stdout protocol-clean for the client.
    mcp.run(transport, show_banner=False, **transport_kwargs)


if __name__ == "__main__":
    main()
