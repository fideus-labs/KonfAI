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

"""KonfAI Scout and FidOpt behind the MCP server.

Scout: an inspection is a tracked job running ``konfai_scout.inspect`` on a case JSON written under the session
(``Scout/<name>/``); the report is read back without its images. FidOpt: the adapter calls FidOpt's own CLI
(``KONFAI_MCP_FIDOPT`` names the ``fidopt`` executable) and launches only the operations
``KONFAI_MCP_FIDOPT_ALLOWED`` lists. Nothing of FidOpt is reimplemented here, and no test truth is read: FidOpt
itself keeps that on its scoring server.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess  # nosec B404 - FidOpt's own executable, argv lists, no shell
import uuid
from dataclasses import fields
from pathlib import Path
from typing import Any

from .workspace import WorkspaceLayout

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
_FIDOPT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@/:#-]{0,99}")


#: What ``read_report`` keeps of a view and of a measurement.
_VIEW_KEYS = ("id", "kind", "plane", "index", "position_mm", "box_mm", "mode", "sent", "size_px", "path")
_MEASUREMENT_KEYS = ("id", "kind", "reference", "box_measured", "values", "error")


def report_summary(path: Path) -> dict[str, Any] | None:
    """What a list of reports shows of one ``report.json``, or None when it cannot be read."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    conclusion = data.get("conclusion") or {}
    case = data.get("case") or {}
    return {
        "name": path.parent.name,
        "task": case.get("task"),
        "case": case.get("name"),
        "verdict": conclusion.get("verdict"),
        "confidence": conclusion.get("confidence"),
        "observations": len(data.get("observations") or []),
        "created_at": data.get("created_at"),
        "mode": (data.get("config") or {}).get("mode"),
        "model": (data.get("provider") or {}).get("model"),
        "error": data.get("error"),
    }


def report_dir(root: Path, name: str) -> Path:
    """The directory of the report ``name`` of ``root``, a session's ``Scout/``: no path reaches out of it."""
    folder = (root / name).resolve() if _NAME.fullmatch(name or "") else None
    if folder is None or folder.parent != root.resolve() or not (folder / "report.json").is_file():
        raise ValueError(f"No report named {name!r} in this session (read_scout_report without a name lists them).")
    return folder


def read_report(folder: Path) -> dict[str, Any]:
    """What a reader of the findings uses of the report in ``folder``, the directory ``report_dir`` gives;
    report.json keeps the rest (tile maps, hashes, requests, geometry)."""
    path = folder / "report.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    case = dict(data.get("case") or {})
    case["inputs"] = {
        role: entry.get("path") if isinstance(entry, dict) else entry
        for role, entry in (case.get("inputs") or {}).items()
    }
    return {
        "name": folder.name,
        "report_json": str(path),
        "report_md": str(folder / "report.md"),
        "schema_version": data.get("schema_version"),
        "created_at": data.get("created_at"),
        "duration_s": data.get("duration_s"),
        "case": case,
        "conclusion": data.get("conclusion"),
        "observations": data.get("observations") or [],
        "measurements": [{key: m.get(key) for key in _MEASUREMENT_KEYS} for m in data.get("measurements") or []],
        "views": [{key: view.get(key) for key in _VIEW_KEYS} for view in data.get("views") or []],
        "second_reading": data.get("second_reading"),
        "usage": data.get("usage"),
        "budget": data.get("budget"),
        "error": data.get("error"),
        "provider": data.get("provider"),
        "mode": (data.get("config") or {}).get("mode"),
    }


class ScoutService:
    """Inspections under the session's ``Scout/`` folder."""

    def __init__(self, workspace_layout: WorkspaceLayout) -> None:
        self.workspace_layout = workspace_layout

    def root(self) -> Path:
        return self.workspace_layout.ensure_session_workspace() / "Scout"

    def prepare_inspection(
        self,
        *,
        task: str,
        inputs: dict[str, str],
        name: str | None = None,
        labels: dict[str, str] | None = None,
        evaluation: list[str] | None = None,
        notes: str = "",
        gpu: list[int] | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """The job spec of one inspection: the case and config JSON written, the privacy gate passed. ``options``
        are ``ScoutConfig`` fields; the ``Budget`` ones (``max_*``) go to its budget. ``gpu`` is where Scout's own
        model is served (provider ``scout``); no other provider holds one."""
        try:
            from konfai_scout.case import CaseError, InspectionCase
            from konfai_scout.config import Budget, ScoutConfig
            from konfai_scout.providers import ProviderError, check_privacy
            from konfai_scout.providers.scout import require_vllm
        except ImportError as exc:
            raise ValueError("KonfAI Scout is not installed beside this server: pip install konfai-scout") from exc
        own_model = options.get("provider") == "scout"
        served_on = (gpu or [])[:1] if own_model else []  # its server starts on the first one
        if own_model and not served_on:
            raise ValueError(
                "KonfAI Scout's own model takes a GPU of 24 GB and this inspection is given none: name it "
                "(gpu=[0]), or have another provider inspect."
            )
        first = Path(next(iter(inputs.values()), "case")).expanduser().resolve()
        run_name = self.workspace_layout.sanitize_name(name or f"{task}_{first.parent.name}_{first.stem}"[:80])
        if not _NAME.fullmatch(run_name):
            raise ValueError("name: letters, digits, '.', '_' and '-' only.")
        if (self.root() / run_name / "report.json").exists():
            raise ValueError(f"Inspection {run_name!r} has a report already: give this one another name.")
        resolved = {role: str(Path(path).expanduser().resolve()) for role, path in inputs.items()}
        evaluations = [str(Path(p).expanduser().resolve()) for p in (evaluation or [])]
        try:
            case = InspectionCase.from_dict(
                {
                    "task": task,
                    "name": run_name,
                    "inputs": resolved,
                    "labels": labels or {},
                    "evaluation": evaluations,
                    "notes": notes,
                }
            )
            budget_keys = {f.name for f in fields(Budget)}
            budget = {key: options.pop(key) for key in tuple(options) if key in budget_keys}
            config = ScoutConfig(budget=Budget(**budget), **options)
            check_privacy(config)
            if own_model:
                require_vllm()  # refused here: the job could only fail
        except (CaseError, ProviderError, ValueError) as exc:
            raise ValueError(str(exc)) from exc
        output = self.root() / run_name
        output.mkdir(parents=True, exist_ok=True)
        case.save(output / "case.json")
        (output / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
        return {
            "kind": "scout",
            "run_name": run_name,
            "target": "konfai_mcp.runner:run_scout_inspection_api",
            "command": [
                "konfai-scout",
                "inspect",
                "--case",
                str(output / "case.json"),
                "--config",
                str(output / "config.json"),
                "--out",
                str(output),
            ],
            "kwargs": {
                "case": str(output / "case.json"),
                "config": str(output / "config.json"),
                "output": str(output),
                # a model behind an API or a server of its own holds no GPU here: the job reserves cpu, where
                # KonfAI Eval measures
                "gpu": served_on,
            },
            "output": str(output),
        }

    def list_reports(self) -> list[dict[str, Any]]:
        reports = []
        for path in sorted(self.root().glob("*/report.json")):
            if (summary := report_summary(path)) is not None:
                del summary["confidence"], summary["error"]  # read_scout_report gives both
                reports.append({**summary, "path": str(path)})
        return reports


def _gpu_of(args: list[str], default: list[int]) -> list[int]:
    """The GPU ids a fidopt argv names (``--gpu 0,1`` or ``--gpu=0``; none for ``cpu``), ``default`` when it names
    none."""
    for index, item in enumerate(args):
        value = (
            item.split("=", 1)[1]
            if item.startswith("--gpu=")
            else args[index + 1]
            if item == "--gpu" and index + 1 < len(args)
            else None
        )
        if value is not None:
            return [int(v) for v in value.split(",") if v.strip().isdigit()]
    return default


class FidoptAdapter:
    """FidOpt through its own CLI; nothing reimplemented, nothing launched outside the allowed list."""

    def __init__(self, workspace_layout: WorkspaceLayout) -> None:
        self.workspace_layout = workspace_layout
        self.executable = os.environ.get("KONFAI_MCP_FIDOPT") or shutil.which("fidopt") or "fidopt"
        allowed = os.environ.get("KONFAI_MCP_FIDOPT_ALLOWED", "check")
        self.allowed = tuple(part.strip() for part in allowed.split(",") if part.strip())
        self.timeout = 120.0

    def available(self) -> None:
        if not (Path(self.executable).exists() or shutil.which(self.executable)):
            raise ValueError(
                "FidOpt is not reachable from this server: set KONFAI_MCP_FIDOPT to the fidopt executable of a FidOpt "
                "checkout."
            )

    def _cli(self, *args: str) -> str:
        self.available()
        completed = subprocess.run(  # nosec B603
            [self.executable, *args], capture_output=True, text=True, timeout=self.timeout, check=False
        )
        if completed.returncode != 0:
            raise ValueError(f"fidopt {' '.join(args)} failed: {completed.stderr.strip()[-800:]}")
        return completed.stdout

    @staticmethod
    def _check_name(value: str, what: str) -> str:
        if not isinstance(value, str) or not _FIDOPT_NAME.fullmatch(value):
            raise ValueError(f"{what}: letters, digits, '.', '_', '-', '@', '/', ':' and '#' only.")
        return value

    def catalog(self, dataset: str | None = None, task: str | None = None) -> dict[str, Any]:
        """What ``fidopt catalog`` prints: the datasets or one descriptor, the methods, the datasets built here."""
        args = [*([self._check_name(dataset, "dataset")] if dataset else []), *(["--task", task] if task else [])]
        try:
            text = self._cli("catalog", *args)
        except ValueError as error:
            if "invalid choice: 'catalog'" in str(error):
                raise ValueError(
                    f"{self.executable} has no catalog command: fidopt_catalog needs FidOpt 0.1.1 or later."
                ) from None
            raise ValueError(str(error).splitlines()[-1]) from None  # argparse's last line is the cause
        return json.loads(text)

    def table(self, dataset: str, research: bool = False) -> dict[str, Any]:
        self._check_name(dataset, "dataset")
        try:
            text = self._cli("table", dataset, "--json", *(["--research"] if research else []))
        except ValueError as error:
            # argparse's last line is the cause; it names FidOpt's own CLI for the list, which here is a tool
            raise ValueError(f"{str(error).splitlines()[-1]} (through this server: fidopt_catalog)") from None
        return json.loads(text)

    def prepare_run(
        self,
        operation: str,
        method: str,
        dataset: str,
        cases: list[str] | None,
        scout: str | None,
        scout_allow_cloud: bool,
        extra: list[str] | None,
        allow_untrusted_code: bool = False,
    ) -> dict[str, Any]:
        """The job spec of one allowed FidOpt operation. FidOpt runs any app of Hugging Face it is given, its code
        and requirements included: one its catalogue does not list takes ``allow_untrusted_code``."""
        if operation not in self.allowed:
            raise ValueError(
                f"fidopt {operation!r} is not allowed on this server (KONFAI_MCP_FIDOPT_ALLOWED={','.join(self.allowed)})."
            )
        self.available()
        if operation == "check" and method.partition("@")[0] == "identity":
            raise ValueError(
                "identity is the unregistered pair, not a method: there is nothing of it to check. It is a row of "
                "fidopt run."
            )
        # where a dataset's cases live is FidOpt's to resolve (a derived dataset reads its source's folder): a missing
        # corpus is FidOpt's own error in the job log
        args = [operation, self._check_name(method, "method")]
        if operation == "check":
            if dataset:
                if not cases or len(cases) != 1:
                    raise ValueError("fidopt check on a dataset takes one of its cases: cases=[CASE] (check --on).")
                args += ["--on", self._check_name(dataset, "dataset"), self._check_name(cases[0], "case")]
        else:
            args.append(self._check_name(dataset, "dataset"))
            for case in cases or []:
                args += ["--case", self._check_name(case, "case")]
        if scout:
            if not re.fullmatch(r"[a-z]+(:[A-Za-z0-9._:/-]+)?", scout):
                raise ValueError("scout: PROVIDER or PROVIDER:MODEL.")
            args += ["--scout", scout]
            if scout_allow_cloud:
                args.append("--scout-allow-cloud")
        for item in extra or []:
            # no '/' and no '..', so that no value steers FidOpt to a path; '=' is --set's NAME=VALUE
            if ".." in item or not re.fullmatch(r"[A-Za-z0-9._:=,-]+", item):
                raise ValueError(f"extra argument {item!r}: flags and plain values only, no paths outside the corpus.")
            args.append(item)
        app = method.partition("#")[0]  # with a revision, no app of the catalogue
        if not allow_untrusted_code and app not in {
            "identity",
            *(listed["name"].partition("#")[0] for listed in self.catalog()["methods"]),
        }:
            raise ValueError(
                f"fidopt {operation} {method!r} imports the app's Python code and pip-installs its requirements, and "
                "fidopt_catalog does not list it: pass allow_untrusted_code=True once the user accepts that."
            )
        # one folder per launch: two checks of one method must not share an output
        label = self.workspace_layout.sanitize_name(
            f"fidopt_{operation}_{method}_{dataset or 'none'}_{uuid.uuid4().hex[:6]}"
        )
        output = self.workspace_layout.ensure_session_workspace() / "FidOpt" / label
        output.mkdir(parents=True, exist_ok=True)
        # FidOpt writes its rows where its own configuration says, so the job's folder only records what was asked
        # (and is never the empty output the registry would read as a failed run).
        (output / "command.json").write_text(
            json.dumps({"executable": self.executable, "args": args}, indent=1), encoding="utf-8"
        )
        return {
            "kind": "fidopt",
            "run_name": label,
            "target": "konfai_mcp.runner:run_fidopt_api",
            "command": [self.executable, *args],
            "kwargs": {"executable": self.executable, "args": args},
            "output": str(output),
            # a FidOpt job holds the GPU its --gpu names, else FidOpt's own default (fidopt/cli.py): GPU 0, the CPU
            # when CUDA_VISIBLE_DEVICES is set and empty
            "gpu": _gpu_of(args, [] if os.environ.get("CUDA_VISIBLE_DEVICES") == "" else [0]),
        }
