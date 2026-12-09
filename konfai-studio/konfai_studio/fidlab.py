# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fideus Labs LLC

"""FidLab from Studio: its experiments as its checkout records them, its runs started through fabro's own CLI.

Nothing of FidLab is reimplemented. An experiment is the folder the lab commits (request, protocol, noise floor,
rounds, report, hidden test) and Studio only reads it. A run is started by ``fabro``, stops at its gates in fabro's
own interface, and its hidden test stays approved on the runner's host, by a person: Studio offers neither.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess  # nosec B404
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

router = APIRouter()

_EXPERIMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")  # one folder name: no separator, no leading dot
_DOCUMENTS = ("request", "protocol", "report", "stopped")
_FABRO_TIMEOUT_S = 60.0


def _root() -> Path | None:
    """The FidLab checkout ``KONFAI_STUDIO_FIDLAB`` names; without one Studio's FidLab window says how to name it."""
    value = os.environ.get("KONFAI_STUDIO_FIDLAB")
    folder = Path(value).expanduser() if value else None
    return folder if folder and (folder / "experiments").is_dir() else None


def _folder(name: str) -> Path:
    root = _root()
    folder = root / "experiments" / name if root and _EXPERIMENT.fullmatch(name) else None
    if folder is None or not folder.is_dir():
        raise HTTPException(404, f"no FidLab experiment named {name!r}")
    return folder


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _state(folder: Path) -> dict[str, Any]:
    """The runner's record of the experiment as the lab committed it, else what its newest round left."""
    results = folder / "results"
    numbered = sorted((p for p in results.glob("*.json") if p.stem.isdigit()), key=lambda p: int(p.stem))
    state = _load(results / "all.json") or (_load(numbered[-1]) if numbered else None)
    return state if isinstance(state, dict) else {}


def _summary(folder: Path, state: dict[str, Any]) -> dict[str, Any]:
    plan = state.get("plan") or _load(folder / "plan.json") or {}
    request = _load(folder / "request.json") or {}
    submission = _load(folder / "submission.json") or state.get("submission")
    rounds = len(list((folder / "rounds").glob("*.json")))
    reached = {
        "request": (folder / "request.md").is_file(),
        "protocol": (folder / "protocol.md").is_file(),
        "noise": bool(state.get("noise")) or (folder / "noise.json").is_file(),
        "rounds": rounds > 0,
        "report": (folder / "report.md").is_file(),
        "test": bool(submission),
    }
    return {
        "name": folder.name,
        "method": plan.get("method") or request.get("method"),
        "family": plan.get("family") or request.get("family"),
        "lever": request.get("lever"),
        "steps": reached,
        "stage": next((step for step in reversed(reached) if reached[step]), None),
        "rounds": rounds,
        "verdict": (submission or {}).get("verdict"),
        "stopped": (folder / "stopped.md").is_file(),
        "spent": state.get("spent"),
        "budget": plan.get("budget"),
    }


def _tries(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Each candidate against the baseline, as the runner's rule read it: the gain is in noise thresholds."""
    main = (state.get("noise") or {}).get("main") or {}
    tries = []
    for label, entry in (state.get("labels") or {}).items():
        against = entry.get("vs_baseline") or {}
        means = entry.get("datasets") or {}
        tries.append(
            {
                "label": label,
                "alias": entry.get("alias") or label,
                "round": entry.get("round"),
                "set": entry.get("set") or [],
                "gpu_seconds": entry.get("gpu_seconds"),
                "main": against.get("main"),
                "datasets": {
                    dataset: verdict
                    | {"value": (means.get(dataset) or {}).get(verdict.get("measure") or main.get(dataset))}
                    for dataset, verdict in (against.get("datasets") or {}).items()
                },
            }
        )
    return sorted(tries, key=lambda t: t["round"] or 0)


@router.get("/api/fidlab")
async def overview() -> dict[str, Any]:
    """Whether a FidLab checkout is configured, and its experiments: the dated ones newest first, then the studies."""
    root = _root()
    if root is None:
        return {"configured": False, "experiments": []}
    folders = (p for p in (root / "experiments").iterdir() if p.is_dir())
    dated = sorted(folders, key=lambda p: (p.name[:1].isdigit(), p.name), reverse=True)
    server = os.environ.get("FABRO_SERVER", "")
    return {
        "configured": True,
        "fabro": server if server.startswith("http") else "http://127.0.0.1:32276",
        "experiments": [_summary(folder, _state(folder)) for folder in dated],
    }


@router.get("/api/fidlab/experiment")
async def experiment(name: str = Query(...)) -> dict[str, Any]:
    """One experiment: its path, its candidates against the baseline and the noise floor, its documents."""
    folder = _folder(name)
    state = _state(folder)
    noise = state.get("noise") or _load(folder / "noise.json") or {}
    main, thresholds = noise.get("main") or {}, noise.get("thresholds") or {}
    documents = {}
    for document in _DOCUMENTS:
        path = folder / f"{document}.md"
        if path.is_file():
            documents[document] = path.read_text(encoding="utf-8", errors="replace")
    return _summary(folder, state) | {
        "baseline": state.get("baseline"),
        "history": state.get("history") or [],
        "tries": _tries(state),
        "noise": {
            dataset: {"measure": measure, "threshold": (thresholds.get(dataset) or {}).get(measure)}
            for dataset, measure in main.items()
        },
        "pairs": state.get("datasets") or {},
        "submission": _load(folder / "submission.json") or state.get("submission"),
        "documents": documents,
    }


class _RunRequest(BaseModel):
    experiment: str
    goal: str


@router.post("/api/fidlab/runs")
def start_run(req: _RunRequest) -> dict[str, Any]:
    """Start FidLab's research workflow on a new experiment. Its gates stay with the person: never auto-approved."""
    root = _root()
    name, goal = req.experiment.strip(), req.goal.strip()
    if root is None:
        raise HTTPException(404, "FidLab is not configured: KONFAI_STUDIO_FIDLAB names its checkout")
    if not _EXPERIMENT.fullmatch(name):
        raise HTTPException(
            400, "An experiment's name holds letters, digits, dots and dashes: 2026-12-06-lung-convexadam"
        )
    if (root / "experiments" / name).exists():
        raise HTTPException(409, f"Experiment {name} already exists. A run that stopped is resumed from Fabro.")
    if not goal:
        raise HTTPException(400, "Say what the experiment should find out.")
    fabro = shutil.which("fabro") or str(Path.home() / ".fabro/bin/fabro")
    command = [
        fabro,
        "run",
        "research",
        "--environment",
        "fidlab-gpu",
        "--detach",
        "-I",
        f"experiment={name}",
        f"--goal={goal}",
    ]
    try:
        process = subprocess.run(  # nosec B603 - an argv list, no shell
            command,
            cwd=root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_FABRO_TIMEOUT_S,
        )
    except OSError as error:
        raise HTTPException(502, f"Fabro could not be started: {error}") from error
    except subprocess.TimeoutExpired as error:
        raise HTTPException(504, f"Fabro did not answer in {_FABRO_TIMEOUT_S:.0f} s.") from error
    said = (process.stdout.strip() or process.stderr.strip()).splitlines()
    if process.returncode:
        raise HTTPException(502, "\n".join(said[-6:]) or f"Fabro exited with status {process.returncode}.")
    return {"experiment": name, "run": said[-1] if said else ""}
