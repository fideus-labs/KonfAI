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

"""App-facing services for the KonfAI MCP server.

The *use an app* half of the lifecycle, beside the train/predict/evaluate loop: discover published
KonfAI apps and read their ``app.json`` manifest so the agent can decide whether an existing app
already solves the user's task before authoring and training a config from scratch.

Discovery is layered over a referenced catalogue of app sources (the same ``{"apps": [...]}`` shape
the ``konfai-apps`` server consumes via ``--apps``): a shipped default, a per-workspace editable
file, and a ``KONFAI_MCP_APP_CATALOG`` env override, plus an ad-hoc per-call override.

Heavy ``konfai_apps`` imports happen lazily inside methods (like ``catalog.py`` does for ``konfai``),
so importing this module is cheap and does not hard-require the optional ``konfai-apps`` package.

This module is the SAFE tier: ``list_apps``/``describe_app`` read manifest metadata only. They never
import an app's model ``.py`` nor pip-install its requirements (only the parameter/inference tools do
that, for an app of a catalogue source or behind ``allow_untrusted_code``: see ``_require_trust``).
"""

from __future__ import annotations

import contextlib
import html
import json
import os
import re
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from konfai_mcp.config_io import load_yaml, schema_mistakes, validate_yaml_content

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .server_support import WorkspaceLayout

DEFAULT_CATALOG_PATH = Path(__file__).resolve().parent / "apps_catalog.json"


@contextlib.contextmanager
def _exclusive(lock: Path) -> Iterator[None]:
    """One process at a time past here for ``lock``; the lock goes with the process holding it."""
    with open(lock, "a") as handle:
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        # ponytail: no lock on Windows, where an addition and a removal at the same instant may still race;
        # msvcrt.locking is the upgrade.
        yield


def _import_app_repository() -> Any:
    """Import ``konfai_apps.app_repository`` lazily, failing at point-of-use with an install hint."""
    try:
        from konfai_apps import app_repository
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "KonfAI MCP app tools require the 'konfai-apps' package. Install it with: pip install konfai-apps"
        ) from exc
    return app_repository


def _manifest_info(ref: str, force_update: bool) -> Any:
    """The app ``ref`` names, for a read in the server process: its preset checked for the paths a preset may not set
    only, since resolving its overrides (``LocalAppRepository.use_preset``) imports the app's model code."""
    app_repository = _import_app_repository()
    base, preset = app_repository.split_preset(ref)
    info = app_repository.get_app_repository_info(base, force_update)
    if isinstance(info, app_repository.LocalAppRepository):
        info.use_preset(preset, read_model=False)
    else:
        info.use_preset(preset)
    return info


def _source_of(info: Any) -> str:
    """Map a resolved repository object to a coarse source label."""
    name = type(info).__name__
    if "FromHF" in name:
        return "hf"
    if "RemoteServer" in name:
        return "remote"
    return "local"


_CITATION = re.compile(r"(?:<b>[^<]*</b>\s*(?:<br\s*/?>\s*)*)?<cite>.*?</cite>", re.IGNORECASE | re.DOTALL)
_LINK = re.compile(r"<a\s[^>]*href=['\"]([^'\"]+)['\"][^>]*>(.*?)</a>", re.IGNORECASE | re.DOTALL)


def _plain_text(text: str, citations: bool = True) -> str:
    """An ``app.json`` description as text. They are written in HTML for a viewer, and a model pays for every tag.

    A link keeps its address beside its text. ``citations=False`` leaves out the ``<cite>`` references with the
    heading right before them.
    """
    if not citations:
        text = _CITATION.sub("", text)
    text = _LINK.sub(lambda link: link[2] if link[1] in link[2] else f"{link[2]} ({link[1]})", text)
    text = re.sub(r"<[^>]+>", "", re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _slots(entries: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Render a ``{key: DataEntry}`` mapping as a JSON-clean input/output descriptor.

    An optional input may declare a ``default`` in app.json (``"ones"``/``"zeros"``): the app's runtime
    synthesises that volume when the input is omitted. Surface it so the agent knows both that the input
    is optional (``required: false``) and how a missing one is filled.
    """
    slots: dict[str, dict[str, Any]] = {}
    for key, entry in entries.items():
        slot: dict[str, Any] = {
            "display_name": entry.display_name,
            "volume_type": entry.volume_type.value,
            "required": entry.required,
        }
        default = getattr(entry, "default", None)
        if default is not None:
            slot["default"] = default
        slots[key] = slot
    return slots


class AppService:
    """Discover KonfAI apps from a referenced catalogue and read their manifest metadata.

    Injected with the same ``WorkspaceLayout`` as ``SessionService`` so a per-workspace catalogue
    file lives alongside the session workspaces.
    """

    def __init__(self, workspace_layout: WorkspaceLayout, default_catalog_path: Path | None = None) -> None:
        self.workspace_layout = workspace_layout
        self.default_catalog_path = default_catalog_path or DEFAULT_CATALOG_PATH

    #: catalogue resolution -------------------------------------------------------------------

    @staticmethod
    def _read_catalog_file(path: Path) -> list[str]:
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid app catalog JSON at {path}: {exc}") from exc
        apps = data.get("apps") if isinstance(data, dict) else None
        if not isinstance(apps, list):
            raise ValueError(f"App catalog {path} must be a JSON object with an 'apps' list.")
        return [str(item) for item in apps]

    def _workspace_catalog_path(self) -> Path:
        return self.workspace_layout.apps_catalog_path()

    def resolve_catalog(self) -> tuple[list[str], dict[str, Any]]:
        """Merge the shipped default, the workspace file, and the env override (in that precedence).

        Later sources are appended; duplicates are dropped preserving first-seen order. Returns the
        merged reference list plus a per-source provenance map so the agent can see where each
        entry came from.
        """
        provenance: dict[str, Any] = {}
        merged: list[str] = []

        default_refs = self._read_catalog_file(self.default_catalog_path)
        provenance["default"] = {"path": str(self.default_catalog_path), "apps": default_refs}
        merged.extend(default_refs)

        workspace_path = self._workspace_catalog_path()
        if workspace_path.exists():
            workspace_refs = self._read_catalog_file(workspace_path)
            provenance["workspace"] = {"path": str(workspace_path), "apps": workspace_refs}
            merged.extend(workspace_refs)

        env_value = os.environ.get("KONFAI_MCP_APP_CATALOG")
        if env_value:
            env_path = Path(env_value).expanduser()
            env_refs = self._read_catalog_file(env_path) if env_path.exists() else []
            provenance["env"] = {"path": str(env_path), "exists": env_path.exists(), "apps": env_refs}
            merged.extend(env_refs)

        seen: set[str] = set()
        deduped: list[str] = []
        for ref in merged:
            if ref not in seen:
                seen.add(ref)
                deduped.append(ref)
        return deduped, provenance

    #: reference classification ---------------------------------------------------------------

    @staticmethod
    def _classify(ref: str) -> str:
        """Classify a catalogue entry, mirroring ``get_app_repository_info`` dispatch.

        Returns one of: ``local`` (an existing path to an app folder), ``remote``
        (``host:port:name``), ``remote_server`` (``host:port[|token]`` to expand into its apps), each
        reached over HTTPS when prefixed ``https://``,
        ``hf_app`` (``repo_id:app_name``), ``hf_repo`` (a bare ``repo_id`` to expand into its apps),
        or ``unknown``. A ``#preset`` after the reference does not change what it names.
        """
        ref = _import_app_repository().split_preset(ref)[0]
        if Path(ref).expanduser().exists():
            return "local"
        parts = ref.removeprefix("https://").split(":")
        if len(parts) >= 3 and parts[1].isdigit():
            return "remote"
        # 'host:port[|token]' is a remote server to enumerate (not a single app).
        if len(parts) == 2 and parts[1].split("|")[0].isdigit():
            return "remote_server"
        # An HF app id is 'repo_id:app_name' where repo_id is 'org/name': require the '/', so a
        # bare 'host:port' is not mistaken for an HF app.
        if ":" in ref and "/" in ref.split(":", 1)[0]:
            return "hf_app"
        if ":" not in ref and "/" in ref:
            return "hf_repo"
        return "unknown"

    #: tools ----------------------------------------------------------------------------------

    def list_apps(
        self,
        repos: list[str] | None = None,
        include_summary: bool = False,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Enumerate apps from the catalogue (or an ad-hoc ``repos`` override).

        Bare HuggingFace ``repo_id`` entries are expanded into their contained apps; single app ids,
        local paths, and remote entries are passed through. This is cheap by default (no manifest
        resolution); set ``include_summary`` to also fetch each app's display name / short
        description / modality (slower, one resolve per app, best-effort).
        """
        app_repository = _import_app_repository()

        if repos is not None:
            entries = [str(ref) for ref in repos]
            catalog: dict[str, Any] = {"override": entries}
        else:
            entries, catalog = self.resolve_catalog()

        # Every Hugging Face repository at once, so a slow Hub is waited for once; an app is summarised from the
        # files its repository's listing downloaded, never read from the Hub on its own.
        kinds = {ref: self._classify(ref) for ref in entries}
        hf_repos = [ref for ref in entries if kinds[ref] == "hf_repo"]
        if include_summary:
            hf_repos += [ref.partition(":")[0] for ref in entries if kinds[ref] == "hf_app"]

        def hf_listing(repo: str) -> list[str] | Exception:
            try:
                return list(app_repository.get_available_apps_on_hf_repo(repo, force_update))
            except Exception as exc:  # network / repo errors -> report, keep going
                return exc

        with ThreadPoolExecutor() as pool:
            hf_listings = dict(zip(hf_repos, pool.map(hf_listing, hf_repos), strict=True))

        apps: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for ref in entries:
            kind = kinds[ref]
            if kind == "hf_repo":
                names = hf_listings[ref]
                if isinstance(names, Exception):
                    errors.append({"ref": ref, "error": f"{type(names).__name__}: {names}"})
                    continue
                for name in names:
                    apps.append({"ref": f"{ref}:{name}", "source": "hf", "repo": ref, "app_name": name})
            elif kind == "remote_server":
                try:
                    scheme = "https://" if ref.startswith("https://") else ""
                    base, _, token = ref.removeprefix(scheme).partition("|")
                    host, port_str = base.split(":")
                    from konfai import RemoteServer

                    ca_cert = (os.environ.get("KONFAI_API_CA_CERT") or None) if scheme else None
                    server = RemoteServer(host, int(port_str), token or None, bool(scheme), ca_cert)
                    names = app_repository.get_available_apps_on_remote_server(server)
                except Exception as exc:  # server unreachable / auth -> report, keep going
                    errors.append({"ref": ref, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                suffix = f"|{token}" if token else ""
                for name in names:
                    apps.append(
                        {
                            "ref": f"{scheme}{host}:{port_str}:{name}{suffix}",
                            "source": "remote",
                            "repo": f"{scheme}{host}:{port_str}",
                            "app_name": name,
                        }
                    )
            elif kind == "hf_app":
                repo, _, name = ref.partition(":")
                apps.append({"ref": ref, "source": "hf", "repo": repo, "app_name": name})
            elif kind == "local":
                if app_repository.is_legacy(Path(app_repository.split_preset(ref)[0]).expanduser() / "app.json"):
                    continue
                apps.append({"ref": ref, "source": "local", "app_name": Path(ref).expanduser().name})
            elif kind == "remote":
                apps.append({"ref": ref, "source": "remote"})
            else:
                errors.append({"ref": ref, "error": "Unrecognized app reference format."})

        if include_summary:
            downloaded = {
                repo: app_repository.get_downloaded_apps_on_hf_repo(repo)
                for repo, listed in hf_listings.items()
                if not isinstance(listed, Exception)
            }
            cards = {repo: app_repository.get_card_of_hf_repo(repo) for repo in downloaded}
            for app in list(apps):
                listed = hf_listings.get(app["repo"]) if app["source"] == "hf" else None
                if isinstance(listed, Exception):
                    app["summary_error"] = f"{type(listed).__name__}: {listed}"
                    continue
                if listed is not None and app["app_name"] not in listed:
                    if app["app_name"] in downloaded[app["repo"]]:  # there, and off the list: a legacy app
                        apps.remove(app)
                        continue
                    app["summary_error"] = f"'{app['app_name']}' is not among the apps listed in '{app['repo']}'"
                    continue
                ref = downloaded[app["repo"]].get(app["app_name"]) if listed is not None else app["ref"]
                if ref is None:
                    app["summary_error"] = f"the files of '{app['app_name']}' are still being downloaded; list again"
                    continue
                try:
                    summary = self.describe_app(ref, force_update=False)
                except Exception as exc:  # resolution is best-effort here
                    app["summary_error"] = f"{type(exc).__name__}: {exc}"
                    continue
                app["display_name"] = summary["display_name"]
                app["short_description"] = summary["short_description"]
                app["inputs"] = list(summary["inputs"].keys())
                app["outputs"] = list(summary["outputs"].keys())
                if "task" in summary:
                    app["task"] = summary["task"]
                if "previews" in summary:
                    app["previews"] = summary["previews"]
                if listed is not None:
                    app["repo_card"] = cards[app["repo"]]

        return {
            "apps": apps,
            "count": len(apps),
            "catalog": catalog,
            "errors": errors,
            "next_actions": ["describe_app", "design_config_strategy"],
        }

    def describe_app(self, ref: str, force_update: bool = False) -> dict[str, Any]:
        """Resolve one app and return its ``app.json`` manifest as a JSON-clean payload.

        SAFE: reads manifest metadata only (display name, description, input/output modality,
        capabilities, checkpoints, terminology). It does not import the app's model code or install
        its requirements.
        """
        info = _manifest_info(ref, force_update)
        inference, evaluation, uncertainty = info.has_capabilities()
        finetunable = info.is_finetunable()

        # Route by what the app can actually do instead of dead-ending on describe/design. run_app runs the
        # app AS PUBLISHED; fetch_app is offered beside it for the case where the app has to be modified
        # first. fine_tune_app is only offered when the app ships a train config to
        # warm-start from, so an inference-only bundle never routes the agent to a tool it cannot use.
        source = _source_of(info)
        next_actions: list[str] = []
        if not inference:
            next_actions.extend(["describe_app", "design_config_strategy"])
        elif source == "remote":
            # A remote app server keeps its code and data on the user's own machine: the MCP does not run
            # it, so route to discovery rather than to tools that would refuse the reference.
            next_actions.append("list_apps")
        elif info.get_task() == "registration":
            # Registered through impact-reg-konfai (see _registration_preset): scored through the transform.
            next_actions.extend(["run_app", "describe_app", "run_registration_evaluate"])
        else:
            next_actions.extend(["run_app", "describe_app", "fetch_app"])
            if finetunable:
                next_actions.append("fine_tune_app")

        description = info.get_description()
        payload: dict[str, Any] = {
            "ref": ref,
            "source": source,
            "name": info.get_name(),
            "display_name": info.get_display_name(),
            # the reference an app cites is in its description: the short one carries it only when that one does not
            "short_description": _plain_text(info.get_short_description(), citations="<cite" not in description),
            "description": _plain_text(description),
            "inputs": _slots(info.get_inputs()),
            "outputs": _slots(info.get_outputs()),
            "capabilities": {
                "inference": inference,
                "evaluation": evaluation,
                "uncertainty": uncertainty,
            },
            "checkpoints": info.get_checkpoints_name(),
            "checkpoints_available": info.get_checkpoints_name_available(),
            "maximum_tta": info.get_maximum_tta(),
            "mc_dropout": info.get_mc_dropout(),
            "finetunable": finetunable,
            "next_actions": next_actions,
        }
        presets = info.get_presets()
        if presets:  # each a named list of --set: run one with ref#name, list_app_parameters shows its values
            payload["presets"] = {name: preset.to_json() for name, preset in presets.items()}
            chosen = info.get_preset()
            payload["preset"] = chosen.name if chosen else None

        task = info.get_task()
        if task:
            payload["task"] = task

        if previews := sorted(info.get_previews()):
            payload["previews"] = previews  # the pictures a gallery shows of the app, which fetches them itself

        terminology = info.get_terminology()
        if terminology:
            payload["terminology"] = {str(label): entry.name for label, entry in terminology.items()}

        try:
            patch_size = info.get_patch_size()
        except Exception:  # best-effort; the LocalAppRepository override may hit the network
            patch_size = None
        if patch_size:
            payload["patch_size"] = list(patch_size)

        evaluations = info.get_evaluations_inputs()
        if evaluations:
            payload["evaluation_configs"] = [
                {
                    "display_name": key.display_name,
                    "evaluation_file": key.evaluation_file,
                    "inputs": _slots(slots),
                }
                for key, slots in evaluations.items()
            ]
        if source == "local":
            root = Path(info.get_name())
            if root.is_dir():
                # the bundle's configs against the installed KonfAI's schema: a key it no longer accepts fails
                # the first job otherwise, and nothing before that says so
                checks: dict[str, list[str]] = {}
                for config_path in sorted(root.glob("*.yml")):
                    try:
                        data = validate_yaml_content(config_path.read_text(encoding="utf-8"), config_path.name)
                        checks[config_path.name] = [f"{m.path}: {m.message}" for m in schema_mistakes(data)]
                    except ValueError as exc:
                        checks[config_path.name] = [str(exc)]
                payload["config_checks"] = checks
                payload["config_checks_note"] = (
                    "KonfAI core's schema: a key or component it does not know fails the job unless an app package "
                    "(konfai_apps transforms, the bundle's own model.py) provides it."
                )
                if any(checks.values()):
                    payload["next_actions"] = list(dict.fromkeys(["fetch_app", *payload.get("next_actions", [])]))
        return payload

    def list_parameters(
        self, ref: str, allow_untrusted_code: bool = False, force_update: bool = False
    ) -> dict[str, Any]:
        """Read an app's tunable model parameters and their type-derived constraints.

        GATED: deriving constraints imports the app's model class (the trust boundary, ``_require_trust``),
        in an isolated spawn subprocess, never in the server process. Returns the same ``{values, constraints}``
        shape the ``--set`` / ``set_parameters`` overrides write into. Local/HuggingFace apps only.
        """
        if self._is_remote(ref):
            raise ValueError("Reading tunable parameters is only supported for local or HuggingFace apps.")
        ref = self._require_local_app(ref, "Reading the parameters of", allow_untrusted_code)
        from . import runner as mcp_runner

        payload = mcp_runner.run_api_in_subprocess(
            "konfai_mcp.runner:app_parameters_api", {"ref": ref, "force_update": force_update}
        )
        return {
            "ref": ref,
            "source": payload.get("source", "local"),
            "values": payload.get("values", {}),
            "constraints": payload.get("constraints", {}),
            "next_actions": ["run_app", "fetch_app"],
        }

    def export_app(
        self,
        ref: str,
        path: str,
        display_name: str | None = None,
        config_overrides: list[str] | None = None,
        force_update: bool = False,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Materialise a resolved app into a local, editable bundle (optionally baking tuned --set values).

        This is the inference-side reproducibility artifact: 'save this HuggingFace/remote-cached app,
        with my tuned parameters, as a local app'. It copies files and rewrites the config; it does not
        import the app's model code, so an override (a preset's too) must name a key the config holds.
        Local/HuggingFace apps only. ``path`` is any host folder: a file of the app already there is only
        replaced with ``overwrite=True``.
        """
        if self._is_remote(ref):
            raise ValueError("Exporting is only supported for local or HuggingFace apps (a remote server cannot).")
        app_repository = _import_app_repository()
        info = _manifest_info(ref, force_update)
        if not isinstance(info, app_repository.LocalAppRepository):
            raise ValueError("Exporting is only supported for local or HuggingFace apps (a remote server cannot).")
        target = Path(path).expanduser().resolve()
        if not overwrite:
            existing = [name for name in info._all_repo_filenames() if (target / name).exists()]
            if existing:
                raise ValueError(
                    f"Exporting into {target} would overwrite {', '.join(existing)}. Choose another folder, "
                    "or pass overwrite=True to replace them."
                )
        info.export_app(target, display_name=display_name, config_overrides=config_overrides, read_model=False)
        return {
            "ref": ref,
            "exported_to": str(target),
            "next_actions": ["describe_app", "run_app", "fetch_app", "app_sources"],
        }

    def import_app(
        self,
        ref: str,
        allow_untrusted_code: bool = False,
        display_name: str | None = None,
        config_overrides: list[str] | None = None,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Copy an app (config, code, checkpoints) into the session root and install its requirements, then
        run it via run_prediction / run_resume / run_evaluation. Local/HuggingFace apps only. Behind the trust
        gate (``_require_trust``) and run in a spawn subprocess."""
        ref = self._require_local_app(ref, "Importing", allow_untrusted_code)
        target = (
            self.workspace_layout.ensure_session_workspace()
        )  # session root (auto-created); in-jail by construction
        from . import runner as mcp_runner

        payload = mcp_runner.run_api_in_subprocess(
            "konfai_mcp.runner:import_app_api",
            {
                "ref": ref,
                "target": str(target),
                "config_overrides": config_overrides,
                "display_name": display_name,
                "force_update": force_update,
            },
        )
        return {
            "ref": ref,
            "imported_to": str(target),
            "files": payload["files"],
            "checkpoints": payload["checkpoints"],
            "configs": payload["configs"],
            "next_actions": ["run_resume", "run_prediction", "run_evaluation", "check_config"],
        }

    #: app resolution helpers (trust gate) ----------------------------------------------

    @classmethod
    def _is_remote(cls, ref: str) -> bool:
        """Whether the reference names an app server rather than a local/HuggingFace bundle."""
        return cls._classify(ref) in ("remote", "remote_server")

    def _require_local_app(self, ref: str, verb: str, allow_untrusted_code: bool) -> str:
        """Accept only a local/HuggingFace app reference, enforce the code-execution trust gate, and return the
        reference to run: a local app as the absolute folder the gate judged, its ``#preset`` kept, since a job
        resolves it from the session directory, not from the server's.

        A remote app server keeps its code and its data on the user's own machine: the MCP does not
        drive it, so a remote reference is refused here instead of being silently treated as local.
        """
        kind = self._classify(ref)
        if kind in ("remote", "remote_server"):
            raise ValueError(
                f"{verb} is only supported for local or HuggingFace apps: {ref!r} is a remote app server, "
                "which the MCP does not drive: run it with konfai-apps directly."
            )
        if kind == "hf_repo":
            raise ValueError(
                f"{ref!r} is a HuggingFace repo, not a single app. Use list_apps / describe_app to pick a "
                "concrete 'repo_id:app_name'."
            )
        if kind not in ("local", "hf_app"):
            raise ValueError(f"Unrecognized app reference: {ref!r}")
        self._require_trust(ref, allow_untrusted_code, verb)
        if kind == "hf_app":
            return ref
        split = _import_app_repository().split_preset
        folder, preset = split(ref)
        folder = str(Path(folder).expanduser().resolve())  # the folder judged, whatever a link points to later
        run = folder + (f"#{preset}" if preset else "")
        if split(run) != (folder, preset):
            raise ValueError(f"{run!r} is a folder of its own, not {folder!r} with its preset {preset!r}: rename one.")
        return run

    def _registration_preset(self, ref: str) -> tuple[str, str] | None:
        """``(repo, preset)`` when ``ref`` is a registration app (``task: registration``), else None.

        A registration app writes its displacement field only: the moved image, the grid a pair is registered
        on, a pair too large for the device and the evaluation through the field are impact-reg-konfai's, so
        such an app runs through it, as its CLI and SlicerImpactReg run it. ``repo`` is what
        ``KONFAI_IMPACTREG_REPO`` takes: the folder holding a local app, else the Hugging Face repository (with
        its revision) of ``repo:app``. Reads the manifest only, as describe_app does.
        """
        if self._is_remote(ref):
            return None
        if _manifest_info(ref, False).get_task() != "registration":
            return None
        base, chosen = _import_app_repository().split_preset(ref)
        suffix = f"#{chosen}" if chosen else ""  # impact-reg-konfai takes the app's preset as APP#PRESET
        path = Path(base).expanduser()
        if path.exists():
            return str(path.resolve().parent), path.resolve().name + suffix
        repo, _, preset = base.rpartition(":")
        return repo, preset + suffix

    def _app_label(self, ref: str) -> str:
        """Short, filesystem-safe name of the app behind a reference, used to label its runs."""
        base, preset = _import_app_repository().split_preset(ref)
        path = Path(base).expanduser()
        name = path.name if path.exists() or ":" not in base else base.split(":")[-1]
        return f"{name}-{preset}" if preset else name

    @staticmethod
    def _normalize_input_groups(groups: list[list[str]], label: str = "inputs") -> list[list[str]]:
        """Validate path groups and resolve every entry to an absolute path.

        Resolving to absolute matters because the parent validates against the server CWD while the
        child job runs chdir'd into the session workspace.
        """
        if not groups:
            raise ValueError(f"{label} cannot be empty: provide at least one group (a list of file/dir paths).")
        normalized: list[list[str]] = []
        for group in groups:
            if not group:
                raise ValueError(f"Each {label} group must contain at least one path.")
            resolved = [str(Path(path).expanduser().resolve()) for path in group]
            for path in resolved:
                if not Path(path).exists():
                    raise ValueError(f"{label} path not found: {path}")
            normalized.append(resolved)
        return normalized

    @staticmethod
    def _check_case_pairing(labeled_groups: list[tuple[str, list[list[str]]]]) -> None:
        """Reject paired input/gt/mask groups whose case counts disagree -> silent mis-pairing.

        Staging lays every group down positionally (Volume_i/Reference_i/Mask_i for case ``P{idx}``), so
        all groups must expand to the same number of cases. A directory expands to an unknown case count
        downstream, so only groups whose entries are all files are counted here; a mismatch among those
        is an unambiguous authoring error worth failing early and naming.
        """
        counted: list[tuple[str, int]] = []
        for label, groups in labeled_groups:
            for index, group in enumerate(groups):
                if group and all(Path(path).is_file() for path in group):
                    counted.append((f"{label}[{index}]", len(group)))
        if len({count for _, count in counted}) > 1:
            detail = ", ".join(f"{name}={count}" for name, count in counted)
            raise ValueError(
                f"Paired groups have mismatched case counts ({detail}). Each input/gt/mask group is "
                "paired by position, so they must list the same number of cases."
            )

    def _default_output(self, subdir: str, label: str) -> str:
        # Unique suffix so re-running the same app does not silently overwrite a previous run.
        return str(self.workspace_layout.workspace_dir() / subdir / f"{label}-{uuid.uuid4().hex[:8]}")

    def _output_in_session(self, output: str) -> str:
        """An app job writes inside the session workspace, like every other tool: the jail refuses the rest.
        The job creates that workspace at launch anyway, so it exists before the output is resolved in it."""
        self.workspace_layout.ensure_session_workspace()
        return str(self.workspace_layout.resolve_workspace_relative_path(output))

    @staticmethod
    def _param_label_suffix(config_overrides: list[str] | None) -> str:
        """A short signature of the applied ``--set`` overrides, appended to a tuned trial's output label so
        its leaderboard ``metrics_path`` says which parameters produced its score (``sanitize_name`` turns
        the ``=`` into ``_``). Bounded so a many-override trial cannot blow up the directory name."""
        if not config_overrides:
            return ""
        return "__" + "_".join(config_overrides)[:40]

    def _source_key(self, ref: str) -> str:
        """What ``ref`` names, whatever preset or revision it asks for: a folder, a repository or one of its apps."""
        name = _import_app_repository().split_preset(ref)[0]
        if self._classify(name) == "local":
            return str(Path(name).expanduser().resolve())
        repository, colon, app = name.partition(":")
        return repository.partition("@")[0] + colon + app

    def _trusted(self, ref: str) -> bool:
        """Whether ``ref`` is an app of a catalogue source: its user accepted its code when the source was added.

        A HuggingFace app is one when the catalogue names it or its repository, a local app when the catalogue
        names its folder. Nothing is matched by prefix or by where a folder sits: an app exported into the
        session by ``fetch_app(path=...)`` is in no catalogue.
        """
        kind = self._classify(ref)
        kinds = {"local": ("local",), "hf_app": ("hf_app", "hf_repo")}.get(kind)
        if kinds is None:
            return False
        sources = {self._source_key(source) for source in self.resolve_catalog()[0] if self._classify(source) in kinds}
        key = self._source_key(ref)
        return key in sources or (kind == "hf_app" and key.partition(":")[0] in sources)

    def _require_trust(self, ref: str, allow_untrusted_code: bool, verb: str) -> None:
        """Enforce the code-execution gate for a local/HuggingFace app: one of a catalogue source passes."""
        if allow_untrusted_code or self._trusted(ref):
            return
        raise ValueError(
            f"{verb} {ref!r} imports its Python code and pip-installs its requirements, and no source of the "
            "catalogue holds it. Add its source once, when the user accepts that "
            "(app_sources(action='add', ref=..., allow_untrusted_code=True)), or pass allow_untrusted_code=True "
            "for this call alone. The env KONFAI_APPS_INSTALL_REQUIREMENTS=0 skips the requirement installs."
        )

    #: run planning (the job specs the app tools launch) ---------------------------------------

    def prepare_infer(
        self,
        ref: str,
        inputs: list[list[str]],
        output: str | None = None,
        gpu: list[int] | None = None,
        cpu: int | None = None,
        tta: int = 0,
        ensemble: int = 0,
        ensemble_models: list[str] | None = None,
        patch_size: list[int] | None = None,
        max_voxels: int | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        uncertainty: bool = False,
        allow_untrusted_code: bool = False,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Validate an inference request and build the job spec for ``runner.run_app_api``.

        This is where the trust gate lives: resolving an app imports its Python code and pip-installs
        its requirements, behind the trust gate (``_require_trust``). Raising here (in the tool body,
        before launch) keeps the confirmation synchronous.
        """
        normalized = self._normalize_input_groups(inputs)
        self._check_case_pairing([("inputs", normalized)])
        ref = self._require_local_app(ref, "Running", allow_untrusted_code)

        # Make the device choice explicit: selecting CPU must not leave the app on its default
        # (all visible GPUs). An empty gpu list forces CPU downstream.
        if cpu is not None and gpu is None:
            gpu = []

        label = self.workspace_layout.sanitize_name(
            f"app_{self._app_label(ref)}{self._param_label_suffix(config_overrides)}"
        )
        resolved_output = self._output_in_session(output) if output else self._default_output("AppOutputs", label)

        registration = self._registration_preset(ref)
        if registration is not None:
            if ensemble or ensemble_models or batch_size or uncertainty or patch_size:
                raise ValueError(
                    f"{ref!r} is a registration app: it has no checkpoints to ensemble, no batch and no stack to keep,"
                    " and sizes its passes from max_voxels, so ensemble, ensemble_models, batch_size, uncertainty and"
                    " patch_size do not apply."
                )
            if not 2 <= len(normalized) <= 4:
                raise ValueError(
                    f"{ref!r} is a registration app: pass 2 to 4 input groups, in this order: the fixed images, the"
                    " moving images, then optionally the fixed masks and the moving masks."
                )
            fixed, moving, *masks = normalized
            return {
                "kind": "infer",
                "run_name": label,
                "target": "konfai_mcp.runner:run_registration_api",
                "command": ["konfai_mcp.runner:run_registration_api", ref, "->", resolved_output],
                "kwargs": {
                    "repo": registration[0],
                    "preset": registration[1],
                    "fixed": fixed,
                    "moving": moving,
                    "fixed_masks": masks[0] if masks else [],
                    "moving_masks": masks[1] if len(masks) > 1 else [],
                    "output": resolved_output,
                    "gpu": gpu,
                    "cpu": cpu,
                    "tta": tta,
                    "max_voxels": max_voxels,
                    "config_overrides": config_overrides,
                    "force_update": force_update,
                },
                "output": resolved_output,
            }

        kwargs: dict[str, Any] = {
            "ref": ref,
            "inputs": normalized,
            "output": resolved_output,
            "gpu": gpu,
            "cpu": cpu,
            "tta": tta,
            "ensemble": ensemble,
            "ensemble_models": ensemble_models or [],
            "patch_size": patch_size,
            "max_voxels": max_voxels,
            "batch_size": batch_size,
            "config_overrides": config_overrides,
            "uncertainty": uncertainty,
            "force_update": force_update,
        }
        return {
            "kind": "infer",
            "run_name": label,
            "target": "konfai_mcp.runner:run_app_api",
            "command": ["konfai_mcp.runner:run_app_api", ref, "->", resolved_output],
            "kwargs": kwargs,
            "output": resolved_output,
        }

    def _prepare_action(
        self,
        *,
        action: str,
        kind: str,
        label_prefix: str,
        output_subdir: str,
        ref: str,
        inputs: list[list[str]],
        output: str | None,
        allow_untrusted_code: bool,
        force_update: bool,
        gt: list[list[str]] | None = None,
        mask: list[list[str]] | None = None,
        needs_gt: bool = False,
        gpu: list[int] | None = None,
        cpu: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Shared spec builder for app actions run through ``runner.run_app_action_api``."""
        normalized_inputs = self._normalize_input_groups(inputs)
        ref = self._require_local_app(ref, "Running", allow_untrusted_code)
        if self._registration_preset(ref) is not None:
            raise ValueError(
                f"{ref!r} is a registration app: its own {action} configs read the images as they are, never through"
                " the transform, so they would score the pair before registration. Register with run_app (action"
                " 'infer'), then score the result with run_registration_evaluate, which applies the transform."
            )

        normalized_gt = self._normalize_input_groups(gt, "gt") if gt is not None else None
        if needs_gt and not normalized_gt:
            raise ValueError(f"{action} requires ground-truth volumes: pass gt as a list of groups.")
        normalized_mask = self._normalize_input_groups(mask, "mask") if mask is not None else None

        pairing: list[tuple[str, list[list[str]]]] = [("inputs", normalized_inputs)]
        if normalized_gt is not None:
            pairing.append(("gt", normalized_gt))
        if normalized_mask is not None:
            pairing.append(("mask", normalized_mask))
        self._check_case_pairing(pairing)

        if cpu is not None and gpu is None:
            gpu = []
        merged_extra: dict[str, Any] = dict(extra or {})
        if gpu is not None:
            merged_extra["gpu"] = gpu
        if cpu is not None:
            merged_extra["cpu"] = cpu

        label = self.workspace_layout.sanitize_name(
            f"{label_prefix}_{self._app_label(ref)}{self._param_label_suffix(merged_extra.get('config_overrides'))}"
        )
        resolved_output = self._output_in_session(output) if output else self._default_output(output_subdir, label)
        kwargs: dict[str, Any] = {
            "ref": ref,
            "action": action,
            "output": resolved_output,
            "inputs": normalized_inputs,
            "gt": normalized_gt,
            "mask": normalized_mask,
            "extra": merged_extra,
            "force_update": force_update,
        }
        return {
            "kind": kind,
            "run_name": label,
            "target": "konfai_mcp.runner:run_app_action_api",
            "command": ["konfai_mcp.runner:run_app_action_api", action, ref, "->", resolved_output],
            "kwargs": kwargs,
            "output": resolved_output,
        }

    def prepare_evaluate(
        self,
        ref: str,
        inputs: list[list[str]],
        gt: list[list[str]],
        output: str | None = None,
        mask: list[list[str]] | None = None,
        evaluation_file: str = "Evaluation.yml",
        gpu: list[int] | None = None,
        cpu: int | None = None,
        allow_untrusted_code: bool = False,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Build the job spec for an app's declared Evaluation.yml (predictions vs ground truth -> metrics)."""
        return self._prepare_action(
            action="evaluate",
            kind="evaluate",
            label_prefix="eval",
            output_subdir="AppEvaluations",
            ref=ref,
            inputs=inputs,
            output=output,
            allow_untrusted_code=allow_untrusted_code,
            force_update=force_update,
            gt=gt,
            mask=mask,
            needs_gt=True,
            gpu=gpu,
            cpu=cpu,
            extra={"evaluation_file": evaluation_file},
        )

    def prepare_registration_evaluate(
        self,
        transforms: list[str] | None = None,
        fixed_images: list[str] | None = None,
        moving_images: list[str] | None = None,
        fixed_seg: list[str] | None = None,
        moving_seg: list[str] | None = None,
        fixed_landmarks: list[str] | None = None,
        moving_landmarks: list[str] | None = None,
        mask: list[str] | None = None,
        output: str | None = None,
        gpu: list[int] | None = None,
        cpu: int | None = None,
    ) -> dict[str, Any]:
        """Build the job spec that scores a registration through ``impact-reg-konfai eval``.

        The moving side is the ORIGINAL moving data: the transform warps it onto the fixed grid itself. No
        transform scores the pair as it is, the misalignment a registration starts from.
        """
        pairs = {
            "images": (fixed_images, moving_images),
            "segmentations": (fixed_seg, moving_seg),
            "landmarks": (fixed_landmarks, moving_landmarks),
        }
        for name, (fixed, moving) in pairs.items():
            if bool(fixed) != bool(moving):
                raise ValueError(f"Pass the fixed and the moving {name} together, one per case each.")
        if not any(fixed for fixed, _ in pairs.values()):
            raise ValueError("Pass at least one fixed/moving pair to score: images (MAE), segmentations or landmarks.")
        groups = {
            "transforms": transforms,
            "fixed_images": fixed_images,
            "moving_images": moving_images,
            "fixed_seg": fixed_seg,
            "moving_seg": moving_seg,
            "fixed_landmarks": fixed_landmarks,
            "moving_landmarks": moving_landmarks,
            "mask": mask,
        }
        kwargs: dict[str, Any] = {
            name: self._normalize_input_groups([paths], name)[0] if paths else [] for name, paths in groups.items()
        }
        if gpu is None and (cpu is not None or not (fixed_images or moving_images)):
            gpu = []  # Dice on label maps and TRE on landmarks need no GPU: do not reserve one
        label = self.workspace_layout.sanitize_name("eval_registration")
        resolved_output = self._output_in_session(output) if output else self._default_output("AppEvaluations", label)
        kwargs.update({"output": resolved_output, "gpu": gpu, "cpu": cpu})
        return {
            "kind": "evaluate",
            "run_name": label,
            "target": "konfai_mcp.runner:run_registration_evaluate_api",
            "command": ["konfai_mcp.runner:run_registration_evaluate_api", "->", resolved_output],
            "kwargs": kwargs,
            "output": resolved_output,
        }

    def prepare_uncertainty(
        self,
        ref: str,
        inputs: list[list[str]],
        output: str | None = None,
        uncertainty_file: str = "Uncertainty.yml",
        gpu: list[int] | None = None,
        cpu: int | None = None,
        allow_untrusted_code: bool = False,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Build the job spec for standalone uncertainty estimation from multi-channel inference stacks."""
        return self._prepare_action(
            action="uncertainty",
            kind="uncertainty",
            label_prefix="uncertainty",
            output_subdir="AppUncertainties",
            ref=ref,
            inputs=inputs,
            output=output,
            allow_untrusted_code=allow_untrusted_code,
            force_update=force_update,
            gpu=gpu,
            cpu=cpu,
            extra={"uncertainty_file": uncertainty_file},
        )

    def prepare_pipeline(
        self,
        ref: str,
        inputs: list[list[str]],
        gt: list[list[str]] | None = None,
        output: str | None = None,
        mask: list[list[str]] | None = None,
        tta: int = 0,
        ensemble: int = 0,
        ensemble_models: list[str] | None = None,
        patch_size: list[int] | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        uncertainty: bool = True,
        gpu: list[int] | None = None,
        cpu: int | None = None,
        allow_untrusted_code: bool = False,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Build the job spec for a one-shot infer -> evaluate (if gt) -> uncertainty pipeline."""
        extra: dict[str, Any] = {
            "tta": tta,
            "ensemble": ensemble,
            "ensemble_models": ensemble_models or [],
            "patch_size": patch_size,
            "batch_size": batch_size,
            "uncertainty": uncertainty,
        }
        if config_overrides:
            extra["config_overrides"] = config_overrides
        return self._prepare_action(
            action="pipeline",
            kind="pipeline",
            label_prefix="pipeline",
            output_subdir="AppPipelines",
            ref=ref,
            inputs=inputs,
            output=output,
            allow_untrusted_code=allow_untrusted_code,
            force_update=force_update,
            gt=gt,
            mask=mask,
            needs_gt=False,
            gpu=gpu,
            cpu=cpu,
            extra=extra,
        )

    def prepare_finetune(
        self,
        ref: str,
        dataset: str,
        output: str | None = None,
        name: str = "Finetune",
        epochs: int = 10,
        it_validation: int = 1000,
        models: list[str] | None = None,
        lr: float | None = None,
        batch_size: int | None = None,
        config_overrides: list[str] | None = None,
        gpu: list[int] | None = None,
        cpu: int | None = None,
        config_file: str = "Config.yml",
        allow_untrusted_code: bool = False,
        force_update: bool = False,
    ) -> dict[str, Any]:
        """Validate a fine-tune request and build the job spec for ``runner.run_finetune_api``.

        Fine-tuning starts training from an existing app's checkpoint(s) on the user's dataset and
        produces a resolvable app bundle in ``output``. Same trust gate as inference: resolving the app
        imports its code and pip-installs its requirements.
        """
        dataset_path = Path(dataset).expanduser().resolve()
        if not dataset_path.is_dir():
            raise ValueError(f"dataset must be an existing directory: {dataset}")
        if epochs <= 0:
            raise ValueError("epochs must be a positive integer.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        ref = self._require_local_app(ref, "Fine-tuning", allow_untrusted_code)

        if cpu is not None and gpu is None:
            gpu = []

        # First-class knobs join the label the same way --set overrides do, so two fine-tunes differing
        # only by batch size still read apart on the leaderboard.
        labelled_params = ([f"batch_size={batch_size}"] if batch_size is not None else []) + (config_overrides or [])
        label = self.workspace_layout.sanitize_name(
            f"finetune_{self._app_label(ref)}{self._param_label_suffix(labelled_params)}"
        )
        resolved_output = self._output_in_session(output) if output else self._default_output("AppBundles", label)

        kwargs: dict[str, Any] = {
            "ref": ref,
            "dataset": str(dataset_path),
            "output": resolved_output,
            "name": name,
            "epochs": epochs,
            "it_validation": it_validation,
            "models": models or [],
            "lr": lr,
            "batch_size": batch_size,
            "config_overrides": config_overrides,
            "gpu": gpu,
            "cpu": cpu,
            "config_file": config_file,
            "force_update": force_update,
            "catalog": str(self._workspace_catalog_path()),
        }
        return {
            "kind": "finetune",
            "run_name": label,
            "target": "konfai_mcp.runner:run_finetune_api",
            "command": ["konfai_mcp.runner:run_finetune_api", ref, "->", resolved_output],
            "kwargs": kwargs,
            "output": resolved_output,
        }

    #: packaging ------------------------------------------------------------------------------

    def package_from_session(
        self,
        name: str,
        display_name: str,
        description: str,
        short_description: str | None = None,
        tta: int = 0,
        mc_dropout: int = 0,
        checkpoints: list[str] | None = None,
        configs: list[str] | None = None,
        model_py: str | None = None,
        requirements: str | None = None,
        output: str | None = None,
        onnx: bool = False,
        onnx_patch_size: list[int] | None = None,
        onnx_in_channels: int | None = None,
        support_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Package a session's trained model into a resolvable app bundle via ``assemble_bundle``.

        Gathers checkpoints and a config from the current session workspace (or explicit paths),
        synthesizes an ``app.json`` from the given metadata, and writes a bundle (app.json + config +
        checkpoint + optional Model.py/requirements) that ``describe_app`` / ``run_app`` can then
        consume. This closes the train-from-scratch branch onto the same bundle endpoint as fine-tuning.
        """
        from konfai_apps import bundle

        resolved_checkpoints = self._resolve_package_checkpoints(checkpoints)
        resolved_configs = self._resolve_package_configs(configs)
        if model_py is not None and not Path(model_py).expanduser().exists():
            raise ValueError(f"model_py not found: {model_py}")
        if requirements is not None and not Path(requirements).expanduser().exists():
            raise ValueError(f"requirements not found: {requirements}")

        bundle_name = self.workspace_layout.sanitize_name(name)
        out_dir = Path(output).expanduser() if output else (self.workspace_layout.workspace_dir() / "AppBundles")
        session_dir = self.workspace_layout.workspace_dir().resolve()
        for source in (support_files or {}).values():
            self.workspace_layout.resolve_workspace_relative_path(source)
        planned_support = self._referenced_support_file_sources(
            resolved_configs, out_dir / bundle_name, protected={"Model.py"} if model_py else None
        )
        for destination, declared in bundle.resolve_support_files(support_files, session_dir).items():
            if destination in planned_support and planned_support[destination] != declared:
                raise ValueError(f"Declared support file conflicts with a config reference: {destination!r}.")
            planned_support[destination] = declared
        metadata = {
            "display_name": display_name,
            "description": description,
            "short_description": short_description or display_name,
            "tta": tta,
            "mc_dropout": mc_dropout,
        }
        # Derive inputs/outputs from the config so the bundle is actually runnable: describe_app reports
        # capabilities.inference from len(get_inputs()) > 0, so without these the packaged app reads as
        # non-runnable and routes the agent back to design_config_strategy instead of run_app.
        inputs, outputs = self._derive_app_io(resolved_configs)
        if inputs:
            metadata["inputs"] = inputs
        if outputs:
            metadata["outputs"] = outputs

        handle, tmp_app_json = tempfile.mkstemp(suffix="_app.json")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(metadata, file)
            bundle_path = bundle.assemble_bundle(
                bundle_name,
                out_dir,
                tmp_app_json,
                resolved_configs,
                resolved_checkpoints,
                model_py=str(Path(model_py).expanduser()) if model_py else None,
                requirements=str(Path(requirements).expanduser()) if requirements else None,
                support_files={
                    name: source.relative_to(session_dir).as_posix() for name, source in planned_support.items()
                },
                support_root=session_dir,
            )
        finally:
            Path(tmp_app_json).unlink(missing_ok=True)

        self._normalize_bundled_prediction_configs(bundle_path, resolved_configs)

        result: dict[str, Any] = {
            "bundle_path": str(bundle_path),
            # As the bundle names them: a run's .pt is published as .safetensors.
            "checkpoints": json.loads((bundle_path / "app.json").read_text(encoding="utf-8"))["models"],
            "configs": [Path(path).name for path in resolved_configs],
            "support_files": sorted(planned_support),
            "inputs": sorted(inputs) if inputs else [],
            "outputs": sorted(outputs) if outputs else [],
            "next_actions": ["describe_app", "run_app", "fetch_app"],
        }
        if any(Path(path).name == "Config.yml" for path in resolved_configs):
            result["warnings"] = [
                "Config.yml is copied from the session as-is: make sure it describes the SAME architecture "
                "as the packaged checkpoints (fine_tune_app will train with it)."
            ]
        if onnx:
            # The ONNX export instantiates and traces the packaged model: it imports the bundle's
            # Model.py, runs a forward pass, and may init CUDA. That must never run in the long-lived
            # server process, so route it through the spawn subprocess like every other code-executing
            # step. Every packaged checkpoint is exported, from the weights the bundle ships (a run's .pt
            # published as .safetensors): konfai runs them as an ensemble, and so does the program the export
            # writes.
            from . import runner as mcp_runner

            onnx_path = mcp_runner.run_api_in_subprocess(
                "konfai_apps.bundle:export_portable_into_bundle",
                {
                    "bundle": str(bundle_path),
                    "patch_size": onnx_patch_size,
                    "in_channels": onnx_in_channels,
                    "checkpoints": list(result["checkpoints"]),
                },
            )
            result["onnx"] = str(onnx_path)
        # The session's own model: it joins the catalogue, so list_apps finds it and run_app asks nothing.
        self.add_source(self._workspace_catalog_path(), str(bundle_path.resolve()))
        return result

    def _resolve_package_checkpoints(self, checkpoints: list[str] | None) -> list[str]:
        if checkpoints is None:
            checkpoints_dir = self.workspace_layout.checkpoints_dir()
            run_dirs = (
                sorted((d for d in checkpoints_dir.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)
                if checkpoints_dir.exists()
                else []
            )
            if run_dirs:
                # Default to the NEWEST run only: a session often holds several runs, and sweeping
                # them all silently ships foreign experiments' checkpoints in one bundle.
                checkpoints = sorted(
                    str(path) for path in run_dirs[-1].rglob("*.pt") if path.name != "resume_latest.pt"
                )
            else:
                checkpoints = (
                    sorted(str(path) for path in checkpoints_dir.rglob("*.pt") if path.name != "resume_latest.pt")
                    if checkpoints_dir.exists()
                    else []
                )
        resolved = [str(Path(path).expanduser()) for path in checkpoints]
        if not resolved:
            raise ValueError(
                "No checkpoints to package: none found under the session Checkpoints/ and none provided. "
                "Pass checkpoints=[...]."
            )
        for path in resolved:
            if not Path(path).exists():
                raise ValueError(f"Checkpoint not found: {path}")
        return resolved

    def _resolve_package_configs(self, configs: list[str] | None) -> list[str]:
        if configs is None:
            # Bundle BOTH the prediction config (to run) and the train config (so fine_tune_app can warm-start
            # from the bundle) when present: a Prediction.yml-only bundle cannot be fine-tuned.
            prediction = self.workspace_layout.config_path("prediction")
            train = self.workspace_layout.config_path("train")
            configs = [str(path) for path in (prediction, train) if path.exists()]
        resolved = [
            str(p if (p := Path(path).expanduser()).is_absolute() else self.workspace_layout.workspace_dir() / p)
            for path in configs
        ]
        if not resolved:
            raise ValueError(
                "No config to package: no Prediction.yml/Config.yml in the session and none provided. "
                "Pass configs=[...] (an app needs at least a Prediction.yml to run inference)."
            )
        for path in resolved:
            if not Path(path).exists():
                raise ValueError(f"Config not found: {path}")
        return resolved

    @staticmethod
    def _load_config_root(config_path: str) -> tuple[str, dict[str, Any]] | None:
        """Load a workflow config and return its (root_key, root_body); None if unreadable/unrecognized."""
        try:
            data = load_yaml(Path(config_path).read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        for root in ("Predictor", "Trainer", "Evaluator"):
            if isinstance(data.get(root), dict):
                return root, data[root]
        return None

    @staticmethod
    def _volume_type_for(group: str) -> str:
        return "SEGMENTATION" if re.search(r"seg|label|mask|lesion", group, re.IGNORECASE) else "VOLUME"

    def _derive_app_io(self, config_paths: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Derive app.json inputs/outputs from a config: inputs = is_input groups, outputs = produced groups."""
        inputs: dict[str, Any] = {}
        outputs: dict[str, Any] = {}
        # Prefer the prediction config (it declares outputs_dataset); fall back to the train config for inputs.
        roots = [self._load_config_root(path) for path in config_paths]
        prediction = next((body for kind, body in filter(None, roots) if kind == "Predictor"), None)
        any_body = next((body for item in roots if item for body in [item[1]]), None)
        body = prediction if prediction is not None else any_body
        if not isinstance(body, dict):
            return inputs, outputs
        dataset = body.get("Dataset")
        groups_src = dataset.get("groups_src") if isinstance(dataset, dict) else None
        for group, spec in (groups_src or {}).items() if isinstance(groups_src, dict) else []:
            slot = {"display_name": group, "volume_type": self._volume_type_for(group), "required": True}
            if prediction is not None:
                # Every source group a prediction reads is a file the app must be given: a companion
                # mask a Clip or Standardize reads (is_input: false) as much as the network's input.
                # Only a Prediction.yml makes the bundle runnable: app.json inputs drive
                # has_capabilities.inference, so a train-only bundle must not advertise them.
                inputs[group] = slot
            elif not self._spec_is_input(spec):
                # A non-input group in a train/eval config is the produced target (what a from-scratch model makes).
                outputs.setdefault(group, slot)
        outputs_dataset = body.get("outputs_dataset")
        for spec in outputs_dataset.values() if isinstance(outputs_dataset, dict) else []:
            output_dataset = spec.get("OutputDataset") if isinstance(spec, dict) else None
            out_group = output_dataset.get("group") if isinstance(output_dataset, dict) else None
            if isinstance(out_group, str):
                outputs[out_group] = {
                    "display_name": out_group,
                    "volume_type": self._volume_type_for(out_group),
                    "required": True,
                }
        return inputs, outputs

    @staticmethod
    def _spec_is_input(spec: Any) -> bool:
        """True if any groups_dest entry marks this source group as a model input (KonfAI default: True)."""
        dests = spec.get("groups_dest") if isinstance(spec, dict) else None
        if not isinstance(dests, dict):
            return False
        return any(d.get("is_input", True) if isinstance(d, dict) else True for d in dests.values())

    def _normalize_bundled_prediction_configs(self, bundle_path: Path, config_paths: list[str]) -> None:
        """Rewrite the bundle's prediction config(s) onto the published-app dataset contract.

        konfai_apps stages inference inputs at ``./Dataset/P{idx}/Volume_{i}.<ext>`` in a temp workspace,
        so a runnable bundle must read group ``Volume_i`` from ``./Dataset``. A session Prediction.yml
        instead points at the session's absolute dataset path with the session's group names: packaged
        as-is it silently predicts on the TRAINING data. Only the bundle copy is rewritten (idempotent on
        already-conformant configs), never the session file.
        """
        from konfai.utils.utils import split_path_spec

        from .server_support import yaml_dump_content

        for config_path in config_paths:
            bundled = bundle_path / Path(config_path).name
            if not bundled.exists():
                continue
            data = load_yaml(bundled.read_text(encoding="utf-8"))
            predictor = data.get("Predictor") if isinstance(data, dict) else None
            dataset = predictor.get("Dataset") if isinstance(predictor, dict) else None
            if not isinstance(dataset, dict):
                continue
            renames: dict[str, str] = {}
            groups_src = dataset.get("groups_src")
            if isinstance(groups_src, dict):
                # Every source group is staged as Volume_i, in the order app.json lists the inputs
                # (_derive_app_io walks the same mapping): a companion mask included, and the stage
                # parameters that name it follow, or a Clip would read a group the bundle no longer has.
                renames = {group: f"Volume_{index}" for index, group in enumerate(groups_src)}
                dataset["groups_src"] = {renames[group]: spec for group, spec in groups_src.items()}
                for spec in dataset["groups_src"].values():
                    self._rename_group_references(spec, renames)
            filenames = dataset.get("dataset_filenames")
            if isinstance(filenames, list) and filenames:
                # Keep each entry's accessor/format token (staging symlinks inputs with their original
                # suffix), replace only the path part with the staged ./Dataset/ root. split_path_spec
                # parses from the right, so a Windows drive letter is not mistaken for the token.
                rewritten: list[str] = []
                for entry in filenames:
                    _path, flag, file_format = split_path_spec(str(entry), allowed_flags={"a", "i"})
                    suffix = ":".join(part for part in (flag, file_format) if part)
                    rewritten.append("./Dataset/" + (f":{suffix}" if suffix else ""))
                dataset["dataset_filenames"] = list(dict.fromkeys(rewritten))
            outputs_dataset = predictor.get("outputs_dataset") if isinstance(predictor, dict) else None
            for spec in outputs_dataset.values() if isinstance(outputs_dataset, dict) else []:
                output = spec.get("OutputDataset") if isinstance(spec, dict) else None
                if isinstance(output, dict):
                    for chain in ("before_reduction_transforms", "after_reduction_transforms", "final_transforms"):
                        self._rename_group_references(output.get(chain), renames)
                same_as = output.get("same_as_group") if isinstance(output, dict) else None
                if isinstance(same_as, str) and isinstance(output, dict):
                    src, sep, dest = same_as.partition(":")
                    if src in renames:
                        output["same_as_group"] = renames[src] + sep + dest
            bundled.write_text(yaml_dump_content(data), encoding="utf-8")

    #: Stage parameters that name a companion source group: what a rename of the groups must follow.
    _GROUP_REFERENCE_KEYS = ("mask", "path", "reference_group", "field_group")

    @classmethod
    def _rename_group_references(cls, node: Any, renames: dict[str, str]) -> None:
        """Rewrite, in place, every known stage parameter under ``node`` whose value is a renamed group."""
        if isinstance(node, dict):
            for key, value in node.items():
                if key in cls._GROUP_REFERENCE_KEYS and isinstance(value, str) and value in renames:
                    node[key] = renames[value]
                else:
                    cls._rename_group_references(value, renames)
        elif isinstance(node, list):
            for value in node:
                cls._rename_group_references(value, renames)

    def _referenced_support_file_sources(
        self, config_paths: list[str], bundle_path: Path, protected: set[str] | None = None
    ) -> dict[str, Path]:
        """Plan direct config references before the assembler validates and stages the whole bundle.

        No import dependency discovery: helpers/assets are explicit ``support_files`` declarations.
        ``protected`` names (an explicitly passed model_py already placed as Model.py) are skipped.
        """
        session_dir = self.workspace_layout.workspace_dir().resolve()
        wanted: dict[str, Path] = {}
        for config_path in config_paths:
            source_config = Path(config_path).resolve()
            try:
                text = source_config.read_text(encoding="utf-8")
            except OSError:
                continue
            for relative in self._referenced_support_files(text, session_dir):
                if relative in (protected or set()):
                    continue
                # ModelLoader anchors a model YAML next to the config that names it. Python imports
                # still use the workspace root, as the workflow does, regardless of config location.
                base = source_config.parent if Path(relative).suffix.lower() in {".yml", ".yaml"} else session_dir
                src = (base / relative).resolve()
                if not src.is_relative_to(session_dir) or not src.is_file():
                    continue
                if not (bundle_path / relative).resolve().is_relative_to(bundle_path.resolve()):
                    raise ValueError(
                        f"Support path {relative!r} would escape the bundle. "
                        "Place the model below its config directory and reference it with a relative path."
                    )
                if relative in wanted and wanted[relative] != src:
                    raise ValueError(
                        f"Different configs reference different support files named {relative!r}; rename them."
                    )
                wanted[relative] = src
        return dict(sorted(wanted.items()))

    @staticmethod
    def _referenced_support_files(text: str, session_dir: Path) -> set[str]:
        """The session-relative files a config names: a YAML model (``classpath: UNet.yml``, quoted
        or not: read from the parsed tree, keys included, where a regex over the text missed the
        quoted spelling) and the ``File.py`` of a local ``File:Class`` reference. The catalog
        spelling ``default|Name.yml`` is not a file of the session."""
        scalars: list[str] = []

        def walk(node: Any) -> None:
            if isinstance(node, dict):
                for key, value in node.items():
                    walk(key)
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
            elif isinstance(node, str):
                scalars.append(node)

        try:
            walk(load_yaml(text))
        except Exception:  # a config YAML cannot parse: its tokens, as the text holds them
            scalars = re.findall(r"[\w./:-]+", text)
        wanted: set[str] = set()
        for scalar in scalars:
            value = scalar.strip()
            if re.fullmatch(r"[\w./-]+\.ya?ml", value):
                wanted.add(value)
            reference = re.fullmatch(r"([A-Za-z]\w*):[A-Za-z]\w*", value)
            if reference and (session_dir / f"{reference.group(1)}.py").exists():
                wanted.add(f"{reference.group(1)}.py")
        return wanted

    @classmethod
    def _rewrite_catalog(cls, catalog: Path, change: Callable[[list[str]], list[str]]) -> tuple[list[str], list[str]]:
        """Apply ``change`` to the catalogue file ``catalog``, from its read to its replace under one lock across
        processes, so that a fine-tune job's addition and a removal never undo each other: the references before
        and after."""
        catalog.parent.mkdir(parents=True, exist_ok=True)
        with _exclusive(catalog.with_name(f"{catalog.name}.lock")):
            before = cls._read_catalog_file(catalog)
            after = change(before)
            if after != before:
                scratch = catalog.with_name(f"{catalog.name}.{os.getpid()}.tmp")  # a reader never sees half a file
                scratch.write_text(json.dumps({"apps": after}, indent=2) + "\n", encoding="utf-8")
                os.replace(scratch, catalog)
        return before, after

    @classmethod
    def add_source(cls, catalog: Path, ref: str) -> tuple[bool, list[str]]:
        """Append ``ref`` to the catalogue file ``catalog``: whether it was new, and the references the file holds."""
        before, after = cls._rewrite_catalog(catalog, lambda refs: refs if ref in refs else [*refs, ref])
        return ref not in before, after

    def register_app_source(self, ref: str, allow_untrusted_code: bool = False) -> dict[str, Any]:
        """Append an app reference (app id, bare HF ``repo_id``, app folder) to the workspace catalogue file.

        The apps of a catalogue source run with no further question (``_trusted``), so this is where their code
        is accepted: a new local or HuggingFace source needs ``allow_untrusted_code=True``. A remote server
        keeps its code on its own machine and needs none.
        """
        ref = str(ref).strip()
        if not ref:
            raise ValueError("App reference cannot be empty.")
        path = self._workspace_catalog_path()

        def append(refs: list[str]) -> list[str]:
            if ref in refs:
                return refs
            if not (allow_untrusted_code or self._is_remote(ref)):
                raise ValueError(
                    f"Adding {ref!r} as a source lets its apps import their Python code and pip-install their "
                    "requirements on this machine, with no question at each run. That is the user's decision: pass "
                    "allow_untrusted_code=True once they accept it."
                )
            return [*refs, ref]

        before, existing = self._rewrite_catalog(path, append)
        return {
            "ref": ref,
            "added": ref not in before,
            "catalog_path": str(path),
            "apps": existing,
            "next_actions": ["list_apps", "describe_app"],
        }

    def unregister_app_source(self, ref: str) -> dict[str, Any]:
        """Remove an app reference from the workspace catalogue file."""
        ref = str(ref).strip()
        path = self._workspace_catalog_path()
        existing, updated = self._rewrite_catalog(path, lambda refs: [item for item in refs if item != ref])
        return {
            "ref": ref,
            "removed": len(updated) != len(existing),
            "catalog_path": str(path),
            "apps": updated,
            "next_actions": ["list_apps"],
        }
