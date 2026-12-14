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

"""Repository and metadata adapters for KonfAI Apps."""

from __future__ import annotations

import copy
import difflib
import functools
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
import types
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, is_dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Union, get_args, get_origin

import numpy as np
import requests
from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download
from huggingface_hub.hf_api import RepoFolder
from huggingface_hub.repocard import metadata_load
from konfai import RemoteServer
from konfai.utils.config import Choices, Range, _coerce_config_value, _unescape_key_component
from konfai.utils.errors import ConfigError
from konfai.utils.utils import SUPPORTED_FORMATS, is_windows_absolute_path, split_format_level, split_path_spec
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.constructor import SafeConstructor

from .errors import AppMetadataError, AppRepositoryError
from .presets import (
    PRESET_NAME,
    Preset,
    merge_presets,
    read_presets,
    split_preset,
    user_presets_file,
    write_preset,
)


def _plain(value: Any) -> Any:
    """ruamel scalars/containers -> plain python, recursively (so the returned tree is JSON-clean)."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _constraint_of_annotation(annotation: Any) -> dict[str, Any] | None:
    """UI/agent constraint for one type: ``Literal`` -> ``{choices}``, ``Annotated[.., Range|Choices]`` ->
    ``{min,max}`` / ``{choices}``, ``dict[str, <class>]`` -> ``{"*": <class constraints>}``. A bare string in
    ``Annotated[T, .., "text"]`` adds ``{"description": text}``: the human meaning of the knob, for any base
    type including ``Annotated[Literal[...], "text"]``, so an agent tuning it knows WHAT it does, not only its
    bounds. ``{min,max}`` / ``{choices}`` carry no description key when none is given. Else ``None``."""
    metadata = getattr(annotation, "__metadata__", ())  # Annotated[base, *metadata]
    base = get_args(annotation)[0] if metadata else annotation
    constraint: dict[str, Any] = {}
    if get_origin(base) is Literal:
        constraint["choices"] = list(get_args(base))
    elif get_origin(base) is dict:
        args = get_args(base)
        if len(args) == 2 and inspect.isclass(args[1]):
            inner = _constraints_of_class(args[1])
            if inner:
                constraint["*"] = inner
    for meta in metadata:
        if isinstance(meta, Range):
            constraint["min"], constraint["max"] = meta.min, meta.max
        elif isinstance(meta, Choices):
            constraint["choices"] = meta.resolve()
        elif isinstance(meta, str) and meta.strip():
            constraint["description"] = meta.strip()
    return constraint or None


def _constraints_of_class(cls: type) -> dict[str, Any]:
    """Constraints of every configurable arg of ``cls.__init__`` (recursing into nested ``@config`` classes)."""
    out: dict[str, Any] = {}
    # Reflect the declared __init__ signature (self is skipped below); the instance-access warning
    # does not apply to a reflection lookup on the class object.
    for name, param in inspect.signature(cls.__init__).parameters.items():  # type: ignore[misc]
        if name == "self":
            continue
        constraint = _constraint_of_annotation(param.annotation)
        if constraint:
            out[name] = constraint
    return out


def _declared_defaults(cls: type) -> dict[str, Any]:
    """The arguments ``cls`` declares a default for, each a value a JSON file holds (a YAML ``None`` in either
    spelling as ``None``), as konfai binds the ones a config leaves out."""
    defaults = {}
    for name, parameter in inspect.signature(cls.__init__).parameters.items():  # type: ignore[misc]
        if parameter.default is inspect.Parameter.empty:
            continue
        default = None if parameter.default in (None, "None") else parameter.default
        try:
            defaults[name] = json.loads(json.dumps(default, allow_nan=False))
        except (TypeError, ValueError):
            continue
    return defaults


def _base(annotation: Any) -> Any:
    """The type a parameter binds, read as the config binder reads it: ``Annotated[T, ...]`` -> ``T``, then
    ``T | None`` -> ``T``."""
    if getattr(annotation, "__metadata__", None) is not None:
        annotation = get_args(annotation)[0]
    if get_origin(annotation) in (Union, types.UnionType):
        members = [member for member in get_args(annotation) if member is not type(None)]
        if len(members) == 1:
            return members[0]
    return annotation


def _fields(annotation: Any) -> dict[str, inspect.Parameter]:
    """The keyword arguments of the class ``annotation`` binds (none when it binds no class). A string annotation
    (``from __future__ import annotations``) is text here: its values go unchecked, as ``get_parameters`` reads none."""
    cls = _base(annotation)
    if not inspect.isclass(cls):
        return {}
    try:
        parameters = inspect.signature(cls.__init__).parameters  # type: ignore[misc]
    except (TypeError, ValueError):
        return {}
    variadic = (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    return {name: param for name, param in parameters.items() if name != "self" and param.kind not in variadic}


def _declared(model_class: type, keys: list[str]) -> Any:
    """The annotation the model declares at ``keys``, a path inside its parameter block, or None.

    The path walks the model's own arguments, then the entries of a ``dict[str, X]`` (any key is an ``X``) and the
    fields of a dataclass (``models.0.feature_normalization``), as the binder builds them. It stops at any other class:
    a loader such as ``optimizer`` binds its block to the arguments of another callable, which only the binder knows.
    """
    annotation: Any = model_class
    for depth, key in enumerate(keys):
        base = _base(annotation)
        if get_origin(base) is dict:
            annotation = get_args(base)[1]
        elif depth == 0 or is_dataclass(base):
            fields = _fields(base)
            if key not in fields:
                return None
            annotation = fields[key].annotation
        else:
            return None
    return annotation


def _check_value(value: Any, annotation: Any, where: str) -> None:
    """Refuse a ``--set`` value its declared type rejects, before the config is written.

    What the binder refuses once the run has started (a ``Literal``, a type, a dict key that is not a string), and what
    it lets through: a ``Range``, which it reads as a UI hint; a field a dataclass does not have, bound as its default
    with a warning (``strict_config(refuse=False)``); a string YAML reads as a number inside a mapping (``01`` as 1: the
    wrong layers of a ``layers_mask``); an entry without a field it requires (a model without its ``ref``).
    """
    if value is None or value == "None" or annotation is inspect.Parameter.empty or isinstance(annotation, str):
        return
    base = _base(annotation)
    if get_origin(base) is Literal:
        if not any(str(value) == str(choice) for choice in get_args(base)):
            raise AppRepositoryError(f"Cannot apply --set '{where}': '{value}' is not one of {list(get_args(base))}.")
    elif get_origin(base) is dict and isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise AppRepositoryError(f"Cannot apply --set '{where}': the key {key} must be a string: quote it.")
            _check_value(item, get_args(base)[1], f"{where}.{key}")
    elif is_dataclass(base):
        name = getattr(base, "__name__", str(base))
        if not isinstance(value, dict):
            raise AppRepositoryError(
                f"Cannot apply --set '{where}': it takes a mapping of the fields of {name}, not '{value}'."
            )
        fields = _fields(base)
        for key, item in value.items():
            if key not in fields:
                raise AppRepositoryError(
                    f"Cannot apply --set '{where}.{key}': {name} has no field '{key}'.{did_you_mean(str(key), fields)}"
                )
            _check_value(item, fields[key].annotation, f"{where}.{key}")
        missing = [field for field, param in fields.items() if param.default is param.empty and field not in value]
        if missing:
            raise AppRepositoryError(f"Cannot apply --set '{where}': {name} needs {', '.join(missing)}.")
    elif inspect.isclass(base) and base not in (bool, int, float, str, list, tuple, dict):
        return  # a loader (see _declared): the binder checks its block
    elif base is str and not isinstance(value, str):
        raise AppRepositoryError(
            f"Cannot apply --set '{where}': it takes a string, not the number {value}: quote it (YAML reads 01 as 1)."
        )
    else:
        try:
            _coerce_config_value(value, base, "the value")
        except ConfigError as error:
            raise AppRepositoryError(f"Cannot apply --set '{where}': {' '.join(map(str, error.args))}") from None
    for bounds in (meta for meta in getattr(annotation, "__metadata__", ()) if isinstance(meta, Range)):
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, int | float) and not isinstance(item, bool) and not bounds.min <= item <= bounds.max:
                raise AppRepositoryError(
                    f"Cannot apply --set '{where}': {item} is outside its range [{bounds.min}, {bounds.max}]."
                )


def get_available_apps_on_remote_server(remote_server: RemoteServer) -> list[str]:
    """Return the list of app identifiers exposed by a remote KonfAI app server."""
    r = requests.get(
        f"{remote_server.get_url()}/repo_apps_list",
        headers=remote_server.get_headers(),
        timeout=remote_server.timeout,
        verify=remote_server.verify,
    )
    r.raise_for_status()

    data = r.json()
    apps = data.get("apps")

    if not isinstance(apps, list):
        raise ValueError("Invalid response from remote server: expected 'apps' list.")

    return [str(a) for a in apps]


def _cache_name(repo_id: str) -> str:
    """The folder the Hugging Face cache keeps ``repo_id`` in."""
    return f"models--{repo_id.replace('/', '--')}"


def _apps_in(files: list[str]) -> list[str]:
    """The folders holding an ``app.json``."""
    return [path.split("/")[0] for path in files if PurePosixPath(path).parts[1:] == ("app.json",)]


_HUB_ACCESS_HINT = (
    "If the repository is private or gated, log in once with `hf auth login` (`huggingface-cli login` before"
    " huggingface_hub 0.34), or set HF_TOKEN, with an account that has access to it, on the machine that resolves"
    " the app: the server's, with --host."
)
_URL_QUERY = re.compile(r"(https?://[^\s?#]+)[?#]\S*")


def _cached_snapshot(repo_id: str, revision: str | None) -> Path | None:
    """The folder the local cache holds ``repo_id`` in at ``revision``, if it holds it."""
    cache = Path(constants.HF_HUB_CACHE) / _cache_name(repo_id)
    try:
        commit: str | None = (cache / "refs" / (revision or "main")).read_text(encoding="utf-8").strip()
    except OSError:
        commit = revision  # a commit hash is its own revision
    snapshot = cache / "snapshots" / (commit or "")
    return snapshot if commit and snapshot.is_dir() else None


def split_repo_reference(repo_id: str) -> tuple[str, str | None]:
    """The repository and its revision: the one after ``@`` (``main`` is the default one), else the release tag of
    this konfai-apps."""
    base_repo_id, _, revision = repo_id.partition("@")
    if revision:
        return base_repo_id, revision if revision != "main" else None
    return base_repo_id, _release_tag(base_repo_id)


def _cached_apps(snapshot: Path) -> list[str]:
    """The folders whose ``app.json`` a cached snapshot holds."""
    return sorted(path.name for path in snapshot.iterdir() if (path / "app.json").is_file())


def get_card_of_hf_repo(repo_id: str) -> dict[str, str]:
    """The ``title`` and the ``short_description`` the README of a listed Hugging Face repository opens with."""
    snapshot = _cached_snapshot(*split_repo_reference(repo_id))
    try:
        card = metadata_load(snapshot / "README.md") if snapshot else None
    except Exception:  # no README, or one that does not open as a card
        card = None
    card = card or {}
    return {key: str(card[key]) for key in ("title", "short_description") if card.get(key)}


def is_legacy(app_json: Path) -> bool:
    """Whether the manifest takes its app off the lists; one that does not open is left to the app's own checks."""
    try:
        manifest = json.loads(app_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(manifest, dict) and manifest.get("legacy") is True


def get_available_apps_on_hf_repo(repo_id: str, force_update: bool = False) -> list[str]:
    """List the app folders of a Hugging Face repository, and download its card and each app's files but the
    checkpoints and its ``web/``, when the local cache lacks one of them or holds another commit. The checkpoints
    the cache holds and that commit keeps follow, without a download: an app that ran offline still does. An app
    whose ``app.json`` sets ``"legacy": true`` is left out: it still runs by its reference.

    The Hub is asked once, for the repository's file list at the resolved revision. Offline, or when the Hub
    cannot be reached, the apps the local cache holds are listed. ``force_update`` requires the Hub.
    """
    base_repo_id, revision = split_repo_reference(repo_id)
    failure: Exception | None = None
    apps: list[str] | None = None
    snapshot: Path | None = None
    if not constants.HF_HUB_OFFLINE:
        try:
            info = HfApi().model_info(base_repo_id, revision=revision, files_metadata=True)
            siblings = info.siblings or []
            files = [sibling.rfilename for sibling in siblings]
            apps = sorted(_apps_in(files))
            prefixes = ("README.md", *(f"{app}/" for app in apps))
            small = [
                path for path in files if path.startswith(prefixes) and _fetched_with_the_app(path.partition("/")[2])
            ]
            snapshot = _cached_snapshot(base_repo_id, revision)
            if (
                force_update
                or snapshot is None
                or snapshot.name != info.sha
                or not all((snapshot / path).is_file() for path in small)
            ):
                # the cache files a content under its sha256, or under its git id when git itself holds it
                contents = Path(constants.HF_HUB_CACHE) / _cache_name(base_repo_id) / "blobs"
                kept = [
                    file.rfilename
                    for file in siblings
                    if (contents / str(file.lfs.sha256 if file.lfs else file.blob_id)).is_file()
                ]
                snapshot_download(
                    repo_id=base_repo_id, repo_type="model", revision=revision, allow_patterns=small + kept
                )  # nosec B615
                snapshot = _cached_snapshot(base_repo_id, revision)
        except Exception as exc:
            failure, apps = exc, None
    if apps is None:
        snapshot = None if force_update else _cached_snapshot(base_repo_id, revision)
        if snapshot is None:
            raise AppRepositoryError(
                f"Failed to inspect Hugging Face repository '{repo_id}'. Check that the repository exists, that you "
                "have access to it and that your internet connection is working; offline, only cached apps are listed.\n"
                f"Original error: {failure or 'HF_HUB_OFFLINE is set and nothing is cached'}",
                _HUB_ACCESS_HINT,
            ) from failure
        apps = _cached_apps(snapshot)
    return [app for app in apps if not (snapshot and is_legacy(snapshot / app / "app.json"))]


def get_downloaded_apps_on_hf_repo(repo_id: str) -> dict[str, str]:
    """The apps of a Hugging Face repository the local cache holds, each with the reference that resolves it."""
    base_repo_id, revision = split_repo_reference(repo_id)
    snapshot = _cached_snapshot(base_repo_id, revision)
    names = _cached_apps(snapshot) if snapshot else []
    return {name: f"{base_repo_id}@{revision or 'main'}:{name}" for name in names}


def is_app_repo(filenames: list[str]) -> bool:
    """Return whether the given repository file list looks like a KonfAI app."""
    return "app.json" in filenames


#: What ``tiling`` in an ``app.json`` holds: the peak bytes per voxel of the app's prediction run in tiles.
_TILING_KEYS = ("vram_bytes_per_voxel", "ram_bytes_per_voxel")


def pass_cost(manifest: dict[str, Any], tiled: bool = False) -> dict[str, float]:
    """The peak bytes per voxel an app's prediction costs, ``{"vram": ..., "ram": ...}``, as its ``app.json`` declares
    them: ``<device>_bytes_per_voxel``, and run in tiles (``tiled``, its patch ``mode: tile``)
    ``tiling["<device>_bytes_per_voxel"]`` where ``tiling`` declares one."""
    tiling = manifest.get("tiling") or {}
    if not isinstance(tiling, dict) or set(tiling) - set(_TILING_KEYS):
        raise AppRepositoryError(
            f"'tiling' in app.json holds {' and '.join(_TILING_KEYS)}, what the prediction run in tiles costs;"
            f" got {tiling!r}."
        )
    costs = {}
    for device in ("vram", "ram"):
        key = f"{device}_bytes_per_voxel"
        cost = tiling.get(key, manifest.get(key)) if tiled else manifest.get(key)
        if cost:
            costs[device] = float(cost)
    return costs


def current_free_vram(devices: list[int], remote_server: RemoteServer | None = None) -> float | None:
    """Free VRAM (GB) available on ``devices``: the minimum across them. Returns ``None`` on CPU (no
    devices) or when VRAM cannot be read; a device whose VRAM query fails is skipped rather than failing
    the whole measurement."""
    from konfai import get_vram

    frees = []
    for device in devices:
        # A device whose VRAM query fails (NVML/remote hiccup) is skipped, not fatal.
        try:
            used_gb, total_gb = get_vram([int(device)], remote_server)
            frees.append(total_gb - used_gb)
        except Exception:  # nosec B112
            continue
    return min(frees) if frees else None


def _installer() -> list[str]:
    """The command that installs into THIS interpreter and its environment: its pip, or uv's when the environment has
    no pip (``uv venv`` makes one without it)."""
    if importlib.util.find_spec("pip") is not None:
        return [sys.executable, "-m", "pip", "install"]
    uv = shutil.which("uv")
    if uv is not None:
        # uv does not read pip's package sources, and searches indexes in another order: an install set up for pip alone
        # would reach another index than the one set (pip.conf is pip's own too, uv has uv.toml).
        unread = [
            pip_name
            for pip_name, uv_name in (
                ("PIP_INDEX_URL", "UV_INDEX_URL"),
                ("PIP_EXTRA_INDEX_URL", "UV_EXTRA_INDEX_URL"),
                ("PIP_FIND_LINKS", "UV_FIND_LINKS"),
                ("PIP_NO_INDEX", "UV_NO_INDEX"),
            )
            if os.environ.get(pip_name, "").strip() and uv_name not in os.environ
        ]
        if unread:
            raise AppRepositoryError(
                f"The environment of {sys.executable} has no pip, so uv installs an app's requirements, and uv does not"
                f" read {', '.join(unread)}.",
                f"Set uv's own (UV_INDEX_URL, UV_EXTRA_INDEX_URL, UV_FIND_LINKS, UV_NO_INDEX), or install pip into it"
                f" ('{sys.executable} -m ensurepip').",
            )
        return [uv, "pip", "install", "--python", sys.executable]
    raise AppRepositoryError(
        f"The environment of {sys.executable} has no pip and no uv is on PATH: an app's requirements cannot be"
        " installed.",
        f"Install pip into it ('{sys.executable} -m ensurepip'), or set KONFAI_APPS_INSTALL_REQUIREMENTS=0 and"
        " install them yourself.",
    )


def read_tabs(spec: dict[str, Any] | None) -> dict[EvaluationKey, dict[str, DataEntry]]:
    """``inputs_evaluations`` or ``inputs_uncertainties`` of an app.json: ``{tab: {config file: {entry: {display_name,
    volume_type, required}}}}``, by (tab, config file)."""
    return {
        EvaluationKey(display_name=str(tab), evaluation_file=str(config)): {
            str(key): DataEntry(
                display_name=str(value["display_name"]),
                volume_type=VolumeType(value["volume_type"]),
                required=bool(value["required"]),
            )
            for key, value in entries.items()
        }
        for tab, by_file in (spec or {}).items()
        for config, entries in by_file.items()
    }


class VolumeType(Enum):
    SEGMENTATION = "SEGMENTATION"
    VOLUME = "VOLUME"
    FIDUCIALS = "FIDUCIALS"
    TRANSFORM = "TRANSFORM"


@dataclass
class TerminologyEntry:
    name: str
    color: str


# Values an optional input may declare in app.json under "default": how konfai-apps synthesises the
# volume when the caller omits it (all-ones = whole-image, e.g. a no-restriction mask; all-zeros = empty).
INPUT_DEFAULTS = ("ones", "zeros")

#: An app's weights, preferred first: 'konfai-apps bundle' writes .safetensors, an older bundle holds a .pt.
WEIGHTS = (".safetensors", ".pt")

#: The pictures a gallery shows of an app, see :meth:`AppRepositoryInfo.get_previews`.
PREVIEWS = ("preview", "preview_input")


def _fetched_with_the_app(name: str) -> bool:
    """A file konfai fetches with its app, ``name`` relative to the app's folder: not its weights, which come one by
    one as a run names them, nor its ``web/``, which only KonfAI Edge reads (its programs, engine and weights)."""
    return not name.endswith(WEIGHTS) and PurePosixPath(name).parts[:1] != ("web",)


def _weight_files(filenames: list[str]) -> list[str]:
    """Each model of a listing once, in listing order: its .safetensors, else its .pt."""
    safetensors, pt = WEIGHTS
    return [
        name
        for name in filenames
        if name.endswith(safetensors) or (name.endswith(pt) and name.removesuffix(pt) + safetensors not in filenames)
    ]


# Training knobs a caller names directly, and the config key each one writes. Sugar over ``--set``:
# one path applies them, so a knob costs a row here rather than its own YAML-writing branch.
_TRAINING_KNOBS = {"batch_size": "Trainer.Dataset.batch_size"}

# A bare ``--set`` name resolves inside the model block only; every other key needs its full path.
# The same overrides engine writes inference and fine-tune configs, so the hint names both roots.
_DOTTED_PATH_HINT = (
    "A name is a model parameter, a nested one dotted from the model (models.0.layers_mask=01); any other config key"
    " takes its full dotted path from the config root, e.g. 'Predictor.Dataset.batch_size=4' in an inference config or"
    " 'Trainer.Dataset.batch_size=4' in a fine-tune one."
)


def did_you_mean(name: str, candidates: Any, count: int = 1) -> str:
    """`` Did you mean 'A'?`` for the ``count`` candidates closest to ``name``; empty when none is close."""
    close = difflib.get_close_matches(name, list(candidates), n=count)
    return f" Did you mean {' or '.join(repr(match) for match in close)}?" if close else ""


def check_overrides(data: Any, overrides: list[str]) -> None:
    """Refuse, before the config ``data`` runs elsewhere, the ``--set`` overrides its run would refuse: they are applied
    to a copy, the model class imported from the installed module its ``classpath`` names (not importable: only the
    config's own keys are known)."""

    def model_class(config: Any) -> type | None:
        root = (config or {}).get("Predictor") or (config or {}).get("Trainer") or {}
        module, _, name = str((root.get("Model") or {}).get("classpath", "")).partition(":")
        try:
            return getattr(importlib.import_module(module), name)
        except Exception:
            return None

    apply_overrides(copy.deepcopy(data), overrides, model_class)


def _parse_parameters(parameters: Any) -> dict[str, str]:
    """Validate app.json's ``parameters``: ``{name: path}``, the config keys outside the model block ``--set NAME``
    sets, each at its dotted path from the config root."""
    if parameters is None:
        return {}
    if not isinstance(parameters, dict) or not all(
        isinstance(name, str) and PRESET_NAME.fullmatch(name) and isinstance(path, str) and "." in path
        for name, path in parameters.items()
    ):
        raise AppMetadataError(
            "'parameters' must map each name (letters, digits, '_' and '-') to the dotted path of a config key from"
            f" its root, got {parameters!r}."
        )
    return dict(parameters)


def _declared_parameter(
    data: Any, name: str, path: str, model: type | None, stage_class: Callable[[str], type | None]
) -> tuple[Any, Any]:
    """The value of the key app.json's ``parameters`` declares as ``name`` at ``path``, and the annotation the stage
    holding it gives it (None when unknown). A name the model takes too, or a path ``data`` lacks, is refused."""
    _, block = LocalAppRepository._model_param_block(data)
    if name in (block or {}) or name in _fields(model):
        raise AppMetadataError(f"app.json declares parameter '{name}', which the model takes too.", "Rename it.")
    *parents, leaf = (_unescape_key_component(key) for key in path.split("."))
    node = functools.reduce(lambda node, key: node.get(key) if isinstance(node, dict) else None, parents, data)
    if not isinstance(node, dict) or leaf not in node:
        raise AppMetadataError(
            f"app.json declares parameter '{name}' as '{path}', a key the config does not have.",
            "Give the dotted path of an existing key from the config root, through mappings only (a chain written as"
            " a list is not reached), a '.' in a key written %2E.",
        )
    field = _fields(stage_class(parents[-1])).get(leaf)
    return node[leaf], field.annotation if field else None


def apply_overrides(
    data: Any,
    overrides: list[str],
    model_class: Callable[[Any], type | None],
    parameters: dict[str, str] | None = None,
    stage_class: Callable[[str], type | None] = lambda key: None,
) -> None:
    """Apply ``--set NAME=VALUE`` overrides to the loaded config ``data``, in place: the one resolver of every
    ``--set``, which :meth:`LocalAppRepository._apply_config_overrides` writes into a config file.

    A bare ``NAME`` is the dotted path into ``<Root>.Model.<ClassName>``. Inside that block a path the model declares
    (``_declared``) may name a key the config leaves out: an argument of the model, a field of a ``models`` entry
    (``models.0.feature_normalization``), a new entry (``models.2={ref: ..}``); its value is checked against the
    declared type (``_check_value``). Any other key must exist. ``model_class`` returns the class the ``classpath`` of
    the config it is handed names, or None when it names none or does not import (then only the config's own keys are
    known); it is called once, and only when a path enters the model block, on the config as the overrides that can
    set the classpath leave it (``model_config``): the class the run builds, whatever their order. The overrides apply
    in their order. A name of ``parameters`` (app.json's) sets the key at its path, its value checked against the type
    the stage holding the key declares (``stage_class`` resolves its class).
    ``check_overrides`` applies them to a copy, to refuse before a run what the run would refuse.
    """
    final = model_config(data, overrides, parameters)
    _apply_overrides(data, overrides, functools.cache(lambda: model_class(final)), parameters or {}, stage_class)


def model_config(data: Any, overrides: list[str], parameters: dict[str, str] | None = None) -> Any:
    """``data`` as those of the ``--set`` ``overrides`` that can set its model's ``classpath`` leave it
    (``<Root>.Model=...``, ``<Root>.Model.classpath=...``, a name of app.json's ``parameters`` at one of those paths),
    applied in their order to a copy; ``data`` itself when none can."""
    root = "Predictor" if (data or {}).get("Predictor") else "Trainer"
    return _as_written(data, overrides, [root, "Model", "classpath"], parameters or {})


def _as_written(data: Any, overrides: list[str], path: list[str], parameters: dict[str, str]) -> Any:
    """``data`` as those of the ``--set`` ``overrides`` that write the key at ``path`` or one of its parents leave it,
    applied in their order to a copy; ``data`` itself when none does."""
    writes = [entry for entry in overrides if _writes(entry, data, path, parameters)]
    if not writes:
        return data
    final = copy.deepcopy(data)
    _apply_overrides(final, writes, lambda: None, parameters, lambda key: None)
    return final


def _writes(override: str, data: Any, path: list[str], parameters: dict[str, str]) -> bool:
    """Whether the ``--set`` ``override`` writes the key at ``path`` or one of its parents. A name ``data`` cannot place
    (a model parameter before an earlier override makes the model's block) writes nothing there: the ordered writer
    resolves it, and refuses it if it must, in its turn."""
    try:
        keys = _override_keys(override, data, parameters)[2]
    except AppRepositoryError:
        return False
    return keys == path[: len(keys)]


def _override_keys(override: str, data: Any, parameters: dict[str, str]) -> tuple[str, str, list[str]]:
    """The name, the value and the keys from the root of ``data`` of what the ``--set`` ``override`` writes: the path
    app.json's ``parameters`` declares for the name, a dotted path from the root, or a model parameter's in
    ``<Root>.Model.<ClassName>``. Every reader of the overrides resolves them here."""
    key_path, sep, raw_value = override.partition("=")
    if not sep:
        raise AppRepositoryError(f"Invalid --set '{override}': expected NAME=VALUE (e.g. iterations=300).")
    key_path = key_path.strip()
    if not key_path:
        raise AppRepositoryError(f"Invalid --set '{override}': empty parameter name.")
    class_name, model_params = LocalAppRepository._model_param_block(data)
    if key_path in parameters:
        return key_path, raw_value, [_unescape_key_component(key) for key in parameters[key_path].split(".")]
    if "." in key_path and (model_params is None or key_path.split(".", 1)[0] in (data or {})):
        # A dotted path from the config root (Predictor.Dataset.batch_size): any key, for advanced overrides.
        return key_path, raw_value, [key for key in key_path.split(".") if key]
    if model_params is None:
        raise AppRepositoryError(
            f"Cannot apply --set '{override}': the config has no model parameter block. {_DOTTED_PATH_HINT}"
        )
    # Any other name is a model parameter, nested ones included (models.0.layers_mask): resolved in
    # Predictor.Model.<ClassName>.
    root = "Predictor" if (data or {}).get("Predictor") else "Trainer"
    return key_path, raw_value, [root, "Model", str(class_name), *(key for key in key_path.split(".") if key)]


def _apply_overrides(
    data: Any,
    overrides: list[str],
    resolved: Callable[[], type | None],
    parameters: dict[str, str],
    stage_class: Callable[[str], type | None],
) -> None:
    """``apply_overrides``' writes, in their order, the model's keys checked against ``resolved()``."""
    value_parser = YAML(typ="safe")
    root = "Predictor" if (data or {}).get("Predictor") else "Trainer"
    for override in overrides:
        key_path, raw_value, keys = _override_keys(override, data, parameters)
        # The model block as the overrides before this one leave it: one may have replaced it.
        model_path = [root, "Model", LocalAppRepository._model_param_block(data)[0] or ""]
        annotation = None
        if key_path in parameters:
            _, annotation = _declared_parameter(data, key_path, parameters[key_path], resolved(), stage_class)
        node = data
        for key in keys[:-1]:
            if not isinstance(node, dict) or key not in node:
                raise AppRepositoryError(
                    f"Cannot apply --set '{override}': config path '{key_path}' has no key '{key}'."
                )
            node = node[key]
        leaf, inside = keys[-1], keys[3:] if keys[:3] == model_path else []
        model = resolved() if inside else None
        declared = _declared(model, inside) if model is not None else annotation
        # Predictor and Trainer take manual_seed and a config may omit it: the one root key --seed may add.
        settable = keys == [model_path[0], "manual_seed"]
        if not isinstance(node, dict) or (leaf not in node and declared is None and not settable):
            parent = _declared(model, inside[:-1]) if model is not None else None
            known = [*node, *_fields(parent), *parameters] if isinstance(node, dict) else []
            raise AppRepositoryError(
                f"Cannot apply --set '{override}': parameter '{key_path}' does not exist in the config."
                + did_you_mean(leaf, known),
                _DOTTED_PATH_HINT,
            )
        try:
            value = value_parser.load(raw_value)
        except YAMLError as error:
            problem = getattr(error, "problem", None) or error
            raise AppRepositoryError(f"Invalid --set '{override}': its VALUE is not YAML ({problem}).") from None
        # YAML reads a digit string as a number and drops its leading zeros ('01' -> 1): a string the model declares,
        # or one the config holds (a layers_mask bitmask), keeps the text given.
        if declared is not None and _base(declared) is str and isinstance(value, int | float):
            value = raw_value.strip()
        elif isinstance(node.get(leaf), str) and type(value) is int and str(value) != raw_value.strip():
            value = raw_value.strip()
        if declared is not None:
            _check_value(value, declared, key_path)
        node[leaf] = value


def run_overrides(config: Any, output_formats: list[str] | None = None, seed: int | None = None) -> list[str]:
    """The ``--set`` overrides that ``--output-format`` and ``--seed`` stand for, read off the config ``data`` they
    apply to: each output's ``dataset_filename`` with its format replaced, the root's ``manual_seed``. A format KonfAI
    does not write, or an output the config has not, is refused here, before anything runs."""
    root_key = "Predictor" if (config or {}).get("Predictor") else "Trainer"
    root = (config or {}).get(root_key) or {}
    overrides = [f"{root_key}.manual_seed={seed}"] if seed is not None else []
    outputs: dict[str, tuple[str, str]] = {}  # output -> (its dataset class key, its dataset_filename)
    for name, output in (root.get("outputs_dataset") or {}).items():
        for key, dataset in (output or {}).items():
            if isinstance(dataset, dict) and "dataset_filename" in dataset:
                outputs[str(name)] = (str(key), str(dataset["dataset_filename"]))
    for spec in output_formats or []:
        name, assigned, file_format = spec.rpartition("=")
        if split_format_level(file_format)[0] not in SUPPORTED_FORMATS:
            raise AppRepositoryError(
                f"--output-format {spec}: '{file_format}' is not a format KonfAI writes.{did_you_mean(file_format, SUPPORTED_FORMATS)}",
                f"The formats: {', '.join(SUPPORTED_FORMATS)}.",
            )
        if assigned and name not in outputs:
            raise AppRepositoryError(
                f"--output-format {spec}: the app has no output '{name}'.{did_you_mean(name, outputs)}",
                f"Its outputs: {', '.join(outputs) or 'none'}.",
            )
        if not assigned and not outputs:
            raise AppRepositoryError(
                f"--output-format {spec}: the app's config names no output file to write in another format.",
                "No outputs_dataset entry carries a dataset_filename; set one with --set.",
            )
        for output in [name] if assigned else outputs:
            key, filename = outputs[output]
            path, flag, _ = split_path_spec(filename, supported_formats=SUPPORTED_FORMATS)
            spelled = f"{path}:{flag}:{file_format}" if flag else f"{path}:{file_format}"
            overrides.append(f"{root_key}.outputs_dataset.{output}.{key}.dataset_filename={spelled}")
    return overrides


class _Include(str):
    """An ``!include`` left unread: of a config read for its outputs, only the blocks they are read from are bound."""


class _Untagged(SafeConstructor):
    """A config read for its own keys: a tagged block is left unread, an ``!include`` kept as what it names."""


_Untagged.add_multi_constructor(
    "!", lambda constructor, suffix, node: _Include(node.value) if suffix == "include" else None
)


def written_outputs(prediction_file: Path) -> dict[str, tuple[str, str]]:
    """Each output group of a prediction config: the folder infer writes it in (``<train_name>/<dataset>``, under
    its output) and its format."""
    reader = YAML(typ="safe")
    reader.Constructor = _Untagged
    from konfai.utils.config import _included

    base = prediction_file.absolute().parent  # a link's folder: a Hugging Face snapshot's, not its blobs'

    def bound(block: Any) -> Any:  # an included block binds as if written in place; a Model's include stays unread
        return _included(block, base) if isinstance(block, _Include) else (block or {})

    predictor = bound(reader.load(prediction_file.read_text(encoding="utf-8"))["Predictor"])
    written = {}
    for loaders in bound(predictor.get("outputs_dataset")).values():
        for output in bound(loaders).values():
            output = bound(output)
            spec = str(output.get("dataset_filename") or "./Dataset:mha").removeprefix("default|")
            root, _, file_format = split_path_spec(spec)
            # joined as the predictor rebases its outputs: an absolute root stays where it is
            root = str(Path(predictor.get("train_name", "name"), root))
            written[str(output.get("group") or "default")] = (root, file_format)
    return written


def _parse_needs(needs: Any) -> dict[str, str]:
    """Validate app.json's ``needs``: ``{group: app id}``, the groups another app makes for this one."""
    if needs is None:
        return {}
    if not isinstance(needs, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in needs.items()
    ):
        raise AppMetadataError(f"'needs' must map each group to the id of the app that makes it, got {needs!r}.")
    return dict(needs)


def _parse_input_default(key: str, default: Any, required: bool = False) -> str | None:
    """Validate an input's ``default`` field from app.json (one of ``INPUT_DEFAULTS`` or omitted).

    ``default`` is optional-input-only: it tells konfai-apps how to synthesise the volume when the caller
    omits it, which is meaningless for a required input: a required input is never auto-filled (see
    KonfAIApp._fill_optional_inputs, which skips ``entry.required``). Reject the contradiction at load time
    instead of silently dropping the author's declared default.
    """
    if default is not None and default not in INPUT_DEFAULTS:
        raise AppMetadataError(
            f"Input '{key}': 'default' must be one of {list(INPUT_DEFAULTS)} or omitted, got {default!r}."
        )
    if default is not None and required:
        raise AppMetadataError(
            f"Input '{key}': 'default' is only valid for optional inputs, but this input is required."
        )
    return default


@dataclass
class DataEntry:
    display_name: str
    volume_type: VolumeType
    required: bool
    # Only meaningful for optional inputs: how to synthesise the volume when it is not provided
    # (one of INPUT_DEFAULTS, or None to leave it absent). See KonfAIApp._fill_optional_inputs.
    default: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationKey:
    display_name: str
    evaluation_file: str


class AppRepositoryInfo(ABC):
    """Common interface implemented by local, HF, and remote app repositories."""

    def __init__(
        self,
        app_name: str,
        display_name: str,
        description: str,
        short_description: str,
        checkpoints_name: list[str],
        checkpoints_name_available: list[str],
        maximum_tta: int,
        mc_dropout: int,
        inputs: dict[str, DataEntry],
        outputs: dict[str, DataEntry],
        inputs_evaluations: dict[EvaluationKey, dict[str, DataEntry]],
        terminology: dict[int, TerminologyEntry] | None = None,
        inputs_uncertainties: dict[EvaluationKey, dict[str, DataEntry]] | None = None,
        patch_size: list[int] | None = None,
        task: str | None = None,
        previews: dict[str, Path] | None = None,
    ) -> None:
        super().__init__()
        self._app_name = app_name
        self._display_name = display_name
        self._description = description
        self._short_description = short_description
        self._checkpoints_name = checkpoints_name
        self._checkpoints_name_available = checkpoints_name_available
        self._maximum_tta = maximum_tta
        self._mc_dropout = mc_dropout
        self._inputs = inputs
        self._outputs = outputs
        self._inputs_evaluations = inputs_evaluations
        self._inputs_uncertainties = inputs_uncertainties or {}
        self._terminology = terminology
        self._patch_size = patch_size
        self._task = task
        self._previews = previews or {}
        self._preset: Preset | None = None

    def __str__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  app_name={self._app_name!r},\n"
            f"  display_name={self._display_name!r},\n"
            f"  description={self._description!r},\n"
            f"  short_description={self._short_description!r}\n"
            f"  checkpoints_name={self._checkpoints_name!r},\n"
            f"  maximum_tta={self._maximum_tta!r},\n"
            f"  mc_dropout={self._mc_dropout!r},\n"
            f"  inputs={self._inputs!r},\n"
            f"  outputs={self._outputs!r},\n"
            f"  inputs_evaluations={self._inputs_evaluations!r},\n"
            f"  inputs_uncertainties={self._inputs_uncertainties!r},\n"
            f"  terminology={self._terminology!r}\n"
            f")"
        )

    def get_display_name(self) -> str:
        return self._display_name

    def get_presets(self) -> dict[str, Preset]:
        """The presets this app runs with, by name: none unless it declares some."""
        return {}

    def get_preset(self) -> Preset | None:
        """The preset chosen with ``#`` (:meth:`use_preset`), None for the app's base config."""
        return self._preset

    def use_preset(self, name: str | None) -> None:
        """Run with preset ``name`` from now on, its overrides applied before any ``--set``; None for the base config."""
        if name is None:
            self._preset = None
            return
        presets = self.get_presets()
        if name not in presets:
            raise AppRepositoryError(
                f"App '{self.get_name()}' has no preset '{name}'.{did_you_mean(name, presets)}",
                f"Its presets: {', '.join(sorted(presets))}." if presets else "It declares none.",
            )
        self._preset = presets[name]

    def get_description(self) -> str:
        return self._description

    def get_short_description(self) -> str:
        return self._short_description

    def get_checkpoints_name(self) -> list[str]:
        return self._checkpoints_name

    def get_checkpoints_name_available(self) -> list[str]:
        return self._checkpoints_name_available

    def get_maximum_tta(self) -> int:
        return self._maximum_tta

    def get_patch_size(self) -> list[int] | None:
        """The app's default inference patch size (per-dim), for UI patch controls; None if undeclared."""
        return self._patch_size

    def get_task(self) -> str | None:
        """The app's declared task family (e.g. ``segmentation``/``registration``/``synthesis``), a free-form
        hint straight from ``app.json``; None when the manifest omits it. Not validated against an enum."""
        return self._task

    def get_previews(self) -> dict[str, Path]:
        """Local paths of the pictures a gallery shows: ``preview``, a result of the app, and ``preview_input``, the
        scan it came from. A bundle ships each as ``<name>.webp`` or ``<name>.png``; one it lacks is absent."""
        return self._previews

    def is_finetunable(self) -> bool:
        """Whether the app can be fine-tuned from its bundled train config. Conservative default for
        adapters that cannot know; local/HF check the bundle, the remote adapter relays the server's answer."""
        return False

    def get_mc_dropout(self) -> int:
        return self._mc_dropout

    def get_inputs(self) -> dict[str, DataEntry]:
        return self._inputs

    def get_outputs(self) -> dict[str, DataEntry]:
        return self._outputs

    def get_evaluations_inputs(self) -> dict[EvaluationKey, dict[str, DataEntry]]:
        return self._inputs_evaluations

    def get_uncertainties_inputs(self) -> dict[EvaluationKey, dict[str, DataEntry]]:
        """The uncertainty configs a run's stack is measured with, by tab, and the references (``--gt``) each takes
        beside the stack (``-i``)."""
        return self._inputs_uncertainties

    def get_terminology(self) -> dict[int, TerminologyEntry] | None:
        return self._terminology

    @abstractmethod
    def has_capabilities(self) -> tuple[bool, bool, bool]:
        raise NotImplementedError()

    @abstractmethod
    def get_name(self) -> str:
        raise NotImplementedError()

    @abstractmethod
    def download_config_file(self) -> list[Path]:
        raise NotImplementedError()


class LocalAppRepository(AppRepositoryInfo):
    """Base implementation shared by local-directory and Hugging Face apps."""

    def __init__(self, app_name: str) -> None:
        self._app_name = app_name
        filenames = self._get_filenames()
        if not is_app_repo(filenames):
            raise AppRepositoryError("Missing 'app.json' in apps.")

        required_keys = ["description", "short_description", "tta", "mc_dropout", "display_name"]
        for filename in filenames:
            if _fetched_with_the_app(filename):
                self._download(filename)
        metadata_file_path = self._download("app.json")
        with open(metadata_file_path, encoding="utf-8") as file:
            try:
                app_repository_metadata = json.load(file)
            except json.JSONDecodeError as exc:
                raise AppMetadataError(f"'{self._app_name}/app.json' does not load as JSON: {exc}") from exc

        missing = [key for key in required_keys if key not in app_repository_metadata]
        if missing:
            raise AppMetadataError(f"Missing keys in app.json: {', '.join(missing)}")

        inputs: dict[str, DataEntry] = {}
        if "inputs" in app_repository_metadata:
            inputs = {
                key: DataEntry(
                    display_name=value["display_name"],
                    volume_type=VolumeType(value["volume_type"]),
                    required=bool(value["required"]),
                    default=_parse_input_default(key, value.get("default"), bool(value["required"])),
                )
                for key, value in app_repository_metadata["inputs"].items()
            }

        outputs: dict[str, DataEntry] = {}
        if "outputs" in app_repository_metadata:
            outputs = {
                key: DataEntry(
                    display_name=value["display_name"],
                    volume_type=VolumeType(value["volume_type"]),
                    required=bool(value["required"]),
                )
                for key, value in app_repository_metadata["outputs"].items()
            }
        prediction = self._find_repo_filename("Prediction.yml", filenames)
        if prediction is not None:
            written = written_outputs(Path(self._download(prediction)))
            if unwritten := [name for name in outputs if name not in written]:
                raise AppMetadataError(
                    f"The app.json of '{app_name}' declares the output(s) {', '.join(unwritten)}, and its"
                    f" Prediction.yml writes the group(s) {', '.join(written) or 'none'}.",
                    "Name each app.json output after the group its Prediction.yml writes (the file infer names);"
                    " its display_name stays the name shown.",
                )

        inputs_evaluations = read_tabs(app_repository_metadata.get("inputs_evaluations"))
        inputs_uncertainties = read_tabs(app_repository_metadata.get("inputs_uncertainties"))

        try:
            maximum_tta = int(app_repository_metadata["tta"])
        except Exception as exc:
            raise AppMetadataError("The field 'tta' must be an integer.") from exc

        try:
            mc_dropout = int(app_repository_metadata["mc_dropout"])
        except Exception as exc:
            raise AppMetadataError("The field 'mc_dropout' must be an integer.") from exc

        terminology: dict[int, TerminologyEntry] | None = None
        if "terminology" in app_repository_metadata:
            terminology = {
                int(key): TerminologyEntry(name=value["name"], color=value["color"])
                for key, value in app_repository_metadata["terminology"].items()
            }

        patch_size = app_repository_metadata.get("patch_size")
        patch_size = [int(x) for x in patch_size] if isinstance(patch_size, list) else None

        checkpoints_name: list[str] = app_repository_metadata.get("models", [])
        checkpoints_name_available = self._get_available_checkpoint_names(checkpoints_name, filenames)
        self._portable_assets: list[str] = [str(name) for name in app_repository_metadata.get("portable_assets", [])]
        self._published_presets = read_presets(app_repository_metadata.get("presets"), f"the app.json of '{app_name}'")
        self._needs = _parse_needs(app_repository_metadata.get("needs"))
        self._parameters = _parse_parameters(app_repository_metadata.get("parameters"))

        previews = {
            name: self._download(name + suffix)
            for name in PREVIEWS
            for suffix in (".png", ".webp")  # the last one found is kept
            if name + suffix in filenames
        }

        super().__init__(
            app_name=app_name,
            display_name=str(app_repository_metadata["display_name"]),
            description=str(app_repository_metadata["description"]),
            short_description=str(app_repository_metadata["short_description"]),
            checkpoints_name=checkpoints_name,
            checkpoints_name_available=checkpoints_name_available,
            maximum_tta=maximum_tta,
            mc_dropout=mc_dropout,
            inputs=inputs,
            outputs=outputs,
            inputs_evaluations=inputs_evaluations,
            inputs_uncertainties=inputs_uncertainties,
            terminology=terminology,
            patch_size=patch_size,
            task=app_repository_metadata.get("task"),
            previews=previews,
        )

    def get_needs(self) -> dict[str, str]:
        """The groups this app reads from other apps' outputs (app.json ``needs``), each with the id of the app that
        makes it: a bare name is a sibling of this app (the same Hub repository, or the same parent folder), a path
        or a ``repo:app`` stays as it is."""
        return {
            group: app_id if ":" in app_id or Path(app_id).name != app_id else self._sibling(app_id)
            for group, app_id in self._needs.items()
        }

    def _sibling(self, app_name: str) -> str:
        raise AppMetadataError(f"'needs' names '{app_name}' without a repository, and this app has no siblings.")

    def _get_available_checkpoint_names(self, checkpoints_name: list[str], filenames: list[str]) -> list[str]:
        return [
            checkpoint_name
            for checkpoint_name in checkpoints_name
            if self._find_repo_filename(checkpoint_name, filenames, suffix=WEIGHTS) is not None
        ]

    def _find_repo_filename(
        self, requested_filename: str, filenames: list[str], suffix: tuple[str, ...] = ()
    ) -> str | None:
        requested = PurePosixPath(requested_filename).as_posix()
        # With suffixes, only a file carrying one, in their order of preference, whichever one the name carries.
        stem = next((requested.removesuffix(s) for s in suffix if requested.endswith(s)), requested)
        candidates = [stem + s for s in suffix] if suffix else [requested]

        for candidate in candidates:
            if candidate in filenames:
                return candidate

        for candidate in candidates:
            name = PurePosixPath(candidate).name
            basename_matches = [filename for filename in filenames if PurePosixPath(filename).name == name]
            if len(basename_matches) == 1:
                return basename_matches[0]
            if len(basename_matches) > 1:
                raise AppRepositoryError(
                    f"Multiple files match '{requested_filename}' in app '{self._app_name}'. "
                    "Please use an explicit relative path in the app metadata."
                )
        return None

    def _require_repo_filename(
        self, requested_filename: str, filenames: list[str], suffix: tuple[str, ...] = ()
    ) -> str:
        resolved = self._find_repo_filename(requested_filename, filenames, suffix=suffix)
        if resolved is None:
            raise AppRepositoryError(f"File '{requested_filename}' was not found in app '{self._app_name}'.")
        return resolved

    def get_patch_size(self) -> list[int] | None:
        """The app's default inference patch size. Uses the app.json value when declared; otherwise reads
        ``Predictor.Dataset.Patch.patch_size`` straight from the prediction config (the source of truth),
        so it need not be duplicated in app.json."""
        if self._patch_size is not None:
            return self._patch_size
        try:
            filenames = self._get_filenames()
            path = self._download(self._require_repo_filename("Prediction.yml", filenames))
            with open(path) as file:
                data = YAML().load(file)
            patch = (data or {}).get("Predictor", {}).get("Dataset", {}).get("Patch")
            patch_size = patch.get("patch_size") if hasattr(patch, "get") else None
            if isinstance(patch_size, list) and patch_size:
                return [int(x) for x in patch_size]
        except Exception:
            # Best-effort: patch size is an optional UI hint; any read/parse failure falls back to None.
            return None
        return None

    def _set_number_of_augmentation(self, inference_file_path: str, new_value: int) -> None:
        if new_value > self._maximum_tta:
            # Said, not refused: a UI may offer more copies than an app allows, and the run is still valid.
            print(
                f"[KonfAI-Apps] {new_value} test-time augmentation(s) asked, but app '{self._app_name}' allows"
                f" {self._maximum_tta} (app.json 'tta'): running {self._maximum_tta}."
            )
        new_value = int(np.clip(new_value, 0, self._maximum_tta))
        yaml = YAML()
        with open(inference_file_path) as file:
            data = yaml.load(file)

        if new_value > 0:
            tmp = data["Predictor"]["Dataset"]["augmentations"]
            if "DataAugmentation_0" in tmp:
                tmp["DataAugmentation_0"]["nb"] = new_value
        else:
            data["Predictor"]["Dataset"]["augmentations"] = {}

        with open(inference_file_path, "w") as file:
            yaml.dump(data, file)

    def _disable_uncertainty(self, inference_file_path: str) -> None:
        from konfai.data.transform import InferenceStack
        from konfai.utils.errors import KonfAIError
        from konfai.utils.utils import get_module

        yaml = YAML()
        with open(inference_file_path) as file:
            data = yaml.load(file)

        predictor = data["Predictor"]
        outputs = predictor["outputs_dataset"]

        # A chain is a mapping keyed by stage, a list of one-stage entries, or absent (null, "None"), as core
        # reads it; a key names its class as core resolves it (`InferenceStack#2`, a module-qualified name).
        def is_stack(entry: Any) -> bool:
            try:
                module, name = get_module(
                    entry if isinstance(entry, str) else next(iter(entry)), "konfai.data.transform"
                )
            except (ImportError, KonfAIError):
                return False  # a stage that does not import is not KonfAI's InferenceStack
            return getattr(module, name, None) is InferenceStack

        def without_stack(chain: Any) -> Any:
            if isinstance(chain, list):
                return [entry for entry in chain if not is_stack(entry)]
            if isinstance(chain, dict):
                return {name: kwargs for name, kwargs in chain.items() if not is_stack(name)}
            return chain

        chains = [value["OutputDataset"].get("after_reduction_transforms") for value in outputs.values()]
        if all(without_stack(chain) == chain for chain in chains):
            return

        predictor["combine"] = "Mean"
        for value in outputs.values():
            output = value["OutputDataset"]
            # The replaced operator's argument block would be a key nothing reads once Mean replaces it.
            if output.get("reduction") != "Mean":
                output.pop(output.get("reduction"), None)
            output["reduction"] = "Mean"
            output["after_reduction_transforms"] = without_stack(output.get("after_reduction_transforms"))

        with open(inference_file_path, "w") as file:
            yaml.dump(data, file)

    def _set_patch_size_and_batch_size(
        self,
        inference_file_path: str,
        patch_size: list[int] | None = None,
        batch_size: int | None = None,
        max_voxels: int | None = None,
    ) -> None:
        """Write the inference ``Patch.patch_size`` / ``max_voxels`` / ``batch_size``, overriding only the values given.

        A single-element ``patch_size`` is broadcast to the config's spatial dimensionality (an isotropic
        cube), so ``--patch-size 192`` works regardless of 2D/3D; a full list is written verbatim.
        """
        if patch_size is None and batch_size is None and max_voxels is None:
            return
        yaml = YAML()
        with open(inference_file_path) as file:
            data = yaml.load(file)

        tmp = data["Predictor"]["Dataset"]
        if patch_size is not None:
            if len(patch_size) == 1:
                existing = tmp.get("Patch", {}).get("patch_size")
                dim = len(existing) if isinstance(existing, list) and len(existing) > 1 else 3
                patch_size = patch_size * dim
            tmp["Patch"]["patch_size"] = patch_size
        if max_voxels is not None:
            tmp["Patch"]["max_voxels"] = max_voxels
        if batch_size is not None:
            tmp["batch_size"] = batch_size

        with open(inference_file_path, "w") as file:
            yaml.dump(data, file)

    def _set_pass_cost(self, prediction_file: str, overrides: list[str] | None = None) -> None:
        """Hand the prediction's ``Patch`` the peak bytes per voxel ``app.json`` declares for it, in tiles where the
        ``mode`` the ``--set`` the run applies leave it is ``tile`` (:func:`pass_cost`, :meth:`_applied`), which KonfAI
        sizes it from when it sets no ``max_voxels``; a value the config sets stays, and one an override sets wins,
        applied after."""
        yaml = YAML()
        with open(prediction_file) as file:
            data = yaml.load(file)

        def patch_of(config: Any) -> Any:
            return ((config.get("Predictor") or {}).get("Dataset") or {}).get("Patch")

        patch = patch_of(data)
        if not isinstance(patch, dict):
            return
        mode = ["Predictor", "Dataset", "Patch", "mode"]
        final = patch_of(_as_written(data, self._applied(overrides), mode, self._parameters)) or {}
        with open(self._download("app.json"), encoding="utf-8") as file:
            costs = pass_cost(json.load(file), final.get("mode", "tile") == "tile")  # DatasetPatch's default mode
        if not costs:
            return
        for device, cost in costs.items():
            patch.setdefault(f"{device}_bytes_per_voxel", cost)
        with open(prediction_file, "w") as file:
            yaml.dump(data, file)

    def _apply_config_overrides(
        self, inference_file_path: str, overrides: list[str] | None, read_model: bool = True
    ) -> None:
        """Apply ``--set NAME=VALUE`` overrides to the resolved prediction config before it runs.

        A bare ``NAME`` is a **model parameter** (the common case): it resolves inside
        ``Predictor.Model.<ClassName>``, so ``--set iterations=300`` tunes the model directly, and a dotted one
        is a nested model parameter (``models.0.layers_mask``). A dotted ``NAME`` that starts at the config root
        (``Predictor.Dataset.batch_size``) is a full path, for any other key. Either way the key must exist, in the config or, inside the model block, among what the model
        declares there (an argument of its class, a field of a ``models`` entry: a preset lists what it sets, not
        every knob its model takes), so a typo raises here instead of silently adding a dead key; a value the
        declared type refuses (a choice, a type, a range) raises here too, not once the run has started. ``VALUE``
        is parsed as YAML: ``300`` is an int, ``2.0`` a float, ``true`` a bool, ``[1, 2, 3]`` a list, and ``L1`` a
        string (KonfAI's literal ``None`` string is preserved); a digit string with leading zeros given to a string
        key stays that string (``layers_mask=01``). This is the generic override the UI (SlicerKonfAI) drives to
        tune a preset; :func:`apply_overrides` resolves it. ``read_model=False`` never imports the model's class:
        every key must then be in the config, and its value is not checked against a declared type.
        """
        overrides = self._applied(overrides)
        if not overrides:
            return
        yaml = YAML()
        with open(inference_file_path) as file:
            data = yaml.load(file)
        apply_overrides(
            data,
            overrides,
            self._model_class if read_model else (lambda config: None),
            self._parameters,
            self._stage_class if read_model else (lambda key: None),
        )
        with open(inference_file_path, "w") as file:
            yaml.dump(data, file)

    def _user_presets_file(self) -> Path | None:
        """Where the user keeps their own presets of this app; None when they go in its own ``app.json``."""
        return None

    def get_revision(self) -> str | None:
        """The revision of the app's files a run reads: a Hugging Face commit, None for a local folder."""
        return None

    def _applied(self, overrides: list[str] | None) -> list[str]:
        """The ``--set`` a run applies: the preset's, then the run's own ``overrides``."""
        return [*(self._preset.overrides if self._preset else ()), *(overrides or [])]

    def record(self, overrides: list[str] | None) -> dict[str, Any]:
        """What a run of this app ran: the app, its revision, its preset and every ``--set`` it applied, in order
        (the preset's, then the run's own)."""
        applied = self._applied(overrides)
        return {
            "app": self.get_name(),
            "revision": self.get_revision(),
            "preset": self._preset.name if self._preset else None,
            "set": applied,
        }

    def get_presets(self) -> dict[str, Preset]:
        """The app's published presets (its ``app.json``) and the user's own (:func:`user_presets_file`). A name in
        both is refused: a preset of one's own never hides a published one."""
        return merge_presets(self._published_presets, self._user_presets_file(), self.get_name())

    def use_preset(self, name: str | None, read_model: bool = True) -> None:
        """Choose preset ``name`` (None for the base config), refused here if its overrides do not resolve against the
        app's config: a preset that no longer fits its app fails when it is chosen, not halfway through a run.
        ``read_model=False`` only refuses the paths a preset may not set, importing no model code."""
        presets = self.get_presets() if name is not None else {}
        if name in presets:  # an unknown name is the base class's refusal, with the app's presets
            self._check(presets[name].overrides, f"preset '{name}'", read_model)
        super().use_preset(name)

    def _check(self, overrides: tuple[str, ...] | list[str], what: str, read_model: bool = True) -> None:
        """Apply ``overrides`` to a copy of the app's config, the refusal naming ``what``; ``read_model=False`` only
        refuses the paths a preset may not set."""
        filenames = self._all_repo_filenames()
        config_filename = self._find_repo_filename("Prediction.yml", filenames)
        if config_filename is None or not overrides:
            return
        with open(self._download(config_filename), encoding="utf-8") as file:
            data = YAML().load(file)
        root = "Predictor" if (data or {}).get("Predictor") else "Trainer"
        for override in overrides:
            try:
                name, _, keys = _override_keys(override, data, self._parameters)
            except AppRepositoryError:
                # A model parameter before an earlier override makes the model's block: no path a preset may not set.
                # The ordered writer below resolves it, or refuses it, in its turn.
                continue
            # the root itself (Predictor.={...}) replaces the seed, the data and the outputs with the rest
            if keys[:1] == [root] and (len(keys) == 1 or keys[1] in ("manual_seed", "Dataset", "outputs_dataset")):
                raise AppRepositoryError(
                    f"The {what} of app '{self.get_name()}' sets '{name}': a preset sets the method's parameters, "
                    "never the seed, the data or the outputs.",
                    "Pass it as --set on the run instead.",
                )
        if not read_model:
            return
        try:
            apply_overrides(
                data,
                list(overrides),
                lambda config: self._model_class(config, filenames),
                self._parameters,
                functools.partial(self._stage_class, filenames=filenames),
            )
        except AppRepositoryError as error:
            raise AppRepositoryError(f"The {what} of app '{self.get_name()}' does not apply: {error}") from error

    def save_preset(self, name: str, description: str, overrides: list[str], tiles: bool = True) -> Path:
        """Keep ``overrides`` as preset ``name`` of this app and return the file written: the user's presets file for
        an app of the Hugging Face cache, which is not theirs to edit, else the app's own ``app.json``.

        A preset is flat: ``overrides`` are relative to the base config, so a preset made from another one carries
        that one's overrides first (``--from``), and its ``tiles``. A name set twice keeps its last value, once.
        """
        if not PRESET_NAME.fullmatch(name):
            raise AppRepositoryError(f"'{name}' is not a preset name: letters, digits, '_' and '-'.")
        own_file = self._user_presets_file()
        if own_file is not None and name in self._published_presets:
            raise AppRepositoryError(
                f"App '{self.get_name()}' publishes a preset '{name}' already.", "Save yours under another name."
            )
        last = {override.partition("=")[0].strip(): override for override in overrides}
        preset = Preset(name, description, tuple(last.values()), tiles)
        self._check(preset.overrides, f"preset '{name}'")
        if own_file is not None:
            write_preset(own_file, preset)
            return own_file
        app_json = self._download("app.json")
        write_preset(app_json, preset, key="presets")
        self._published_presets = {**self._published_presets, name: preset}
        return app_json

    def get_parameters(self, prediction_file: str = "Prediction.yml") -> dict[str, Any]:
        """The model's configurable parameters + their constraints: the single reader a UI needs.

        Returns ``{"values": <nested dict>, "constraints": <parallel sparse dict>}``. ``values`` is the model
        block of the resolved config (scalars / lists / nested dicts / dict-of-objects) minus structural
        wiring: a clean tree the CLI edits directly via ``--set``. ``constraints`` is read from the model's
        TYPES: ``Literal`` / ``Annotated[.., Choices]`` -> ``{"choices"}`` (a ``Choices`` resolver is run by
        the app, so nothing is fetched here), ``Annotated[.., Range]`` -> ``{"min","max"}``. It mirrors
        ``values``; ``"*"`` holds the per-entry constraints of a ``dict[str, <@config>]``. Interpreting the
        structure (widgets, add/remove) is the UI's job; the meaning of any field is never assumed here. The keys
        app.json's ``parameters`` declares outside the model block follow, by name, constrained by their stage's types.
        """
        filenames = self._all_repo_filenames()
        config_filename = self._find_repo_filename(prediction_file, filenames)
        if config_filename is None:
            return {"values": {}, "constraints": {}}
        with open(self._download(config_filename), encoding="utf-8") as file:
            data = YAML().load(file)
        stage_class = functools.partial(self._stage_class, filenames=filenames)
        if self._preset is not None:  # the values the run starts from: a UI compares its edits against these
            apply_overrides(
                data,
                list(self._preset.overrides),
                lambda config: self._model_class(config, filenames),
                self._parameters,
                stage_class,
            )
        _, params = self._model_param_block(data)
        structural = {"outputs_criterions", "optimizer", "schedulers", "engine", "parameter_maps", "classpath"}
        values = {name: _plain(value) for name, value in (params or {}).items() if name not in structural}

        constraints: dict[str, Any] = {}
        model_class = self._model_class(data, filenames)
        if model_class is not None:
            try:
                constraints = _constraints_of_class(model_class)
            except Exception:  # constraints are an optional UI hint: a load/inspect failure just omits them
                constraints = {}
            # The model's other arguments, at their defaults: --set reaches them as it reaches the listed ones.
            for name, default in _declared_defaults(model_class).items():
                if name not in structural and name not in values:
                    values[name] = default
        for name, path in self._parameters.items():
            value, annotation = _declared_parameter(data, name, path, model_class, stage_class)
            values[name] = _plain(value)
            try:
                constraint = _constraint_of_annotation(annotation)
            except Exception:  # an optional UI hint, as the model's: a failing Choices resolver omits it
                constraint = None
            if constraint:
                constraints[name] = constraint
        return {"values": values, "constraints": constraints}

    def _stage_class(self, key: str, filenames: list[str] | None = None) -> type | None:
        """The class a chain key names as the chain resolves it (``Clip``, ``Clip#2``, ``model:Crop`` from the app's
        ``model.py``); None when it names none or does not import."""
        from konfai.utils.utils import get_module

        try:
            if ":" not in key:
                module, name = get_module(key, "konfai.data.transform")
                return getattr(module, name, None)
            stem, name = key.split("#", 1)[0].split(":", 1)
            return self._import_model_class(stem, name, self._all_repo_filenames() if filenames is None else filenames)
        except Exception:
            return None

    def _model_class(self, data: Any, filenames: list[str] | None = None) -> type | None:
        """The class a config's model ``classpath`` names, imported without instantiating it; None when the
        config names none or it does not import (then only the config's own keys are known)."""
        root = ((data or {}).get("Predictor") or (data or {}).get("Trainer")) or {}
        model = (root or {}).get("Model") or {}
        classpath = model.get("classpath") if isinstance(model, dict) else None
        if not isinstance(classpath, str) or ":" not in classpath:
            return None
        stem, class_name = (part.strip() for part in classpath.split(":", 1))
        try:
            return self._import_model_class(
                stem, class_name, self._all_repo_filenames() if filenames is None else filenames
            )
        except Exception:
            return None

    def _import_model_class(self, module_stem: str, class_name: str, filenames: list[str]) -> type:
        """Import the app's model module (the ``classpath`` stem) and return the CLASS without instantiating
        it: only its typed signature is read.

        The stem is either a bundle-local ``.py`` file (``model:MyNet`` -> ``model.py`` next to the config, the
        bundle dir on ``sys.path`` so its sibling imports load) OR an installed package module
        (``impact_reg_konfai.models.convexadam:RegistrationNet``), which the app's requirements provide and
        which is imported normally. The latter is why a preset that keeps only config + weights still exposes
        its parameters' constraints/descriptions.
        """
        bundle_file = self._find_repo_filename(f"{module_stem}.py", filenames)
        if bundle_file is None:
            return getattr(importlib.import_module(module_stem), class_name)
        path = Path(self._download(bundle_file))
        sys.path.insert(0, str(path.parent))
        try:
            spec = importlib.util.spec_from_file_location(f"_konfai_app_model_{module_stem}", path)
            if spec is None or spec.loader is None:
                raise AppRepositoryError(f"Cannot load module '{module_stem}' from '{path}'.")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return getattr(module, class_name)
        finally:
            if str(path.parent) in sys.path:
                sys.path.remove(str(path.parent))

    @staticmethod
    def _model_param_block(data: Any) -> tuple[str | None, Any]:
        """Return ``(class_name, params_mapping)`` for ``<Root>.Model.<ClassName>``, or ``(None, None)``.

        The model's constructor arguments live under a single ``<ClassName>`` mapping next to ``classpath``;
        this is both the source of the tunable list and the target a bare ``--set NAME=VALUE`` resolves into.
        ``<Root>`` is ``Predictor`` for a prediction config and ``Trainer`` for a training config, so the same
        bare-name override resolves whether the app is being run or fine-tuned.
        """
        root = ((data or {}).get("Predictor") or (data or {}).get("Trainer")) or {}
        model = (root or {}).get("Model") or {}
        for key, value in model.items():
            if key != "classpath" and isinstance(value, dict):
                return key, value
        return None, None

    def save_default_parameters(self, overrides: list[str] | None, prediction_file: str = "Prediction.yml") -> None:
        """Persist ``--set`` overrides into the app config so they become its defaults for the next run.

        Only local-directory apps support this (their config file is edited in place). An app resolved from a
        shared source such as the Hugging Face cache raises, because edits there are overwritten on refresh
        and shared across every user of the cache: copy it into a local folder to keep tuned defaults.
        """
        raise AppRepositoryError(
            f"Saving parameters as defaults is only supported for local-directory apps. App '{self._app_name}' "
            "is resolved from a shared source (e.g. the Hugging Face cache), where edits are not durable: "
            "copy it into a local folder and run against that to keep tuned defaults."
        )

    def export_app(
        self,
        path: Path,
        display_name: str | None = None,
        config_overrides: list[str] | None = None,
        prediction_file: str = "Prediction.yml",
        read_model: bool = True,
        checkpoints: list[str] | None = None,
    ) -> None:
        """Materialise this app into the local folder ``path`` as a self-contained, editable copy.

        Every app file (config, code, checkpoints, ``app.json``, ``requirements.txt``) is copied into
        ``path``, so it can be reopened as a :class:`LocalAppRepositoryFromDirectory`. With
        ``config_overrides`` the tuned ``--set`` values are written into the copied ``prediction_file`` so the
        new local app runs with them as its defaults: the inference-side "save as a local app" that mirrors
        :meth:`install_fine_tune`. ``display_name`` renames the copy in ``app.json``. ``read_model=False`` applies
        the overrides without importing the app's model class (:meth:`_apply_config_overrides`). ``checkpoints``
        keeps the copy to what a run of those weights reads: the app's files, and of its weights those named.
        """
        filenames = self._all_repo_filenames()
        if not is_app_repo(filenames):
            raise AppRepositoryError(f"'{self._app_name}' is not a valid KonfAI app (no app.json); cannot export.")
        if checkpoints is not None:

            def stem(name: str) -> str:
                return next((name.removesuffix(suffix) for suffix in WEIGHTS if name.endswith(suffix)), name)

            named = {stem(PurePosixPath(name).as_posix()) for name in checkpoints}  # ./fold_0 is fold_0
            filenames = [f for f in filenames if _fetched_with_the_app(f) or (f.endswith(WEIGHTS) and stem(f) in named)]
        path.mkdir(parents=True, exist_ok=True)
        root = path.resolve()
        for filename in filenames:
            # A bundle filename is untrusted (HF tree / app.json); refuse one that escapes the export dir.
            dest = (path / filename).resolve()
            if dest != root and root not in dest.parents:
                raise AppRepositoryError(f"App file '{filename}' escapes the export directory; refusing to copy.")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._download(filename), dest)

        tuned = bool(config_overrides) or self._preset is not None
        if tuned:
            config = path / prediction_file
            if not config.is_file():
                raise AppRepositoryError(f"Cannot apply tuned defaults: '{prediction_file}' not found in the export.")
            self._apply_config_overrides(str(config), config_overrides, read_model)
        if display_name is not None or tuned:
            metadata_file = path / "app.json"
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if display_name is not None:
                metadata["display_name"] = display_name
            if tuned:
                # The copy's base config is now this preset and these overrides: the presets it published were
                # relative to the old base, so they do not travel with it.
                metadata.pop("presets", None)
            metadata_file.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    def download_bundle(
        self,
        path: Path,
        display_name: str | None = None,
        config_overrides: list[str] | None = None,
        prediction_file: str = "Prediction.yml",
    ) -> list[str]:
        """Copy the whole app into ``path`` (via ``export_app``) and pip-install its requirements. The
        install is the caller-gated trust boundary. Returns the copied filenames."""
        self.export_app(
            path,
            display_name=display_name,
            config_overrides=config_overrides,
            prediction_file=prediction_file,
        )
        filenames = self._get_filenames()
        self._install_requirements(filenames)
        return filenames

    @abstractmethod
    def _get_filenames(self) -> list[str]:
        raise NotImplementedError()

    def _refreshed_filenames(self) -> list[str] | None:
        """A freshly fetched full listing from the backing remote, or None when there is none.

        A directory-backed app has nothing to refresh; the Hugging Face repository overrides this
        with a Hub tree call, so an asset missing from the lazily populated local snapshot can still
        be found and downloaded.
        """
        return None

    @abstractmethod
    def _download(self, filename: str) -> Path:
        raise NotImplementedError()

    def _all_repo_filenames(self) -> list[str]:
        """The complete app file list.

        For a Hugging Face repo the local snapshot is populated lazily (one file per ``hf_hub_download``),
        so a snapshot-derived listing can omit bundle assets not pulled yet (e.g. elastix parameter maps).
        Refresh it from the Hub tree once (a lightweight metadata call, no file transfer), so every asset
        is known; the per-file downloads still hit the local cache, and it falls back to the local snapshot
        when offline.
        """
        filenames = self._get_filenames()
        try:
            filenames = self._refreshed_filenames() or filenames
        except AppRepositoryError:
            pass
        return filenames

    def has_capabilities(self) -> tuple[bool, bool, bool]:
        filenames = self._get_filenames()
        inference_support = len(self.get_inputs()) > 0
        evaluation_support = len(self.get_evaluations_inputs()) > 0
        uncertainty_support = self._find_repo_filename("Uncertainty.yml", filenames) is not None
        return inference_support, evaluation_support, uncertainty_support

    def is_finetunable(self) -> bool:
        """True when the app bundles a root-level train ``Config.yml`` (the exact path the default
        ``install_fine_tune`` invocation resolves (``path / config_file``)), so a Prediction-only
        inference app reports False. Root-level membership on purpose: a nested ``x/Config.yml`` would
        match the basename fallback but fail fine-tune's flat lookup. Best-effort on error."""
        try:
            return "Config.yml" in self._get_filenames()
        except Exception:
            return False

    def download_config_file(self) -> list[Path]:
        filenames = self._get_filenames()
        files_path: list[Path] = []
        for filename in filenames:
            if _fetched_with_the_app(filename):
                files_path.append(self._download(filename))
        return files_path

    def download_inference(
        self,
        number_of_model: int,
        name_of_models: list[str],
        prediction_file: str,
    ) -> tuple[list[Path], Path, list[tuple[str, Path]]]:
        filenames = self._all_repo_filenames()
        models_path: list[Path] = []
        codes_path: list[tuple[str, Path]] = []

        inference_file_path = self._download(self._require_repo_filename(prediction_file, filenames))
        available_models = _weight_files(filenames)
        if len(name_of_models):
            if any(self._find_repo_filename(name, filenames, suffix=WEIGHTS) is None for name in name_of_models):
                filenames = self._refreshed_filenames() or filenames
            for name in name_of_models:
                models_path.append(self._download(self._require_repo_filename(name, filenames, suffix=WEIGHTS)))
        elif self._checkpoints_name:
            # The manifest is authoritative for the default: a repackaged bundle can still hold the
            # previous export's checkpoint beside the declared one, and enumeration picked it up.
            declared = [str(name) for name in self._checkpoints_name]
            if any(self._find_repo_filename(name, filenames, suffix=WEIGHTS) is None for name in declared):
                filenames = self._refreshed_filenames() or filenames
            if len(declared) < number_of_model:
                raise AppRepositoryError(
                    f"Expected {number_of_model} model files, but app.json declares {len(declared)}: {declared}."
                )
            for name in declared[:number_of_model]:
                models_path.append(self._download(self._require_repo_filename(name, filenames, suffix=WEIGHTS)))
        else:
            # app.json declares no models: every weight file the repository holds, in listing order, up to the
            # count asked; a weightless app ("models": []) asks for none.
            models_to_download = available_models
            remote_filenames = self._refreshed_filenames() if len(available_models) < number_of_model else None
            if remote_filenames is not None:
                # One entry per model across both listings: a local CV_0.pt and a remote CV_0.safetensors are one.
                merged = list(dict.fromkeys(available_models + _weight_files(remote_filenames)))
                models_to_download = _weight_files(merged)
                filenames = remote_filenames
            if len(models_to_download) < number_of_model:
                raise AppRepositoryError(
                    f"Expected {number_of_model} model files (.safetensors or .pt), but found "
                    f"{len(models_to_download)} in the repository."
                )
            for name in models_to_download[:number_of_model]:
                models_path.append(self._download(name))

        # Make every bundle asset (custom .py, elastix parameter maps, lookup tables, …) available in
        # the run workspace, as documented ("files can live in the app directory and will be available
        # at runtime"). Model weights (.safetensors, .pt) are handled separately via ``models_path``, and the
        # files app.json declares under "portable_assets" (an ONNX export and its manifest) are KonfAI
        # Edge's: the native path does not copy them. A bundle that declares none keeps
        # the inclusive contract, since its assets' consumers are unknown.
        portable = set(self._portable_assets)
        for filename in filenames:
            if _fetched_with_the_app(filename) and filename not in portable:
                codes_path.append((filename, self._download(filename)))

        self._install_requirements(filenames)

        return models_path, inference_file_path, codes_path

    def install_requirements(self) -> None:
        """Install the app's requirements as resolving it does (``_install_requirements``), for a caller that runs
        the app's code in its own process rather than through an inference."""
        self._install_requirements(self._all_repo_filenames())

    def _install_requirements(self, filenames: list[str]) -> None:
        """Install missing/outdated packages listed in the app's requirements.txt, and those its ``app.json`` lists
        under ``requirements_no_deps`` without their dependencies (a package whose own pins cannot be met, such as a
        SimpleITK version without a wheel for this Python; requirements.txt then lists what it needs).

        Runs on every local app resolution: resolving an app pip-installs the extra dependencies
        its custom code needs (the documented trust model: only resolve apps you trust). Set
        ``KONFAI_APPS_INSTALL_REQUIREMENTS=0`` to opt out (offline / CI / reproducible
        environments). Only missing or version-mismatched packages are installed, so repeat runs
        are a no-op. Core packages (torch, konfai, …) are never installed or altered: a line naming
        one is skipped, and pip is given a constraints file pinning each installed one at its
        version, so a requirement whose own dependencies would move it (itk-impact pins
        ``torch==2.12.*`` for its C++ ABI) fails with the conflict named instead of replacing the
        torch the process already imported. Other transitive dependencies are not policed. Lines
        that are not PEP 508 requirements (``-r``, ``--extra-index-url``, ``git+https``…) are skipped.
        """
        if os.environ.get("KONFAI_APPS_INSTALL_REQUIREMENTS", "1").strip().lower() in {"0", "false", "no"}:
            return
        required_lines: list[str] = []
        requirements_filename = self._find_repo_filename("requirements.txt", filenames)
        if requirements_filename is not None:
            with open(self._download(requirements_filename), encoding="utf-8") as file:
                # pip's comment rule: '#' at the start of a line or after whitespace.
                required_lines = [line for line in (re.sub(r"(^|\s+)#.*$", "", raw).strip() for raw in file) if line]
        with open(self._download("app.json"), encoding="utf-8") as file:
            no_deps = [str(line) for line in json.load(file).get("requirements_no_deps", [])]
        # Compare PEP 503 canonical names throughout: pip resolves 'konfai_apps' and 'Konfai.Apps' to the
        # same project as 'konfai-apps', so a plain .lower() would let those spellings past the guard.
        protected = {
            canonicalize_name(name) for name in ("torch", "torchvision", "torchaudio", "konfai", "konfai-apps")
        }
        installed = {
            canonicalize_name(dist.metadata["Name"]): dist.version
            for dist in importlib.metadata.distributions()
            if dist.metadata["Name"]
        }

        def missing_or_outdated(lines: list[str]) -> list[str]:
            found = []
            for line in lines:
                try:
                    req = Requirement(line)
                except InvalidRequirement:
                    continue
                name = canonicalize_name(req.name)
                if name in protected:
                    print(f"[KonfAI-Apps] Skipping protected requirement '{line}'.")
                    continue
                version = installed.get(name)
                if version is None or (req.specifier and not req.specifier.contains(version, prereleases=True)):
                    found.append(line)
            return found

        pins = [f"{name}=={installed[name]}" for name in sorted(protected) if name in installed]
        for lines, flags in ((required_lines, []), (no_deps, ["--no-deps"])):
            to_install = missing_or_outdated(lines)
            if to_install:
                self._pip_install(to_install, flags, pins)

    @staticmethod
    def _pip_install(requirements: list[str], flags: list[str], pins: list[str]) -> None:
        """``pip install`` ``requirements`` with ``flags``, the core packages held at ``pins``."""
        with tempfile.TemporaryDirectory() as directory:
            constraints = Path(directory) / "constraints.txt"
            constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")
            installer = _installer()
            command = [*installer, *flags, "-c", str(constraints), *requirements]
            # pip's report is echoed as it comes, and kept: the lines that name a conflict go in the error.
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as pip:  # nosec B603
                report = []
                for line in pip.stdout or []:
                    print(line, end="", flush=True)
                    report.append(line.strip())
        if pip.returncode:
            conflict = list(dict.fromkeys(line for line in report if " depends on " in line or "(constraint)" in line))
            name = "pip" if installer[0] == sys.executable else "uv pip"
            raise AppRepositoryError(
                f"Failed to install {', '.join(requirements)}"
                + (f": {'; '.join(conflict)}." if conflict else f" ({name} exited with {pip.returncode}).")
                + f" An app's requirements never replace the installed {', '.join(pins) or 'core packages'}.",
                "Install versions of these core packages that the app's requirements accept, or set"
                " KONFAI_APPS_INSTALL_REQUIREMENTS=0 and install them yourself.",
            )

    def download_app(self) -> list[tuple[str, Path]]:
        filenames = self._get_filenames()
        files_path: list[tuple[str, Path]] = []
        for filename in filenames:
            files_path.append((filename, self._download(filename)))
            print(f"[KonfAI-Apps] {filename} is ready.")
        return files_path

    def download_all(self, force_update: bool) -> None:
        """Every file of this app and of the apps it needs, recursively (refreshed from the Hub with
        ``force_update``), each with the ``model_files`` its app.json lists and its requirements installed: all an
        inference reads, so that it then runs with no network."""
        apps, downloaded = [self], {self.get_name()}
        while apps:
            app = apps.pop()
            filenames = app._all_repo_filenames()
            for filename in filenames:
                app._download(filename)
                print(f"[KonfAI-Apps] {filename} is ready.")
            for model in json.loads(app._download("app.json").read_text(encoding="utf-8")).get("model_files", []):
                name = f"{model['repo_id']}:{model['filename']}"
                try:
                    hf_hub_download(model["repo_id"], model["filename"], revision=model.get("revision"))  # nosec B615
                except Exception as exc:
                    raise AppRepositoryError(
                        f"Failed to download the model file '{name}' of '{app.get_name()}': {exc}", _HUB_ACCESS_HINT
                    ) from exc
                print(f"[KonfAI-Apps] {name} is ready.")
            app._install_requirements(filenames)
            for app_id in app.get_needs().values():
                if app_id not in downloaded:  # a cycle of needs, which running refuses, is downloaded once
                    downloaded.add(app_id)
                    needed = get_app_repository_info(app_id, force_update)
                    if isinstance(needed, LocalAppRepository):
                        apps.append(needed)

    def download_evaluation(self, evaluation_file: str) -> tuple[Path, list[tuple[str, Path]]]:
        filenames = self._all_repo_filenames()
        codes_path: list[tuple[str, Path]] = []
        config_filename = self._require_repo_filename(evaluation_file, filenames)
        evaluation_file_path = self._download(config_filename)
        for filename in filenames:
            if filename != config_filename and _fetched_with_the_app(filename):
                codes_path.append((filename, self._download(filename)))
        self._install_requirements(filenames)
        return evaluation_file_path, codes_path

    def download_uncertainty(self, uncertainty_file: str) -> tuple[Path, list[tuple[str, Path]]]:
        filenames = self._all_repo_filenames()
        codes_path: list[tuple[str, Path]] = []
        config_filename = self._require_repo_filename(uncertainty_file, filenames)
        uncertainty_file_path = self._download(config_filename)
        for filename in filenames:
            if filename != config_filename and _fetched_with_the_app(filename):
                codes_path.append((filename, self._download(filename)))
        self._install_requirements(filenames)
        return uncertainty_file_path, codes_path

    def install_inference(
        self,
        number_of_augmentation: int,
        number_of_model: int,
        name_of_models: list[str],
        number_of_mc_dropout: int,
        uncertainty: bool,
        prediction_file: str,
        forced_patch_size: list[int] | None = None,
        forced_max_voxels: int | None = None,
        forced_batch_size: int | None = None,
        config_overrides: list[str] | None = None,
    ) -> list[Path]:
        if number_of_mc_dropout:
            raise AppRepositoryError(
                f"Monte Carlo dropout ({number_of_mc_dropout} samples) is not implemented: it would change nothing.",
                "Use test-time augmentation (--tta) or an ensemble of checkpoints for an uncertainty.",
            )
        if len(name_of_models) == 0 and number_of_model == 0:
            number_of_model = len(self._checkpoints_name)

        source_config = prediction_file
        if uncertainty and prediction_file == "Prediction.yml":
            alternate = "Prediction_uncertainty.yml"
            if self._find_repo_filename(alternate, self._all_repo_filenames()) is not None:
                source_config = alternate
        models_path, inference_file_path, codes_path = self.download_inference(
            number_of_model, name_of_models, source_config
        )
        # Copy every bundle asset into the workspace first, then write (and tweak) the prediction config
        # last so its modifications are never clobbered by a raw copy of the same file.
        for repo_filename, code_path in codes_path:
            dest = Path(repo_filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(code_path, dest)

        shutil.copy2(inference_file_path, prediction_file)
        self._set_number_of_augmentation(prediction_file, number_of_augmentation)
        if not uncertainty:
            self._disable_uncertainty(prediction_file)
        # An explicit patch or batch wins; otherwise the app's config decides (``batch_size: 0`` there
        # measures the batch on the GPU).
        self._set_patch_size_and_batch_size(prediction_file, forced_patch_size, forced_batch_size, forced_max_voxels)
        self._set_pass_cost(prediction_file, config_overrides)
        # Applied last, after the patch/batch override, so an explicit --set always wins.
        self._apply_config_overrides(prediction_file, config_overrides)

        return models_path

    def install_evaluation(self, evaluation_file: str) -> None:
        evaluation_file_path, codes_path = self.download_evaluation(evaluation_file)
        for repo_filename, code_path in codes_path:
            dest = Path(repo_filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(code_path, dest)
        shutil.copy2(evaluation_file_path, evaluation_file)

    def install_uncertainty(self, uncertainty_file: str) -> None:
        uncertainty_file_path, codes_path = self.download_uncertainty(uncertainty_file)
        for repo_filename, code_path in codes_path:
            dest = Path(repo_filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(code_path, dest)
        shutil.copy2(uncertainty_file_path, uncertainty_file)

    def _resolve_fine_tune_models(self, filenames: list[str], name_of_models: list[str]) -> list[tuple[str, Path]]:
        """
        Resolve the checkpoint(s) to fine-tune into ``(basename, source_path)`` pairs.

        Each name of ``name_of_models`` is resolved to a ``.safetensors`` file, else a ``.pt``; with none, the first weights
        ``app.json`` declares are, and only an app.json that declares none falls back to the first available
        weights. Missing files trigger a Hugging Face refresh, mirroring :meth:`download_inference`.
        """
        if not name_of_models and self._checkpoints_name:
            name_of_models = [str(self._checkpoints_name[0])]
        if name_of_models:
            if any(self._find_repo_filename(name, filenames, suffix=WEIGHTS) is None for name in name_of_models):
                filenames = self._refreshed_filenames() or filenames
            selected = [self._require_repo_filename(name, filenames, suffix=WEIGHTS) for name in name_of_models]
        else:
            available = sorted(_weight_files(filenames))
            if not available:
                filenames = self._refreshed_filenames() or filenames
                available = sorted(_weight_files(filenames))
            if not available:
                raise AppRepositoryError(
                    f"No weights (.safetensors or .pt) found to fine-tune in app '{self._app_name}'."
                )
            selected = [available[0]]

        return [(PurePosixPath(repo_name).name, self._download(repo_name)) for repo_name in selected]

    def install_fine_tune(
        self,
        config_file: str,
        path: Path,
        display_name: str,
        epochs: int,
        it_validation: int | None,
        name_of_models: list[str],
        overrides: list[str] | None = None,
        batch_size: int | None = None,
    ) -> list[tuple[str, Path]]:
        """
        Install the app assets needed for fine-tuning and resolve the selected checkpoint(s).

        Shared assets (config, code, ``app.json``, ``requirements.txt``) are installed into
        ``path``; ``app.json`` is rewritten with the new ``display_name`` and a ``models`` list
        limited to the selected checkpoints, and the training config's ``epochs``/``it_validation``
        (and ``batch_size``, when given) are updated. ``overrides`` are ``--set NAME=VALUE`` model/config
        tweaks baked into the training config before training (same syntax as
        :meth:`_apply_config_overrides`). Only the selected weights are downloaded. Returns
        ``(basename, source_path)`` pairs for the checkpoints to fine-tune.
        """
        # Refused before anything is installed: a zero or negative value would be written into the
        # training config and only fail once the trainer builds its DataLoader.
        if batch_size is not None and batch_size <= 0:
            raise AppRepositoryError(f"batch_size must be a positive integer, got {batch_size}.")
        filenames = self._get_filenames()
        models = self._resolve_fine_tune_models(filenames, name_of_models)

        for filename in filenames:
            if filename.endswith(WEIGHTS):
                continue
            dest = path / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self._download(filename), dest)

        self._install_requirements(filenames)

        metadata_file = path / "app.json"
        config_file_path = path / config_file
        if not metadata_file.exists():
            raise ConfigError(
                f"Metadata file not found: '{metadata_file}'.",
                "Ensure the metadata file exists and the provided path is correct.",
            )

        with open(metadata_file, encoding="utf-8") as file:
            app_repository_metadata = json.load(file)

        app_repository_metadata["display_name"] = display_name
        app_repository_metadata["models"] = [basename for basename, _ in models]
        if self._needs:  # the tuned app lives elsewhere: name the apps this one needs where they are
            app_repository_metadata["needs"] = self.get_needs()

        with open(metadata_file, "w", encoding="utf-8") as file:
            json.dump(app_repository_metadata, file, indent=2, ensure_ascii=False)

        if not Path(config_file_path).exists():
            raise ConfigError(
                f"Configuration file not found: '{config_file_path}'.",
                "Ensure the configuration file exists and the provided path is correct.",
            )

        yaml = YAML()
        with open(config_file_path) as file:
            data = yaml.load(file)
            data["Trainer"]["epochs"] = epochs
            data["Trainer"]["it_validation"] = it_validation

        with open(config_file_path, "w") as file:
            yaml.dump(data, file)

        # A first-class knob is sugar over --set: one path writes config keys, one refusal explains a
        # key that is not there. Applied after the epochs/it_validation rewrite so both land in the
        # same training config the fine-tune then trains on.
        knobs = [f"{_TRAINING_KNOBS['batch_size']}={batch_size}"] if batch_size is not None else []
        self._apply_config_overrides(str(config_file_path), knobs + list(overrides or []))

        return models


class LocalAppRepositoryFromDirectory(LocalAppRepository):
    """KonfAI app repository loaded from a local folder."""

    def __init__(self, app_directory: Path, app_name: str):
        # Absolute: a fine-tuned app records its siblings' paths (``needs``) and is opened from anywhere.
        self._app_directory = app_directory.absolute()
        super().__init__(app_name)

    @staticmethod
    def get_filenames(app_directory: Path, app_name: str) -> list[str]:
        root = app_directory / app_name
        return sorted([path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()])

    def _get_filenames(self) -> list[str]:
        return LocalAppRepositoryFromDirectory.get_filenames(self._app_directory, self._app_name)

    def _download(self, filename: str) -> Path:
        return self._app_directory / self._app_name / filename

    def get_name(self) -> str:
        return str(self._app_directory / self._app_name)

    def _sibling(self, app_name: str) -> str:
        return str(self._app_directory / app_name)

    def save_default_parameters(self, overrides: list[str] | None, prediction_file: str = "Prediction.yml") -> None:
        """Edit the app-folder config in place so the tuned ``--set`` values become its defaults.

        The config file lives in the app directory, so applying the overrides to it persists them: the next
        run of this local app uses the tuned values as its defaults. ``overrides`` use the same
        ``PATH=VALUE`` syntax as ``--set`` / :meth:`_apply_config_overrides`.
        """
        if not overrides:
            return
        config = self._app_directory / self._app_name / prediction_file
        if not config.is_file():
            raise AppRepositoryError(f"Cannot save defaults: '{prediction_file}' not found in app '{self._app_name}'.")
        preset, self._preset = self._preset, None  # the base config's defaults: the chosen preset is not baked in
        try:
            self._apply_config_overrides(str(config), overrides)
        finally:
            self._preset = preset


@functools.cache
def _release_tag(repo_id: str) -> str | None:
    """The bundle revision published for this konfai-apps, decided once per process: ``v<version>`` when this is
    a release and ``repo_id`` carries that tag (downloaded already, or listed by the Hub), else ``None``
    (``main``). A development build and an unreachable Hub take ``main``."""
    try:
        version = Version(importlib.metadata.version("konfai-apps"))
    except (importlib.metadata.PackageNotFoundError, InvalidVersion):
        return None
    if version.is_devrelease or version.local:
        return None
    tag = f"v{version}"
    if (Path(constants.HF_HUB_CACHE) / _cache_name(repo_id) / "refs" / tag).is_file():
        return tag
    if constants.HF_HUB_OFFLINE:
        return None
    try:
        return tag if any(ref.name == tag for ref in HfApi().list_repo_refs(repo_id).tags) else None
    except Exception:
        return None


class LocalAppRepositoryFromHF(LocalAppRepository):
    """KonfAI app repository backed by a Hugging Face model repository."""

    def __init__(self, repo_id: str, app_name: str, force_update: bool):
        self._repo_id = repo_id
        self._force_update = force_update
        super().__init__(app_name)

    def _user_presets_file(self) -> Path | None:
        return user_presets_file(self._repo_id.partition("@")[0], self._app_name)

    def get_revision(self) -> str | None:
        # .../snapshots/<commit>/<app>/app.json in the hub cache, counted from the file: the cache's own path may hold
        # a folder named snapshots too
        snapshot = Path(self._download("app.json")).parents[len(PurePosixPath(self._app_name).parts)]
        if snapshot.parent.name == "snapshots":
            return snapshot.name
        return split_repo_reference(self._repo_id)[1]

    @staticmethod
    def _list_repo_tree(repo_id: str, app_name: str, recursive: bool = False) -> list[Any]:
        base_repo_id, revision = split_repo_reference(repo_id)
        api = HfApi()
        return list(
            api.list_repo_tree(
                repo_id=base_repo_id,
                path_in_repo=app_name,
                recursive=recursive,
                revision=revision,
                repo_type="model",
            )
        )

    @staticmethod
    def _get_sync_patterns(repo_id: str, app_name: str, requested_filename: str) -> list[str]:
        requested_path = PurePosixPath(requested_filename)
        sync_patterns: set[str] = {requested_path.as_posix()}

        for entry in LocalAppRepositoryFromHF._list_repo_tree(repo_id, app_name, recursive=True):
            if isinstance(entry, RepoFolder):
                continue
            entry_path = PurePosixPath(entry.path)
            if _fetched_with_the_app(entry_path.relative_to(app_name).as_posix()):
                sync_patterns.add(entry_path.as_posix())

        return sorted(sync_patterns)

    @staticmethod
    def get_filenames(repo_id: str, app_name: str, force_update: bool) -> list[str]:
        if force_update:
            try:
                app_root = PurePosixPath(app_name)
                tree = LocalAppRepositoryFromHF._list_repo_tree(repo_id, app_name, recursive=True)
                return sorted(
                    [
                        PurePosixPath(entry.path).relative_to(app_root).as_posix()
                        for entry in tree
                        if not isinstance(entry, RepoFolder)
                    ]
                )
            except Exception as exc:
                raise AppRepositoryError(
                    f"Failed to list contents of '{app_name}' in Hugging Face repository '{repo_id}'. "
                    "This prevents verifying whether it is a valid application folder. "
                    "Please check that the repository exists, that the path is correct, "
                    "and that you have sufficient access rights.\n"
                    f"Original error: {exc}",
                    _HUB_ACCESS_HINT,
                ) from exc
        try:
            base_repo_id, revision = split_repo_reference(repo_id)
            app_json_path = hf_hub_download(
                repo_id=base_repo_id,
                filename=f"{app_name}/app.json",
                repo_type="model",
                local_files_only=True,
                revision=revision,
            )  # nosec B615
            folder = Path(app_json_path).parent
            return sorted([path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()])
        except Exception:
            return LocalAppRepositoryFromHF.get_filenames(repo_id, app_name, True)

    @staticmethod
    def get_cached_filenames(repo_id: str, app_name: str) -> list[str]:
        try:
            base_repo_id, revision = split_repo_reference(repo_id)
            app_json_path = hf_hub_download(
                repo_id=base_repo_id,
                filename=f"{app_name}/app.json",
                repo_type="model",
                local_files_only=True,
                revision=revision,
            )  # nosec B615
            folder = Path(app_json_path).parent
            return sorted([path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()])
        except Exception:
            return []

    def _get_filenames(self) -> list[str]:
        return LocalAppRepositoryFromHF.get_filenames(self._repo_id, self._app_name, self._force_update)

    def _refreshed_filenames(self) -> list[str] | None:
        return LocalAppRepositoryFromHF.get_filenames(self._repo_id, self._app_name, True)

    def _get_available_checkpoint_names(self, checkpoints_name: list[str], filenames: list[str]) -> list[str]:
        cached_filenames = LocalAppRepositoryFromHF.get_cached_filenames(self._repo_id, self._app_name)
        return [
            checkpoint_name
            for checkpoint_name in checkpoints_name
            if self._find_repo_filename(checkpoint_name, cached_filenames, suffix=WEIGHTS) is not None
        ]

    @staticmethod
    def download(repo_id: str, filename: str, force_update: bool) -> Path:
        base_repo_id, revision = split_repo_reference(repo_id)
        if force_update:
            try:
                filename_path = PurePosixPath(filename)
                if len(filename_path.parts) < 2:
                    raise AppRepositoryError(
                        f"Invalid Hugging Face app path '{filename}'. Expected '<app_name>/<file>'."
                    )
                app_name = filename_path.parts[0]
                allow_patterns = LocalAppRepositoryFromHF._get_sync_patterns(repo_id, app_name, filename)

                snapshot_dir = snapshot_download(
                    repo_id=base_repo_id,
                    repo_type="model",
                    revision=revision,
                    allow_patterns=allow_patterns,
                )  # nosec B615
                return Path(snapshot_dir) / filename_path
            except Exception as exc:
                detail = _URL_QUERY.sub(r"\1", str(exc))  # a file the CDN serves is named by a signed URL
                raise AppRepositoryError(
                    f"Failed to download '{filename}' from '{repo_id}'. "
                    f"Check your internet connection or repository access.\nOriginal error: {detail}",
                    _HUB_ACCESS_HINT,
                ) from exc
        try:
            return Path(
                hf_hub_download(
                    repo_id=base_repo_id,
                    filename=filename,
                    repo_type="model",
                    revision=revision,
                    local_files_only=True,
                )  # nosec B615
            )
        except Exception:
            return LocalAppRepositoryFromHF.download(repo_id, filename, True)

    def _download(self, filename: str) -> Path:
        return LocalAppRepositoryFromHF.download(self._repo_id, f"{self._app_name}/{filename}", self._force_update)

    def download_files(self, filenames: list[str], force_update: bool) -> list[Path]:
        """``filenames`` (relative to the app folder) in the local Hugging Face cache, refreshed from the Hub with
        ``force_update``: their local paths."""
        return [
            LocalAppRepositoryFromHF.download(self._repo_id, f"{self._app_name}/{filename}", force_update)
            for filename in filenames
        ]

    def get_name(self) -> str:
        return f"{self._repo_id}:{self._app_name}"

    def _sibling(self, app_name: str) -> str:
        return f"{self._repo_id}:{app_name}"


class AppRepositoryInfoFromRemoteServer(AppRepositoryInfo):
    """Read-only repository adapter backed by a remote KonfAI app server."""

    def __init__(self, remote_server: RemoteServer, app_name: str) -> None:
        self._remote_server = remote_server
        url = f"{remote_server.get_url()}/repo_apps/{app_name}"
        response = requests.get(
            url, headers=remote_server.get_headers(), timeout=remote_server.timeout, verify=remote_server.verify
        )
        response.raise_for_status()
        data: dict[str, Any] = response.json()

        if not data.get("available", False):
            raise AppRepositoryError(f"App '{app_name}' is not available on remote server.")
        # The server resolves a preset itself: the app's are listed for a client to choose from.
        self._remote_presets = read_presets(data.get("presets"), f"app '{app_name}' of {remote_server.get_url()}")
        self._has_capabilities = data["has_capabilities"]
        # Servers that omit the 'finetunable' field fall back to the inference capability
        # (fine-tune is offered for any inference-capable app).
        self._finetunable = bool(data.get("finetunable", self._has_capabilities[0]))

        inputs = {
            key: DataEntry(
                display_name=str(value["display_name"]),
                volume_type=VolumeType(value["volume_type"]),
                required=bool(value["required"]),
            )
            for key, value in data["inputs"].items()
        }
        outputs = {
            key: DataEntry(
                display_name=str(value["display_name"]),
                volume_type=VolumeType(value["volume_type"]),
                required=bool(value["required"]),
            )
            for key, value in data["outputs"].items()
        }

        inputs_evaluations = read_tabs(data["inputs_evaluations"])
        inputs_uncertainties = read_tabs(data.get("inputs_uncertainties"))  # a server before 1.9 sends none

        terminology: dict[int, TerminologyEntry] | None = None
        if "terminology" in data:
            terminology = {
                int(key): TerminologyEntry(name=str(value["name"]), color=str(value["color"]))
                for key, value in data["terminology"].items()
            }

        super().__init__(
            app_name=data["app"],
            display_name=str(data["display_name"]),
            description=str(data["description"]),
            short_description=str(data["short_description"]),
            checkpoints_name=list(data["checkpoints_name"]),
            checkpoints_name_available=list(data["checkpoints_name_available"]),
            maximum_tta=int(data["maximum_tta"]),
            mc_dropout=int(data["mc_dropout"]),
            inputs=inputs,
            outputs=outputs,
            inputs_evaluations=inputs_evaluations,
            inputs_uncertainties=inputs_uncertainties,
            terminology=terminology,
        )

    def has_capabilities(self) -> tuple[bool, bool, bool]:
        return self._has_capabilities

    def is_finetunable(self) -> bool:
        return self._finetunable

    def get_presets(self) -> dict[str, Preset]:
        return self._remote_presets

    def get_name(self) -> str:
        return self._app_name

    def download_config_file(self) -> list[Path]:
        import tempfile
        import zipfile

        def safe_name(value: str) -> str:
            return re.sub(r"[^a-zA-Z0-9._-]+", "_", value)

        url = f"{self._remote_server.get_url()}/repo_apps_config/{self._app_name}"
        response = requests.get(
            url,
            headers=self._remote_server.get_headers(),
            timeout=self._remote_server.timeout,
            verify=self._remote_server.verify,
        )
        response.raise_for_status()

        base_tmp = Path(tempfile.gettempdir())
        folder_name = safe_name(
            f"konfai_remote_app_{self._remote_server.host}_{self._remote_server.port}_{self._app_name}"
        )
        app_tmp = base_tmp / folder_name
        if app_tmp.exists():
            shutil.rmtree(app_tmp, ignore_errors=True)
        app_tmp.mkdir(parents=True, exist_ok=True)

        zip_filename = safe_name(f"{self._app_name}_configs.zip")
        zip_path = app_tmp / zip_filename
        with open(zip_path, "wb") as file:
            file.write(response.content)

        extract_dir = app_tmp / "configs"
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(extract_dir)

        files = [path for path in extract_dir.iterdir() if path.is_file()]
        if not files:
            raise AppRepositoryError(f"No configuration files received for remote app '{self._app_name}'.")

        return files


def get_app_repository_info(app_id: str, force_update: bool) -> AppRepositoryInfo:
    """
    Resolve an app repository identifier into a concrete repository adapter.

    Supported formats, each followed by ``#preset`` to run one of the app's presets:
    - ``repo_id:app_name`` -> Hugging Face repository
    - ``/path/to/app_repository`` -> local folder
    - ``host:port:app_name`` -> remote KonfAI app server
    - ``host:port:app_name|token`` -> remote KonfAI app server with bearer token
    - ``https://host:port:app_name[|token]`` -> the same server over HTTPS, its certificate checked against
      ``KONFAI_API_CA_CERT`` when set
    """
    app_id, preset = split_preset(app_id)
    info = _app_repository_info(app_id, force_update)
    if preset is not None:
        info.use_preset(preset)
    return info


def _app_repository_info(app_id: str, force_update: bool) -> AppRepositoryInfo:
    """:func:`get_app_repository_info` without the ``#preset``."""
    local_path = _resolve_local_app_path(app_id)
    if local_path is not None:
        if local_path.exists():
            return LocalAppRepositoryFromDirectory(local_path.parent, local_path.name)
        raise AppRepositoryError(f"Local app directory not found: {app_id!r}")

    https = app_id.startswith("https://")
    if https:
        app_id = app_id.removeprefix("https://")
    if app_id.count(":") >= 2:
        host, port_str, name_and_token = app_id.split(":", 2)
        name_and_token_split = name_and_token.split("|")
        name = name_and_token
        token = None
        if len(name_and_token_split) == 2:
            name, token = name_and_token_split
        if port_str.isdigit():
            ca_cert = (os.environ.get("KONFAI_API_CA_CERT") or None) if https else None
            remote = RemoteServer(host, int(port_str), token, https, ca_cert)
            return AppRepositoryInfoFromRemoteServer(remote, name)

    if app_id.count(":") == 1:
        repo_id, name = app_id.split(":", 1)
        return LocalAppRepositoryFromHF(repo_id, name, force_update)
    if ":" not in app_id:
        # Worded apart from "not found": SlicerKonfAI drops a saved app whose error reads so, and a
        # directory can be missing for a while (an unmounted drive).
        raise AppRepositoryError(
            f"No app directory at '{Path(app_id).expanduser().resolve()}': an app id without ':' names a local "
            "directory. The other forms are repo_id:app_name, host:port:app_name and host:port:app_name|token."
        )
    raise AppRepositoryError(
        "Invalid app_id format. Expected one of:\n"
        "  - repo_id:app_name\n"
        "  - /path/to/app_repository\n"
        "  - host:port:app_name\n"
        "  - host:port:app_name|token\n"
        f"Got: {app_id!r}"
    )


def _resolve_local_app_path(app_id: str) -> Path | None:
    """Resolve *app_id* as a local path when it clearly targets the filesystem.

    Made absolute here: a run chdirs into its workspace before reading the app's files, where a
    relative path (``./dist/CT_SEG``) would name nothing.
    """
    path = Path(app_id).expanduser()
    if path.exists():
        return path.resolve()
    if is_windows_absolute_path(app_id):
        return path
    return None
