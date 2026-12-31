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

"""Command-line entrypoints for standalone KonfAI Apps workflows and services."""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import os
import re
import shutil
import sys
import textwrap
import traceback
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from konfai import RemoteServer
from konfai.utils import _command_imports, _refuse_underscored_options, uri
from konfai.utils.config import _load_tree
from konfai.utils.errors import EXIT_OUT_OF_MEMORY, KonfAIError
from konfai.utils.utils import env_flag

from .app_repository import (
    AppRepositoryInfo,
    AppRepositoryInfoFromRemoteServer,
    LocalAppRepository,
    LocalAppRepositoryFromHF,
    _as_written,
    _cached_apps,
    _override_keys,
    _override_value,
    _root,
    did_you_mean,
    get_app_repository_info,
    hf_listing,
    hub_file,
    inputs_taken,
    run_overrides,
)
from .errors import AppRepositoryError
from .options import (
    absolute_path,
    add_device,
    add_remote_arguments,
    add_run_options,
    add_tmp_dir,
    installed_version,
    local_path,
)
from .presets import split_preset

#: Where a designed refusal also writes its message, and the cases it set aside among the ``total`` given (a
#: CaseReadError's), as JSON, when set: the app server reads it back to answer the job's result with the refusal (422)
#: rather than a bare exit code.
REFUSAL_FILE_ENV = "KONFAI_APPS_REFUSAL_FILE"


@contextmanager
def _exit_on_refusal() -> Iterator[None]:
    """A designed refusal (the app layer's or a workflow's it runs) prints its message and exits 1, as the
    konfai CLI does; the traceback only under KONFAI_DEBUG=1."""
    try:
        yield
    except KonfAIError as error:
        if env_flag("KONFAI_DEBUG", False):
            raise
        message = str(error).strip()
        print(message, file=sys.stderr)
        if refusal_file := os.environ.get(REFUSAL_FILE_ENV):
            refusal = {
                "error": message,
                "cases": list(getattr(error, "cases", ())),
                "total": getattr(error, "total", 0),
            }
            Path(refusal_file).write_text(json.dumps(refusal), encoding="utf-8")
        sys.exit(1)
    except RuntimeError as error:  # torch.cuda.OutOfMemoryError, named without importing torch here
        if type(error).__name__ != "OutOfMemoryError":
            raise
        # Not a designed refusal but one a caller acts on: IMPACT-Reg re-plans smaller on this exit code.
        if env_flag("KONFAI_DEBUG", False):
            traceback.print_exc()
        print(f"[KonfAI] out of GPU memory: {(str(error).splitlines() or ['CUDA'])[0]}", file=sys.stderr)
        sys.exit(EXIT_OUT_OF_MEMORY)


def _add_config_file(parser: argparse.ArgumentParser, workflow: str, help: str) -> None:
    """Add ``--prediction-file``, ``--evaluation-file`` or ``--uncertainty-file``."""
    parser.add_argument(f"--{workflow}-file", default=f"{workflow.capitalize()}.yml", help=help)


def _add_members(parser: argparse.ArgumentParser) -> None:
    """Add what makes a run an ensemble: the checkpoints and the test-time augmentations."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ensemble", type=int, default=0, help="Number of models in the ensemble (auto-select).")
    group.add_argument(
        "--ensemble-models",
        nargs="+",
        default=[],
        help="Explicit list of model identifiers/paths to use.",
    )
    _add_copies(parser)


def _add_copies(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tta", type=int, default=0, help="Number of Test-Time Augmentations.")
    parser.add_argument(
        "--mc", type=int, default=0, help="Monte Carlo dropout: not implemented, any value but 0 is refused."
    )


def add_member_counts(parser: argparse.ArgumentParser) -> None:
    """The inference knobs of an app that counts its members (``build_app_cli``); ``member_counts`` reads them back."""
    parser.add_argument("--ensemble", type=int, default=0, help="Size of model ensemble.")
    _add_copies(parser)


def member_counts(args: argparse.Namespace) -> dict[str, Any]:
    return {"ensemble": args.ensemble, "ensemble_models": [], "tta": args.tta, "mc": args.mc}


def _input_path(value: str) -> Path | str:
    """An argparse type: an input, a local path made absolute, or a URI kept as it is (an OME-Zarr store the run
    reads in place, chunk by chunk)."""
    return value if uri.is_uri(value) else absolute_path(value)


def _add_app_io(parser: argparse.ArgumentParser, fine_tune: bool = False, session: bool = False) -> None:
    """Add the input/output/device options shared by every app operation. Fine-tuning reads a dataset
    instead of inputs and works in its output directory, so it takes no temporary directory. Inference may run
    ``--session`` instead, its inputs read from its standard input."""
    given: Any = parser.add_mutually_exclusive_group(required=True) if session else parser  # -i or --session
    if fine_tune:
        parser.add_argument(
            "-d", "--dataset", type=local_path, required=True, help="Dataset directory to fine-tune on."
        )
    else:
        given.add_argument(
            "-i",
            "--inputs",
            type=_input_path,
            nargs="+",
            action="append",
            required=not session,
            help="Input path(s): one or multiple volume files, a dataset directory, or an OME-Zarr store by URI "
            "(s3://...), read in place.",
        )
    if session:
        given.add_argument(
            "--session",
            action="store_true",
            help="Keep the app loaded and take the events read on the standard input, one JSON a line (Session, "
            "Image, Object, Resync, Revert: konfai_apps/session.schema.json); each prediction answered with a "
            "Prediction event, its outputs in -o (as the boxes where they moved, for a client that opens the session "
            "incremental), every event in -o/konfai-session.jsonl. What 3D Slicer's interactive mode and a server's "
            "sessions run.",
        )
    parser.add_argument(
        "-o",
        "--output",
        type=local_path,
        default=Path("./Output").resolve(),
        help="Output directory: each case's files are listed when the run ends.",
    )
    if not fine_tune:
        add_tmp_dir(parser)
    add_device(parser)


def _add_gt(parser: argparse.ArgumentParser, required: bool) -> None:
    parser.add_argument(
        "--gt",
        type=_input_path,
        nargs="+",
        action="append",
        required=required,
        help="Ground-truth path(s): one or multiple data files, or a dataset directory.",
    )


def _add_mask(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mask", type=_input_path, nargs="+", action="append", help="Optional evaluation mask path(s)."
    )


def _add_patch_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the optional patch/batch overrides (``--patch-size`` / ``--batch-size``).

    When omitted the app keeps its config's patch and batch (``batch_size: 0`` there measures the batch on
    the GPU); when given they force the inference ``Patch.patch_size`` / ``batch_size``. A single
    ``--patch-size`` value is an isotropic cube.
    """
    parser.add_argument(
        "--patch-size",
        dest="patch_size",
        type=int,
        nargs="+",
        default=None,
        help="Override the inference patch size, e.g. '192' (cube) or '192 192 192'. Default: the app's config.",
    )
    fit = parser.add_mutually_exclusive_group()
    fit.add_argument(
        "--max-voxels",
        dest="max_voxels",
        type=int,
        default=None,
        help="Override the pixels a pass holds before KonfAI resamples or tiles it (the config's Patch.max_voxels). "
        "Default: sized from the device and the cost the app declares.",
    )
    fit.add_argument(
        "--no-downsample",
        dest="no_downsample",
        action="store_true",
        help="Never run an image on a coarser grid to make it fit: stop where the memory runs out. "
        "Default: the app decides.",
    )
    parser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=None,
        help="Override the inference batch size. Default: the app's config (`batch_size: 0` measures it on the GPU).",
    )


def _add_config_overrides(parser: argparse.ArgumentParser) -> None:
    """Add the generic config override (``--set NAME=VALUE``, repeatable).

    A ``NAME`` tunes a model parameter (e.g. ``--set iterations=300``), a nested one dotted from the model
    (``--set models.0.layers_mask=01``); a dotted ``NAME`` that starts at the config root is a full path
    (e.g. ``Predictor.Dataset.batch_size=2``). The value is parsed as YAML (int /
    float / bool / list / string). This is the generic mechanism a UI drives to tune a preset's parameters.
    """
    parser.add_argument(
        "--set",
        dest="config_overrides",
        action="append",
        metavar="NAME=VALUE",
        default=None,
        help="Tune a model parameter, e.g. --set iterations=300 or models.0.layers_mask=01 (repeatable; a NAME from "
        "Predictor. or Trainer. targets any config key).",
    )


def app_id(repo: str, name: str) -> str:
    """The id of app ``name`` in ``repo``: a local directory of app folders, or a Hugging Face ``repo[@revision]``."""
    root = Path(repo).expanduser()
    return str(root / name) if root.is_dir() else f"{repo}:{name}"


def app_file(repo: str, name: str, filename: str) -> Path:
    """One file of app ``name`` in ``repo``, read cache first as the app's own run reads it."""
    root = Path(repo).expanduser()
    if root.is_dir():
        return root / name / filename
    return LocalAppRepositoryFromHF.download(repo, f"{name}/{filename}", False)


def _listing(repo: str, force_update: bool = False) -> tuple[list[str], Path]:
    """The apps of ``repo``, sorted (its folders holding an ``app.json``), and the folder they are listed from."""
    root = Path(repo).expanduser()
    if root.is_dir():
        return _cached_apps(root), root
    return hf_listing(repo, force_update)


def app_names(repo: str, force_update: bool = False) -> list[str]:
    """The apps of ``repo``, sorted: its folders holding an ``app.json``."""
    return _listing(repo, force_update)[0]


def list_apps(repo: str, task: str | None = None) -> list[tuple[str, dict]]:
    """Each app of ``repo`` with its ``app.json``, by name; with ``task``, those declaring another task left out (one
    declaring none is kept)."""
    names, folder = _listing(repo)
    apps = [(name, json.loads((folder / name / "app.json").read_text(encoding="utf-8"))) for name in names]
    return [(name, manifest) for name, manifest in apps if task is None or (manifest.get("task") or task) == task]


#: infer's options of a run, as its parsers name them
_RUN_OPTIONS = "tta ensemble ensemble_models mc uncertainty config_overrides prediction_file patch_size max_voxels"
_RUN_OPTIONS += " batch_size force_update tmp_dir seed output_format no_downsample"


def _gpus(cpu: int | None, gpu: list[int] | None) -> list[int]:
    """The GPUs a run is given: none with --cpu."""
    return [] if cpu is not None else gpu or []


def _serve_session(app: str, gpu: list[int], remote: RemoteServer | None, run: Mapping[str, Any]) -> None:
    """``infer --session``: the app kept loaded, taking the events read on the standard input
    (:mod:`konfai_apps.interactive`), its outputs and its journal in ``run["output"]``. Of infer's options ``run``
    holds, a session takes :meth:`KonfAIApp.session`'s and refuses any other given; ``seed``, ``output_format`` and
    ``no_downsample`` set its config, as infer's."""
    from .app import KonfAIApp
    from .interactive import given, serve

    sugar = {"seed", "output_format", "no_downsample"}
    taken = set(inspect.signature(KonfAIApp.session).parameters) | sugar
    flags = [  # each named as it is given
        (key, {"config_overrides": "--set", "uncertainty": "-uncertainty"}.get(key, "--" + key.replace("_", "-")))
        for key in _RUN_OPTIONS.split()
        if given(key, run.get(key))
    ]
    refused = [flag for key, flag in flags if key not in taken]
    if refused:
        raise AppRepositoryError(f"--session takes no {', '.join(refused)}.", "Run infer on the inputs.")
    if remote is not None and run.get("cpu") is not None:  # a session asks the server for a GPU, or none it has
        raise AppRepositoryError(
            "A server's session runs on the GPU it is given, or the CPU of a server without one: --session with"
            " --host takes no --cpu.",
            "Name one of its GPUs with --gpu, or run the session here, without --host.",
        )
    if remote is not None and flags:  # what a server's session would not apply: it runs the app as it is
        raise AppRepositoryError(
            f"A server's session runs the app as it is: --session with --host takes no "
            f"{', '.join(flag for _, flag in flags)}.",
            "Run it here, without --host, or drop them.",
        )
    # what the parser has: an option it lacks keeps the session's default
    options = {key: run[key] for key in _RUN_OPTIONS.split() if key in run and key in taken - sugar}
    config = options.get("prediction_file") or "Prediction.yml"
    overrides = options.get("config_overrides")
    options["config_overrides"] = _with_run_options(
        app, None, config, overrides, run.get("output_format"), run.get("seed"), no_downsample=run.get("no_downsample")
    )
    serve(app, gpu, remote, output=run["output"], **options)


def _with_run_options(
    app: str,
    remote: RemoteServer | None,
    config_name: str,
    overrides: list[str] | None,
    output_format: list[str] | None,
    seed: int | None,
    force_update: bool = False,
    no_downsample: bool | None = False,
    uncertainty: bool = False,
) -> list[str] | None:
    """The run's ``--set``, then those its ``--output-format``, ``--seed`` and ``--no-downsample`` stand for: last, so
    they win. They are read off the app's config ``config_name`` as it ships (a server's app, from the server;
    refreshed first with ``force_update``, as the run will be), or the one it ships for ``uncertainty``."""
    if not output_format and seed is None and not no_downsample:
        return overrides
    info, config = _shipped_config(app, remote, config_name, force_update)
    if uncertainty and config_name == "Prediction.yml":  # the config install_inference then takes
        config = _shipped_config(app, remote, "Prediction_uncertainty.yml")[1] or config
    if config is None:
        raise AppRepositoryError(
            f"App '{split_preset(app)[0]}' has no {config_name}: --output-format, --seed and --no-downsample"
            " have nothing to set."
        )
    if no_downsample:  # the patch mode as the preset and the run's --set leave it
        preset = info.get_presets().get(split_preset(app)[1])
        applied = [*(preset.overrides if preset else ()), *(overrides or [])]
        mode = [_root(config), "Dataset", "Patch", "mode"]
        config = _as_written(config, applied, mode, getattr(info, "_parameters", {}))
    return [*(overrides or []), *run_overrides(config, output_format, seed, bool(no_downsample))]


def _app_info(app: str, remote: RemoteServer | None, force_update: bool) -> AppRepositoryInfo:
    """The app's repository, without its preset (a server's app, from the server)."""
    base = split_preset(app)[0]
    return AppRepositoryInfoFromRemoteServer(remote, base) if remote else get_app_repository_info(base, force_update)


def _shipped_config(
    app: str, remote: RemoteServer | None, config_name: str, force_update: bool = False
) -> tuple[Any, Any]:
    """The app's repository (:func:`_app_info`) and its config ``config_name`` as it ships, parsed; None without one."""
    info = _app_info(app, remote, force_update)
    if isinstance(info, LocalAppRepository):
        path = info.app_file(config_name)
    else:  # the file of that path, else of that name, as a local app resolves it
        named = [path for path in info.download_config_file() if path.name == Path(config_name).name]
        path = max(named, key=lambda path: path.as_posix().endswith(f"/{config_name}"), default=None)
    return info, _load_tree(path) if path is not None else None  # as the run reads it, its includes in place


def _combine_of(
    references: list[str],
    remote: RemoteServer | None,
    config_name: str,
    overrides: list[str] | None,
    force_update: bool = False,
) -> str:
    """The operator an ensemble of ``references`` reduces its members with: the one their runs combine their
    checkpoints with, ``Predictor.combine`` as the config ships, then as the reference's preset and the run's ``--set``
    leave it; ``Mean`` where it is unset or a ``Concat`` (a stack's), the same for all."""
    from .ensemble import OPERATORS

    operators = {}
    for reference in references:
        info, config = _shipped_config(reference, remote, config_name, force_update)
        declared = ((config or {}).get("Predictor") or {}).get("combine")
        preset = info.get_presets().get(split_preset(reference)[1])
        for override in [*(preset.overrides if preset else ()), *(overrides or [])]:
            try:  # resolved as the run resolves it: a name app.json's parameters give the path, too
                _, value, keys = _override_keys(override, config, getattr(info, "_parameters", {}))
            except AppRepositoryError:
                continue  # not one this config can bind: the run itself refuses it
            if keys == ["Predictor", "combine"]:
                declared = _override_value(override, value)  # read as the run reads it: 'Median' is Median
        declared = str(declared or "Mean")
        operators[reference] = "Mean" if declared == "Concat" else declared
    if len(set(operators.values())) > 1:
        raise AppRepositoryError(
            f"The ensemble's apps combine their members differently: {operators}.",
            "Ensemble apps that reduce their members alike (Mean, Median or Vote).",
        )
    operator = next(iter(operators.values()))
    if operator not in OPERATORS:
        raise AppRepositoryError(
            f"An ensemble of apps reduces with {', '.join(OPERATORS)}; these declare '{operator}'."
        )
    return operator


def _save_preset(app: str, name: str, description: str, overrides: list[str]) -> None:
    """``preset save APP[#PRESET] NAME``: the preset APP runs with (its base config without one), then ``--set``, kept
    as preset NAME of APP. The source is the preset the run is written with, so it needs no flag of its own."""
    info = get_app_repository_info(app, False)  # the preset of APP#PRESET chosen
    if not isinstance(info, LocalAppRepository):
        raise AppRepositoryError(f"'{app}' is not a local or Hugging Face app: save its presets on its server.")
    chosen = info.get_preset()
    start, tiles = (chosen.overrides, chosen.tiles) if chosen else ((), True)
    written = info.save_preset(name, description, [*start, *overrides], tiles)
    print(f"Saved preset '{name}' of {info.get_name()} in {written}.")


def _show(app: str) -> None:
    """``show``: ``describe_app`` of ``app`` (``repo:name`` or a local app folder), printed."""
    repo, name = _split_app(app)
    print_app(name, describe_app(repo, name))


def _split_app(app: str) -> tuple[str, str]:
    """``repo:name`` or a local app folder, ``#preset`` after either -> ``(repo, name[#preset])``."""
    app, preset = split_preset(app)
    path = Path(app).expanduser()
    if path.is_dir():
        repo, name = str(path.resolve().parent), path.name
    else:
        repo, colon, name = app.rpartition(":")  # the last one: a Windows folder has its drive's
        if not colon:
            raise AppRepositoryError(
                f"'{app}' names no app.", "Name it 'repo_id:app_name', or give a local app folder."
            )
    return repo, name if preset is None else f"{name}#{preset}"


def _resolves(reference: str) -> bool:
    try:
        get_app_repository_info(reference, False)
    except AppRepositoryError:
        return False
    return True


def describe_app(repo: str, name: str) -> dict[str, Any]:
    """What app ``name`` of ``repo`` runs, read from its own files before it runs (a warm cache answers offline): its
    ``app.json`` (``manifest``), the model ``classpath``, the ``--set`` ``parameters`` (``get_parameters``), the
    model files it downloads on its first run (``model_files`` in ``app.json``: ``repo_id``, ``filename`` and, to pin
    another than KonfAI reads, ``revision``) with their size in bytes once cached, else None (``models``), and the
    ``requirements`` installed on first use."""
    from huggingface_hub import try_to_load_from_cache

    # The reference decides: a local app folder whose own name holds '#' (Demo#v1.2) names no preset.
    base = name if split_preset(app_id(repo, name))[1] is None else name.rpartition("#")[0]
    try:
        info = get_app_repository_info(app_id(repo, name), False)
    except AppRepositoryError:
        names = app_names(repo)  # only now: a warm cache resolves one app offline, not the listing
        if base in names or (base != name and _resolves(app_id(repo, base))):
            raise  # the app is there (a legacy one the listing leaves out): the refusal is its preset's
        raise AppRepositoryError(
            f"No app '{base}' in {repo}.{did_you_mean(base, names, 3)}", f"Its apps: {', '.join(names)}."
        ) from None
    if not isinstance(info, LocalAppRepository):
        raise AppRepositoryError(f"'{name}' is not a local or Hugging Face app.")
    # The app's own files, resolved as its run resolves them.
    files = {name: info.app_file(name) for name in ("Prediction.yml", "requirements.txt")}

    def file(name: str) -> Path:
        path = files[name]
        if path is None:
            raise AppRepositoryError(f"App '{base}' has no {name}.")
        return path

    config = _load_tree(file("Prediction.yml"))  # as the run reads it, its included blocks in place
    parameters = info.get_parameters()
    manifest = info._manifest
    models: dict[str, int | None] = {}
    for model in manifest.get("model_files", []):
        cached = try_to_load_from_cache(**hub_file(model))
        models[f"{model['repo_id']}:{model['filename']}"] = (
            Path(cached).stat().st_size if isinstance(cached, str) else None
        )
    requirements = files["requirements.txt"]
    lines = requirements.read_text(encoding="utf-8").splitlines() if requirements is not None else []
    chosen = info.get_preset()
    return {
        "manifest": manifest,
        "preset": chosen.name if chosen else None,
        "presets": {preset.name: preset.to_json() for preset in info.get_presets().values()},
        "classpath": _as_written(  # the model the preset leaves, beside the parameters it leaves
            config, list(chosen.overrides) if chosen else [], ["Predictor", "Model", "classpath"], info._parameters
        )["Predictor"]["Model"]["classpath"],
        "parameters": parameters,
        "models": models,
        "requirements": [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")],
    }


def _megabytes(size: int) -> str:
    """A file size as read in a listing: 0.015 MB, 24 MB, 123 MB."""
    return f"{size / 1e6:.2g} MB" if size < 1e7 else f"{size / 1e6:.0f} MB"


#: A C0 or C1 control character but the tab and the newline: in a terminal, ESC starts an escape sequence.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _say(text: str = "", end: str = "\n") -> None:
    """Print ``text`` an app's files wrote: a control character in it is printed escaped, not sent to the terminal."""
    print(_CONTROL.sub(lambda control: repr(control.group())[1:-1], text), end=end)


def print_apps(prog: str, apps: list[tuple[str, dict]]) -> None:
    """``list``: each app's name and display name, its short description wrapped under them."""
    width = max((len(name) for name, _ in apps), default=0)
    columns = max(shutil.get_terminal_size().columns - width - 2, 40)
    for name, manifest in apps:
        _say(f"{name:<{width}}  {manifest.get('display_name', '')}".rstrip())
        for line in textwrap.wrap(manifest.get("short_description", ""), columns):
            _say(f"{'':<{width}}  {line}")
        if manifest.get("presets"):
            for line in textwrap.wrap(f"#{', #'.join(manifest['presets'])}", columns):
                _say(f"{'':<{width}}  {line}")
    _say(f"\n'{prog} show NAME' says what an app runs, what it needs and what --set tunes; NAME#PRESET runs a preset.")


#: The ``app.json`` keys ``show`` prints in its header or leaves to a UI; the others are printed as they are.
_SHOWN_KEYS = {
    "display_name",
    "description",
    "short_description",
    "inputs",
    "outputs",
    "terminology",
    "model_files",
    "presets",
}


def print_app(name: str, described: dict[str, Any]) -> None:
    """``show NAME``: what the app does, runs and needs, its other ``app.json`` fields, and its --set parameters."""
    manifest = described["manifest"]
    fill = functools.partial(textwrap.fill, width=shutil.get_terminal_size().columns, break_on_hyphens=False)
    _say(f"{name}: {manifest.get('display_name', '')}\n")
    _say(fill(manifest.get("description") or manifest.get("short_description", "")), end="\n\n")
    models = [
        f"{ref} ({_megabytes(size)})" if size is not None else f"{ref} (not cached yet: downloaded on the first run)"
        for ref, size in described["models"].items()
    ]
    rows = [
        ("Model", described["classpath"]),
        ("Models", "; ".join(models) or "none"),
        ("Installs", f"{', '.join(described['requirements'])}, on first use" if described["requirements"] else ""),
    ]
    rows += [(key, json.dumps(value)) for key, value in manifest.items() if key not in _SHOWN_KEYS]
    width = max(len(label) for label, _ in rows) + 1
    for label, value in rows:
        if value:
            _say(fill(value, initial_indent=f"  {label:<{width}}", subsequent_indent=" " * (width + 2)))

    presets = described.get("presets") or {}
    if presets:
        base = name.partition("#")[0]
        _say(f"\nPresets: {base}#NAME, each a list of --set applied before the run's own.")
        row = functools.partial(fill, subsequent_indent="      ")
        for preset_name, preset in presets.items():
            mark = "*" if preset_name == described.get("preset") else " "
            _say(row(f"{preset_name}  {preset['description']}".rstrip(), initial_indent=f" {mark}"))
            if preset["set"]:
                _say(row(" ".join(f"--set {override}" for override in preset["set"]), initial_indent="      "))

    after = f", after preset '{described['preset']}'" if described.get("preset") else ""
    _say(f"\nParameters{after}: --set NAME=VALUE (repeatable), a nested one dotted (models.0.ref=...).")
    parameters, described_already = described["parameters"], set()

    def rows_of(values: dict, constraints: dict, prefix: str) -> list[tuple[str, object, dict]]:
        found = []
        for key, value in values.items():
            constraint = constraints.get(key) or constraints.get("*") or {}
            if isinstance(value, dict) and value:
                found += rows_of(value, constraint, f"{prefix}{key}.")
            else:
                found.append((f"{prefix}{key}", value, constraint))
        return found

    for path, value, constraint in rows_of(parameters["values"], parameters["constraints"], ""):
        shown = value if isinstance(value, str) else json.dumps(value)
        choices = constraint.get("choices") or []
        if 0 < len(choices) <= 8:
            shown += f"  ({' | '.join(map(str, choices))})"
        elif choices:
            shown += f"  (one of {len(choices)})"
        elif "min" in constraint:
            shown += f"  ({constraint['min']} to {constraint['max']})"
        _say(fill(f"{path} = {shown}", initial_indent="  ", subsequent_indent="      "))
        description = constraint.get("description")
        if description and description not in described_already:
            described_already.add(description)
            _say(fill(description, initial_indent="      ", subsequent_indent="      "))


def build_app_cli(
    prog: str,
    description: str,
    *,
    resolve_app: Callable[[argparse.Namespace], str],
    add_selection: Callable[[argparse.ArgumentParser], None] | None = None,
    add_infer_knobs: Callable[[argparse.ArgumentParser], None] | None = None,
    resolve_infer: Callable[[argparse.Namespace], dict[str, Any]] | None = None,
    infer_command: str = "infer",
    with_uncertainty: bool = True,
    repo: str | None = None,
) -> Callable[[], None]:
    """Build a ``main()`` for a repo-pinned app CLI exposing ``<infer_command>``/eval/uncertainty/pipeline.

    The set of *operations* is uniform across apps, but the *arguments* stay domain-specific through hooks:

    - ``resolve_app(args) -> "repo:app"``          resolves the pinned app id from the parsed selection;
    - ``add_selection(subparser)``                 adds the model/task selection args (shared by every command);
    - ``add_infer_knobs(subparser)``               adds the inference knobs (ensemble/folds/models/tta/mc …);
    - ``resolve_infer(args) -> dict``              maps those knobs to ``KonfAIApp.infer`` kwargs.

    ``infer_command`` names the inference operation with the app's own vocabulary (e.g. ``segment``,
    ``synthesize``); ``with_uncertainty=False`` drops the uncertainty command for models that do not support it.
    ``show`` says what the selected app runs and tunes; ``repo``, the repository the apps come from, adds ``list``.
    """
    select = add_selection or (lambda parser: None)
    knobs = add_infer_knobs or (lambda parser: None)
    infer_kwargs = resolve_infer or (lambda args: {})

    @_exit_on_refusal()
    def main() -> None:
        parser = argparse.ArgumentParser(
            prog=prog,
            description=description,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
            allow_abbrev=False,
        )
        subparsers = parser.add_subparsers(dest="command", required=True)

        if repo is not None:
            subparsers.add_parser("list", help=f"List the apps of {repo}.")
        select(subparsers.add_parser("show", help="Say what an app runs, what it needs and what --set tunes."))

        run_p = subparsers.add_parser(infer_command, help=f"Run {infer_command} (model inference).")
        select(run_p)
        _add_app_io(run_p, session=True)
        knobs(run_p)
        _add_patch_overrides(run_p)
        _add_config_overrides(run_p)
        add_run_options(run_p)
        if with_uncertainty:
            run_p.add_argument("-uncertainty", action="store_true", help="Also write the inference stack.")
        _add_config_file(run_p, "prediction", "Prediction config filename inside the app.")

        eval_p = subparsers.add_parser("eval", help="Evaluate the model against ground-truth labels.")
        select(eval_p)
        _add_app_io(eval_p)
        _add_gt(eval_p, required=False)
        _add_mask(eval_p)
        _add_config_file(eval_p, "evaluation", "Evaluation config filename inside the app.")

        if with_uncertainty:
            unc_p = subparsers.add_parser("uncertainty", help="Compute model uncertainty.")
            select(unc_p)
            _add_app_io(unc_p)
            _add_gt(unc_p, required=False)
            _add_config_file(unc_p, "uncertainty", "Uncertainty config filename inside the app.")

        pipe_p = subparsers.add_parser(
            "pipeline", help=f"Run {infer_command}, then evaluation and uncertainty in a single command."
        )
        select(pipe_p)
        _add_app_io(pipe_p)
        knobs(pipe_p)
        _add_patch_overrides(pipe_p)
        _add_config_overrides(pipe_p)
        add_run_options(pipe_p)
        _add_gt(pipe_p, required=False)
        _add_mask(pipe_p)
        _add_config_file(pipe_p, "prediction", "Prediction config filename inside the app.")
        _add_config_file(pipe_p, "evaluation", "Evaluation config filename inside the app.")
        if with_uncertainty:
            _add_config_file(pipe_p, "uncertainty", "Uncertainty config filename inside the app.")
            pipe_p.add_argument("-uncertainty", action="store_true", help="Also run the uncertainty workflow.")

        _refuse_underscored_options(parser)
        args = parser.parse_args()
        if args.command == "list":
            print_apps(prog, list_apps(str(repo)))
            return
        if args.command == "show":
            _show(resolve_app(args))
            return
        gpu = _gpus(args.cpu, args.gpu)
        # Imported where an app is built: `app` loads torch and SimpleITK, which the parser, `list`
        # and `show` answer without.
        with _command_imports():
            from . import app as app_module

        if args.command == infer_command and args.session:
            _serve_session(resolve_app(args), gpu, None, {**vars(args), **infer_kwargs(args)})
            return
        if args.command in (infer_command, "pipeline"):  # the commands that run the model
            config_overrides = _with_run_options(
                resolve_app(args),
                None,
                args.prediction_file,
                args.config_overrides,
                args.output_format,
                args.seed,
                args.force_update,
                args.no_downsample,
                getattr(args, "uncertainty", False),
            )
        konfai_app = app_module.KonfAIApp(resolve_app(args), args.download, args.force_update)

        if args.command == infer_command:
            konfai_app.infer(
                inputs=args.inputs,
                output=args.output,
                tmp_dir=args.tmp_dir,
                gpu=gpu,
                cpu=args.cpu,
                quiet=args.quiet,
                uncertainty=getattr(args, "uncertainty", False),
                prediction_file=args.prediction_file,
                patch_size=args.patch_size,
                max_voxels=getattr(args, "max_voxels", None),
                batch_size=args.batch_size,
                config_overrides=config_overrides,
                **infer_kwargs(args),
            )
        elif args.command == "eval":
            konfai_app.evaluate(
                inputs=args.inputs,
                gt=args.gt,
                mask=args.mask,
                output=args.output,
                tmp_dir=args.tmp_dir,
                evaluation_file=args.evaluation_file,
                gpu=gpu,
                cpu=args.cpu,
                quiet=args.quiet,
            )
        elif args.command == "uncertainty":
            konfai_app.uncertainty(
                inputs=args.inputs,
                gt=args.gt,
                output=args.output,
                tmp_dir=args.tmp_dir,
                uncertainty_file=args.uncertainty_file,
                gpu=gpu,
                cpu=args.cpu,
                quiet=args.quiet,
            )
        elif args.command == "pipeline":
            konfai_app.pipeline(
                inputs=args.inputs,
                gt=args.gt,
                mask=args.mask,
                output=args.output,
                tmp_dir=args.tmp_dir,
                prediction_file=args.prediction_file,
                evaluation_file=args.evaluation_file,
                uncertainty=getattr(args, "uncertainty", False),
                uncertainty_file=getattr(args, "uncertainty_file", "Uncertainty.yml"),
                gpu=gpu,
                cpu=args.cpu,
                quiet=args.quiet,
                patch_size=args.patch_size,
                max_voxels=getattr(args, "max_voxels", None),
                batch_size=args.batch_size,
                config_overrides=config_overrides,
                **infer_kwargs(args),
            )

    return main


def run_download_cli(kwargs: dict[str, Any]) -> None:
    """Download app files from Hugging Face into the local cache, with minimal console output: the files named, else
    the whole app (:meth:`~konfai_apps.app_repository.LocalAppRepository.download_all`)."""
    from konfai.utils.runtime import MinimalLog

    from .app_repository import LocalAppRepositoryFromHF

    force_update = not kwargs.get("no_force_update", False)
    repository = get_app_repository_info(kwargs["app"], force_update)
    if not isinstance(repository, LocalAppRepositoryFromHF):
        raise SystemExit("'download' only applies to Hugging Face apps (expected 'repo_id:app_name').")

    with MinimalLog():
        if not kwargs.get("files"):
            repository.download_all(force_update)
            return
        for filename in kwargs["files"]:
            repository.download_files([filename], force_update)
            print(f"[KonfAI-Apps] {filename} is ready.")


def run_publish_cli(kwargs: dict[str, Any]) -> None:
    """Upload a local app folder to a Hugging Face model repository whose card declares the KonfAI library.

    The folder is read as an app first: an ``app.json`` that does not load, or a declared model whose weights the
    folder lacks, stops the command before anything is sent.
    """
    from huggingface_hub import HfApi, metadata_update

    from .app_repository import LocalAppRepositoryFromDirectory, _release_tag

    folder = Path(kwargs["app"]).expanduser().resolve()
    if not folder.is_dir() or not folder.name:  # a filesystem root has no name to publish the app under
        raise AppRepositoryError(f"No app folder at '{folder}'.")
    app = LocalAppRepositoryFromDirectory(folder.parent, folder.name)
    missing = [name for name in app.get_checkpoints_name() if name not in app.get_checkpoints_name_available()]
    if missing:
        raise AppRepositoryError(f"'{folder.name}' declares weights its folder does not hold: {', '.join(missing)}.")

    repo_id = kwargs["repo"]
    api = HfApi()
    api.create_repo(repo_id, exist_ok=True, private=kwargs["private"] or None)  # None: the account default
    try:
        metadata_update(repo_id, {"library_name": "konfai"}, commit_message="Declare the KonfAI library")
    except ValueError as exc:  # the card names another library: replacing it is the author's call
        raise AppRepositoryError(
            f"The model card of '{repo_id}' declares another library_name: set it to konfai in its README.md, then "
            "publish again."
        ) from exc
    commit = api.upload_folder(  # the remote app folder becomes a copy of the local one: a stale weight would load
        repo_id=repo_id,
        folder_path=folder,
        path_in_repo=folder.name,
        delete_patterns="*",
        commit_message=f"Publish the {folder.name} app",
    )
    print(f"[KonfAI-Apps] {repo_id}:{folder.name} is published: {commit.commit_url}")
    if (tag := _release_tag(repo_id)) is not None:
        print(
            f"[KonfAI-Apps] This konfai-apps reads the tag {tag} of {repo_id}, not main: run the upload as "
            f"{repo_id}@main:{folder.name}, or move the tag."
        )


def remote_server(arguments: dict[str, Any]) -> RemoteServer | None:
    """The server ``add_remote_arguments``'s options name, popped from ``arguments``; None without ``--host``."""
    host, port, token, https = (arguments.pop(key) for key in ("host", "port", "token", "https"))
    ca_cert = arguments.pop("ca_cert") or ((os.environ.get("KONFAI_API_CA_CERT") or None) if https else None)
    return RemoteServer(host, port, token, https, ca_cert) if host is not None else None


@_exit_on_refusal()
def main_apps() -> None:
    """Entry point for the `konfai-apps` command-line interface."""
    parser = argparse.ArgumentParser(
        prog="konfai-apps", description="KonfAI Apps - Apps for Medical AI Models", allow_abbrev=False
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_args(
        parser: argparse.ArgumentParser, is_fine_tune: bool = False, several: bool = False, session: bool = False
    ) -> None:
        parser.add_argument(
            "app",
            type=str,
            nargs="+" if several else None,
            help="KonfAI App: repo_id:app_name or a local app folder, #preset after it to run one of its presets"
            + ("; several, an ensemble of their members" if several else ""),
        )
        add_remote_arguments(parser)
        _add_app_io(parser, fine_tune=is_fine_tune, session=session)

    infer_p = subparsers.add_parser("infer", help="Run inference using a KonfAI App.")
    add_common_args(infer_p, several=True, session=True)
    _add_members(infer_p)
    _add_patch_overrides(infer_p)
    _add_config_overrides(infer_p)
    add_run_options(infer_p)
    infer_p.add_argument("-uncertainty", action="store_true", help="If enabled, inference write the inference stack")
    infer_p.add_argument(
        "--dense-transforms",
        action="store_true",
        help="Write a registration's transform as its field, never a native form (an affine, a B-spline): the "
        "caller averages or composes it. A remote server is asked so through the request.",
    )
    _add_config_file(infer_p, "prediction", "Optional prediction config filename")

    eval_p = subparsers.add_parser("eval", help="Evaluate a KonfAI App using ground-truth labels.")
    add_common_args(eval_p)
    _add_gt(eval_p, required=False)
    _add_mask(eval_p)
    _add_config_file(eval_p, "evaluation", "Optional evaluation config filename")

    unc_p = subparsers.add_parser("uncertainty", help="Compute model uncertainty for a KonfAI App.")
    add_common_args(unc_p)
    _add_gt(unc_p, required=False)
    _add_config_file(unc_p, "uncertainty", "Optional uncertainty config filename")

    inspect_p = subparsers.add_parser(
        "inspect",
        help="Have KonfAI Scout look at a result of a KonfAI App and report what is wrong, and where.",
        description="KonfAI Scout looks at results of the app as a reader does at a viewer and writes a report a "
        "case. -i takes what the app read, in its order, then what it wrote (-i image -i segmentation); --gt the "
        "reference, when there is one (a registration's two label maps, its two landmark files), --mask the region "
        "it is scored in. The app says the task and what its labels are called.",
    )
    add_common_args(inspect_p)
    _add_gt(inspect_p, required=False)
    _add_mask(inspect_p)
    inspect_p.add_argument(
        "--provider",
        default="scout",
        help="Who reads: scout (KonfAI Scout's own model, on this machine: a GPU of 24 GB and vLLM), codex (ChatGPT "
        "under your login), claude-code (Claude under yours), anthropic or openai (the API, or a server of yours "
        "with --base-url), mock (a heuristic, no model). Default: scout.",
    )
    inspect_p.add_argument("--model", default=None, help="The provider's model, when not its default.")
    inspect_p.add_argument("--base-url", default=None, help="An OpenAI-compatible server (provider openai).")
    inspect_p.add_argument(
        "--depth",
        choices=["quick", "standard", "deep"],
        default="standard",
        help="How far a model looks; Scout's own looks at the depth it was measured at, standard.",
    )
    inspect_p.add_argument(
        "--labels",
        default=None,
        metavar="ID=NAME,...",
        help="What a segmentation's labels are called, when not as the app says (1=liver,2=spleen).",
    )
    inspect_p.add_argument(
        "--allow-cloud-images",
        action="store_true",
        help="Authorise sending views of the case to a cloud model.",
    )

    pipe_p = subparsers.add_parser(
        "pipeline", help="Run inference and optionally evaluation and uncertainty in a single command."
    )
    add_common_args(pipe_p)
    _add_members(pipe_p)
    _add_patch_overrides(pipe_p)
    _add_config_overrides(pipe_p)
    add_run_options(pipe_p)
    _add_config_file(pipe_p, "prediction", "Optional prediction config filename")
    _add_gt(pipe_p, required=False)
    _add_mask(pipe_p)
    _add_config_file(pipe_p, "evaluation", "Optional evaluation config filename")
    _add_config_file(pipe_p, "uncertainty", "Optional uncertainty config filename")
    pipe_p.add_argument("-uncertainty", action="store_true", help="Run uncertainty workflow.")
    pipe_p.add_argument(
        "--inspect",
        default=None,
        metavar="PROVIDER",
        help="Also have KonfAI Scout inspect each result, read by PROVIDER (scout, codex, claude-code, anthropic, "
        "openai, mock: see `konfai-apps inspect`); --gt is its reference for a segmentation or a synthesis.",
    )
    pipe_p.add_argument(
        "--allow-cloud-images",
        action="store_true",
        help="Authorise sending views of the cases to the cloud model --inspect names.",
    )

    ft_p = subparsers.add_parser("fine-tune", help="Fine-tune a KonfAI App on a dataset.")
    add_common_args(ft_p, True)
    ft_p.add_argument("name", type=str, help="New KonfAI App display name")
    ft_p.add_argument(
        "--models",
        nargs="+",
        default=[],
        help="Checkpoint name(s) to fine-tune, e.g. 'CV_0 CV_1'. If omitted, the first available "
        "checkpoint is fine-tuned. Each selected checkpoint is fine-tuned independently.",
    )
    ft_p.add_argument("--epochs", type=int, default=10, help="Number of fine-tuning epochs")
    ft_p.add_argument(
        "--it-validation",
        type=int,
        default=1000,
        help="Number of training iterations between validation runs.",
    )
    ft_p.add_argument(
        "--config",
        "--config-file",
        dest="config_file",
        type=str,
        default="Config.yml",
        help="Training configuration filename inside the app.",
    )
    ft_p.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override the learning rate. If omitted, the checkpoint learning rate is resumed and the "
        "scheduler continues; if set, the learning rate restarts from this value.",
    )
    ft_p.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=None,
        help="Override the training batch size (Trainer.Dataset.batch_size). Default: the app config's value.",
    )
    _add_config_overrides(ft_p)
    add_run_options(ft_p, output_format=False)

    bundle_p = subparsers.add_parser(
        "bundle", help="Assemble an app bundle (HF layout), optionally with its model's ONNX graph."
    )
    bundle_p.add_argument("name", type=str, help="Bundle/app variant name (the folder name).")
    bundle_p.add_argument("--out", required=True, help="Output directory; the bundle is written to <out>/<name>/.")
    bundle_p.add_argument("--app-json", required=True, help="Path to the app.json metadata file.")
    bundle_p.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="Config file(s), space-separated: Prediction.yml Evaluation.yml …",
    )
    bundle_p.add_argument(
        "--checkpoint",
        nargs="+",
        default=[],
        help="Checkpoint file(s): CV_0.pt CV_1.pt …, written to the bundle as .safetensors weights; none for an app"
        ' without weights ("models": [] in app.json).',
    )
    bundle_p.add_argument("--model-py", help="Optional custom Model.py to include.")
    bundle_p.add_argument(
        "--support-file",
        action="append",
        default=[],
        metavar="DESTINATION=SOURCE",
        help="Explicit helper file/package/asset directory mapping; paths are relative, directories copy recursively. Repeat for more paths.",
    )
    bundle_p.add_argument(
        "--support-root",
        help="Source root required with --support-file; imports are not recursively discovered.",
    )
    bundle_p.add_argument(
        "--requirements", help="Optional requirements.txt; if omitted, a draft is derived from Model.py imports."
    )
    bundle_p.add_argument(
        "--extension",
        help="The app's extension of KonfAI Edge (a .wasm), copied into the bundle and, with the 'extension' extra"
        " installed, compared with the app's own classes on random pixels.",
    )
    bundle_p.add_argument(
        "--onnx",
        action="store_true",
        help="Also export the model's graph for KonfAI Edge: model.onnx + manifest.json, holding the first"
        " checkpoint's weights (every checkpoint of the same shapes shares the graph).",
    )
    bundle_p.add_argument(
        "--patch-size", type=int, nargs="+", help="Override --onnx patch size (else read from config)."
    )
    bundle_p.add_argument("--in-channels", type=int, help="Override --onnx input channels (else read from config).")
    bundle_p.add_argument("--output-module", help="Named head to export for --onnx (default: those the config writes).")

    publish_p = subparsers.add_parser(
        "publish", help="Upload a local app folder to a Hugging Face repository whose card declares KonfAI."
    )
    publish_p.add_argument("app", help="The local app folder, uploaded as <repo>/<folder name>/.")
    publish_p.add_argument("repo", help="The Hugging Face model repository, 'owner/name', created when missing.")
    publish_p.add_argument(
        "--private", action="store_true", help="Create the repository private; an existing one keeps its visibility."
    )

    replay_p = subparsers.add_parser(
        "replay",
        help="Send a session's journal (konfai-session.jsonl) again to a new session and compare each prediction: "
        "identical, else a Dice or the largest difference. With --app or --set, another app or setting on the same "
        "interactions.",
    )
    replay_p.add_argument("journal", type=local_path, help="The journal of the session to replay.")
    replay_p.add_argument("--app", default=None, help="Another app to replay the interactions with.")
    replay_p.add_argument(
        "-o",
        "--output",
        type=local_path,
        default=None,
        help="Where the replay goes (default: <journal folder>/replay).",
    )
    _add_config_overrides(replay_p)
    add_device(replay_p, download=False)

    list_p = subparsers.add_parser("list", help="List the apps of a repository.")
    list_p.add_argument("repo", help="A Hugging Face repository ('repo_id[@revision]') or a local directory of apps.")
    list_p.add_argument("--task", default=None, help="Only the apps declaring this task.")
    show_p = subparsers.add_parser("show", help="Say what an app runs, what it needs and what --set tunes.")
    show_p.add_argument(
        "app", help="'repo_id:app_name' or a local app folder, '#preset' after it for one of its presets."
    )
    check_p = subparsers.add_parser(
        "check", help="Say what an app supports, each capability run on a case: ok, FAILED or n/a with why."
    )
    check_p.add_argument("app", type=str, help="KonfAI App: repo_id:app_name or a local app folder")
    check_p.add_argument(
        "-i",
        "--inputs",
        type=_input_path,
        nargs="+",
        action="append",
        help="The case the app is run on, as infer takes it. Default: a small gray volume made for the check.",
    )
    _add_gt(check_p, required=False)
    check_p.add_argument(
        "-o",
        "--output",
        type=local_path,
        default=None,
        help="An empty folder that keeps the report (check.json), each command's log and its outputs. Default: none"
        " is kept.",
    )
    add_device(check_p, download=False, quiet=False)
    check_p.add_argument(
        "--no-fine-tune",
        dest="fine_tune",
        action="store_false",
        help="Do not fine-tune the app for one epoch on the case.",
    )
    check_p.add_argument("--timeout", type=float, default=7200.0, help="Seconds each command may take.")

    compare_p = subparsers.add_parser(
        "compare", help="Hold an app's output to the one the authors' own code writes on the same case: OK or FAILED."
    )
    compare_p.add_argument("output", type=local_path, help="The volume the app wrote.")
    compare_p.add_argument("expected", type=local_path, help="The volume the authors' code wrote.")
    compare_p.add_argument(
        "--again",
        type=local_path,
        default=None,
        help="The authors' output from a second run: a method that does not repeat itself is held to its own spread.",
    )
    compare_p.add_argument(
        "--as",
        dest="kind",
        choices=("labels", "instances", "image", "field"),
        default=None,
        help="What the volumes hold. Default: labels for integers, a field for floats with one component an axis, else"
        " an image; a label map stored as floats needs --as labels.",
    )

    preset_p = subparsers.add_parser("preset", help="Keep a preset of your own: a name for a list of --set.")
    preset_sub = preset_p.add_subparsers(dest="preset_command", required=True)
    save_p = preset_sub.add_parser(
        "save",
        help="Save the --set of APP[#PRESET] as a new preset NAME: in your presets file for an app of the Hugging Face "
        "cache, in the app's app.json for a local app folder.",
    )
    save_p.add_argument(
        "app",
        help="The app and the preset it starts from: 'repo_id:app_name#composite', or no '#' for its base config.",
    )
    save_p.add_argument("name", help="The new preset's name: letters, digits, '_' and '-'.")
    save_p.add_argument("--description", default="", help="What the preset is for.")
    _add_config_overrides(save_p)

    download_p = subparsers.add_parser(
        "download", help="Download KonfAI App files from Hugging Face into the local cache."
    )
    download_p.add_argument("app", type=str, help="KonfAI App name, e.g. 'VBoussot/ImpactSynth:AppName'")
    download_p.add_argument(
        "files",
        nargs="*",
        help="File(s) to download, relative to the app folder. When omitted: the whole app, the model files its"
        " app.json lists and the apps it needs, its requirements installed, so that it runs with no network.",
    )
    download_p.add_argument(
        "--no-force-update",
        action="store_true",
        help="Reuse cached files when present instead of refreshing them from the Hub.",
    )

    parser.add_argument("--version", action="version", version=installed_version("konfai-apps", "0+local"))

    _refuse_underscored_options(parser)
    kwargs = vars(parser.parse_args())

    if kwargs.get("command") == "bundle":
        from konfai_apps.bundle import run_bundle_cli

        run_bundle_cli(kwargs)
        return

    if kwargs.get("command") == "download":
        run_download_cli(kwargs)
        return

    if kwargs.get("command") == "publish":
        run_publish_cli(kwargs)
        return

    if kwargs.get("command") == "list":
        print_apps("konfai-apps", list_apps(kwargs["repo"], kwargs["task"]))
        return

    if kwargs.get("command") == "show":
        _show(kwargs["app"])
        return

    if kwargs.get("command") == "replay":
        from .interactive import replay

        journal = Path(kwargs["journal"]).resolve()
        output = Path(kwargs["output"] or journal.parent / "replay").resolve()
        gpu = _gpus(kwargs.get("cpu"), kwargs.get("gpu"))
        report = replay(journal, output, gpu, kwargs["app"], kwargs["config_overrides"])
        (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if kwargs.get("command") == "check":
        from .check import check

        passed = check(
            kwargs["app"],
            kwargs["inputs"],
            kwargs["gt"],
            kwargs["output"],
            kwargs["gpu"],
            kwargs["cpu"],
            kwargs["fine_tune"],
            kwargs["timeout"],
        )
        raise SystemExit(0 if passed else 1)

    if kwargs.get("command") == "compare":
        from .compare import compare

        passed = compare(kwargs["output"], kwargs["expected"], kwargs["again"], kwargs["kind"])
        raise SystemExit(0 if passed else 1)

    if kwargs.get("command") == "preset":
        _save_preset(kwargs["app"], kwargs["name"], kwargs["description"], kwargs["config_overrides"] or [])
        return

    remote = remote_server(kwargs)

    with _command_imports():
        from . import app as app_module

    output_format, seed = kwargs.pop("output_format", None), kwargs.pop("seed", None)
    no_downsample = kwargs.pop("no_downsample", False)
    if kwargs.pop("dense_transforms", False):
        os.environ[app_module.DENSE_TRANSFORMS_ENV] = "1"
    references = kwargs["app"] if isinstance(kwargs["app"], list) else [kwargs["app"]]
    download, force_update = kwargs.pop("download", False), kwargs.pop("force_update", False)

    def make_app(reference: str) -> Any:  # KonfAIApp or KonfAIAppClient: the same methods
        if remote is not None:
            return app_module.KonfAIAppClient(reference, remote)
        return app_module.KonfAIApp(reference, download, force_update)

    session = kwargs.pop("session", False)  # infer's alone: popped before the ensemble's dispatch takes kwargs
    if session and len(references) > 1:
        raise AppRepositoryError("--session runs one app.", "Name one app, or run infer on the inputs.")
    if kwargs["command"] == "infer" and len(references) > 1:
        from .ensemble import infer_references

        config_name, overrides = kwargs.get("prediction_file") or "Prediction.yml", kwargs.pop("config_overrides")
        for key in ("app", "command"):
            kwargs.pop(key)
        declared = {
            reference: {
                name: entry.required for name, entry in _app_info(reference, remote, force_update).get_inputs().items()
            }
            for reference in references
        }
        infer_references(
            references,
            make_app,
            Path(kwargs.pop("output")),
            _combine_of(references, remote, config_name, overrides, force_update),
            kwargs.pop("uncertainty"),
            lambda reference: _with_run_options(  # a member always keeps its stack
                reference, remote, config_name, overrides, output_format, seed, force_update, no_downsample, True
            ),
            inputs_taken(declared, len(kwargs["inputs"])),
            **kwargs,
        )
        return
    kwargs["app"] = references[0]
    if session:
        gpu = _gpus(kwargs.get("cpu"), kwargs.get("gpu"))
        run = {**kwargs, "force_update": force_update, "seed": seed, "output_format": output_format}
        run["no_downsample"] = no_downsample
        _serve_session(kwargs["app"], gpu, remote, run)
        return
    if "config_overrides" in kwargs:  # the commands that run the model: infer, pipeline, fine-tune
        config_name = kwargs.get("prediction_file") or kwargs.get("config_file") or "Prediction.yml"
        kwargs["config_overrides"] = _with_run_options(
            kwargs["app"],
            remote,
            config_name,
            kwargs["config_overrides"],
            output_format,
            seed,
            force_update,
            no_downsample,
            kwargs.get("uncertainty", False),
        )
    konfai_app = make_app(kwargs.pop("app"))

    command = kwargs.pop("command")
    reader = kwargs.get("provider" if command == "inspect" else "inspect")  # who reads an inspection, if any
    if remote is not None and (reader not in (None, "scout", "mock") or kwargs.get("model") or kwargs.get("base_url")):
        raise AppRepositoryError(
            "A server reads with what stays on it: KonfAI Scout's own model (scout) or the heuristic (mock), and "
            "takes no --model or --base-url.",
            "A cloud model reads from this machine, under your login: run without --host.",
        )
    if command == "infer":
        konfai_app.infer(**kwargs)
    elif command == "eval":
        konfai_app.evaluate(**kwargs)
    elif command == "uncertainty":
        konfai_app.uncertainty(**kwargs)
    elif command == "inspect":
        konfai_app.inspect(**kwargs)
    elif command == "pipeline":
        konfai_app.pipeline(**kwargs)
    elif command == "fine-tune":
        kwargs["tmp_dir"] = kwargs["output"]
        konfai_app.fine_tune(**kwargs)


def _configure_server_auth_env(auth: str, token: str | None, token_env: str) -> None:
    """Resolve the bearer token into ``KONFAI_API_TOKEN`` (the variable the server actually reads).

    ``--auth off`` clears it so a leftover ``KONFAI_API_TOKEN`` cannot silently re-enable auth; bearer
    mode copies the token from ``token_env`` (or ``--token``) into ``KONFAI_API_TOKEN`` so a custom
    ``--token-env`` is honoured instead of silently disabling authentication.
    """
    if auth == "off":
        os.environ.pop("KONFAI_API_TOKEN", None)
        return
    if token:
        os.environ[token_env] = token
    resolved = os.environ.get(token_env)
    if not resolved:
        raise SystemExit(f"Auth is enabled but no token found. Set {token_env} or pass --token (dev).")
    os.environ["KONFAI_API_TOKEN"] = resolved


def main_apps_server() -> None:
    """Entry point for launching the KonfAI Apps FastAPI server."""
    try:
        import fastapi  # noqa: F401  # the server app imports it
        import uvicorn
    except ModuleNotFoundError as error:
        raise SystemExit(
            f"konfai-apps-server needs the server extra ({error.name} is missing): pip install 'konfai-apps[server]'"
        ) from None

    parser = argparse.ArgumentParser(description="KonfAI apps server", allow_abbrev=False)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auth", choices=["off", "bearer"], default="bearer", help="Auth mode (default: bearer)")
    parser.add_argument(
        "--token-env", type=str, default="KONFAI_API_TOKEN", help="Env var name holding the bearer token"
    )
    parser.add_argument("--token", type=str, default=None, help="(dev) Bearer token override (NOT recommended in prod)")
    parser.add_argument("--apps", type=Path, required=True, help="Config file listing available apps (json).")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download every app listed in --apps and install its requirements before starting the server.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate all apps listed in --apps (no download) and exit; with --download, download and serve.",
    )
    parser.add_argument(
        "--ssl-certfile",
        dest="ssl_certfile",
        type=Path,
        default=None,
        help="Serve HTTPS with this certificate (PEM).",
    )
    parser.add_argument(
        "--ssl-keyfile",
        dest="ssl_keyfile",
        type=Path,
        default=None,
        help="The certificate's private key (PEM).",
    )

    _refuse_underscored_options(parser)
    args = parser.parse_args()
    if (args.ssl_certfile is None) != (args.ssl_keyfile is None):
        raise SystemExit("--ssl-certfile and --ssl-keyfile go together: HTTPS needs the certificate and its key.")

    _configure_server_auth_env(args.auth, args.token, args.token_env)

    if not args.apps.exists():
        raise SystemExit(f"Config file not found: {args.apps}")

    data = json.loads(args.apps.read_text(encoding="utf-8"))
    if "apps" not in data or not isinstance(data["apps"], list):
        raise SystemExit("Invalid config file: expected a JSON object with an 'apps' list.")

    os.environ["KONFAI_APPS_CONFIG"] = json.dumps(data)
    apps = []
    if args.check or args.download:
        errors = []
        for app_id in data["apps"]:
            try:
                apps.append(get_app_repository_info(str(app_id), True))
                print(f"[KonfAI-Apps] OK: {app_id}", flush=True)
            except Exception as exc:
                errors.append((app_id, str(exc)))
                print(f"[KonfAI-Apps] ERROR: {app_id} -> {exc}", flush=True)

        if errors:
            raise SystemExit("One or more apps are invalid:\n" + "\n".join(f"  - {a}: {err}" for a, err in errors))

        print("[KonfAI-Apps] All apps validated successfully.")
        if not args.download:
            return

    if args.download:
        for app in apps:
            try:
                if isinstance(app, LocalAppRepository):
                    app.download_all(False)
                    print(f"[KonfAI-Apps] Cached: {app.get_name()}", flush=True)
            except Exception as exc:
                print(f"[KonfAI-Apps] Failed to cache '{app.get_name()}': {exc}", flush=True)

    uvicorn.run(
        "konfai_apps.app_server:app",
        host=args.host,
        port=args.port,
        log_level="info",
        reload=False,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        timeout_graceful_shutdown=5,  # a log stream lasts as long as its job, and the jobs stop after the streams
    )
