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

"""Assemble a KonfAI app bundle (the HuggingFace layout) from trained artifacts.

:func:`assemble_bundle` writes the bundle folder (``app.json`` + configs + checkpoints +
optional ``Model.py`` / ``requirements.txt``) and validates the metadata. With ``--onnx``,
:func:`export_graph_into_bundle` also exports the model's graph: ``model.onnx`` + ``manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Callable, Collection, Iterator
from contextlib import suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from konfai.utils.utils import owned_destination, published_checkpoint

from .errors import AppMetadataError

REQUIRED_APP_JSON_KEYS = ["display_name", "description", "short_description", "tta", "mc_dropout"]

# import name -> PyPI package name, for best-effort requirements derivation.
_IMPORT_TO_PYPI = {
    "segmentation_models_pytorch": "segmentation-models-pytorch",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
}
# Already provided by konfai / konfai-apps (and their deps): never emitted as a requirement.
_PROVIDED_MODULES = {"torch", "torchvision", "numpy", "scipy", "yaml", "konfai", "konfai_apps"}


def derive_requirements(py_files: list[str | Path], local: Collection[str] = ()) -> list[str]:
    """Best-effort: the *extra* PyPI requirements imported by custom ``.py`` files.

    Returns third-party packages beyond the standard library, what konfai provides
    (``segmentation_models_pytorch`` kept, ``torch``/``numpy`` dropped) and the ``local`` modules, by the name they are
    imported under. A draft to review.
    """
    import ast

    stdlib = set(sys.stdlib_module_names)
    found: set[str] = set()
    for py_file in py_files:
        for node in ast.walk(ast.parse(Path(py_file).read_bytes())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".")[0]
                if top in stdlib or top in _PROVIDED_MODULES or top.startswith("konfai") or top in local:
                    continue
                found.add(_IMPORT_TO_PYPI.get(top, top.replace("_", "-")))
    return sorted(found)


def _support_relative(value: str, role: str) -> Path:
    """One portable relative name, never a traversal or a Windows drive on a POSIX host."""
    path = Path(value)
    if (
        not value
        or path.is_absolute()
        or PureWindowsPath(value).drive
        or "\\" in value
        or ".." in path.parts
        or path == Path(".")
    ):
        raise AppMetadataError(f"Invalid {role} {value!r}: use a relative path below its declared root.")
    return path


def resolve_support_files(
    support_files: dict[str, str] | None,
    support_root: str | Path | None,
) -> dict[str, Path]:
    """Plan explicitly declared files/directories without importing code or following imports.

    Keys are bundle-relative destinations; values are paths below the required source root.
    Directories expand deterministically. In-root symlinks are copied as regular files, while
    escaping links, cycles and special files are refused before anything is written.
    """
    if not support_files:
        return {}
    if support_root is None:
        raise AppMetadataError("support_root is required when support_files are declared.")
    root = Path(support_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise AppMetadataError(f"Support root is not a directory: {root}")
    planned: dict[str, Path] = {}

    def visit(source: Path, destination: Path, ancestors: set[Path]) -> None:
        try:
            resolved = source.resolve(strict=True)
        except (OSError, RuntimeError) as error:
            raise AppMetadataError(f"Cannot read support path {source}: {error}") from error
        if not resolved.is_relative_to(root):
            raise AppMetadataError(f"Support path {source} escapes support_root {root}.")
        if resolved.is_dir():
            if resolved in ancestors:
                raise AppMetadataError(f"Support directory cycle at {source}.")
            for child in sorted(resolved.iterdir()):
                visit(child, destination / child.name, ancestors | {resolved})
        elif resolved.is_file():
            name = destination.as_posix()
            if name in planned and planned[name] != resolved:
                raise AppMetadataError(f"Different support files would overwrite {name!r}.")
            planned[name] = resolved
        else:
            raise AppMetadataError(f"Support path is not a regular file or directory: {source}")

    for destination, source in sorted(support_files.items()):
        visit(
            root / _support_relative(source, "support source"),
            _support_relative(destination, "support destination"),
            set(),
        )
    _check_file_layout(planned)
    weights = sorted(name for name in planned if name.endswith((".pt", ".safetensors")))
    if weights:
        raise AppMetadataError(
            f"Support files {weights} carry a weight suffix (.pt, .safetensors), which an app reserves for its "
            "models: pass them as checkpoints, or store the data under another extension."
        )
    return dict(sorted(planned.items()))


def _check_file_layout(files: dict[str, Any]) -> None:
    """Refuse two bundle paths that one file system would hold as one: a file that is another's folder, or two
    paths, a file's or a folder on the way to one, telling apart by case alone (a file system may tell no case
    apart)."""
    spelled: dict[str, str] = {}
    for name in files:
        for path in [PurePosixPath(name), *list(PurePosixPath(name).parents)[:-1]]:
            if (held := spelled.setdefault(path.as_posix().lower(), path.as_posix())) != path.as_posix():
                raise AppMetadataError(
                    f"Bundle paths collide: {held!r} and {path.as_posix()!r} are one file on a file system telling"
                    " no case apart."
                )
    folded = {name.lower() for name in files}
    for name in files:
        for parent in PurePosixPath(name).parents:
            if parent.as_posix().lower() in folded:
                raise AppMetadataError(f"Bundle paths collide: {parent.as_posix()!r} is both a file and a directory.")


def _konfai_scalar_globals() -> list[Any]:
    """The non-tensor types a KonfAI run pickles into its checkpoint (epoch counters as numpy scalars, config
    floats as ruamel scalars): let through the weights-only unpickler, which holds no code of its own."""
    import numpy as np
    from numpy._core import multiarray

    allowed: list[Any] = [np.dtype, np.ndarray, multiarray.scalar, multiarray._reconstruct]
    allowed += [getattr(np.dtypes, name) for name in dir(np.dtypes) if name.endswith("DType")]
    try:
        from ruamel.yaml.anchor import Anchor  # every ruamel scalar carries one
        from ruamel.yaml.scalarbool import ScalarBoolean
        from ruamel.yaml.scalarfloat import ScalarFloat
        from ruamel.yaml.scalarint import ScalarInt
        from ruamel.yaml.scalarstring import ScalarString

        allowed += [ScalarFloat, ScalarInt, ScalarBoolean, ScalarString, Anchor]
    except ImportError:  # pragma: no cover - ruamel is a KonfAI dependency
        pass
    return allowed


def _publish_weights(checkpoint: Path, target: Path) -> None:
    """Publish a checkpoint as weights only. A run's ``.pt`` is read without unpickling objects
    (packaging may run in a server process, and a run's checkpoint holds tensors and primitives only);
    a ``.safetensors`` is copied as it is once its names are KonfAI weight names, so one in another
    layout is refused here rather than at inference."""
    import torch
    from konfai.utils.runtime import check_weights, save_weights

    try:
        if checkpoint.suffix != ".safetensors":
            # weights only, plus the scalar types a KonfAI run writes beside its tensors (numpy scalars, ruamel
            # floats): the bare unpickler refused every run's own checkpoint; any other object is still refused
            with torch.serialization.safe_globals(_konfai_scalar_globals()):
                save_weights(torch.load(checkpoint, map_location="cpu", weights_only=True), target)
            return
        check_weights(checkpoint)
    except Exception as exc:
        raise AppMetadataError(f"'{checkpoint}' does not load as KonfAI weights: {exc}") from exc
    shutil.copy(checkpoint, target)


def assemble_bundle(
    name: str,
    out_dir: str | Path,
    app_json: str | Path,
    configs: list[str],
    checkpoints: list[str],
    model_py: str | None = None,
    requirements: str | None = None,
    support_files: dict[str, str] | None = None,
    support_root: str | Path | None = None,
    extension: str | Path | None = None,
    finish: Callable[[Path], None] | None = None,
) -> Path:
    """Assemble ``<out_dir>/<name>/`` in the standard app-bundle layout.

    Validates that ``app.json`` has the required keys and that its ``models`` list (if
    present) matches the provided checkpoints; fills ``models`` from the checkpoints
    otherwise. Two checkpoints (or two configs) that would land under one bundle filename are
    refused before anything is written: a flat copy kept the last one and the manifest named both.

    The export is assembled in a staging directory beside the bundle before its files are replaced. An
    existing bundle keeps the files the export does not write (a user's notes, a picture), except the
    checkpoints its previous ``app.json`` declared and the new export does not: those are the
    previous export's, and left in place they were what the default inference picked up.
    ``support_files`` explicitly maps bundle-relative destinations to files/directories below
    ``support_root`` (required with this option). Only these paths are copied; imports and asset
    references are not recursively inferred. The manifest records the expanded managed files.
    ``extension``, the app's extension of KonfAI Edge, lands under its own name. ``finish`` runs on the bundle the
    export makes, a copy beside it that then takes its place: what it writes there goes in with it, and what it raises
    leaves the bundle as it was. The copy links the checkpoints, which ``finish`` reads or replaces whole, never
    writes in place, and copies every other file. Returns the bundle directory.
    """
    metadata: dict[str, Any] = json.loads(Path(app_json).read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_APP_JSON_KEYS if key not in metadata]
    if missing:
        raise AppMetadataError(f"app.json is missing required keys: {', '.join(missing)}")

    # A run's .pt is published as weights only (.safetensors), under its own stem.
    checkpoint_names = [published_checkpoint(Path(c).name) for c in checkpoints]
    config_names = [Path(c).name for c in configs]
    for kind, names in (("checkpoints", checkpoint_names), ("configs", config_names)):
        colliding = sorted({item for item in names if names.count(item) > 1})
        if colliding:
            raise AppMetadataError(
                f"Two {kind} would land under the same bundle filename {colliding} and overwrite each other. "
                "Rename them (fold0_best.pt, fold1_best.pt) before packaging."
            )
    declared = [published_checkpoint(str(m)) for m in metadata.get("models", [])]
    if declared and sorted(declared) != sorted(checkpoint_names):
        raise AppMetadataError(
            f"app.json 'models' {declared} does not match the provided checkpoints {checkpoint_names}",
        )
    metadata["models"] = declared or checkpoint_names

    if _support_relative(name, "bundle name").name != name:
        raise AppMetadataError("Bundle name must be a single directory name.")
    if name.startswith("."):
        raise AppMetadataError(
            f"Bundle name {name!r} starts with '.', which names the command's own folders beside it."
        )
    support = resolve_support_files(support_files, support_root)
    files: dict[str, Path | None] = {"app.json": None}

    def add(destination: str, source: str | Path) -> None:
        path = Path(source).resolve(strict=True)
        if destination in files and files[destination] != path:
            raise AppMetadataError(f"Different bundle files would overwrite {destination!r}.")
        files[destination] = path

    for source in configs:
        add(Path(source).name, source)
    for source, published in zip(checkpoints, checkpoint_names, strict=True):
        add(published, source)
    if model_py is not None:
        add("Model.py", model_py)
    if requirements is not None:
        add("requirements.txt", requirements)
    for destination, planned in support.items():
        add(destination, planned)
    if extension is not None:
        add(Path(extension).name, extension)
    given = dict(zip(checkpoint_names, checkpoints, strict=True))
    _check_file_layout(files)
    metadata["support_files"] = sorted(support)
    bundle = Path(out_dir) / name
    bundle = bundle.resolve() if bundle.is_symlink() else bundle  # a bundle reached by a link: where it leads
    staging = bundle.with_name(f".{bundle.name}.staging-{os.getpid()}")
    update = bundle.with_name(f".{bundle.name}.update-{os.getpid()}")
    previous = bundle.with_name(f".{bundle.name}.previous")  # no process's own: the next one finds it
    if previous.exists() and not bundle.exists():
        previous.rename(bundle)  # an earlier update left the bundle only there
    for scratch in (staging, update, previous):
        if scratch.exists():
            try:
                shutil.rmtree(scratch)
            except OSError as error:
                raise AppMetadataError(
                    f"{scratch} is left from an earlier update and cannot be removed ({error}).",
                    "Remove it, then package again.",
                ) from error
    try:
        held = json.loads((bundle / "app.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        held = {}
    staging.mkdir(parents=True)
    try:
        for destination, staged in files.items():
            if staged is not None:
                target = staging / destination
                target.parent.mkdir(parents=True, exist_ok=True)
                if destination in given:  # by the name it was given, which the Hugging Face cache links to a blob
                    _publish_weights(Path(given[destination]), target)
                else:
                    shutil.copy(staged, target)
        # The graphs an earlier export wrote stay KonfAI Edge's own while the bundle holds them, and leave it with the
        # weights they were exported from, which they read in the checkpoint's file.
        stated = set(metadata.pop("portable_assets", []))
        graphs = exported_graphs(bundle)
        written = {"manifest.json", *graphs} if graphs else set()
        portable = written.union(held.get("portable_assets", []))
        kept = {name for name in portable | stated if (bundle / name).is_file()} - files.keys()
        kept.difference_update(held.get("support_files", []))
        if graphs and not all(_same_weights(staging / name, bundle / name) for name in held.get("models", [])):
            kept -= written
        dropped = portable - kept
        if portable := kept | (stated & files.keys()):
            metadata["portable_assets"] = sorted(portable)
        (staging / "app.json").write_text(json.dumps(metadata, indent=2))
        if finish is None:
            _replace_bundle(staging, bundle, dropped)
            return bundle
        # The update is finished on the bundle it makes, which then takes the bundle's place: the bundle as it was,
        # every file the export reads beside the staged ones, none of those the update drops.
        if bundle.exists():
            linked = {Path(str(name)).as_posix() for name in held.get("models", [])}
            shutil.copytree(
                bundle, update, symlinks=True, copy_function=lambda src, dst: _carried(bundle, linked, src, dst)
            )
            # A link into the bundle, by its absolute path or out of it and back, reads the update's file there, as the
            # bundle published will.
            for link in [path for path in update.rglob("*") if path.is_symlink()]:
                # What the link names, its folders read as the system reads them, its last part not followed: a chain
                # of links into the bundle is kept a chain.
                named = Path(_read_link(link))
                folder = bundle.absolute() / link.relative_to(update).parent
                last = named.name not in ("", ".", "..")
                target = Path(os.path.realpath(folder / (named.parent if last else named))) / (
                    named.name if last else ""
                )
                for spelled in {bundle.absolute(), bundle.resolve()}:
                    if target.is_relative_to(spelled):
                        link.unlink()
                        link.symlink_to(os.path.relpath(update / target.relative_to(spelled), link.parent))
                        break
        _replace_bundle(staging, update, dropped)
        finish(update)
        if bundle.exists():
            bundle.rename(previous)
            try:
                update.rename(bundle)
            except OSError:
                previous.rename(bundle)  # the update refused its place: the bundle takes its own back
                raise
            # The update has its place: a copy of the old bundle left behind fails nothing, the next one removes it.
            shutil.rmtree(previous, ignore_errors=True)
        else:
            update.rename(bundle)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(update, ignore_errors=True)
    return bundle


def _import_path(entries: list[str], bundle: Path, update: Path) -> list[str]:
    """The import path a bundle's update is checked under: the update first, then each of ``entries`` absolute, the
    empty one the caller's working folder, one inside the bundle its counterpart in the update."""
    held = Path(os.path.realpath(bundle))
    path = [str(update.absolute())]
    for entry in entries:
        real = Path(os.path.realpath(entry or "."))
        path.append(
            str(update.absolute() / real.relative_to(held))
            if real.is_relative_to(held)
            else str(Path(entry or ".").absolute())
        )
    return path


def _exported(name: str) -> bool:
    """Whether the graph export writes a file of ``name`` beside the configs: its manifest or a graph; in any case, a
    file system telling no case apart."""
    return name.lower() == "manifest.json" or name.lower().endswith(".onnx")


def _finish_update(spec: dict[str, Any]) -> None:
    """The graph export and the extension's check of a bundle's update (:func:`run_bundle_cli`), run in an
    interpreter of its own whose working folder is the update: the app's modules are the update's, none another
    process imported. Writes to ``spec["report"]`` the artifact exported, the classes checked (``None``: not checked,
    wasmtime missing) or the refusal."""
    from konfai.utils.errors import KonfAIError

    from .extension import check_extension

    update = Path.cwd()
    report: dict[str, Any] = {}
    try:
        if spec["onnx"]:
            artifact = export_graph_into_bundle(
                update,
                checkpoints=spec["checkpoints"],
                patch_size=spec["patch_size"],
                in_channels=spec["in_channels"],
                output_module=spec["output_module"],
                data=spec["data"],
            )
            report["artifact"] = artifact.relative_to(update).as_posix()
        if spec["extension"]:
            # Every config KonfAI Edge runs that the bundle holds once updated, passed or kept, runs with the
            # extension. A config is told by its root: a Predictor's or an Evaluator's (Evaluation.yml,
            # Uncertainty.yml) is run, a Trainer's (Config.yml) never, nor a file that reads as no YAML. The bytes
            # checked are the ones the bundle takes.
            configs = [
                config
                for config in sorted([*update.glob("*.yml"), *update.glob("*.yaml")])
                if _run_by_konfai_edge(config)
            ]
            extension = update / spec["extension"]
            try:
                report["checked"] = check_extension(extension, configs)
            except ModuleNotFoundError as error:
                if error.name != "wasmtime":
                    raise
                report["checked"] = None
    except KonfAIError as error:
        report["refused"] = [str(part) for part in error.args]
        raise SystemExit(1) from error
    finally:
        Path(spec["report"]).write_text(json.dumps(report))


def _run_by_konfai_edge(config: Path) -> bool:
    """Whether ``config`` is one KonfAI Edge runs: a file, a Predictor's or an Evaluator's, told by its root."""
    from konfai.utils.config import _load_tree
    from konfai.utils.errors import ConfigError

    if not config.is_file():
        return False
    try:
        loaded = _load_tree(config)
    except (UnicodeDecodeError, ConfigError):  # no text, or no YAML: nothing KonfAI Edge reads
        return False
    return isinstance(loaded, dict) and ("Predictor" in loaded or "Evaluator" in loaded)


def _read_link(link: Path) -> str:
    r"""What ``link`` names. Windows reads an absolute target back in its extended form, ``\\?\C:\...`` (``\\?\UNC\``
    for a share), in which no path of the bundle is spelled: it is read as the absolute path it extends. Any other
    extended form (a volume named by its GUID) extends none, and stays."""
    named = os.readlink(link)
    if os.name != "nt" or not named.startswith("\\\\?\\"):
        return named
    plain = "\\" + named[7:] if named.startswith("\\\\?\\UNC\\") else named[4:]
    return plain if os.path.isabs(plain) else named


def _carried(bundle: Path, checkpoints: Collection[str], source: str, target: str) -> None:
    """A file of ``bundle`` into the update an export finishes: a link for a checkpoint its app.json declares
    (``checkpoints``), which the export and the check only read, a copy for any other file, which the app's code they
    run may write in place, or a copy where the system makes no link."""
    if Path(source).relative_to(bundle).as_posix() in checkpoints:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def _same_weights(one: Path, other: Path) -> bool:
    """Whether both checkpoints are there and hold the same weights at the same place, where a graph reads them: a
    ``.safetensors`` lists its metadata in another order at each write, so its header is compared once read."""
    if not (one.is_file() and other.is_file()) or one.stat().st_size != other.stat().st_size:
        return False
    with one.open("rb") as a, other.open("rb") as b:
        if one.suffix == ".safetensors":
            length = a.read(8)
            size = int.from_bytes(length, "little")
            if b.read(8) != length or json.loads(a.read(size)) != json.loads(b.read(size)):
                return False
        return hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()


def _replace_bundle(staging: Path, bundle: Path, dropped: Collection[str]) -> None:
    """Move the staged export over ``bundle``: a fresh bundle is the staging directory renamed; an
    existing one takes every staged file and loses the checkpoints and the support files its previous
    ``app.json`` declared, and the portable assets ``dropped``, that are not staged."""
    if not bundle.exists():
        staging.rename(bundle)
        return
    previous = [*dropped]
    try:
        old_metadata = json.loads((bundle / "app.json").read_text(encoding="utf-8"))
        previous += [str(m) for m in old_metadata.get("models", [])] + [
            str(path) for path in old_metadata.get("support_files", [])
        ]
    except (OSError, ValueError):
        pass
    staged_files = sorted(path for path in staging.rglob("*") if path.is_file())
    retained = {(bundle / path.relative_to(staging)).resolve() for path in staged_files}
    obsolete: dict[Path, Path] = {}  # by resolved path: two spellings of one file unlink once
    for name in sorted(set(previous)):
        target = bundle / name
        if Path(name).is_absolute() or not target.resolve().is_relative_to(bundle.resolve()):
            raise AppMetadataError(
                f"Previous app.json declares managed file {name!r} outside the bundle; "
                "correct its models/support_files lists before replacing this export."
            )
        if target.resolve() in retained:
            continue  # './model.pt' and 'model.pt' can name the same retained checkpoint.
        if target.is_file():
            obsolete.setdefault(target.resolve(), target)
    removable = set(obsolete)
    # A name telling apart from a kept one by case alone is one file on a file system telling no case apart, and the
    # kept one is the one konfai reads by its name on the others.
    gone = {target.relative_to(bundle).as_posix() for target in obsolete.values()}
    kept = {name for path in bundle.rglob("*") if (name := path.relative_to(bundle).as_posix()) not in gone}
    folded = {name.lower(): name for name in kept}
    for staged in staged_files:
        brought = PurePosixPath(staged.relative_to(staging).as_posix())
        for piece in [brought, *list(brought.parents)[:-1]]:
            other = folded.get(piece.as_posix().lower())
            if other is not None and other != piece.as_posix():
                raise AppMetadataError(
                    f"Bundle paths collide: {other!r} kept and {piece.as_posix()!r} brought are one file on a file"
                    " system telling no case apart.",
                    "Spell it as the bundle does, or remove the kept one.",
                )
    # Preflight the entire update: never write through a destination's symlink or replace a user's
    # file or directory. A managed file this export no longer declares may become a directory.
    for staged in staged_files:
        target = bundle / staged.relative_to(staging)
        for part in [target, *target.parents]:
            if part == bundle:
                break
            if part.is_symlink():
                raise AppMetadataError(f"Bundle destination contains a symlink: {part}")
            if part != target and part.exists() and not part.is_dir() and part.resolve() not in removable:
                raise AppMetadataError(f"Bundle destination parent is not a directory: {part}")
        if target.is_dir():
            raise AppMetadataError(f"Bundle destination is a directory, not a file: {target}")
    for target in obsolete.values():
        target.unlink()
    for staged in sorted(staged_files, key=lambda path: path.name == "app.json"):
        target = bundle / staged.relative_to(staging)
        target.parent.mkdir(parents=True, exist_ok=True)
        staged.replace(target)
    shutil.rmtree(staging)


def export_graph_into_bundle(
    bundle: str | Path,
    *,
    checkpoints: list[str] | None = None,
    patch_size: list[int] | None = None,
    in_channels: int | None = None,
    prediction_config: str = "Prediction.yml",
    output_module: str | None = None,
    root: str = "Predictor",
    data: str | Path | None = None,
) -> Path:
    """Export the model of the bundle's prediction config as ``model.onnx`` + ``manifest.json`` beside it
    (:func:`konfai.export.export_prediction`), reading the weights of the first of ``checkpoints`` in its file (holding
    the config's own for none): a checkpoint of the same shapes is the same graph, which KonfAI Edge loads its weights
    into. One of other shapes (a model whose ``load`` builds a layer to the checkpoint's) is a graph of its own,
    ``model_<n>.onnx``, one per architecture, which the manifest's ``members`` names by the checkpoint's file. A model
    naming sub-networks (``Model.graphs``) is a graph per sub-network instead, which the manifest names, as its forward
    calls them on the cases of the config's dataset, a relative one read from the folder ``data`` (the working one for
    ``None``). Records the files under app.json's ``portable_assets``. Returns the graph's path, the manifest's for sub-networks."""
    from konfai.export import export_prediction, staged_files

    bundle = Path(bundle)
    config_path = bundle / prediction_config
    if not config_path.exists():
        raise AppMetadataError(f"prediction config '{prediction_config}' not found in bundle {bundle}")

    def export(weights: Path | None, into: Path) -> tuple[Path, dict[str, Any]]:
        return export_prediction(
            config_path,
            into,
            weights,
            patch_size=patch_size,
            in_channels=in_channels,
            output_module=output_module,
            root=root,
            data=data,
        )

    sources = [
        Path(name) if Path(name).is_absolute() else _bundle_checkpoint(bundle, name) for name in checkpoints or []
    ]
    # a graph per architecture, the first checkpoint's model.onnx: settled before anything is written
    architectures: dict[frozenset[tuple[str, tuple[int, ...]]], str] = {}
    stems = [
        architectures.setdefault(
            _shapes(source) if len(sources) > 1 else frozenset(),  # a checkpoint alone is read once, by the export
            f"model_{len(architectures)}" if architectures else "model",
        )
        for source in sources
    ]
    metadata = bundle / "app.json"
    held = json.loads(metadata.read_text(encoding="utf-8")) if metadata.exists() else {}
    portable = set(held.get("portable_assets", []))
    if taken := sorted(
        f"{stem}.onnx"
        for stem in set(stems) - {"model"}
        if (bundle / f"{stem}.onnx").exists() and f"{stem}.onnx" not in portable
    ):
        raise AppMetadataError(
            f"The export of a checkpoint of its own shapes would replace {', '.join(taken)}, a file of the app."
        )
    earlier = exported_graphs(bundle)
    named: dict[str, set[str]] = {}
    for source, stem in zip(sources, stems, strict=True):
        named.setdefault(source.name, set()).add(stem)
    if clashing := sorted(name for name, of in named.items() if len(of) > 1):
        raise AppMetadataError(
            f"Checkpoints of other shapes share the file name {', '.join(clashing)}, by which the manifest names "
            "their graph."
        )
    with staged_files(bundle) as staging:  # every graph exported before one is installed
        onnx_path, manifest = export(next(iter(sources), None), staging)
        forward = manifest.get("forward", {})
        graphs = [*forward.get("graphs", {}).values()]
        # ponytail: a constant computed from a weight before the forward (a buffer the model fills on load) is not seen
        if len(sources) > 1 and (
            manifest.get("unnamed") or (graphs and manifest["parameters"] and not any(forward["parameters"].values()))
        ):
            raise AppMetadataError(
                f"The graphs of {', '.join(manifest.get('unnamed') or forward['graphs'])} hold weights of the model "
                "that are none of the sub-network's own, as constants: the other checkpoints would answer with the "
                "first's.",
                "Give each sub-network Model.graphs names the weights it reads, or its forward them as an input.",
            )
        members = {source.name: stem for source, stem in zip(sources, stems, strict=True) if stem != "model"}
        if members and graphs:
            raise AppMetadataError(
                "The checkpoints differ in shapes, and the model's forward is a graph per sub-network (Model.graphs), "
                "which an export holds for one architecture."
            )
        for stem in sorted(set(members.values())):
            source = next(source for source, named in zip(sources, stems, strict=True) if named == stem)
            path, own = export(source, staging / stem)
            path.replace(staging / f"{stem}.onnx")
            for held, others in manifest["conditions"].items():
                others += [condition for condition in own["conditions"][held] if condition not in others]
            if manifest.get("patch_combine") and any(
                own.get(key) != manifest.get(key) for key in ("output", "outputs")
            ):
                raise AppMetadataError(
                    f"The checkpoint '{source.name}' has other output channels than the first, and a patch_combine of "
                    "the app is exported as one graph, traced on the first's."
                )
        if members:
            written = json.loads((staging / "manifest.json").read_text())
            written |= {"members": members, "conditions": manifest["conditions"]}
            (staging / "manifest.json").write_text(json.dumps(written, indent=2))
        exported = dict(zip(reversed(stems), reversed(sources), strict=True))  # each architecture's first
        for path in staging.glob("*.onnx"):
            checkpoint = exported.get(path.stem, next(iter(sources), None))
            if checkpoint and checkpoint.parent == bundle and checkpoint.suffix == ".safetensors":
                _read_weights_beside(path, checkpoint)
        produced = {path.name for path in staging.iterdir() if path.is_file()}
    stale = (portable & earlier) - produced
    for name in stale:
        (bundle / name).unlink(missing_ok=True)
    return _declare_portable_assets(bundle, bundle / onnx_path.name, {bundle / name for name in produced}, stale)


def _read_weights_beside(graph: Path, checkpoint: Path) -> None:
    """Have ``graph`` read each weight in ``checkpoint``, the ``.safetensors`` published beside it, where that file holds
    it (ONNX's external data: a file, an offset, a length): an app holds its weights once. A weight is found by what it
    holds, not by its name: a graph of an app's own ``Model.graphs`` may name none as the checkpoint does. What the
    checkpoint does not hold to the bit stays in the graph."""
    import onnx

    model = onnx.load(str(graph))
    held: dict[bytes, int] = {}
    with checkpoint.open("rb") as file:
        start = 8 + int.from_bytes(file.read(8), "little")
        tensors = json.loads(file.read(start - 8))
        tensors.pop("__metadata__", None)
        for begin, end in (tensor["data_offsets"] for tensor in tensors.values()):
            file.seek(start + begin)
            held.setdefault(hashlib.sha256(file.read(end - begin)).digest(), start + begin)
    for weight in model.graph.initializer:
        length = len(weight.raw_data)
        if length < 1024:  # what onnx.save_model keeps in the graph
            continue
        offset = held.get(hashlib.sha256(weight.raw_data).digest())
        if offset is not None:
            onnx.external_data_helper.set_external_data(weight, checkpoint.name, offset, length)
            weight.ClearField("raw_data")
    onnx.save(model, str(graph))


def _graphs_named(node: Any, under: str = "") -> Iterator[str]:
    """The graphs ``node`` names, each the value of a key that names one or an entry of a key that maps several.
    The arguments of a class name none."""
    if isinstance(node, str):
        if under in ("model", "members", "graphs", "enter"):
            yield f"{node.removesuffix('.onnx')}.onnx"
    elif isinstance(node, list):
        for value in node:
            yield from _graphs_named(value, under)
    elif isinstance(node, dict):
        for key, value in node.items():
            if key not in ("params", "Model"):
                yield from _graphs_named(value, under if under in ("members", "graphs", "enter") else key)


def _written_by_export(file: Path, key: str) -> dict[str, Any]:
    """What ``file`` holds where an export wrote it, which ``key`` tells: a file of the app's own holds nothing here."""
    with suppress(OSError, ValueError, TypeError):
        held = json.loads(file.read_text(encoding="utf-8"))
        if key in held:
            return held
    return {}


def exported_graphs(bundle: Path) -> set[str]:
    """The graphs the ``manifest.json`` of the export into ``bundle`` names; none for a manifest of the app's own."""
    return {*_graphs_named(_written_by_export(bundle / "manifest.json", "konfai_edge_manifest"))}


def _shapes(checkpoint: Path) -> frozenset[tuple[str, tuple[int, ...]]]:
    """The network, name and shape of every weight ``checkpoint`` holds, read as the export loads it."""
    from konfai.utils.runtime import safe_torch_load

    models = safe_torch_load(checkpoint, "cpu")["Model"]
    return frozenset(
        (f"{network}/{key}", tuple(value.shape)) for network, state in models.items() for key, value in state.items()
    )


def _bundle_checkpoint(bundle: Path, name: str) -> Path:
    """The bundle's checkpoint ``name``, found as konfai-apps finds it: as spelled, else as published (a ``.pt``
    is a ``.safetensors`` in a bundle), else with a weight suffix added, ``.safetensors`` before ``.pt`` (an older
    bundle's)."""
    from konfai_apps.app_repository import WEIGHTS

    path = bundle / Path(name).name
    if path.exists():
        return path
    if path.name.endswith(WEIGHTS):
        return bundle / published_checkpoint(path.name)
    candidates = [path.with_name(path.name + suffix) for suffix in WEIGHTS]
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


def _declare_portable_assets(bundle: Path, artifact: Path, produced: set[Path], gone: Collection[str] = ()) -> Path:
    """Record in the bundle's ``app.json`` the files only KonfAI Edge consumes (the ONNX graph and its
    manifest), so a native run does not copy them into its workspace
    (``download_inference``), less those ``gone``. Only artifacts this export produced receive a role: a custom native
    app can already depend on another ONNX file. The core exporter returns self-contained models
    and removes their external-data sidecars. Returns ``artifact`` unchanged."""
    metadata_path = bundle / "app.json"
    if not metadata_path.exists():
        return artifact
    portable = {path.resolve().relative_to(bundle.resolve()).as_posix() for path in produced if path.is_file()}
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return artifact
    declared = [str(name) for name in metadata.get("portable_assets", [])]
    metadata["portable_assets"] = sorted((set(declared) | portable) - set(gone))
    owned_destination(metadata_path).write_text(json.dumps(metadata, indent=2))
    return artifact


def run_bundle_cli(args: dict[str, Any]) -> None:
    """Entry point for the ``konfai-apps bundle`` subcommand."""
    support: dict[str, str] = {}
    for declaration in args.get("support_file", []):
        if "=" not in declaration:
            raise AppMetadataError("--support-file expects DESTINATION=SOURCE, both relative paths.")
        destination, source = declaration.split("=", 1)
        if destination in support and support[destination] != source:
            raise AppMetadataError(f"Conflicting --support-file mappings for {destination!r}.")
        support[destination] = source
    out = Path(args["out"]) / args["name"]
    out = out.resolve() if out.is_symlink() else out  # as assemble_bundle reads it
    report: dict[str, Any] = {}
    named = Path(args["extension"]).name if args.get("extension") else None
    if named is not None and (named.lower() == "requirements.txt" or _exported(named)):
        raise AppMetadataError(
            f"The extension {named} takes the name of a file the bundle command writes.",
            "Name the extension apart from the requirements, the manifest and the graph.",
        )
    # The bundle the update makes, where it holds a Model.py and no requirements.txt (passed, a support file, or the
    # author's it keeps), gets one drafted from its imports, less its own modules. Packaging deliberately does not
    # execute code to discover dependencies: the draft is reviewed.
    planned = set(resolve_support_files(support, args.get("support_root")))
    left = out.with_name(f".{out.name}.previous")  # the bundle an earlier update left aside, which it takes back
    held = [folder for folder in (out, left) if folder.is_dir()][:1]
    drafting = not args.get("requirements") and "requirements.txt" not in planned
    drafting = drafting and bool(
        args.get("model_py") or "Model.py" in planned or any((folder / "Model.py").is_file() for folder in held)
    )
    drafted: list[str] = []

    def draft(update: Path) -> None:
        # konfai-apps installs requirements.txt by that name, a file: one of another case, brought or kept, is none.
        if odd := [
            p.name for p in update.iterdir() if p.name != "requirements.txt" and p.name.lower() == "requirements.txt"
        ]:
            raise AppMetadataError(
                f"{odd[0]} is named apart from requirements.txt, the name konfai-apps installs.",
                "Name it requirements.txt, or pass it with --requirements.",
            )
        if os.path.lexists(update / "requirements.txt") and not (update / "requirements.txt").is_file():
            raise AppMetadataError(
                "The bundle's requirements.txt is no file.", "Remove it, or pass the requirements with --requirements."
            )
        if (update / "Model.py").is_file() and not os.path.lexists(update / "requirements.txt"):
            # What an import resolves to in the bundle: a module file, or a package (its __init__.py) of the name.
            local = {path.stem for path in update.glob("*.py") if path.is_file()} | {
                path.parent.name for path in update.glob("*/__init__.py") if path.is_file()
            }
            drafted[:] = derive_requirements([update / "Model.py"], local)
        if drafted:
            owned_destination(update / "requirements.txt").write_text("\n".join(drafted) + "\n")

    def export_and_check(update: Path) -> None:
        """The graph export and the extension's check, on the bundle the update makes, in an interpreter of their
        own (:func:`_finish_update`): the bundle takes neither until both are done."""
        spec: dict[str, Any] = {
            "onnx": bool(args.get("onnx")),
            "checkpoints": [Path(c).name for c in args["checkpoint"]] if args.get("checkpoint") else None,
            "patch_size": args.get("patch_size"),
            "in_channels": args.get("in_channels"),
            "output_module": args.get("output_module"),
            "data": str(Path.cwd()),
            "extension": Path(args["extension"]).name if args.get("extension") else None,
        }
        with tempfile.TemporaryDirectory() as scratch:
            told = Path(scratch) / "report.json"
            spec["report"] = str(told)
            # The check is loaded first, its modules Python's and the packages'; then the app's are the update's
            # (:func:`_import_path`), as when the app runs. Bytecode neither written into the update nor read from it,
            # but under a folder of its own. Its output in UTF-8: off a console Windows gives it the ANSI code page,
            # which holds few of the characters the app's modules may print.
            env = {
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPYCACHEPREFIX": str(Path(scratch) / "bytecode"),
                "PYTHONIOENCODING": "utf-8",
            }
            path = _import_path(sys.path, out, update)
            app = [entry for entry in path if Path(entry).is_relative_to(update.absolute())]
            env["PYTHONPATH"] = os.pathsep.join(entry for entry in path if entry not in app)
            code = (
                "import json, sys; from konfai_apps.bundle import _finish_update;"
                " sys.path[:0] = json.loads(sys.argv[2]); _finish_update(json.loads(sys.argv[1]))"
            )
            command = [sys.executable, "-P", "-c", code, json.dumps(spec), json.dumps(app)]
            done = subprocess.run(command, cwd=update, env=env, check=False)  # nosec B603
            if told.is_file():
                report.update(json.loads(told.read_text()))
        if done.returncode:
            raise AppMetadataError(*report.get("refused", ["The update's export or check failed, as told above."]))
        # Each stage asked for told what it did: one that ends the interpreter early is no export, no check.
        if (spec["onnx"] and "artifact" not in report) or (spec["extension"] and "checked" not in report):
            raise AppMetadataError("The update's export or check did not finish: the bundle is as it was.")

    checking = bool(args.get("onnx") or args.get("extension"))

    def finish(update: Path) -> None:
        if drafting:
            draft(update)
        if checking:
            export_and_check(update)

    graphs = exported_graphs(out)
    bundle = assemble_bundle(
        name=args["name"],
        out_dir=args["out"],
        app_json=args["app_json"],
        configs=args["config"],
        checkpoints=args["checkpoint"],
        model_py=args.get("model_py"),
        requirements=args.get("requirements"),
        support_files=support,
        support_root=args.get("support_root"),
        # The app's extension of KonfAI Edge rides in the bundle, once it holds what the classes do.
        extension=args.get("extension"),
        finish=finish if drafting or checking else None,
    )
    print(f"[KonfAI-Apps] Bundle assembled at {bundle}")
    if "artifact" in report:
        print(f"[KonfAI-Apps] Model graph exported: {bundle / report['artifact']}")
    elif graphs and not exported_graphs(bundle):
        print("[KonfAI-Apps] The graph of the earlier weights is removed: --onnx exports the model's again.")
    if "checked" in report:
        names = ", ".join(dict.fromkeys(report["checked"] or [])) or "no class of the app"
        print(
            f"[KonfAI-Apps] Extension checked against: {names}"
            if report["checked"] is not None
            else "[KonfAI-Apps] Extension not checked: install konfai-apps[extension] to compare it with the classes."
        )
    if drafted:
        print(f"[KonfAI-Apps] Drafted requirements.txt (review!): {', '.join(drafted)}")
