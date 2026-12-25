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

"""Configuration helpers that map YAML trees to KonfAI Python objects."""

import collections
import difflib
import functools
import inspect
import logging
import os
import posixpath
import re
import shutil
import stat
import sys
import time
import types
import typing
import uuid
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

import ruamel.yaml
import ruamel.yaml.constructor
from ruamel.yaml.comments import CommentedMap as _CommentedMap
from ruamel.yaml.error import CommentMark
from ruamel.yaml.tokens import CommentToken

from konfai.utils.errors import ConfigError, KonfAIWarning
from konfai.utils.utils import environment_variable

_log = logging.getLogger(__name__)

#: ``owner/name[@revision]:path``: a file of a Hugging Face model repository.
_HUB_FILE = re.compile(r"^(?P<repo>[\w.-]+/[\w.-]+)(?:@(?P<revision>[^:]+))?:(?P<path>[^:]+)$")
#: A file of the Hub: its repository, the revision asked for (``None``: the default branch) and its path there.
_HubOrigin = tuple[str, str | None, str]
#: The includes this load is reading, outermost first, each with the Hub file it came from: an include that names one
#: of them is a cycle, and a relative include of a Hub file is read from the same repository. One per load, so two
#: threads reading the same file do not see each other's.
_including: ContextVar[tuple[tuple[Path, _HubOrigin | None], ...]] = ContextVar("_including", default=())


def beside(file: Path | str, reference: str) -> Path:
    """The folder a relative path that ``file`` names is read from: beside a link first (a Hugging Face snapshot links
    each file to a blob named by its hash), then beside its target."""
    file = Path(file).absolute()
    folders = (file.parent, file.resolve().parent)
    return next((folder for folder in folders if (folder / reference).exists()), file.parent)


class Included(_CommentedMap):
    """A block another file holds, named in a config as ``!include FILE[#KEY.KEY]``.

    ``FILE`` is a path relative to the file that names it, an absolute path, or ``owner/name[@revision]:path``
    in a Hugging Face model repository; ``#KEY.KEY`` picks a block inside it, the whole file otherwise. The block
    binds as if it were written in place, and the config is written back with the reference, never with the
    block's content: the file it comes from stays the one place it is written, and a default the binder resolves
    inside it is not recorded.
    """

    yaml_tag = "!include"
    spec = ""

    @classmethod
    def to_yaml(cls, representer: Any, node: "Included") -> Any:
        return representer.represent_scalar(cls.yaml_tag, node.spec)

    @classmethod
    def from_yaml(cls, constructor: Any, node: Any) -> "Included":
        # ruamel names a file stream by its path and a string "<unicode string>", whose parent is the working directory
        spec = str(constructor.construct_scalar(node))
        return _included(spec, beside(node.start_mark.name, spec.partition("#")[0]))


class _IncludingConstructor(ruamel.yaml.constructor.RoundTripConstructor):
    """The round-trip constructor that reads ``!include``. ruamel registers a tag on the constructor's class: on
    ``RoundTripConstructor`` itself, every other round-trip YAML of the process would read the tag too, once
    KonfAI's had been made."""


def _yaml() -> ruamel.yaml.YAML:
    """KonfAI's YAML: round trip, long lines kept, ``!include`` read and written. One per load: ruamel's reader
    is not reentrant, and an include is read while the file naming it is."""
    instance = ruamel.yaml.YAML()
    instance.width = 4096  # the write-back keeps a long line (a label list, a path) on its line
    instance.Constructor = _IncludingConstructor
    instance.register_class(Included)
    return instance


def _hub_download(spec: str, origin: _HubOrigin) -> Path:
    """The Hub file ``origin`` in the local cache, a refusal naming the include when it cannot be had."""
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError
    except ImportError as error:
        raise ConfigError(
            f"'!include {spec}' names a file on the Hugging Face Hub, which needs huggingface_hub.",
            "Install it with `pip install huggingface_hub`.",
        ) from error
    repo, revision, path = origin
    try:
        # the revision the include names; without one, the repository's default branch, as the author wrote it
        return Path(hf_hub_download(repo, path, revision=revision))  # nosec B615
    except (HfHubHTTPError, EntryNotFoundError, OSError, ValueError) as error:
        raise ConfigError(
            f"'!include {spec}' names '{path}' of '{repo}'{f' at {revision}' if revision else ''}, which the Hub does not give.",
            f"Check the repository, the revision and the path, and the network: {error}",
        ) from error


def _resolve(spec: str, base: Path, includer: _HubOrigin | None) -> tuple[Path, _HubOrigin | None]:
    """The file an ``!include`` names and, when it lives on the Hub, where: named there outright, or relative to an
    includer that itself came from the Hub, whose repository and revision it then shares."""
    reference = spec.partition("#")[0]
    hub = _HUB_FILE.match(reference)
    if hub is not None and not (base / reference).exists():  # a file of that name beside the includer is a file
        origin: _HubOrigin = (hub["repo"], hub["revision"], hub["path"])
    elif includer is not None and not Path(reference).is_absolute():
        inside = posixpath.normpath(posixpath.join(posixpath.dirname(includer[2]), reference))
        if inside.startswith(".."):
            raise ConfigError(f"'!include {spec}' leaves the repository '{includer[0]}' it is read from.")
        origin = (includer[0], includer[1], inside)
    else:
        return (base / reference).absolute(), None  # a link as itself: its own includes are read beside it
    return _hub_download(spec, origin), origin


def _included(spec: str, base: Path) -> Included:
    chain = _including.get()
    path, origin = _resolve(spec, base, chain[-1][1] if chain else None)
    if not path.is_file():
        raise ConfigError(
            f"'!include {spec}' names no file ('{path}').",
            "An include is a path relative to the file that names it, an absolute path, or"
            " 'owner/name[@revision]:path' on the Hugging Face Hub, then '#KEY.KEY' for a block inside it.",
        )
    if path.resolve() in (read.resolve() for read, _ in chain):
        names = " -> ".join(str(read) for read in [*(read for read, _ in chain), path])
        raise ConfigError(
            f"'!include {spec}' closes a cycle: {names}.", "An included file cannot include its includer."
        )
    token = _including.set((*chain, (path, origin)))
    try:
        block: Any = _load_tree(path)
    finally:
        _including.reset(token)
    keys = spec.partition("#")[2]
    for key in filter(None, keys.split(".")):
        if not isinstance(block, Mapping) or key not in block:
            held = sorted(str(k) for k in block) if isinstance(block, Mapping) else []
            raise ConfigError(f"'!include {spec}': '{path}' holds no '{key}' there.", f"It holds {held}.")
        block = block[key]
    if not isinstance(block, Mapping):
        raise ConfigError(
            f"'!include {spec}' names a {type(block).__name__}, not a block.",
            "An include stands for a block (a mapping); write a single value in place.",
        )
    included = Included(block)
    included.spec = spec
    return included


@dataclass(frozen=True)
class Range:
    """UI hint attached to a parameter's type: its inclusive numeric bounds.

    Use ``Annotated[int, Range(0, 100)]`` (or ``float``). The binder ignores the metadata and validates the
    base type; a UI reads the bounds. Introspection-only.
    """

    min: float
    max: float


class Choices:
    """UI hint attached to a parameter's type: its allowed values.

    Use ``Annotated[str, Choices([...])]`` for a fixed list, or ``Annotated[str, Choices(resolver)]`` where
    ``resolver`` is a zero-arg callable; ``resolve()`` returns the list. Introspection-only: the binder
    ignores it, so a value outside the list is accepted. For a small fixed, binder-validated set, use
    ``Literal[...]``.
    """

    def __init__(self, values) -> None:
        self.values = values

    def resolve(self) -> list:
        return list(self.values() if callable(self.values) else self.values)


def _escape_key_component(component: str) -> str:
    """Percent-encode ``.`` (and ``%``) so a dict key survives dotted-path splitting."""
    return component.replace("%", "%25").replace(".", "%2E")


def _unescape_key_component(component: str) -> str:
    """Inverse of :func:`_escape_key_component`."""
    return component.replace("%2E", ".").replace("%25", "%")


def _load_tree(filename: Path | str) -> dict:
    """The file's YAML tree (an empty file is an empty tree); a syntax error is a ConfigError with its line."""
    with open(filename, encoding="utf-8") as stream:
        try:
            tree = _yaml().load(stream)
        except ruamel.yaml.YAMLError as exc:
            mark = getattr(exc, "problem_mark", None)
            location = f" at line {mark.line + 1}" if mark is not None else ""
            raise ConfigError(f"Invalid YAML syntax in '{filename}'{location}.", str(exc)) from exc
    if tree is not None:
        return tree
    # An empty file, or comments alone, which ruamel reads as nothing: kept as they are written for the next write.
    tree = _CommentedMap()
    text = Path(filename).read_text(encoding="utf-8-sig")
    if text.strip() and all(not line.strip() or line.lstrip().startswith("#") for line in text.splitlines()):
        # Ended by a newline, or the first key written after them would join the last comment.
        tree.ca.comment = [None, [CommentToken(text if text.endswith("\n") else text + "\n", CommentMark(0), None)]]
    return tree


def _line_ending(path: Path) -> str | None:
    """The line ending ``path`` is written with; ``None`` (the platform's) for a file with no line yet."""
    try:
        with open(path, "rb") as stream:
            line = stream.readline()
    except OSError:
        return None
    if line.endswith(b"\r\n"):
        return "\r\n"
    return "\n" if line.endswith(b"\n") else None


def _write_tree(target: Path, tree: dict) -> None:
    """Write TREE to TARGET atomically (a sibling temp file, then ``os.replace``); a concurrent reader
    never observes it truncated. A linked config is written where it lives, the link kept. It keeps its line ending,
    its group where the writer may give it, and its mode, whose group bits only on its own group."""
    target = Path(os.path.realpath(target))
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")  # one per write: concurrent writes share none
    before = target.stat() if target.exists() else None
    try:
        try:
            # A config's copy is its owner's alone while written: the staged file has the writer's group, not the
            # config's. A new config takes the umask's mode.
            mode = stat.S_IMODE(before.st_mode) & 0o700 if before is not None else 0o666
            with open(
                os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode),
                "w",
                encoding="utf-8",
                newline=_line_ending(target),
            ) as yml:
                _yaml().dump(tree, yml)  # one per write: a YAML instance holds the stream it dumps to
        except OSError as error:
            raise ConfigError(
                f"Could not write the resolved config beside '{target}': {error}.",
                "The config is written back through a temporary file in its own directory, which must accept"
                " a new file; the config was left unchanged.",
            ) from error
        if before is not None:
            # The config's group first, then its mode: its group bits are granted only once the group is its own.
            with suppress(OSError):
                if tmp.stat().st_gid != before.st_gid:
                    os.chown(tmp, -1, before.st_gid)
            granted = stat.S_IMODE(before.st_mode)
            try:
                os.chmod(tmp, granted if tmp.stat().st_gid == before.st_gid else granted & ~0o070)
            except OSError as error:
                raise ConfigError(
                    f"Could not give the resolved config the mode of '{target}': {error}.",
                    "The config was left unchanged.",
                ) from error
        # Windows can deny the replace while the target is briefly held: retried, then refused.
        for attempt in range(5):
            try:
                os.replace(tmp, target)
                break
            except OSError as error:
                if attempt == 4:
                    raise ConfigError(
                        f"Could not replace the config file '{target}' atomically: {error}.",
                        "Release whatever holds the file (an editor, an indexer) and rerun; the file was left unchanged.",
                    ) from error
                time.sleep(0.05 * (attempt + 1))
    finally:
        with suppress(FileNotFoundError):
            tmp.unlink()


def _inline(tree: object) -> bool:
    """Write every included block of ``tree`` in place of its reference; whether any was."""
    changed = False
    if isinstance(tree, MutableMapping | list):
        pairs = list(tree.items()) if isinstance(tree, MutableMapping) else list(enumerate(tree))
        for key, value in pairs:
            if isinstance(value, Included):
                tree[key] = value = _CommentedMap(value)
                changed = True
            changed = _inline(value) or changed
    return changed


def _anchor_model_paths(tree: object, base: Callable[[str], Path]) -> bool:
    """Make every relative model-YAML ``classpath`` under ``tree`` absolute, in the folder ``base`` gives for it;
    whether any changed. The catalog spelling (``default|Name.yml``) is not a path."""
    changed = False
    if isinstance(tree, dict):
        classpath = tree.get("classpath")
        if (
            isinstance(classpath, str)
            and "|" not in classpath
            and Path(classpath).suffix.lower() in {".yaml", ".yml"}
            and not Path(classpath).is_absolute()
        ):
            tree["classpath"] = str((base(classpath) / classpath).resolve())
            changed = True
        for value in tree.values():
            changed = _anchor_model_paths(value, base) or changed
    elif isinstance(tree, list):
        for value in tree:
            changed = _anchor_model_paths(value, base) or changed
    return changed


def _record_tree(path: Path, source: Path) -> tuple[dict, bool]:
    """``path``'s tree as a run's record holds it, and whether that differs from the file: every included block in
    place, every relative model YAML anchored where ``source``, the run's config, names it (the record lies elsewhere)."""
    tree = _load_tree(path)
    inlined = _inline(tree)
    return tree, _anchor_model_paths(tree, partial(beside, source)) or inlined


def snapshot(source: Path, target: Path) -> None:
    """Copy the config ``source`` to ``target`` as the record of a run: an included block is written in place and a
    relative model YAML anchored, so the record stands alone where it lies and a later change of the included file
    does not change it. A record ``-c`` names is the run's config already: nothing is copied."""
    if target.exists() and target.samefile(source):
        return
    tree, rewritten = _record_tree(source, source)
    if rewritten:
        _write_tree(target, tree)
    else:
        shutil.copyfile(source, target)


def _merge_into(target: MutableMapping, source: Mapping) -> None:
    """Fold SOURCE into TARGET in place: a mapping recurses, a value replaces, a ``None`` (a nested
    object's placeholder) is not written. A key TARGET lacks is appended."""
    for key, value in source.items():
        existing = target.get(key)
        if existing is value or value is None:
            continue
        if isinstance(value, Mapping):
            if not isinstance(existing, MutableMapping):
                existing = target[key] = {}
            _merge_into(existing, value)
        else:
            target[key] = deepcopy(value)


class _SharedTree:
    """The config tree a ``strict_config`` block holds in memory.

    Every ``Config`` context opened inside the block on this file reads and writes this one tree,
    and the block writes the file once, when it ends without an error. Outside a block a context
    loads and writes the file itself.
    """

    def __init__(self, filename: Path, tree: dict) -> None:
        self.filename = filename
        self.tree = tree

    def flush(self) -> None:
        # A file no context created (refused as missing) is not created here either.
        if self.filename.exists():
            _write_tree(self.filename, self.tree)


# The trees of the open strict_config() blocks, innermost last.
_shared_trees: list[_SharedTree] = []


def _occurrence_mapping(entries: list, where: str) -> dict:
    """A chain written as a YAML list as the mapping the binder reads: each stage under its class name,
    a repeated class under ``Name#2``, ``Name#3`` (:func:`get_module` drops the suffix). Application
    order is the list's."""
    mapping: dict = {}
    seen: dict[str, int] = {}
    entry_of: dict[str, int] = {}
    for index, entry in enumerate(entries):
        kwargs: object
        if isinstance(entry, str):
            name, kwargs = entry, {}
        elif isinstance(entry, collections.abc.Mapping) and len(entry) == 1:
            ((name, kwargs),) = entry.items()
            name = str(name)
        else:
            raise ConfigError(
                f"Entry {index} of '{where}' is not a stage: a list chain holds one 'Name: {{...}}' per item.",
                "Write one stage per item ('- Clip: {min_value: 0}'), or the mapping form.",
            )
        seen[name] = seen.get(name, 0) + 1
        key = name if seen[name] == 1 else f"{name}#{seen[name]}"
        if key in entry_of:
            raise ConfigError(
                f"Entries {entry_of[key]} and {index} of '{where}' both bind under '{key}': one would replace the other.",
                "In a list, name each stage without a '#n' suffix: the list order numbers a repeated class.",
            )
        entry_of[key] = index
        mapping[key] = kwargs if kwargs is not None else {}
    return mapping


def _normalize_chain_lists(tree: object, keys: Sequence[str]) -> None:
    """Along ``keys``, a list the walk passes through (a chain spelled as a YAML list) becomes its
    occurrence mapping, in place. The last key's value is left as written: it is one object's block."""
    node = tree
    for index, key in enumerate(keys[:-1]):
        if not isinstance(node, collections.abc.MutableMapping) or key not in node:
            return
        child = node[key]
        if isinstance(child, list):
            child = node[key] = _occurrence_mapping(child, ".".join(keys[: index + 1]))
        node = child


def value_at(tree: object, path: str) -> Any:
    """The value at the dotted ``path`` of a config tree, ``None`` where it holds none."""
    for key in path.split("."):
        tree = tree.get(_unescape_key_component(key)) if isinstance(tree, collections.abc.Mapping) else None
    return tree


@contextmanager
def amended(filename: Path, tree: dict, changes: Iterable[tuple[str, object]]) -> Iterator[dict]:
    """Bind from ``tree``, the config read from ``filename``, with ``changes`` made to a copy of it: a dotted path and
    its new value each, ``None`` to remove the key. Yields the copy, which receives the defaults bound inside the
    block; no file is written."""
    tree = deepcopy(tree)
    for path, value in changes:
        block, _, name = path.rpartition(".")
        _normalize_chain_lists(tree, [_unescape_key_component(key) for key in path.split(".")])
        parent = value_at(tree, block)
        if not isinstance(parent, collections.abc.MutableMapping):
            raise ConfigError(f"Cannot set '{path}': the run's config has no block '{block}'.")
        if value is None:
            parent.pop(_unescape_key_component(name), None)
        else:
            parent[_unescape_key_component(name)] = deepcopy(value)
    shared = _SharedTree(filename, tree)
    _shared_trees.append(shared)
    try:
        with environment_variable("KONFAI_config_file", str(filename)):
            yield tree
    finally:
        _shared_trees.remove(shared)


def _shared_tree(filename: Path) -> _SharedTree | None:
    for shared in reversed(_shared_trees):
        if shared.filename == filename:
            return shared
    return None


class _KeyLedger:
    """What the file holds against what the binder read, per level (dotted path) of the file."""

    def __init__(self) -> None:
        self.present: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)
        self.consumed: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)

    def opened(self, level: tuple[str, ...], keys: Iterable[object]) -> None:
        """A context opened at LEVEL over a mapping holding KEYS: they are present there, and the
        subtree's own key is read at the level above."""
        self.present[level].update(str(key) for key in keys)
        if len(level) > 1:
            self.consumed[level[:-1]].add(level[-1])

    def read(self, level: tuple[str, ...], *keys: str) -> None:
        self.consumed[level].update(keys)

    def unknown(self, root: str) -> list[str]:
        """One line per key under ROOT nothing read: its path, the keys read at that level, the closest."""
        lines = []
        for level in sorted(self.present):
            if level[0] != root:
                continue
            read = sorted(self.consumed[level])
            for key in sorted(self.present[level] - self.consumed[level]):
                close = difflib.get_close_matches(key, read, n=1)
                hint = f" Did you mean '{close[0]}'?" if close else ""
                lines.append(f"'{'.'.join(level)}.{key}' (keys read at that level: {read}).{hint}")
        return lines

    def misspellings(self, root: str) -> list[str]:
        """One line per key under ROOT nothing read that is close to a key read in its place, one the file
        did not hold, so its default was taken. Unlike ``unknown`` this holds while the binding is
        incomplete: a key the binder has not reached yet sits beside keys the file holds."""
        lines = []
        for level in sorted(self.present):
            if level[0] != root:
                continue
            defaulted = sorted(self.consumed[level] - self.present[level])
            for key in sorted(self.present[level] - self.consumed[level]):
                close = difflib.get_close_matches(key, defaulted, n=1)
                if close:
                    lines.append(f"'{'.'.join(level)}.{key}': did you mean '{close[0]}'?")
        return lines

    def misplaced(self, root: str) -> list[str]:
        """One line per key under ROOT nothing read, while a block right under its level reads it: the argument of a
        model written beside the network that takes it, for one."""
        lines = []
        for level in sorted(level for level in self.present if level[0] == root):
            blocks = sorted(block for block in self.consumed if block[:-1] == level)
            for key in sorted(self.present[level] - self.consumed[level]):
                homes = [block for block in blocks if key in self.consumed[block]]
                if homes:
                    paths = " and ".join(f"'{'.'.join(home)}.{key}'" for home in homes)
                    lines.append(f"'{'.'.join(level)}.{key}': move it to {paths}.")
        return lines


# The ledgers of the open strict_config() blocks; empty outside them, where the binder records nothing.
_ledgers: list[_KeyLedger] = []

# Whether an initializing() block is open.
_initializing = False


def is_initializing() -> bool:
    """Whether ``--init`` is resolving a configuration: the build binds it and reads no data."""
    return _initializing


@contextmanager
def initializing() -> Iterator[None]:
    """``konfai <COMMAND> --init``: a :func:`strict_config` block that fails inside this one still writes
    what resolved before the error, for the author to complete."""
    global _initializing
    previous, _initializing = _initializing, True
    try:
        yield
    finally:
        _initializing = previous


@contextmanager
def strict_config(root: str, refuse: bool = True) -> Iterator[None]:
    """Report, when the block ends, every key of the config file that nothing bound inside it read.

    Inside this block every ``Config`` context records the keys its level held and the keys read there;
    on a clean exit the difference is reported by path, with the keys read at that level and the closest
    of them: a :class:`ConfigError` when ``refuse``, a warning otherwise. The block must contain
    everything the workflow binds from the file: a key a later, lazily bound callable would read is
    unknown to it. On entry a non-empty file must hold ROOT; an empty one receives the default block,
    with a warning, unless ``refuse``.

    The file is read once here and written once when the block ends, whatever the number of contexts
    and nested blocks opened over it: they all resolve against the one tree held in memory, read and
    written by the outermost. A block that ends on an error leaves the file as it was, unless
    :func:`initializing` is open.
    """
    filename = os.environ.get("KONFAI_config_file")
    tree: dict = {}
    # A block opened inside another one on the same file binds to the tree already held.
    outer = _shared_tree(Path(filename)) if filename else None
    if filename and Path(filename).exists():
        tree = outer.tree if outer is not None else _load_tree(filename)
        if root not in tree:
            found = f"'{filename}' declares no '{root}' root (found: {sorted(str(key) for key in tree)})."
            if refuse or tree:
                # Refused before anything is written: a default block appended beside a misspelled root
                # would become a duplicate key once the spelling is fixed.
                raise ConfigError(
                    found,
                    f"This workflow reads the '{root}:' block: fix the root's spelling, or pass this"
                    " workflow's own config file.",
                )
            # An empty file is the one a default block is written into.
            _report(False, found, f"This workflow reads the '{root}:' block: a full default block is written to it.")
        elif tree[root] in (None, "None"):
            # An empty root binds the workflow itself to None: refused whatever `refuse` says.
            raise ConfigError(
                f"'{filename}' declares an empty '{root}' root: there is no workflow to build.",
                f"Write its settings under '{root}:', or '{root}: {{}}' to bind every default.",
            )
    ledger = _KeyLedger()
    shared = _SharedTree(Path(filename), tree) if filename and outer is None else None
    _ledgers.append(ledger)
    if shared is not None:
        _shared_trees.append(shared)
    unknown: list[str] = []
    completed = False
    try:
        yield
        completed = True
    except Exception as error:
        misspellings = ledger.misspellings(root)
        if misspellings:
            note = ConfigError(
                f"Unread when the {root} configuration failed, beside a key that took its default:", *misspellings
            )
            error.add_note(str(note).strip())
        raise
    finally:
        _ledgers.remove(ledger)
        unknown = ledger.unknown(root)
        # A misspelt key beside the key that took its default in its place, or a key one level above the block that
        # reads it: the value written would be lost, so the workflows that only warn about an unknown
        # key refuse this one.
        misspelt = ledger.misspellings(root) if completed and not refuse else []
        misplaced = ledger.misplaced(root) if completed and not refuse else []
        if shared is not None:
            _shared_trees.remove(shared)
            # A failed or refused run leaves the file as it was.
            if (completed or _initializing) and not ((refuse and unknown) or misspelt or misplaced):
                shared.flush()
    if misspelt:
        raise ConfigError(
            f"Misspelt key(s) in the {root} configuration: each sits beside a key that took its default,"
            " so its value would be lost.",
            *misspelt,
            "Fix the spelling, or remove the key.",
        )
    if misplaced:
        raise ConfigError(
            f"Key(s) at the wrong level of the {root} configuration: the block that reads each does not see it there,"
            " and its value would be lost.",
            *misplaced,
            "Move the key, or remove it.",
        )
    if unknown:
        _report(
            refuse,
            f"Unknown key(s) in the {root} configuration: nothing reads them.",
            *unknown,
            "A key nothing reads is carried along and the default used in its place; fix the spelling or remove it.",
        )


def _report(refuse: bool, *messages: str) -> None:
    if refuse:
        raise ConfigError(*messages)
    warnings.warn(str(ConfigError(*messages)).strip(), KonfAIWarning, stacklevel=4)


class Config:
    """Context manager for reading and updating a subtree of the active YAML config.

    Inside a :func:`strict_config` block the context reads the block's in-memory tree and folds what it
    set back into it on exit; outside one it loads and writes the file itself.

    Parameters
    ----------
    key : str
        Dot-separated path to the configuration subtree to inspect or materialize.
    """

    def __init__(self, key: str) -> None:
        self.filename = Path(os.environ["KONFAI_config_file"])
        self.keys = [_unescape_key_component(part) for part in key.split(".")]
        self._shared: _SharedTree | None = None

    def __enter__(self):
        if not self.filename.exists():
            raise ConfigError(
                f"Config file '{self.filename.resolve()}' does not exist.",
                "Generate a resolved default with `konfai <COMMAND> --init` "
                "(e.g. `konfai TRAIN --init -c Config.yml`), or point -c at an existing file.",
            )

        self._shared = _shared_tree(self.filename)
        self.data = self._shared.tree if self._shared is not None else _load_tree(self.filename)
        self.config = self.data

        _normalize_chain_lists(self.data, self.keys)
        for index, key in enumerate(self.keys):
            if self.config is not None and not isinstance(self.config, collections.abc.Mapping):
                raise ConfigError(
                    f"'{'.'.join(self.keys[:index])}' holds the value '{self.config}' where a block is expected.",
                    f"Nest '{key}:' under it as a mapping, or remove the value.",
                )
            if self.config is None or key not in self.config:
                self.config = {key: {}}

            self.config = self.config[key]
        if self._shared is not None and isinstance(self.config, collections.abc.MutableMapping):
            # The context works on a copy of its level and folds it back on exit.
            self.config = dict(self.config)
        for ledger in _ledgers:
            ledger.opened(tuple(self.keys), self.config if isinstance(self.config, collections.abc.Mapping) else ())
        return self

    def __exit__(self, exc_type, value, traceback) -> None:
        # Only the visited subtree is folded back; the rest of the tree is untouched.
        subtree = self.config
        for key in reversed(self.keys):
            subtree = {key: subtree}
        if self._shared is not None:
            _merge_into(self._shared.tree, subtree)
            return
        data = _load_tree(self.filename)
        # A chain the file still spells as a list must be normalized before the merge, or one entry replaces it.
        _normalize_chain_lists(data, self.keys)
        _merge_into(data, subtree)
        _write_tree(self.filename, data)

    @staticmethod
    def _default_value(default):
        """Resolve the ``default|value`` marker ("materialize this when the config holds nothing")."""
        if isinstance(default, str) and default.split("|")[0] == "default":
            parts = default.split("|")
            return parts[1] if len(parts) > 1 else default
        return default

    def get_value(self, name, default) -> object:
        if not isinstance(self.config, collections.abc.MutableMapping):
            return None
        for ledger in _ledgers:
            ledger.read(tuple(self.keys), name)

        if name in self.config:
            # An explicit null (`name:` empty or `name: null`) is the disabled spelling, like the string
            # "None"; the default is never substituted for it.
            value = self.config[name] if self.config[name] is not None else "None"
            value_config = value
        else:
            value = Config._default_value(default if default != inspect._empty else None)

            value_config = value
            if isinstance(value_config, tuple):
                value_config = list(value)

            if isinstance(value_config, list):
                value = value_config = [Config._default_value(key) for key in value_config]

            if isinstance(value, dict):
                value_config = {}
                dict_value = {}
                for key, value_tmp in value.items():
                    resolved = str(Config._default_value(key))
                    # dict[str, Object] entries are materialized by a later nested Config context (None
                    # placeholder); primitive entries must be persisted here or the write-back drops them.
                    value_config[resolved] = value_tmp if isinstance(value_tmp, int | float | str | bool) else None
                    dict_value[resolved] = value_tmp
                value = dict_value
        self.config[name] = _recordable(value_config) if value_config is not None else "None"
        if value == "None":
            value = None
        return value


def _binds_from_file() -> bool:
    """Whether a workflow reads its values from the config file; otherwise a callable takes its Python defaults."""
    return "KONFAI_config_file" in os.environ and os.environ.get("KONFAI_CONFIG_MODE", "Import") != "Import"


def write_back(key: str, name: str, value: object) -> None:
    """Record ``name: value`` under ``key`` in the config file: a value settled after its key was bound, written
    back as the binder writes a default it used. Nothing is written when no workflow reads the file."""
    if _binds_from_file():
        with Config(key) as config:
            config.config[name] = _recordable(value)


def config(key: str | None = None):
    """
    Attach a KonfAI configuration key to a class or callable.

    Parameters
    ----------
    key : str | None, optional
        Configuration branch handled by the decorated object.

    Returns
    -------
    Callable
        Decorator storing the key on the decorated object.
    """

    def decorator(function):
        function._key = key if key is not None else function.__name__
        return function

    return decorator


_WORKFLOW_ROOTS = frozenset({"Trainer", "Predictor", "Evaluator", "Transformer"})

_CONFIG_PRIMITIVE_TYPES = {
    int,
    str,
    bool,
    float,
}


def _tensor_type() -> type | None:
    """``torch.Tensor`` when torch is already imported, else None. torch is never imported here: this
    module stays torch-free."""
    return getattr(sys.modules.get("torch"), "Tensor", None)


def _recordable(value):
    """Normalize a default to the form the config file stores and the callable accepts back: an ``Enum``
    as its ``.value``, any other ``type`` as its ``.__name__``."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, type):
        return value.__name__
    return value


def _annotation_namespace(function) -> dict[str, Any]:
    """The globals an annotation's names resolve against: the function's ``__globals__``, or its
    ``__init__``'s for a class. A wrapper (``record_given_arguments``) is followed to the function that
    wrote the annotations, as ``inspect.signature`` follows it to read them."""
    target = function if hasattr(function, "__globals__") else getattr(function, "__init__", None)
    namespace = getattr(inspect.unwrap(target), "__globals__", None) if target is not None else None
    return dict(namespace) if namespace else {}


def _resolve_annotation(function, annotation, section_key: str, name: str):
    if annotation in {"int", "float", "bool", "str"}:
        return {"int": int, "float": float, "bool": bool, "str": str}[annotation]

    if not isinstance(annotation, str):
        return annotation

    try:
        return eval(  # nosec B307
            annotation,
            {
                **_annotation_namespace(function),
                "Any": Any,
                "Literal": Literal,
                "Sequence": Sequence,
                "Union": Union,
                "bool": bool,
                "dict": dict,
                "float": float,
                "int": int,
                "list": list,
                "str": str,
                "tuple": tuple,
                "typing": typing,
                **({"torch": sys.modules["torch"]} if "torch" in sys.modules else {}),
            },
        )
    except Exception as exc:
        raise ConfigError(
            f"Parameter '{section_key}.{name}' is annotated '{annotation}', which does not resolve: {exc}.",
            "Import every name the annotation uses at module level (an import under 'if TYPE_CHECKING:' does"
            " not exist when the config binds).",
        ) from exc


def _unwrap_optional(annotation) -> tuple[Any, bool]:
    """Return ``(bound type, was Optional[X])``. Only ``X | None`` collapses to ``X``; a genuine union
    (``float | str``) is kept intact."""
    origin = get_origin(annotation)
    if origin not in {Union, types.UnionType}:
        return annotation, False

    args = [arg for arg in get_args(annotation) if arg not in {type(None), types.NoneType}]
    if len(args) == 1:
        return args[0], True
    return annotation, False


def _admits_none(annotation: object) -> bool:
    """Whether an annotation takes None: ``Any``, or a union with a None member."""
    return annotation is Any or (
        get_origin(annotation) in {Union, types.UnionType} and type(None) in get_args(annotation)
    )


def _value_matches_annotation(value: object, annotation: object) -> bool:
    """Whether a union member accepts the value, including its container elements, without coercion."""
    if annotation is Any:
        return True
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in {Union, types.UnionType}:
        return any(_value_matches_annotation(value, member) for member in args)
    if origin in {list, tuple, Sequence}:
        return isinstance(value, origin) and all(
            _value_matches_annotation(item, args[0] if args else Any) for item in value
        )
    if origin is dict:
        return isinstance(value, Mapping) and all(
            _value_matches_annotation(key, args[0]) and _value_matches_annotation(item, args[1])
            for key, item in value.items()
        )
    if not isinstance(annotation, type):
        return False
    if isinstance(value, bool) and annotation in {int, float}:
        return False
    return isinstance(value, annotation)


def _convert_union_sequence_value(
    value: object,
    valid_types: tuple[type | object, ...],
    where: str,
) -> object:
    # A value whose runtime type already satisfies a union member is kept as is; coercion in declaration
    # order is lossy (int(0.25) == 0, str([1, 2])) and applies only when no member matches.
    if value not in (None, "None"):
        for candidate_type in valid_types:
            if _value_matches_annotation(value, candidate_type):
                return value

    if isinstance(value, Mapping) and not any(get_origin(member) is dict for member in valid_types):
        # No member holds a mapping and `str(mapping)` never fails: refused here, not bound as a repr.
        raise ConfigError(
            f"Parameter '{where}' was given a nested block, but it takes a value.",
            f"Expected one of: {valid_types}.",
            "Write it as a single value on one line; keys nested under it select nothing.",
        )

    converted = None
    last_error: Exception | None = None
    for candidate_type in valid_types:
        try:
            if candidate_type is Any:
                return value
            if candidate_type in {type(None), types.NoneType}:
                if value in (None, "None"):
                    return None
                continue
            if get_origin(candidate_type) in {list, tuple, Sequence, dict}:
                return _coerce_config_value(value, candidate_type, where)
            if not isinstance(candidate_type, type):
                continue
            if candidate_type is _tensor_type():
                converted = value if isinstance(value, candidate_type) else sys.modules["torch"].tensor(value)
            elif candidate_type in {int, float, bool, str}:
                if isinstance(value, Mapping | list | tuple):
                    continue
                converted = _coerce_config_value(value, candidate_type, where)
            else:
                converted = candidate_type(value)
            break
        except Exception as exc:
            last_error = exc

    if converted is None and value not in (None, "None"):
        raise ConfigError(
            f"Invalid value '{value}' for parameter '{where}'.",
            f"Expected one of: {valid_types}.",
            f"Last conversion error: {last_error}" if last_error else "",
        )
    return converted


# Sentinel: the parameter must not be bound at all (the callable's own default applies).
_SKIP = object()


def _bind_literal(config: Config, param: inspect.Parameter, annotation, is_optional: bool, section_key: str) -> object:
    allowed_values = get_args(annotation)
    default_value = param.default if param.default != inspect._empty else allowed_values[0]
    value = config.get_value(param.name, f"default|{default_value}")
    # get_value hands back the raw "default|X" marker or the stringified "X": the typed Literal member
    # is recovered so non-string Literals (Literal[1, 2], Literal[True, False]) bind and round-trip.
    if isinstance(value, str) and value.startswith("default|"):
        value = value.split("|", 1)[1]
    if is_optional and value in (None, "None"):
        return None
    if value not in allowed_values:
        matched = [allowed for allowed in allowed_values if str(allowed) == str(value)]
        if matched:
            value = matched[0]
    if value not in allowed_values:
        raise ConfigError(
            f"Invalid value '{value}' for parameter '{section_key}.{param.name}' expected one of: {allowed_values}."
        )
    return value


def _parse_bool(value: object) -> bool:
    """A YAML/CLI boolean: bool as-is, 0/1, or the usual true/false spellings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
        raise ValueError("unsupported boolean literal")
    raise TypeError("unsupported boolean value")


def _coerce_scalar(value: object, target: type) -> object:
    """``value`` as the scalar type ``target``, the one coercion every binding path uses: a quoted
    ``"false"`` reads False wherever a bool is expected. Raises ValueError/TypeError when the value is
    not that type's, a fraction under ``int`` included (``int(0.8)`` would bind 0)."""
    if target is bool:
        return _parse_bool(value)
    if isinstance(value, bool) and target in (int, float):
        raise TypeError("a boolean is not a number")
    if target is int and isinstance(value, float) and not value.is_integer():
        raise ValueError("a fraction is not an integer")
    return target(value)


def _coerce_config_value(value: object, annotation: object, where: str) -> object:
    """Convert a typed container's values using the scalar and union rules of ordinary parameters."""
    if annotation is Any or annotation is _tensor_type():
        return value
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in {Union, types.UnionType}:
        return _convert_union_sequence_value(value, args, where)
    if origin in {list, tuple, Sequence}:
        if not isinstance(value, list | tuple):
            raise ConfigError(f"'{where}' expects a list, got '{value}'.")
        if origin is tuple and args and args[-1] is not Ellipsis:
            if len(value) != len(args):
                raise ConfigError(f"'{where}' expects {len(args)} values, got {len(value)}.")
            element_types: list[object] = list(args)
        else:
            element_types = [args[0] if args else Any] * len(value)
        items = [
            _coerce_config_value(item, element_type, f"Element {index} of '{where}'")
            for index, (item, element_type) in enumerate(zip(value, element_types, strict=True))
        ]
        return tuple(items) if origin is tuple else items
    if origin is dict:
        if not isinstance(value, Mapping) or args[0] is not str or any(not isinstance(key, str) for key in value):
            raise ConfigError(f"'{where}' expects a mapping with string keys, got '{value}'.")
        return {key: _coerce_config_value(item, args[1], f"{where}.{key}") for key, item in value.items()}
    if annotation in {int, float, bool, str}:
        try:
            if value is None or isinstance(value, Mapping | list | tuple):
                raise TypeError("expected a scalar")
            return _coerce_scalar(value, annotation)
        except (ValueError, TypeError) as exc:
            raise ConfigError(f"{where} is not a {annotation.__name__}: '{value}'.") from exc
    raise ConfigError(f"'{where}' is annotated {annotation}, which the config cannot bind.")


def _bind_primitive(config: Config, param: inspect.Parameter, annotation, section_key: str) -> object:
    value = config.get_value(param.name, param.default)
    if annotation in {int, float, bool, str} and value is not None:
        if isinstance(value, Mapping | list | tuple):
            # `str` never fails to coerce: a nested block or list is refused here, not bound as a repr.
            shape = "a nested block" if isinstance(value, Mapping) else "a list"
            raise ConfigError(
                f"Parameter '{section_key}.{param.name}' was given {shape}, but it takes a {annotation.__name__}.",
                f"Write it as a single value ('{param.name}: <{annotation.__name__}>').",
            )
        try:
            value = _coerce_scalar(value, annotation)
        except (ValueError, TypeError) as exc:
            raise ConfigError(
                f"Invalid value '{value}' for field '{param.name}' "
                f"(expected {annotation.__name__}, got {type(value).__name__}) "
                f"in config section '{section_key}'."
            ) from exc
    return value


def _bind_path(config: Config, param: inspect.Parameter) -> Path | None:
    raw = config.get_value(param.name, param.default)
    if raw is None:
        return None
    path = Path(str(raw))
    if not path.exists():
        _log.warning(
            "Path '%s' for field '%s' does not exist (resolved: '%s'; %s).",
            raw,
            param.name,
            path.resolve(),
            "absolute" if path.is_absolute() else "relative path",
        )
    return path


def _bind_sequence(config: Config, param: inspect.Parameter, annotation, section_key: str) -> object:
    values: Any = config.get_value(param.name, param.default)
    if values is None:
        return None
    return _coerce_config_value(values, annotation, f"{section_key}.{param.name}")


def _bind_dict(config: Config, param: inspect.Parameter, annotation, section_key: str) -> object:
    key_type, value_type = get_args(annotation)
    if key_type is not str:
        raise ConfigError(
            f"Parameter '{section_key}.{param.name}' is annotated {annotation}, which the config cannot bind"
            " (dict keys must be str).",
            "Annotate it dict[str, ...]: a YAML mapping key reaches the binder as a string.",
        )
    values: Any = config.get_value(param.name, param.default)
    if values is None or value_type is Any:
        return values
    if value_type in {int, str, bool, float} or get_origin(value_type) in {
        Union,
        types.UnionType,
        list,
        tuple,
        Sequence,
        dict,
    }:
        return _coerce_config_value(values, annotation, f"{section_key}.{param.name}")
    if isinstance(values, list):
        # The list spelling of a chain: bound under occurrence keys, the level's copy holds the mapping.
        values = _occurrence_mapping(values, f"{section_key}.{param.name}")
        config.config[param.name] = values
    elif isinstance(values, collections.abc.Mapping):
        # An entry written with nothing under it ('Canonical:') binds every default, as a list item does.
        # Written to the tree first: the entry's class and anything bound later read it from there.
        for entry in [entry for entry, arguments in values.items() if arguments is None]:
            with Config(f"{section_key}.{param.name}.{_escape_key_component(entry)}") as node:
                node.config = {}
    with _locating(f"{section_key}.{param.name}", "Failed to build an entry of"):
        return {
            value: apply_config(f"{section_key}.{param.name}.{_escape_key_component(value)}")(value_type)()
            for value in values
        }


@contextmanager
def _locating(block: str, action: str) -> Iterator[None]:
    """A failure inside BLOCK surfaces as a ConfigError naming it. A ConfigError that already names BLOCK (or
    a key under it) passes as is, so a refusal nested N blocks deep reads once, not N times."""
    try:
        yield
    except ConfigError as exc:
        if re.search(rf"(?<![\w.]){re.escape(block)}(?!\w)", str(exc)):
            raise
        head, *hints = exc.args or ("",)
        raise ConfigError(f"{action} '{block}': {head}", *hints) from exc
    except Exception as exc:
        raise ConfigError(f"{action} '{block}': {exc}") from exc


def _bind_config_object(config: Config, param: inspect.Parameter, annotation, is_optional: bool, section_key: str):
    annotation_key = getattr(annotation, "_key", None)
    # ``X | None = None`` declares an object the config must ask for: unbound unless the file names it.
    # A non-None default (``X | None = X()``) still binds.
    if is_optional and param.default is None:
        if annotation_key is None or config.get_value(annotation_key, None) is None:
            return None
    # A workflow cannot run without its own objects (Dataset, Model): an empty block there is refused.
    # Deeper down, an empty block still binds None (a frozen network's optimizer, no model patch).
    if not is_optional and section_key in _WORKFLOW_ROOTS and config.config.get(annotation_key, {}) in (None, "None"):
        raise ConfigError(
            f"'{section_key}.{annotation_key}' is empty: the workflow cannot run without it.",
            f"Write its settings under '{annotation_key}:', or '{annotation_key}: {{}}' to bind every default.",
        )
    block = f"{section_key}.{annotation_key}" if annotation_key is not None else section_key
    with _locating(block, f"Failed to instantiate {param.name} with type {annotation} at"):
        return apply_config(section_key)(annotation)()


def _bind_parameter(function, config: Config, param: inspect.Parameter, section_key: str) -> object:
    """The config-bound value for one signature parameter, or ``_SKIP`` (dispatch by annotation kind)."""
    annotation = _resolve_annotation(function, param.annotation, section_key, param.name)
    if hasattr(annotation, "__metadata__"):  # Annotated[T, meta]: bind on T, meta is a UI hint
        annotation = get_args(annotation)[0]
    annotation, is_optional = _unwrap_optional(annotation)
    # After unwrapping, so ``Literal[X] | None`` binds as a literal (or None).
    if get_origin(annotation) is Literal:
        return _bind_literal(config, param, annotation, is_optional, section_key)

    if annotation == inspect._empty:
        return _SKIP if param.name == "self" else config.get_value(param.name, param.default)

    origin = get_origin(annotation)
    tensor = _tensor_type()
    is_tensor = tensor is not None and annotation is tensor
    if not (
        origin in {Union, types.UnionType, list, tuple, Sequence, dict}
        or annotation in _CONFIG_PRIMITIVE_TYPES
        or annotation is Any
        or annotation is Path
        or is_tensor
    ):
        return _bind_config_object(config, param, annotation, is_optional, section_key)

    # A value the file lacks binds None: refused where the parameter has no default and takes no None.
    if (
        param.default is inspect.Parameter.empty
        and not is_optional
        and not _admits_none(annotation)
        and param.name not in config.config
    ):
        raise ConfigError(
            f"missing required key '{section_key}.{param.name}': the parameter has no default and does not take None.",
            f"Write '{param.name}: <value>' under '{section_key.rsplit('.', 1)[-1]}:',"
            f" or '{param.name}: None' to bind None on purpose.",
        )

    if origin in {Union, types.UnionType}:
        value = config.get_value(param.name, param.default)
        return (
            None
            if value is None
            else _convert_union_sequence_value(value, get_args(annotation), f"{section_key}.{param.name}")
        )

    if is_tensor:
        # A bare (or Optional) Tensor parameter is a value: the YAML scalar/list binds through torch.tensor.
        value = config.get_value(param.name, param.default)
        return None if value is None else _convert_union_sequence_value(value, (tensor,), f"{section_key}.{param.name}")

    if annotation in _CONFIG_PRIMITIVE_TYPES or annotation is Any:
        return _bind_primitive(config, param, annotation, section_key)

    if annotation is Path:
        return _bind_path(config, param)

    if origin in {list, tuple, Sequence}:
        return _bind_sequence(config, param, annotation, section_key)
    return _bind_dict(config, param, annotation, section_key)


def apply_config(konfai_args: str | None = None):
    """
    Recursively instantiate callables from the active KonfAI configuration.

    Parameters
    ----------
    konfai_args : str | None, optional
        Root configuration path used to resolve nested constructor arguments.

    Returns
    -------
    Callable
        Decorator that injects configuration-backed arguments at call time.
    """

    def decorator(function):
        def new_function(*args, **kwargs):
            key = getattr(function, "_key", None)
            key_tmp = konfai_args + ("." + key if key is not None else "") if konfai_args is not None else key
            if _binds_from_file() and key_tmp is not None:
                without = kwargs["konfai_without"] if "konfai_without" in kwargs else []
                with environment_variable("KONFAI_CONFIG_PATH", key_tmp):
                    with Config(key_tmp) as config:
                        if not isinstance(config.config, collections.abc.Mapping):
                            if config.config in (None, "None"):
                                return None
                            name = key_tmp.rsplit(".", 1)[-1]
                            if isinstance(config.config, list):
                                # The list form spells a chain; the key of one object takes a mapping.
                                raise ConfigError(
                                    f"'{key_tmp}' holds a list where a block is expected: only a chain is"
                                    " written as a list.",
                                    f"Write its settings as a mapping under '{name}:' ('{name}: {{}}' binds"
                                    " every default).",
                                )
                            # `optimizer: AdamW` where a block is expected is refused, never bound to None.
                            raise ConfigError(
                                f"'{key_tmp}' holds the value '{config.config}' where a block is expected.",
                                f"Nest its settings under '{name}:' as a mapping (or write 'None' to disable it).",
                            )
                        for ledger in _ledgers:  # a parameter the caller supplies itself is a read one
                            ledger.read(tuple(config.keys), *without)

                        kwargs = {}
                        params = list(inspect.signature(function).parameters.values())
                        for param in params[len(args) :]:
                            if param.name in without:
                                continue

                            # ``*args`` and ``**kwargs`` name no parameter: nothing to bind.
                            if param.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}:
                                continue

                            value = _bind_parameter(function, config, param, key_tmp)
                            if value is not _SKIP:
                                kwargs[param.name] = value
                        return function(*args, **kwargs)
            return function(*args, **kwargs)

        return new_function

    return decorator


def record_given_arguments(cls: type) -> None:
    """Make ``cls`` record, on each instance, the constructor arguments as given (``_konfai_given``).

    :mod:`konfai.api` writes a workflow tree from live objects by sending the recorded kwargs back
    through the binder. Only the outermost constructor records: a subclass delegating to
    ``super().__init__`` keeps its own spelling. Applied by the extension bases' ``__init_subclass__``,
    so a subclass that defines no ``__init__`` inherits a recording one. An ``__init__`` taking
    ``*args`` records nothing and :mod:`konfai.api` refuses it by name.
    """
    # A subclass with no __init__ of its own wraps the inherited one here.
    original = cls.__dict__.get("__init__") or cls.__init__  # type: ignore[misc]
    if getattr(original, "_konfai_records", False):
        return
    signature = inspect.signature(original)

    @functools.wraps(original)
    def recording(self: object, *args: object, **kwargs: object) -> None:
        if not hasattr(self, "_konfai_given"):
            arguments: dict[str, object] | None = {}
            try:
                bound = signature.bind(self, *args, **kwargs)
            except TypeError:
                arguments = None  # the original call raises its own, better error just below
            if arguments is not None:
                for name, value in list(bound.arguments.items())[1:]:
                    kind = signature.parameters[name].kind
                    if kind is inspect.Parameter.VAR_POSITIONAL:
                        arguments = None
                        break
                    if kind is inspect.Parameter.VAR_KEYWORD:
                        arguments.update(dict(value))  # type: ignore[call-overload]
                    else:
                        arguments[name] = value
            # None is recorded too: it marks the instance as spoken for, so a delegating super().__init__
            # cannot record the inner spelling under the outer class's name.
            self._konfai_given = arguments  # type: ignore[attr-defined]
        original(self, *args, **kwargs)

    recording._konfai_records = True  # type: ignore[attr-defined]
    cls.__init__ = recording  # type: ignore[method-assign, misc]
