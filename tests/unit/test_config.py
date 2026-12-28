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

"""Tests for the config reflection engine (``konfai.utils.config``).

Covers ``Config`` file handling and error messages, ``apply_config`` type binding
(literals, unions, dicts, booleans), write-back round-trips (including dotted dict
keys), and the config env-var bookkeeping.
"""

import _pyio
import contextlib
import os
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

import pytest
import ruamel.yaml
from konfai.utils.config import (
    Config,
    Range,
    _load_tree,
    _write_tree,
    apply_config,
    config,
    initializing,
    strict_config,
)
from konfai.utils.errors import ConfigError
from konfai.utils.utils import OverlapSpec


def _fail_input(_: str) -> str:
    raise AssertionError("input should not be used")


# --------------------------------------------------------------------------------------
# Config file handling and error messages
# --------------------------------------------------------------------------------------


def test_config_missing_file_raises_clear_error_without_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "missing.yml"
    monkeypatch.setenv("KONFAI_config_file", str(config_path))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setattr("builtins.input", _fail_input)

    with pytest.raises(ConfigError) as exc_info:
        with Config("Trainer"):
            pass

    # The error must name the file and hint at the real fix (a command that exists).
    msg = str(exc_info.value)
    assert "missing.yml" in msg
    assert "does not exist" in msg
    assert "--init" in msg


def test_config_missing_file_refuses_whatever_the_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generation is `konfai <CMD> --init` (which creates the file first); no mode materializes one."""
    config_path = tmp_path / "generated.yml"
    monkeypatch.setenv("KONFAI_config_file", str(config_path))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "default")
    monkeypatch.setattr("builtins.input", _fail_input)

    with pytest.raises(ConfigError):
        with Config("Trainer"):
            pass
    assert not config_path.exists()


def test_config_missing_env_var_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KONFAI_config_file", raising=False)

    with pytest.raises(KeyError):
        Config("Trainer")


def test_get_value_returns_default_when_key_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "empty.yml"
    config_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("KONFAI_config_file", str(config_path))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "default")
    monkeypatch.setattr("builtins.input", _fail_input)

    with Config("Root") as cfg:
        value = cfg.get_value("missing_key", "default|FALLBACK")

    assert value == "FALLBACK"


def test_config_raises_on_invalid_yaml_syntax(write_config) -> None:
    write_config("key: {unclosed\n", name="broken.yml")

    with pytest.raises(ConfigError) as exc_info:
        with Config("Root"):
            pass

    msg = str(exc_info.value)
    assert "Invalid YAML syntax" in msg
    assert "broken.yml" in msg


def test_type_mismatch_error_names_field_and_type(write_config) -> None:
    write_config("Root:\n  count: hello\n")

    class Root:
        def __init__(self, count: int = 0) -> None:
            self.count = count

    with pytest.raises(ConfigError) as exc_info:
        apply_config("Root")(Root)()

    msg = str(exc_info.value)
    assert "count" in msg
    assert "int" in msg


# --------------------------------------------------------------------------------------
# apply_config type binding
# --------------------------------------------------------------------------------------


def test_apply_config_preserves_none_for_optional_nested_objects(write_config) -> None:
    write_config("Root:\n  child: None\n")

    @config("child")
    class Child:
        def __init__(self, value: int = 1) -> None:
            self.value = value

    class Root:
        def __init__(self, child: Child | None = None) -> None:
            self.child = child

    root = apply_config("Root")(Root)()

    assert root.child is None


def test_apply_config_keeps_a_none_default_when_the_config_is_silent(write_config) -> None:
    """A config that never names an ``X | None = None`` object leaves it None, and records that.

    Binding it anyway would construct X and write X's OWN defaults back, so a model declaring "no
    patch" ran with a patch nobody configured, and the resolved config, the record of the run,
    described that phantom instead of what happened.
    """
    config_path = write_config("Root: {}\n")

    @config("Child")
    class Child:
        def __init__(self, value: int = 1) -> None:
            self.value = value

    class Root:
        def __init__(self, child: Child | None = None) -> None:
            self.child = child

    root = apply_config("Root")(Root)()

    assert root.child is None
    # "None" (the string) is how KonfAI spells an absent object in a resolved config, as every
    # `overlap: None` / `augmentations: None` in the shipped configs does.
    written = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert written["Root"]["Child"] == "None"


def test_apply_config_binds_an_optional_with_a_non_none_default(write_config) -> None:
    """``X | None = X()`` is the opposite declaration: the object exists unless the config says None.

    This is what keeps ``DatasetPatch``-style defaults instantiated by a silent config.
    """
    write_config("Root: {}\n")

    @config("Child")
    class Child:
        def __init__(self, value: int = 1) -> None:
            self.value = value

    class Root:
        def __init__(self, child: Child | None = Child()) -> None:
            self.child = child

    root = apply_config("Root")(Root)()

    assert isinstance(root.child, Child)
    assert root.child.value == 1


def test_apply_config_accepts_literal_value(write_config) -> None:
    write_config("Root:\n  mode: eval\n")

    class Root:
        def __init__(self, mode: Literal["train", "eval"] = "train") -> None:
            self.mode = mode

    root = apply_config("Root")(Root)()

    assert root.mode == "eval"


def test_apply_config_binds_optional_literal(write_config) -> None:
    # Literal[...] | None unwraps to Literal[...] and must still bind as a literal, not fall through to
    # object instantiation.
    write_config("Root:\n  mode: eval\n")

    class Root:
        def __init__(self, mode: Literal["train", "eval"] | None = None) -> None:
            self.mode = mode

    assert apply_config("Root")(Root)().mode == "eval"


def test_apply_config_binds_a_type_annotated_inside_an_optional(write_config) -> None:
    write_config("Root:\n  size: 4\n")

    class Root:
        def __init__(self, size: Annotated[int, Range(1, 8)] | None = None) -> None:
            self.size = size

    assert apply_config("Root")(Root)().size == 4


def test_apply_config_materializes_non_string_literal_default(write_config) -> None:
    # A non-string Literal default is written back as the "default|X" marker; on re-bind it must
    # recover the correctly-typed member (int/bool), not fail the membership check on a string "X".
    write_config("Root:\n  level: default|2\n  flag: default|True\n")

    class Root:
        def __init__(self, level: Literal[1, 2, 3] = 1, flag: Literal[True, False] = True) -> None:
            self.level = level
            self.flag = flag

    root = apply_config("Root")(Root)()

    assert root.level == 2 and isinstance(root.level, int)
    assert root.flag is True


def test_apply_config_rejects_invalid_literal_value(write_config) -> None:
    write_config("Root:\n  mode: invalid\n")

    class Root:
        def __init__(self, mode: Literal["train", "eval"] = "train") -> None:
            self.mode = mode

    with pytest.raises(ConfigError, match="Invalid value 'invalid'") as exc_info:
        apply_config("Root")(Root)()

    # The error must mention the valid options.
    msg = str(exc_info.value)
    assert "train" in msg or "eval" in msg


@pytest.mark.parametrize(
    ("literal", "expected"),
    [("true", True), ("1", True), ("yes", True), ("false", False), ("0", False), ("no", False)],
)
def test_apply_config_parses_boolean_strings(write_config, literal: str, expected: bool) -> None:
    write_config(f"Root:\n  enabled: '{literal}'\n")

    class Root:
        def __init__(self, enabled: bool = True) -> None:
            self.enabled = enabled

    assert apply_config("Root")(Root)().enabled is expected


def test_apply_config_rejects_unknown_boolean_string(write_config) -> None:
    write_config("Root:\n  enabled: 'sometimes'\n")

    class Root:
        def __init__(self, enabled: bool = True) -> None:
            self.enabled = enabled

    with pytest.raises(ConfigError, match="expected bool"):
        apply_config("Root")(Root)()


def test_apply_config_instantiates_dict_of_nested_objects(write_config) -> None:
    write_config("Root:\n  children:\n    left:\n      value: 3\n    right:\n      value: 7\n")

    class Child:
        def __init__(self, value: int) -> None:
            self.value = value

    class Root:
        def __init__(self, children: dict[str, Child]) -> None:
            self.children = children

    root = apply_config("Root")(Root)()

    assert sorted(root.children) == ["left", "right"]
    assert root.children["left"].value == 3
    assert root.children["right"].value == 7


def test_apply_config_preserves_dict_of_primitives(write_config) -> None:
    write_config("Root:\n  weights:\n    mae: 1\n    ssim: 2\n")

    class Root:
        def __init__(self, weights: dict[str, int]) -> None:
            self.weights = weights

    root = apply_config("Root")(Root)()

    assert root.weights == {"mae": 1, "ssim": 2}


def test_apply_config_converts_sequence_of_union_scalars(write_config) -> None:
    write_config("Root:\n  values:\n    - '1'\n    - 2\n    - '3'\n")

    class Root:
        def __init__(self, values: list[int | float]) -> None:
            self.values = values

    root = apply_config("Root")(Root)()

    assert root.values == [1, 2, 3]
    assert all(isinstance(value, int) for value in root.values)


def test_apply_config_union_keeps_the_value_type_over_lossy_coercion(write_config) -> None:
    # Patch.overlap's union. A value whose YAML type already matches a member must bind unchanged: coercing in
    # declaration order turns ``overlap: 0.25`` into ``int(0.25) == 0`` (silent no overlap),
    # lets ``str`` swallow a list, and never reaches a ``list[...]`` member at all.
    write_config("Root:\n  frac: 0.25\n  voxels: 8\n  percent: '20%'\n  per_axis:\n    - 10\n    - 20\n    - 0\n")

    class Root:
        def __init__(
            self,
            frac: OverlapSpec = None,
            voxels: OverlapSpec = None,
            percent: OverlapSpec = None,
            per_axis: OverlapSpec = None,
        ) -> None:
            self.frac = frac
            self.voxels = voxels
            self.percent = percent
            self.per_axis = per_axis

    root = apply_config("Root")(Root)()

    assert root.frac == 0.25 and isinstance(root.frac, float)  # not int(0.25) == 0
    assert root.voxels == 8 and isinstance(root.voxels, int)
    assert root.percent == "20%"
    assert list(root.per_axis) == [10, 20, 0] and isinstance(root.per_axis, list)  # not the string "[10, 20, 0]"


@pytest.mark.parametrize(
    ("key", "yaml_value", "expected"),
    [
        ("count", "1.5", None),
        ("count", "3.0", 3),
        ("count", "1e3", 1000),
        ("shape", "[0.8, 0.8, 0.8]", None),
        ("shape", "[4.0, 8]", [4, 8]),
        ("size", "[1, 2.5]", None),
        ("size", "2.0", 2),
    ],
)
def test_apply_config_refuses_a_fraction_under_an_int(write_config, key: str, yaml_value: str, expected) -> None:
    # int(0.8) binds 0, and 0 is Resample's keep-this-axis sentinel: `shape: [0.8, 0.8, 0.8]` ran as a
    # no-op, exit 0. A whole float still binds (3.0, 1e3); a fraction is refused with its key, whether
    # the parameter is an int, a list of them or a union holding one.
    write_config(f"Root:\n  {key}: {yaml_value}\n")

    class Root:
        def __init__(self, count: int = 1, shape: list[int] = [1], size: int | list[int] = 1) -> None:
            self.values = {"count": count, "shape": shape, "size": size}

    if expected is None:
        with pytest.raises(ConfigError, match=key):
            apply_config("Root")(Root)()
    else:
        assert apply_config("Root")(Root)().values[key] == expected


def test_apply_config_binds_a_bare_tensor_parameter_as_a_value(write_config) -> None:
    # A bare (or Optional) ``torch.Tensor`` annotation is a value, not a nested config object:
    # without the tensor dispatch it fell through to _bind_config_object, which dropped the
    # configured value (Optional) or tried to instantiate Tensor from the config subtree.
    import torch

    write_config("Root:\n  weight:\n    - 1.0\n    - 2.0\n    - 3.0\n")

    class Root:
        def __init__(self, weight: torch.Tensor = None, bias: torch.Tensor | None = None) -> None:
            self.weight = weight
            self.bias = bias

    root = apply_config("Root")(Root)()

    assert isinstance(root.weight, torch.Tensor) and root.weight.tolist() == [1.0, 2.0, 3.0]
    assert root.bias is None  # unconfigured Optional stays None


def test_apply_config_refuses_a_nested_block_where_a_value_is_expected(write_config) -> None:
    """A mapping where the annotation says ``str`` is a parse error, not a stringified mapping.

    ``str(CommentedMap)`` never fails, so a union containing ``str`` would otherwise bind a nested
    block to its repr, and the failure would surface far from the config line that caused it ("All
    data entries were excluded": a matching symptom for a parsing cause).
    """
    write_config("Root:\n  subset:\n    CT:\n      - CASE_000\n      - CASE_001\n")

    class Root:
        def __init__(self, subset: str | list[int] | list[str] | None = None) -> None:
            self.subset = subset

    with pytest.raises(ConfigError) as error:
        apply_config("Root")(Root)()

    assert "subset" in str(error.value) and "nested block" in str(error.value)


def test_apply_config_binds_scalar_float_or_str_union(write_config) -> None:
    # Mirrors the Clip transform (``min_value``/``max_value: float | str``) which accepts numeric
    # bounds as well as string sentinels such as ``min`` / ``percentile:99.5``.
    write_config("Root:\n  low: min\n  high: 'percentile:99.5'\n  fixed: 1024\n")

    class Root:
        def __init__(
            self,
            low: float | str = 0.0,
            high: float | str = 0.0,
            fixed: float | str = 0.0,
        ) -> None:
            self.low = low
            self.high = high
            self.fixed = fixed

    root = apply_config("Root")(Root)()

    assert root.low == "min"
    assert root.high == "percentile:99.5"
    assert root.fixed == 1024.0
    assert isinstance(root.fixed, float)


def test_apply_config_honors_konfai_without_for_skipped_parameters(write_config) -> None:
    write_config("Root:\n  kept: 5\n  skipped: 42\n")

    class Root:
        def __init__(self, kept: int, skipped: int = 0) -> None:
            self.kept = kept
            self.skipped = skipped

    root = apply_config("Root")(Root)(konfai_without=["skipped"])

    assert root.kept == 5
    assert root.skipped == 0


# --------------------------------------------------------------------------------------
# Write-back round-trips
# --------------------------------------------------------------------------------------


class _RoundTripRoot:
    def __init__(self, weights: dict[str, int] = {"mae": 1, "ssim": 2}) -> None:
        self.weights = weights


def test_dict_of_primitives_default_round_trips(write_config) -> None:
    config_path = write_config("Root: {}\n")  # Root present but no 'weights'

    # Run 1: the default materialises and is written back.
    first = apply_config("Root")(_RoundTripRoot)()
    assert first.weights == {"mae": 1, "ssim": 2}

    # The write-back must persist the values, not collapse the dict to an empty mapping.
    written = config_path.read_text(encoding="utf-8")
    assert "mae" in written and "ssim" in written

    # Run 2: reading the written file must return the same dict, never {}.
    second = apply_config("Root")(_RoundTripRoot)()
    assert second.weights == {"mae": 1, "ssim": 2}


def test_each_default_key_of_a_dict_default_binds_its_own_value(write_config) -> None:
    class Root:
        def __init__(self, weights: dict[str, int] = {"default|mae": 1, "default|ssim": 2}) -> None:
            self.weights = weights

    write_config("Root: {}\n")

    assert apply_config("Root")(Root)().weights == {"mae": 1, "ssim": 2}


# A dotted dict key (e.g. a PerceptualLoss module path ``UNetBlock_0.DownConvBlock.Activation_1``)
# must be treated as a single flat config key. Splitting it on ``.`` into navigation levels means
# the user's value is never found (code defaults bind) and the write-back explodes the key into a
# bogus nested subtree.


class _DottedChild:
    def __init__(self, value: int = 1) -> None:
        self.value = value


class _DottedRoot:
    def __init__(self, children: dict[str, _DottedChild] = {"a.b.c": _DottedChild(1)}) -> None:
        self.children = children


def test_apply_config_honors_value_under_dotted_dict_key(write_config) -> None:
    write_config("Root:\n  children:\n    a.b.c:\n      value: 99\n")

    root = apply_config("Root")(_DottedRoot)()

    assert list(root.children) == ["a.b.c"]
    # A split dotted key would leave this silently 1 (the code default).
    assert root.children["a.b.c"].value == 99


def test_apply_config_does_not_explode_dotted_dict_key_on_writeback(write_config) -> None:
    config_path = write_config("Root:\n  children:\n    a.b.c:\n      value: 99\n")

    apply_config("Root")(_DottedRoot)()

    data = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    children = data["Root"]["children"]
    # No exploded ``a: {b: {c: {value: 1}}}`` subtree may appear beside the flat key.
    assert set(children) == {"a.b.c"}
    assert "a" not in children
    assert children["a.b.c"]["value"] == 99


def test_apply_config_dotted_dict_key_round_trips(write_config) -> None:
    config_path = write_config("Root:\n  children:\n    a.b.c:\n      value: 99\n")

    first = apply_config("Root")(_DottedRoot)()
    assert first.children["a.b.c"].value == 99
    after_first = config_path.read_text(encoding="utf-8")

    # Second run reads the written-back file: value preserved and write-back idempotent.
    second = apply_config("Root")(_DottedRoot)()
    assert second.children["a.b.c"].value == 99
    assert config_path.read_text(encoding="utf-8") == after_first


def test_a_criterion_named_by_a_dotted_classpath_binds_its_own_block(write_config) -> None:
    from konfai.network.network import build_configured_criterions

    config_path = write_config("Root:\n  criterions_loader:\n    regression.MSE:\n      reduction: sum\n")

    (criterion,) = build_configured_criterions({"regression.MSE": {}}, "Root")

    assert criterion._reduction == "sum"
    written = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert set(written["Root"]["criterions_loader"]) == {"regression.MSE"}


def test_apply_config_colon_and_plain_dict_keys_unaffected(write_config) -> None:
    # Backward-compat guard: keys without ``.`` (``:``-separated module paths, plain
    # names) must bind as single flat keys and must not be escaped/exploded.
    config_path = write_config("R:\n  m:\n    X:Head:Conv:\n      value: 5\n    plain:\n      value: 8\n")

    class R:
        def __init__(self, m: dict[str, _DottedChild] = {"X:Head:Conv": _DottedChild(1), "plain": _DottedChild(1)}):
            self.m = m

    root = apply_config("R")(R)()

    assert root.m["X:Head:Conv"].value == 5
    assert root.m["plain"].value == 8
    data = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert set(data["R"]["m"]) == {"X:Head:Conv", "plain"}


def test_config_write_back_is_atomic_when_the_rename_fails(write_config, monkeypatch) -> None:
    """A failed rename leaves the on-disk config byte-identical: content reaches it only via os.replace."""
    config_path = write_config("Root:\n  count: 3\n")
    original = config_path.read_bytes()

    class Root:
        def __init__(self, count: int = 0) -> None:
            self.count = count

    replace_calls: list[tuple[str, str]] = []

    def failing_replace(src: object, dst: object) -> None:
        replace_calls.append((str(src), str(dst)))
        raise RuntimeError("crash at rename")

    # A non-OSError: an OSError is retried, then refused, pinned separately below.
    monkeypatch.setattr("konfai.utils.config.os.replace", failing_replace)

    with pytest.raises(RuntimeError, match="crash at rename"):
        apply_config("Root")(Root)()

    assert replace_calls, "the write-back must land through os.replace, never a bare open(target, 'w')"
    assert config_path.read_bytes() == original  # a concurrent reader never sees a truncated config
    assert list(config_path.parent.glob("*.tmp")) == []  # the temp file is removed on failure


@pytest.mark.parametrize(("ending", "platform_ending"), [(b"\n", "\r\n"), (b"\r\n", "\n")])
def test_config_write_back_keeps_the_files_line_ending(write_config, monkeypatch, ending, platform_ending) -> None:
    """A config keeps its line ending on a platform whose text files use the other one: an LF file
    checked out on Windows is not rewritten CRLF by its first run."""
    config_path = write_config("")
    config_path.write_bytes(b"Root:\n  count: 3\n".replace(b"\n", ending))
    # The pure-Python text layer reads os.linesep, the translation the C one does on Windows.
    monkeypatch.setattr(os, "linesep", platform_ending)
    monkeypatch.setattr("konfai.utils.config.open", _pyio.open, raising=False)

    class Root:
        def __init__(self, count: int = 0, added: int = 5) -> None:
            self.count = count

    apply_config("Root")(Root)()

    written = config_path.read_bytes()
    assert b"added: 5" in written
    assert written == written.replace(b"\r\n", b"\n").replace(b"\n", ending)


def test_config_write_back_retries_a_denied_rename_and_never_writes_in_place(write_config, monkeypatch) -> None:
    """A transient OSError from os.replace (Windows: an indexer holding the target) is retried and the
    file is replaced whole; a persistent one refuses with a ConfigError and leaves the file as it was.
    Never an in-place rewrite: a concurrent reader would see it truncated and bind all-defaults."""
    config_path = write_config("Root:\n  count: 3\n")

    class Root:
        def __init__(self, count: int = 0) -> None:
            self.count = count

    real_replace = os.replace
    denials: list[int] = []

    def transient_denial(src: object, dst: object) -> None:
        if len(denials) < 2:
            denials.append(1)
            raise OSError("target busy")
        real_replace(src, dst)

    monkeypatch.setattr("konfai.utils.config.os.replace", transient_denial)
    monkeypatch.setattr("konfai.utils.config.time.sleep", lambda _seconds: None)
    root = apply_config("Root")(Root)()
    assert root.count == 3 and len(denials) == 2
    data = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert data == {"Root": {"count": 3}}
    assert list(config_path.parent.glob("*.tmp")) == []

    monkeypatch.setattr("konfai.utils.config.os.replace", lambda src, dst: (_ for _ in ()).throw(OSError("held")))
    before = config_path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="atomically"):
        apply_config("Root")(Root)()
    assert config_path.read_text(encoding="utf-8") == before  # the file was left unchanged
    assert list(config_path.parent.glob("*.tmp")) == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
@pytest.mark.parametrize("mode", [0o600, 0o660, 0o444], ids=["private", "group-shared", "read-only"])
def test_config_write_back_keeps_the_file_permissions(write_config, mode: int) -> None:
    """The write-back replaces the file with a new one: it keeps the permissions the file had, not the
    ones the umask gives a new file (a private config would become readable, a shared one read-only)."""
    config_path = write_config("Root:\n  count: 3\n")
    config_path.chmod(mode)

    class Root:
        def __init__(self, count: int = 0, rate: float = 0.5) -> None:
            self.count = count

    apply_config("Root")(Root)()
    assert "rate: 0.5" in config_path.read_text(encoding="utf-8")
    assert config_path.stat().st_mode & 0o7777 == mode


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need a privilege on Windows")
def test_config_write_back_writes_a_linked_config_where_it_lives(write_config) -> None:
    """The write-back goes to the file a link names, which stays a link: replacing the link would leave the real
    config unchanged and a copy in its place."""
    real = write_config("Root:\n  count: 3\n")
    link = real.with_name("Linked.yml")
    link.symlink_to(real.name)

    _write_tree(link, _load_tree(link) | {"Other": 1})
    assert link.is_symlink() and "Other: 1" in real.read_text(encoding="utf-8")


def test_config_write_back_keeps_a_config_of_comments_alone(write_config) -> None:
    """A config holding only comments (a header written before ``--init``) keeps them, as they are written."""
    config_path = write_config("# header\n#second line")  # no final newline

    tree = _load_tree(config_path)
    tree["Root"] = {"count": 3}
    _write_tree(config_path, tree)
    assert config_path.read_text(encoding="utf-8") == "# header\n#second line\nRoot:\n  count: 3\n"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX directory permissions, not as root")
def test_config_write_back_in_a_read_only_directory_is_a_config_error(write_config) -> None:
    """The temporary file of the write-back lives beside the config: a directory that refuses it is a
    refusal naming the config, not a PermissionError on a file the user never created."""
    config_path = write_config("Root:\n  count: 3\n")
    before = config_path.read_bytes()

    class Root:
        def __init__(self, count: int = 0) -> None:
            self.count = count

    config_path.parent.chmod(0o555)
    try:
        with pytest.raises(ConfigError, match="Could not write the resolved config") as refusal:
            apply_config("Root")(Root)()
    finally:
        config_path.parent.chmod(0o755)
    assert str(config_path) in str(refusal.value)
    assert config_path.read_bytes() == before
    assert list(config_path.parent.glob("*.tmp")) == []


def test_a_reader_never_sees_the_config_a_writer_is_replacing(write_config) -> None:
    """A run rewrites the config it read while an independent launch may be reading it: that reader
    must see the whole old document or the whole new one. The write is temp + ``os.replace``, so the
    two never overlap; an in-place rewrite would hand the reader a truncated document, and every key
    it lost would silently bind its default.

    The document is padded to ~70 KB because that is what makes the failure visible: an in-place
    rewrite of a two-line file is nearly instantaneous, and the race would be missed.
    """
    config_path = write_config("Root:\n  count: 1\n")
    padding = {f"key_{index}": "v" * 256 for index in range(256)}
    trees = [{"Root": {"count": count, **padding}} for count in (1, 2)]
    _write_tree(config_path, trees[0])

    done = threading.Event()
    observed: list[str] = []
    reads = 0

    def rewrite() -> None:
        try:
            for index in range(20):
                _write_tree(config_path, trees[index % 2])
        except ConfigError:
            # Windows denies os.replace while a reader holds the target; the retry loop and its
            # refusal are pinned above. Here the reader's observation is what matters.
            pass
        finally:
            done.set()

    def reread() -> None:
        nonlocal reads
        while not done.is_set():
            try:
                root = _load_tree(config_path).get("Root", {})
            except ConfigError as error:  # a truncated document is not YAML the loader accepts
                observed.append(f"unreadable: {error}")
                return
            if root.get("count") not in (1, 2) or len(root) != len(padding) + 1:
                observed.append(f"partial: count={root.get('count')!r}, {len(root)} keys")
                return
            reads += 1

    writer, reader = threading.Thread(target=rewrite), threading.Thread(target=reread)
    reader.start()
    writer.start()
    writer.join(timeout=60)
    reader.join(timeout=60)

    assert observed == []
    assert reads > 1, "the reader read nothing while the writer ran, so it observed nothing"
    assert not writer.is_alive() and not reader.is_alive()
    assert list(config_path.parent.glob("*.tmp")) == []


# --------------------------------------------------------------------------------------
# Config env-var bookkeeping
# --------------------------------------------------------------------------------------


def test_apply_config_restores_config_env(write_config, monkeypatch: pytest.MonkeyPatch) -> None:
    write_config("Root:\n  Child:\n    value: 7\n")
    monkeypatch.setenv("KONFAI_CONFIG_PATH", "before.path")
    monkeypatch.setenv("KONFAI_CONFIG_VARIABLE", "before.variable")

    @config("Child")
    class Child:
        def __init__(self, value: int = 0) -> None:
            self.value = value

    child = apply_config("Root")(Child)()

    assert child.value == 7
    assert os.environ["KONFAI_CONFIG_PATH"] == "before.path"
    assert os.environ["KONFAI_CONFIG_VARIABLE"] == "before.variable"


def test_apply_config_keeps_config_path_during_constructor_call(write_config) -> None:
    write_config("Root:\n  Child:\n    value: 7\n")

    @config("Child")
    class Child:
        def __init__(self, value: int = 0) -> None:
            self.value = value
            self.config_path = os.environ["KONFAI_CONFIG_PATH"]

    child = apply_config("Root")(Child)()

    assert child.value == 7
    assert child.config_path == "Root.Child"


def test_a_block_type_outside_its_two_names_is_refused(tmp_path: Path, monkeypatch) -> None:
    # A `block_type` str tested only for "Conv" builds the residual model for every other value, a
    # typo included: another architecture, another checkpoint, and nothing says so.
    from konfai.models.python.segmentation.UNet import UNet
    from konfai.utils.config import apply_config

    config = tmp_path / "Config.yml"
    config.write_text("M:\n  block_type: Cnov\n  channels: [1, 8, 16]\n  nb_class: 2\n")
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")

    with pytest.raises(ConfigError) as error:
        apply_config("M")(UNet)()
    assert "'Conv', 'Res'" in str(error.value)


def test_union_with_literal_member_does_not_crash() -> None:
    # A typing-only origin (Literal) is not a class: the runtime-match fast path must skip it
    # instead of raising TypeError in isinstance, and let another member bind the value.
    from konfai.utils.config import _convert_union_sequence_value

    assert _convert_union_sequence_value("beta", (Literal["alpha", "beta"], str), "p") == "beta"


# --------------------------------------------------------------------------------------
# Shape refusals: wrong-shaped YAML fails at the key that caused it, never silently
# --------------------------------------------------------------------------------------


class _Engine:
    def __init__(self, rate: float = 0.5) -> None:
        self.rate = rate


class _ShapeRoot:
    def __init__(self, name: str = "run", sizes: list[int] = [1, 2], engine: "_Engine | None" = None) -> None:
        self.name, self.sizes, self.engine = name, sizes, engine


def test_a_scalar_where_an_object_block_is_expected_refuses(write_config) -> None:
    # `Engine: AdamW` instead of a block is refused: bound to None, the run would proceed without
    # the object (an optimizer that never steps), silently.
    write_config("Root:\n  Engine: AdamW\n")
    with pytest.raises(ConfigError, match="where a block is expected"):
        apply_config("Root.Engine")(_Engine)()


@config("Optimizer")
class _NestedOptimizer:
    def __init__(self, mode: Literal["a", "b"] = "a", overlap: float | str | None = None, lr: float = 0.1) -> None:
        if lr < 0:
            raise ConfigError("A negative learning rate descends nothing.", "Write a positive lr.")
        if lr > 1:
            raise ValueError("lr above 1 diverges")


@config("Child")
class _NestedChild:
    def __init__(self, optimizer: _NestedOptimizer = _NestedOptimizer()) -> None:
        self.optimizer = optimizer


class _NestedRoot:
    def __init__(self, child: _NestedChild = _NestedChild(), mode: Literal["a", "b"] = "a") -> None:
        self.child, self.mode = child, mode


@pytest.mark.parametrize(
    ("block", "located"),
    [
        ("mode: null", "for parameter 'Root.mode' expected one of"),
        ("Child:\n    Optimizer:\n      mode: c", "for parameter 'Root.Child.Optimizer.mode' expected one of"),
        ("Child:\n    Optimizer:\n      overlap:\n        x: 1", "Parameter 'Root.Child.Optimizer.overlap' was given"),
        ("Child:\n    Optimizer: AdamW", "'Root.Child.Optimizer' holds the value 'AdamW'"),
        ("Child:\n    Optimizer:\n      lr: -1", "at 'Root.Child.Optimizer': A negative learning rate"),
        ("Child:\n    Optimizer:\n      lr: 2", "at 'Root.Child.Optimizer': lr above 1 diverges"),
    ],
)
def test_a_nested_refusal_names_its_full_key_path_once(write_config, block: str, located: str) -> None:
    """A Literal or union refusal names the key with its section; a refusal nested two blocks deep reads
    once, located at the innermost block (a constructor's own refusal keeps its hint)."""
    write_config(f"Root:\n  {block}\n")
    with pytest.raises(ConfigError) as refusal:
        apply_config("Root")(_NestedRoot)()
    message = str(refusal.value)
    assert located in message
    assert message.count("[Config]") == 1
    if "negative" in located:
        assert "→\tWrite a positive lr." in message


def test_an_explicit_none_at_an_object_key_still_binds_none(write_config) -> None:
    write_config("Root:\n  Engine: None\n")
    assert apply_config("Root.Engine")(_Engine)() is None
    write_config("Root:\n  Engine: null\n")
    assert apply_config("Root.Engine")(_Engine)() is None


def test_a_scalar_at_an_intermediate_level_refuses_with_the_path(write_config) -> None:
    write_config("Root: 5\n")
    with pytest.raises(ConfigError, match="'Root' holds the value '5'"):
        apply_config("Root.Engine")(_Engine)()


def test_a_block_under_a_str_parameter_refuses_instead_of_binding_its_repr(write_config) -> None:
    write_config("Root:\n  name:\n    foo: bar\n")
    with pytest.raises(ConfigError, match="nested block"):
        apply_config("Root")(_ShapeRoot)()


def test_a_list_under_a_str_parameter_refuses_instead_of_binding_its_repr(write_config) -> None:
    write_config("Root:\n  name: [a, b]\n")
    with pytest.raises(ConfigError, match="takes a str"):
        apply_config("Root")(_ShapeRoot)()


def test_a_path_parameter_binds_a_path_and_takes_none(write_config) -> None:
    write_config("Root:\n  weights: folds/a.pt\n  mask: None\n")

    class Root:
        def __init__(self, weights: Path, mask: Path | None = Path("mask.mha")) -> None:
            self.held = weights, mask

    assert apply_config("Root")(Root)().held == (Path("folds/a.pt"), None)


def test_list_elements_are_coerced_to_the_declared_type(write_config) -> None:
    write_config("Root:\n  sizes: ['3', '4']\n")
    assert apply_config("Root")(_ShapeRoot)().sizes == [3, 4]


def test_a_wrong_shaped_list_element_refuses_with_its_index(write_config) -> None:
    write_config("Root:\n  sizes: [3, {a: 1}]\n")
    with pytest.raises(ConfigError, match="Element 1"):
        apply_config("Root")(_ShapeRoot)()


def test_an_explicit_null_binds_none_instead_of_reactivating_the_default(write_config) -> None:
    # `name: null` (or an empty value) is the disabled spelling: materializing the default here
    # silently reactivated the very thing the line was written to suppress.
    config_path = write_config("Root:\n  name: null\n  sizes: [1]\n")
    root = apply_config("Root")(_ShapeRoot)()
    assert root.name is None
    assert "name: None" in config_path.read_text(encoding="utf-8")


class _Required:
    def __init__(
        self, count: int, sizes: list[int], loose, maybe: int | None, engine: _Engine, mode: Literal["a", "b"]
    ) -> None:
        self.count, self.loose, self.maybe, self.engine, self.mode = count, loose, maybe, engine, mode


def test_a_required_key_the_file_lacks_is_refused_with_its_path(write_config) -> None:
    """A parameter with no default bound None when the file lacked it, and wrote ``None`` back: the
    run failed later on a TypeError that named no key, and the next run read the written null."""
    path = write_config("Root:\n  sizes: [1]\n")
    with pytest.raises(ConfigError, match=r"missing required key 'Root\.count'"):
        apply_config("Root")(_Required)()
    assert "count" not in path.read_text(encoding="utf-8")


def test_a_shipped_stage_without_its_required_key_is_refused(write_config) -> None:
    from konfai.data.transform import InferenceStack, OneHot, Save

    write_config("Root:\n  OneHot: {}\n  Save: {}\n  InferenceStack: {}\n")
    with pytest.raises(ConfigError, match=r"missing required key 'Root\.OneHot\.num_classes'"):
        apply_config("Root.OneHot")(OneHot)()
    # A bare Save or InferenceStack falls back to the manager's dataset, as documented.
    assert apply_config("Root.Save")(Save)().dataset is None
    assert apply_config("Root.InferenceStack")(InferenceStack)().dataset is None


# --------------------------------------------------------------------------------------
# strict_config: a key nothing reads is refused, whoever would have read it
# --------------------------------------------------------------------------------------


class _Leaf:
    def __init__(self, depth: int = 1) -> None:
        self.depth = depth


@config("Nested")
class _Nested:
    def __init__(self, width: int = 2) -> None:
        self.width = width


class _StrictRoot:
    def __init__(self, kept: int = 0, leaf: _Leaf = _Leaf(), nested: _Nested = _Nested()) -> None:
        self.kept, self.leaf, self.nested = kept, leaf, nested


def test_strict_config_refuses_a_key_nothing_reads_with_its_path_and_the_closest_key(write_config) -> None:
    write_config("Root:\n  kept: 1\n  kep: 2\n  Nested:\n    widht: 3\n")
    with pytest.raises(ConfigError) as raised, strict_config("Root"):
        apply_config("Root")(_StrictRoot)()
    message = str(raised.value)
    assert "'Root.kep'" in message and "Did you mean 'kept'?" in message
    assert "'Root.Nested.widht'" in message and "Did you mean 'width'?" in message
    # What the level's readers name: the parent's own parameters, the flat child's, the keyed child's key.
    assert "'Root.kep' (keys read at that level: ['Nested', 'depth', 'kept'])" in message


def test_strict_config_counts_what_a_flat_child_and_a_keyed_child_read(write_config) -> None:
    """``leaf`` has no @config key: it binds on the SAME level as its parent and reads ``depth``
    there; ``Nested`` owns a sub-level, and its key is read by the parent. Neither is unknown."""
    write_config("Root:\n  kept: 1\n  depth: 4\n  Nested:\n    width: 5\n")
    with strict_config("Root"):
        root = apply_config("Root")(_StrictRoot)()
    assert (root.kept, root.leaf.depth, root.nested.width) == (1, 4, 5)


def test_strict_config_counts_a_konfai_without_parameter_as_read(write_config) -> None:
    write_config("Root:\n  kept: 5\n  skipped: 42\n")

    class Root:
        def __init__(self, kept: int, skipped: int = 0) -> None:
            self.kept, self.skipped = kept, skipped

    with strict_config("Root"):
        root = apply_config("Root")(Root)(konfai_without=["skipped"])
    assert (root.kept, root.skipped) == (5, 0)


def test_strict_config_leaves_a_dict_of_objects_entries_free_and_checks_inside_them(write_config) -> None:
    write_config("Root:\n  children:\n    left:\n      value: 3\n    right:\n      valeu: 7\n")

    class Child:
        def __init__(self, value: int = 0) -> None:
            self.value = value

    class Root:
        def __init__(self, children: dict[str, Child]) -> None:
            self.children = children

    with (
        pytest.raises(ConfigError, match=r"'Root\.children\.right\.valeu'.*Did you mean 'value'"),
        strict_config("Root"),
    ):
        apply_config("Root")(Root)()


def test_strict_config_refuses_a_missing_root_before_anything_binds(write_config) -> None:
    write_config("Rot:\n  kept: 2\n")
    with pytest.raises(ConfigError, match="declares no 'Root' root"), strict_config("Root"):
        raise AssertionError("refused before anything binds")


@pytest.mark.parametrize("refuse", [True, False])
def test_strict_config_refuses_a_misspelled_root_without_writing_whatever_refuse_says(
    write_config, refuse: bool
) -> None:
    """``Trainee:`` under TRAIN was only warned: a full default ``Trainer:`` block was appended beside it
    (137 -> 254 lines), the run failed on an unrelated dataset error, and fixing the spelling then left
    a duplicate ``Trainer`` key in the file."""
    content = "Rot:\n  kept: 2\n"
    path = write_config(content)
    with pytest.raises(ConfigError, match="declares no 'Root' root"), strict_config("Root", refuse=refuse):
        apply_config("Root")(_StrictRoot)()
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("refuse", [True, False])
@pytest.mark.parametrize("content", ["Root:\n", "Root: null\n", "Root: None\n"])
def test_strict_config_refuses_an_empty_root_whatever_refuse_says(write_config, content: str, refuse: bool) -> None:
    """An empty root binds the workflow to None: TRAIN then failed on ``'NoneType' object has no
    attribute 'set_lr'``, and a validation build of EVALUATION or TRANSFORM reported success."""
    path = write_config(content)
    with pytest.raises(ConfigError, match="empty 'Root' root"), strict_config("Root", refuse=refuse):
        apply_config("Root")(_StrictRoot)()
    assert path.read_text(encoding="utf-8") == content


@pytest.mark.parametrize("spelling", ["", " null", " None"])
@pytest.mark.parametrize(
    ("root", "key"),
    [
        ("Trainer", "Dataset"),
        ("Trainer", "Model"),
        ("Predictor", "Dataset"),
        ("Predictor", "Model"),
        ("Evaluator", "Dataset"),
        ("Transformer", "Dataset"),
    ],
)
def test_an_emptied_dataset_or_model_under_a_workflow_root_is_refused(
    write_config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, root: str, key: str, spelling: str
) -> None:
    """An emptied block bound the workflow's dataset or model to None, and the workflow then failed
    on a raw AttributeError ('patch', 'get_model', 'manual_seed') that named no key."""
    import importlib

    module_name, class_name, state, path_env = _WORKFLOWS[root]
    write_config(f"{root}:\n  {key}:{spelling}\n")
    monkeypatch.setenv("KONFAI_ROOT", root)
    monkeypatch.setenv("KONFAI_STATE", state)
    for name in path_env:
        monkeypatch.setenv(name, str(tmp_path / name))
    workflow = getattr(importlib.import_module(module_name), class_name)
    with pytest.raises(ConfigError, match=rf"'{root}\.{key}' is empty"), strict_config(root, refuse=False):
        apply_config()(workflow)()


def test_strict_config_can_warn_instead_of_refusing(write_config) -> None:
    """The legacy workflows' setting: existing files carry keys older versions wrote back, so the
    reader is told and the run goes on."""
    write_config("Root:\n  written_by_1_7: 2\n")
    with pytest.warns(UserWarning, match=r"'Root\.written_by_1_7'"), strict_config("Root", refuse=False):
        root = apply_config("Root")(_StrictRoot)()
    assert root.kept == 0


@pytest.mark.parametrize("initializing_", [False, True])
def test_a_warning_strict_block_refuses_a_key_whose_value_the_default_would_take(
    write_config, initializing_: bool
) -> None:
    """`epoch: 20` beside `epochs`, which took its default: the run would train 100 epochs on a warning.
    Refused, and the file left as written."""
    config_path = write_config("Root:\n  kep: 2\n")
    before = config_path.read_bytes()
    with (
        initializing() if initializing_ else contextlib.nullcontext(),
        pytest.raises(ConfigError, match=r"value would be lost[\s\S]*'Root\.kep': did you mean 'kept'"),
        strict_config("Root", refuse=False),
    ):
        apply_config("Root")(_StrictRoot)()
    assert config_path.read_bytes() == before


class _Pair:
    def __init__(self, pair: str = "default") -> None:
        self.source, self.dest = pair.split(":")


@pytest.mark.parametrize("refuse", [True, False])
def test_a_misspelling_that_fails_the_build_is_named_on_the_error(write_config, refuse: bool) -> None:
    """A misspelt key leaves its parameter to a default the build may fail on: the error that goes up
    names the key, and only a key beside one that took its default in its place."""
    write_config("Root:\n  pare: CT:CT\n  other: 1\n")
    with pytest.raises(ValueError) as raised, strict_config("Root", refuse=refuse):
        apply_config("Root")(_Pair)()
    notes = "\n".join(getattr(raised.value, "__notes__", []))
    assert "'Root.pare'" in notes and "did you mean 'pair'?" in notes
    assert "other" not in notes


@config("Stage")
class _Stage:
    def __init__(self, width: int = 1) -> None:
        if width > 1:
            raise ValueError("the first stage fails")


def test_outside_strict_config_the_binder_records_nothing_and_refuses_nothing(write_config) -> None:
    from konfai.utils import config as config_module

    write_config("Root:\n  kep: 2\n")
    root = apply_config("Root")(_StrictRoot)()
    assert root.kept == 0 and config_module._ledgers == []


def test_strict_config_reports_a_yaml_syntax_error_as_a_config_error(write_config) -> None:
    write_config("Root:\n  kept: [1, 2\n")
    with pytest.raises(ConfigError, match=r"Invalid YAML syntax .* at line"), strict_config("Root"):
        raise AssertionError("refused before anything binds")


# --------------------------------------------------------------------------------------
# strict_config: one read, one write, the same bytes as a write per context
# --------------------------------------------------------------------------------------


class _Entry:
    def __init__(self, value: int = 1, tags: list[str] = ["a", "b"]) -> None:
        self.value, self.tags = value, tags


@config("Optional")
class _Optional:
    def __init__(self, depth: int = 3) -> None:
        self.depth = depth


class _WideRoot:
    """Every shape the binder writes back: primitives, a flat child, a keyed child, a dict of
    objects the file holds and one it lacks, a dict of primitives, a list, a literal, an optional
    left None."""

    def __init__(
        self,
        kept: int = 0,
        leaf: _Leaf = _Leaf(),
        present: dict[str, _Entry] = {"only": _Entry()},
        nested: _Nested = _Nested(),
        entries: dict[str, _Entry] = {"first": _Entry(), "second": _Entry()},
        weights: dict[str, float] = {"mae": 1.0, "ssim": 0.5},
        shape: list[int] = [1, 256, 256],
        mode: Literal["train", "eval"] = "train",
        optional: _Optional | None = None,
        name: str = "run",
    ) -> None:
        self.kept, self.leaf, self.present, self.nested, self.entries = kept, leaf, present, nested, entries
        self.weights, self.shape, self.mode, self.optional, self.name = weights, shape, mode, optional, name


_PARTIAL_WIDE_CONFIG = """Root:  # a comment on the root
  name: bound  # a comment on a key
  present:
    only:
      tags: [x, y]  # a flow-style list, a missing sibling key
  shape: [2, 2, 2]
  Nested:
    width: 7
"""


def _binder_io(monkeypatch) -> dict[str, int]:
    from konfai.utils import config as config_module

    counts = {"loads": 0, "dumps": 0}
    load, dump = config_module._load_tree, config_module._write_tree

    def counted_load(filename):
        counts["loads"] += 1
        return load(filename)

    def counted_dump(*args, **kwargs):
        counts["dumps"] += 1
        return dump(*args, **kwargs)

    monkeypatch.setattr(config_module, "_load_tree", counted_load)
    monkeypatch.setattr(config_module, "_write_tree", counted_dump)
    return counts


def test_a_strict_block_reads_once_writes_once_and_the_bytes_a_write_per_context_produced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The block resolves every context against one in-memory tree and writes the file at its end.
    The per-context path (a context outside any block loads and writes the file itself) is the
    oracle: the resolved file must be byte-identical, key order and comments included."""
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    resolved: dict[str, bytes] = {}
    for spelling in ("per_context", "strict_block"):
        path = tmp_path / f"{spelling}.yml"
        path.write_text(_PARTIAL_WIDE_CONFIG, encoding="utf-8")
        monkeypatch.setenv("KONFAI_config_file", str(path))
        counts = _binder_io(monkeypatch)
        if spelling == "strict_block":
            with strict_config("Root"):
                root = apply_config("Root")(_WideRoot)()
            assert (counts["loads"], counts["dumps"]) == (1, 1)
        else:
            root = apply_config("Root")(_WideRoot)()
            assert counts["loads"] > 1 and counts["dumps"] > 1
        assert (root.name, root.nested.width, root.present["only"].tags, root.shape) == (
            "bound",
            7,
            ["x", "y"],
            [2, 2, 2],
        )
        assert list(root.entries) == ["first", "second"] and root.optional is None
        resolved[spelling] = path.read_bytes()
    assert resolved["strict_block"] == resolved["per_context"]
    # Comments and the flow style of what the file held are kept; what the contexts appended lands
    # where the file-backed write-back put it: a context's own keys at its exit, after the keys the
    # contexts opened inside it appended (``depth`` from the flat child, ``entries`` from the dict's
    # entries, before ``kept``, which the root set first).
    # The dump goes through text mode, so the line ending is the platform's; the layout is not.
    assert resolved["strict_block"].decode("utf-8").replace("\r\n", "\n") == (
        "Root:  # a comment on the root\n"
        "  name: bound  # a comment on a key\n"
        "  present:\n"
        "    only:\n"
        "      tags: [x, y]  # a flow-style list, a missing sibling key\n"
        "      value: 1\n"
        "  shape: [2, 2, 2]\n"
        "  Nested:\n"
        "    width: 7\n"
        "  depth: 1\n"
        "  entries:\n"
        "    first:\n"
        "      value: 1\n"
        "      tags:\n"
        "      - a\n"
        "      - b\n"
        "    second:\n"
        "      value: 1\n"
        "      tags:\n"
        "      - a\n"
        "      - b\n"
        "  kept: 0\n"
        "  weights:\n"
        "    mae: 1.0\n"
        "    ssim: 0.5\n"
        "  mode: train\n"
        "  Optional: None\n"
    )


def test_a_strict_block_that_refuses_leaves_the_file_untouched(write_config) -> None:
    """A refused config is the user's to fix: the resolved tree is dropped with the refusal, so the
    file still reads exactly as they wrote it (the typo'd key included)."""
    config_path = write_config("Root:\n  kep: 2\n")
    before = config_path.read_text(encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown key"), strict_config("Root"):
        apply_config("Root")(_StrictRoot)()
    assert config_path.read_text(encoding="utf-8") == before


def _failing_build(kept: int = 0, leaf: _Leaf = _Leaf(), nested: _Nested = _Nested()) -> None:
    raise ValueError("the build failed after binding")


@pytest.mark.parametrize("refuse", [True, False])
def test_a_strict_block_that_fails_leaves_the_file_as_it_was(write_config, refuse: bool) -> None:
    """A build that fails leaves the file byte-identical: TRAIN, PREDICTION and EVALUATION wrote what
    resolved before the error back into it (+4 lines on each failing CLI probe of the audit)."""
    config_path = write_config("Root:\n  kept: 1\n")
    before = config_path.read_bytes()
    with pytest.raises(ValueError, match="failed after binding"), strict_config("Root", refuse=refuse):
        apply_config("Root")(_failing_build)()
    assert config_path.read_bytes() == before


def test_under_initializing_a_strict_block_that_fails_writes_what_resolved(write_config) -> None:
    """--init keeps what resolved before the error, for the author to complete."""
    config_path = write_config("Root:\n  kept: 1\n")
    with (
        pytest.raises(ValueError, match="failed after binding"),
        initializing(),
        strict_config("Root", refuse=False),
    ):
        apply_config("Root")(_failing_build)()
    written = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert written["Root"] == {"kept": 1, "depth": 1, "Nested": {"width": 2}}


def test_a_warning_strict_block_still_writes_the_resolved_file(write_config) -> None:
    """refuse=False (TRAIN/PREDICTION/EVALUATION): the run proceeds, so the resolved file is kept."""
    config_path = write_config("Root:\n  written_by_1_7: 2\n")
    with pytest.warns(UserWarning, match="Unknown key"), strict_config("Root", refuse=False):
        apply_config("Root")(_StrictRoot)()
    written = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert written["Root"] == {"written_by_1_7": 2, "depth": 1, "kept": 0, "Nested": {"width": 2}}


def test_a_strict_block_does_not_create_a_file_a_context_refused(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "missing.yml"
    monkeypatch.setenv("KONFAI_config_file", str(config_path))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    with pytest.raises(ConfigError, match="does not exist"), strict_config("Root"):
        apply_config("Root")(_StrictRoot)()
    assert not config_path.exists()


def test_a_strict_block_writes_the_file_a_context_materialized(tmp_path: Path, monkeypatch) -> None:
    """An existing empty file (what `--init` creates) resolves to the full default block on disk."""
    config_path = tmp_path / "generated.yml"
    config_path.touch()
    monkeypatch.setenv("KONFAI_config_file", str(config_path))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setattr("builtins.input", _fail_input)
    with strict_config("Root", refuse=False):
        root = apply_config("Root")(_StrictRoot)()
    assert root.kept == 0
    written = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert written["Root"] == {"depth": 1, "kept": 0, "Nested": {"width": 2}}


def test_a_block_opened_inside_another_one_on_the_same_file_keeps_both_blocks_writes(write_config) -> None:
    """One file, two blocks: what the inner one bound is on disk beside what the outer one bound.

    Each block loading its own tree would have the outer's flush, of a tree read before the inner
    block existed, land last and take the inner's roots back to what the file held."""
    config_path = write_config("Root:\n  kept: 1\nOther:\n  kept: 2\n")
    with strict_config("Root"):
        outer = apply_config("Root")(_StrictRoot)()
        with strict_config("Other"):
            inner = apply_config("Other")(_StrictRoot)()
    assert (outer.kept, inner.kept) == (1, 2)
    written = ruamel.yaml.YAML().load(config_path.read_text(encoding="utf-8"))
    assert written["Root"] == {"kept": 1, "depth": 1, "Nested": {"width": 2}}
    assert written["Other"] == {"kept": 2, "depth": 1, "Nested": {"width": 2}}


_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_WORKFLOWS = {
    "Trainer": ("konfai.trainer", "Trainer", "TRAIN", {"KONFAI_CHECKPOINTS_DIRECTORY", "KONFAI_STATISTICS_DIRECTORY"}),
    "Predictor": ("konfai.predictor", "Predictor", "PREDICTION", {"KONFAI_PREDICTIONS_DIRECTORY"}),
    "Evaluator": ("konfai.evaluator", "Evaluator", "EVALUATION", {"KONFAI_EVALUATIONS_DIRECTORY"}),
    "Transformer": ("konfai.transformer", "Transformer", "TRANSFORM", {"KONFAI_TRANSFORMS_DIRECTORY"}),
}


#: The directories a run of an example writes beside it (git-ignored): the config snapshots they
#: hold name files that exist only in that run.
_RUN_OUTPUTS = frozenset({"Dataset", "Checkpoints", "Statistics", "Predictions", "Evaluations", "Transforms", "Output"})


def _shipped_workflow_configs(examples: Path = _EXAMPLES) -> list[str]:
    """Every shipped config whose first key names a workflow, at any depth (Segmentation/TwoClasses),
    outside the run outputs a run of an example leaves beside it.

    This feeds a parametrize, so it runs at collection: an example that is empty (no mapping at
    all) or opens on a sequence is not one of these files, and must not take the module's
    collection down with it."""
    relatives = []
    for path in examples.glob("**/*.yml"):
        relative = path.relative_to(examples)
        if _RUN_OUTPUTS.intersection(relative.parts[:-1]):
            continue
        tree = ruamel.yaml.YAML().load(path.read_text(encoding="utf-8"))
        if isinstance(tree, Mapping) and next(iter(tree), None) in _WORKFLOWS:
            relatives.append(relative.as_posix())
    return sorted(relatives)


def test_the_shipped_configs_leave_out_what_a_run_of_an_example_wrote(tmp_path: Path) -> None:
    """A checkout where an example was run holds the config snapshots of that run; they are not
    shipped configs, and binding one fails on files only that run had."""
    shipped = ["Seg/Config.yml", "Seg/TwoClasses/Prediction.yml"]
    written = [
        "Seg/Statistics/RUN/Config_0_0.yml",
        "Seg/Predictions/RUN/Prediction.yml",
        "Seg/TwoClasses/Evaluations/RUN/Evaluation.yml",
        "App/Output/App/Prediction.yml",
    ]
    for relative in shipped + written:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text("Predictor:\n  a: 1\n", encoding="utf-8")
    assert _shipped_workflow_configs(tmp_path) == shipped


def _bind_shipped_config(
    relative: str, workdir: Path, strict: bool, monkeypatch: pytest.MonkeyPatch, classpath: str | None = None
) -> bytes:
    """Bind a shipped example config on a copy under WORKDIR, over a synthetic cohort holding every
    group the config names, the way its workflow builder does (STRICT, a key nothing reads refused)
    or one context at a time.
    CLASSPATH, when given, replaces the config's model classpath (the alternative a comment offers)."""
    import importlib

    import numpy as np
    from konfai.utils.dataset import Attribute, Dataset
    from konfai.utils.runtime import configure_workflow_environment
    from konfai.utils.utils import split_path_spec

    example = _EXAMPLES / Path(relative).parent
    workdir.mkdir(parents=True)
    for entry in example.iterdir():
        if entry.suffix in (".yml", ".py"):
            (workdir / entry.name).write_bytes(entry.read_bytes())
    config_path = workdir / Path(relative).name
    yaml = ruamel.yaml.YAML()
    tree = yaml.load(config_path.read_text(encoding="utf-8"))
    root = next(iter(tree))
    if classpath is not None:
        tree[root]["Model"]["classpath"] = classpath
        yaml.dump(tree, config_path)
    attribute = Attribute()
    attribute["Origin"], attribute["Spacing"], attribute["Direction"] = np.zeros(3), np.ones(3), np.eye(3).flatten()
    monkeypatch.chdir(workdir)
    for spec in tree[root]["Dataset"]["dataset_filenames"]:
        filename, _flag, file_format = split_path_spec(spec, default_format="mha", allowed_flags={"a", "i"})
        store = Dataset(filename, file_format)
        for group in tree[root]["Dataset"]["groups_src"]:
            for index in range(4):
                store.write(group, f"CASE_{index:03d}", np.zeros((1, 2, 32, 32), np.float32), attribute)
    module_name, class_name, state, path_env = _WORKFLOWS[root]
    configure_workflow_environment(
        config_path=config_path, root=root, state=state, path_env={key: workdir / key for key in path_env}
    )
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.syspath_prepend(str(workdir))
    for local in ("Model", "UnNormalize"):  # the examples' own modules, one per example
        monkeypatch.delitem(sys.modules, local, raising=False)
    workflow = getattr(importlib.import_module(module_name), class_name)
    if strict:
        with strict_config(root):
            apply_config()(workflow)()
    else:
        apply_config()(workflow)()
    return config_path.read_bytes()


@pytest.mark.slow
@pytest.mark.parametrize("relative", _shipped_workflow_configs())
def test_a_shipped_config_resolves_to_the_same_bytes_under_the_block_as_per_context(
    relative: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every shipped workflow config, built as its workflow builds it (one strict block) and one
    context at a time: every key of it is read, and the resolved file is byte-identical. Some gain
    keys the write-back appends (Config_GAN.yml, Transform.yml), which is where the order of the
    appends shows."""
    pytest.importorskip("SimpleITK")
    if Path(relative).parent.name == "Synthesis":
        # Its Model.py imports segmentation_models_pytorch, an extra the example declares and the
        # suite does not: binding the config imports the model.
        pytest.importorskip("segmentation_models_pytorch")
    per_context = _bind_shipped_config(relative, tmp_path / "per_context", False, monkeypatch)
    strict_block = _bind_shipped_config(relative, tmp_path / "strict_block", True, monkeypatch)
    assert strict_block == per_context


class _Coerced:
    def __init__(
        self,
        flag: bool | int = 0,
        ratio: float | str = "auto",
        flags: list[bool] = [],
        count: int | None = None,
        on: bool = False,
    ) -> None:
        self.flag, self.ratio, self.flags, self.count, self.on = flag, ratio, flags, count, on


@pytest.mark.parametrize(
    ("yaml", "expected"),
    [
        ("flag: 'false'", {"flag": False}),  # parsed as text: bool("false") would be True
        ("flag: 'true'", {"flag": True}),
        ("flag: 3", {"flag": 3}),
        ("flag: '3'", {"flag": 3}),
        ("ratio: '1.5'", {"ratio": "1.5"}),  # a quoted number IS a str member's value: kept as given
        ("ratio: 1.5", {"ratio": 1.5}),
        ("ratio: auto", {"ratio": "auto"}),
        ("flags: ['yes', 0, true]", {"flags": [True, False, True]}),
        ("count: '7'", {"count": 7}),
        ("count: None", {"count": None}),
        ("on: 'off'", {"on": False}),
    ],
)
def test_scalar_coercion_reads_the_same_on_every_binding_path(write_config, yaml: str, expected: dict) -> None:
    """A quoted boolean, an integral string, a list element and a union member go through one
    coercion: the plain path parsed ``"false"`` as False while the union path took ``bool("false")``."""
    write_config(f"Root:\n  {yaml}\n")
    bound = apply_config("Root")(_Coerced)()
    for key, value in expected.items():
        got = getattr(bound, key)
        assert got == value and isinstance(got, type(value)) and isinstance(got, bool) is isinstance(value, bool)


class _Engines:
    def __init__(self, engines: dict[str, _Engine] = {}) -> None:
        self.engines = engines


def test_a_chain_spelled_as_a_list_binds_under_occurrence_keys(write_config) -> None:
    """A mapping keys a chain by class name, so one class could appear at most twice (bare and
    module-qualified). The list spelling has no such limit: each item binds under its name, a
    repeated one under Name#2, Name#3, in the list's order, and the resolved tree holds that mapping."""
    path = write_config("Root:\n  engines:\n    - _Engine: {rate: 1.0}\n    - _Engine: {rate: 2.0}\n    - _Engine\n")
    bound = apply_config("Root")(_Engines)()
    assert list(bound.engines) == ["_Engine", "_Engine#2", "_Engine#3"]
    assert [engine.rate for engine in bound.engines.values()] == [1.0, 2.0, 0.5]
    resolved = path.read_text(encoding="utf-8")
    assert "_Engine#3:" in resolved and "- _Engine" not in resolved


def test_a_chain_entry_written_with_nothing_under_it_binds_every_default(write_config) -> None:
    """``Canonical:`` is how a stage without arguments reads in YAML, and the list form already bound it
    so. In the mapping form it bound None, and the chain fell on an AttributeError naming no key."""
    path = write_config("Root:\n  engines:\n    first:\n    second: {rate: 2.0}\n")
    bound = apply_config("Root")(_Engines)()
    assert [engine.rate for engine in bound.engines.values()] == [0.5, 2.0]
    assert _load_tree(path)["Root"]["engines"]["first"] == {"rate": 0.5}


@pytest.mark.parametrize(
    "items",
    [
        ["_Engine: {rate: 1.0}", "_Engine#2: {rate: 2.0}", "_Engine: {rate: 3.0}"],
        ["_Engine: {rate: 1.0}", "_Engine: {rate: 2.0}", "_Engine#2: {rate: 3.0}"],
    ],
)
def test_a_list_item_whose_occurrence_key_is_already_taken_is_refused(write_config, items: list[str]) -> None:
    """An explicit ``Name#2`` item and the second bare ``Name`` bind under the same key: one of the
    two stages was dropped without a word."""
    write_config("Root:\n  engines:\n" + "".join(f"    - {item}\n" for item in items))
    with pytest.raises(ConfigError, match=r"Entries 1 and 2 of 'Root\.engines' both bind under '_Engine#2'"):
        apply_config("Root")(_Engines)()


@pytest.mark.parametrize("value", ["[]", "[SGD]"])
def test_a_list_at_the_key_of_one_object_is_refused(write_config, value: str) -> None:
    """The list form spells a chain. At the key of one object it was read as a chain: ``[]`` bound
    every default without a word, and ``[SGD]`` bound the defaults too, SGD taken for a key."""
    path = write_config(f"Root:\n  Nested: {value}\n")
    with pytest.raises(ConfigError, match=r"'Root\.Nested' holds a list where a block is expected") as raised:
        apply_config("Root")(_StrictRoot)()
    assert "'Nested: {}'" in str(raised.value)
    # The file keeps the list as written, not a chain mapping filled with defaults.
    assert _load_tree(path)["Root"]["Nested"] == ruamel.yaml.YAML().load(value)


def test_a_list_item_that_is_not_one_stage_is_refused(write_config) -> None:
    write_config("Root:\n  engines:\n    - _Engine: {rate: 1.0}\n      Other: {}\n")
    with pytest.raises(ConfigError, match=r"Entry [01] of 'Root\.engines'"):
        apply_config("Root")(_Engines)()


def test_an_occurrence_suffix_is_dropped_when_the_class_is_resolved() -> None:
    from konfai.utils.utils import get_module

    module, name = get_module("Clip#3", "konfai.data.transform")
    assert name == "Clip" and hasattr(module, "Clip")
    module, name = get_module("konfai.data.transform:Clip#12", "konfai.data.augmentation")
    assert name == "Clip" and module.__name__ == "konfai.data.transform"


@pytest.mark.parametrize(
    ("classpath", "refusal"),
    [
        (
            "segmentation.UNett.UNet",
            "names module 'konfai.models.python.segmentation.UNett', which does not exist (closest: 'UNet')",
        ),
        ("no_such_package_xyz.losses:Dice", "and there is no package 'no_such_package_xyz'"),
    ],
)
def test_a_classpath_whose_module_does_not_exist_is_refused_by_name(classpath: str, refusal: str) -> None:
    from konfai.utils.utils import get_module

    with pytest.raises(ConfigError) as refused:
        get_module(classpath, "konfai.models.python")
    assert refusal in str(refused.value)
    assert f"Classpath '{classpath}'" in str(refused.value)


def test_a_dependency_the_classpaths_module_lacks_keeps_its_own_error(tmp_path: Path, monkeypatch) -> None:
    """The module a classpath names exists and imports one that does not: the error names that
    dependency, not the classpath."""
    from konfai.utils.utils import get_module

    (tmp_path / "needs_a_dependency.py").write_text("import no_such_dependency_xyz\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError) as missing:
        get_module("needs_a_dependency:Net", "konfai.models.python")
    assert missing.value.name == "no_such_dependency_xyz"


def test_a_classpath_whose_class_does_not_exist_is_refused_with_the_closest_names(monkeypatch) -> None:
    from konfai.network.network import ModelLoader

    monkeypatch.setenv("KONFAI_ROOT", "Trainer")
    with pytest.raises(
        ConfigError, match=r"Module 'konfai\.models\.python\.segmentation\.UNet' has no 'UNett'"
    ) as refused:
        ModelLoader(classpath="segmentation.UNet.UNett").get_model()
    assert "(closest: 'UNet'" in str(refused.value)


def test_a_model_s_graphs_bind_as_module_paths(write_config) -> None:
    # The sub-networks KonfAI Edge runs apart, named as outputs_criterions names a module.
    from konfai.network.network import ModelLoader

    write_config(
        "Predictor:\n  Model:\n    classpath: model:Net\n    graphs:\n"
        "      - Segmentation:image_encoder\n      - Segmentation:mask_decoder\n"
    )
    loader = apply_config("Predictor")(ModelLoader)()
    assert loader.graphs == ["Segmentation:image_encoder", "Segmentation:mask_decoder"]
    write_config("Predictor:\n  Model:\n    classpath: model:Net\n")
    assert apply_config("Predictor")(ModelLoader)().graphs == []


@pytest.mark.parametrize(
    ("annotation", "literal", "expected"),
    [
        (dict[str, bool], "{enabled: 'false', other: yes}", {"enabled": False, "other": True}),
        (list[bool] | str, "['false', 'on']", [False, True]),
        (str | list[bool], "['false', 'on']", [False, True]),
        (dict[str, bool] | str, "{enabled: 'false'}", {"enabled": False}),
        (dict[str, list[bool]], "{flags: ['off', 'yes']}", {"flags": [False, True]}),
        (dict[str, float | int], "{ratio: 0.25, count: 3}", {"ratio": 0.25, "count": 3}),
        (list[int] | list[str], "['001', '2']", ["001", "2"]),
        (list[int] | list[float], "[0.25, 1.5]", [0.25, 1.5]),
        (list[bool | None], "['false', None, null]", [False, None, None]),
        (dict[str, bool | None], "{enabled: 'false', other: None}", {"enabled": False, "other": None}),
        (list[bool] | str, "auto", "auto"),
    ],
)
def test_container_values_follow_scalar_coercion_and_preserve_union_types(
    write_config, annotation: object, literal: str, expected: object
) -> None:
    def receive(value):
        return value

    receive.__annotations__["value"] = annotation
    path = write_config(f"Root:\n  value: {literal}\n")
    before = _load_tree(path)
    value = apply_config("Root")(receive)()
    assert value == expected
    if isinstance(value, dict) and "count" in value:
        assert type(value["count"]) is int
    # Explicit values stay in the record; re-reading it applies the same conversion.
    assert _load_tree(path) == before
    resolved = path.read_bytes()
    assert apply_config("Root")(receive)() == expected
    assert path.read_bytes() == resolved


@pytest.mark.parametrize(
    ("annotation", "literal", "location"),
    [
        (dict[str, bool], "{enabled: 'maybe'}", "value.enabled"),
        (dict[str, int], "{count: true}", "value.count"),
        (dict[str, str], "{name: [a, b]}", "value.name"),
        (list[bool] | str, "['maybe']", "Element 0"),
        (list[int | float], "'12'", "expects a list"),
        (dict[str, bool], "[false]", "mapping with string keys"),
        (tuple[int, str], "[1]", "expects 2 values"),
    ],
)
def test_invalid_container_values_are_refused_at_the_element(write_config, annotation, literal, location) -> None:
    def receive(value):
        return value

    receive.__annotations__["value"] = annotation
    write_config(f"Root:\n  value: {literal}\n")
    with pytest.raises(ConfigError, match=location):
        apply_config("Root")(receive)()


@pytest.mark.parametrize(
    ("annotation", "literal", "expected"),
    [
        (tuple[int, ...], "[1, 2]", (1, 2)),
        (tuple[int, str], "[1, a]", (1, "a")),
        (list[int], "[1, 2]", [1, 2]),
    ],
)
def test_a_tuple_annotation_binds_a_tuple(write_config, annotation, literal, expected) -> None:
    def receive(value):
        return value

    receive.__annotations__["value"] = annotation
    write_config(f"Root:\n  value: {literal}\n")
    bound = apply_config("Root")(receive)()
    assert bound == expected and type(bound) is type(expected)


def test_a_prediction_dataset_without_batch_size_measures_its_batch(write_config) -> None:
    """A ``Predictor.Dataset`` that leaves ``batch_size`` out binds 0, written back: the batch is measured on
    a GPU and runs one patch at a time on a CPU. A written value keeps its meaning."""
    from konfai.data.data_manager import DataPrediction

    path = write_config("Predictor:\n  Dataset:\n    num_workers: 0\n")
    dataset = apply_config("Predictor")(DataPrediction)()
    assert dataset.measures_batch
    assert ruamel.yaml.YAML().load(path.read_text(encoding="utf-8"))["Predictor"]["Dataset"]["batch_size"] == 0

    write_config("Predictor:\n  Dataset:\n    num_workers: 0\n    batch_size: 1\n")
    dataset = apply_config("Predictor")(DataPrediction)()
    assert (dataset.batch_size, dataset.measures_batch) == (1, False)


def test_an_included_block_binds_and_the_reference_is_written_back(write_config) -> None:
    """``!include FILE#KEY`` binds the block another file holds, and the write-back keeps the reference, not the
    block: the included file stays the one place the block is written, untouched by the run."""
    config_path = write_config("Root:\n  child: !include shared.yml#Blocks.child\n  name: here\n")
    shared = config_path.parent / "shared.yml"
    shared.write_text("Blocks:\n  child:\n    value: 3\n", encoding="utf-8")

    @config("child")
    class Child:
        def __init__(self, value: int = 1, scale: float = 2.0) -> None:
            self.value, self.scale = value, scale

    class Root:
        def __init__(self, child: Child = Child(), name: str = "") -> None:
            self.child, self.name = child, name

    with strict_config("Root"):
        root = apply_config("Root")(Root)()

    assert (root.child.value, root.child.scale, root.name) == (3, 2.0, "here")
    written = config_path.read_text(encoding="utf-8")
    assert "child: !include shared.yml#Blocks.child" in written and "value: 3" not in written
    assert shared.read_text(encoding="utf-8") == "Blocks:\n  child:\n    value: 3\n"


def test_an_include_that_names_nothing_or_closes_a_cycle_is_refused(tmp_path: Path) -> None:
    (tmp_path / "a.yml").write_text("Root: !include b.yml#Root\n", encoding="utf-8")
    (tmp_path / "b.yml").write_text("Root: !include a.yml#Root\n", encoding="utf-8")
    (tmp_path / "c.yml").write_text("Root: !include e.yml#Absent\n", encoding="utf-8")
    (tmp_path / "d.yml").write_text("Root: !include e.yml#Root.value\n", encoding="utf-8")
    (tmp_path / "e.yml").write_text("Root:\n  value: 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="cycle"):
        _load_tree(tmp_path / "a.yml")
    with pytest.raises(ConfigError, match="holds no 'Absent'"):
        _load_tree(tmp_path / "c.yml")
    with pytest.raises(ConfigError, match="not a block"):
        _load_tree(tmp_path / "d.yml")


def test_only_konfais_yaml_reads_an_include(tmp_path: Path) -> None:
    """Another round-trip YAML of the process keeps the tag as written, before and after a KonfAI load."""
    import ruamel.yaml
    from ruamel.yaml.comments import TaggedScalar

    (tmp_path / "e.yml").write_text("Root:\n  value: 3\n", encoding="utf-8")
    (tmp_path / "a.yml").write_text("Root: !include e.yml#Root\n", encoding="utf-8")
    assert _load_tree(tmp_path / "a.yml")["Root"]["value"] == 3
    assert isinstance(ruamel.yaml.YAML().load("Root: !include absent.yml\n")["Root"], TaggedScalar)


def test_an_include_is_read_beside_the_link_that_names_it(tmp_path: Path) -> None:
    """A Hugging Face snapshot links each file to a blob named by its hash: the include sits beside the link."""
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "0a1b").write_text("Root: !include child.yml#Root\n", encoding="utf-8")
    (tmp_path / "snapshot").mkdir()
    (tmp_path / "snapshot" / "config.yml").symlink_to(tmp_path / "blobs" / "0a1b")
    (tmp_path / "snapshot" / "child.yml").write_text("Root:\n  value: 3\n", encoding="utf-8")
    assert _load_tree(tmp_path / "snapshot" / "config.yml")["Root"]["value"] == 3

    # an include named by an included link is read beside that link too
    (tmp_path / "blobs" / "2c3d").write_text("Root:\n  inner: !include leaf.yml\n", encoding="utf-8")
    (tmp_path / "snapshot" / "child.yml").unlink()
    (tmp_path / "snapshot" / "child.yml").symlink_to(tmp_path / "blobs" / "2c3d")
    (tmp_path / "snapshot" / "leaf.yml").write_text("value: 4\n", encoding="utf-8")
    assert _load_tree(tmp_path / "snapshot" / "config.yml")["Root"]["inner"]["value"] == 4


def test_an_include_a_link_s_folder_lacks_is_read_beside_its_target(tmp_path: Path) -> None:
    """A config linked into an experiment's folder names the blocks that sit beside the file itself."""
    for folder in ("shared", "experiment"):
        (tmp_path / folder).mkdir()
    (tmp_path / "shared" / "config.yml").write_text("Root: !include child.yml\n", encoding="utf-8")
    (tmp_path / "shared" / "child.yml").write_text("value: 3\n", encoding="utf-8")
    (tmp_path / "experiment" / "config.yml").symlink_to(tmp_path / "shared" / "config.yml")
    assert _load_tree(tmp_path / "experiment" / "config.yml")["Root"]["value"] == 3


def _fake_hub(monkeypatch: pytest.MonkeyPatch, repository: Path) -> list[tuple[str, str, str | None]]:
    """A ``huggingface_hub`` that serves ``repository``'s files and records what it was asked for."""
    import types

    asked: list[tuple[str, str, str | None]] = []

    class EntryNotFoundError(Exception):
        pass

    def hf_hub_download(repo_id: str, filename: str, revision: str | None = None) -> str:
        asked.append((repo_id, filename, revision))
        if not (repository / filename).is_file():
            raise EntryNotFoundError(filename)
        return str(repository / filename)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = hf_hub_download  # type: ignore[attr-defined]
    utils = types.ModuleType("huggingface_hub.utils")
    utils.EntryNotFoundError, utils.HfHubHTTPError = EntryNotFoundError, OSError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return asked


def test_a_hub_file_includes_its_neighbours_from_the_same_repository(tmp_path: Path, monkeypatch) -> None:
    """A relative include inside a file read from the Hub is fetched from that repository at that revision, and a
    file the Hub does not hold is a ConfigError that names the include."""
    repository = tmp_path / "cache"
    (repository / "App").mkdir(parents=True)
    (repository / "App" / "parent.yml").write_text("Root: !include ../shared/child.yml#Block\n", encoding="utf-8")
    (repository / "shared").mkdir()
    (repository / "shared" / "child.yml").write_text("Block:\n  value: 3\n", encoding="utf-8")
    asked = _fake_hub(monkeypatch, repository)
    work = tmp_path / "work"
    work.mkdir()
    (work / "config.yml").write_text("Top: !include owner/name@v1:App/parent.yml#Root\n", encoding="utf-8")
    assert _load_tree(work / "config.yml")["Top"]["value"] == 3
    assert asked == [("owner/name", "App/parent.yml", "v1"), ("owner/name", "shared/child.yml", "v1")]
    (work / "absent.yml").write_text("Top: !include owner/name@v1:App/none.yml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="the Hub does not give"):
        _load_tree(work / "absent.yml")
    (repository / "App" / "parent.yml").write_text("Root: !include ../../outside.yml\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="leaves the repository"):
        _load_tree(work / "config.yml")


def test_the_includes_being_read_belong_to_one_load(tmp_path: Path) -> None:
    """Another load reading a file is not a cycle: a thread that includes it reads it."""
    from konfai.utils.config import _including

    (tmp_path / "shared.yml").write_text("Block:\n  value: 3\n", encoding="utf-8")
    (tmp_path / "config.yml").write_text("Top: !include shared.yml#Block\n", encoding="utf-8")
    token = _including.set((((tmp_path / "shared.yml").resolve(), None),))  # this load is reading shared.yml
    try:
        with pytest.raises(ConfigError, match="cycle"):
            _load_tree(tmp_path / "config.yml")
        read: list[int] = []
        thread = threading.Thread(target=lambda: read.append(_load_tree(tmp_path / "config.yml")["Top"]["value"]))
        thread.start()
        thread.join()
        assert read == [3]
    finally:
        _including.reset(token)


def test_the_api_writes_an_included_block_in_place_and_anchors_its_model_yaml(tmp_path: Path) -> None:
    """The API's copy of a config stands alone in its scratch directory: an included block is written in place, a
    relative model YAML inside it anchored to the config file's directory as one written in the file would be (kept
    as a reference, the block would be read again from the copy, its model looked for in the scratch directory)."""
    from konfai.api import _config_copy

    folder = tmp_path / "experiment"
    folder.mkdir()
    (folder / "UNet.yml").write_text("name: UNet\n", encoding="utf-8")
    (folder / "shared.yml").write_text("Model:\n  classpath: UNet.yml\nDataset:\n  batch_size: 2\n", encoding="utf-8")
    (folder / "Prediction.yml").write_text(
        "Predictor:\n  Model: !include shared.yml#Model\n  Dataset: !include shared.yml#Dataset\n", encoding="utf-8"
    )
    copy = Path(_config_copy(folder / "Prediction.yml"))
    assert copy.parent != folder and "!include" not in copy.read_text(encoding="utf-8")
    tree = _load_tree(copy)["Predictor"]
    assert (tree["Model"]["classpath"], tree["Dataset"]["batch_size"]) == (str(folder.resolve() / "UNet.yml"), 2)


def test_a_run_s_record_anchors_a_relative_model_yaml(tmp_path: Path) -> None:
    """The record lies under the run's output, where a model YAML named beside the config is no file: it is anchored
    to the config's folder, and an unchanged config still matches the record it left."""
    from konfai.utils.config import _record_tree, snapshot

    folder, archive = tmp_path / "experiment", tmp_path / "Predictions" / "RUN"
    folder.mkdir()
    archive.mkdir(parents=True)
    (folder / "UNet.yml").write_text("name: UNet\n", encoding="utf-8")
    config_path = folder / "Prediction.yml"
    config_path.write_text("Predictor:\n  Model:\n    classpath: UNet.yml\n", encoding="utf-8")

    snapshot(config_path, archive / "Prediction.yml")

    record = _load_tree(archive / "Prediction.yml")
    assert record["Predictor"]["Model"]["classpath"] == str(folder.resolve() / "UNet.yml")
    assert _record_tree(archive / "Prediction.yml", config_path)[0] == _record_tree(config_path, config_path)[0]


def test_a_run_started_from_its_own_record_keeps_the_record(tmp_path: Path) -> None:
    from konfai.utils.config import snapshot

    record = tmp_path / "Config.yml"
    record.write_text("Trainer:\n  epochs: 1\n", encoding="utf-8")
    snapshot(record, record)
    assert record.read_text(encoding="utf-8") == "Trainer:\n  epochs: 1\n"
