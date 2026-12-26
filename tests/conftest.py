# Copyright (c) 2026 Valentin Boussot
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

"""Shared fixtures for the KonfAI test suite."""

import codecs
import contextlib
import locale
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

# As konfai.export does, for the tests that import ONNX Runtime first: it sends usage data to Microsoft otherwise.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


@pytest.fixture(autouse=True)
def _restored_environment() -> Iterator[None]:
    """A workflow built in a test exports its state, its root and its folders: the next test must not read them."""
    with mock.patch.dict(os.environ):
        yield


@pytest.fixture(autouse=True)
def _konfai_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Harmless per-test defaults for the mandatory KONFAI environment variables.

    ``Config()`` requires ``KONFAI_config_file`` and ``KONFAI_CONFIG_MODE`` (AGENTS.md §7).
    Tests that exercise the config engine override these with ``monkeypatch.setenv``.
    The sentinel path is per-test so parallel workers never share a config file.
    """
    monkeypatch.setenv("KONFAI_config_file", str(tmp_path / "konfai-none.yml"))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    # The uncompressed twins of compressed test volumes stay in the test's own directory.
    monkeypatch.setenv("KONFAI_DECOMPRESSED_DIRECTORY", str(tmp_path / "decompressed"))
    monkeypatch.delenv("KONFAI_DECOMPRESSED_RUN", raising=False)


@pytest.fixture
def write_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Write a YAML config to ``tmp_path`` and point the KONFAI env vars at it."""

    def write(content: str, *, mode: str = "Done", name: str = "config.yml") -> Path:
        config_path = tmp_path / name
        config_path.write_text(content, encoding="utf-8")
        monkeypatch.setenv("KONFAI_config_file", str(config_path))
        monkeypatch.setenv("KONFAI_CONFIG_MODE", mode)
        return config_path

    return write


@pytest.fixture
def image_attributes():
    """Factory for an ``Attribute`` carrying Origin/Spacing/Direction geometry."""
    from konfai.utils.dataset import Attribute

    def make(origin: list[float], spacing: list[float]) -> Attribute:
        attributes = Attribute()
        attributes["Origin"] = np.asarray(origin, dtype=np.float64)
        attributes["Spacing"] = np.asarray(spacing, dtype=np.float64)
        attributes["Direction"] = np.eye(len(origin), dtype=np.float64).reshape(-1)
        return attributes

    return make


def _ctype_locale(*names: str):
    """Set the locale's character type to the first of ``names`` installed, for one test: a file opened
    without an encoding takes that locale's encoding, as it takes the ANSI code page on Windows."""
    if sys.flags.utf8_mode:
        pytest.skip("UTF-8 mode ignores the locale's encoding")
    previous = locale.setlocale(locale.LC_CTYPE)
    try:
        for name in names:
            with contextlib.suppress(locale.Error):
                locale.setlocale(locale.LC_CTYPE, name)
                break
        else:
            pytest.skip(f"none of the locales {names} is installed")
        if codecs.lookup(locale.getencoding()).name == "utf-8":
            pytest.skip(f"the locale {name} is UTF-8 on this platform")
        yield
    finally:
        locale.setlocale(locale.LC_CTYPE, previous)


@pytest.fixture
def ascii_locale():
    """The locale's encoding set to ASCII: any character outside it fails there as it fails outside a
    Windows code page."""
    yield from _ctype_locale("C")


@pytest.fixture
def latin1_locale():
    """The locale's encoding set to Latin-1, a code page that, like cp1252, decodes any byte."""
    yield from _ctype_locale("en_US.ISO-8859-1", "en_US.ISO8859-1")
