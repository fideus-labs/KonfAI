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

"""The ``apps/*`` packages are released with konfai-apps and import names of it, private ones included."""

import ast
import importlib
from importlib.util import find_spec
from pathlib import Path

import pytest

_APPS = Path(__file__).resolve().parents[2] / "apps"


@pytest.mark.parametrize("app", sorted(path.name for path in _APPS.iterdir() if path.is_dir()))
def test_every_konfai_apps_name_an_app_imports_exists(app: str) -> None:
    """Wherever the import is written: one inside a function only fails when that function runs."""
    imported = {
        (node.module, alias.name)
        for path in (_APPS / app).rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "konfai_apps"
        for alias in node.names
    }
    assert imported
    missing = [
        f"{module}.{name}"
        for module, name in imported
        if not hasattr(importlib.import_module(module), name) and find_spec(f"{module}.{name}") is None
    ]
    assert not missing
