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

"""What the notebooks share (examples/konfai_demo.py)."""

import runpy
import sys
import types
from pathlib import Path

DEMO = Path(__file__).resolve().parents[2] / "examples" / "konfai_demo.py"


def test_the_cases_are_downloaded_once_into_the_dataset_folder(tmp_path, monkeypatch) -> None:
    calls = []

    def download(repository, *, allow_patterns, local_dir, **_) -> None:
        calls.append((repository, allow_patterns))
        for case in ("B", "A"):
            (local_dir / "Synthesis" / case).mkdir(parents=True)
            (local_dir / "Synthesis" / case / "MR.mha").touch()

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=download))
    fetch_cases = runpy.run_path(str(DEMO))["fetch_cases"]
    assert fetch_cases(tmp_path, "Synthesis") == fetch_cases(tmp_path, "Synthesis") == ["A", "B"]
    assert calls == [("VBoussot/konfai-demo", "Synthesis/**")]
