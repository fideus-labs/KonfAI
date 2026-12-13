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

"""A local root answers as a remote one does: what cannot be reached raises, never reads as absent."""

import os
from pathlib import Path

import pytest
from konfai.utils import uri
from konfai.utils.errors import DatasetManagerError


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX directory permissions, not as root")
def test_a_local_root_behind_a_denied_directory_raises_as_a_remote_one_does(tmp_path: Path) -> None:
    """A parent that denies traversal is no absent root: it reads as no case otherwise."""
    root = tmp_path / "parent" / "Dataset"
    root.mkdir(parents=True)
    root.parent.chmod(0)
    try:
        with pytest.raises(DatasetManagerError, match="could not be probed"):
            uri.list_names(root)
    finally:
        root.parent.chmod(0o755)


def test_join_keeps_the_filesystem_s_root_and_roots_nothing_else() -> None:
    assert (uri.join("/"), uri.join("/", "case"), uri.join("", "case")) == ("/", "/case", "case")
