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

from email import message_from_string
from pathlib import Path

from setuptools import setup

_ROOT = Path(__file__).resolve().parents[1]


def _release_version() -> str:
    pkg_info = Path(__file__).with_name("PKG-INFO")
    if pkg_info.exists():
        return message_from_string(pkg_info.read_text())["Version"]
    from setuptools_scm import get_version

    return get_version(root=str(_ROOT), tag_regex=r"^v(?P<version>.*)$", local_scheme="no-local-version")


def _sibling(name: str, version: str) -> str:
    """The family ships in lockstep: at a release tag the sibling is pinned to the exact version.
    From a working tree (a ``.dev`` version) the pin is the closest release or newer, so
    ``pip install -e`` resolves against the core installed beside it; the publish workflow
    builds at the tag, where the pin is exact."""
    if ".dev" not in version:
        return f"{name}=={version}"
    try:
        from setuptools_scm import get_version

        floor = get_version(
            root=str(_ROOT),
            tag_regex=r"^v(?P<version>.*)$",
            version_scheme=lambda scm_version: str(scm_version.tag),
            local_scheme="no-local-version",
        )
    except Exception:  # no git history to read a tag from: the dev version's own floor
        floor = version
    return f"{name}>={floor}"


# konfai-mcp is pinned to the exact release version at a tag -- Studio drives it over stdio and imports its
# internals (konfai_mcp.live_parse), so the two ship in lockstep, like the apps/* bundles pin konfai.
_version = _release_version()

setup(
    install_requires=[
        "fastapi>=0.132",  # the first to refuse a JSON body of no stated type, which any web page can send
        "uvicorn[standard]>=0.29",  # [standard] pulls websockets -- the integrated terminal socket
        "fastmcp>=2.4",
        _sibling("konfai-mcp", _version),
        # default brain: the Claude Code subscription. 0.2.140 is the first release that runs beside MCP SDK v2,
        # which konfai-mcp installs; pip leaves an older one in place on upgrade, and its tools then fail.
        "claude-agent-sdk>=0.2.140",
        "pywinpty>=2.0; sys_platform == 'win32'",  # Windows ConPTY for the terminal (POSIX uses pty)
    ]
)
