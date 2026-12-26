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


"""The command-line options every app CLI shares; argparse only, so that ``--help`` imports nothing heavy."""

import argparse
import os
from collections.abc import Callable
from pathlib import Path


def absolute_path(path: str | Path) -> Path:
    """``path`` absolute: the file its links lead to, or the link where that file does not bear its extension (the
    Hugging Face cache names a file after its content), which alone says the format."""
    path = Path(path)
    real = path.resolve()
    return real if real.suffix == path.suffix else path.absolute()


def local_path(value: str) -> Path:
    """An argparse type: a local path, made absolute. A URI is refused: what this option names is written, or staged
    from the local filesystem (only an OME-Zarr INPUT is read in place through a URI)."""
    if "://" in value:
        raise argparse.ArgumentTypeError(f"{value!r} is a URI, and this option takes a local path.")
    return absolute_path(value)


def at_least(minimum: int) -> Callable[[str], int]:
    """An argparse type: an integer no smaller than ``minimum``, refused at parse time rather than in a child."""

    def parse(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            number = minimum - 1
        if number < minimum:
            raise argparse.ArgumentTypeError(f"expected an integer >= {minimum}, got {value!r}")
        return number

    return parse


def installed_version(package: str, absent: str) -> str:
    """The version of ``package`` this environment holds, ``absent`` when it holds none (a checkout run in place)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return absent


def add_tmp_dir(parser: argparse.ArgumentParser, help: str = "Temporary directory (optional).") -> None:
    """Add ``--tmp-dir``."""
    parser.add_argument("--tmp-dir", dest="tmp_dir", type=local_path, default=None, help=help)


def add_device(parser: argparse.ArgumentParser, download: bool = True, quiet: bool = True) -> None:
    """Add the device (``--gpu`` / ``--cpu``), with ``quiet`` ``--quiet`` and, with ``download``, the app-download
    options."""
    device = parser.add_mutually_exclusive_group()
    device.add_argument(
        "--gpu",
        type=at_least(0),
        nargs="+",
        default=[],
        help="GPU id(s), e.g. '0'; the run's CUDA_VISIBLE_DEVICES becomes them, replacing any mask already set. "
        "CPU if omitted.",
    )
    device.add_argument("--cpu", type=at_least(1), default=None, help="Run on CPU using N worker processes.")
    if quiet:
        parser.add_argument("-q", "--quiet", action="store_true", help="Suppress console output.")
    if download:
        parser.add_argument("--download", action="store_true", help="Download the full app(s) upfront.")
        parser.add_argument(
            "--force-update",
            dest="force_update",
            action="store_true",
            help="Refresh required app files before running.",
        )


def add_remote_arguments(parser: argparse.ArgumentParser, host: str = "Server host") -> None:
    """The options that send a command to a konfai-apps server (``cli.remote_server`` reads them back)."""
    parser.add_argument("--host", type=str, default=None, help=host)
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument(
        "--token",
        type=str,
        default=os.environ.get("KONFAI_API_TOKEN"),
        help="Bearer token (or use KONFAI_API_TOKEN env var)",
    )
    parser.add_argument("--https", action="store_true", help="Reach the server over HTTPS.")
    parser.add_argument(
        "--ca-cert",
        dest="ca_cert",
        type=str,
        default=None,
        help="The certificate (PEM) the server's is checked against, for a server whose certificate no system "
        "authority signed; implies --https. With --https alone, KONFAI_API_CA_CERT is that certificate.",
    )


def add_run_options(parser: argparse.ArgumentParser, output_format: bool = True) -> None:
    """Add the run's own choices every app shares, each sugar over the ``--set`` it writes (``run_overrides``):
    ``--output-format [OUTPUT=]FORMAT`` (repeatable, one output each) and ``--seed N``."""
    if output_format:
        parser.add_argument(
            "--output-format",
            dest="output_format",
            action="append",
            default=None,
            metavar="[OUTPUT=]FORMAT",
            help="Write every output in FORMAT (mha, nii.gz, omezarr, ...), or OUTPUT=FORMAT for one output "
            "(repeatable). Default: the app's own.",
        )
    parser.add_argument("--seed", type=int, default=None, help="The run's random seed. Default: the app's own.")
