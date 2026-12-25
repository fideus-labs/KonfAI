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

"""Utility modules supporting configuration, datasets, ITK, DICOM, OME-Zarr, and runtime helpers."""

import argparse
import gc
import importlib
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum


class State(Enum):
    """Workflow state exported through the KonfAI process environment (``KONFAI_STATE``)."""

    TRAIN = "TRAIN"
    RESUME = "RESUME"
    PREDICTION = "PREDICTION"
    EVALUATION = "EVALUATION"
    TRANSFORM = "TRANSFORM"

    def __str__(self) -> str:
        return self.value


def _refuse_underscored_options(parser: argparse.ArgumentParser) -> None:
    """Refuse an option of the command line written with ``_`` by naming its one spelling, with ``-``. Called
    before ``parse_args``, which would report it with the values after it as unrecognized arguments."""
    for argument in sys.argv[1:]:
        option = argument.partition("=")[0]
        if argument == "--":
            return
        if option.startswith("--") and "_" in option:
            parser.error(f"unrecognized option '{option}': it is written '{option.replace('_', '-')}'")


@contextmanager
def _command_imports() -> Iterator[None]:
    """Leave what a command imports here out of every garbage collection: over torch's 250 000 objects one takes 0.1 s,
    and Python runs several as it exits. For a command only, before it loads the user's code: in a script, what is
    frozen is not flushed at exit, an open file included."""
    if "konfai.utils.runtime" in sys.modules:  # a script's process, or a second run in the command's
        yield
        return
    gc.disable()
    try:
        yield
    finally:
        gc.freeze()
        gc.enable()


# ``dicom`` and ``ome_zarr`` import pydicom and zarr at module level; resolved on first attribute
# access so ``import konfai`` does not pay for them.
_LAZY_SUBMODULES = ("dicom", "ome_zarr")

__all__ = ["State", *_LAZY_SUBMODULES]


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY_SUBMODULES))
