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


"""The backend a path and a format token dispatch to."""

from __future__ import annotations

from typing import TYPE_CHECKING

from konfai.utils import uri
from konfai.utils.dataset.dicom_file import DicomFile
from konfai.utils.dataset.h5 import H5File
from konfai.utils.dataset.itk_transform_file import ItkTransformFile
from konfai.utils.dataset.memory_file import MemoryFile
from konfai.utils.dataset.ome_zarr_file import OmeZarrFile
from konfai.utils.dataset.sitk_file import SitkFile
from konfai.utils.errors import DatasetManagerError

if TYPE_CHECKING:
    from konfai.utils.dataset.abstract import AbstractFile

#: The backend each format token dispatches to; every token not named here is a plain-file
#: extension SitkFile serves. A new backend registers here and declares its facts on the class.
BACKENDS: dict[str, type[AbstractFile]] = {
    "h5": H5File,
    "omezarr": OmeZarrFile,
    "dicom": DicomFile,
    "itktransform": ItkTransformFile,
    "memory": MemoryFile,
}


def backend_for(file_format: str) -> type[AbstractFile]:
    """The backend class serving ``file_format``."""
    return BACKENDS.get(file_format, SitkFile)


def File(
    filename: str,
    read: bool,
    file_format: str,
    level: int = 0,
    scale_factors: list[int] | str | None = None,
    downsample_method: str | None = None,
) -> AbstractFile:
    """``filename`` through its format's backend, to enter before use."""
    backend = backend_for(file_format)
    if uri.is_uri(filename) and not backend.reads_remote:
        # OME-Zarr addresses a store; every other backend opens a path.
        raise DatasetManagerError(
            f"'{filename}' is a remote root, which only ':omezarr' can read.",
            "Declare the root as ':omezarr', or copy the dataset locally first.",
        )
    return backend.open(filename, read, file_format, level, scale_factors, downsample_method)
