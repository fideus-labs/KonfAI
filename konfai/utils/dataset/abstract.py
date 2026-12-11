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


"""The backend contract every storage format implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from konfai.utils import uri

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None  # type: ignore[assignment]
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from konfai.utils.dataset.attribute import Attribute
    from konfai.utils.dataset.stream import DataStream


class AbstractFile(ABC):
    """One storage backend: how a ``(group, name)`` entry is read, written and enumerated.

    The per-backend facts are class-level declarations; a new backend is one module plus one
    :data:`~konfai.utils.dataset.backend.BACKENDS` entry.
    """

    #: One store holds every case (a single ``.h5`` file); a directory backend keeps one file (or
    #: store directory) per case, and the dataset walks the root itself.
    single_store: bool = False

    #: Whether writes to different entries land in disjoint files, so a background writer may
    #: flush one entry while another thread writes elsewhere. A backend whose entries share
    #: handles or metadata (one HDF5 file, a zarr hierarchy, a DICOM series) declares False.
    concurrent_write_safe: bool = True

    #: The suffix a case file carries implicitly on disk (``.h5``), or ``None`` when the case path
    #: is spelled as listed.
    case_file_suffix: str | None = None

    #: Whether this backend reads a remote (URI) root; the rest open a local path.
    reads_remote: bool = False

    #: Whether a written store can hold multiscale levels (``scale_factors``): only a format with
    #: levels may be asked for a pyramid.
    writes_pyramid: bool = False

    #: Whether a case is a directory of entries the backend itself enumerates (``get_group`` on
    #: the case), rather than plain files the dataset walks.
    lists_case_entries: bool = False

    #: What the backend's library raises on an entry it cannot open or decode (a truncated or
    #: corrupt file): the one-pass workflows set such a case aside, where anything else stops them.
    read_errors: tuple[type[Exception], ...] = (OSError,)

    #: The entry a directory dataset opened this case file for (a case, or an ``Expand`` copy's
    #: entry, whatever its depth): what the SimpleITK backend files an uncompressed twin under.
    case: str = ""

    #: Where that dataset keeps the file each entry resolved to, until it writes: the SimpleITK
    #: backend probes an entry's sidecar suffixes once instead of at every read.
    resolved_paths: dict[str, str] | None = None

    @abstractmethod
    def __init__(self, filename: str, read: bool) -> None:
        pass

    @classmethod
    def open(
        cls,
        filename: str,
        read: bool,
        file_format: str,
        level: int = 0,
        scale_factors: list[int] | str | None = None,
        downsample_method: str | None = None,
    ) -> AbstractFile:
        """This backend on ``filename``; each backend takes the arguments its constructor needs."""
        del file_format, level, scale_factors, downsample_method
        return cls(filename, read)

    @classmethod
    def store_exists(cls, root: str) -> bool:
        """Whether the store at ``root`` is there: a file or a directory, local or remote; the ``:memory`` backend
        asks the process."""
        return uri.exists(root)

    @classmethod
    def can_stream(cls, file_format: str, attributes: Attribute) -> bool:
        """Whether this backend can serve incremental region writes for ``file_format``.

        The base answers ``False``: such a backend is written whole through ``data_to_file``.
        """
        del file_format, attributes
        return False

    @abstractmethod
    def __enter__(self):
        pass

    @abstractmethod
    def __exit__(self, exc_type, value, traceback):
        pass

    @abstractmethod
    def file_to_data(self, group: str, name: str) -> tuple[np.ndarray, Attribute]:
        pass

    @abstractmethod
    def file_to_data_slice(self, group: str, name: str, slices: tuple[slice, ...]) -> tuple[np.ndarray, Attribute]:
        pass

    def held_slice(self, group: str, name: str, slices: tuple[slice, ...]) -> tuple[np.ndarray, Attribute]:
        """``file_to_data_slice`` for a caller that writes nothing into it: a store in memory hands its own array."""
        return self.file_to_data_slice(group, name, slices)

    def bounded_region_reads(self, name: str) -> bool:
        """Whether a region read decodes only the region, or the whole volume behind the scenes.

        The base answers ``False``, which only costs speed: a store that decodes the whole volume
        once per slab is planned as one ordered LOAD rather than a streamed route. A compressed ITK
        stream (``.mha`` zlib, ``.nii.gz``) decodes forward from the start, so the SimpleITK backend
        serves its regions from an uncompressed twin decompressed once per run; blocked compression
        (Zarr, HDF5) serves the region alone.
        """
        del name
        return False

    def level_count(self, name: str) -> int:
        """How many resolution levels the entry is stored at: one, but for a pyramid."""
        del name
        return 1

    def read_granularity(self, name: str) -> tuple[int, ...] | None:
        """The stored block a region read is served in, as a ``C[Z]YX`` shape, or ``None``.

        A window costs the block-aligned hull that covers it. ``None`` (the base) says a read
        costs what it asks for.
        """
        del name
        return None

    def plan_region_reads(self, name: str, windows: Sequence[tuple[slice, ...]]) -> None:
        """Declare the windows a caller will read from ``name``, in the order it will read them.

        A hint, never a promise: a backend that caches decoded blocks evicts by next use. The base
        ignores it.
        """
        del name, windows

    @abstractmethod
    def data_to_file(
        self,
        name: str,
        data: sitk.Image | sitk.Transform | np.ndarray,
        attributes: Attribute | None = None,
    ) -> None:
        pass

    def open_data_stream(
        self,
        name: str,
        shape: list[int],
        dtype: np.dtype,
        attributes: Attribute,
        region_shape: list[int] | None = None,
    ) -> DataStream | None:
        """Open ``name`` for incremental region writes; ``None`` when this backend cannot."""
        return None

    def get_names(self, group: str) -> list[str]:
        """The cases of ``group`` this store holds. Only a backend that enumerates its own entries
        answers; a plain-file backend's cases are the root's listing, which the dataset walks."""
        raise NotImplementedError(f"{type(self).__name__} keeps one file per entry; the dataset lists its root.")

    def get_group(self) -> list[str]:
        """The groups this store holds, under the same contract as :meth:`get_names`."""
        raise NotImplementedError(f"{type(self).__name__} keeps one file per entry; the dataset walks its root.")

    @abstractmethod
    def is_exist(self, group: str, name: str | None = None) -> bool:
        pass

    @abstractmethod
    def get_infos(self, group: str, name: str) -> tuple[list[int], Attribute]:
        pass
