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

"""A store held in the process (``:memory``): a dataset whose entries are arrays and their attributes in memory.

A session that predicts again and again on one image (an interactive tool: one correction after another) hands its
inputs and takes its outputs here, without a file written or read between two predictions. A store is named like a
single-file one (``dataset_filenames: ["<name>:memory"]``), and its entries are ``group/name``, as in an HDF5 store.
It lives as long as the process, or until :func:`drop`; :func:`put` and :func:`take` are its two ends for a caller,
and a :class:`RevisedStore` one whose entries change by revisions (a prediction session's outputs).
It is the process's own: a spawned rank or loader worker sees none of it, so a workflow on it runs in one process.

The store owns what it holds: :func:`put` copies what it is handed (a read-only array is shared as it is), a write
keeps its array (a view is copied), and a read hands a copy, since a stage may write into the tensor it is handed and the entry is read again by the next
prediction. A store is named as a ``Dataset`` root spells it: ``x/`` and ``./x`` are ``x``. A point set is an entry like any other: its ``[N, 3]`` physical points, in LPS as a fiducial file reads
them, and their kinds as the ``Labels`` attribute (JSON), the form :class:`~konfai.utils.dataset.SitkFile` gives a
``.fcsv``.
"""

from __future__ import annotations

import fnmatch
import json
import mmap
from collections.abc import Sequence
from types import EllipsisType

import numpy as np

from konfai.utils import uri
from konfai.utils.dataset.abstract import AbstractFile
from konfai.utils.dataset.attribute import Attribute, _encode_transform_leaves, image_to_data, record_region
from konfai.utils.errors import DatasetManagerError

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None  # type: ignore[assignment]

#: The stores of the process: a store's name, then each ``group/name`` entry's values and attributes.
_STORES: dict[str, dict[str, tuple[np.ndarray, Attribute]]] = {}


def _lasting(data: np.ndarray) -> bool:
    """Whether the memory under ``data`` lives as long as ``data``: an array's own, or a file's map. A view of any
    other buffer (SimpleITK's view of an image) goes with its owner."""
    root: object = data
    while isinstance(root, np.ndarray) and root.base is not None:
        root = root.base
    return isinstance(root, mmap.mmap) or (isinstance(root, np.ndarray) and root.flags.owndata)


def owned(data: np.ndarray) -> np.ndarray:
    """``data`` itself when nobody can write it and its memory lasts (an image held for several cases, a file's own
    pages), else a copy for a store to own."""
    shared = not data.flags.writeable and data.flags.c_contiguous and _lasting(data)
    return data if shared else np.array(data, order="C")


def _key(group: str, name: str) -> str:
    """``group/name``: a case's name is one path part, the key split at its last ``/``."""
    if not name or "/" in name:
        raise ValueError(f"'{name}' is not a case name: a case's name is one path part, without '/'.")
    return f"{group}/{name}"


def put(
    store: str, group: str, name: str, data: np.ndarray, attributes: Attribute | None = None, shared: bool = False
) -> None:
    """Hold ``data`` (channel first, or a point set's ``[N, 3]``) and its attributes as ``group/name`` of ``store``:
    a copy, or the array itself when it is read-only (an image several cases share, never written), or ``shared``
    (the caller writes nothing into it while the store holds it). A case's name is one path part:
    ``group/name`` is split at its last ``/``."""
    _STORES.setdefault(uri.normalize(store), {})[_key(group, name)] = (
        data if shared else owned(data),
        Attribute(attributes),
    )


def points_entry(points: np.ndarray, kinds: Sequence[str]) -> tuple[np.ndarray, Attribute]:
    """Physical points (``[N, 3]``, LPS) and their kinds as an entry, as a fiducial file reads them: for :func:`put`."""
    return np.asarray(points, dtype=np.double).reshape(-1, 3), Attribute({"Labels": json.dumps(list(kinds))})


def take(store: str, group: str, name: str) -> tuple[np.ndarray, Attribute]:
    """The values and attributes ``group/name`` of ``store`` holds, as they are (no copy)."""
    data, attributes = _STORES[uri.normalize(store)][f"{group}/{name}"]
    return data, Attribute(attributes)


def held(store: str) -> dict[str, tuple[np.ndarray, Attribute]]:
    """Every ``group/name`` entry ``store`` holds, with its values (as they are) and attributes (none when it holds
    none)."""
    return {
        entry: (data, Attribute(attributes))
        for entry, (data, attributes) in _STORES.get(uri.normalize(store), {}).items()
    }


def drop(store: str) -> None:
    """Forget ``store`` and every entry it holds."""
    _STORES.pop(uri.normalize(store), None)


#: One write of a revision (:class:`RevisedStore`): ``(group, name, box, values, attributes)``.
Write = tuple[str, str, tuple[slice, ...] | None, np.ndarray | None, Attribute | None]


def bounding(boxes: list[tuple[slice, ...]]) -> tuple[slice, ...] | None:
    """The box holding every one of ``boxes``, ``None`` for none."""
    if not boxes:
        return None
    return tuple(
        slice(min(box[axis].start for box in boxes), max(box[axis].stop for box in boxes))
        for axis in range(len(boxes[0]))
    )


def _nbytes(writes: list[Write]) -> int:
    return sum(write[3].nbytes for write in writes if write[3] is not None)


def _apply(entries: dict[str, tuple[np.ndarray, Attribute]], write: Write) -> Write:
    """Apply one write to a store's entries; return the write that undoes it."""
    group, name, box, values, attributes = write
    key = _key(group, name)
    if box is None:
        new = None if values is None else (owned(values), Attribute(attributes))  # made before the old one leaves
        old = entries.pop(key, None)
        if new is not None:
            entries[key] = new
        if old is None:
            return group, name, None, None, None
        old[0].flags.writeable = False  # the history's now, never written
        return group, name, None, old[0], old[1]
    data, held = entries[key]
    if not data.flags.writeable:  # shared with a caller or the history: the box goes into a copy
        data = np.array(data, order="C")
    values = np.asarray(values, dtype=data.dtype)  # a cast that fails, before a voxel is written
    region: tuple[EllipsisType | slice, ...] = (..., *box)
    replaced = data[region].copy()
    replaced.flags.writeable = False
    data[region] = values
    entries[key] = (data, held)
    return group, name, box, replaced, None


class RevisedStore:
    """A store whose entries change by revisions: a prediction session's outputs, kept from one prediction to the
    next (:class:`konfai.api.PredictionSession`).

    A revision is what one :meth:`commit` writes, all at once, on the revision it was computed from. A write is
    ``(group, name, box, values, attributes)``: ``values`` in place of ``box`` of the entry (integer slices of its
    last axes, every channel), or in place of the whole entry and its attributes when ``box`` is ``None`` (any
    shape), or no entry when ``values`` is ``None`` too. What each revision replaced is kept
    as the writes that undo it: a caller left behind learns where the store changed since its own revision
    (:meth:`since`), and an earlier revision is written back as a new one (:meth:`revert`), as far back as
    ``history_bytes`` keeps (by default the size of the store's largest entry), the last revision always.

    An entry reads dense with :meth:`read`, never half a commit. The store owns what it holds as :func:`put` does, and
    never writes into an array that is read-only, shared with a caller or kept by its history: a box written there
    goes into a copy. It is its store's only writer, used by one thread at a time (a session runs one
    prediction at a time): name a store of its own.
    """

    def __init__(self, store: str, history_bytes: int | None = None) -> None:
        self.store, self.revision, self._budget = uri.normalize(store), 0, history_bytes
        self._history: list[tuple[int, list[Write]]] = []  # each revision's undoing writes, the oldest first
        self._reach = 0  # the oldest revision the history goes back to
        self._held = 0  # the bytes of the history's arrays

    def commit(self, base: int, writes: list[Write]) -> int:
        """Write ``writes``, in order, all or none, as the revision after ``base``, and return it: refused unless
        ``base`` is the store's revision."""
        if base != self.revision:
            raise DatasetManagerError(
                f"These writes were computed on revision {base}, and the store is at revision {self.revision}.",
                "Compute them again from the store's revision.",
            )
        entries = _STORES.setdefault(self.store, {})
        undo: list[Write] = []
        try:
            for write in writes:
                undo.append(_apply(entries, write))
        except BaseException:
            for write in reversed(undo):
                _apply(entries, write)
            raise
        self.revision += 1
        if undo:  # a revision with no write has nothing to undo
            self._history.append((self.revision, undo[::-1]))
            self._held += _nbytes(undo)
        budget = max((data.nbytes for data, _ in entries.values()), default=0) if self._budget is None else self._budget
        while len(self._history) > 1 and self._held > budget:
            self._reach, dropped = self._history.pop(0)
            self._held -= _nbytes(dropped)
        return self.revision

    def take(self, group: str, name: str) -> tuple[np.ndarray, Attribute]:
        """``group/name`` as the store holds it (:func:`take`): never to be written into."""
        return take(self.store, group, name)

    def entries(self) -> list[tuple[str, str]]:
        """The ``(group, name)`` of every entry the store holds."""
        return [(group, name) for group, _, name in (key.rpartition("/") for key in _STORES.get(self.store, {}))]

    def read(self, group: str, name: str) -> tuple[np.ndarray, Attribute]:
        """``group/name`` dense, as the store's revision holds it: its array, read-only from then on (a later box goes
        into a copy), and its attributes."""
        data, attributes = take(self.store, group, name)
        data.flags.writeable = False
        return data, attributes

    def since(self, revision: int) -> list[tuple[str, str, tuple[slice, ...] | None]] | None:
        """Where the store changed after ``revision``, write by write: ``(group, name, box)``, the box ``None`` for a
        whole entry (written or removed). ``None`` when the history does not go back to ``revision``."""
        if not self._reach <= revision <= self.revision:
            return None
        return [(group, name, box) for r, ws in self._history if r > revision for group, name, box, _, _ in ws]

    def revert(self, revision: int) -> list[Write]:
        """Write ``revision`` back, as a new revision, and return its writes (what every later revision replaced,
        the newest first, less those a later whole write of their entry replaces), for a caller to send on."""
        if self.since(revision) is None:
            raise DatasetManagerError(
                f"The store's history goes back to revision {self._reach}, not to {revision}.",
                f"Revert to a revision from {self._reach} to {self.revision}.",
            )
        writes = [write for r, ws in reversed(self._history) if r > revision for write in ws]
        whole = {(write[0], write[1]): i for i, write in enumerate(writes) if write[2] is None}
        writes = [write for i, write in enumerate(writes) if i >= whole.get((write[0], write[1]), 0)]
        self.commit(self.revision, writes)
        return [(g, n, box, values, None if a is None else Attribute(a)) for g, n, box, values, a in writes]


class MemoryFile(AbstractFile):
    """The ``:memory`` backend: a store of the process, one for every case, read and written by ``group/name``."""

    single_store = True  # one store holds every case, as one .h5 file does
    read_errors = (KeyError,)

    def __init__(self, filename: str, read: bool) -> None:
        self.filename = uri.normalize(filename)
        self.entries = _STORES.get(self.filename, {}) if read else _STORES.setdefault(self.filename, {})

    @classmethod
    def store_exists(cls, root: str) -> bool:
        return uri.normalize(root) in _STORES

    def __enter__(self) -> MemoryFile:
        return self

    def __exit__(self, exc_type, value, traceback) -> None:
        pass

    def _entry(self, group: str, name: str) -> tuple[np.ndarray, Attribute]:
        if "*" in group:  # a wildcard group: the case in the first group it matches, as get_names lists it
            group = next(
                (
                    key.rpartition("/")[0]
                    for key in self.entries
                    if key.rpartition("/")[2] == name and fnmatch.fnmatchcase(key.rpartition("/")[0], group)
                ),
                group,
            )
        return self.entries[f"{group}/{name}" if group else name]

    def file_to_data(self, group: str, name: str) -> tuple[np.ndarray, Attribute]:
        data, attributes = self._entry(group, name)
        return data.copy(), Attribute(attributes)

    def file_to_data_slice(self, group: str, name: str, slices: tuple[slice, ...]) -> tuple[np.ndarray, Attribute]:
        data, attributes = self.held_slice(group, name, slices)
        return data.copy(), attributes

    def held_slice(self, group: str, name: str, slices: tuple[slice, ...]) -> tuple[np.ndarray, Attribute]:
        data, attributes = self._entry(group, name)
        return data[slices], record_region(Attribute(attributes), data.shape, slices)

    def bounded_region_reads(self, name: str) -> bool:
        del name
        return True  # a region is a slice of the array

    def data_to_file(self, name: str, data, attributes: Attribute | None = None) -> None:
        attributes = Attribute(attributes)
        if sitk is not None and isinstance(data, sitk.Image):
            data, held = image_to_data(data)
            attributes.update(held)
        elif sitk is not None and isinstance(data, sitk.Transform):  # its leaves' parameters, as an HDF5 store keeps it
            data = _encode_transform_leaves(data, name, attributes)
        # ponytail: an array that owns its memory is kept as handed (the writer drops it), and one nobody can write
        # whose memory lasts (a session's image, a file's pages); any other view is copied
        self.entries[name] = (data if data.flags.owndata and data.flags.c_contiguous else owned(data), attributes)

    def is_exist(self, group: str, name: str | None = None) -> bool:
        if name is None:
            return group in self.entries or any(key.rpartition("/")[0] == group for key in self.entries)
        return f"{group}/{name}" in self.entries

    def get_names(self, group: str) -> list[str]:
        # a wildcard group (``*``) lists the cases of every group it matches, as an HDF5 store does
        return [key.rpartition("/")[2] for key in self.entries if fnmatch.fnmatchcase(key.rpartition("/")[0], group)]

    def get_group(self) -> list[str]:
        return sorted({key.rpartition("/")[0] for key in self.entries})

    def get_infos(self, group: str, name: str) -> tuple[list[int], Attribute]:
        data, attributes = self._entry(group, name)
        return list(data.shape), Attribute(attributes)
