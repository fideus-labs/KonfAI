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


"""The HDF5 backend: pooled read handles, region streams, the group/entry layout."""

from __future__ import annotations

import contextlib
import os
import threading
import time
import warnings
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None  # type: ignore[assignment]
try:
    import SimpleITK as sitk
except ImportError:
    sitk = None  # type: ignore[assignment]
from konfai import current_date
from konfai.utils.budget import budget_share
from konfai.utils.dataset.abstract import AbstractFile
from konfai.utils.dataset.attribute import Attribute, _encode_transform_leaves, image_to_data, record_region
from konfai.utils.dataset.staging import (
    _REPLACED_MARKER,
    _orphaned_backup_names,
    _replaced_name,
    _retire_dead_debris,
    is_staging_entry,
)
from konfai.utils.dataset.stream import DataStream
from konfai.utils.errors import DatasetManagerError, KonfAIWarning


def require_h5py(form: str) -> Any:
    """h5py, tried again where it was missing: an app's requirements are installed after KonfAI is imported."""
    global h5py
    if h5py is None:
        try:
            import h5py
        except ImportError as error:
            raise DatasetManagerError(
                f"An ':{form}' dataset needs h5py.",
                "Install it with: pip install konfai[hdf5]",
            ) from error
    return h5py


def _open_h5(path: str, mode: str, **kwargs: Any) -> Any:
    """Every h5py open in this module. Unlocked: the flag must agree across a file's handles, and the
    read pool holds a handle on a store while a stream writes it. Same-process races are held off by
    the per-file thread lock."""
    return h5py.File(path, mode, locking=False, **kwargs)


def _get_h5_file_lock(filename: str) -> threading.RLock:
    """Return the process-wide lock guarding one HDF5 file across worker threads."""
    with _h5_file_locks_guard:
        lock = _h5_file_locks.get(filename)
        if lock is None:
            lock = threading.RLock()
            _h5_file_locks[filename] = lock
        return lock


_h5_file_locks: dict[str, threading.RLock] = {}
_h5_file_locks_guard = threading.Lock()


class _PooledRead(NamedTuple):
    """An open read handle, the store as it was when opened, the entries' attributes read off the
    handle once and kept for its life, and the datasets last read, kept open with it."""

    file: Any
    opened_on: tuple[int, int] | None
    sidecars: dict[str, Attribute]
    datasets: dict[str, Any]


class _H5ReadPool:
    """Pooled read handles, one per file per process, LRU-bounded.

    The HDF5 chunk cache lives on the open handle. ``get``/``drop`` must be called under the file's
    lock; a write drops the file's reader; handles inherited across ``fork`` are dropped unused. A
    handle is kept only while the file it was opened on is unchanged, and the stale one is closed
    before the new open (HDF5 shares a file's metadata state across one process's handles)."""

    _MAX = 8
    _OPEN_ATTEMPTS = 4
    _OPEN_BACKOFF = 0.05

    def __init__(self) -> None:
        self._handles: dict[str, _PooledRead] = {}
        self._guard = threading.Lock()
        self._pid = os.getpid()

    @staticmethod
    def _stamp(filename: str) -> tuple[int, int] | None:
        """What the store looked like when a handle was opened on it; ``None`` while it does not exist."""
        try:
            info = os.stat(filename)
        except OSError:
            return None
        return info.st_mtime_ns, info.st_size

    def _open(self, filename: str, **open_kwargs: Any) -> _PooledRead:
        """A handle, with the store as it was when it was opened. An open refused mid-transaction by
        another process's write is retried, each attempt with its own stamp."""
        for remaining in reversed(range(self._OPEN_ATTEMPTS)):
            stamp = self._stamp(filename)
            try:
                return _PooledRead(_open_h5(filename, "r", **open_kwargs), stamp, {}, {})
            except OSError:
                if not remaining:
                    raise
                time.sleep(self._OPEN_BACKOFF)
        raise AssertionError("unreachable: the last attempt either returns or raises")

    def get(self, filename: str, **open_kwargs: Any) -> _PooledRead:
        # Stamped before the open, never after: a write landing in between makes the next call reopen.
        stamp = self._stamp(filename)
        with self._guard:
            if os.getpid() != self._pid:
                self._handles.clear()
                self._pid = os.getpid()
            pooled = self._handles.pop(filename, None)
        # Outside the pool guard: opening may sleep between attempts. The caller holds this file's lock.
        if pooled is not None and (not pooled.file.id.valid or pooled.opened_on != stamp):
            pooled.file.close()
            pooled = None
        if pooled is None:
            pooled = self._open(filename, **open_kwargs)
        with self._guard:
            self._handles[filename] = pooled
            evicted = []
            while len(self._handles) > self._MAX:
                oldest = next(iter(self._handles))
                evicted.append((oldest, self._handles.pop(oldest)))
        for stale_name, stale in evicted:
            self._close_idle(stale_name, stale)
        return pooled

    def drop(self, filename: str) -> None:
        with self._guard:
            pooled = self._handles.pop(filename, None)
        if pooled is not None and pooled.file.id.valid:
            pooled.file.close()

    def close_all(self) -> None:
        """Release every pooled handle."""
        with self._guard:
            handles = list(self._handles.items())
            self._handles.clear()
        for filename, pooled in handles:
            with _get_h5_file_lock(filename), contextlib.suppress(Exception):
                if pooled.file.id.valid:
                    pooled.file.close()

    def _close_idle(self, filename: str, pooled: _PooledRead) -> None:
        # An evicted handle may be mid-read under its file's lock: closed only when that lock is free,
        # otherwise put back in the pool with the stamp it came with.
        lock = _get_h5_file_lock(filename)
        if lock.acquire(blocking=False):
            try:
                pooled.file.close()
            finally:
                lock.release()
        else:
            with self._guard:
                self._handles.setdefault(filename, pooled)


_h5_read_pool = _H5ReadPool()


def release_read_handles() -> None:
    """Close the process's pooled read handles (h5): HDF5 refuses a write-open of a file this process
    holds for reading."""
    _h5_read_pool.close_all()


class _H5DataStream(DataStream):
    def __init__(self, dataset: h5py.Dataset, final_name: str) -> None:
        self._dataset = dataset
        self._final_name = final_name

    def write_slice(self, slices: tuple[slice, ...], data: np.ndarray) -> None:
        self._dataset[slices] = data

    def _close(self, success: bool) -> None:
        parent = self._dataset.parent
        temporary_name = self._dataset.name.rsplit("/", 1)[-1]
        if not success:
            del parent[temporary_name]
            return
        _publish(parent, temporary_name, self._final_name)


def _publish(h5_group: h5py.Group, staged: str, final: str) -> None:
    """Move the entry ``staged`` onto ``final``. The old entry is moved aside first and put back if
    the move fails, so a failed publish leaves the store as it found it."""
    backup = _replaced_name(final)
    replaced = final in h5_group
    if replaced:
        if backup in h5_group:
            del h5_group[backup]
        h5_group.move(final, backup)
    try:
        h5_group.move(staged, final)
    except Exception:
        if replaced and final not in h5_group:
            h5_group.move(backup, final)
        raise
    if replaced:
        del h5_group[backup]


class H5File(AbstractFile):
    single_store = True  # one .h5 file holds every case
    concurrent_write_safe = False  # entries share the file's handles and metadata
    case_file_suffix = ".h5"  # what a case file carries when a directory keeps one per case
    read_errors = (OSError, KeyError)  # h5py

    @classmethod
    def can_stream(cls, file_format: str, attributes: Attribute) -> bool:
        del file_format, attributes
        return True  # a dataset written by regions, chunked or contiguous

    # Read-side HDF5 chunk cache, per opened dataset, for third-party chunked stores (KonfAI writes
    # its own h5 contiguous). nslots per the h5py guidance: a prime, well above the chunks held.
    _READ_CHUNK_CACHE_BYTES = 128 * 1024 * 1024
    _READ_CHUNK_CACHE_SLOTS = 100003
    #: The datasets a pooled handle keeps open, the latest read last, its cache bytes divided between
    #: them: a case's groups (image, labels, mask) are read in turn.
    _KEPT_DATASETS = 4
    #: Above this, an unfiltered chunk is read where the selection lies in the file and never cached:
    #: loading it whole costs its size and saves a later read one seek.
    _DIRECT_CHUNK_BYTES = 1 << 20

    @staticmethod
    def _read_chunk_cache_bytes() -> int:
        """What one pooled handle's HDF5 chunk cache may hold: the cache share of the declared
        per-rank budget divided across the pool's handles, or the fixed default without a budget."""
        share = budget_share("cache")
        if share is None:
            return H5File._READ_CHUNK_CACHE_BYTES
        return max(1, int(share) // _H5ReadPool._MAX)

    def __init__(self, filename: str, read: bool) -> None:
        require_h5py("h5")
        self.h5: h5py.File | None = None
        self.filename = filename
        if not self.filename.endswith(".h5"):
            self.filename += ".h5"
        self.read = read
        self._lock: threading.RLock | None = None
        self._sidecars: dict[str, Attribute] | None = None  # the pooled handle's, on a read open
        self._datasets: dict[str, Any] | None = None  # the pooled handle's, on a read open

    def __enter__(self):
        # The open/use/close sequence is serialized per file: two writers must never race between
        # the existence check and the "w"/"r+" open.
        self._lock = _get_h5_file_lock(self.filename)
        self._lock.acquire()
        try:
            if self.read:
                pooled = _h5_read_pool.get(
                    self.filename,
                    rdcc_nbytes=self._read_chunk_cache_bytes(),
                    rdcc_nslots=self._READ_CHUNK_CACHE_SLOTS,
                )
                self.h5, self._sidecars, self._datasets = pooled.file, pooled.sidecars, pooled.datasets
            else:
                _h5_read_pool.drop(self.filename)
                if not os.path.exists(self.filename):
                    self._create_empty_store()
                self.h5 = _open_h5(self.filename, "r+")
                self.h5.attrs["Date"] = current_date()
        except BaseException:
            self._lock.release()
            self._lock = None
            raise
        return self.h5

    def _create_empty_store(self) -> None:
        """Put an empty, closed store under the final name. HDF5 writes a new file's root group out
        only when the file closes, so a store created by the write itself does not open again if
        that write is killed."""
        Path(self.filename).parent.mkdir(parents=True, exist_ok=True)
        staging = DataStream.staging_path(self.filename)
        _open_h5(staging, "w").close()
        os.replace(staging, self.filename)
        with contextlib.suppress(Exception):
            _retire_dead_debris(Path(self.filename))  # housekeeping: it cannot fail the write

    def __exit__(self, exc_type, value, traceback):
        try:
            if self.h5 is not None and not self.read:
                self.h5.close()
        finally:
            if self._lock is not None:
                self._lock.release()
                self._lock = None

    def _sidecar(self, dataset: h5py.Dataset) -> Attribute:
        """The entry's attributes, a copy of the pooled handle's record of them. A write handle is
        not pooled and reads them off the file."""
        if self._sidecars is None:
            return Attribute(dict(dataset.attrs))
        sidecar = self._sidecars.get(dataset.name)
        if sidecar is None:
            sidecar = self._sidecars[dataset.name] = Attribute(dict(dataset.attrs))
        return Attribute(sidecar)

    def file_to_data(self, groups: str, name: str) -> tuple[np.ndarray, Attribute]:
        dataset = self._require_dataset(groups, name)
        data = np.zeros(dataset.shape, dataset.dtype)
        dataset.read_direct(data)
        return data, self._sidecar(dataset)

    def bounded_region_reads(self, name: str) -> bool:
        del name
        # A hyperslab reads the bytes it covers or the chunks it touches: never the whole volume.
        return True

    def read_granularity(self, name: str) -> tuple[int, ...] | None:
        """The chunk a chunked entry is stored in (``C[Z]YX``); ``None`` for a contiguous entry, what
        ``data_to_file`` writes."""
        groups, _, entry = name.rpartition("/")
        dataset = self._get_dataset(groups, entry)
        if not isinstance(dataset, h5py.Dataset) or dataset.chunks is None:
            return None
        return tuple(int(extent) for extent in dataset.chunks)

    def file_to_data_slice(self, groups: str, name: str, slices: tuple[slice, ...]) -> tuple[np.ndarray, Attribute]:
        dataset = self._require_dataset(groups, name)
        data = np.asarray(dataset[slices])
        return data, record_region(self._sidecar(dataset), dataset.shape, slices)

    def data_to_file(
        self,
        name: str,
        data: sitk.Image | sitk.Transform | np.ndarray,
        attributes: Attribute | None = None,
    ) -> None:
        if attributes is None:
            attributes = Attribute()
        if sitk is not None and isinstance(data, sitk.Image):
            data, attributes_tmp = image_to_data(data)
            attributes.update(attributes_tmp)
        elif sitk is not None and isinstance(data, sitk.Transform):
            data = _encode_transform_leaves(data, name, attributes)

        h5_group, name = self._resolve_group(name)
        # Staged under a temp name and moved, never created under the final one.
        staging = f"{name}.{DataStream.temporary_suffix()}"
        if staging in h5_group:
            del h5_group[staging]
        self._create_entry(h5_group, staging, attributes, data=data, dtype=data.dtype)
        _publish(h5_group, staging, name)

    @staticmethod
    def _create_entry(h5_group: h5py.Group, key: str, attributes: Attribute, **dataset_kwargs: Any) -> h5py.Dataset:
        """A dataset with its attributes, or nothing: an interrupt between the two must not leave an
        attribute-less entry. Contiguous: a patch reads its own bytes, not a chunk."""
        dataset = h5_group.create_dataset(key, chunks=None, **dataset_kwargs)
        try:
            dataset.attrs.update({k: str(v) for k, v in attributes.items()})
        except BaseException:
            del h5_group[key]
            raise
        return dataset

    def _resolve_group(self, name: str) -> tuple[h5py.Group, str]:
        """The (created) parent group a slash-qualified entry name writes into, and its leaf name."""
        h5 = self.h5
        if h5 is None:
            raise DatasetManagerError(
                f"'{self.filename}' is written before it is opened.", "Write inside the `with` block that opens it."
            )
        h5_group: h5py.Group = h5
        if len(name.split("/")) > 1:
            group = "/".join(name.split("/")[:-1])
            if group not in h5:
                h5.create_group(group)
            h5_group = h5[group]
        return h5_group, name.split("/")[-1]

    def open_data_stream(
        self,
        name: str,
        shape: list[int],
        dtype: np.dtype,
        attributes: Attribute,
        region_shape: list[int] | None = None,
    ) -> DataStream | None:
        h5_group, name = self._resolve_group(name)
        temporary_name = f"{name}.{DataStream.temporary_suffix()}"
        dataset = self._create_entry(h5_group, temporary_name, attributes, shape=tuple(shape), dtype=dtype)
        return _H5DataStream(dataset, name)

    def _recovered_key(self, h5_group: h5py.Group, name: str) -> str | None:
        """The key ``name`` answers to: its own, or the single backup a dead writer left of it
        (:func:`_recover_orphaned_backup`, the same rule inside a file). A file open for reading
        serves the backup under its own key; the next write open moves it back."""
        if name in h5_group:
            return name
        backups = _orphaned_backup_names(list(h5_group.keys()), name)
        if len(backups) != 1:
            return None
        warnings.warn(
            f"'{name}' was missing from '{self.filename}' and its previous version was recovered from "
            f"'{backups[0]}': a writer was killed between moving the entry aside and publishing its "
            "replacement. The entry is the one that was there BEFORE that write; run the write again "
            "to replace it.",
            KonfAIWarning,
            stacklevel=3,
        )
        if not self.read:
            h5_group.move(backups[0], name)
            return name
        return backups[0]

    def is_exist(self, group: str, name: str | None = None) -> bool:
        if self.h5 is not None:
            if group in self.h5:
                if isinstance(self.h5[group], h5py.Dataset):
                    return True
                elif name is not None:
                    return self._recovered_key(self.h5[group], name) is not None
                else:
                    return False
        return False

    def get_names(self, groups: str, h5_group: h5py.Group = None) -> list[str]:
        names = []
        if h5_group is None:
            h5_group = self.h5
        group = groups.split("/")[0]
        if group == "":
            names = [
                dataset.name.split("/")[-1]
                for dataset in h5_group.values()
                if isinstance(dataset, h5py.Dataset) and not is_staging_entry(dataset.name)
            ]
            # A backup a dead writer orphaned is its entry (_recover_orphaned_backup).
            names.extend(self._orphaned_entries(h5_group, names))
        elif group == "*":
            for k in h5_group.keys():
                if isinstance(h5_group[k], h5py.Group):
                    names.extend(self.get_names("/".join(groups.split("/")[1:]), h5_group[k]))
        else:
            if group in h5_group:
                names.extend(self.get_names("/".join(groups.split("/")[1:]), h5_group[group]))
        return names

    @staticmethod
    def _orphaned_entries(h5_group: h5py.Group, present: list[str]) -> list[str]:
        """The names whose only version left in this group is one dead writer's backup."""
        keys = list(h5_group.keys())
        missing = {key.split(_REPLACED_MARKER)[0] for key in keys if _REPLACED_MARKER in key} - set(present)
        return sorted(name for name in missing if len(_orphaned_backup_names(keys, name)) == 1)

    def get_group(self) -> list[str]:
        return list(self.h5.keys()) if self.h5 is not None else []

    def _require_dataset(self, groups: str, name: str) -> h5py.Dataset:
        """The entry, or a ``DatasetManagerError`` naming it."""
        dataset = self._get_dataset(groups, name)
        if dataset is None:
            entry = f"{groups}/{name}" if groups else name
            raise DatasetManagerError(
                f"'{entry}' is not in '{self.filename}'.",
                "Check the case name and the group it is looked up under.",
            )
        return dataset

    def _get_dataset(self, groups: str, name: str, h5_group: h5py.Group = None) -> h5py.Dataset | None:
        if h5_group is None:
            h5_group = self.h5
        group, _, rest = groups.partition("/")
        if group == "":
            key = self._recovered_key(h5_group, name)
            return None if key is None else self._open_entry(h5_group, key)
        if group != "*":
            return self._get_dataset(rest, name, h5_group[group]) if group in h5_group else None
        result = None
        for key in h5_group.keys():
            if isinstance(h5_group[key], h5py.Group):
                found = self._get_dataset(rest, name, h5_group[key])
                result = result if found is None else found
        return result

    def _open_entry(self, h5_group: h5py.Group, key: str) -> Any:
        """``h5_group[key]``; a dataset this handle reads stays open with the handle.

        HDF5's chunk cache lives in the open dataset and is dropped when it closes: reopened on every
        read, a compressed chunk was decoded again each time (300 one-row reads over gzip chunks:
        12 s, 0.12 s kept open).
        """
        if self._datasets is None or h5_group.get(key, getclass=True) is not h5py.Dataset:
            return h5_group[key]
        path = f"{h5_group.name.rstrip('/')}/{key}"
        dataset = self._datasets.pop(path, None)
        if dataset is None or not dataset.id.valid:
            dataset = self._open_for_reads(h5_group, key)
        self._datasets[path] = dataset
        while len(self._datasets) > self._KEPT_DATASETS:
            del self._datasets[next(iter(self._datasets))]
        return dataset

    def _open_for_reads(self, h5_group: h5py.Group, key: str) -> h5py.Dataset:
        """The dataset under its share of the handle's chunk cache, or under none when its chunks are
        unfiltered and large (512 shuffled one-row reads of 64 MiB chunks: 15.8 s through the cache,
        0.09 s past it). Reopened to change it: an open dataset keeps the cache it was opened with."""

        def opened(cache_bytes: int) -> h5py.Dataset:
            access = h5py.h5p.create(h5py.h5p.DATASET_ACCESS)
            access.set_chunk_cache(self._READ_CHUNK_CACHE_SLOTS, cache_bytes, 0.75)
            return h5py.Dataset(h5py.h5d.open(h5_group.id, key.encode(), access))

        dataset = opened(self._read_chunk_cache_bytes() // self._KEPT_DATASETS)
        chunks = dataset.chunks
        if (
            chunks is not None
            and not dataset.id.get_create_plist().get_nfilters()
            and int(np.prod(chunks)) * dataset.dtype.itemsize > self._DIRECT_CHUNK_BYTES
        ):
            del dataset
            dataset = opened(0)
        return dataset

    def get_infos(self, groups: str, name: str) -> tuple[list[int], Attribute]:
        dataset = self._require_dataset(groups, name)
        return list(dataset.shape), self._sidecar(dataset)
