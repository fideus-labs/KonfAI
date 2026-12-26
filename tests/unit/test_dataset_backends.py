# Copyright (c) 2025 Valentin Boussot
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

import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------- what a whole-volume scan decodes


def test_a_scan_raises_its_grain_onto_the_store_block_it_would_decode_anyway() -> None:
    """A chunked store decodes whole blocks, so a scan stepping finer decodes the same block again
    at every step inside it -- measured at 85x, and 170x where the step straddled two. Where the
    budget holds a whole block the grain is raised to it, which reads each block once."""
    from konfai.utils.dataset.statistics import _scan_block_on_the_store_grid

    rows, held = _scan_block_on_the_store_grid(rows=3, extent=512, plane=1000, granularity=[64], budget=1 << 30)
    assert rows == 64, "raised onto the grid"
    assert held == 64 * 3 * 1000 * 4, "an aligned block decodes itself and nothing more"


def test_a_scan_that_cannot_afford_a_whole_block_is_charged_for_the_one_it_decodes() -> None:
    """Where the budget cannot hold a stored block the grain stays fine -- and what the store
    decodes is charged, so the plan refuses instead of the kernel."""
    from konfai.utils.dataset.statistics import _scan_block_on_the_store_grid

    tight = 4 * 1000 * 4 * 8  # far under one 64-row block
    rows, held = _scan_block_on_the_store_grid(rows=3, extent=512, plane=1000, granularity=[64], budget=tight)
    assert rows == 3, "the grain the budget bought"
    assert held > 3 * 3 * 1000 * 4, "and the block it really decodes, charged"


def test_an_unchunked_store_is_charged_for_what_it_is_asked_for() -> None:
    from konfai.utils.dataset.statistics import _scan_block_on_the_store_grid

    rows, held = _scan_block_on_the_store_grid(rows=7, extent=512, plane=1000, granularity=None, budget=1 << 30)
    assert (rows, held) == (7, 7 * 3 * 1000 * 4)


# ---------------------------------------------------------------- what a memmapped store serves


def test_a_memmapped_store_declares_the_band_a_region_read_touches(tmp_path: "Path") -> None:
    """A memmap is served band by band: the read maps the outermost axis the window spans and every
    axis below it whole, so a region narrower than a plane touches a plane's pages and the kernel
    counts them. Priced on the voxels it asked for instead, the shape search answered a cube under
    96 MiB and the run held MORE at a smaller budget (77 MiB at 64 against 58 at 96).

    Declared the way a chunked store declares its chunk, so one mechanism prices both.
    """
    import numpy as np
    import SimpleITK as sitk
    from konfai.utils.dataset import Dataset, chunk_hull_voxels

    case = tmp_path / "Dataset" / "CASE_000"
    case.mkdir(parents=True)
    image = sitk.GetImageFromArray(np.zeros((40, 24, 16), dtype=np.int16))
    image.SetSpacing((1.0, 1.0, 1.0))
    sitk.WriteImage(image, str(case / "CT.mha"), useCompression=False)

    granularity = Dataset(str(tmp_path / "Dataset"), "mha").read_granularity("CT", "CASE_000")
    assert granularity == (1, 1, 24, 16), "one step along the banded axis, everything below it whole"

    # And the hull that grain implies IS the band: a cube costs its rows times the whole plane.
    spatial, cube = [40, 24, 16], (slice(8, 16), slice(4, 12), slice(2, 10))
    assert chunk_hull_voxels(cube, granularity[1:], spatial) == 8 * 24 * 16
    slab = (slice(8, 16), slice(0, 24), slice(0, 16))
    assert chunk_hull_voxels(slab, granularity[1:], spatial) == 8 * 24 * 16, "a full-plane slab costs itself"


def test_a_chunked_h5_entry_declares_its_chunk_and_a_contiguous_one_declares_none(tmp_path: "Path") -> None:
    """An HDF5 hyperslab decodes every chunk it touches whole, so a chunked entry (a third-party
    store, or a cache a region write chunked on its region) declares its chunk as the grain a sweep
    is cut on; what ``Dataset.write`` stores is contiguous and declares none: a read costs the
    bytes it covers."""
    import h5py
    import numpy as np
    from konfai.utils.dataset import Attribute, Dataset

    store = tmp_path / "Dataset.h5"
    with h5py.File(store, "w") as file:
        file.create_dataset("CT/CHUNKED", data=np.zeros((1, 128, 16, 16), np.float32), chunks=(1, 64, 16, 16))
    dataset = Dataset(str(store), "h5")
    dataset.write("CT", "PLAIN", np.zeros((1, 8, 16, 16), np.float32), Attribute())

    assert dataset.read_granularity("CT", "CHUNKED") == (1, 64, 16, 16)
    assert dataset.read_granularity("CT", "PLAIN") is None
    assert dataset.bounded_region_reads("CT", "CHUNKED")


# ---------------------------------------------------------------- an entry the backend cannot read


def _one_case(root: "Path", file_format: str) -> None:
    import numpy as np
    from konfai.utils.dataset import Attribute, Dataset

    attribute = Attribute()
    attribute["Origin"], attribute["Spacing"], attribute["Direction"] = np.zeros(3), np.ones(3), np.eye(3).flatten()
    Dataset(str(root), file_format).write("CT", "CASE_000", np.ones((1, 4, 8, 8), dtype=np.float32), attribute)


def _spoil(root: "Path", how: str) -> None:
    for path in (path for path in root.rglob("*") if path.is_file()):
        data = path.read_bytes()
        path.write_bytes(data[: len(data) * 7 // 10] if how == "truncated" else b"not an image\n")


@pytest.mark.parametrize(("file_format", "how"), [("mha", "truncated"), ("mha", "garbage"), ("h5", "garbage")])
def test_an_entry_the_backend_cannot_decode_is_a_case_read_error_naming_it(
    tmp_path: "Path", file_format: str, how: str
) -> None:
    """What the backend's library raises on a corrupt file (SimpleITK's RuntimeError, h5py's OSError)
    comes out as one error the one-pass workflows can set the case aside on, naming case and entry."""
    from konfai.utils.dataset import Dataset
    from konfai.utils.errors import CaseReadError

    _one_case(tmp_path / "Dataset", file_format)
    _spoil(tmp_path, how)

    with pytest.raises(CaseReadError, match=r"'CT' entry of case 'CASE_000'") as raised:
        Dataset(str(tmp_path / "Dataset"), file_format).read_data("CT", "CASE_000")
    assert isinstance(raised.value.__cause__, (RuntimeError, OSError))


def test_a_dicom_slice_whose_pixels_cannot_be_decoded_is_a_case_read_error_naming_it(tmp_path: "Path") -> None:
    """A slice pydicom cannot decode is the file's fault: the case is named and can be set aside."""
    pydicom = pytest.importorskip("pydicom")
    from konfai.utils.dataset import Dataset
    from konfai.utils.errors import CaseReadError

    _one_case(tmp_path / "Dataset", "dicom")
    first = sorted((tmp_path / "Dataset").rglob("*.dcm"))[0]
    instance = pydicom.dcmread(first)
    instance.PixelData = instance.PixelData[:10]
    instance.save_as(first)

    with pytest.raises(CaseReadError, match=r"'CT' entry of case 'CASE_000'.*pixel data"):
        Dataset(str(tmp_path / "Dataset"), "dicom").read_data("CT", "CASE_000")


def test_an_out_of_memory_in_a_read_is_not_a_read_error(tmp_path: "Path", monkeypatch: pytest.MonkeyPatch) -> None:
    """Only what the backend declares as its read errors is a case's fault: a MemoryError stops the run."""
    from konfai.utils.dataset import Dataset
    from konfai.utils.dataset.sitk_file import SitkFile

    _one_case(tmp_path / "Dataset", "mha")

    def no_memory(self, group, name):
        raise MemoryError()

    monkeypatch.setattr(SitkFile, "file_to_data", no_memory)
    with pytest.raises(MemoryError):
        Dataset(str(tmp_path / "Dataset"), "mha").read_data("CT", "CASE_000")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the data limit binds on Linux")
@pytest.mark.parametrize("corrupt", [False, True])
@pytest.mark.parametrize("started_under_it", [False, True])
def test_an_entry_unreadable_only_under_the_host_limit_is_the_budgets_failure(
    tmp_path: "Path", monkeypatch: pytest.MonkeyPatch, corrupt: bool, started_under_it: bool
) -> None:
    """Under the host's limit a failed allocation can read as a corrupt entry (HDF5's filter failure): read again,
    once what the failed read allocated is freed, with the limit raised to what the machine has free, never lifted,
    an entry that reads is the budget's MemoryError, one that fails again stays unreadable. So in a process started
    under the limit (a loader worker spawned rather than forked), which inherits the limit and not its record."""
    import resource
    import weakref

    import numpy as np
    from konfai.utils import budget
    from konfai.utils.budget import host_limited, host_memory_limit
    from konfai.utils.dataset import Dataset
    from konfai.utils.dataset.sitk_file import SitkFile
    from konfai.utils.errors import CaseReadError

    pytest.importorskip("SimpleITK")
    _one_case(tmp_path / "Dataset", "mha")
    read = SitkFile.file_to_data

    limits, buffers = [], []

    def fails_under_the_limit(self, group, name):
        limits.append(resource.getrlimit(resource.RLIMIT_DATA)[0])
        assert all(buffer() is None for buffer in buffers), "the failed read's buffer is still held"
        if corrupt or limits[-1] == host_limited():
            data = np.empty(1 << 20, np.uint8)  # what the read allocated before it failed
            buffers.append(weakref.ref(data))
            raise OSError("Can't synchronously read data (filter returned failure during read)")
        return read(self, group, name)

    monkeypatch.setattr(SitkFile, "file_to_data", fails_under_the_limit)
    dataset = Dataset(str(tmp_path / "Dataset"), "mha")
    expected = (CaseReadError, "cannot be read") if corrupt else (MemoryError, "reads only past the host's budget")
    with host_memory_limit(256 << 20), pytest.raises(expected[0], match=expected[1]):
        if started_under_it:
            budget._host_limits = None
        dataset.read_data("CT", "CASE_000")
    assert len(limits) == 2 and limits[0] < limits[1] != resource.RLIM_INFINITY


@pytest.mark.parametrize("file_format", ["mha", "h5", "omezarr", "itktransform", "memory"])
def test_a_region_read_records_the_regions_own_geometry(tmp_path: "Path", file_format: str) -> None:
    """Every backend hands a region back with the origin of its first sample, and the spacing a step
    scales, whatever route it serves the region by."""
    import numpy as np
    from konfai.utils.dataset import Attribute, Dataset

    if file_format == "omezarr":
        pytest.importorskip("ngff_zarr")
    attributes = Attribute()
    attributes["Origin"], attributes["Spacing"] = np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0])
    attributes["Direction"] = np.eye(3).ravel()
    volume = np.arange(3 * 6 * 5 * 4, dtype=np.float32).reshape(3, 6, 5, 4)  # a field for itktransform
    Dataset(str(tmp_path / "Dataset"), file_format).write("G", "CASE_000", volume, attributes)
    dataset = Dataset(str(tmp_path / "Dataset"), file_format)

    region = (slice(None), slice(2, 4), slice(1, 3), slice(1, 3))
    data, record = dataset.read_data_slice("G", "CASE_000", region)
    np.testing.assert_array_equal(data, volume[region])
    np.testing.assert_allclose(record.get_np_array("Origin"), [11.0, 22.0, 36.0])

    stepped = (slice(None), slice(0, 6, 2), slice(1, 3), slice(1, 3))
    data, record = dataset.read_data_slice("G", "CASE_000", stepped)
    np.testing.assert_array_equal(data, volume[stepped])
    np.testing.assert_allclose(record.get_np_array("Origin"), [11.0, 22.0, 30.0])
    np.testing.assert_allclose(record.get_np_array("Spacing"), [1.0, 2.0, 6.0])


def test_a_memory_store_reads_as_its_files_would_and_hands_copies(tmp_path: "Path") -> None:
    """``:memory``: the entries a caller puts are the dataset's cases, a point set reads as a fiducial file does, and a
    read is a copy, so a stage writing into what it is handed leaves the entry for the next prediction."""
    import json

    import numpy as np
    from konfai.utils.dataset import Dataset
    from konfai.utils.dataset.landmarks import read_landmarks, write_landmarks
    from konfai.utils.dataset.memory_file import drop, points_entry, put, take

    store = str(tmp_path / "session")
    volume = np.arange(2 * 3 * 4, dtype=np.float32).reshape(1, 2, 3, 4)
    put(store, "Volume_0", "P000", volume)
    points, kinds = np.array([[1.25, -2.5, 3.0], [0.1, 0.2, 0.3]]), ["positive", "box"]
    put(store, "Volume_1", "P000", *points_entry(points, kinds))
    dataset = Dataset(store, "memory")
    assert dataset.get_names("Volume_0") == ["P000"] and dataset.is_dataset_exist("Volume_1", "P000")
    assert not dataset.is_dataset_exist("Volume_1", "P001") and dataset.is_dataset_exist("*", "P000")
    np.testing.assert_array_equal(dataset.read_data("Volume_*", "P000")[0], volume)  # the first group it matches

    write_landmarks(points, tmp_path / "points.fcsv", kinds)
    read, labels = read_landmarks(tmp_path / "points.fcsv")
    held, attributes = dataset.read_data("Volume_1", "P000")
    np.testing.assert_array_equal(held, read)
    assert json.loads(attributes["Labels"]) == labels
    held, attributes = dataset.read_data_slice("Volume_1", "P000", (slice(1, 2), slice(None)))
    assert held.tolist() == read[1:].tolist() and json.loads(attributes["Labels"]) == labels[1:]

    data, _ = dataset.read_data("Volume_0", "P000")
    data += 1
    np.testing.assert_array_equal(take(store, "Volume_0", "P000")[0], volume)

    Dataset(store, "memory").write("Segmentation", "P000", volume * 2, _)
    np.testing.assert_array_equal(take(store, "Segmentation", "P000")[0], volume * 2)
    import SimpleITK as sitk

    moved = sitk.TranslationTransform(3, (1.0, -2.0, 0.5))
    Dataset(store, "memory").write("Transform", "P000", moved)
    point = (3.0, 4.0, 5.0)
    read = Dataset(store, "memory").read_transform("Transform", "P000")
    np.testing.assert_allclose(read.TransformPoint(point), moved.TransformPoint(point))
    drop(store + "/")  # named as a Dataset root spells it
    assert not Dataset(store, "memory").exists_on_disk()


def test_a_memory_store_owns_what_it_is_handed_and_refuses_a_case_name_with_a_slash(tmp_path: "Path") -> None:
    """``put`` copies, a written view is copied, ``held`` hands its own attributes: what a caller does after leaves the
    store as it was; and a case's name is one part of ``group/name``."""
    import numpy as np
    import pytest
    from konfai.utils.dataset import Attribute, Dataset
    from konfai.utils.dataset.memory_file import drop, held, put, take

    store = str(tmp_path / "session")
    volume = np.zeros((1, 2, 3, 4), np.float32)
    put(store, "Volume_0", "P000", volume, Attribute({"Spacing": [1.0, 1.0, 1.0]}))
    volume += 1
    written = np.zeros((1, 4, 3, 2), np.float32)
    Dataset(store + "/", "memory").write("Segmentation", "P000", written.transpose(0, 3, 2, 1))
    written += 1
    assert take(store, "Volume_0", "P000")[0].max() == 0 and take(store, "Segmentation", "P000")[0].max() == 0
    held(store)["Volume_0/P000"][1]["Spacing"] = [2.0, 2.0, 2.0]
    np.testing.assert_array_equal(take(store, "Volume_0", "P000")[1].get_np_array("Spacing"), [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="case name"):
        put(store, "Volume_0", "a/b", volume)
    drop(store)


# ---------------------------------------------------------------- a store that changes by revisions


def _model_apply(model: dict, write: tuple) -> None:
    """What a write does, on plain arrays: the oracle a RevisedStore is held to."""
    import numpy as np

    group, name, box, values, attributes = write
    key = f"{group}/{name}"
    if box is None:
        model.pop(key, None)
        if values is not None:
            model[key] = (np.array(values), dict(attributes or {}))
    else:
        model[key][0][(..., *box)] = values


def _snapshot(model: dict) -> dict:
    return {key: (values.copy(), dict(attributes)) for key, (values, attributes) in model.items()}


def _assert_holds(store: str, model: dict) -> None:
    import numpy as np
    from konfai.utils.dataset.memory_file import held

    entries = held(store)
    assert sorted(entries) == sorted(model)
    for key, (values, attributes) in model.items():
        assert entries[key][0].dtype == values.dtype, key
        np.testing.assert_array_equal(entries[key][0], values, err_msg=key)
        assert dict(entries[key][1]) == attributes, key


@pytest.mark.parametrize("seed", range(4))
def test_a_revised_store_holds_each_revision_and_writes_any_one_back(seed: int) -> None:
    """Revisions of a few writes each (a box in place, a whole entry of another shape or type, a removal), against
    plain arrays: after each commit the store reads dense as its revision; ``since`` names, for every entry changed
    after a revision, the whole entry or boxes holding every changed voxel; ``revert`` writes any revision back, a
    revert reverted too. An array handed read-only, or given back by the history, is never written: a box written
    over it goes into a copy."""
    import numpy as np
    from konfai.utils.dataset import Attribute
    from konfai.utils.dataset.memory_file import RevisedStore, drop

    rng = np.random.default_rng(seed)
    store = RevisedStore(f"/revised-{seed}", history_bytes=1 << 30)
    model: dict = {}
    revisions = [{}]
    read_only: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(25):
        writes = []
        for _ in range(int(rng.integers(1, 4))):
            name = str(rng.choice(["A", "B", "C"]))
            key = f"Out/{name}"
            kind = int(rng.integers(3)) if key in model else 0
            if kind == 0:
                shape = (int(rng.integers(1, 3)), *(int(n) for n in rng.integers(2, 7, 3)))
                values = rng.integers(0, 9, shape).astype(rng.choice([np.uint8, np.float32]))
                if rng.random() < 0.5:
                    values.flags.writeable = False
                    read_only.append((values, values.copy()))
                write = ("Out", name, None, values, Attribute({"Spacing": [float(rng.integers(1, 3))] * 3}))
            elif kind == 1:
                shape = model[key][0].shape
                starts = [int(rng.integers(0, n)) for n in shape[1:]]
                box = tuple(slice(a, int(rng.integers(a, n + 1))) for a, n in zip(starts, shape[1:], strict=True))
                values = rng.integers(0, 9, (shape[0], *(s.stop - s.start for s in box))).astype(model[key][0].dtype)
                write = ("Out", name, box, values, None)
            else:
                write = ("Out", name, None, None, None)
            writes.append(write)
            _model_apply(model, write)
        assert store.commit(store.revision, writes) == len(revisions)
        _assert_holds(store.store, model)
        revisions.append(_snapshot(model))

    for revision, then in enumerate(revisions):
        changes = store.since(revision)
        assert changes is not None
        for key in {*then, *model}:
            whole = any(f"{group}/{name}" == key and box is None for group, name, box in changes)
            if (
                key not in then
                or key not in model
                or then[key][0].shape != model[key][0].shape
                or then[key][1] != model[key][1]
            ):
                assert whole, (revision, key)
                continue
            covered = np.zeros(model[key][0].shape[1:], bool)
            for group, name, box in changes:
                if f"{group}/{name}" == key and box is not None:
                    covered[box] = True
            moved = (then[key][0] != model[key][0]).any(0)
            assert whole or not (moved & ~covered).any(), (revision, key)
    assert store.since(len(revisions)) is None

    for revision in rng.choice(len(revisions), 8, replace=False):
        for write in store.revert(int(revision)):
            if write[3] is not None:
                read_only.append((write[3], write[3].copy()))
        model = _snapshot(revisions[revision])
        _assert_holds(store.store, model)
        revisions.append(_snapshot(model))
        # a box over each entry the revert gave back: into a copy, never into the history's arrays
        writes = []
        for key, (values, _) in model.items():
            box = (slice(0, 1),) * (values.ndim - 1)
            writes.append((*key.split("/"), box, values[(..., *box)] + 1, None))
        for write in writes:
            _model_apply(model, write)
        assert store.commit(store.revision, writes) == len(revisions)
        _assert_holds(store.store, model)
        revisions.append(_snapshot(model))
    for array, copy in read_only:
        np.testing.assert_array_equal(array, copy)
    drop(store.store)


def test_a_revised_store_commits_all_its_writes_or_none_and_only_on_its_revision() -> None:
    """A commit whose third write fails, however it fails, leaves every entry as it was, and the store at its
    revision; what a reader read stays the revision it read; a commit computed on another revision is refused before
    it writes."""
    import numpy as np
    from konfai.utils.dataset.memory_file import RevisedStore, drop, held, take
    from konfai.utils.errors import DatasetManagerError

    store = RevisedStore("/revised-atomic")
    first = np.zeros((1, 4, 4, 4), np.uint8)
    assert store.commit(0, [("Out", "A", None, first, None)]) == 1
    cube = (slice(0, 2),) * 3
    for third in [
        ("Out", "A", cube, np.ones((1, 3, 3, 3), np.uint8), None),  # values that do not fit their box
        ("Out", "C", cube, np.ones((1, 2, 2, 2), np.uint8), None),  # a box on no entry
        ("Out", "A", (slice(2, 4),) * 3, np.array(["7"] * 7 + ["x"]).reshape(1, 2, 2, 2), None),  # the last won't cast
        ("Out", "A", None, object(), None),  # a whole entry that is no array: the entry stays
        ("Out", "A/B", None, first, None),  # a case name of two parts
    ]:
        with pytest.raises((ValueError, KeyError, AttributeError)):
            store.commit(
                1, [("Out", "A", cube, np.ones((1, 2, 2, 2), np.uint8), None), ("Out", "B", None, first, None), third]
            )
        assert store.revision == 1 and sorted(held(store.store)) == ["Out/A"]
        np.testing.assert_array_equal(take(store.store, "Out", "A")[0], first)
    read, _ = store.read("Out", "A")  # what a reader holds: the revision it read, whatever comes after
    store.commit(1, [("Out", "A", cube, np.ones((1, 2, 2, 2), np.uint8), None)])
    np.testing.assert_array_equal(read, first)
    store.revert(1)
    with pytest.raises(DatasetManagerError, match="revision 0"):
        store.commit(0, [("Out", "B", None, first, None)])
    assert store.revision == 3 and sorted(held(store.store)) == ["Out/A"]
    np.testing.assert_array_equal(take(store.store, "Out", "A")[0], first)
    drop(store.store)


def test_a_revised_store_keeps_the_history_its_budget_holds_and_the_last_revision_always() -> None:
    """Past its budget the history forgets its oldest revisions: ``since`` answers ``None`` before them and ``revert``
    refuses them. The last revision stays whatever the budget, and by default the budget is the largest entry."""
    import numpy as np
    from konfai.utils.dataset.memory_file import RevisedStore, drop, take
    from konfai.utils.errors import DatasetManagerError

    for budget, reach in [(128, 3), (0, 4), (None, 4)]:  # each revision replaces 64 bytes, but the first
        store = RevisedStore("/revised-budget", history_bytes=budget)
        for value in range(1, 6):
            store.commit(store.revision, [("Out", "A", None, np.full((1, 4, 4, 4), value, np.uint8), None)])
        assert store.since(reach - 1) is None and store.since(reach) == [("Out", "A", None)] * (5 - reach)
        with pytest.raises(DatasetManagerError, match="goes back to revision"):
            store.revert(reach - 1)
        store.revert(reach)
        assert take(store.store, "Out", "A")[0].max() == reach
        drop(store.store)
