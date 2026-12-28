# Copyright (c) 2026 Valentin Boussot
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

"""Unit tests for ``Dataset.open_data_stream``: incremental region writes must produce entries
indistinguishable from a whole-volume ``write``, remove partial entries on failure, and refuse formats
that cannot serve region writes."""

import multiprocessing
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from konfai.utils.dataset import Attribute, Dataset, data_to_image, is_staging_entry
from oracle_support import geometry

pytest.importorskip("SimpleITK")


def _image_attributes() -> Attribute:
    return geometry((10.0, 20.0, 30.0), (0.5, 1.5, 2.0), [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0])


def _volume(channels: int = 2, dtype: type = np.float32) -> np.ndarray:
    return (np.arange(channels * 6 * 5 * 4).reshape(channels, 6, 5, 4) - 30).astype(dtype)


def _write_by_slabs(dataset: Dataset, volume: np.ndarray, attributes: Attribute, slab: int = 2) -> None:
    stream = dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, attributes)
    assert stream is not None
    with stream:
        for start in range(0, volume.shape[1], slab):
            region = slice(start, min(start + slab, volume.shape[1]))
            slices = (slice(0, volume.shape[0]), region, *(slice(0, extent) for extent in volume.shape[2:]))
            stream.write_slice(slices, volume[:, region])


def _skip_unavailable(file_format: str) -> None:
    if file_format == "omezarr":
        pytest.importorskip("zarr")
    if file_format == "h5":
        pytest.importorskip("h5py")


FORMATS = ["mha", "nii", "nii.gz", "nrrd", "h5", "omezarr"]


@pytest.mark.parametrize("file_format", FORMATS)
@pytest.mark.parametrize("dtype", [np.float32, np.int16])
def test_stream_matches_whole_volume_write(tmp_path: Path, file_format: str, dtype: type) -> None:
    _skip_unavailable(file_format)
    volume = _volume(dtype=dtype)
    Dataset(tmp_path / "reference", file_format).write("CT", "CASE_001", volume, _image_attributes())
    _write_by_slabs(Dataset(tmp_path / "streamed", file_format), volume, _image_attributes())

    expected, expected_attributes = Dataset(tmp_path / "reference", file_format).read_data("CT", "CASE_001")
    result, result_attributes = Dataset(tmp_path / "streamed", file_format).read_data("CT", "CASE_001")

    assert result.dtype == expected.dtype
    np.testing.assert_array_equal(result, expected)
    for key in ("Origin", "Spacing", "Direction"):
        np.testing.assert_allclose(result_attributes.get_np_array(key), expected_attributes.get_np_array(key))


def test_mha_stream_single_channel_reads_back_as_scalar_image(tmp_path: Path) -> None:
    volume = _volume(channels=1)
    dataset = Dataset(tmp_path / "streamed", "mha")
    _write_by_slabs(dataset, volume, _image_attributes())

    import SimpleITK as sitk

    image = sitk.ReadImage(str(tmp_path / "streamed" / "CASE_001" / "CT.mha"))
    assert image.GetNumberOfComponentsPerPixel() == 1
    assert image.GetSize() == (4, 5, 6)
    np.testing.assert_allclose(image.GetOrigin(), [10.0, 20.0, 30.0])
    np.testing.assert_array_equal(sitk.GetArrayFromImage(image), volume[0])


def test_stream_partial_slab_regions_compose_exactly(tmp_path: Path) -> None:
    """Uneven slab sizes and a non-zero channel offset must land where their slices say."""
    volume = _volume(channels=3)
    dataset = Dataset(tmp_path / "streamed", "mha")
    stream = dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes())
    assert stream is not None
    with stream:
        stream.write_slice((slice(0, 3), slice(0, 5), slice(0, 5), slice(0, 4)), volume[:, 0:5])
        stream.write_slice((slice(1, 3), slice(5, 6), slice(0, 5), slice(0, 4)), volume[1:3, 5:6])
        stream.write_slice((slice(0, 1), slice(5, 6), slice(0, 5), slice(0, 4)), volume[0:1, 5:6])

    result, _ = dataset.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(result, volume)


@pytest.mark.parametrize("file_format", FORMATS)
def test_stream_removes_partial_entry_on_error(tmp_path: Path, file_format: str) -> None:
    _skip_unavailable(file_format)
    volume = _volume()
    dataset = Dataset(tmp_path / "streamed", file_format)
    stream = dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes())
    assert stream is not None
    with pytest.raises(RuntimeError, match="boom"):
        with stream:
            stream.write_slice(
                (slice(0, volume.shape[0]), slice(0, 2), slice(0, 5), slice(0, 4)),
                volume[:, 0:2],
            )
            raise RuntimeError("boom")

    assert not dataset.is_dataset_exist("CT", "CASE_001")


def test_unstreamable_formats_and_inputs_return_none(tmp_path: Path) -> None:
    geometry = _image_attributes()
    assert Dataset(tmp_path / "a", "gipl").open_data_stream("CT", "C", [1, 4, 4, 4], np.float32, geometry) is None
    assert Dataset(tmp_path / "b", "mha").open_data_stream("CT", "C", [1, 4, 4, 4], np.float32, Attribute()) is None
    assert Dataset(tmp_path / "c", "mha").open_data_stream("CT", "C", [1, 4, 4, 4], np.bool_, geometry) is None


def test_mha_float16_is_stored_as_float32_matching_the_whole_volume_path(tmp_path: Path) -> None:
    """MetaImage has no half-float type, so a float16 output streams as float32: the exact widening
    the whole-volume writer does too, so streamed and assembled stay byte-identical (not a crash, which
    is what a bare ``open_data_stream`` refusal would cause mid-run)."""
    volume = _volume(channels=2, dtype=np.float16)
    Dataset(tmp_path / "reference", "mha").write("CT", "CASE_001", volume, _image_attributes())
    _write_by_slabs(Dataset(tmp_path / "streamed", "mha"), volume, _image_attributes())

    expected, _ = Dataset(tmp_path / "reference", "mha").read_data("CT", "CASE_001")
    result, _ = Dataset(tmp_path / "streamed", "mha").read_data("CT", "CASE_001")
    assert expected.dtype == np.float32 and result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result, volume.astype(np.float32))


@pytest.mark.parametrize("file_format", FORMATS)
def test_entry_is_invisible_until_the_stream_finalizes(tmp_path: Path, file_format: str) -> None:
    """The entry must not exist under its final name while the stream is open: an existence probe
    taken mid-write (another worker resolving the same case) would otherwise stream from a partial
    volume."""
    _skip_unavailable(file_format)
    volume = _volume()
    dataset = Dataset(tmp_path / "streamed", file_format)
    stream = dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes())
    assert stream is not None
    with stream:
        stream.write_slice(
            (slice(0, volume.shape[0]), slice(0, 2), slice(0, 5), slice(0, 4)),
            volume[:, 0:2],
        )
        assert not Dataset(tmp_path / "streamed", file_format).is_dataset_exist("CT", "CASE_001")
        for start in range(2, volume.shape[1], 2):
            region = slice(start, min(start + 2, volume.shape[1]))
            slices = (slice(0, volume.shape[0]), region, *(slice(0, extent) for extent in volume.shape[2:]))
            stream.write_slice(slices, volume[:, region])
    assert dataset.is_dataset_exist("CT", "CASE_001")
    result, _ = dataset.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(result, volume)


@pytest.mark.parametrize("file_format", FORMATS)
def test_replaced_entry_stays_readable_until_its_replacement_is_complete(tmp_path: Path, file_format: str) -> None:
    _skip_unavailable(file_format)
    first = _volume()
    second = first + 1
    dataset = Dataset(tmp_path / "streamed", file_format)
    _write_by_slabs(dataset, first, _image_attributes())
    stream = dataset.open_data_stream("CT", "CASE_001", list(second.shape), second.dtype, _image_attributes())
    assert stream is not None
    with stream:
        stream.write_slice(
            (slice(0, second.shape[0]), slice(0, 2), slice(0, 5), slice(0, 4)),
            second[:, 0:2],
        )
        mid_write, _ = dataset.read_data("CT", "CASE_001")
        np.testing.assert_array_equal(mid_write, first)
        for start in range(2, second.shape[1], 2):
            region = slice(start, min(start + 2, second.shape[1]))
            slices = (slice(0, second.shape[0]), region, *(slice(0, extent) for extent in second.shape[2:]))
            stream.write_slice(slices, second[:, region])
    result, _ = dataset.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(result, second)


@pytest.mark.parametrize("file_format", ["mha", "omezarr"])
def test_two_concurrent_streams_of_one_entry_publish_a_complete_volume(tmp_path: Path, file_format: str) -> None:
    """Two writers of the same entry (a case landing on two workers) must not share a temporary:
    each owns its own, and whichever finalizes last publishes a COMPLETE volume, never an
    interleaving where one writer's open truncated the other's in-flight file."""
    _skip_unavailable(file_format)
    # DISTINCT volumes: if the two temporaries interleaved into one final file, the result would equal
    # neither whole: writing the same values both times could not tell an interleaving from a clean
    # publish. ``first`` finalizes last (its ``with`` closes after ``second``'s), so it must win whole.
    volume_a = _volume()
    volume_b = volume_a + 100
    dataset = Dataset(tmp_path / "streamed", file_format)
    shape, dtype = list(volume_a.shape), volume_a.dtype
    first = dataset.open_data_stream("CT", "CASE_001", shape, dtype, _image_attributes())
    assert first is not None
    with first:
        first.write_slice(
            (slice(0, volume_a.shape[0]), slice(0, 3), slice(0, 5), slice(0, 4)),
            volume_a[:, 0:3],
        )
        # A second writer starts while the first is mid-write, with its own values.
        second = dataset.open_data_stream("CT", "CASE_001", shape, dtype, _image_attributes())
        assert second is not None
        with second:
            for start in range(0, volume_b.shape[1], 2):
                region = slice(start, min(start + 2, volume_b.shape[1]))
                slices = (slice(0, volume_b.shape[0]), region, *(slice(0, extent) for extent in volume_b.shape[2:]))
                second.write_slice(slices, volume_b[:, region])
        for start in range(3, volume_a.shape[1], 2):
            region = slice(start, min(start + 2, volume_a.shape[1]))
            slices = (slice(0, volume_a.shape[0]), region, *(slice(0, extent) for extent in volume_a.shape[2:]))
            first.write_slice(slices, volume_a[:, region])

    result, _ = dataset.read_data("CT", "CASE_001")
    # A complete volume, never a per-slab mixture of the two.
    np.testing.assert_array_equal(result, volume_a)


def test_h5_stream_temporary_key_is_invisible_to_name_listing(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    volume = _volume()
    dataset = Dataset(tmp_path / "streamed", "h5")
    dataset.write("CT", "CASE_000", volume, _image_attributes())
    stream = dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes())
    assert stream is not None
    with stream:
        stream.write_slice(
            (slice(0, volume.shape[0]), slice(0, 2), slice(0, 5), slice(0, 4)),
            volume[:, 0:2],
        )
        assert Dataset(tmp_path / "streamed", "h5").get_names("CT") == ["CASE_000"]
        for start in range(2, volume.shape[1], 2):
            region = slice(start, min(start + 2, volume.shape[1]))
            slices = (slice(0, volume.shape[0]), region, *(slice(0, extent) for extent in volume.shape[2:]))
            stream.write_slice(slices, volume[:, region])
    assert sorted(dataset.get_names("CT")) == ["CASE_000", "CASE_001"]


def test_h5_replace_keeps_the_old_entry_until_the_new_one_is_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5 has no rename-over. Deleting the old entry and then moving the new one in leaves a
    window where a crash loses both; the old entry is moved aside instead, and a publish that fails
    puts it back where it was (a crash inside that window leaves it recoverable under its
    .replaced-<pid> key, which no listing shows as a case)."""
    h5py = pytest.importorskip("h5py")
    first = _volume()
    dataset = Dataset(tmp_path / "streamed", "h5")
    dataset.write("CT", "CASE_000", first, _image_attributes())
    stream = dataset.open_data_stream("CT", "CASE_000", list(first.shape), first.dtype, _image_attributes())
    assert stream is not None
    real_move = h5py.Group.move
    failed_publishes: list[str] = []

    def fail_the_publish(self, source, dest):
        # The publish (the temporary onto the final name) fails once; the restore that follows
        # (the backup onto the final name) goes through.
        if dest == "CASE_000" and not failed_publishes:
            failed_publishes.append(source)
            raise OSError("the publish failed")
        return real_move(self, source, dest)

    monkeypatch.setattr(h5py.Group, "move", fail_the_publish)
    with pytest.raises(OSError, match="publish failed"):
        with stream:
            slices = (slice(0, first.shape[0]), *(slice(0, extent) for extent in first.shape[1:]))
            stream.write_slice(slices, first + 1)
    monkeypatch.undo()
    assert failed_publishes and ".tmp" in failed_publishes[0]
    with h5py.File(tmp_path / "streamed.h5", "r", locking=False) as handle:
        keys = list(handle["CT"].keys())
    assert not any(".replaced-" in key for key in keys), keys
    np.testing.assert_array_equal(dataset.read_data("CT", "CASE_000")[0], first)  # the old entry, back

    # The nominal replace: new data in, no .replaced- key left behind (the crashed stream's own
    # .tmp is that crash's debris, invisible to listings, and not this replace's to clean).
    dataset.write("CT", "CASE_000", first, _image_attributes())
    stream = dataset.open_data_stream("CT", "CASE_000", list(first.shape), first.dtype, _image_attributes())
    assert stream is not None
    with stream:
        stream.write_slice(slices, first + 1)
    np.testing.assert_array_equal(dataset.read_data("CT", "CASE_000")[0], first + 1)
    with h5py.File(tmp_path / "streamed.h5", "r", locking=False) as handle:
        assert [key for key in handle["CT"].keys() if ".replaced-" in key] == []


@pytest.mark.parametrize("file_format", FORMATS)
def test_aborted_stream_leaves_an_existing_entry_untouched(tmp_path: Path, file_format: str) -> None:
    _skip_unavailable(file_format)
    first = _volume()
    dataset = Dataset(tmp_path / "streamed", file_format)
    _write_by_slabs(dataset, first, _image_attributes())
    stream = dataset.open_data_stream("CT", "CASE_001", list(first.shape), first.dtype, _image_attributes())
    assert stream is not None
    with pytest.raises(RuntimeError, match="boom"):
        with stream:
            raise RuntimeError("boom")
    result, _ = dataset.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(result, first)


@pytest.mark.parametrize("file_format", FORMATS)
def test_abort_after_close_is_a_noop(tmp_path: Path, file_format: str) -> None:
    """The finalize lifecycle is single-shot: streamed Save materialization close()s, then abort()s on
    the error path. The second call must not re-run _close on already-released state (which would try
    to remove the entry it just published, or double-exit the backing file)."""
    _skip_unavailable(file_format)
    volume = _volume()
    dataset = Dataset(tmp_path / "streamed", file_format)
    stream = dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes())
    assert stream is not None
    for start in range(0, volume.shape[1], 2):
        region = slice(start, min(start + 2, volume.shape[1]))
        stream.write_slice(
            (slice(0, volume.shape[0]), region, *(slice(0, e) for e in volume.shape[2:])), volume[:, region]
        )
    stream.close()
    stream.abort(RuntimeError("late"))  # must be inert, not undo the publish
    result, _ = dataset.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(result, volume)


def test_a_gzipped_nifti_takes_a_band_of_blocks_and_refuses_to_go_back(tmp_path: Path) -> None:
    """gzip cannot seek: the blocks of a band wait until its first planes are whole, and a region behind the planes
    already compressed is refused, where it would have been written in the wrong place."""
    from konfai.utils.errors import DatasetManagerError

    volume = _volume(channels=3)
    dataset = Dataset(tmp_path / "streamed", "nii.gz")
    with dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes()) as stream:
        for band in (slice(0, 3), slice(3, 6)):
            for rows in (slice(0, 2), slice(2, 5)):
                stream.write_slice((slice(0, 3), band, rows, slice(0, 4)), volume[:, band, rows])
    np.testing.assert_array_equal(dataset.read_data("CT", "CASE_001")[0], volume)

    stream = dataset.open_data_stream("CT", "CASE_002", list(volume.shape), volume.dtype, _image_attributes())
    stream.write_slice((slice(0, 3), slice(0, 4), slice(0, 5), slice(0, 4)), volume[:, 0:4])
    with pytest.raises(DatasetManagerError, match="first-axis order"):
        stream.write_slice((slice(0, 3), slice(2, 6), slice(0, 5), slice(0, 4)), volume[:, 2:6])
    stream.abort()
    assert not any((tmp_path / "streamed" / "CASE_002").iterdir())


def test_can_stream_data_matches_open_support(tmp_path: Path) -> None:
    geometry = _image_attributes()
    assert Dataset(tmp_path / "a", "mha").can_stream_data(geometry)
    assert not Dataset(tmp_path / "a", "mha").can_stream_data(Attribute())
    assert Dataset(tmp_path / "b", "nii.gz").can_stream_data(geometry)
    assert not Dataset(tmp_path / "b", "gipl").can_stream_data(geometry)
    assert Dataset(tmp_path / "c", "h5").can_stream_data(Attribute())
    assert Dataset(tmp_path / "d", "omezarr").can_stream_data(Attribute())


def test_nii_stream_is_the_file_sitk_would_have_written(tmp_path: Path) -> None:
    """The one convention the NIfTI stream owns is the RAS sform; sitk's own writer is the oracle.

    Compared through sitk's reader on an OBLIQUE grid: a dropped or half-applied LPS-to-RAS flip
    reads back as a different Origin/Direction, not as an error.
    """
    import SimpleITK as sitk

    volume = _volume(channels=1)
    attributes = _image_attributes()
    angle = np.deg2rad(30.0)
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    attributes["Direction"] = np.asarray([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]).reshape(-1)

    dataset = Dataset(tmp_path / "streamed", "nii")
    _write_by_slabs(dataset, volume, attributes)

    reference = sitk.GetImageFromArray(volume[0])
    reference.SetOrigin(attributes.get_np_array("Origin").tolist())
    reference.SetSpacing(attributes.get_np_array("Spacing").tolist())
    reference.SetDirection(attributes.get_np_array("Direction").tolist())
    sitk.WriteImage(reference, str(tmp_path / "reference.nii"))

    got = sitk.ReadImage(str(tmp_path / "streamed" / "CASE_001" / "CT.nii"))
    want = sitk.ReadImage(str(tmp_path / "reference.nii"))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(got), sitk.GetArrayFromImage(want))
    np.testing.assert_allclose(got.GetOrigin(), want.GetOrigin(), atol=1e-5)
    np.testing.assert_allclose(got.GetSpacing(), want.GetSpacing(), atol=1e-6)
    np.testing.assert_allclose(got.GetDirection(), want.GetDirection(), atol=1e-6)


def test_nii_stream_multi_channel_reads_back_as_vector_image(tmp_path: Path) -> None:
    """The vector dimension is NIfTI's slowest, so channel-first slabs land without a transpose."""
    import SimpleITK as sitk

    volume = _volume(channels=3)
    dataset = Dataset(tmp_path / "streamed", "nii")
    _write_by_slabs(dataset, volume, _image_attributes())

    image = sitk.ReadImage(str(tmp_path / "streamed" / "CASE_001" / "CT.nii"))
    assert image.GetNumberOfComponentsPerPixel() == 3
    back, _ = dataset.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(np.asarray(back), volume)


@pytest.mark.parametrize("file_format", ["mha", "nii", "nii.gz", "nrrd", "h5", "omezarr", "itktransform"])
def test_a_crashed_writer_leaves_debris_and_no_case(tmp_path: Path, file_format: str, monkeypatch) -> None:
    """Every backend's staging entry (a stream's temporary, or the hidden file a whole-volume write
    publishes from) is recognised as staging and invisible to the listing and to the membership probe:
    what a hard kill leaves behind is debris a rerun rewrites, never a case it skips."""
    _skip_unavailable(file_format)
    volume = _volume(channels=3)
    root = tmp_path / "streamed"
    dataset = Dataset(root, file_format)

    def crash(*args, **kwargs):
        raise OSError("killed before publish")

    # Fail the publish step: the staging entry is then on disk, exactly as a hard kill leaves it.
    if file_format == "h5":
        monkeypatch.setattr(pytest.importorskip("h5py").Group, "move", crash)
    elif file_format == "omezarr":
        monkeypatch.setattr(os, "rename", crash)
    else:
        monkeypatch.setattr(os, "replace", crash)
    with pytest.raises(OSError, match="killed"):
        _write_by_slabs(dataset, volume, _image_attributes())
    monkeypatch.undo()

    if file_format == "h5":
        with pytest.importorskip("h5py").File(f"{root}.h5", "r", locking=False) as handle:
            debris = list(handle["CT"].keys())
    else:
        debris = [path.name for path in (root / "CASE_001").iterdir()]
    assert debris and all(is_staging_entry(name) for name in debris), debris
    fresh = Dataset(root, file_format)
    assert fresh.get_names("CT") == []
    assert not fresh.is_dataset_exist("CT", "CASE_001")
    if file_format != "h5":  # an h5 group exists as soon as it holds a temporary; a directory lists its files
        assert fresh.get_group() == []


@pytest.mark.parametrize("how", ["stream", "write"])
def test_h5_entry_whose_attributes_fail_is_not_left_in_the_file(tmp_path: Path, how: str, monkeypatch) -> None:
    """The dataset and its attributes are one entry: an interrupt between the two leaves neither an
    attribute-less entry under the final name nor an orphaned temporary (HDF5 never reclaims one)."""
    h5py = pytest.importorskip("h5py")
    volume = _volume()
    dataset = Dataset(tmp_path / "streamed", "h5")
    dataset.write("CT", "CASE_000", volume, _image_attributes())

    def crash(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(h5py.AttributeManager, "update", crash)
    with pytest.raises(KeyboardInterrupt):
        if how == "stream":
            dataset.open_data_stream("CT", "CASE_001", list(volume.shape), volume.dtype, _image_attributes())
        else:
            dataset.write("CT", "CASE_001", volume, _image_attributes())
    monkeypatch.undo()
    with h5py.File(tmp_path / "streamed.h5", "r", locking=False) as handle:
        assert list(handle["CT"].keys()) == ["CASE_000"]


def test_publishing_an_entry_retires_dead_writers_debris_and_keeps_live_ones(tmp_path):
    """Every writer stages under a pid-marked name and publishes by rename, so a hard kill leaves a
    staging file or store the readers skip -- and, until now, nothing ever removed. Publishing the
    entry sweeps the debris of writers that no longer run; a live writer's staging stays."""
    import subprocess
    import sys

    from konfai.utils.dataset.staging import _retire_dead_debris

    final = tmp_path / "CT.ome.zarr"
    final.mkdir()
    import psutil

    dead = 1
    while True:  # a pid nobody holds (psutil: portable where os.kill(pid, 0) is not)
        dead += 7919
        if not psutil.pid_exists(dead):
            break
    live = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (tmp_path / f"CT.ome.zarr.{dead}-3.tmp").mkdir()
        (tmp_path / f"CT.ome.zarr.{dead}.replaced").mkdir()
        (tmp_path / f"CT.ome.zarr.replaced-{dead}").mkdir()
        (tmp_path / f".CT.{dead}.tmp.mha").write_bytes(b"x")
        (tmp_path / f"CT.ome.zarr.{live.pid}-1.tmp").mkdir()
        (tmp_path / "CT_other.ome.zarr").mkdir()  # another entry: not this one's debris
        (tmp_path / f"CT_other.ome.zarr.{dead}-1.tmp").mkdir()
        (tmp_path / f"CT.left.ome.zarr.replaced-{dead}").mkdir()  # the only version left of the entry CT.left
        _retire_dead_debris(final)
        left = sorted(p.name for p in tmp_path.iterdir())
        assert left == sorted(
            [
                "CT.ome.zarr",
                f"CT.ome.zarr.{live.pid}-1.tmp",
                "CT_other.ome.zarr",
                f"CT_other.ome.zarr.{dead}-1.tmp",
                f"CT.left.ome.zarr.replaced-{dead}",
            ]
        )
    finally:
        live.kill()
        live.wait()


@pytest.mark.parametrize("file_format", ["mha", "nrrd"])
@pytest.mark.parametrize("shape", [(3, 4, 5, 6), (2, 5, 6)], ids=["3-D", "2-D"])
def test_a_multi_channel_volume_written_whole_is_the_file_simpleitk_writes(tmp_path, monkeypatch, file_format, shape):
    """SimpleITK takes a vector volume pixel by pixel, so the region writer is handed it whole: the
    file reads back as the one SimpleITK writes, voxels, geometry and every attribute."""
    sitk = pytest.importorskip("SimpleITK")
    rank = len(shape) - 1
    volume = np.random.default_rng(0).integers(-100, 100, shape).astype(np.int16)
    theta = 0.3
    rotation = np.eye(rank)
    rotation[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    attributes = geometry([0.0] * rank, [1.0] * rank, np.eye(rank).ravel())
    attributes["Study"] = "phantom: C:\\data"
    # A geometry stacked over the first, as a case read from disk and resampled carries it.
    attributes["Origin"] = np.asarray([5.0, -7.5, 100.125][:rank])
    attributes["Spacing"] = np.asarray([1.5, 0.75, 3.0][:rank])
    attributes["Direction"] = rotation.ravel()

    reference = tmp_path / "simpleitk" / "CASE_001" / f"CT.{file_format}"
    reference.parent.mkdir(parents=True)
    sitk.WriteImage(data_to_image(volume, attributes), str(reference))

    def reject_whole_itk_write(*args, **kwargs):
        pytest.fail("a supported vector volume must use the region writer, without an ITK volume copy")

    monkeypatch.setattr(sitk, "WriteImage", reject_whole_itk_write)
    dataset = Dataset(tmp_path / "konfai", file_format)
    dataset.write("CT", "CASE_001", volume, Attribute(attributes))

    got, got_attributes = dataset.read_data("CT", "CASE_001")
    want, want_attributes = Dataset(tmp_path / "simpleitk", file_format).read_data("CT", "CASE_001")
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, volume)
    np.testing.assert_array_equal(got, want)
    assert list(got_attributes.items()) == list(want_attributes.items())
    assert got_attributes["Study"] == "phantom: C:\\data"


@pytest.mark.parametrize(
    ("invalid_key", "invalid_value"),
    [
        ("invalid\nkey", "omit this entry"),
        ("invalid\rkey", "omit this entry"),
        ("invalid\r\nkey", "omit this entry"),
        ("invalid", "omit\rthis entry"),
        ("invalid", "omit\r\nthis entry"),
    ],
)
@pytest.mark.parametrize("how", ["stream", "write"])
def test_nrrd_metadata_line_breaks_cannot_break_the_header(tmp_path, invalid_key, invalid_value, how):
    sitk = pytest.importorskip("SimpleITK")
    volume = _volume(channels=3)
    attributes = _image_attributes()
    attributes["Study"] = "phantom"
    attributes[invalid_key] = invalid_value
    dataset = Dataset(tmp_path / "store", "nrrd")
    if how == "stream":
        _write_by_slabs(dataset, volume, attributes)
    else:
        dataset.write("CT", "CASE_001", volume, attributes)

    path = tmp_path / "store" / "CASE_001" / "CT.nrrd"
    header = path.read_bytes().split(b"\n\n", 1)[0]
    assert invalid_key.encode() not in header
    image = sitk.ReadImage(str(path))
    np.testing.assert_array_equal(np.moveaxis(sitk.GetArrayFromImage(image), -1, 0), volume)
    assert dataset.read_data("CT", "CASE_001")[1]["Study"] == "phantom"


@pytest.mark.parametrize("file_format", ["nii", "nii.gz", "nrrd"])
@pytest.mark.parametrize("channels", [1, 3])
def test_a_two_dimensional_nifti_streams_like_the_whole_write(tmp_path, channels, file_format):
    """A 2-D image is a NIfTI of two dims: the streamed header says so (its third axis a 1, the
    2x2 cosines embedded in the sform) and reads back as the whole write does, voxels and geometry."""
    rng = np.random.default_rng(0)
    volume = rng.random((channels, 7, 9)).astype(np.float32)
    theta = 0.3
    attributes = Attribute(
        {
            "Origin": np.array([-5.0, 2.0]),
            "Spacing": np.array([0.7, 0.9]),
            "Direction": np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]).ravel(),
        }
    )
    whole = Dataset(tmp_path / "whole", file_format)
    whole.write("G", "c", volume, attributes)
    streamed = Dataset(tmp_path / "streamed", file_format)
    stream = streamed.open_data_stream("G", "c", list(volume.shape), volume.dtype, attributes)
    assert stream is not None
    with stream:
        for row in range(volume.shape[1]):
            stream.write_slice((slice(None), slice(row, row + 1)), volume[:, row : row + 1])
    expected, header_expected = whole.read_data("G", "c")
    got, header_got = streamed.read_data("G", "c")
    np.testing.assert_array_equal(got, expected)
    for key in ("Origin", "Spacing", "Direction"):
        np.testing.assert_allclose(header_got.get_np_array(key), header_expected.get_np_array(key), atol=1e-6)


def test_replacing_an_h5_entry_keeps_the_old_one_until_the_new_is_in_place(tmp_path, monkeypatch):
    """A rewrite moves the old entry aside, publishes, then drops it: at no instant is the entry
    absent from the file, not even for a crash between the two steps."""
    h5py = pytest.importorskip("h5py")

    dataset = Dataset(tmp_path / "store", "h5")
    dataset.write("G", "c", np.ones((1, 4, 4, 4), dtype=np.float32), Attribute())
    stream = dataset.open_data_stream("G", "c", [1, 4, 4, 4], np.dtype(np.float32), Attribute())
    assert stream is not None
    original_move = h5py.Group.move
    seen = []

    def spy(self, source, dest):
        original_move(self, source, dest)
        seen.append(("c" in self, dest))

    monkeypatch.setattr(h5py.Group, "move", spy)
    with stream:
        stream.write_slice((slice(None),) * 4, np.zeros((1, 4, 4, 4), dtype=np.float32))
    monkeypatch.undo()
    # After the first move (old aside) the name is free; after the second the new one holds it.
    assert [present for present, _ in seen] == [False, True]
    written, _ = dataset.read_data("G", "c")
    assert float(np.asarray(written).max()) == 0.0


def _kill_between_the_two_moves(dataset: Dataset, name: str, volume: np.ndarray, attributes: Attribute) -> None:
    """Leave on disk exactly what a writer killed between the move-aside and the publish leaves:
    the previous entry under its backup name, nothing under its own."""
    from konfai.utils.dataset.staging import _replaced_name

    dataset.write("CT", name, volume, attributes)
    if dataset.file_format == "h5":
        import h5py

        with h5py.File(f"{str(dataset.filename).rstrip('/')}.h5", "r+") as handle:
            handle["CT"].move(name, _replaced_name(name))
        return
    entry = next(path for path in (Path(dataset.filename) / name).iterdir() if path.name.startswith("CT"))
    entry.rename(entry.with_name(_replaced_name(entry.name)))


@pytest.mark.parametrize("file_format", ["mha", "h5", "omezarr"])
def test_a_backup_orphaned_by_a_killed_writer_is_served_again(tmp_path: Path, file_format: str, monkeypatch) -> None:
    """A replacement moves the old entry aside, publishes, then drops the backup. A writer killed
    between the first two moves leaves the previous, COMPLETE entry under a name every listing
    hides: the output is preserved and not served, which reads as data loss. It is served again."""
    _skip_unavailable(file_format)

    volume, attributes = _volume(), _image_attributes()
    dataset = Dataset(tmp_path / "store", file_format)
    _kill_between_the_two_moves(dataset, "CASE_001", volume, attributes)
    monkeypatch.setattr("konfai.utils.dataset.staging._writer_is_dead", lambda pid: True)

    fresh = Dataset(tmp_path / "store", file_format)
    # Whichever question comes first recovers it, and says so: the probe a resume makes, or the read.
    with pytest.warns(UserWarning, match="killed between moving the entry aside"):
        assert fresh.is_dataset_exist("CT", "CASE_001")
        recovered, _ = fresh.read_data("CT", "CASE_001")
    np.testing.assert_array_equal(recovered, volume)
    assert Dataset(tmp_path / "store", file_format).is_dataset_exist("CT", "CASE_001")  # and it stays back


def _rewrite_and_die_before_the_publish(root: str, volume: np.ndarray) -> None:
    """Rewrite an OME-Zarr entry and die, as a hard kill does, once the old store is moved aside."""
    original_rename = Path.rename

    def rename(self: Path, target):
        if self.name.endswith(".tmp"):  # the staged store about to be published
            os._exit(0)
        return original_rename(self, target)

    Path.rename = rename  # type: ignore[method-assign]
    Dataset(root, "omezarr").write("CT", "CASE_001", volume, _image_attributes())


def test_a_whole_write_killed_before_its_publish_leaves_a_backup_that_is_served_again(tmp_path: Path) -> None:
    """The whole-volume OME-Zarr write moves the old store aside before publishing its own; a writer
    killed between the two leaves the previous version under a name the recovery must know."""
    _skip_unavailable("omezarr")
    root = str(tmp_path / "store")
    before = _volume()
    Dataset(root, "omezarr").write("CT", "CASE_001", before, _image_attributes())

    child = multiprocessing.get_context("spawn").Process(
        target=_rewrite_and_die_before_the_publish, args=(root, before + 100)
    )
    child.start()
    child.join(120)
    assert child.exitcode == 0, "the writer process failed; the assertion below would prove nothing"
    assert not (tmp_path / "store" / "CASE_001" / "CT.ome.zarr").exists(), "the kill did not land mid-replacement"

    fresh = Dataset(root, "omezarr")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        present = fresh.is_dataset_exist("CT", "CASE_001")
    assert present, sorted(path.name for path in (tmp_path / "store" / "CASE_001").iterdir())
    assert any("killed between moving the entry aside" in str(warning.message) for warning in caught)
    np.testing.assert_array_equal(fresh.read_data("CT", "CASE_001")[0], before)


def test_the_chunk_grain_of_a_recovered_h5_entry_is_answered(tmp_path: Path, monkeypatch) -> None:
    """A sweep is priced on the grain of the entry it reads, and a recovered backup is that entry."""
    h5py = pytest.importorskip("h5py")
    from konfai.utils.dataset.staging import _replaced_name

    dataset = Dataset(tmp_path / "store", "h5")
    dataset.write("CT", "CASE_001", _volume(), _image_attributes())
    with h5py.File(tmp_path / "store.h5", "r+") as handle:
        source = handle["CT/CASE_001"]
        chunked = handle["CT"].create_dataset("chunked", data=source[...], chunks=(1, 2, 5, 4))
        chunked.attrs.update(source.attrs)
        del handle["CT/CASE_001"]
        handle["CT"].move("chunked", _replaced_name("CASE_001"))
    monkeypatch.setattr("konfai.utils.dataset.staging._writer_is_dead", lambda pid: True)

    with pytest.warns(UserWarning, match="killed between moving the entry aside"):
        assert Dataset(tmp_path / "store", "h5").read_granularity("CT", "CASE_001") == (1, 2, 5, 4)


def test_the_listing_names_a_case_whose_only_version_is_an_orphaned_backup(tmp_path: Path, monkeypatch) -> None:
    """A listing that hid what the probe and the read recover would name fewer cases than the store
    serves, and a run walking the listing would skip that case without a word."""
    pytest.importorskip("h5py")

    dataset = Dataset(tmp_path / "store", "h5")
    dataset.write("CT", "CASE_000", _volume(), _image_attributes())
    _kill_between_the_two_moves(dataset, "CASE_001", _volume(), _image_attributes())
    monkeypatch.setattr("konfai.utils.dataset.staging._writer_is_dead", lambda pid: True)

    fresh = Dataset(tmp_path / "store", "h5")
    assert sorted(fresh.get_names("CT")) == ["CASE_000", "CASE_001"]


@pytest.mark.parametrize("file_format", ["mha", pytest.param("omezarr", marks=pytest.mark.slow)])
def test_recovery_never_lands_on_a_publish_that_won_the_race(tmp_path: Path, file_format: str, monkeypatch) -> None:
    """A writer can publish between the moment recovery finds the entry missing and the moment it
    puts the backup back. The move itself must refuse then, because a second existence check would
    only move the window: the previous version must never land on top of the new one."""
    _skip_unavailable(file_format)

    published, backed_up = _volume(), _volume() * 0 + 7
    dataset = Dataset(tmp_path / "store", file_format)
    _kill_between_the_two_moves(dataset, "CASE_001", backed_up, _image_attributes())

    def publish_then_answer(pid: int) -> bool:  # runs between the listing and the rename
        Dataset(tmp_path / "store", file_format).write("CT", "CASE_001", published, _image_attributes())
        return True

    monkeypatch.setattr("konfai.utils.dataset.staging._writer_is_dead", publish_then_answer)
    fresh = Dataset(tmp_path / "store", file_format)
    assert fresh.is_dataset_exist("CT", "CASE_001")
    np.testing.assert_array_equal(fresh.read_data("CT", "CASE_001")[0], published)


@pytest.mark.parametrize("file_format", ["mha", "h5", "omezarr"])
def test_a_live_writers_backup_is_left_alone(tmp_path: Path, file_format: str) -> None:
    """The pid in the name is the whole point: while its writer runs, the backup is that writer's
    business (the publish it is about to make moves it back or drops it), so the entry stays
    missing rather than resurrecting a version the run is replacing."""
    _skip_unavailable(file_format)
    dataset = Dataset(tmp_path / "store", file_format)
    _kill_between_the_two_moves(dataset, "CASE_001", _volume(), _image_attributes())  # under THIS pid

    fresh = Dataset(tmp_path / "store", file_format)
    assert not fresh.is_dataset_exist("CT", "CASE_001")


def test_a_dead_writers_backup_is_left_alone_while_another_writer_runs(monkeypatch) -> None:
    """The older version is not put back under a writer about to publish the entry."""
    from konfai.utils.dataset.staging import _orphaned_backup_names

    monkeypatch.setattr("konfai.utils.dataset.staging._writer_is_dead", lambda pid: pid == 1)
    assert _orphaned_backup_names(["c.replaced-1", "c.1-0.tmp"], "c") == ["c.replaced-1"]
    assert _orphaned_backup_names(["c.replaced-1", "c.replaced-2"], "c") == []


def _resident_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS"):
            return int(line.split()[1]) * 1024
    return 0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/status is Linux's")
@pytest.mark.parametrize("file_format", ["mha", "nii"])
def test_a_raw_block_stream_does_not_hold_what_it_has_written(tmp_path: Path, file_format: str) -> None:
    """A written region goes to the page cache, not to this process's resident set: a shared map
    keeps every page written through it until it is unmapped, which makes a stream of a volume hold
    the volume whatever budget sized its regions."""
    slab = np.full((1, 4, 512, 512), 3.5, dtype=np.float32)  # 4 MiB, sixteen of them
    volume = [1, 16 * slab.shape[1], *slab.shape[2:]]
    dataset = Dataset(tmp_path / "streamed", file_format)
    stream = dataset.open_data_stream("CT", "CASE_001", volume, slab.dtype, _image_attributes())
    assert stream is not None
    with stream:
        before = _resident_bytes()
        for start in range(0, volume[1], slab.shape[1]):
            spatial = (slice(start, start + slab.shape[1]), slice(0, volume[2]), slice(0, volume[3]))
            stream.write_slice((slice(0, 1), *spatial), slab)
        held = _resident_bytes() - before

    assert held < 4 * slab.nbytes, f"held {held / (1 << 20):.0f} MiB of a {16 * slab.nbytes / (1 << 20):.0f} MiB volume"
    np.testing.assert_array_equal(dataset.read_data("CT", "CASE_001")[0], np.broadcast_to(3.5, volume))
