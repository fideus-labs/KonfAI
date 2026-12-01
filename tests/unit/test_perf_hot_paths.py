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

"""Performance hot-path contracts: each fast path must stay byte-identical to its reference."""

from pathlib import Path

import konfai.utils.dataset as dataset_module
import numpy as np
import pytest
import torch
from konfai.data.patching import Accumulator
from konfai.data.reduction import Mean
from konfai.network.network import Network
from konfai.predictor import ModelComposite
from konfai.utils.dataset import Attribute, Dataset


def test_accumulator_is_full_counts_without_rescanning():
    """P6: is_full() is O(1): a running counter, idempotent adds, reset on assemble."""
    patch_slices = [(slice(0, 2), slice(0, 2)), (slice(0, 2), slice(2, 4))]
    acc = Accumulator(patch_slices, [0, 0], None, batch=False)

    assert acc.is_full() is False
    acc.add_layer(0, torch.ones(1, 2, 2))
    assert acc.is_full() is False
    acc.add_layer(1, torch.ones(1, 2, 2) * 2)
    assert acc.is_full() is True

    # Re-adding the same index must not double-count.
    acc.add_layer(1, torch.ones(1, 2, 2) * 3)
    assert acc._filled == 2
    assert acc.is_full() is True

    acc.assemble()
    assert acc._filled == 0
    assert acc.is_full() is False


def test_ensemble_reads_each_checkpoint_once_across_batches(tmp_path, monkeypatch):
    """P1: a local-path ensemble reads/unpickles each checkpoint once, not once per batch."""
    model = Network(in_channels=1, dim=2)
    model.add_module("Conv", torch.nn.Conv2d(1, 1, 1, bias=False))
    paths = [tmp_path / f"ckpt_{i}.pt" for i in range(4)]
    for index, path in enumerate(paths):
        with torch.no_grad():
            model["Conv"].weight.fill_(index)
        torch.save({"Model": model.network_states()}, path)
    mc = ModelComposite(model, Mean())
    read = mc._read_state_source

    reads: list[str] = []

    def counted_read(src):
        reads.append(str(src))
        return read(src)

    monkeypatch.setattr(mc, "_read_state_source", counted_read)
    mc.load(paths[:3])

    # Four forward passes, each looping over all three sub-models (as forward() does).
    for _batch in range(4):
        for idx in range(3):
            loaded = mc._ensure_model_loaded(idx)
            assert torch.equal(loaded["Conv"].weight, torch.full_like(loaded["Conv"].weight, idx))

    assert len(reads) == 3, f"expected 3 disk reads (one per index), got {len(reads)}"
    assert set(reads) == {str(path) for path in paths[:3]}

    # load() must invalidate the stale cache when the sources change.
    mc.load([paths[3]])
    assert 1 not in mc._state_cache and 2 not in mc._state_cache
    assert torch.equal(mc._get_model()["Conv"].weight, torch.full_like(model["Conv"].weight, 3))
    assert reads[-1] == str(paths[3]) and len(reads) == 4


def test_get_infos_is_memoized_and_returns_independent_copies(monkeypatch):
    """P4: the header read is cached per (group, name); results are copies (no aliasing)."""
    ds = Dataset.__new__(Dataset)
    ds.is_directory = False
    ds.filename = "/fake/ds"
    ds.file_format = "sitk"
    ds.level = 0
    ds._names_cache = {}
    ds._infos_cache = {}
    ds._case_paths = {}
    ds._entry_paths = {}
    ds._root_seen = False
    ds.case_facts = {}
    ds.scale_factors = None
    ds.downsample_method = None
    monkeypatch.setattr(ds, "exists_on_disk", lambda: True)

    opens = {"n": 0}

    class _FakeFile:
        def __init__(self, *args, **kwargs):
            opens["n"] += 1

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_infos(self, groups, name):
            return [4, 5, 6], Attribute({"Spacing": "1.0 1.0 1.0"})

        def is_exist(self, groups, name):
            return True

        def data_to_file(self, entry, data, attributes):
            pass

    monkeypatch.setattr(dataset_module.Dataset, "File", _FakeFile)

    first = ds.get_infos("g", "n")
    assert opens["n"] == 1
    second = ds.get_infos("g", "n")
    assert opens["n"] == 1, "second call must be served from cache, not re-open the file"
    assert first[0] == second[0] == [4, 5, 6]

    # Copies, not aliases: mutating a returned result must not poison the cache.
    first[0].append(999)
    third = ds.get_infos("g", "n")
    assert third[0] == [4, 5, 6]

    # A write invalidates the cache (mirrors get_names): through the public write, not by hand.
    ds.write("g", "n", np.zeros((1, 4, 5, 6), np.float32), Attribute({"Spacing": "1.0 1.0 1.0"}))
    opened = opens["n"]
    ds.get_infos("g", "n")
    assert opens["n"] == opened + 1, "after a write the header is read again"


def test_dicom_slice_info_threading_is_byte_identical_and_removes_rescans(tmp_path, monkeypatch):
    """P2: threading get_dicom_info's sorted files stays byte-identical while removing re-scans/re-sorts."""
    import numpy as np
    import pytest

    pytest.importorskip("pydicom")
    from konfai.utils import dicom
    from konfai.utils.errors import DatasetManagerError

    root = tmp_path / "P000" / "CT"
    vol = (np.arange(1 * 4 * 5 * 6).reshape(1, 4, 5, 6) % 97).astype(np.float32)
    dicom.write_dicom_series(root, vol, origin=(1.0, 2.0, 3.0), spacing=(0.7, 0.8, 2.5), direction=np.eye(3).flatten())

    # (a) byte-identical: standalone (info=None) path == threaded (info precomputed) path
    sl = (slice(None), slice(1, 3), slice(None), slice(None))
    ref = dicom.read_dicom_series_slice(root, sl)
    info = dicom.get_dicom_info(root)
    got = dicom.read_dicom_series_slice(root, sl, series_uid=info["series_uid"], info=info)
    for a, b in zip(ref, got, strict=False):
        assert np.array_equal(np.asarray(a), np.asarray(b))

    assert len(info["sorted_files"]) == vol.shape[1]
    assert all(isinstance(p, Path) for p in info["sorted_files"])

    # a mismatching series_uid must not silently read the wrong series
    with pytest.raises(DatasetManagerError):
        dicom.read_dicom_series_slice(root, sl, series_uid="9.9.9.mismatch", info=info)

    # arity-mismatch path (info=None) still raises before any file selection
    with pytest.raises(DatasetManagerError):
        dicom.read_dicom_series_slice(root, (slice(None), slice(0, 2)))

    # (b) redundant work is gone: spy the discovery and the header parses
    import pydicom

    calls = {"discover": 0, "headers": 0}
    real_discover, real_dcmread = dicom._discover_headers, pydicom.dcmread
    monkeypatch.setattr(
        dicom,
        "_discover_headers",
        lambda *a, **k: (calls.__setitem__("discover", calls["discover"] + 1), real_discover(*a, **k))[1],
    )

    def dcmread(*args, **kwargs):
        calls["headers"] += bool(kwargs.get("stop_before_pixels"))
        return real_dcmread(*args, **kwargs)

    monkeypatch.setattr(pydicom, "dcmread", dcmread)

    dataset_file = Dataset.DicomFile(str(tmp_path / "P000"), read=True)

    # one COLD patch read costs exactly 1 discovery, which parses each header once: the slice order
    # is sorted from those headers. get_dicom_info is memoised, so the cache must be cleared for the
    # spy to see the cold cost at all.
    calls["discover"] = calls["headers"] = 0
    dicom.forget_series()
    data, _attr = dataset_file.file_to_data_slice("", "CT", sl)
    assert np.array_equal(np.asarray(data), np.asarray(ref[0]))
    assert calls["discover"] == 1
    assert calls["headers"] == vol.shape[1]

    # a WARM read of the same case re-discovers nothing and parses no header: the selected files are
    # decoded in the order the memoised info already holds them
    calls["discover"] = calls["headers"] = 0
    data, _attr = dataset_file.file_to_data_slice("", "CT", sl)
    assert np.array_equal(np.asarray(data), np.asarray(ref[0]))
    assert calls["discover"] == 0
    assert calls["headers"] == 0

    # statistics over Z: 1 cold discovery, not O(Z); numerics preserved (Welford, ddof=1)
    calls["discover"] = calls["headers"] = 0
    dicom.forget_series()
    stats = Dataset(tmp_path, "dicom").read_data_statistics("CT", "P000")
    assert calls["discover"] == 1
    assert np.isclose(stats["mean"], float(vol.mean()), atol=1e-4)
    assert np.isclose(stats["std"], float(np.std(vol, ddof=1)), atol=1e-4)
    assert np.isclose(stats["min"], float(vol.min()), atol=1e-4)
    assert np.isclose(stats["max"], float(vol.max()), atol=1e-4)


def _old_clip(tensor, lo, hi):
    """Reference Clip inner logic (float()-cast where-scatter), the byte-identity oracle."""
    t = tensor.clone()
    t[torch.where(t.float() < lo)] = lo
    t[torch.where(t.float() > hi)] = hi
    return t


def _eq_nan(a, b):
    return bool(((a == b) | (a.isnan() & b.isnan())).all())


def test_clip_clamp_fast_path_is_byte_identical_on_float32_and_safe_on_int():
    """Perf batch: float32 clamp_ fast path is byte-identical; a stored integer with whole bounds clamps
    in place and float64 keeps the scatter path, all three equal to the reference."""
    from konfai.data.transform import Clip
    from konfai.utils.dataset import Attribute

    clip = Clip(min_value=-5.0, max_value=5.0)
    lo, hi = -5.0, 5.0

    # float32 with hostile edge cases: NaN, +/-inf, exact bounds
    f32 = torch.tensor(
        [-1e9, -5.0, -2.0, 0.0, 2.0, 5.0, 1e9, float("nan"), float("inf"), float("-inf")], dtype=torch.float32
    )
    got = clip("x", f32.clone(), Attribute())
    assert _eq_nan(got, _old_clip(f32, lo, hi))
    assert got.dtype == torch.float32

    # int16 (CT-style) must NOT crash and must equal the reference scatter (the integer clamp)
    i16 = torch.tensor([[-2000, -5, 0, 5, 2000]], dtype=torch.int16)
    got_i = clip("x", i16.clone(), Attribute())
    assert torch.equal(got_i, _old_clip(i16, lo, hi))
    assert got_i.dtype == torch.int16

    # float64 keeps the float()-cast comparison path (else-branch), unchanged
    f64 = torch.tensor([-9.0, -5.0, 0.0, 5.0, 9.0], dtype=torch.float64)
    got_d = clip("x", f64.clone(), Attribute())
    assert _eq_nan(got_d, _old_clip(f64, lo, hi))
    assert got_d.dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16])
@pytest.mark.parametrize("bounds", [(0.0, 100.0), (5.0, 50.0), (0.5, 2.5), (-5.0, 5.0), (-0.5, 2.5)])
def test_clip_on_a_stored_integer_is_the_float_compared_fills(dtype, bounds):
    """Whole bounds clamp the integers themselves, any other bound compares a float copy of them:
    both are the reference fills, voxel for voxel."""
    from konfai.data.transform import Clip
    from konfai.utils.dataset import Attribute

    low, high = bounds
    if low < torch.iinfo(dtype).min:
        pytest.skip("the dtype does not hold the lower bound")
    values = torch.arange(-130, 131).to(dtype)
    got = Clip(min_value=low, max_value=high)("x", values.clone(), Attribute())
    assert got.dtype == dtype and torch.equal(got, _old_clip(values, low, high))


def test_clip_float32_nan_dynamic_bound_does_not_corrupt_volume():
    """A dynamic bound resolving to NaN must NOT turn the whole float32 volume to NaN."""
    from konfai.data.transform import Clip
    from konfai.utils.dataset import Attribute

    # data contains a NaN voxel -> min()/max() resolve to NaN bounds
    data = torch.tensor([1.0, 2.0, float("nan"), 3.0], dtype=torch.float32)
    got = Clip(min_value="min", max_value="max")("x", data.clone(), Attribute())
    # NaN comparisons are False, so the scatter is a no-op (values preserved)
    assert not bool(got.isnan().all()), "must not become all-NaN"
    assert got[0] == 1.0 and got[1] == 2.0 and got[3] == 3.0
    assert bool(got[2].isnan())


def test_a_python_scalar_prints_as_the_general_path_prints_it() -> None:
    """A Python int, float or bool skips numpy's printer: the text is bit for bit the one the
    general path gives (the shortest exact form), which the stack's readers parse back."""
    import sys

    import numpy as np
    from konfai.utils.dataset.attribute import _attribute_text

    rng = np.random.default_rng(0)
    values = [0, -7, 2**63, True, False, 0.1, -0.0, 1e-300, 1.7976931348623157e308, float("nan"), float("inf")]
    values += [float(v) for v in rng.standard_normal(200) * 10.0 ** rng.integers(-30, 30, 200)]
    for value in values:
        with np.printoptions(threshold=sys.maxsize, floatmode="unique"):
            general = str(value).replace("\n", "")
        assert _attribute_text(value) == general, value
