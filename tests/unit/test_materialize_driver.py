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

"""``CaseMaterializer.materialize`` writes a case's chain without ever going through ``get_data``.

Two branches, and the caller is told which one ran: the sweep when the chain streams, the classic
load when it cannot. Both must leave the same bytes, and the streamed one must leave the volume on
disk, never in memory, which is what a whole-volume patch through ``get_data`` would have done."""

from pathlib import Path

import numpy as np
import pytest
from konfai.data.materialize import CaseMaterializer, Verdict
from konfai.data.patching import DatasetManager
from konfai.data.transform import Clip, Permute, Save, Standardize, Transform
from konfai.utils.dataset import Attribute, Dataset
from oracle_support import geometry, manager

pytest.importorskip("SimpleITK")


def _image_attributes() -> Attribute:
    return geometry((10.0, 20.0, 30.0), (0.5, 1.5, 2.0))


def _source(tmp_path: Path) -> Dataset:
    rng = np.random.default_rng(0)
    volume = (rng.random((1, 12, 10, 8)) * 100).astype(np.float32)
    dataset = Dataset(tmp_path / "source", "mha")
    dataset.write("CT", "CASE_000", volume, _image_attributes())
    return dataset


def _manager(source: Dataset, transforms: list[Transform]) -> DatasetManager:
    # No patch declared: this is exactly the TRANSFORM case, where get_data would cut one
    # whole-volume patch and read back what materialize just wrote.
    return manager(source, transforms, name="CASE_000")


def test_streamed_branch_writes_without_holding_the_volume(tmp_path: Path) -> None:
    source = _source(tmp_path)
    manager = _manager(source, [Clip(0.0, 50.0), Save(str(tmp_path / "out"))])

    assert CaseMaterializer(manager).materialize() is Verdict.STREAM
    assert Dataset(tmp_path / "out", "mha").is_dataset_exist("CT", "CASE_000")
    # The volume was never assembled: the sweep read regions and wrote regions.
    assert not manager.loaded
    assert not manager.data


def test_streamed_branch_writes_the_same_bytes_as_the_classic_load(tmp_path: Path) -> None:
    source = _source(tmp_path)
    classic = [Permute("2|1|0"), Clip(0.0, 50.0), Save(str(tmp_path / "classic"))]
    swept = [Permute("2|1|0"), Clip(0.0, 50.0), Save(str(tmp_path / "swept"))]

    _manager(source, classic).load(classic, [], load_augmentations=False)
    assert CaseMaterializer(_manager(source, swept)).materialize() is Verdict.STREAM

    expected, expected_attributes = Dataset(tmp_path / "classic", "mha").read_data("CT", "CASE_000")
    result, result_attributes = Dataset(tmp_path / "swept", "mha").read_data("CT", "CASE_000")
    np.testing.assert_array_equal(result, expected)
    for key in ("Origin", "Spacing", "Direction"):
        np.testing.assert_allclose(
            result_attributes.get_np_array(key), expected_attributes.get_np_array(key), err_msg=key
        )


def test_whole_volume_branch_still_writes_and_says_so(tmp_path: Path) -> None:
    """A statistic taken after a value-changing stage cannot stream: the stored volume's statistic
    is not Standardize's input, so the chain falls back.

    This is the case the driver exists for: ``_stream_ready`` alone would have returned False and
    written nothing at all, silently."""
    source = _source(tmp_path)
    manager = _manager(source, [Clip(0.0, 50.0), Standardize(inverse=False), Save(str(tmp_path / "out"))])

    assert manager.can_stream_patch(0) is False
    assert CaseMaterializer(manager).materialize() is Verdict.WHOLE_VOLUME
    assert Dataset(tmp_path / "out", "mha").is_dataset_exist("CT", "CASE_000")
    # The fallback assembled the volume, but released it before returning.
    assert not manager.data


def test_unstreamable_destination_falls_back_and_writes(tmp_path: Path) -> None:
    # gipl cannot serve region writes: the sweep refuses, the classic load writes it anyway.
    source = _source(tmp_path)
    manager = _manager(source, [Clip(0.0, 50.0), Save(f"{tmp_path / 'out'}:gipl")])

    assert CaseMaterializer(manager).materialize() is Verdict.WHOLE_VOLUME
    assert Dataset(tmp_path / "out", "gipl").is_dataset_exist("CT", "CASE_000")


def test_materialize_never_reads_the_volume_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The memory bound, asserted as a bound: the streamed branch must not call the whole-volume read.

    Equality of values would pass even if the streamed path loaded everything; only forbidding the
    full read proves the case never landed in memory."""
    source = _source(tmp_path)
    manager = _manager(source, [Clip(0.0, 50.0), Save(str(tmp_path / "out"))])

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("materialize() read the whole volume")

    monkeypatch.setattr(Dataset, "read_data", refuse)
    assert CaseMaterializer(manager).materialize() is Verdict.STREAM


def test_second_run_skips_the_case(tmp_path: Path) -> None:
    """Per-case resume, for free: the Save boundary answers, so nothing is recomputed or rewritten."""
    source = _source(tmp_path)
    transforms = [Clip(0.0, 50.0), Save(str(tmp_path / "out"))]
    assert CaseMaterializer(_manager(source, transforms)).materialize() is Verdict.STREAM

    written = Dataset(tmp_path / "out", "mha")
    before, _ = written.read_data("CT", "CASE_000")
    stamp = next((tmp_path / "out").glob("**/*")).stat().st_mtime_ns

    manager = _manager(source, transforms)
    assert CaseMaterializer(manager).materialize() is Verdict.STREAM
    after, _ = written.read_data("CT", "CASE_000")
    np.testing.assert_array_equal(after, before)
    assert next((tmp_path / "out").glob("**/*")).stat().st_mtime_ns == stamp


class _Measuring(Transform):
    """Halves the case, the way a stage that measures the case to answer does (a block set by prompts): it counts how
    often it is asked, and writes what it measured on the state, for the stage after it."""

    memoize_shape = True

    def __init__(self) -> None:
        super().__init__()
        self.asked = 0

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        self.asked += 1
        cache_attribute["Measured"] = np.asarray(shape, dtype=np.float64)
        return [extent // 2 for extent in shape]

    def __call__(self, name: str, tensor, cache_attribute: Attribute):
        cache_attribute["Measured"] = np.asarray(tensor.shape[1:], dtype=np.float64)
        return tensor[:, : tensor.shape[1] // 2, : tensor.shape[2] // 2, : tensor.shape[3] // 2]


class _Reading(Transform):
    """Keeps the case, and refuses a state on which the stage before it wrote nothing."""

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        assert cache_attribute.get_np_array("Measured").tolist() == [12, 10, 8]
        return shape

    def __call__(self, name: str, tensor, cache_attribute: Attribute):
        return tensor


def test_a_case_is_measured_once_for_its_landing_and_its_pricing(tmp_path: Path) -> None:
    measuring = _Measuring()
    manager = _manager(_source(tmp_path), [measuring, _Reading()])
    assert manager.spatial_shape == [6, 5, 4] and measuring.asked == 1
    # The pricing folds the same states again: answered from the landing fold, what the stage wrote replayed.
    assert CaseMaterializer(manager).peak_case_bytes() > 0 and measuring.asked == 1


class _Removing(Transform):
    """Keeps the case and takes an attribute off its state, counting how often it is asked."""

    memoize_shape = True

    def __init__(self) -> None:
        super().__init__()
        self.asked = 0

    def transform_shape(self, group_src: str, name: str, shape: list[int], cache_attribute: Attribute) -> list[int]:
        self.asked += 1
        if "Gone" in cache_attribute:
            cache_attribute.pop("Gone")
        return shape

    def __call__(self, name: str, tensor, cache_attribute: Attribute):
        return tensor


def test_a_memoized_fold_removes_again_what_it_removed_and_asks_every_time_on_a_value_past_text(tmp_path: Path) -> None:
    removing = _Removing()
    manager = _manager(_source(tmp_path), [removing])
    asked = removing.asked
    for _ in range(2):
        state = Attribute({"Gone": "1", "Kept": "2"})
        assert manager._stage_out_shape(removing, [6, 5, 4], state) == [6, 5, 4]
        assert "Gone" not in state and "Kept" in state
    assert removing.asked == asked + 1
    # A value set past Attribute's text leaves nothing to key the fold on: the stage is asked, with a warning.
    state = Attribute({"Gone": "1"})
    dict.update(state, {"Array": np.zeros(3)})
    with pytest.warns(Warning, match="memoize_shape"):
        assert manager._stage_out_shape(removing, [6, 5, 4], state) == [6, 5, 4]
    assert removing.asked == asked + 2 and "Gone" not in state
