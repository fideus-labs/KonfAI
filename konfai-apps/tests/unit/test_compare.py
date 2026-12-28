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

"""``konfai-apps compare``: an app's output held to the one the authors' code wrote."""

from pathlib import Path

import numpy as np
import pytest
from konfai.utils.dataset import Attribute, Dataset
from konfai_apps.cli import main_apps
from konfai_apps.compare import compare


def _write(root: Path, name: str, data: np.ndarray, spacing: float = 1.0) -> Path:
    header = Attribute()
    axes = data.ndim - 1
    for key, value in (
        ("Origin", np.zeros(axes)),
        ("Spacing", np.full(axes, spacing)),
        ("Direction", np.eye(axes).ravel()),
    ):
        header[key] = value
    Dataset(str(root), "mha").write(name, "CASE", data, header)
    return root / "CASE" / f"{name}.mha"


def _labels() -> np.ndarray:
    labels = np.zeros((1, 30, 30, 30), np.uint8)
    labels[0, 2:14, 2:14, 2:14], labels[0, 16:28, 16:28, 16:28] = 1, 2
    return labels


def test_a_map_is_the_same_up_to_a_few_boundary_voxels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    theirs = _write(tmp_path, "theirs", _labels())
    near = _labels()
    near[0, 2, 2, 2] = 0
    assert compare(_write(tmp_path, "near", near), theirs)
    assert compare(_write(tmp_path, "far", np.roll(_labels(), 1, 1)), theirs) is False
    assert "structures apart: 1 (Dice" in capsys.readouterr().out


def test_a_structure_lost_in_a_small_share_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    theirs = np.zeros((1, 120, 120, 120), np.uint8)
    theirs[0, :10, :10, :10] = 3
    ours = np.zeros_like(theirs)
    ours[0, 0, 0, 0] = 3
    assert not compare(_write(tmp_path, "ours", ours), _write(tmp_path, "theirs", theirs))
    out = capsys.readouterr().out
    assert "0.058%" in out and "structures apart: 3" in out  # under the share's limit


def test_empty_maps_prove_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    empty = _write(tmp_path, "empty", np.zeros((1, 8, 8, 8), np.uint8))
    assert not compare(empty, empty)
    assert "both maps are empty" in capsys.readouterr().out


def test_instances_are_matched_by_overlap(tmp_path: Path) -> None:
    swapped = np.array([0, 2, 1], np.uint8)[_labels()]
    ours, theirs = _write(tmp_path, "ours", swapped), _write(tmp_path, "theirs", _labels())
    assert compare(ours, theirs, kind="instances")
    assert not compare(ours, theirs)


def test_an_image_and_a_field_are_held_to_their_own_measure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rng = np.random.default_rng(0)
    image, field = rng.normal(size=(1, 8, 8, 8)).astype(np.float32), rng.normal(size=(3, 8, 8, 8)).astype(np.float32)
    assert compare(_write(tmp_path, "i1", image * 1.0001), _write(tmp_path, "i", image))
    assert not compare(_write(tmp_path, "i2", image * 1.01), tmp_path / "CASE" / "i.mha")
    assert compare(_write(tmp_path, "f1", field + 0.05), _write(tmp_path, "f", field))  # 0.087 mm
    assert not compare(_write(tmp_path, "f2", field + 0.1), tmp_path / "CASE" / "f.mha")  # 0.173 mm
    assert "field: 99% of the vectors within 0.173 mm" in capsys.readouterr().out


def test_a_method_that_does_not_repeat_itself_is_held_to_its_spread(tmp_path: Path) -> None:
    field = np.zeros((3, 8, 8, 8), np.float32)
    theirs, again = _write(tmp_path, "theirs", field), _write(tmp_path, "again", field + 0.2)
    ours = _write(tmp_path, "ours", field - 0.2)
    assert not compare(ours, theirs)
    assert compare(ours, theirs, again)
    broken = field.copy()
    broken[0, 0, 0, 0] = np.nan
    assert not compare(ours, theirs, _write(tmp_path, "broken", broken))  # no spread to be held to
    assert not compare(ours, theirs, _write(tmp_path, "small", field[:, 1:]))


@pytest.mark.parametrize("kind", ["labels", "instances", "image"])
def test_a_volume_that_is_not_finite_is_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str) -> None:
    labels = np.zeros((1, 64, 64, 64), np.float32)
    labels[0, :8, :8, :8] = 1
    theirs, ours = _write(tmp_path, "theirs", labels), _write(tmp_path, "ours", np.roll(labels, 20, 1))
    endless = _write(tmp_path, "endless", np.full_like(labels, np.inf))
    assert not compare(ours, theirs, endless, kind)
    assert "--again holds non-finite values" in capsys.readouterr().out
    assert not compare(endless, theirs, kind=kind)
    assert not compare(ours, endless, kind=kind)


def test_the_grid_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ours, theirs = _write(tmp_path, "ours", _labels(), 2.0), _write(tmp_path, "theirs", _labels())
    assert not compare(ours, theirs)
    assert not compare(_write(tmp_path, "small", _labels()[:, 1:]), theirs)
    assert "not on the same grid" in capsys.readouterr().out


def test_the_command_exits_with_its_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    theirs, far = _write(tmp_path, "theirs", _labels()), _write(tmp_path, "far", np.roll(_labels(), 1, 1))
    link = tmp_path / "link.mha"  # as the Hugging Face cache holds it: the file's own name says no format
    link.symlink_to(theirs.rename(tmp_path / "18b49fa974d5"))
    for ours, code in ((link, 0), (far, 1)):
        monkeypatch.setattr("sys.argv", ["konfai-apps", "compare", str(ours), str(link)])
        with pytest.raises(SystemExit) as end:
            main_apps()
        assert end.value.code == code
