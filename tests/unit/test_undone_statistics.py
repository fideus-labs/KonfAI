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

"""Two stages of a chain record a value under one name: on the way back, each stage undone takes its own."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from konfai import api
from konfai.data.transform import Clip, Normalize, PatchLocality, Standardize, TensorCast, Transform
from konfai.data.transform.base import LocalityKind
from konfai.utils.dataset import Attribute

sitk = pytest.importorskip("SimpleITK")

VOLUME = np.random.default_rng(0).uniform(-900, 2000, (12, 16, 20))
LOW, HIGH = VOLUME.min(), VOLUME.max()
MEAN, STD = VOLUME.mean(), VOLUME.std(ddof=1)


def _onto(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return (values - values.min()) / (values.max() - values.min()) * (high - low) + low


def _predict(
    chain: list[Transform], patch: list[int], monkeypatch: pytest.MonkeyPatch, patch_chain: dict | None = None
) -> np.ndarray:
    """``VOLUME`` through ``chain``, a network that hands it back, and the way back."""
    Path("Raw/P000").mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(VOLUME), "Raw/P000/CT.mha")
    model = torch.nn.Conv3d(1, 1, 1)
    torch.nn.init.ones_(model.weight)
    torch.nn.init.zeros_(model.bias)
    copy_config = api._config_copy

    def with_patch_chain(tree: dict) -> Path:
        tree["Predictor"]["Dataset"]["groups_src"]["CT"]["groups_dest"]["CT"]["patch_transforms"] = patch_chain
        return copy_config(tree)

    monkeypatch.setattr(api, "_config_copy", with_patch_chain)
    workspace = api.predict_model(
        model,
        "./Raw:mha",
        inputs="CT",
        patch=patch,
        output="./Pred:mha",
        name="P",
        transforms={"CT": chain},
        quiet=True,
    )
    (written,) = Path(workspace).glob("Pred/P000/*.mha")
    return sitk.GetArrayFromImage(sitk.ReadImage(str(written)))


FLOAT = {"dtype": "float32", "inverse": False}
UNIT = _onto(VOLUME, 0, 1)
#: What a chain is, the stages of its patches, and what an output that undoes it holds.
CHAINS: dict[str, tuple[Callable[[], list[Transform]], dict | None, np.ndarray]] = {
    "Normalize kept": (
        lambda: [Normalize(min_value=0), Normalize(inverse=False)],
        None,
        _onto(UNIT, -1, 1) * (HIGH - LOW) + LOW,
    ),
    "Normalize undone": (lambda: [Normalize(min_value=0), Normalize()], None, VOLUME),
    "Standardize kept": (
        lambda: [Standardize(), Standardize(mean=[3.0], std=[2.0], inverse=False)],
        None,
        ((VOLUME - MEAN) / STD - 3) / 2 * STD + MEAN,
    ),
    "Standardize undone": (lambda: [Standardize(), Standardize(mean=[3.0], std=[2.0])], None, VOLUME),
    "bounds a Clip saves, taken by a Normalize kept": (
        lambda: [
            Normalize(min_value=0),
            Clip(min_value=0.2, max_value=0.8, save_clip_min=True, save_clip_max=True),
            Normalize(inverse=False),
        ],
        None,
        _onto(UNIT.clip(0.2, 0.8), -1, 1) * (HIGH - LOW) + LOW,
    ),
    "measured in lazy, applied and undone on each patch": (
        lambda: [Normalize(min_value=0), Normalize(lazy=True)],
        {"Normalize": {}},
        VOLUME,
    ),
    "measured in lazy, applied on each patch and kept": (
        lambda: [Normalize(min_value=0), Normalize(lazy=True)],
        {"Normalize": {"inverse": False}},
        _onto(UNIT, -1, 1) * (HIGH - LOW) + LOW,
    ),
}


@pytest.mark.parametrize("streamed", ["1", "0"])
@pytest.mark.parametrize("patch", [[0, 0, 0], [4, 8, 8]])
@pytest.mark.parametrize("chain", CHAINS)
def test_a_stage_is_undone_by_the_statistics_it_applied(
    chain: str, patch: list[int], streamed: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KONFAI_STREAMED_WRITES", streamed)
    stages, patch_chain, expected = CHAINS[chain]
    written = _predict([TensorCast(**FLOAT), *stages()], patch, monkeypatch, patch_chain)
    np.testing.assert_allclose(written, expected, atol=4)  # written in float16; a wrong statistic is off by thousands


def test_a_cast_is_undone_by_the_type_it_was_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    chain = [TensorCast(dtype="int16"), TensorCast(dtype="float32", inverse=False)]
    assert _predict(chain, [0, 0, 0], monkeypatch).dtype == VOLUME.dtype


class NeedsAHeader(Transform):
    """A stage of the user's, whose locality reads the case's header without a word for a case that has none."""

    def patch_locality(self, cache_attribute: Attribute) -> PatchLocality:
        cache_attribute.get_np_array("Spacing")
        return PatchLocality(LocalityKind.POINTWISE)

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return tensor


@pytest.mark.parametrize(
    ("chain", "expected"),
    [
        (lambda: [NeedsAHeader(), Normalize(inverse=False)], _onto(VOLUME, -1, 1)),
        (lambda: [NeedsAHeader(), Normalize()], VOLUME),
        (lambda: [Normalize(), NeedsAHeader()], VOLUME),
    ],
)
def test_a_stage_that_reads_the_header_predicts(
    chain: Callable[[], list[Transform]], expected: np.ndarray, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    written = _predict([TensorCast(**FLOAT), *chain()], [4, 8, 8], monkeypatch)
    np.testing.assert_allclose(written, expected, atol=4 if expected is VOLUME else 0.01)
