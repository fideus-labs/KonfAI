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

import numpy as np
import pytest
import torch
from konfai.data.transform import MergeLabels, Sum
from konfai.data.transform.base import STACKED
from konfai.utils.dataset import Attribute
from konfai.utils.errors import TransformError


def _attr(nb: list[int], stacked: bool = True) -> Attribute:
    """What the predictor hands the first after-reduction stage of a ``combine: Concat`` ensemble: the models' channel
    counts and, where it holds their stack, its mark."""
    a = Attribute()
    a["number_of_channels_per_model"] = torch.tensor(nb)
    if stacked:
        a[STACKED] = 1
    return a


def test_merge_labels_five_task_split_uses_cumulative_offsets() -> None:
    # Five task-split heads (bg + organs / vertebrae / cardiac / muscles / ribs).
    nb = [25, 27, 19, 24, 27]
    # Each model fires its LOCAL label 1 at its own voxel; everything else is background.
    tensor = torch.zeros(5, 5, dtype=torch.long)
    for model in range(5):
        tensor[model, model] = 1

    out = MergeLabels()("case", tensor.clone(), _attr(nb))

    # Global first-class index per model = 1 + cumulative sum of earlier foreground counts.
    assert out.tolist() == [1, 25, 51, 69, 92]


def test_merge_labels_two_models_offset_by_first_head_only() -> None:
    nb = [25, 27]
    tensor = torch.zeros(2, 3, dtype=torch.long)
    tensor[0, 0] = 3  # model 0, local 3 -> global 3
    tensor[1, 1] = 2  # model 1, local 2 -> global 2 + (25 - 1) = 26

    out = MergeLabels()("case", tensor.clone(), _attr(nb))

    assert out.tolist() == [3, 26, 0]


def test_merge_labels_single_model_is_passthrough() -> None:
    out = MergeLabels()("case", torch.tensor([[0, 5, 24]], dtype=torch.long), _attr([25]))
    assert out.tolist() == [0, 5, 24]


def test_merge_labels_background_stays_zero() -> None:
    out = MergeLabels()("case", torch.zeros(3, 4, dtype=torch.long), _attr([25, 27, 19]))
    assert out.tolist() == [0, 0, 0, 0]


def test_merge_labels_requires_number_of_channels() -> None:
    with pytest.raises(TransformError):
        MergeLabels()("case", torch.zeros(2, 3, dtype=torch.long), Attribute())


def test_merge_labels_overlap_takes_the_last_model_label() -> None:
    # Task-split models disagree at structure boundaries: a voxel claimed by two models must take the
    # LAST model's global label. Adding the global ids instead fabricates 5 + 26 = 31,
    # a valid-looking label belonging to neither model.
    nb = [25, 27]
    tensor = torch.zeros(2, 3, dtype=torch.long)
    tensor[0, 0] = 5  # model 0 -> global 5
    tensor[1, 0] = 2  # model 1 -> global 26, same voxel
    tensor[0, 1] = 7  # model 0 alone

    out = MergeLabels()("case", tensor, _attr(nb))

    assert out.tolist() == [26, 7, 0]


def test_merge_labels_does_not_mutate_its_input() -> None:
    tensor = torch.zeros(2, 2, dtype=torch.long)
    tensor[1, 0] = 2
    original = tensor.clone()

    MergeLabels()("case", tensor, _attr([25, 27]))

    assert torch.equal(tensor, original)


def test_merge_labels_preserves_dtype_with_the_production_suffixed_key() -> None:
    # The predictor writes the layer-suffixed key (``number_of_channels_per_model_0``); the merge must
    # resolve it through Attribute's suffix logic exactly as in production, and keep the label dtype.
    attr = Attribute()
    attr["number_of_channels_per_model_0"] = torch.tensor([25, 27])
    attr[STACKED] = 1
    tensor = torch.zeros(2, 3, dtype=torch.uint8)
    tensor[1, 1] = 2

    out = MergeLabels()("case", tensor, attr)

    assert out.dtype == torch.uint8
    assert out.tolist() == [0, 26, 0]


def test_sum_adds_a_concat_stack_as_any_other_and_drops_its_channel_counts() -> None:
    """A Concat stack (an ensemble's label maps, TTA copies) is summed as asked, never shifted by the
    per-model channel counts, which the sum consumes; the input is left as it was."""
    stack = torch.tensor([[1, 2, 0, 0], [0, 3, 0, 1]])
    attribute = _attr([3, 4])
    assert Sum(0)("case", stack, attribute).tolist() == [1, 5, 0, 1]
    assert "number_of_channels_per_model" not in attribute
    assert stack.tolist() == [[1, 2, 0, 0], [0, 3, 0, 1]]


@pytest.mark.parametrize("fold", [Sum(0), MergeLabels()], ids=["Sum", "MergeLabels"])
@pytest.mark.parametrize(
    ("shape", "stacked"),
    [((2, 4, 3, 2), False), ((2, 4, 3), False), ((2, 1, 4, 3, 2), True), ((2, 1, 4, 3), True)],
    ids=["channels", "channels-short-of-the-grid", "concat-stack", "concat-stack-short-of-the-grid"],
)
def test_a_fold_over_a_case_s_channels_leaves_one_channel(
    fold: Sum | MergeLabels, shape: tuple[int, ...], stacked: bool
) -> None:
    """Over a volume's channels the fold keeps the axis, one channel, as ``transform_shape`` plans, whatever axes a
    ``Squeeze`` took from it; over the stack a ``Concat`` reduction left, which the predictor marks, it takes the
    stack's axis away and the channel of its copies stays."""
    attribute = _attr([3, 4], stacked)
    attribute["Origin"] = np.zeros(3)
    attribute["Spacing"] = np.ones(3)
    attribute["Direction"] = np.eye(3).reshape(-1)
    folded = fold("case", torch.ones(shape, dtype=torch.uint8), attribute).shape
    assert folded == (shape[1:] if stacked else (1, *shape[1:]))
    assert fold.output_channels(shape[0]) == 1


def test_merge_labels_refuses_fewer_counts_than_label_maps() -> None:
    """Three label maps and one count: the third model's offset cannot be known."""
    tensor = torch.tensor([[0], [0], [2]], dtype=torch.long)
    with pytest.raises(TransformError, match=r"1 model counts in .* for 3 label maps"):
        MergeLabels()("case", tensor, _attr([3]))
