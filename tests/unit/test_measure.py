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

"""Tests for the criteria in ``konfai.metric.measure`` (Dice, SSIM, Variance,
PerceptualLoss plumbing, and optional-dependency errors)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from konfai.metric.measure import (
    MAE,
    MSE,
    SSIM,
    CriterionResult,
    Dice,
    FocalLoss,
    GradientImages,
    Gram,
    KLDivergence,
    LabelledValues,
    PerceptualLoss,
    Variance,
)
from konfai.metric.measure.base import _require_optional
from konfai.models.python.generation.vae import LinearVAE
from konfai.network.network import CriterionsAttr, ModuleArgsDict
from konfai.utils.errors import MeasureError


def _one_hot(target: torch.Tensor, nb_channels: int) -> torch.Tensor:
    output = torch.zeros(1, nb_channels, *target.shape[2:])
    for label in range(nb_channels):
        output[0, label] = (target[0, 0] == label).float()
    return output


def _per_label(value) -> dict:
    """A criterion's per-label report as a dict: the soft Dice route reports a LabelledValues pair
    read lazily; the hard route (and combine_metric) reports a plain dict."""
    if isinstance(value, LabelledValues):
        return dict(zip(value.labels, value.values.tolist(), strict=True))
    return value


def _scores(criterion, *args):
    """(loss, per-label dict) of one forward, whatever pair shape the route reports."""
    loss, value = criterion(*args)[:2]
    return loss, _per_label(value)


class TestFocalLoss:
    def test_does_not_cross_pair_samples_for_batch_greater_than_one(self):
        # The alpha weighting must stay per-voxel: the per-element loss shape must match the gathered
        # log-prob shape [B, 1, *spatial], NOT broadcast to a [B, B, *spatial] cross-product between
        # samples (a spurious unsqueeze corrupts any batch > 1).
        import torch.nn.functional as F

        torch.manual_seed(0)
        batch, num_classes, height, width = 2, 3, 4, 4
        output = torch.randn(batch, num_classes, height, width)
        target = torch.randint(0, num_classes, (batch, 1, height, width)).float()

        focal = FocalLoss(alpha=[0.5, 2.0, 0.5], reduction="none")
        loss = focal(output, target)
        assert tuple(loss.shape[:2]) == (batch, 1)  # not (batch, batch)

        # Value equals the correct per-voxel reference.
        tgt = target.long()
        log_pt = F.log_softmax(output, dim=1).gather(1, tgt)
        pt = torch.exp(F.log_softmax(output, dim=1)).gather(1, tgt)
        at = focal.alpha[tgt]
        reference = -at * ((1 - pt) ** focal.gamma) * log_pt
        assert torch.allclose(loss, reference)


@pytest.mark.parametrize("criterion", ["Dice", "FocalLoss"])
def test_a_criterion_accepts_the_integer_label_map_a_segmentation_target_is(criterion: str) -> None:
    """A segmentation target comes off disk as integer labels, not as floats.

    Both criteria resample the target onto the output grid, and nearest-neighbour interpolation has
    no integer kernel, so the dtype the dataset actually produces reached torch as an unsupported
    one. Every other test here hands a float, which is why the training path was the first to meet it.
    """
    output = torch.rand(1, 3, 8, 8)
    target = torch.randint(0, 3, (1, 1, 8, 8))
    assert target.dtype is torch.int64

    loss = Dice()(output, target)[0] if criterion == "Dice" else FocalLoss()(output, target)

    assert torch.isfinite(loss).all()


def test_the_lowest_label_of_a_pair_of_maps_is_the_lowest_of_both() -> None:
    """``bincount`` takes no negative index, so the bins are offset by the smallest label ANY map
    holds: reducing each map's own minimum must keep the smaller of the two."""
    predicted = torch.tensor([[[-1, 0, 2]]])
    reference = torch.tensor([[[-3, 0, 2]]])

    (_, _), offset, nan_bin, _ = Dice._bins([predicted, reference], None)

    assert (offset, nan_bin) == (-3, 0)
    assert Dice._bins([reference, predicted], None)[1] == -3


class TestOnGrid:
    def test_a_target_on_the_output_grid_is_handed_back_as_is(self):
        # No resample on the output's own grid: the integer label map keeps its dtype and its storage,
        # where the unconditional float resample cost 3.7 s of copy plus float `unique` at 512^3.
        output = torch.zeros(1, 3, 6, 5)
        target = torch.randint(0, 3, (1, 1, 6, 5)).to(torch.uint8)

        assert Dice.on_grid(output, target) is target

    def test_a_target_on_another_grid_is_resampled_nearest(self):
        output = torch.zeros(1, 3, 6, 4)
        target = torch.tensor([[[[1, 2], [3, 4]]]], dtype=torch.uint8)

        resampled = Dice.on_grid(output, target)

        assert tuple(resampled.shape) == (1, 1, 6, 4)
        assert set(resampled.unique().tolist()) == {1, 2, 3, 4}  # picked, never blended
        assert torch.equal(resampled, F.interpolate(target.float(), (6, 4), mode="nearest"))

    def test_focal_loss_takes_the_integer_target_on_its_own_grid(self):
        output = torch.randn(1, 3, 4, 4)
        target = torch.randint(0, 3, (1, 1, 4, 4)).to(torch.uint8)

        loss = FocalLoss(alpha=[0.5, 2.0, 0.5])(output, target)

        assert torch.isfinite(loss)
        assert loss.item() == pytest.approx(FocalLoss(alpha=[0.5, 2.0, 0.5])(output, target.float()).item())


class TestDice:
    def test_loss_averages_over_present_labels_only(self):
        """A perfect prediction must give a loss of 0 even when some requested labels are absent."""
        target = torch.zeros(1, 1, 4, 4)
        target[0, 0, 0, :] = 1
        target[0, 0, 1, :] = 2
        output = _one_hot(target, 4)

        loss, per_label = _scores(Dice(labels=[1, 2, 3]), output, target)

        # Labels 1 and 2 are perfectly predicted (Dice = 1), label 3 is absent:
        # mean Dice = (1 + 1) / 2 = 1, hence loss = 1 - 1 = 0.
        assert loss.item() == pytest.approx(0.0, abs=1e-6)
        assert per_label[1] == pytest.approx(1.0, abs=1e-6)
        assert per_label[2] == pytest.approx(1.0, abs=1e-6)
        assert np.isnan(per_label[3])

    def test_loss_is_zero_when_no_requested_label_is_present(self):
        target = torch.zeros(1, 1, 4, 4)
        target[0, 0, 0, :] = 1
        output = _one_hot(target, 6)

        loss, per_label = _scores(Dice(labels=[5]), output, target)

        assert loss.item() == 0.0
        assert np.isnan(per_label[5])

    def test_default_labels_exclude_background(self):
        """With ``labels=None`` the per-case mean must not include the background (label 0)."""
        target = torch.zeros(1, 1, 4, 4)
        target[0, 0, 0, :] = 1  # 4 foreground voxels
        output = torch.zeros(1, 1, 4, 4, dtype=torch.uint8)
        output[0, 0, 0, :2] = 1  # 2 of them predicted

        loss, per_label = _scores(Dice(labels=None), output, target)

        # Dice(label 1) = 2 * 2 / (2 + 4) = 2/3; the background Dice (24/26)
        # must not enter the average.
        assert set(per_label) == {1}
        assert per_label[1] == pytest.approx(2 / 3, abs=1e-5)
        assert loss.item() == pytest.approx(1 / 3, abs=1e-5)

    def test_default_labels_support_multichannel_output(self):
        target = torch.zeros(1, 1, 4, 4)
        target[0, 0, 0, :] = 1
        target[0, 0, 1, :] = 2
        output = _one_hot(target, 3)

        loss, per_label = _scores(Dice(labels=None), output, target)

        assert set(per_label) == {1, 2}
        assert loss.item() == pytest.approx(0.0, abs=1e-6)

    def test_mask_preserves_float_probabilities(self):
        """Masking must not quantize a probability map."""
        target = torch.zeros(1, 1, 2, 2)
        target[0, 0, 0, :] = 1
        output = torch.empty(1, 2, 2, 2)
        output[0, 1] = torch.tensor([[0.9, 0.9], [0.1, 0.1]])
        output[0, 0] = 1 - output[0, 1]
        mask = torch.ones(1, 1, 2, 2)

        loss, per_label = _scores(Dice(labels=[1]), output, target, mask)

        # Soft Dice(label 1) = 2 * (0.9 + 0.9) / ((0.9 + 0.9 + 0.1 + 0.1) + 2) = 0.9.
        assert per_label[1] == pytest.approx(0.9, abs=1e-5)
        assert loss.item() == pytest.approx(0.1, abs=1e-5)

    def test_mask_restricts_the_computation(self):
        target = torch.zeros(1, 1, 2, 2)
        target[0, 0, 0, :] = 1
        output = torch.zeros(1, 1, 2, 2, dtype=torch.uint8)
        output[0, 0, 0, 0] = 1  # correct
        output[0, 0, 1, 0] = 1  # wrong, but masked out
        mask = torch.zeros(1, 1, 2, 2)
        mask[0, 0, :, 0] = 1  # first column only

        _, per_label = _scores(Dice(labels=[1]), output, target, mask)

        # Inside the mask: prediction {(0,0),(1,0)}, target {(0,0)} ->
        # Dice = 2 * 1 / (2 + 1) = 2/3.
        assert per_label[1] == pytest.approx(2 / 3, abs=1e-5)


def _dice_per_label_oracle(labels, output, target, mask=None):
    """The per-label spelling Dice was scored with before the batched one: one float expansion and
    two sums per label, kept here as the oracle both routes are pinned against."""
    if mask is not None:
        mask = torch.where(mask == 1, 1, 0)
        output, target = output * mask.to(output.dtype), target * mask.to(target.dtype)
    result = {}
    loss = torch.tensor(0, dtype=torch.float32)
    if labels is None:
        labels = [int(label) for label in torch.unique(target) if int(label) != 0]
    count = 0
    for label in labels:
        tp = (target == label).float()
        if tp.any().item():
            pp = (output[:, label].unsqueeze(1) if output.shape[1] > 1 else (output == label)).float()
            dice = (2.0 * (pp * tp).sum() + 1e-6) / (pp.sum() + tp.sum() + 1e-6)
            loss += dice
            count += 1
            result[label] = dice.item()
        else:
            result[label] = np.nan
    return (1 - loss / count if count else loss), result


def _assert_same_scores(got, expected, abs_tol):
    got_labels = _per_label(got[1])
    assert set(got_labels) == set(expected[1])
    for label, value in expected[1].items():
        if np.isnan(value):
            assert np.isnan(got_labels[label])
        else:
            assert got_labels[label] == pytest.approx(value, abs=abs_tol)
    assert got[0].item() == pytest.approx(expected[0].item(), abs=abs_tol)


class TestDiceConfusionMatrix:
    """Hard labels are scored from one confusion matrix; the per-label oracle above pins the values."""

    @staticmethod
    def _pair(structured: bool, dtype: torch.dtype):
        rng = np.random.default_rng(7)
        shape = (1, 1, 12, 13, 11)
        if structured:
            grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in shape[2:]], indexing="ij"))
            target = np.clip((np.sqrt((grid**2).sum(0)) * 6).astype(np.int64), 0, 5)[None, None]
            flips = rng.random(shape) < 0.15
            output = np.where(flips, rng.integers(0, 6, size=shape), target)
        else:
            target = rng.integers(0, 6, size=shape)
            output = rng.integers(0, 6, size=shape)
        # Label 4 never predicted, label 5 never in the reference, label 9 in neither.
        output[output == 4] = 0
        target[target == 5] = 0
        return torch.tensor(output).to(dtype), torch.tensor(target).to(dtype)

    @pytest.mark.parametrize("labels", [None, [1, 2, 3], [-1, 2]])
    def test_a_negative_label_and_a_nan_voxel_score_as_the_oracle_scores_them(self, labels):
        """``bincount`` takes no negative index and no NaN: a label of -1 (an ignore convention) is
        a label like any other, a NaN voxel is no label, as the per-label ``==`` always read them."""
        output, target = self._pair(True, torch.int16)
        output[output == 2] = -1
        target[target == 3] = -1
        _assert_same_scores(Dice(labels=labels)(output, target), _dice_per_label_oracle(labels, output, target), 1e-6)

        output, target = self._pair(True, torch.float32)
        output[output == 1] = float("nan")
        target[target == 2] = float("nan")
        # The oracle's own label discovery is torch.unique, which hands it the NaN: told the labels.
        held = labels or sorted(int(v) for v in torch.unique(target[~target.isnan()]).tolist() if v != 0)
        _assert_same_scores(Dice(labels=labels)(output, target), _dice_per_label_oracle(held, output, target), 1e-6)

    @pytest.mark.parametrize("structured", [False, True])
    @pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
    @pytest.mark.parametrize("labels", [None, [1, 2, 3, 4, 5, 9]])
    @pytest.mark.parametrize("masked", [False, True])
    def test_matches_the_per_label_oracle(self, structured, dtype, labels, masked):
        output, target = self._pair(structured, dtype)
        mask = (torch.rand(output.shape) > 0.3).to(torch.uint8) if masked else None
        args = (output, target, mask) if masked else (output, target)

        got = Dice(labels=labels)(*args)
        expected = _dice_per_label_oracle(labels, output, target, mask)

        # Exact integer counts against float32 sums: the 1e-6 smooth term is the only rounding left.
        _assert_same_scores(got, expected, abs_tol=1e-6)
        if labels is not None:
            assert np.isnan(got[1][9]) and np.isnan(got[1][5])  # absent from the reference
            reference = int(((target == 4) & (mask == 1)).sum()) if masked else int((target == 4).sum())
            assert got[1][4] == pytest.approx(1e-6 / (reference + 1e-6), abs=1e-9)  # never predicted

    @pytest.mark.parametrize("seed", range(4))
    def test_soft_path_matches_the_oracle_to_the_last_float32_bits(self, seed):
        """One reduction per label over the whole batch instead of a sum accumulated label by
        label: the reduction order moves, the values do not beyond float32 rounding (measured
        max |diff| 6e-8 on the loss over these seeds, 7.5e-9 per label)."""
        torch.manual_seed(seed)
        output = torch.softmax(torch.randn(2, 5, 6, 7, 5), dim=1)
        target = torch.randint(0, 5, (2, 1, 6, 7, 5))
        target[target == 3] = 0

        for labels in (None, [1, 2, 3, 4]):
            got = Dice(labels=labels)(output, target)
            expected = _dice_per_label_oracle(labels, output, target)
            _assert_same_scores(got, expected, abs_tol=1e-7)

    def test_soft_path_keeps_the_gradient_the_per_label_oracle_gives(self):
        torch.manual_seed(11)
        probabilities = torch.softmax(torch.randn(2, 6, 5, 5), dim=1)
        target = torch.randint(0, 6, (2, 1, 5, 5))

        gradients = []
        for score in (lambda o, t: Dice()(o, t), lambda o, t: _dice_per_label_oracle(None, o, t)):
            output = probabilities.clone().requires_grad_(True)
            gradients.append(torch.autograd.grad(score(output, target)[0], output)[0])

        assert torch.isfinite(gradients[0]).all()
        assert (gradients[0] - gradients[1]).abs().max() < 1e-7 * gradients[1].abs().max()

    def test_soft_loss_refuses_a_reference_label_the_probability_map_has_no_channel(self):
        """The channels are gathered in one slice: an out-of-range label would be a device-side
        assert on CUDA, so it is refused on the spot."""
        output = torch.softmax(torch.randn(1, 3, 4, 4), dim=1)
        target = torch.full((1, 1, 4, 4), 7)

        with pytest.raises(MeasureError, match="no channel for"):
            Dice()(output, target)
        for metric in (Dice(), Dice(labels=[1, 7])):  # patch by patch too, where it was left out of the mean
            with pytest.raises(MeasureError, match="no channel for"):
                metric.partial_metric(output, target)

    def test_soft_loss_of_a_reference_holding_no_label_scores_nothing(self):
        output = torch.softmax(torch.randn(1, 3, 4, 4), dim=1)
        target = torch.zeros(1, 1, 4, 4, dtype=torch.int64)

        loss, per_label = _scores(Dice(), output, target)
        assert loss.item() == 0.0 and per_label == {}
        assert np.isnan(_per_label(Dice(labels=[1, 2])(output, target)[1])[2])

    def test_streamed_sums_carry_the_predicted_mass_of_a_label_the_patch_reference_lacks(self):
        # labels=None: a patch predicting label 2 where its reference has none must still count
        # that mass in the whole-case ratio; a state built from the patch's own label set dropped it.
        target = torch.zeros(1, 1, 4, 4, dtype=torch.uint8)
        target[..., :2, :] = 2  # label 2 in the first half only
        output = torch.full((1, 1, 4, 4), 2, dtype=torch.uint8)  # predicted everywhere
        metric = Dice(labels=None)

        whole = metric(output, target)
        states = [metric.partial_metric(output[..., :2, :], target[..., :2, :])]
        states.append(metric.partial_metric(output[..., 2:, :], target[..., 2:, :]))
        combined = metric.combine_metric(states)

        assert _per_label(whole[1])[2] == pytest.approx(2 * 8 / (16 + 8), abs=1e-6)
        assert combined[1][2] == pytest.approx(_per_label(whole[1])[2], abs=1e-9)
        assert set(combined[1]) == {2}  # a label no reference holds is not reported

    @pytest.mark.parametrize("soft", [False, True])
    def test_combine_reproduces_the_oracle_from_the_same_patches(self, soft):
        torch.manual_seed(5)
        if soft:
            output = torch.softmax(torch.randn(1, 6, 8, 9, 7), dim=1)
        else:
            output = torch.randint(0, 6, (1, 1, 8, 9, 7)).to(torch.uint8)
        target = torch.randint(0, 6, (1, 1, 8, 9, 7)).to(torch.uint8)
        target[target == 5] = 0
        for labels in (None, [1, 2, 5, 9]):
            metric = Dice(labels=labels)
            states = [
                metric.partial_metric(output[..., z : z + 3, :, :], target[..., z : z + 3, :, :]) for z in (0, 3, 6)
            ]
            _assert_same_scores(metric.combine_metric(states), _dice_per_label_oracle(labels, output, target), 1e-6)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="counts CUDA synchronisations")
    def test_syncs_do_not_grow_with_the_label_count(self):
        import warnings

        output = torch.softmax(torch.randn(1, 41, 8, 8, 8, device="cuda"), dim=1)
        target = torch.randint(0, 41, (1, 1, 8, 8, 8), device="cuda").to(torch.uint8)
        hard = torch.randint(0, 41, (1, 1, 8, 8, 8), device="cuda").to(torch.uint8)
        counts = {}
        torch.cuda.set_sync_debug_mode("warn")
        try:
            for name, args in (("soft", (output, target)), ("hard", (hard, target))):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    Dice()(*args)
                    Dice().partial_metric(*args)
                counts[name] = len(caught)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        # forward + partial_metric: bincount (one sync each) and one .tolist() each, never one per label;
        # the soft route adds its first call's range check, one sync per criterion.
        assert counts["soft"] <= 10 and counts["hard"] <= 12, counts


class TestSaveMaps:
    """A SaveMap metric reads its scalar and its map off one difference buffer; the two-pass
    spellings they replace are the oracles."""

    @staticmethod
    def _mae_oracle(reduction, output, target, mask=None):
        from konfai.metric.measure import MAE

        args = (output, target) if mask is None else (output, target, mask)
        loss, value = MAE(reduction)(*args)
        if mask is None:
            map_ = torch.nn.L1Loss(reduction="none")(output.float(), target.float())
        else:
            mask64 = torch.where(mask == 1, 1, 0)
            map_ = torch.nn.L1Loss(reduction="none")(output.float() * mask64, target.float() * mask64)
        return loss, value, map_.to(output.dtype).cpu()

    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    @pytest.mark.parametrize("masked", [False, True])
    @pytest.mark.parametrize("batch", [1, 2])
    def test_mae_scalar_and_map_are_bit_identical_to_the_two_pass_spelling(self, reduction, masked, batch):
        from konfai.metric.measure import MAESaveMap

        torch.manual_seed(11)
        output = torch.rand(batch, 2, 7, 6, 5) * 4000 - 1000
        target = output + torch.randn(batch, 2, 7, 6, 5) * 100
        mask = (torch.rand(batch, 1, 7, 6, 5) > 0.4).to(torch.uint8) if masked else None
        args = (output, target, mask) if masked else (output, target)

        loss, value, map_ = MAESaveMap(reduction)(*args)
        expected_loss, expected_value, expected_map = self._mae_oracle(reduction, output, target, mask)

        assert value == expected_value
        assert loss.item() == expected_loss.item()
        assert torch.equal(map_, expected_map)
        assert torch.equal(MAESaveMap(reduction).partial_map(*args), expected_map)

    @pytest.mark.parametrize("metric", [MAE("mean"), MSE("mean")])
    def test_a_nan_outside_the_mask_counts_for_nothing_whole_or_by_patches(self, metric):
        output, target = torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4)
        mask = torch.ones(1, 1, 4, 4, dtype=torch.uint8)
        output[..., 0, :], mask[..., 0, :] = float("nan"), 0

        _, value = metric(output, target, mask)
        _, streamed = metric.combine_metric([metric.partial_metric(output, target, mask)])

        assert float(value) == pytest.approx(streamed) and np.isfinite(streamed)

    @pytest.mark.parametrize("image_masked", [False, True])
    def test_a_nan_outside_the_mask_reaches_neither_the_loss_nor_its_gradient(self, image_masked):
        from konfai.metric.measure.base import MaskedLoss

        metric = MaskedLoss(torch.nn.functional.mse_loss, True) if image_masked else MSE()
        output, target = torch.rand(1, 1, 4, 4, requires_grad=True), torch.rand(1, 1, 4, 4)
        mask = torch.ones(1, 1, 4, 4, dtype=torch.uint8)
        target[..., 0, :], mask[..., 0, :] = float("nan"), 0

        loss, _ = metric(output, target, mask)
        loss.backward()

        assert torch.isfinite(loss) and torch.isfinite(output.grad).all()

    def test_the_mae_map_is_zero_outside_the_mask_whatever_lies_there(self):
        from konfai.metric.measure import MAESaveMap

        target, mask = torch.rand(1, 1, 4, 4), torch.ones(1, 1, 4, 4, dtype=torch.uint8)
        target[..., 0, :], mask[..., 0, :] = float("nan"), 0
        assert (MAESaveMap().partial_map(torch.rand(1, 1, 4, 4), target, mask)[..., 0, :] == 0).all()

    def test_mae_with_an_empty_mask_is_nan_and_its_map_zero(self):
        from konfai.metric.measure import MAESaveMap

        output, target = torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4)
        mask = torch.zeros(1, 1, 4, 4, dtype=torch.uint8)

        _, value, map_ = MAESaveMap()(output, target, mask)

        assert np.isnan(float(value))
        assert torch.equal(map_, torch.zeros(1, 1, 4, 4))

    def test_dice_map_of_uint8_labels_does_not_wrap(self):
        # |0 - 3| on uint8 labels is 3; the unmasked `output - target` wrapped to 253, and only the
        # masked path's accidental int64 promotion got it right.
        from konfai.metric.measure import DiceSaveMap

        output = torch.tensor([[[[0, 3, 2]]]], dtype=torch.uint8)
        target = torch.tensor([[[[3, 0, 2]]]], dtype=torch.uint8)

        _, _, map_ = DiceSaveMap()(output, target)

        assert map_.dtype == torch.uint8
        assert map_.tolist() == [[[[3, 3, 0]]]]

        # Labels 2 and 1026 are 1024 apart: 255, not the 0 of a match that a wrap wrote.
        far = DiceSaveMap().partial_map(torch.tensor([[[[2, 1]]]]), torch.tensor([[[[1026, 256]]]]))
        assert far.tolist() == [[[[255, 255]]]]

    @pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
    def test_dice_masked_map_is_bit_identical_to_the_promoted_spelling(self, dtype):
        from konfai.metric.measure import DiceSaveMap

        torch.manual_seed(2)
        output = torch.randint(0, 6, (1, 1, 6, 7, 5)).to(dtype)
        target = torch.randint(0, 6, (1, 1, 6, 7, 5)).to(dtype)
        mask = (torch.rand(1, 1, 6, 7, 5) > 0.3).to(torch.uint8)
        mask64 = torch.where(mask == 1, 1, 0)
        expected = torch.nn.L1Loss(reduction="none")(output * mask64, target * mask64).to(torch.uint8)

        _, _, map_ = DiceSaveMap()(output, target, mask)

        assert torch.equal(map_, expected)
        assert torch.equal(DiceSaveMap().partial_map(output, target, mask), expected)


class TestSSIM:
    dynamic_range = 4.0

    @staticmethod
    def _volumes() -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(0)
        x = torch.tensor(rng.normal(size=(1, 1, 16, 16, 16)), dtype=torch.float32)
        y = x.clone()
        # Keep the first slice identical so a slice-0-only computation would return 1.0.
        y[0, 0, 1:] += 0.5 * torch.tensor(rng.normal(size=(15, 16, 16)), dtype=torch.float32)
        return x, y

    @staticmethod
    def _expected(x: torch.Tensor, y: torch.Tensor, dynamic_range: float) -> float:
        structural_similarity = pytest.importorskip("skimage.metrics").structural_similarity
        return float(structural_similarity(x[0, 0].numpy(), y[0, 0].numpy(), data_range=dynamic_range))

    def test_without_mask_returns_volume_ssim(self):
        pytest.importorskip("skimage.metrics")
        x, y = self._volumes()
        expected = self._expected(x, y, self.dynamic_range)

        loss, value = SSIM(dynamic_range=self.dynamic_range)(x, y)

        assert isinstance(loss, torch.Tensor)
        assert value == pytest.approx(expected, abs=1e-5)

    def test_with_mask_covers_the_whole_volume(self):
        pytest.importorskip("skimage.metrics")
        x, y = self._volumes()
        expected = self._expected(x, y, self.dynamic_range)
        assert expected < 0.99
        mask = torch.ones(1, 1, 16, 16, 16)

        _, value = SSIM(dynamic_range=self.dynamic_range)(x, y, mask)

        assert value == pytest.approx(expected, abs=1e-5)

    def test_identical_volumes_give_one(self):
        x, _ = self._volumes()

        _, value = SSIM(dynamic_range=self.dynamic_range)(x, x.clone())

        assert value == pytest.approx(1.0, abs=1e-6)

    # . The torch port against skimage, its oracle ----------------------------------------------
    # skimage filters in float32 and means in float64; the port does the same, so the two agree to
    # a few 1e-8 relative (measured max 4e-8 on 64x72x80 and 256^3 inputs): pinned at 1e-6 absolute.

    @staticmethod
    def _pair(kind: str, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(0)
        grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij"))
        if kind == "random":
            x = rng.normal(size=shape).astype(np.float32) * 500
            y = x + rng.normal(size=shape).astype(np.float32) * 100
        elif kind == "smooth":
            x = (np.sin(4 * grid[0]) * np.cos(3 * grid[1]) * 1000).astype(np.float32)
            y = (x * 0.9 + 50 * np.cos(5 * grid[-1])).astype(np.float32)
        elif kind == "masked":  # zeros outside a ball, what a body mask leaves
            inside = (grid**2).sum(0) < 0.7
            x = (rng.normal(size=shape).astype(np.float32) * 500) * inside
            y = (x + rng.normal(size=shape).astype(np.float32) * 100) * inside
        elif (
            kind == "offset"
        ):  # a constant 1000 against the same with a 5 HU step: the variance is nothing beside the mean
            x = np.full(shape, 1000.0, dtype=np.float32)
            y = x.copy()
            y[tuple(slice(s // 2, None) for s in shape)] += 5.0
        else:  # a CT-like field: a large mean, a little noise
            x = (2500.0 + np.sin(4 * grid[0]) * 30 + rng.normal(size=shape) * 50).astype(np.float32)
            y = (x + rng.normal(size=shape) * 20).astype(np.float32)
        return x, y

    @pytest.mark.parametrize("kind", ["random", "smooth", "masked", "offset", "hu"])
    @pytest.mark.parametrize("shape", [(24, 27, 21), (40, 33)])
    def test_matches_skimage(self, kind, shape):
        structural_similarity = pytest.importorskip("skimage.metrics").structural_similarity
        x, y = self._pair(kind, shape)
        expected = float(structural_similarity(x.astype(np.float64), y.astype(np.float64), data_range=4095.0))

        _, value = SSIM(dynamic_range=4095.0)(torch.tensor(x)[None, None], torch.tensor(y)[None, None])

        assert value == pytest.approx(expected, abs=1e-6)

    def test_channels_are_averaged_as_channel_axis_zero(self):
        structural_similarity = pytest.importorskip("skimage.metrics").structural_similarity
        x, y = self._pair("random", (3, 20, 22, 19))
        expected = float(
            structural_similarity(x.astype(np.float64), y.astype(np.float64), data_range=4095.0, channel_axis=0)
        )

        _, value = SSIM(dynamic_range=4095.0)(torch.tensor(x)[None], torch.tensor(y)[None])

        assert value == pytest.approx(expected, abs=1e-6)

    def test_a_mask_scores_its_own_voxels_as_synthrad_does(self):
        # SynthRAD's masked SSIM: both volumes set to 0 outside the mask, skimage's map averaged over
        # the mask's voxels of the cropped extent (``crop(ssim_map, 3)[crop(mask, 3)].mean()``).
        metrics = pytest.importorskip("skimage.metrics")
        crop = pytest.importorskip("skimage.util").crop
        x, y = self._pair("random", (18, 21, 17))
        mask = (np.random.default_rng(1).random(x.shape) > 0.4).astype(np.uint8)
        _, ssim_map = metrics.structural_similarity(x * mask, y * mask, data_range=4095.0, full=True)
        expected = float(crop(ssim_map, 3)[crop(mask, 3).astype(bool)].mean(dtype=np.float64))

        _, value = SSIM(dynamic_range=4095.0)(
            torch.tensor(x)[None, None], torch.tensor(y)[None, None], torch.tensor(mask)[None, None]
        )

        assert value == pytest.approx(expected, abs=1e-6)

    def test_an_item_masked_on_its_border_alone_is_skipped_by_the_metric_the_loss_and_the_stream(self):
        # The map is cropped by three voxels: a mask that lives there scores nothing, and must not count as 0.
        x1, y1 = self._pair("random", (12, 14, 13))
        x2, y2 = self._pair("smooth", (12, 14, 13))
        x = torch.tensor(np.stack([x1, x2]))[:, None]
        y = torch.tensor(np.stack([y1, y2]))[:, None]
        mask = torch.ones(2, 1, 12, 14, 13, dtype=torch.uint8)
        mask[1] = 0
        mask[1, 0, :2] = 1  # the second item: its first two planes only
        metric = SSIM(dynamic_range=4095.0)
        first = metric(x[:1], y[:1])[1]

        _, value = metric(x, y, mask)
        loss_form = SSIM(dynamic_range=4095.0)
        loss_form.as_loss = True
        loss, kept = loss_form(x.requires_grad_(), y, mask)
        _, streamed = metric.combine_metric([metric.partial_metric(x.detach(), y, mask)])

        assert value == pytest.approx(first, abs=1e-12) == pytest.approx(float(kept), abs=1e-6)
        assert streamed == pytest.approx(first, abs=1e-12) and float(loss) == pytest.approx(1 - first, abs=1e-6)

    def test_batch_items_are_averaged_and_an_empty_mask_item_skipped(self):
        x1, y1 = self._pair("random", (12, 14, 13))
        x2, y2 = self._pair("smooth", (12, 14, 13))
        x = torch.tensor(np.stack([x1, x2]))[:, None]
        y = torch.tensor(np.stack([y1, y2]))[:, None]
        metric = SSIM(dynamic_range=4095.0)
        first = metric(x[:1], y[:1])[1]
        second = metric(x[1:], y[1:])[1]

        _, both = metric(x, y)
        mask = torch.ones(2, 1, 12, 14, 13, dtype=torch.uint8)
        mask[1] = 0
        _, first_only = metric(x, y, mask)
        _, none = metric(x, y, torch.zeros_like(mask))

        assert both == pytest.approx((first + second) / 2, abs=1e-12)
        assert first_only == pytest.approx(first, abs=1e-12)
        assert np.isnan(none)

    def test_slabs_reproduce_the_one_shot_map(self):
        # The slab cut is a memory bound, not a value: every slab size gives the same map sum.
        x, y = self._pair("random", (30, 16, 15))
        xt, yt = torch.tensor(x)[None], torch.tensor(y)[None]
        whole = SSIM._ssim(xt, yt, None, 4095.0)
        original = SSIM.slab_bytes
        try:
            for slab_bytes in (1, 16 * 15 * 4 * 9, 16 * 15 * 4 * 13):
                SSIM.slab_bytes = slab_bytes
                assert SSIM._ssim(xt, yt, None, 4095.0) == pytest.approx(whole, rel=1e-7)
        finally:
            SSIM.slab_bytes = original

    def test_an_extent_below_the_window_is_refused(self):
        with pytest.raises(MeasureError, match="7-pixel window"):
            SSIM(dynamic_range=1.0)(torch.rand(1, 1, 6, 9, 9), torch.rand(1, 1, 6, 9, 9))

    @pytest.mark.parametrize("masked", [False, True])
    def test_as_a_loss_it_minimises_one_minus_the_metric(self, masked):
        x, y = self._pair("masked" if masked else "random", (14, 13, 12))
        output = torch.tensor(np.stack([x, x[::-1].copy()]))[:, None]
        target = torch.tensor(np.stack([y, y]))[:, None]
        mask = [torch.ones_like(target, dtype=torch.uint8)] if masked else []
        if masked:
            mask[0][1] = 0  # an empty item is skipped, as the metric skips it
            mask[0][0, :, :4] = 0
        metric = SSIM(dynamic_range=4095.0)(output, target, *mask)[1]
        loss_form = SSIM(dynamic_range=4095.0)
        loss_form.as_loss = True

        loss, value = loss_form(output.requires_grad_(), target, *mask)

        assert loss.requires_grad
        assert float(value) == pytest.approx(metric, abs=1e-12)
        assert float(loss.detach()) == pytest.approx(1 - metric, abs=1e-6)

    def test_the_loss_gradient_is_the_derivative_of_the_ssim(self):
        torch.manual_seed(0)
        target = torch.rand(1, 8, 8, 9, dtype=torch.float64)
        mask = torch.rand(1, 8, 8, 9) > 0.3
        output = (target + 0.1 * torch.randn_like(target)).requires_grad_()

        assert torch.autograd.gradcheck(lambda o: SSIM._differentiable_ssim(o, target, mask, 2.0), (output,))


class TestVariance:
    def test_single_channel_reports_zero(self):
        """A single sample along the reduced axis must give 0, not NaN."""
        output = torch.arange(16.0).reshape(1, 1, 4, 4)

        variance, value = Variance()(output)

        assert not torch.isnan(variance)
        assert variance.item() == pytest.approx(0.0)
        assert float(value) == pytest.approx(0.0)

    def test_multi_channel_uses_unbiased_variance(self):
        """With several samples the unbiased (N-1) variance is averaged."""
        output = torch.tensor([1.0, 3.0]).reshape(1, 2, 1, 1)

        variance, value = Variance()(output)

        # Unbiased var of [1, 3] = ((1-2)^2 + (3-2)^2) / (2 - 1) = 2.0.
        assert variance.item() == pytest.approx(2.0)
        assert float(value) == pytest.approx(2.0)

    def test_value_is_a_detached_tensor_read_lazily(self):
        """The reported value defers its host readout: a 0-d detached tensor, never an eager
        ``.item()`` that drains the CUDA queue mid-forward."""
        output = torch.tensor([1.0, 3.0], requires_grad=True).reshape(1, 2, 1, 1)

        _, value = Variance()(output)

        assert isinstance(value, torch.Tensor) and not value.requires_grad


def test_perceptual_loss_forward_unpacks_targets() -> None:
    # forward(output, *targets) must hand each target to _compute(output, *targets) as its own
    # positional tensor; passing the whole tuple as a single argument hands the
    # preprocessing/feature-extraction path a tuple and crashes.
    # On a CPU tensor, whose device has no index, the feature model is copied and kept on the CPU.
    loss = object.__new__(PerceptualLoss)
    torch.nn.Module.__init__(loss)
    loss.shape = [128, 128, 128]  # len != 2 -> the non-slice branch is taken
    loss.model = ModuleArgsDict()
    loss.model.add_module("Conv", torch.nn.Conv2d(1, 1, 1))
    loss.models = {}

    recorded: dict[str, tuple] = {}

    def fake_compute(output, *targets):
        recorded["targets"] = targets
        return torch.zeros(1)

    loss._compute = fake_compute  # type: ignore[method-assign]

    PerceptualLoss.forward(loss, torch.randn(1, 1, 8, 8), torch.randn(1, 1, 8, 8))

    assert len(recorded["targets"]) == 1
    assert torch.is_tensor(recorded["targets"][0])
    with pytest.raises(MeasureError, match="was handed none"):
        PerceptualLoss.forward(loss, torch.randn(1, 1, 8, 8))


class _PerceptualFeatures(torch.nn.Module):
    """The feature network a PerceptualLoss model loader hands over: one weight, loaded from the
    checkpoint's state dict."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

    def get_name(self) -> str:
        return "Features"

    def load(self, state_dict: dict) -> None:
        self.weight.data.copy_(state_dict["weight"])


class _PerceptualLoader:
    def get_model(self, **_: object) -> _PerceptualFeatures:
        return _PerceptualFeatures()


class _Payload:
    """A pickle that creates a file when it is loaded: the witness of a full unpickle."""

    def __init__(self, witness: str) -> None:
        self.witness = witness

    def __reduce__(self):
        return (open, (self.witness, "w"))


def test_perceptual_loss_loads_a_downloaded_checkpoint_as_weights_only(tmp_path, monkeypatch) -> None:
    # A checkpoint fetched over https is untrusted (safe_torch_load's rule): a full unpickle of it
    # runs whatever code the file carries.
    import pickle
    import shutil

    witness = tmp_path / "unpickled"
    payload = tmp_path / "payload.pt"
    torch.save({"model": _Payload(str(witness))}, payload)
    monkeypatch.setattr(torch.hub, "_hub_dir", str(tmp_path / "hub"))
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda url, dst, *_, **__: shutil.copyfile(payload, dst))
    monkeypatch.setenv("KONFAI_CONFIG_PATH", "Trainer.PerceptualLoss")

    with pytest.raises(Exception) as refused:
        PerceptualLoss(model_loader=_PerceptualLoader(), path_model="https://example.invalid/f.pt", modules={})

    assert not witness.exists(), "the downloaded checkpoint was unpickled in full"
    assert isinstance(refused.value, pickle.UnpicklingError)


def test_missing_metric_dependency_raises_actionable_error():
    """Optional criterion deps must surface an actionable MeasureError, not ImportError."""
    with pytest.raises(MeasureError) as excinfo:
        _require_optional("konfai_definitely_missing_pkg_zzz", criterion="LPIPS", extra="lpips")
    message = str(excinfo.value)
    assert "LPIPS" in message
    assert "konfai[lpips]" in message


class TestImpactRegPCA:
    """The IMPACT registration loss can reduce its deep features to their top-``pca`` principal
    components (itk-impact parity). The basis is fitted on the TARGET features and reused for the
    output, so both feature maps live in the same reduced space before the per-layer distance."""

    @staticmethod
    def _core(pca: int):
        from konfai.metric.measure import IMPACTReg

        core = IMPACTReg.__new__(IMPACTReg)
        torch.nn.Module.__init__(core)
        core.pca = pca
        return core

    def test_project_centres_each_map_by_its_own_channel_means(self):
        torch.manual_seed(0)
        # Distinct per-channel constants: each channel is spatially flat, so per-CHANNEL mean-centring zeros
        # it -> projects to 0. A global/cross-channel mean would leave the per-channel offsets and project to
        # a non-zero value, so this input discriminates the correct centring from that bug.
        const = torch.arange(1.0, 7.0).reshape(1, 6, 1, 1, 1).expand(1, 6, 3, 3, 3).contiguous()
        projected, _ = self._core(2)._pca_project(const, torch.randn(1, 6, 3, 3, 3))
        assert torch.allclose(projected, torch.zeros_like(projected), atol=1e-5)

    def test_project_reduces_both_maps_to_top_k(self):
        core = self._core(2)
        moved, fixed = torch.randn(1, 6, 3, 3, 3), torch.randn(1, 6, 3, 3, 3)
        mp, fp = core._pca_project(moved, fixed)
        assert mp.shape == (1, 2, 3, 3, 3) and fp.shape == (1, 2, 3, 3, 3)
        assert torch.isfinite(mp).all() and torch.isfinite(fp).all()

    def test_project_clamps_k_to_channel_count(self):
        core = self._core(99)  # more components than channels
        moved, fixed = torch.randn(1, 4, 2, 2, 2), torch.randn(1, 4, 2, 2, 2)
        mp, fp = core._pca_project(moved, fixed)
        assert mp.shape[1] == 4 and fp.shape[1] == 4  # k clamped to C

    def test_project_first_component_recovers_dominant_channel(self):
        """Correctness: the basis is the top eigenvector of the TARGET channel-covariance, so with a
        single dominant channel the reduced component is (up to sign) that channel's centred signal."""
        core = self._core(1)
        fixed = torch.zeros(1, 4, 4, 4, 4)
        fixed[0, 0] = torch.randn(4, 4, 4) * 10.0  # channel 0 carries almost all the variance
        fixed[0, 1:] = torch.randn(3, 4, 4, 4) * 0.01
        _mp, fp = core._pca_project(fixed.clone(), fixed)
        proj = fp[0, 0].flatten()
        centred_ch0 = (fixed[0, 0] - fixed[0, 0].mean()).flatten()
        corr = torch.corrcoef(torch.stack([proj, centred_ch0]))[0, 1].abs()
        assert corr > 0.99


def test_accuracy_reports_per_batch_not_a_lifetime_running_fraction() -> None:
    # Accuracy must report the current batch (the logging window means and resets it): accumulating
    # n/corrects on the instance forever blends every epoch and both splits into one fraction. An
    # all-correct batch is 1.0 and a following all-wrong batch is 0.0, not 0.5.
    from konfai.metric.measure import Accuracy

    accuracy = Accuracy()
    logits = torch.tensor([[9.0, 0.0, 0.0], [0.0, 9.0, 0.0]])  # argmax -> [0, 1]

    all_correct = accuracy(logits, torch.tensor([0, 1]))
    all_wrong = accuracy(logits, torch.tensor([1, 0]))

    assert all_correct.item() == pytest.approx(1.0)
    assert all_wrong.item() == pytest.approx(0.0)  # not blended with the previous batch


def test_lpips_preprocessing_follows_input_device() -> None:
    # LPIPS.preprocessing must keep the input's device (the model is moved to it lazily in _loss):
    # a hardcoded .to(0) crashes a CPU-only host and pins every DDP rank to GPU 0.
    from konfai.metric.measure import LPIPS

    out = LPIPS.preprocessing(torch.zeros(1, 1, 8, 8))

    assert out.device == torch.device("cpu")
    assert out.shape == (1, 3, 8, 8)


def test_perceptual_loss_applies_every_loss_to_the_target() -> None:
    # Every configured loss must reach the (single) target layer: zipping the losses against the
    # targets lets the default {Gram, L1Loss} on a single reference silently use only Gram.
    from unittest.mock import MagicMock

    loss = object.__new__(PerceptualLoss)
    loss.preprocessing = lambda tensor: tensor  # type: ignore[method-assign]

    model = MagicMock()
    model.get_layers.return_value = [("L", torch.zeros(1, 1, 2, 2))]
    loss.models = {None: model}

    applied: list[str] = []

    def make_loss(tag: str):
        def loss_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            applied.append(tag)
            return torch.zeros(1)

        return loss_fn

    loss.modules_loss = {"L": {make_loss("gram"): 1.0, make_loss("l1"): 1.0}}

    loss._compute(torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2, 2))

    assert set(applied) == {"gram", "l1"}  # both, not just the first


def test_perceptual_loss_sums_the_weighted_losses_of_the_flattened_layers() -> None:
    from unittest.mock import MagicMock

    torch.manual_seed(0)
    layers = {"L": torch.randn(2, 3, 4, 4), "M": torch.randn(2, 5, 2, 2)}
    references = {name: torch.randn_like(layer) for name, layer in layers.items()}
    model = MagicMock()
    model.get_layers.side_effect = [
        iter([(name, layer, None) for name, layer in kind.items()]) for kind in (layers, references)
    ]
    loss = object.__new__(PerceptualLoss)
    loss.preprocessing = lambda tensor: tensor  # type: ignore[method-assign]
    loss.models = {None: model}
    loss.modules_loss = {"L": {Gram(): 2.0, torch.nn.L1Loss(): 1.0}, "M": {torch.nn.L1Loss(): 0.5}}

    value = loss._compute(torch.zeros(2, 1, 4, 4), torch.zeros(2, 1, 4, 4))

    expected = (
        2.0 * Gram()(layers["L"], references["L"])
        + (layers["L"] - references["L"]).abs().mean()
        + 0.5 * (layers["M"] - references["M"]).abs().mean()
    ) / 2
    torch.testing.assert_close(value, expected.reshape(1))


def test_gram_compares_the_channel_products_of_any_spatial_rank() -> None:
    torch.manual_seed(0)
    output, target = torch.randn(2, 3, 4, 5, 6), torch.randn(2, 3, 4, 4)

    def products(tensor: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bcn,bdn->bcd", tensor.reshape(2, 3, -1), tensor.reshape(2, 3, -1)) / tensor[0].numel()

    torch.testing.assert_close(Gram()(output, target), (products(output) - products(target)).abs().sum())


def test_gram_of_half_precision_features_is_finite() -> None:
    features = torch.full((1, 2, 128, 128), 10.0, dtype=torch.float16)  # autocast's; their product passes 65504
    assert float(Gram()(features, 0 * features)) == pytest.approx(4 * 100 / 2)


@pytest.mark.parametrize("spatial", [(4, 5), (4, 5, 6)])
def test_gradient_images_sums_the_norm_of_each_axis_difference(spatial: tuple[int, ...]) -> None:
    rng = np.random.default_rng(0)
    output, target = rng.random((2, 1, *spatial), np.float32), rng.random((2, 1, *spatial), np.float32)

    def norms(image: np.ndarray) -> float:
        return sum(float(np.linalg.norm(np.diff(image, axis=axis))) for axis in range(2, image.ndim))

    loss = GradientImages()
    assert float(loss(torch.tensor(output), torch.tensor(target))) == pytest.approx(norms(output - target), rel=1e-5)
    assert float(loss(torch.tensor(output), None)) == pytest.approx(norms(output), rel=1e-5)


class _FakeFeatureModel(torch.nn.Module):
    """model(x, nb_layer, stats) -> [x, pooled(x), ...] like an IMPACT TorchScript extractor."""

    def forward(self, x: torch.Tensor, nb_layer: torch.Tensor, stats: torch.Tensor = None) -> list[torch.Tensor]:
        feats = [x.contiguous()]
        while len(feats) < int(nb_layer):
            feats.append(torch.nn.functional.avg_pool2d(feats[-1], 2))
        return feats


class TestMaskedFeatureLoss:
    """The single implementation behind IMPACTReg / IMPACTSynth / SAM_Perceptual."""

    @staticmethod
    def _run(weights, mask=None, patch_shape=None, project=None, x=None, y=None):
        from konfai.metric.measure.impact import _masked_feature_loss

        torch.manual_seed(0)
        x = torch.rand(1, 1, 32, 32) if x is None else x
        y = torch.rand(1, 1, 32, 32) if y is None else y
        triple = lambda t: [t, torch.tensor([len(weights)]), torch.tensor([[0.0, 0.5, 1.0, 0.2]])]  # noqa: E731
        return _masked_feature_loss(
            _FakeFeatureModel(), triple(x), triple(y), weights, torch.nn.L1Loss(), mask, patch_shape, project=project
        )

    def test_zero_weight_skips_the_layer(self):
        loss_one, _ = self._run([0.0, 1.0])
        loss_both, _ = self._run([1.0, 1.0])
        assert loss_one.item() < loss_both.item()

    def test_unmasked_equals_weighted_layer_sum(self):
        torch.manual_seed(0)
        x, y = torch.rand(1, 1, 32, 32), torch.rand(1, 1, 32, 32)
        loss, true_nb = self._run([0.5, 2.0], x=x, y=y)
        expected = 0.5 * torch.nn.functional.l1_loss(x, y) + 2.0 * torch.nn.functional.l1_loss(
            torch.nn.functional.avg_pool2d(x, 2), torch.nn.functional.avg_pool2d(y, 2)
        )
        assert true_nb == 1
        assert torch.allclose(loss, expected.reshape(1), atol=1e-6)

    def test_mask_restricts_the_loss_support(self):
        torch.manual_seed(0)
        x = torch.rand(1, 1, 32, 32)
        y = x.clone()
        y[:, :, 16:, 16:] += 10.0  # large error outside the mask only
        mask = torch.zeros(1, 1, 32, 32, dtype=torch.uint8)
        mask[:, :, :8, :8] = 1
        loss, _ = self._run([1.0], mask=mask, x=x, y=y)
        assert loss.item() < 1e-6

    def test_a_distance_over_channels_sees_them_inside_the_mask(self):
        # A flat element selection took the channel axis away: cosine, NCC, Dice or a Gram matrix raised on any mask.
        from konfai.metric.measure.impact import _masked_feature_loss

        torch.manual_seed(0)
        x = torch.rand(1, 3, 16, 16)
        y = x.clone()
        y[:, :, 8:, 8:] *= -1.0  # opposite feature vectors outside the mask only
        mask = torch.zeros(1, 1, 16, 16, dtype=torch.uint8)
        mask[:, :, :8, :8] = 1
        cosine = lambda a, b: -F.cosine_similarity(a, b, dim=1).mean()  # noqa: E731
        triple = lambda t: [t, torch.tensor([1]), torch.tensor([[0.0, 0.5, 1.0, 0.2]])]  # noqa: E731
        loss, _ = _masked_feature_loss(_FakeFeatureModel(), triple(x), triple(y), [1.0], cosine, mask, None)
        assert loss.item() == pytest.approx(-1.0, abs=1e-5)
        l1, _ = self._run([1.0], mask=mask, x=x, y=y)  # an elementwise mean is what it was on the flat selection
        assert l1.item() == pytest.approx(0.0, abs=1e-6)

    def test_patches_without_mask_are_not_counted(self):
        mask = torch.zeros(1, 1, 32, 32, dtype=torch.uint8)
        mask[:, :, :16, :16] = 1  # only the first 16x16 tile
        _, true_nb = self._run([1.0], mask=mask, patch_shape=[16, 16])
        assert true_nb == 1  # 4 tiles, 3 skipped

    def test_project_hook_is_applied(self):
        halve = lambda a, b: (a / 2, b / 2)  # noqa: E731
        loss_raw, _ = self._run([1.0])
        loss_projected, _ = self._run([1.0], project=halve)
        assert torch.allclose(loss_projected, loss_raw / 2, atol=1e-6)

    def test_nan_layer_contributes_nothing(self):
        class NaNModel(torch.nn.Module):
            def forward(self, x, nb_layer, stats=None):
                return [x, torch.full_like(x, torch.nan)]

        from konfai.metric.measure.impact import _masked_feature_loss

        x, y = torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8)
        triple = lambda t: [t, torch.tensor([2]), torch.tensor([[0.0, 0.5, 1.0, 0.2]])]  # noqa: E731
        loss, _ = _masked_feature_loss(NaNModel(), triple(x), triple(y), [1.0, 1.0], torch.nn.L1Loss(), None, None)
        assert torch.isfinite(loss).all()


# --------------------------------------------------------------------------- #
# accepts_init is read from the criterion, not its CriterionsAttr record.
# --------------------------------------------------------------------------- #
def test_accepts_init_flag_lives_on_the_criterion_not_the_attr() -> None:
    # Measure.init must read the capability flag from the criterion (the dict key), not from the
    # CriterionsAttr value (which never carries it): otherwise CriterionWithInit.init() is skipped
    # and graph-rewiring criteria such as KLDivergence train against the wrong channels silently.
    criterion = KLDivergence(shape=[16, 16])
    assert getattr(criterion, "accepts_init", False) is True
    assert getattr(CriterionsAttr(), "accepts_init", False) is False


def _latent(batch: int = 4, latent_dim: int = 5) -> torch.Tensor:
    """A ``LatentDistribution.Concat`` output: ``[B, 3, L]`` holding mu, the log-variance and z."""
    generator = torch.Generator().manual_seed(0)
    return torch.randn(batch, 3, latent_dim, generator=generator)


def test_kl_divergence_is_taken_against_the_configured_prior() -> None:
    output = _latent()
    posterior = torch.distributions.Normal(output[:, 0], torch.exp(output[:, 1] / 2))
    prior = torch.distributions.Normal(torch.tensor(1.0), torch.tensor(2.0))
    expected = torch.distributions.kl_divergence(posterior, prior).sum(dim=1).mean()
    assert torch.allclose(KLDivergence(shape=[4], dim=5, mu=1.0, std=2.0)(output), expected, atol=1e-6)


@pytest.mark.parametrize("output_group", ["Latent.Concat", "Latent.mu"])
def test_kl_divergence_scores_the_latent_distribution_a_network_already_has(output_group: str) -> None:
    model = LinearVAE(in_features=32, hidden_features=16, latent_dim=4)
    latent = model.get_submodule("Latent")
    before = list(latent.state_dict())
    assert KLDivergence(shape=[16], dim=4).init(model, output_group, "None") == "Latent.Concat"
    assert list(latent.state_dict()) == before
    assert dict(model.named_forward(torch.randn(2, 32)))["Latent.Concat"].shape == (2, 3, 4)


def test_kl_divergence_against_the_standard_normal_is_the_closed_form() -> None:
    output = _latent()
    mu, log_var = output[:, 0, :], output[:, 1, :]
    closed_form = torch.mean(-0.5 * torch.sum(1 + log_var - mu**2 - torch.exp(log_var), dim=1), dim=0)
    assert torch.equal(KLDivergence(shape=[4], dim=5)(output), closed_form)


def test_kl_divergence_refuses_a_prior_without_spread() -> None:
    with pytest.raises(MeasureError, match="std must be positive"):
        KLDivergence(shape=[4], std=0)


class TestSSIMFromHaloPatches:
    """SSIM is reducible from patches read with the window's radius of halo, each scoring the map
    voxels centred in its own grid slot: the streamed sum equals the whole-volume sum to float64
    summation order, including the slots at the volume's faces, where the halo is cut short and the
    whole-volume map is cropped the same."""

    @staticmethod
    def _grid(shape: tuple[int, ...], patch: list[int]) -> list[tuple[slice, ...]]:
        from konfai.utils.utils import get_patch_slices_from_shape

        return get_patch_slices_from_shape(patch, list(shape), 0)

    @staticmethod
    def _streamed(metric: SSIM, tensors: list[torch.Tensor], patch: list[int]) -> float:
        shape = tuple(tensors[0].shape[2:])
        states = []
        for slot in TestSSIMFromHaloPatches._grid(shape, patch):
            read = tuple(
                slice(max(0, s.start - metric.halo), min(extent, s.stop + metric.halo))
                for s, extent in zip(slot, shape, strict=True)
            )
            core = tuple(slice(s.start - r.start, s.stop - r.start) for s, r in zip(slot, read, strict=True))
            states.append(metric.partial_metric(*[t[(slice(None), slice(None), *read)] for t in tensors], core=core))
        return metric.combine_metric(states)[1]

    def test_declares_its_window_radius_as_halo(self):
        assert SSIM.reducible and SSIM.halo == 3

    @pytest.mark.parametrize("masked", [False, True])
    @pytest.mark.parametrize(
        ("shape", "patch"), [((37, 29), [16, 13]), ((19, 23, 17), [8, 8, 8]), ((19, 23, 17), [5, 23, 7])]
    )
    def test_halo_patches_reproduce_the_whole_volume(self, shape, patch, masked):
        # Every grid here leaves a partial slot on some axis; [5, 23, 7] also spans an axis whole.
        rng = np.random.default_rng(2)
        x = torch.tensor(rng.normal(size=(1, 2, *shape)).astype(np.float32) * 500)
        y = x + torch.tensor(rng.normal(size=x.shape).astype(np.float32) * 100)
        tensors = [x, y]
        if masked:
            tensors.append(torch.tensor((rng.random((1, 1, *shape)) > 0.4).astype(np.uint8)))
        metric = SSIM(dynamic_range=4095.0)
        whole = metric(*tensors)[1]

        assert self._streamed(metric, tensors, patch) == pytest.approx(whole, rel=1e-9)

    def test_a_slot_without_a_valid_centre_contributes_nothing(self):
        # A read too thin for the window (a 2-wide slot at a face, read 5 wide) has no map voxel of
        # its own: an empty state, never an error, the whole volume's map lies in the other slots.
        x, y = torch.rand(1, 1, 12, 12), torch.rand(1, 1, 12, 12)
        metric = SSIM(dynamic_range=1.0)
        thin = metric.partial_metric(x[..., :5, :], y[..., :5, :], core=(slice(0, 2), slice(0, 12)))
        rest = metric.partial_metric(x[..., 0:, :], y[..., 0:, :], core=(slice(2, 12), slice(0, 12)))

        assert thin == ("items", [(0.0, 0, True)])
        assert metric.combine_metric([thin, rest])[1] == pytest.approx(metric(x, y)[1], rel=1e-12)

    def test_an_empty_mask_item_is_skipped_as_the_whole_volume_skips_it(self):
        x, y = torch.rand(2, 1, 9, 9), torch.rand(2, 1, 9, 9)
        mask = torch.ones(2, 1, 9, 9, dtype=torch.uint8)
        mask[1] = 0
        metric = SSIM(dynamic_range=1.0)
        states = [metric.partial_metric(x[..., :7], y[..., :7], mask[..., :7], core=(slice(0, 9), slice(0, 4)))]
        states.append(metric.partial_metric(x[..., 1:], y[..., 1:], mask[..., 1:], core=(slice(0, 9), slice(3, 8))))

        assert metric.combine_metric(states)[1] == pytest.approx(metric(x, y, mask)[1], rel=1e-12)
        assert np.isnan(metric.combine_metric([metric.partial_metric(x, y, torch.zeros_like(mask))])[1])


class TestCriterionResult:
    """The one normalizer of every shape a criterion may return, a bare numpy float included."""

    def test_a_bare_tensor_is_the_loss_and_its_detached_value(self):
        loss = torch.tensor(0.5, requires_grad=True) * 2
        result = CriterionResult.of(loss)

        assert result.loss is loss and result.map is None
        assert isinstance(result.value, torch.Tensor) and not result.value.requires_grad

    def test_numpy_and_integer_values_are_coerced_to_floats(self):
        assert CriterionResult.of((torch.tensor(0.0), np.float64(3.0))).value == 3.0
        assert CriterionResult.of((torch.tensor(0.0), 3)).value == 3.0
        assert isinstance(CriterionResult.of((torch.tensor(0.0), np.float64(3.0))).value, float)

    def test_a_values_labels_pair_normalizes_to_labelled_values(self):
        result = CriterionResult.of((torch.tensor(0.0), (torch.tensor([1.0, float("nan")]), [1, 2])))

        assert isinstance(result.value, LabelledValues)
        assert result.materialized()[1] == 1.0 and np.isnan(result.materialized()[2])

    def test_a_three_tuple_carries_the_map(self):
        map_ = torch.zeros(1, 1, 2, 2)
        result = CriterionResult.of((torch.tensor(0.0), 0.5, map_))

        assert result.map is map_ and result.materialized() == 0.5

    def test_a_non_tensor_return_is_refused_naming_the_criterion(self):
        with pytest.raises(MeasureError, match="FID"):
            CriterionResult.of(np.float64(3.0), "FID")
        with pytest.raises(MeasureError, match="MyLoss"):
            CriterionResult.of((torch.tensor(0.0), object()), "MyLoss")

    def test_an_external_bare_tensor_criterion_flows_through_the_measure_record(self):
        # torch:nn:* / monai.losses:* classpath criteria return bare Tensors: the record must keep
        # accepting them, deferring the readout to the batched materialize.
        from konfai.network.network import Measure

        record = Measure.Loss("L1Loss", "out", "target", 0, True, False)
        expected = torch.nn.L1Loss()(torch.full((2, 3), 2.0), torch.zeros(2, 3))
        record.add(1.0, expected)
        assert record.recorded == 1 and record._unread  # deferred, not yet read

        measure = object.__new__(Measure)
        measure._loss = {0: {"out:target:L1Loss": record}}
        measure._materialize()

        assert record.values_mean(1) == pytest.approx(float(expected))

    def test_a_labelled_metric_materializes_to_the_nan_mean_of_its_labels(self):
        from konfai.network.network import Measure

        record = Measure.Loss("Dice", "out", "target", 0, False, False)
        record.add(1.0, (torch.tensor(0.25), LabelledValues(torch.tensor([0.5, float("nan"), 1.0]), [1, 2, 3])))

        measure = object.__new__(Measure)
        measure._loss = {0: {"out:target:Dice": record}}
        measure._materialize()

        assert record.values_mean(1) == pytest.approx(0.75)  # the NaN label is skipped


class TestMaskedLossDeferredValues:
    """The MaskedLoss family reports detached 0-d tensors, and its masked elementwise path runs
    batched: no per-item host sync before backward is enqueued."""

    def test_unmasked_value_is_the_detached_loss(self):
        from konfai.metric.measure import MAE

        loss, value = MAE()(torch.rand(2, 1, 4, 4), torch.rand(2, 1, 4, 4))

        assert isinstance(value, torch.Tensor) and not value.requires_grad
        assert float(value) == pytest.approx(loss.item())

    @pytest.mark.parametrize("metric_name", ["MAE", "MSE", "ME", "PSNR"])
    @pytest.mark.parametrize("reduction", ["mean", "sum"])
    def test_batched_masked_path_matches_the_per_item_loop(self, metric_name, reduction):
        import konfai.metric.measure as measure

        torch.manual_seed(3)
        cls = getattr(measure, metric_name)
        metric = cls() if metric_name in ("ME", "PSNR") else cls(reduction)
        output = torch.rand(3, 2, 5, 6) * 100
        target = output + torch.randn(3, 2, 5, 6) * 10
        mask = (torch.rand(3, 1, 5, 6) > 0.4).to(torch.uint8)
        mask[1] = 0  # one empty item: skipped, exactly as the loop skipped it

        loss, value = metric(output, target, mask)

        expected = []
        for b in range(3):
            keep = mask[b : b + 1] == 1
            if not bool(keep.any()):
                continue
            expected.append(
                metric.loss(
                    torch.masked_select(output[b : b + 1].float(), keep),
                    torch.masked_select(target[b : b + 1].float(), keep),
                )
            )
        assert float(value) == pytest.approx(loss.item(), rel=1e-6)
        assert loss.item() == pytest.approx(torch.stack(expected).mean().item(), rel=1e-5)

    def test_the_psnr_of_an_image_and_itself_is_infinite_by_patches_too(self):
        from konfai.metric.measure import PSNR

        image = torch.rand(1, 1, 4, 4)
        assert float(PSNR()(image, image)[1]) == PSNR()._finish(0.0, 16) == float("inf")

    def test_an_all_empty_mask_reports_nan_and_a_finite_zero_loss(self):
        from konfai.metric.measure import MAE

        output = torch.rand(2, 1, 4, 4, requires_grad=True)
        loss, value = MAE()(output, torch.rand(2, 1, 4, 4), torch.zeros(2, 1, 4, 4, dtype=torch.uint8))

        assert loss.item() == 0.0
        assert np.isnan(float(value))
        assert torch.isfinite(torch.autograd.grad(loss, output)[0]).all()  # empty items never NaN the graph

    def test_an_empty_item_keeps_the_gradient_finite(self):
        from konfai.metric.measure import MSE

        output = torch.rand(2, 1, 3, 3, requires_grad=True)
        mask = torch.zeros(2, 1, 3, 3, dtype=torch.uint8)
        mask[0] = 1
        loss, _ = MSE()(output, torch.rand(2, 1, 3, 3), mask)

        assert torch.isfinite(torch.autograd.grad(loss, output)[0]).all()


class TestLPIPSBatch:
    class _StubLpips(torch.nn.Module):
        """One distance per batch sample, [B, 1, 1, 1]: the shape the lpips package returns."""

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            distance = (a - b).abs().reshape(a.shape[0], -1).mean(1)
            return distance.reshape(-1, 1, 1, 1)

    def test_every_batch_item_is_scored(self):
        # Sample 0 identical, sample 1 not: the old `.flatten()[0]` reported 0 and silently
        # discarded every sample past the first; the mean scores them all.
        from konfai.data.patching import ModelPatch
        from konfai.metric.measure import LPIPS

        torch.manual_seed(0)
        x = torch.rand(2, 1, 1, 16, 16)
        x[0, 0, 0, 0, 0], x[0, 0, 0, 0, 1] = 0.0, 1.0  # both extremes in sample 0: one shared range
        y = x.clone()
        y[1] = (x[1] + 0.3).clamp(0.0, 1.0)

        value = LPIPS._loss(self._StubLpips(), ModelPatch([1, 16, 16]), x, y)

        nx, ny = LPIPS.preprocessing(LPIPS.normalize(x)[:, :, 0]), LPIPS.preprocessing(LPIPS.normalize(y)[:, :, 0])
        expected = self._StubLpips()(nx, ny).mean()
        assert float(value) == pytest.approx(float(expected))
        assert float(value) > 0.0  # not just the first (identical) sample

    def test_a_2d_image_is_scored_as_a_volume_of_one_slice(self, monkeypatch):
        # LPIPS tiles a volume slice by slice with a [1, 320, 320] patch, which a 2-D image (or a
        # 2-D patch of a volume) has one axis too few for: it was refused with a DatasetManagerError.
        import sys
        import types

        from konfai.metric.measure import LPIPS

        stub = types.ModuleType("lpips")
        stub.LPIPS = lambda net: self._StubLpips()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "lpips", stub)
        torch.manual_seed(0)
        x, y = torch.rand(2, 1, 40, 40), torch.rand(2, 1, 40, 40)

        value = LPIPS()(x, y)[1]

        assert float(value) == pytest.approx(float(LPIPS()(x.unsqueeze(2), y.unsqueeze(2))[1]))
        assert float(value) > 0.0

    class _AlexNetLayoutStub(_StubLpips):
        """Takes only what lpips' AlexNet takes: a [B, 3, H, W] pair."""

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            assert a.dim() == 4 and a.shape[1] == 3, f"handed {tuple(a.shape)}, not [B, 3, H, W]"
            return super().forward(a, b)


class TestFocalLossAlpha:
    def test_default_alpha_is_uniform_for_any_class_count(self):
        # The old default was a 5-class weight vector from a past experiment: silently misweighted
        # below 5 classes, indexed out of range above.
        torch.manual_seed(1)
        output = torch.randn(1, 7, 4, 4)
        target = torch.randint(0, 7, (1, 1, 4, 4)).float()

        loss = FocalLoss()(output, target)

        log_pt = F.log_softmax(output, dim=1).gather(1, target.long())
        pt = torch.exp(log_pt)
        expected = (-((1 - pt) ** 2.0) * log_pt).mean()
        assert loss.item() == pytest.approx(expected.item())

    def test_more_classes_than_alpha_weights_are_refused(self):
        with pytest.raises(MeasureError, match="alpha"):
            FocalLoss(alpha=[0.5, 2.0])(torch.randn(1, 3, 4, 4), torch.randint(0, 2, (1, 1, 4, 4)).float())

    def test_a_given_alpha_lives_in_a_buffer(self):
        focal = FocalLoss(alpha=[1.0, 1.0, 2.0])
        assert "alpha" in dict(focal.named_buffers())


@pytest.mark.parametrize("criterion", [MAE(), MSE(), Dice(labels=[1])], ids=["MAE", "MSE", "Dice"])
def test_a_mask_counts_every_voxel_that_is_not_zero(criterion) -> None:
    """A mask stored 0/255, as an 8-bit export writes it: any value but 0 is inside, so it scores as
    its 0/1 twin, and two masks combine as an AND (a uint8 product wraps: 16 x 16 is 0)."""
    torch.manual_seed(3)
    labels = isinstance(criterion, Dice)
    output = (torch.rand(1, 1, 8, 8) > 0.5).long() if labels else torch.rand(1, 1, 8, 8)
    target = (torch.rand(1, 1, 8, 8) > 0.5).long() if labels else torch.rand(1, 1, 8, 8)
    mask = (torch.rand(1, 1, 8, 8) > 0.5).to(torch.uint8)

    expected = _scores(criterion, output, target, mask)
    assert _scores(criterion, output, target, mask * 255) == expected
    assert _scores(criterion, output, target, mask * 16, torch.full_like(mask, 16)) == expected


def test_impact_stats_are_what_the_torchscript_models_read() -> None:
    # itk-impact's contract: flat [min, max, mean, std]. MIND takes stats[1] as the max, TS stats[2] as
    # the mean; a [1, 4] row has numel 4 too, so stats[0] became a 4-vector subtracted from the image.
    from konfai.metric.measure.impact import ImpactFeatureModel

    model = ImpactFeatureModel("unused.pt", 1, [1.0], None, 3)
    one = {"ImageMin": 0.0, "ImageMean": 2.0, "ImageMax": 10.0, "ImageStd": 3.0}

    assert model.inputs(torch.zeros(1, 1, 2, 2, 2), one)[2].tolist() == [0.0, 10.0, 2.0, 3.0]


def test_impact_scores_a_batch_one_sample_at_a_time_with_its_own_statistics() -> None:
    # A model reads the statistics it is handed only when numel() == 4: a sample at a time, each is
    # normalized by its own min/max (MIND) or mean/std (the MRI TS models), not by the batch's.
    from konfai.metric.measure.impact import ImpactFeatureModel

    seen: list[list[float]] = []

    class Recorder(torch.nn.Module):
        def forward(self, tensor: torch.Tensor, nb_layers: torch.Tensor, stats: torch.Tensor) -> list[torch.Tensor]:
            seen.append(stats.tolist())
            return [tensor]

    model = ImpactFeatureModel("unused.pt", 1, [1.0], None, 3)
    model.model = Recorder()
    first = {"ImageMin": 0.0, "ImageMax": 10.0, "ImageMean": 2.0, "ImageStd": 3.0}
    second = {"ImageMin": -5.0, "ImageMax": 5.0, "ImageMean": 1.0, "ImageStd": 4.0}
    batch = torch.zeros(2, 1, 2, 2, 2)

    scored = list(model.slice_losses(batch, [first, second], batch, [first, second], None, torch.nn.L1Loss()))

    assert len(scored) == 2, "one score per sample"
    # Per sample, the output then the target: each reads its own row, flat.
    assert seen == [[0.0, 10.0, 2.0, 3.0]] * 2 + [[-5.0, 5.0, 1.0, 4.0]] * 2


def test_psnr_and_ssim_share_the_ct_dynamic_range_default() -> None:
    # 4095 (12-bit CT, -1024..3071) for both: two different defaults quietly scored the standard
    # synthesis pair against two different ranges.
    from konfai.metric.measure import PSNR

    assert PSNR()._dynamic_range == SSIM()._dynamic_range == 4095.0


def _measure_from_config(tmp_path, monkeypatch, criterions_loader: dict):
    """The Measure a network builds for ``out`` scored against ``ref`` by ``criterions_loader``, bound from
    a Config.yml as training binds it, and the config file."""
    from types import SimpleNamespace

    import yaml
    from konfai.network.network import Measure, TargetCriterionsLoader
    from konfai.utils.config import apply_config, strict_config

    config = tmp_path / "Config.yml"
    targets = {"targets_criterions": {"ref": {"criterions_loader": criterions_loader}}}
    config.write_text(yaml.safe_dump({"Trainer": {"Model": {"Net": {"outputs_criterions": {"out": targets}}}}}))
    monkeypatch.setenv("KONFAI_config_file", str(config))
    monkeypatch.setenv("KONFAI_CONFIG_MODE", "Done")
    monkeypatch.setenv("KONFAI_ROOT", "Trainer")

    def net(outputs_criterions: dict[str, TargetCriterionsLoader]) -> dict[str, TargetCriterionsLoader]:
        return outputs_criterions

    with strict_config("Trainer"):
        measure = Measure("Net", apply_config("Trainer.Model.Net")(net)())
    measure.init(SimpleNamespace(named_module_args_dict=lambda: iter([("out", None, None)])), ["ref"])
    return measure, config


def _train_step(measure, output: torch.Tensor, target: torch.Tensor) -> None:
    from konfai.utils.dataset import Attribute

    measure.update("out", output, {"ref": (target, [Attribute()])}, it=0, nb_patch=1, training=True)
    sum(measure.get_loss()).backward()


@pytest.mark.parametrize(("window", "gradients"), [({"start": 3}, [1, 3, 3]), ({"stop": 3}, [3, 3, 1])])
def test_an_accumulated_loss_trains_beside_one_not_started_or_ended(tmp_path, monkeypatch, window, gradients) -> None:
    # The backward waits for a value of every accumulated loss of the group, and one outside its iterations has none.
    from konfai.utils.dataset import Attribute

    criteria = {"MAE": {"accumulation": True}, "MSE": {"accumulation": True} | window}
    measure, _ = _measure_from_config(tmp_path, monkeypatch, criteria)
    target = torch.zeros(1, 1, 4, 4)
    for it, gradient in zip((0, 3, 4), gradients, strict=True):
        output = torch.ones_like(target).requires_grad_()
        measure.update("out", output, {"ref": (target, [Attribute()])}, it=it, nb_patch=1, training=True)
        measure.reset_loss()
        assert output.grad is not None and output.grad.sum() == gradient


def _criterion_yaml(config) -> dict:
    import yaml

    tree = yaml.safe_load(config.read_text())
    return tree["Trainer"]["Model"]["Net"]["outputs_criterions"]["out"]["targets_criterions"]["ref"]


def test_psnr_listed_without_is_loss_is_a_metric(tmp_path, monkeypatch) -> None:
    # PSNR rises as the output nears the target: minimising it drives the output away.
    measure, config = _measure_from_config(tmp_path, monkeypatch, {"PSNR": {"dynamic_range": 1.0}})
    target = torch.rand(1, 1, 8, 8)
    output = (target + 0.1 * torch.randn_like(target)).requires_grad_()

    _train_step(measure, output, target)

    assert output.grad is None, (
        f"PSNR was minimised: grad . (output - target) = {(output.grad * (output - target)).sum()}"
    )
    assert list(measure.format_loss(False, 1)) == ["out:ref:PSNR"]
    assert _criterion_yaml(config)["criterions_loader"]["PSNR"]["is_loss"] is False


def test_psnr_as_a_loss_is_refused(tmp_path, monkeypatch) -> None:
    with pytest.raises(MeasureError, match="PSNR is a metric"):
        _measure_from_config(tmp_path, monkeypatch, {"PSNR": {"is_loss": True}})


def test_ssim_as_a_loss_raises_the_ssim(tmp_path, monkeypatch) -> None:
    measure, _ = _measure_from_config(tmp_path, monkeypatch, {"SSIM": {"is_loss": True, "dynamic_range": 1.0}})
    torch.manual_seed(0)
    target = torch.rand(1, 1, 12, 12, 12)
    output = (target + 0.2 * torch.randn_like(target)).requires_grad_()

    _train_step(measure, output, target)

    assert output.grad is not None, "SSIM as a loss back-propagated nothing"
    step = 1e-2 * output.grad / output.grad.norm()
    assert (
        SSIM(dynamic_range=1.0)(output.detach() - step, target)[1] > SSIM(dynamic_range=1.0)(output.detach(), target)[1]
    )


def test_a_criterion_listed_without_is_loss_is_still_a_loss(tmp_path, monkeypatch) -> None:
    measure, config = _measure_from_config(tmp_path, monkeypatch, {"MAE": {}})
    output = torch.zeros(1, 1, 4, 4, requires_grad=True)

    _train_step(measure, output, torch.ones(1, 1, 4, 4))

    assert output.grad is not None
    assert _criterion_yaml(config)["criterions_loader"]["MAE"]["is_loss"] is True


def _lpips_backend(monkeypatch, backend: str) -> None:
    """The lpips package LPIPS builds on: the real one, or a stub scoring the mean absolute difference."""
    import sys
    import types

    if backend == "lpips":
        pytest.importorskip("lpips")
        return
    stub = types.ModuleType("lpips")
    stub.LPIPS = lambda net: TestLPIPSBatch._StubLpips()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lpips", stub)


def _lpips_in(measure):
    (criterion,) = measure.outputs_criterions["out"]["ref"]
    return criterion


@pytest.mark.parametrize(("is_loss", "as_loss"), [({}, True), ({"is_loss": True}, True), ({"is_loss": False}, False)])
def test_lpips_takes_its_role_from_the_config(tmp_path, monkeypatch, is_loss, as_loss) -> None:
    # Left out, LPIPS is a loss, as every criterion is but PSNR and SSIM.
    _lpips_backend(monkeypatch, "stub")
    measure, config = _measure_from_config(tmp_path, monkeypatch, {"LPIPS": is_loss})

    assert _lpips_in(measure).as_loss is as_loss
    assert _criterion_yaml(config)["criterions_loader"]["LPIPS"]["is_loss"] is as_loss


def test_criterion_result_refuses_a_misshaped_labelled_pair() -> None:
    """A (values, labels) pair whose tensor is not one value per label would only explode far
    away, in the materialized() zip: refused at the boundary instead, naming the criterion."""
    from konfai.network.network.measure import CriterionResult, LabelledValues

    loss = torch.tensor(0.5)
    with pytest.raises(MeasureError, match="values for 2 labels"):
        CriterionResult.of((loss, LabelledValues(torch.tensor([[0.1, 0.2]]), ["a", "b"])), "Dice")
    with pytest.raises(MeasureError, match="values for 2 labels"):
        CriterionResult.of((loss, LabelledValues(torch.tensor(0.1), ["a", "b"])), "Dice")
    ok = CriterionResult.of((loss, LabelledValues(torch.tensor([0.1, 0.2]), ["a", "b"])), "Dice")
    assert ok.value.labels == ["a", "b"]


class TestMaskedStreamedDenominator:
    """The masked partial statistic counts what the mask SELECTS: a one-channel mask over C
    channels selects C times its voxels, the denominator ``forward``'s mean divides by. Counting
    the mask's own voxels made the streamed MAE of a two-channel tensor twice the eager one."""

    @pytest.mark.parametrize("channels", [1, 2, 3])
    @pytest.mark.parametrize("metric_cls", [MAE, MSE])
    def test_partial_matches_forward_over_channels(self, metric_cls, channels):
        output = torch.arange(2 * channels * 2 * 2, dtype=torch.float32).reshape(2, channels, 2, 2)
        target = torch.zeros_like(output)
        mask = torch.ones(2, 1, 2, 2, dtype=torch.uint8)
        mask[1, 0, 0, :] = 0  # a partial mask on the second item
        metric = metric_cls()
        eager = float(metric(output, target, mask)[1])  # pytest.approx iterates a tensor (9.2)
        halves = [metric.partial_metric(output[..., :1, :], target[..., :1, :], mask[..., :1, :])]
        halves.append(metric.partial_metric(output[..., 1:, :], target[..., 1:, :], mask[..., 1:, :]))
        assert metric.combine_metric(halves)[1] == pytest.approx(eager, rel=1e-6)  # float32 sums
        assert metric.combine_metric([metric.partial_metric(output, target, mask)])[1] == pytest.approx(eager)

    def test_two_channels_under_a_full_mask_read_the_plain_mean(self):
        output = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2)
        target = torch.zeros_like(output)
        mask = torch.ones(1, 1, 2, 2, dtype=torch.uint8)
        state = MAE().partial_metric(output, target, mask)
        assert state == ("items", [(28.0, 8, True)])
        assert MAE().combine_metric([state])[1] == pytest.approx(3.5)

    def test_an_empty_mask_item_keeps_its_convention(self):
        output = torch.rand(2, 2, 3, 3)
        mask = torch.zeros(2, 1, 3, 3, dtype=torch.uint8)
        mask[0] = 1
        metric = MAE()
        assert metric.combine_metric([metric.partial_metric(output, output * 2, mask)])[1] == pytest.approx(
            metric(output, output * 2, mask)[1]
        )
        assert np.isnan(metric.combine_metric([metric.partial_metric(output, output, torch.zeros_like(mask))])[1])


class TestDiceLabelDtypes:
    """A label map arrives in the dtype its file holds; ``bincount`` counts uint8 and the signed
    integers but has no CPU kernel for uint16/uint32/uint64, the storage types of many label
    files. Every dtype that can hold the labels scores the same."""

    @pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16, torch.uint32, torch.uint64, torch.int32, torch.int64])
    def test_every_integer_dtype_scores_alike(self, dtype):
        rng = np.random.default_rng(3)
        reference = torch.tensor(rng.integers(0, 4, (1, 1, 6, 6)))
        prediction = reference.clone()
        prediction[..., :2, :] = (prediction[..., :2, :] + 1) % 4
        expected = Dice()(prediction.to(torch.int64), reference.to(torch.int64))[1]
        got = Dice()(prediction.to(dtype), reference.to(dtype))[1]
        assert got == expected

    @pytest.mark.parametrize(
        "device",
        ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA"))],
    )
    @pytest.mark.parametrize("dtype", [torch.bool, torch.uint16, torch.uint32, torch.uint64])
    @pytest.mark.parametrize("masked", [False, True])
    def test_every_criterion_of_the_pair_scores_a_map_as_its_int64_twin(self, dtype, masked, device):
        # torch has no CUDA product, no maximum, and in 2.5 no CPU index for uint16, uint32 and uint64, and no
        # difference of two bool maps: the masked pair, the Dice map and MissingLabels' lookup each met one of them.
        from konfai.metric.measure import DiceSaveMap, Jaccard, MissingLabels

        reference = torch.tensor(np.random.default_rng(5).integers(0, 4, (2, 1, 6, 6)), device=device)
        prediction = reference.clone()
        prediction[..., :2, :] = (prediction[..., :2, :] + 1) % 4
        if dtype is torch.bool:
            reference, prediction = reference % 2, prediction % 2
        masks = (reference.new_tensor(np.arange(6) > 1).expand(2, 1, 6, 6),) if masked else ()
        for criterion in (Dice(), DiceSaveMap(), Jaccard(), MissingLabels()):
            want = criterion(prediction, reference, *masks)
            got = criterion(prediction.to(dtype), reference.to(dtype), *(mask.to(dtype) for mask in masks))
            assert got[1] == want[1], type(criterion).__name__
            if isinstance(criterion, DiceSaveMap):
                assert torch.equal(got[2], want[2])

    @pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
    def test_a_narrow_map_scores_beside_a_reference_with_a_negative_label(self, dtype):
        # The bins are shifted by the smallest label of either map, past what a narrow map's own type holds.
        prediction, reference = torch.tensor([[[[1, 0, 1]]]]), torch.tensor([[[[1, -300, 1]]]])
        assert Dice()(prediction.to(dtype), reference)[1] == Dice()(prediction, reference)[1]

    def test_identical_uint16_maps_score_one(self):
        labels = torch.tensor(np.random.default_rng(4).integers(0, 3, (1, 1, 5, 5)).astype(np.uint16))
        value = Dice()(labels, labels)[1]
        assert all(v == pytest.approx(1.0) for v in value.values())

    def test_a_uint64_label_past_the_signed_range_is_refused(self):
        labels = torch.tensor(np.array([[[[1, 2], [3, 2**63]]]], dtype=np.uint64))
        with pytest.raises(MeasureError, match="2\\^63"):
            Dice()(labels, labels)
        # Outside the mask it is no label, as for any other dtype.
        mask = torch.tensor([[[[1, 1], [1, 0]]]])
        assert Dice()(labels, labels, mask)[1] == {1: pytest.approx(1.0), 2: pytest.approx(1.0), 3: pytest.approx(1.0)}

    def test_a_one_channel_float_label_map_scores_as_labels(self):
        labels = torch.tensor([[[[0.0, 1.0], [2.0, float("nan")]]]])
        reference = torch.tensor([[[[0, 1], [2, 2]]]])
        assert Dice()(labels, reference)[1] == {1: pytest.approx(1.0), 2: pytest.approx(2 / 3)}

    def test_a_one_channel_probability_map_is_refused(self):
        # One channel is read as a label map: a sigmoid probability truncated to int64 was nearly all
        # background, a Dice near 0 and a loss of 1 without gradient, reported as a valid score.
        reference = torch.tensor([[[[0, 1], [1, 1]]]])
        probability = torch.tensor([[[[0.1, 0.9], [0.8, 0.7]]]], requires_grad=True)
        with pytest.raises(MeasureError, match="non-integer"):
            Dice()(probability, reference)
        with pytest.raises(MeasureError, match="non-integer"):
            Dice().partial_metric(probability, reference)


def test_checkpoint_preserves_bounded_measure_history_and_plateau_decisions(tmp_path):
    from konfai.network.network import CriterionsAttr, Measure, Network

    def model():
        network = Network()
        network._it = 1
        network.optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(network.optimizer, patience=1, factor=0.1)
        network.schedulers = {scheduler: 0}
        network.measure = object.__new__(Measure)
        attr = CriterionsAttr()
        attr.name = "out:target:MAE"
        network.measure.outputs_criterions = {"out": {"target": {MAE(): attr}}}
        record = Measure.Loss("MAE", "out", "target", 0, True, False)
        network.measure._loss = {0: {attr.name: record}}
        network.measure.set_window(2)
        return network, record

    original, record = model()
    # A large history, including deferred tensors and a NaN. The checkpoint stays two values wide.
    for index in range(20):
        record.add(1.0, torch.tensor(float("nan") if index == 3 else 1.0))
        original.measure.reset_loss()
    original.update_lr()  # plateau's first observation: whole-history mean == 1
    record.add(0.5, torch.tensor(10.0))  # unread when captured
    state = {
        "measure": original.measure.checkpoint_state(),
        "optimizer": original.optimizer.state_dict(),
        "schedule": original.schedule_states(),
    }
    path = tmp_path / "history.pt"
    torch.save(state, path)
    entry = state["measure"]["records"][0]["out:target:MAE"]
    assert len(entry["values"]) == len(entry["weights"]) == 2
    assert entry["recorded"] == 21
    assert entry["mean"] == (29.0, 20)

    saved = torch.load(path, weights_only=True)
    resumed, resumed_record = model()
    resumed.optimizer.load_state_dict(saved["optimizer"])
    resumed._load_schedule_states({"Network_schedulers_state_dict": saved["schedule"]}, "Network")
    resumed.measure.load_checkpoint_state(saved["measure"])
    assert resumed.measure.get_last_values(0) == original.measure.get_last_values(0)
    assert resumed.measure.get_last_weights(0) == original.measure.get_last_weights(0)
    assert resumed.measure.format_loss(True, 2) == original.measure.format_loss(True, 2)
    assert resumed_record._unread == [] and len(resumed_record) == 0
    for network, item in ((original, record), (resumed, resumed_record)):
        for _ in range(2):
            # With the saved history these remain bad whole-history means (>1), triggering
            # decay. Losing the history would observe 0, improve, and keep LR at 0.1.
            item.add(0.5, torch.tensor(0.0))
            network.update_lr()
        assert network.optimizer.param_groups[0]["lr"] == pytest.approx(0.01)
    assert resumed.measure.get_last_values(0) == original.measure.get_last_values(0)


def test_a_window_learns_while_any_step_of_its_losses_is_finite() -> None:
    from konfai.network.network import Measure

    def measure_of(losses, metrics=()):
        loss = Measure.Loss("CE", "out", "target", 0, True, False)
        metric = Measure.Loss("Dice", "out", "target", 0, False, False)
        for value in losses:
            loss.add(1.0, torch.tensor(value))
        for value in metrics:
            metric.add(1.0, torch.tensor(value))
        measure = object.__new__(Measure)
        measure._loss = {0: {"out:target:CE": loss, "out:target:Dice": metric}}
        return measure

    nan, inf = float("nan"), float("inf")
    assert not measure_of([nan, inf, nan]).learns(3)
    assert measure_of([nan, 0.5, inf]).learns(3)  # one finite step keeps the window alive
    assert not measure_of([0.4, nan, nan]).learns(2)  # the window is the last two steps
    assert measure_of([nan]).learns(3)  # a window not yet full is not judged
    assert not measure_of([nan, nan], metrics=[0.9, 0.9]).learns(2)  # a finite metric is no loss


@pytest.mark.parametrize(
    "score",
    [
        lambda output: MAE()(output),
        lambda output: MAE().partial_metric(output),
        lambda output: SSIM(dynamic_range=1.0)(output),
    ],
    ids=["MAE", "MAE-partial", "SSIM"],
)
def test_a_criterion_given_no_target_is_a_designed_refusal(score) -> None:
    """A target group missing from the configuration is reported, not raised as a bare ValueError."""
    with pytest.raises(MeasureError, match="target"):
        score(torch.rand(1, 1, 4, 4))


def test_impact_synth_given_one_target_is_a_designed_refusal() -> None:
    from konfai.metric.measure.impact import IMPACTSynth

    with pytest.raises(MeasureError, match="content and the style"):
        IMPACTSynth.forward(
            IMPACTSynth.__new__(IMPACTSynth), torch.rand(1, 1, 4, 4), torch.rand(1, 1, 4, 4), attributes=[[]]
        )


def test_a_metric_tuned_checkpoint_gives_the_extractor_all_its_weights(tmp_path) -> None:
    """SAM_Perceptual's metric runs the raw TorchScript extractor with the ``.safetensors`` of ImpactSynth: its trunk's
    weights (under ``model.``), its position embeddings (plain attributes of the trunk) and each layer's channel
    weights."""
    from konfai.metric.measure.impact import _MetricTuned
    from safetensors.torch import save_file

    class Extractor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 2, 1)
            self.pos_embed, self.pos_embed_window = torch.zeros(1), torch.zeros(1)

        def forward(self, x: torch.Tensor, nb_layers: torch.Tensor) -> list[torch.Tensor]:
            y = self.conv(x) + self.pos_embed + self.pos_embed_window
            return [y, y[:, :, ::2, ::2]]

    tuned = {
        "model.conv.weight": torch.rand(2, 1, 1, 1),
        "model.conv.bias": torch.rand(2),
        "model.pos_embed": torch.ones(1),
        "model.pos_embed_window": torch.full((1,), 2.0),
        "channel_weights_0": torch.tensor([1.0, 3.0]),
        "channel_weights_1": torch.tensor([2.0, 0.5]),
    }
    save_file(tuned, tmp_path / "tuned.safetensors")
    network = _MetricTuned(torch.jit.script(Extractor()), str(tmp_path / "tuned.safetensors"), torch.device("cpu"))
    x = torch.rand(1, 1, 4, 4)
    y = F.conv2d(x, tuned["model.conv.weight"], tuned["model.conv.bias"]) + 3
    scales = [tuned[f"channel_weights_{index}"].view(1, -1, 1, 1) for index in range(2)]
    for layer, want in zip(network(x, torch.tensor([2])), [y * scales[0], y[:, :, ::2, ::2] * scales[1]], strict=True):
        torch.testing.assert_close(layer, want)


def test_dice_refuses_logits_on_its_first_call_and_scores_probabilities() -> None:
    """A multi-channel output is read as probabilities: logits (no Softmax) are refused by their
    range on the first call, a softmax passes and is scored."""
    logits = torch.tensor([[[3.0, -2.0], [-1.0, 4.0]]]).permute(0, 2, 1)  # [1, 2 channels, 2 voxels]
    target = torch.tensor([[[0, 1]]])
    with pytest.raises(MeasureError, match="probabilities"):
        Dice()(logits, target)
    loss, _ = Dice()(torch.softmax(logits, dim=1), target)
    assert 0.0 <= float(loss) <= 1.0


def test_a_criterion_named_by_a_dotted_classpath_takes_the_weight_its_block_gives(tmp_path, monkeypatch) -> None:
    weight = {"schedulers": {"Constant": {"nb_step": 0, "value": 3}}}
    measure, config = _measure_from_config(tmp_path, monkeypatch, {"regression.MSE": weight})

    _train_step(measure, torch.zeros(1, 1, 2, 2, requires_grad=True), torch.ones(1, 1, 2, 2))

    assert measure.get_last_weights() == {"out:ref:MSE": 3}
    assert set(_criterion_yaml(config)["criterions_loader"]) == {"regression.MSE"}
