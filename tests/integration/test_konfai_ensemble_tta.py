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

"""End-to-end multi-model ensemble + test-time-augmentation (TTA) prediction workflow.

The tiny synthesis model is trained once; a second ensemble member is derived from the
checkpoint by shifting every weight, so the two members differ measurably. PREDICTION then
runs with both checkpoints combined by ``Mean`` (``ModelComposite``) and a deterministic
``Flip`` TTA declared under ``Dataset.augmentations`` in the Prediction config.

``TinySynthNet`` is strictly pointwise (1x1 conv + tanh), so a correctly inverted geometric
TTA is an exact identity on the final volume. This makes the expected ensemble output
computable from two single-model baseline predictions and turns the assertions into sharp
oracles: the ensemble mean must match ``(A + B) / 2`` and a ``Concat`` TTA reduction summed
with the ``Sum`` transform must yield ``A + B`` (one term per TTA branch).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from harness import (
    TTA_AUGMENTATIONS_BLOCK,
    case_names,
    prediction_path,
    prepare_experiment_dir,
    replace_once,
    run_workflow,
    write_image,
)

pytestmark = pytest.mark.integration

SimpleITK = pytest.importorskip("SimpleITK")

TRAIN_NAME = "ENSTTA"

TTA_SUM_AFTER_REDUCTION_BLOCK = """\
        after_reduction_transforms:
          Sum:
            dim: 0"""

RUNNER_SOURCE = '''
import json
import os
from pathlib import Path

import torch

import konfai.predictor.loop as predictor_loop
import konfai.utils.vram as vram_module
from konfai.network.network import Network
from konfai.predictor import build_predict, predict
from harness import train_once


def perturb_checkpoint(source: Path, destination: Path, delta: float = 0.25) -> None:
    """Copy a checkpoint, shifting every floating-point weight by ``delta``."""
    state = torch.load(source, map_location="cpu", weights_only=False)

    def shift(mapping) -> int:
        changed = 0
        for key, value in mapping.items():
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                mapping[key] = value + delta
                changed += 1
            elif isinstance(value, dict):
                changed += shift(value)
        return changed

    if shift(state["Model"]) == 0:
        raise RuntimeError("no floating-point weight was perturbed")
    torch.save(state, destination)


def run_prediction(models, prediction_file: Path, predictions_dir: Path) -> None:
    predict(
        models=models,
        overwrite=True,
        gpu=[],
        cpu=1,
        quiet=True,
        tensorboard=False,
        prediction_file=prediction_file,
        predictions_dir=predictions_dir,
    )


def main() -> None:
    root = Path.cwd()
    member_a = train_once(root, "__TRAIN_NAME__")
    member_b = root / "member_b.pt"
    perturb_checkpoint(member_a, member_b)
    run_prediction([member_a], root / "Prediction.yml", root / "Predictions_single_a")
    run_prediction([member_b], root / "Prediction.yml", root / "Predictions_single_b")
    run_prediction([member_a, member_b], root / "PredictionTTA.yml", root / "Predictions_ensemble")
    run_prediction([member_a, member_b], root / "PredictionTTASum.yml", root / "Predictions_ensemble_sum")
    run_prediction([member_a, member_b], root / "PredictionSqueezeSum.yml", root / "Predictions_squeeze_sum")

    # The same ensembles with their members resident, the rank run IN-PROCESS so the stubs stay visible:
    # the room is stubbed (a CPU run), the loads counted, and the last run's first attempt runs out of memory at its
    # second batch.
    os.environ["KONFAI_OVERWRITE"] = "True"
    os.environ["KONFAI_VERBOSE"] = "False"
    vram_module.resident_room = lambda device: float("inf")
    record = {}
    runs = {
        "mean": ("PredictionTTA.yml", "Predictions_resident", False),
        "sum": ("PredictionTTASum.yml", "Predictions_resident_sum", False),
        "oom": ("PredictionTTA.yml", "Predictions_resident_oom", True),
    }
    for label, (prediction_file, predictions_dir, oom_first) in runs.items():
        record[label] = run_resident([member_a, member_b], root / prediction_file, root / predictions_dir, oom_first)
        (root / "resident.json").write_text(json.dumps(record), encoding="utf-8")


def run_resident(models, prediction_file: Path, predictions_dir: Path, oom_first: bool) -> dict:
    """One in-process prediction: the member loads it made and, per attempt, whether its members were resident and
    the cases it ran."""
    loads, attempts, cases = [], [], []
    load, run, step = Network.load, predictor_loop._Predictor.run, predictor_loop._Predictor._step

    def counted_load(self, *args, **kwargs):
        loads.append(self.get_name())
        return load(self, *args, **kwargs)

    def recorded_run(self):
        attempts.append(getattr(self.model_composite.module, "_resident", None) is not None)
        cases.append([])
        return run(self)

    def recorded_step(self, batch_sample):
        if oom_first and len(attempts) == 1 and cases[0]:
            raise torch.cuda.OutOfMemoryError("forced OOM: pretend the resident members leave no room")
        cases[-1] = list(dict.fromkeys([*cases[-1], *next(iter(batch_sample.values())).name]))
        return step(self, batch_sample)

    Network.load, predictor_loop._Predictor.run = counted_load, recorded_run
    predictor_loop._Predictor._step = recorded_step
    try:
        predictor = build_predict(models=models, prediction_file=prediction_file, predictions_dir=predictions_dir)
        with predictor as configured:
            configured.setup(1)
            configured(0)
    finally:
        Network.load, predictor_loop._Predictor.run, predictor_loop._Predictor._step = load, run, step
    return {"loads": len(loads), "attempts": attempts, "cases": cases}


if __name__ == "__main__":
    main()
'''


def _write_tta_prediction_configs(experiment_dir: Path, dataset_dir: Path) -> None:
    base = (experiment_dir / "Prediction.yml").read_text(encoding="utf-8")
    tta = replace_once(base, "    augmentations: None", TTA_AUGMENTATIONS_BLOCK)
    (experiment_dir / "PredictionTTA.yml").write_text(tta, encoding="utf-8")

    # Same ensemble + TTA, but the TTA branches are concatenated and summed instead of
    # averaged: the output doubles only if both TTA branches were actually produced.
    tta_sum = replace_once(tta, "        after_reduction_transforms: None", TTA_SUM_AFTER_REDUCTION_BLOCK)
    tta_sum = replace_once(tta_sum, "        reduction: Mean", "        reduction: Concat")
    tta_sum = replace_once(tta_sum, "        Mean: {}", "        Concat: {}")
    (experiment_dir / "PredictionTTASum.yml").write_text(tta_sum, encoding="utf-8")

    # The 2-D model on the middle slices, which the input chain squeezes, its two members concatenated and summed: the
    # stack then has as many axes as the cases' header names.
    slices = experiment_dir / "Slices"
    for case in case_names(dataset_dir):
        (slices / case).mkdir(parents=True)
        mr = SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(dataset_dir / case / "MR.mha")))
        write_image(slices / case / "MR.mha", mr[1:2], SimpleITK.sitkFloat32)
    squeezed = replace_once(base, f"{dataset_dir}:a:mha", f"{slices}:a:mha")
    squeezed = replace_once(
        squeezed,
        "            transforms: None\n            patch_transforms: None",
        "            transforms:\n              Squeeze:\n                dim: 1\n                inverse: true\n"
        "            patch_transforms: None",
    )
    squeezed = replace_once(squeezed, "      patch_size: [1, 16, 16]", "      patch_size: [16, 16]")
    squeezed = replace_once(squeezed, "        after_reduction_transforms: None", TTA_SUM_AFTER_REDUCTION_BLOCK)
    squeezed = replace_once(squeezed, "  combine: Mean", "  combine: Concat")
    (experiment_dir / "PredictionSqueezeSum.yml").write_text(squeezed, encoding="utf-8")


@pytest.fixture(scope="module")
def ensemble_experiment(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Train once, then run the single-model, ensemble+TTA, and ensemble+TTA-sum predictions."""
    experiment_dir = tmp_path_factory.mktemp("ensemble_tta") / "experiment"
    paths = prepare_experiment_dir(experiment_dir, TRAIN_NAME)
    _write_tta_prediction_configs(experiment_dir, paths["dataset_dir"])

    runner_path = experiment_dir / "run_ensemble_tta.py"
    runner_path.write_text(RUNNER_SOURCE.replace("__TRAIN_NAME__", TRAIN_NAME), encoding="utf-8")
    run_workflow([sys.executable, str(runner_path)], experiment_dir)
    return {
        "experiment_dir": experiment_dir,
        "dataset_dir": paths["dataset_dir"],
        "single_a": experiment_dir / "Predictions_single_a",
        "single_b": experiment_dir / "Predictions_single_b",
        "ensemble": experiment_dir / "Predictions_ensemble",
        "ensemble_sum": experiment_dir / "Predictions_ensemble_sum",
        "squeeze_sum": experiment_dir / "Predictions_squeeze_sum",
        "resident": experiment_dir / "Predictions_resident",
        "resident_sum": experiment_dir / "Predictions_resident_sum",
        "resident_oom": experiment_dir / "Predictions_resident_oom",
    }


def _read_prediction(predictions_dir: Path, case: str) -> np.ndarray:
    path = prediction_path(predictions_dir, TRAIN_NAME, case)
    return SimpleITK.GetArrayFromImage(SimpleITK.ReadImage(str(path))).astype(np.float64)


def test_ensemble_tta_prediction_completes_for_every_case(ensemble_experiment: dict[str, Path]) -> None:
    """The M=2/T=2 prediction writes one finite, correctly shaped volume per case.

    With TTA declared, ``OutputDataset.is_done`` only fires once accumulators exist for both
    augmentation indices, so a TTA pipeline that crashes or never emits the augmented branch
    leaves no output file at all.
    """
    for case in case_names(ensemble_experiment["dataset_dir"]):
        ensemble = _read_prediction(ensemble_experiment["ensemble"], case)
        assert ensemble.shape == (3, 16, 16), case
        assert np.isfinite(ensemble).all(), case

    executed_config = (ensemble_experiment["ensemble"] / TRAIN_NAME / "Prediction.yml").read_text(encoding="utf-8")
    assert "Flip:" in executed_config and "f_prob:" in executed_config
    assert "augmentations: None" not in executed_config


def test_ensemble_mean_combines_both_members_with_identity_tta(ensemble_experiment: dict[str, Path]) -> None:
    """The ensemble output is the mean of both members, with the flip TTA exactly inverted."""
    for case in case_names(ensemble_experiment["dataset_dir"]):
        single_a = _read_prediction(ensemble_experiment["single_a"], case)
        single_b = _read_prediction(ensemble_experiment["single_b"], case)
        ensemble = _read_prediction(ensemble_experiment["ensemble"], case)

        # Preconditions keeping the oracle below discriminating: the perturbed member must
        # differ from the original, and the prediction must be spatially asymmetric so a
        # missing/incorrect TTA inverse flip cannot cancel out.
        assert np.abs(single_a - single_b).max() > 0.05, case
        assert np.abs(ensemble - ensemble[:, ::-1, ::-1]).max() > 0.02, case

        # The second checkpoint measurably contributed to the combined output.
        assert np.abs(ensemble - single_a).max() > 0.02, case

        # Pointwise model => flip TTA is an exact identity, so Mean-combine + Mean-reduce
        # must reproduce the average of the two single-model baselines (fp16 ensemble math
        # keeps the residual well below the tolerance).
        np.testing.assert_allclose(ensemble, (single_a + single_b) / 2.0, atol=5e-3, err_msg=case)


def test_tta_branches_are_materialized_by_concat_sum_reduction(ensemble_experiment: dict[str, Path]) -> None:
    """Summing the concatenated TTA branches doubles the output: T=2 branches really ran.

    Each TTA branch equals the model-combined mean ``(A + B) / 2``; the ``Concat`` reduction
    followed by the ``Sum`` transform therefore yields ``A + B``. If the augmented branch
    were silently dropped (T=1), the output would be ``(A + B) / 2`` instead: off by a
    factor of two, far outside the tolerance.
    """
    for case in case_names(ensemble_experiment["dataset_dir"]):
        single_a = _read_prediction(ensemble_experiment["single_a"], case)
        single_b = _read_prediction(ensemble_experiment["single_b"], case)
        summed = _read_prediction(ensemble_experiment["ensemble_sum"], case)

        assert summed.shape == (3, 16, 16), case
        assert np.isfinite(summed).all(), case
        np.testing.assert_allclose(summed, single_a + single_b, atol=1e-2, err_msg=case)
        assert np.abs(summed - (single_a + single_b) / 2.0).max() > 0.05, case


def test_a_sum_folds_the_concat_stack_of_a_case_squeezed_short_of_its_header(
    ensemble_experiment: dict[str, Path],
) -> None:
    """A ``Concat`` of two members on a case the input chain squeezed to the model's two axes has as many axes as the
    case's header names; ``Sum`` still takes the stack's axis away: one slice holding ``A + B``."""
    for case in case_names(ensemble_experiment["dataset_dir"]):
        path = ensemble_experiment["squeeze_sum"] / TRAIN_NAME / "Dataset" / case / "sCT.mha"
        image = SimpleITK.ReadImage(str(path))
        assert (image.GetSize(), image.GetNumberOfComponentsPerPixel()) == ((16, 16, 1), 1), case
        single = _read_prediction(ensemble_experiment["single_a"], case) + _read_prediction(
            ensemble_experiment["single_b"], case
        )
        summed = _read_prediction(ensemble_experiment["squeeze_sum"], case)
        np.testing.assert_allclose(summed, single[1:2], atol=1e-2, err_msg=case)


def test_resident_members_load_once_and_predict_the_reloading_bits(ensemble_experiment: dict[str, Path]) -> None:
    """Kept resident, each member loads once per run instead of once per batch, and the Mean and the
    Concat-summed predictions are the reloading runs' to the bit."""
    record = json.loads((ensemble_experiment["experiment_dir"] / "resident.json").read_text(encoding="utf-8"))
    names = case_names(ensemble_experiment["dataset_dir"])
    assert record["mean"] == {"loads": 2, "attempts": [True], "cases": [names]}
    assert record["sum"] == {"loads": 2, "attempts": [True], "cases": [names]}
    for case in names:
        for resident, reference in (("resident", "ensemble"), ("resident_sum", "ensemble_sum")):
            np.testing.assert_array_equal(
                _read_prediction(ensemble_experiment[resident], case),
                _read_prediction(ensemble_experiment[reference], case),
                err_msg=f"{resident} {case}",
            )


def test_an_ensemble_out_of_memory_restarts_with_its_members_reloaded(ensemble_experiment: dict[str, Path]) -> None:
    """Out of memory with its members resident, a rank restarts as a reloading ensemble does, on the cases it had not
    written, to the same bits."""
    record = json.loads((ensemble_experiment["experiment_dir"] / "resident.json").read_text(encoding="utf-8"))
    assert record["oom"]["attempts"] == [True, False]
    names = case_names(ensemble_experiment["dataset_dir"])
    began, again = record["oom"]["cases"]
    assert again and began[0] not in again and sorted({*began, *again}) == names
    for case in names:
        np.testing.assert_array_equal(
            _read_prediction(ensemble_experiment["resident_oom"], case),
            _read_prediction(ensemble_experiment["ensemble"], case),
            err_msg=case,
        )
