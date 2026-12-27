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

"""A prediction that runs out of memory after a case's first patches starts again: the case comes back to its own grid
as it does in a run that never ran out, its header still holding what the chain recorded."""

import sys
from pathlib import Path

import numpy as np
import pytest
from harness import case_names, prediction_path, prepare_experiment_dir, replace_once, run_workflow

pytestmark = pytest.mark.integration

SimpleITK = pytest.importorskip("SimpleITK")

TRAIN_NAME = "OOMRESTART"

RUNNER_SOURCE = '''
import os
from pathlib import Path

import torch

import konfai.predictor.loop as predictor_loop
import konfai.utils.vram as vram_module
from konfai.predictor import build_predict
from harness import train_once

STEPS = []


def install_forced_oom() -> None:
    """Run out of memory twice, at the third batch, while the outputs hold memory on the device."""
    original_step = predictor_loop._Predictor._step

    def step(self, batch_sample):
        STEPS.append(1)
        if len(STEPS) in (3, 6):
            for output in self.outputs_dataset.values():
                output._host_would_help = True
                output._host_only = False
            raise torch.cuda.OutOfMemoryError("forced")
        return original_step(self, batch_sample)

    predictor_loop._Predictor._step = step
    vram_module.transient_at_oom = lambda device: None


def run(root: Path, checkpoint: Path, predictions: str) -> None:
    predictor = build_predict(
        models=[checkpoint], prediction_file=root / "PredictionBack.yml", predictions_dir=root / predictions
    )
    with predictor as configured:
        configured.setup(1)
        configured(0)


def main() -> None:
    root = Path.cwd()
    checkpoint = train_once(root, "__TRAIN_NAME__")
    os.environ["KONFAI_OVERWRITE"] = "True"
    os.environ["KONFAI_VERBOSE"] = "False"
    run(root, checkpoint, "Predictions_reference")
    install_forced_oom()
    run(root, checkpoint, "Predictions_restarted")


if __name__ == "__main__":
    main()
'''


@pytest.fixture(scope="module", params=["false", "true"])
def restarted(tmp_path_factory: pytest.TempPathFactory, request) -> dict[str, Path]:
    """Train once, then predict through a chain that resamples, without and with two restarts."""
    experiment_dir = tmp_path_factory.mktemp("oom_restart") / "experiment"
    paths = prepare_experiment_dir(experiment_dir, TRAIN_NAME)
    text = (experiment_dir / "Prediction.yml").read_text(encoding="utf-8")
    chain = f"""transforms:
              Standardize:
                lazy: {request.param}
                inverse: false
              Resample:
                spacing: [0.7, 0.7, -1]
                align: extent
                inverse: true"""
    text = replace_once(
        text, "transforms: None\n            patch_transforms", f"{chain}\n            patch_transforms"
    )
    text = replace_once(text, "patch_size: [1, 16, 16]", "patch_size: [1, 8, 8]")
    text = replace_once(text, "batch_size: 16", "batch_size: 1")
    text = replace_once(text, "inverse_transform: false", "inverse_transform: true")
    (experiment_dir / "PredictionBack.yml").write_text(text, encoding="utf-8")
    runner_path = experiment_dir / "run_restarted_prediction.py"
    runner_path.write_text(RUNNER_SOURCE.replace("__TRAIN_NAME__", TRAIN_NAME), encoding="utf-8")
    run_workflow([sys.executable, str(runner_path)], experiment_dir)
    return {
        "dataset_dir": paths["dataset_dir"],
        "reference": experiment_dir / "Predictions_reference",
        "restarted": experiment_dir / "Predictions_restarted",
    }


def test_a_restarted_case_comes_back_to_its_own_grid(restarted: dict[str, Path]) -> None:
    for case in case_names(restarted["dataset_dir"]):
        reference = SimpleITK.ReadImage(str(prediction_path(restarted["reference"], TRAIN_NAME, case)))
        found = SimpleITK.ReadImage(str(prediction_path(restarted["restarted"], TRAIN_NAME, case)))
        assert found.GetSize() == reference.GetSize(), case
        assert found.GetSpacing() == reference.GetSpacing(), case
        assert found.GetOrigin() == reference.GetOrigin(), case
        np.testing.assert_array_equal(
            SimpleITK.GetArrayFromImage(found), SimpleITK.GetArrayFromImage(reference), err_msg=case
        )
