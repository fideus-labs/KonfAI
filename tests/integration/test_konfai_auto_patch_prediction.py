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

"""VRAM auto-patching in prediction (``patch_size`` with free ``0`` axes): an OOM mid-run must
shrink the free axes, re-plan the grid, restart, and produce a prediction byte-identical to the
whole-volume run. The model is pointwise (1x1 conv) and the overlap 0, so patched == whole holds
exactly and any grid/mapping/accumulation mistake shows up as a voxel difference."""

import sys
from pathlib import Path

import numpy as np
import pytest
from harness import case_names, prediction_path, prepare_experiment_dir, replace_once, run_workflow

pytestmark = pytest.mark.integration

SimpleITK = pytest.importorskip("SimpleITK")

TRAIN_NAME = "AUTOPATCH"

RUNNER_SOURCE = '''
import os
import weakref
from pathlib import Path

import torch

import konfai.predictor as predictor_module
import konfai.predictor.loop as predictor_loop
import konfai.utils.vram as vram_module
from konfai.predictor import build_predict, predict
from harness import train_once

ATTEMPTS = []
HELD = []


def install_auto_patch_probes() -> None:
    """Force the first two attempts to OOM and stub the CUDA readings (this is a CPU-only run)."""
    original_run = predictor_loop._Predictor.run

    def run_with_forced_oom(self):
        ATTEMPTS.append((self.batch, list(self.dataset.get_patch_config()[0])))
        if len(ATTEMPTS) <= 2:
            activations = torch.ones(1)
            HELD.append(weakref.ref(activations))
            raise torch.cuda.OutOfMemoryError("forced OOM: pretend the full-slice forward does not fit")
        return original_run(self)

    predictor_loop._Predictor.run = run_with_forced_oom

    def transient_at_oom(device):
        assert HELD[-1]() is None, "the failed step's tensors are still held when its memory is read"

    vram_module.transient_at_oom = transient_at_oom
    vram_module.usable_after_oom = lambda device: 1.0


def main() -> None:
    root = Path.cwd()
    checkpoint = train_once(root, "__TRAIN_NAME__")
    predict(
        models=[checkpoint],
        overwrite=True,
        gpu=[],
        cpu=1,
        quiet=True,
        tensorboard=False,
        prediction_file=root / "Prediction.yml",
        predictions_dir=root / "Predictions_reference",
    )
    # The workflow normally runs in a spawned child, where a monkeypatch would not survive; run the
    # single rank IN-PROCESS so the forced OOM and the stubbed VRAM readings stay visible.
    os.environ["KONFAI_OVERWRITE"] = "True"
    os.environ["KONFAI_VERBOSE"] = "False"
    install_auto_patch_probes()
    predictor = build_predict(
        models=[checkpoint],
        prediction_file=root / "PredictionAuto.yml",
        predictions_dir=root / "Predictions_auto",
    )
    with predictor as configured:
        configured.setup(1)
        configured(0)
    # Attempt 1: the free axes at full extent; attempt 2: half the batch, the patches whole; attempt 3: one more
    # patch along the first free axis, its 16 voxels cut into two equal parts (the pinned Z=1 never moves).
    # Anything else means the restart loop did not do its job.
    if ATTEMPTS != [(2, [1, 0, 0]), (1, [1, 0, 0]), (1, [1, 8, 16])]:
        raise RuntimeError(f"unexpected restart sequence: {ATTEMPTS}")


if __name__ == "__main__":
    main()
'''


@pytest.fixture(scope="module")
def auto_patch_experiment(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Train once, predict whole-slice (reference), then with a forced-OOM auto-patch restart."""
    experiment_dir = tmp_path_factory.mktemp("auto_patch") / "experiment"
    paths = prepare_experiment_dir(experiment_dir, TRAIN_NAME)
    base = (experiment_dir / "Prediction.yml").read_text(encoding="utf-8")
    auto = replace_once(base, "patch_size: [1, 16, 16]", "patch_size: [1, 0, 0]")
    auto = replace_once(auto, "overlap: None", "overlap: 0")
    auto = replace_once(auto, "batch_size: 16", "batch_size: 2")
    (experiment_dir / "PredictionAuto.yml").write_text(auto, encoding="utf-8")

    runner_path = experiment_dir / "run_auto_patch_prediction.py"
    runner_path.write_text(RUNNER_SOURCE.replace("__TRAIN_NAME__", TRAIN_NAME), encoding="utf-8")
    run_workflow([sys.executable, str(runner_path)], experiment_dir)
    return {
        "dataset_dir": paths["dataset_dir"],
        "reference": experiment_dir / "Predictions_reference",
        "auto": experiment_dir / "Predictions_auto",
    }


def test_auto_patch_restart_is_voxel_identical_to_whole_volume(auto_patch_experiment: dict[str, Path]) -> None:
    for case in case_names(auto_patch_experiment["dataset_dir"]):
        reference = SimpleITK.ReadImage(str(prediction_path(auto_patch_experiment["reference"], TRAIN_NAME, case)))
        auto = SimpleITK.ReadImage(str(prediction_path(auto_patch_experiment["auto"], TRAIN_NAME, case)))
        assert auto.GetOrigin() == reference.GetOrigin(), case
        assert auto.GetSpacing() == reference.GetSpacing(), case
        assert auto.GetDirection() == reference.GetDirection(), case
        reference_array = SimpleITK.GetArrayFromImage(reference)
        auto_array = SimpleITK.GetArrayFromImage(auto)
        assert auto_array.dtype == reference_array.dtype, case
        np.testing.assert_array_equal(auto_array, reference_array, err_msg=case)
