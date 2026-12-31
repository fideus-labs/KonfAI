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

"""``Patch.mode: resample`` in prediction: a case over ``max_voxels``, or one that runs out of memory, runs whole
on a coarser grid, and its prediction lands back on the case's own grid, never cut into patches. Tile mode on the
same forced out-of-memory still cuts (``test_konfai_auto_patch_prediction``)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from harness import case_names, prediction_path, prepare_experiment_dir, replace_once, run_workflow

pytestmark = pytest.mark.integration

SimpleITK = pytest.importorskip("SimpleITK")

TRAIN_NAME = "RESAMPLEPATCH"

RUNNER_SOURCE = '''
import os
from pathlib import Path

import torch

import konfai.predictor.loop as predictor_loop
import konfai.predictor.workflow as predictor_workflow
import konfai.utils.vram as vram_module
from konfai.predictor import build_predict, predict
from konfai.utils.errors import KonfAIError
from harness import train_once

SHAPES = []
WINDOWS = []


def record_shapes(out_of_memory: int) -> None:
    """Record the grid each attempt runs on; the first ``out_of_memory`` attempts run out of it."""
    original_run = predictor_loop._Predictor.run

    def run(self):
        managers = next(iter(self.dataset.data.values()))
        SHAPES.append([list(manager.shapes[0]) for manager in managers])
        WINDOWS.append([len(manager.patch.get_patch_slices(0)) for manager in managers])
        if len(SHAPES) <= out_of_memory:
            raise torch.cuda.OutOfMemoryError("forced OOM")
        return original_run(self)

    predictor_loop._Predictor.run = run
    vram_module.transient_at_oom = lambda device: None
    vram_module.usable_after_oom = lambda device: 1.0


def run(config: str, out: str, checkpoint: Path) -> None:
    predictor = build_predict(models=[checkpoint], prediction_file=Path.cwd() / config, predictions_dir=Path.cwd() / out)
    with predictor as configured:
        configured.setup(1)
        configured(0)


def main() -> None:
    root = Path.cwd()
    checkpoint = train_once(root, "__TRAIN_NAME__")
    predict(models=[checkpoint], overwrite=True, gpu=[], cpu=1, quiet=True, tensorboard=False,
            prediction_file=root / "Prediction.yml", predictions_dir=root / "Predictions_reference")
    os.environ["KONFAI_OVERWRITE"] = "True"
    os.environ["KONFAI_VERBOSE"] = "False"
    original_run = predictor_loop._Predictor.run
    record_shapes(out_of_memory=0)
    run("PredictionBudget.yml", "Predictions_budget", checkpoint)
    budget = SHAPES[:]
    SHAPES.clear()
    predictor_loop._Predictor.run = original_run
    predictor_workflow.RESAMPLE_FLOOR_VOXELS = 64  # the toy cases hold 768 voxels
    record_shapes(out_of_memory=1)
    run("PredictionOom.yml", "Predictions_oom", checkpoint)
    out_of_memory = SHAPES[:]
    SHAPES.clear()
    ended = {}
    for name, config in (("one_size", "PredictionOneSize.yml"), ("whole", "PredictionWhole.yml")):
        predictor_loop._Predictor.run = original_run
        record_shapes(out_of_memory=5)
        try:
            run(config, f"Predictions_{name}", checkpoint)
        except (KonfAIError, torch.cuda.OutOfMemoryError) as error:  # KonfAI's own under Linux's host memory limit
            ended[name] = (SHAPES[:], str(error), WINDOWS[-1])
        SHAPES.clear()
    (root / "shapes.txt").write_text(repr({"budget": budget, "oom": out_of_memory, **ended}))


if __name__ == "__main__":
    main()
'''


@pytest.fixture(scope="module")
def resample_experiment(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    experiment_dir = tmp_path_factory.mktemp("resample_patch") / "experiment"
    paths = prepare_experiment_dir(experiment_dir, TRAIN_NAME)
    base = (experiment_dir / "Prediction.yml").read_text(encoding="utf-8")
    resample = replace_once(base, "patch_size: [1, 16, 16]", "patch_size: [1, 0, 0]\n      mode: resample")
    resample = replace_once(resample, "batch_size: 16", "batch_size: 1")
    budget = replace_once(resample, "extend_slice: 0", "extend_slice: 0\n      max_voxels: 200")
    (experiment_dir / "PredictionBudget.yml").write_text(budget, encoding="utf-8")
    (experiment_dir / "PredictionOom.yml").write_text(resample, encoding="utf-8")
    whole = replace_once(budget, "mode: resample", "mode: whole")
    (experiment_dir / "PredictionWhole.yml").write_text(whole, encoding="utf-8")
    stage = "transforms:\n              Resample:\n                shape: [3, 16, 16]\n            patch_transforms"
    one_size = replace_once(resample, "transforms: None\n            patch_transforms", stage)
    (experiment_dir / "PredictionOneSize.yml").write_text(one_size, encoding="utf-8")
    runner_path = experiment_dir / "run_resample_prediction.py"
    runner_path.write_text(RUNNER_SOURCE.replace("__TRAIN_NAME__", TRAIN_NAME), encoding="utf-8")
    run_workflow([sys.executable, str(runner_path)], experiment_dir)
    return {"dir": experiment_dir, "dataset_dir": paths["dataset_dir"]}


def _read(experiment_dir: Path, predictions: str, case: str):
    return SimpleITK.ReadImage(str(prediction_path(experiment_dir / predictions, TRAIN_NAME, case)))


def test_the_case_runs_coarse_and_whole_and_comes_back_on_its_own_grid(resample_experiment) -> None:
    shapes = eval((resample_experiment["dir"] / "shapes.txt").read_text())
    # Before the run, each case is coarsened to at most 200 voxels (3 x 16 x 16 = 768 on disk).
    assert all(np.prod(shape) <= 200 for shape in shapes["budget"][0])
    # Out of memory at full size, then once more at half the voxels at most.
    assert shapes["oom"][0] == [[3, 16, 16]] * len(shapes["oom"][0])
    assert all(np.prod(shape) <= 768 // 2 for shape in shapes["oom"][1])
    # and the plan the run finished on is the one it records, not the one it started with
    plan = json.loads((resample_experiment["dir"] / "Predictions_oom" / TRAIN_NAME / "Plan.json").read_text())
    assert plan["rank"] == 0 and plan["out_of_memory_restarts"] == 1 and plan["resample_voxels"] <= 768 // 2
    for predictions in ("Predictions_budget", "Predictions_oom"):
        for case in case_names(resample_experiment["dataset_dir"]):
            reference = _read(resample_experiment["dir"], "Predictions_reference", case)
            image = _read(resample_experiment["dir"], predictions, case)
            assert image.GetSize() == reference.GetSize(), case
            assert image.GetOrigin() == reference.GetOrigin(), case
            assert image.GetSpacing() == reference.GetSpacing(), case
            assert image.GetDirection() == reference.GetDirection(), case
            # A ramp, coarsened then interpolated back: close, not equal.
            np.testing.assert_allclose(
                SimpleITK.GetArrayFromImage(image), SimpleITK.GetArrayFromImage(reference), atol=0.25, err_msg=case
            )


def test_a_chain_that_brings_every_case_to_one_size_ends_on_the_memory_error(resample_experiment) -> None:
    """Coarsening the case leaves what the network reads as large: another run would ask for as much, for ever."""
    shapes = eval((resample_experiment["dir"] / "shapes.txt").read_text())
    attempts, refused, _ = shapes["one_size"]
    assert len(attempts) == 1 and "forced OOM" in refused


def test_a_whole_case_is_never_coarsened_nor_cut_and_ends_on_the_memory_error(resample_experiment) -> None:
    """``mode: whole``: the case stays on its own grid over the budget (200 voxels), and once memory runs out."""
    attempts, refused, windows = eval((resample_experiment["dir"] / "shapes.txt").read_text())["whole"]
    assert attempts == [[[3, 16, 16]] * len(attempts[0])] and "forced OOM" in refused
    assert windows == [3] * len(attempts[0])  # one a slice, each of the whole slice
