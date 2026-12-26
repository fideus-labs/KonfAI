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

"""``konfai-apps inspect``: KonfAI Scout looks at a result of an app, which says its task and what its labels are
called. Read by Scout's heuristic: no model, no GPU."""

import json
import os
import shutil
from pathlib import Path

import pytest

pytest.importorskip("konfai_scout")

from konfai_apps.app import KonfAIApp
from konfai_apps.errors import AppRepositoryError
from konfai_apps.interactive import journal_run
from konfai_scout.synthetic import segmentation_case


def _app(folder: Path, task: str) -> KonfAIApp:
    entry = {"display_name": "Volume", "volume_type": "VOLUME", "required": True}
    manifest = {
        "display_name": "Toy",
        "short_description": "A toy app.",
        "description": "A toy app.",
        "task": task,
        "tta": 0,
        "mc_dropout": 0,
        "models": [],
        "inputs": {"Volume": entry},
        "outputs": {"Segmentation": entry | {"volume_type": "SEGMENTATION"}},
        "terminology": {"1": {"name": "ball", "color": "#ff0000"}, "2": {"name": "box", "color": "#00ff00"}},
    }
    folder.mkdir()
    (folder / "app.json").write_text(json.dumps(manifest))
    return KonfAIApp(str(folder), False, False)


def test_a_result_is_inspected_as_the_app_declares_it(tmp_path: Path) -> None:
    files = segmentation_case(tmp_path / "case")[0].inputs
    out = tmp_path / "out"

    _app(tmp_path / "Toy", "segmentation").inspect(
        [[files["image"]], [files["prediction"]]], [[files["truth"]]], out, provider="mock"
    )

    report = json.loads((out / "P000" / "report.json").read_text())
    assert set(report["case"]["inputs"]) == {"image", "prediction", "truth"}  # what it read, what it wrote, --gt
    assert (report["case"]["task"], report["case"]["labels"]) == ("segmentation", {"1": "ball", "2": "box"})
    assert report["conclusion"]["verdict"] == "defective"  # the case's planted defects, measured on its reference
    assert (out / "P000" / "report.md").is_file() and not (out / "P000" / "work").exists()

    # a viewer's own numbering of the labels names them instead; a file of the user's in Scout's folder stays
    (out / "P000" / "work").mkdir()
    (out / "P000" / "work" / "notes.txt").touch()
    _app(tmp_path / "Named", "segmentation").inspect(
        [[files["image"]], [files["prediction"]]], None, out, provider="mock", labels="1=sphere,2=cube"
    )
    assert json.loads((out / "P000" / "report.json").read_text())["case"]["labels"] == {"1": "sphere", "2": "cube"}
    assert [file.name for file in (out / "P000" / "work").iterdir()] == ["notes.txt"]


def test_the_devices_of_the_process_are_its_own_again_after_an_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scout's own model is served on the run's GPU, named through the environment: put back when the run ends."""
    files = segmentation_case(tmp_path / "case")[0].inputs
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    app = _app(tmp_path / "Toy", "segmentation")
    with pytest.raises(AppRepositoryError, match="is given none"):  # --gpu left out: said before anything starts
        app.inspect([[files["image"]], [files["prediction"]]], None, tmp_path / "out", provider="scout", gpu=[])
    assert not (tmp_path / "out").exists()
    monkeypatch.setenv("PATH", str(tmp_path))  # no vLLM there: the run stops once the GPU is its server's
    with pytest.raises(AppRepositoryError, match="vLLM"):
        app.inspect([[files["image"]], [files["prediction"]]], None, tmp_path / "out", provider="scout", gpu=[1])

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_what_scout_cannot_inspect_is_refused_before_it_reads(tmp_path: Path) -> None:
    files = segmentation_case(tmp_path / "case")[0].inputs
    run = [[files["image"]], [files["prediction"]]]

    with pytest.raises(AppRepositoryError, match="'detection', which Scout does not inspect"):
        _app(tmp_path / "Other", "detection").inspect(run, None, tmp_path / "out", provider="mock")
    app = _app(tmp_path / "Toy", "segmentation")
    with pytest.raises(AppRepositoryError, match="their counts differ: 2, 1"):
        app.inspect([[files["image"], files["truth"]], [files["prediction"]]], None, tmp_path / "out", provider="mock")
    with pytest.raises(AppRepositoryError, match="is inspected from its image and its prediction"):
        app.inspect(run[:1], None, tmp_path / "out", provider="mock")
    with pytest.raises(AppRepositoryError, match="allow_cloud_images"):  # no view leaves the machine unasked
        app.inspect(run, None, tmp_path / "out", provider="codex")
    assert not (tmp_path / "out").exists()


def test_a_pipeline_evaluates_and_inspects_what_this_run_predicted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``pipeline``: ``gt`` scores, and ``inspect`` reads, the app's output of each case as this run wrote it; what an
    earlier run left in the same output is not this run's."""
    files = segmentation_case(tmp_path / "case")[0].inputs
    app, out = _app(tmp_path / "Toy", "segmentation"), tmp_path / "out"
    evaluated: list = []

    def infer(folder: str):  # the app's prediction of the case, where konfai-apps collects it, and its journal
        def run(inputs, output, **_):
            (output / folder / "P000").mkdir(parents=True)
            shutil.copy(files["prediction"], output / folder / "P000" / "Segmentation.mha")
            journal_run(output, {}, inputs, [], roots=[output / folder])

        return run

    monkeypatch.setattr(app, "evaluate", lambda inputs, *args, **kwargs: evaluated.append(inputs))
    monkeypatch.setattr(app, "infer", infer("Earlier"))
    app.pipeline([[files["image"]]], [[files["truth"]]], out, uncertainty=False)
    monkeypatch.setattr(app, "infer", infer("Toy"))
    app.pipeline([[files["image"]]], [[files["truth"]]], out, uncertainty=False, inspect="mock")

    earlier, predicted = (out / "Predictions" / folder / "P000" / "Segmentation.mha" for folder in ("Earlier", "Toy"))
    assert evaluated == [[[earlier]], [[predicted]]]
    report = json.loads((out / "Inspections" / "P000" / "report.json").read_text())
    assert set(report["case"]["inputs"]) == {"image", "prediction", "truth"}
    assert report["case"]["inputs"]["prediction"]["path"] == str(predicted)


def test_a_pipeline_refuses_an_output_that_holds_two_stacks_of_one_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The uncertainty reads one stack a case: the stack an earlier run left beside this run's is not taken for a
    second case."""
    files = segmentation_case(tmp_path / "case")[0].inputs
    app, out = _app(tmp_path / "Toy", "segmentation"), tmp_path / "out"

    def infer(inputs, output, **_):
        for folder in ("Earlier", "Toy"):
            (output / folder / "P000").mkdir(parents=True)
            shutil.copy(files["prediction"], output / folder / "P000" / "InferenceStack.mha")
        journal_run(output, {}, inputs, [], roots=[output / "Toy"])

    monkeypatch.setattr(app, "infer", infer)
    monkeypatch.setattr(app, "uncertainty", lambda *args, **kwargs: pytest.fail("the uncertainty ran"))
    with pytest.raises(AppRepositoryError, match="Case 'P000' has 2 inference stacks"):
        app.pipeline([[files["image"]]], None, out)
