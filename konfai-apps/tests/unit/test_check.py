# Copyright (c) 2025 Valentin Boussot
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

"""``konfai-apps check``: what it reads of a run's log. The run itself is checked in the integration tests."""

import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import pytest
from konfai.utils.dataset import Attribute, Dataset
from konfai_apps.check import _run, killed, make_case, stage_training, streaming, unstated

_STREAMED = (
    "[KonfAI] streaming: case 'P000' takes the streamed path: every stage after the reduction runs slab by slab into"
    " the output.\n"
)
_BUFFERED = "[KonfAI] streaming: case 'P000' takes the buffered path: its region pipe could not be planned (x).\n"
_TAIL = "[KonfAI] streaming: case 'P000' runs its tail whole-volume on the buffer.\n"
_WHOLE = (
    "[KonfAI] streaming: case 'P000' takes the whole-volume path: the reduction Median is not pixel-local."
    " Reported once per reason.\n"
)
_READ = (
    "[KonfAI] CT: a patch cannot be read as a region, so a case is materialized whole to serve its patches."
    " Normalize measures its own input.\n"
)


@pytest.mark.parametrize(
    ("log", "level", "said"),
    [
        ("[KonfAI] Running on CPU (1 worker)\n", "unsaid", ""),
        (_STREAMED, "streamed", "every stage after the reduction runs slab by slab into the output"),
        # A plan that streams, then a pipe that falls back: the furthest from streaming is the level.
        (_STREAMED + _BUFFERED, "buffered", "its region pipe could not be planned (x)"),
        (_TAIL, "buffered", "runs its tail whole-volume on the buffer"),
        (_STREAMED + _WHOLE, "whole", "the reduction Median is not pixel-local"),
    ],
)
def test_streaming_reads_the_level_konfai_said(log: str, level: str, said: str) -> None:
    found, words = streaming(log)
    assert found == level
    assert said in words


def test_streaming_says_which_input_is_read_whole() -> None:
    level, said = streaming(_STREAMED + _READ + _READ)
    assert level == "buffered"  # its output streams, its input is held whole
    assert said.count("CT is materialized whole to serve its patches. Normalize measures its own input") == 1


def test_killed_names_the_signal() -> None:
    assert killed(0) == "" and killed(1) == ""
    assert killed(-9) == "killed (memory)" == killed(137)
    assert killed(-signal.SIGTERM) == f"killed (signal {int(signal.SIGTERM)})"


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="no process group to end")
def test_a_command_out_of_time_takes_what_it_started_with_it(tmp_path: Path) -> None:
    child = "import subprocess, sys; p = subprocess.Popen(['sleep', '60']); print(p.pid, flush=True); p.wait()"
    code, said = _run([sys.executable, "-c", child], tmp_path / "log", timeout=3)
    assert code == 124 and "timed out" in said
    started = int((tmp_path / "log").read_text())
    for _ in range(50):  # killed at once, reaped by init a moment later
        try:
            if psutil.Process(started).status() == psutil.STATUS_ZOMBIE:
                return
        except psutil.NoSuchProcess:
            return
        time.sleep(0.1)
    os.kill(started, signal.SIGKILL)
    pytest.fail("the process the command started outlived it")


def test_a_config_that_leaves_defaults_out_says_what_a_run_adds(tmp_path: Path) -> None:
    config = tmp_path / "Evaluation.yml"
    config.write_text("Evaluator:\n  train_name: app\n")
    said = unstated(config, "EVALUATION", tmp_path / "log", timeout=120)
    assert said.startswith("a run adds ") and "konfai EVALUATION --init" in said
    assert unstated(config, "EVALUATION", tmp_path / "log", timeout=120) == ""  # completed, it is what a run leaves
    assert unstated(config, "NO_WORKFLOW", tmp_path / "log", timeout=120)  # what stopped it, never a complete config


def test_a_runner_that_is_not_there_fails_its_line(tmp_path: Path) -> None:
    code, said = _run(["no-such-runner"], tmp_path / "log", timeout=3)
    assert code == 127 and "no-such-runner" in said


def test_a_training_is_staged_from_any_format_konfai_reads(tmp_path: Path) -> None:
    pytest.importorskip("ngff_zarr")
    header = Attribute()
    for key, value in (("Origin", [1.0, 2.0, 3.0]), ("Spacing", [0.5, 1.0, 2.0]), ("Direction", np.eye(3).ravel())):
        header[key] = np.asarray(value)
    volume = np.arange(4 * 5 * 6, dtype=np.int16).reshape(1, 4, 5, 6)
    given = Dataset(str(tmp_path / "given"), "omezarr")
    given.write("CT", "case", volume, header)
    given.write("SEG", "case", (volume > 60).astype(np.uint8), header)
    config = tmp_path / "Config.yml"
    config.write_text(
        "Trainer:\n  Dataset:\n    dataset_filenames: ['./Dataset:mha']\n    groups_src:\n"
        "      IMAGE: {groups_dest: {IMAGE: {}}}\n      LABEL: {groups_dest: {LABEL: {is_input: false}}}\n"
    )
    stage_training(
        config, tmp_path / "given/case/CT.ome.zarr", tmp_path / "given/case/SEG.ome.zarr", tmp_path / "train"
    )
    staged = Dataset(str(tmp_path / "train"), "mha")
    for case in ("CASE_000", "CASE_001"):
        assert np.array_equal(staged.read_data("IMAGE", case)[0], volume)
        assert np.array_equal(staged.read_data("LABEL", case)[0], volume > 60)


def test_a_case_is_made_of_the_inputs_an_app_requires(tmp_path: Path) -> None:
    volume, mask = {"volume_type": "VOLUME", "required": True}, {"volume_type": "SEGMENTATION", "required": True}
    optional = {"volume_type": "SEGMENTATION", "required": False}
    case = make_case({"Fixed": volume, "Moving": volume, "Mask": mask, "Other": optional}, tmp_path)
    assert case is not None and [Path(group[0]).name for group in case] == ["Fixed.mha", "Moving.mha", "Mask.mha"]
    made = Dataset(str(tmp_path), "mha")
    fixed, moving = (made.read_data(name, "CASE")[0] for name in ("Fixed", "Moving"))
    assert fixed.shape == moving.shape == (1, 64, 64, 64) and not np.array_equal(fixed, moving)
    assert set(np.unique(made.read_data("Mask", "CASE")[0])) == {0, 1}
    assert make_case({"Points": {"volume_type": "FIDUCIALS", "required": True}}, tmp_path) is None
