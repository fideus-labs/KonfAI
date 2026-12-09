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

"""The shared live-log parser, one source of truth for Studio's feed and read_live_metrics."""

from konfai.utils.live_control import answer
from konfai_mcp.live_parse import (
    parse_host_stats,
    parse_live_control,
    parse_live_metric_line,
    parse_live_progress,
)

TRAIN_LINE = (
    "Training : Loss (UNetpp5(0.001000) : MAE(1.00) : 0.012225 SAM_Perceptual(1.00) : 0.080258) "
    "GPU([0]) Memory GPU (19.55G (76.22 %)) | Memory (33.96G (27.60 %)):  16% 335/2130 "
    "[19:06<1:03:43,  2.13s/it]"
)
CACHING_LINE = (
    "Caching Train: Memory (18.62G (15.10 %)) | Memory forecast (114.78G (93.34 %)) | "
    "CPU (23.60 %):   5%|5         | 3/60 [00:01<00:31,  1.81it/s]"
)
EVAL_LINE = (
    "Metric TRAIN : PRED:SEG:Dice: 0.9123 | PRED:SEG:HD95: 3.4210:  50%|#####     | 5/10 [00:04<00:04,  1.30it/s]"
)


def test_training_line_parses_metrics_lr_and_both_memories() -> None:
    entry = parse_live_metric_line(TRAIN_LINE)
    assert entry is not None
    assert entry["stage"] == "Training"
    assert entry["flat_metrics"]["UNetpp5:MAE"] == 0.012225
    assert entry["flat_metrics"]["UNetpp5:SAM_Perceptual"] == 0.080258
    assert entry["models"][0]["lr"] == 0.001
    # GPU and process memory are distinct readouts on the same line, both must be picked up.
    assert entry["memory_gpu_gb"] == 19.55
    assert entry["memory_gpu_percent"] == 76.22
    assert entry["memory_gb"] == 33.96
    assert entry["progress"]["step"] == 335
    assert entry["progress"]["total"] == 2130
    assert entry["progress"]["rate_unit"] == "s/it"


def test_evaluation_line_becomes_live_metrics() -> None:
    entry = parse_live_metric_line(EVAL_LINE)
    assert entry is not None
    assert entry["stage"] == "Evaluation"
    assert entry["label"] == "Metric TRAIN"
    # Keys keep their output:target:Name identity even though ':' also separates the pair from its value.
    assert entry["flat_metrics"]["PRED:SEG:Dice"] == 0.9123
    assert entry["flat_metrics"]["PRED:SEG:HD95"] == 3.4210
    assert entry["progress"]["step"] == 5


def test_evaluation_split_case_is_normalised() -> None:
    entry = parse_live_metric_line("Metric VALIDATION : A:B:Dice: 0.5:  10%|#| 1/10 [00:00<00:09,  1.0it/s]")
    assert entry is not None
    assert entry["label"] == "Metric VALIDATION"
    assert entry["flat_metrics"]["A:B:Dice"] == 0.5


def test_caching_line_has_no_metrics_only_progress_and_host() -> None:
    # A metric-less phase: the metric parser declines, but progress + host stats still read.
    assert parse_live_metric_line(CACHING_LINE) is None
    progress = parse_live_progress(CACHING_LINE)
    assert progress is not None and progress["step"] == 3 and progress["total"] == 60
    host = parse_host_stats(CACHING_LINE)
    assert host["memory_gb"] == 18.62
    assert host["cpu_percent"] == 23.60
    assert "memory_gpu_gb" not in host  # no GPU readout on a caching line


def test_process_memory_not_confused_with_gpu_memory() -> None:
    host = parse_host_stats("… Memory GPU (19.55G (76.22 %)) | Memory (33.96G (27.60 %)) …")
    assert host["memory_gpu_gb"] == 19.55
    assert host["memory_gb"] == 33.96


def test_blank_and_unrelated_lines_return_none() -> None:
    assert parse_live_metric_line("") is None
    assert parse_live_metric_line("[konfai-mcp] job started") is None


def test_core_host_stat_emitters_parse_as_host_stats() -> None:
    """parse_host_stats matches the literal f-strings core emits (environment.get_memory_info /
    get_cpu_info / gpu_info). A harmless rewording in core would pass every suite while silently
    blanking Studio's RAM/GPU charts, so the real emitter output is fed through the parser here."""
    from konfai.utils.runtime import environment

    line = f"Caching Train: {environment.get_memory_info()} | {environment.get_cpu_info()}: 5% 3/60"
    stats = parse_host_stats(line)
    assert {"memory_gb", "memory_percent", "cpu_percent"} <= set(stats)
    assert stats["memory_gb"] > 0

    # gpu_info reads NVML, which the konfai runtime initialises before emitting; without a usable
    # GPU the RAM/CPU contract above still holds.
    try:
        import pynvml

        pynvml.nvmlInit()
        gpu_line = environment.gpu_info()
    except Exception:
        gpu_line = ""
    if gpu_line:
        gpu_stats = parse_host_stats(f"Training : Loss (x : 0.1) {gpu_line} | {environment.get_memory_info()}: 1/10")
        assert {"memory_gpu_gb", "memory_gpu_percent"} <= set(gpu_stats)


def test_a_repeated_criterion_keeps_its_occurrence_name() -> None:
    # Two criteria of one class on one output and target log as Dice and Dice#2.
    line = "Training : Loss (UNet(0.001000) : Dice(1.00) : 0.300000 Dice#2(1.00) : 0.400000) :  1% 1/100"
    entry = parse_live_metric_line(line)
    assert entry is not None
    assert entry["flat_metrics"] == {"UNet:Dice": 0.3, "UNet:Dice#2": 0.4}


def test_an_answer_reads_back_as_what_the_trainer_did_with_the_request() -> None:
    changes = [{"key": "lr", "from": 0.001, "to": 1e-05}, {"key": "it_validation", "from": 100, "to": 50}]

    # A progress bar's escape codes may share the line.
    sent = "2026-12-06T16:21:27+01:00"
    assert parse_live_control("\x1b[2K" + answer(3, 240, changes, who="studio-panel", when=sent)) == {
        "revision": 3,
        "source": "studio-panel",
        "sent": sent,
        "it": 240,
        "changes": changes,
        "refused": None,
    }
    assert parse_live_control(answer(3, 240, changes))["source"] is None  # a request that named nobody
    undated = parse_live_control(answer(3, 240, changes, who="me", when="yesterday (at noon)"))  # not a time: left out
    assert (undated["source"], undated["sent"], undated["changes"]) == ("me", None, changes)
    assert parse_live_control(answer(4, 260, []))["changes"] == []
    refused = parse_live_control(answer(5, 280, [], "lr must be positive, not -1.0 -> 2"))
    assert (refused["refused"], refused["changes"]) == ("lr must be positive, not -1.0 -> 2", [])
    assert parse_live_control("Training : 12%| 3/25") is None
