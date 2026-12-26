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

import asyncio
import json
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import fastmcp
import numpy as np
import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from konfai_mcp import runner as mcp_runner  # noqa: E402
from konfai_mcp.server_experiments import SessionService  # noqa: E402
from konfai_mcp.server_jobs import JobRegistry  # noqa: E402
from konfai_mcp.workspace import WorkspaceLayout, run_config_path  # noqa: E402
from mcp_test_helpers import yaml_dump  # noqa: E402


def _service(tmp_path: Path) -> SessionService:
    repo_root = Path(__file__).resolve().parents[2]
    layout = WorkspaceLayout(tmp_path)
    layout.ensure_session_workspace()
    return SessionService(
        examples_root=repo_root / "examples",
        workspace_layout=layout,
        job_registry=JobRegistry(workspace_layout=layout),
    )


def test_a_ready_transform_is_offered_like_every_other_workflow(tmp_path: Path) -> None:
    """Readiness is what Studio builds its buttons from, so a workflow missing from it is unreachable.

    Every other workflow gets a `run_*` in `next_actions` once its config is ready; transform got none,
    so `run_transform` and `plan_transform` existed as tools that nothing ever proposed. The plan comes
    first: this one writes a dataset, and the plan is what says how much and whether it would refuse.
    """
    service = _service(tmp_path)
    readiness = {
        "transform": True,
        "configs_present": dict.fromkeys(service.ordered_workflows(), True),
        "blocked": {w: {"missing_paths": [], "missing_models": []} for w in service.ordered_workflows()},
    }

    actions = service._next_actions_for_readiness(readiness)

    assert actions.count("run_transform") == 1


def test_a_transform_that_is_not_ready_is_not_offered(tmp_path: Path) -> None:
    service = _service(tmp_path)
    readiness = {
        "transform": False,
        "configs_present": dict.fromkeys(service.ordered_workflows(), True),
        "blocked": {w: {"missing_paths": [], "missing_models": []} for w in service.ordered_workflows()},
    }

    actions = service._next_actions_for_readiness(readiness)

    assert "run_transform" not in actions


def test_default_prediction_checkpoint_is_scoped_to_the_run(tmp_path: Path) -> None:
    # In a sweep, Checkpoints/ holds several runs. The default checkpoint for run A's prediction must come
    # from Checkpoints/RUN_A, not the globally-newest .pt (which belongs to whichever run trained last).
    service = _service(tmp_path)
    checkpoints = service.workspace_layout.checkpoints_dir()
    (checkpoints / "RUN_A").mkdir(parents=True)
    (checkpoints / "RUN_B").mkdir(parents=True)
    run_a_ckpt = checkpoints / "RUN_A" / "epoch.pt"
    run_b_ckpt = checkpoints / "RUN_B" / "epoch.pt"
    run_a_ckpt.write_text("a", encoding="utf-8")
    run_b_ckpt.write_text("b", encoding="utf-8")
    os.utime(run_a_ckpt, (1000, 1000))  # older
    os.utime(run_b_ckpt, (2000, 2000))  # newer -> the globally-newest checkpoint

    # Scoped to RUN_A: its own checkpoint, NOT run B's newer one.
    assert service.discover_model_paths(run_name="RUN_A") == [run_a_ckpt]
    # Unscoped falls back to the global newest, used only when no run is known.
    assert service.discover_model_paths() == [run_b_ckpt]


def test_continuation_is_reserved_for_resume_within_its_run(tmp_path: Path) -> None:
    service = _service(tmp_path)
    checkpoints = service.workspace_layout.checkpoints_dir()
    run_a = checkpoints / "RUN_A"
    run_b = checkpoints / "RUN_B"
    run_a.mkdir(parents=True)
    run_b.mkdir()
    best = run_a / "best.pt"
    continuation = run_a / "resume_latest.pt"
    crash = run_a / "crash_2026_12_26.pt"
    latest = run_b / "legacy.pt"
    for path, timestamp in [(continuation, 1000), (best, 2000), (crash, 2500), (latest, 3000)]:
        path.write_bytes(b"checkpoint")
        os.utime(path, (timestamp, timestamp))

    assert service.discover_model_paths(run_name="RUN_A") == [best]
    assert service.discover_model_paths(run_name="RUN_A", for_resume=True) == [continuation]
    assert service.discover_model_paths(limit=10, for_resume=True) == [latest, continuation]
    assert service.discover_model_paths(limit=10) == [latest, best]


def test_a_dot_in_an_entry_name_belongs_to_its_group(tmp_path: Path) -> None:
    case_dir = tmp_path / "Dataset" / "P001"
    case_dir.mkdir(parents=True)
    (case_dir / "CT.v2.mha").touch()

    payload = _service(tmp_path).infer_dataset_structure_payload(tmp_path / "Dataset")

    assert list(payload["groups"]) == ["CT.v2"] and payload["detected_extensions"] == ["mha"]


def test_extensionless_dicom_series_directory_is_detected(tmp_path: Path) -> None:
    # PACS exports store DICOM slices with no extension; a suffix-only scan misses them. The magic-byte
    # sniff must classify such a directory as a dicom group, without false-positiving on a plain folder.
    service = _service(tmp_path)

    dicom_dir = tmp_path / "CT"
    dicom_dir.mkdir()
    (dicom_dir / "IM0001").write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 64)
    assert service._directory_volume(dicom_dir) == ("CT", "dicom")

    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()
    (notes_dir / "readme").write_text("hello", encoding="utf-8")
    assert service._directory_volume(notes_dir) is None


def test_label_statistics_cover_many_class_segmentations_and_flag_intensity_groups(tmp_path: Path) -> None:
    # A whole-body segmentation (~117 classes) must still get per-label stats --
    # a low cap would silently drop them. An intensity image stored as int16 (thousands of values) must NOT
    # produce a huge label dict; it is flagged as high-cardinality instead of silently omitted.
    sitk = pytest.importorskip("SimpleITK")
    service = _service(tmp_path)
    dataset_dir = tmp_path / "Dataset"
    for case in range(2):
        case_dir = dataset_dir / f"CASE_{case:03d}"
        case_dir.mkdir(parents=True)
        seg = (np.arange(1 * 40 * 40).reshape(1, 40, 40) % 117).astype(np.uint8)  # 117 classes present
        sitk.WriteImage(sitk.Cast(sitk.GetImageFromArray(seg), sitk.sitkUInt8), str(case_dir / "SEG.mha"))
        intensity = (np.arange(1 * 40 * 40).reshape(1, 40, 40) % 2000).astype(np.int16)  # ~1600 values
        sitk.WriteImage(sitk.Cast(sitk.GetImageFromArray(intensity), sitk.sitkInt16), str(case_dir / "HU.mha"))

    seg_stats = service.compute_dataset_group_statistics(dataset_dir, "SEG")
    assert seg_stats["labels"]["count"] == 117  # not dropped by a low cap

    hu_stats = service.compute_dataset_group_statistics(dataset_dir, "HU")
    assert "labels" not in hu_stats  # not treated as a label map
    assert "high_cardinality_integer_group" in hu_stats  # but not silently omitted either


def test_statistics_of_a_landmark_group_leave_out_the_spacing_it_has_not(tmp_path: Path) -> None:
    from konfai.utils.dataset.landmarks import write_landmarks

    case_dir = tmp_path / "Dataset" / "CASE_000"
    case_dir.mkdir(parents=True)
    write_landmarks(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), case_dir / "POINTS.fcsv")

    statistics = _service(tmp_path).compute_dataset_group_statistics(tmp_path / "Dataset", "POINTS")["statistics"]

    assert statistics["max"]["max"] == 6.0 and "spacing" not in statistics


def test_dataset_statistics_read_a_case_by_regions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sitk = pytest.importorskip("SimpleITK")
    from konfai.utils.dataset import Dataset

    volume = (np.arange(4 * 6 * 8).reshape(4, 6, 8) % 5).astype(np.int16)
    case_dir = tmp_path / "Dataset" / "CASE_000"
    case_dir.mkdir(parents=True)
    sitk.WriteImage(sitk.GetImageFromArray(volume), str(case_dir / "SEG.mha"))
    monkeypatch.setattr(Dataset, "read_data", lambda *_: pytest.fail("the case was read whole"))

    stats = _service(tmp_path).compute_dataset_group_statistics(tmp_path / "Dataset", "SEG")

    assert stats["statistics"]["50pc"]["mean"] == float(np.median(volume))
    assert stats["labels"]["mean_voxel_fraction"]["4"] == round(float((volume == 4).mean()), 6)


def test_label_statistics_for_integer_groups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    pytest.importorskip("SimpleITK")
    from mcp_test_helpers import create_segmentation_dataset

    dataset_dir = tmp_path / "dataset"
    create_segmentation_dataset(dataset_dir)
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            inspected = await client.call_tool(
                "inspect_dataset",
                {"dataset_dir": str(dataset_dir), "groups": ["SEG", "CT"], "extension": "mha"},
            )
            groups = inspected.structured_content["groups"]
            assert groups["SEG"]["labels"]["unique"] == [0, 1]
            assert groups["SEG"]["labels"]["presence_cases"]["1"] == 4
            assert 0.0 < groups["SEG"]["labels"]["mean_voxel_fraction"]["1"] < 1.0
            # Float groups carry no label block.
            assert "labels" not in groups["CT"]

    asyncio.run(scenario())


def test_a_single_valued_mask_is_called_empty_for_0_and_whole_volume_otherwise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    sitk = pytest.importorskip("SimpleITK")
    dataset_dir = tmp_path / "dataset"
    for case in range(2):
        case_dir = dataset_dir / f"CASE_{case:03d}"
        case_dir.mkdir(parents=True)
        for group, value in (("EMPTY", 0), ("FULL", 1)):
            mask = np.full((4, 8, 8), value, dtype=np.uint8)
            sitk.WriteImage(sitk.GetImageFromArray(mask), str(case_dir / f"{group}.mha"))
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()

    async def scenario() -> list[str]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            inspected = await client.call_tool(
                "inspect_dataset", {"dataset_dir": str(dataset_dir), "groups": ["EMPTY", "FULL"], "extension": "mha"}
            )
            return inspected.structured_content["warnings"]

    warnings = asyncio.run(scenario())
    assert any("'EMPTY'" in w and "is empty" in w for w in warnings)
    assert any("'FULL'" in w and "restricts nothing" in w for w in warnings)
    assert not any("'EMPTY'" in w and "restricts nothing" in w for w in warnings)


def test_infer_dataset_structure_is_task_neutral(tmp_path: Path) -> None:
    service = _service(tmp_path)
    case_dir = tmp_path / "Dataset" / "case_001"
    case_dir.mkdir(parents=True)
    (case_dir / "CT.mha").write_text("", encoding="utf-8")
    (case_dir / "SEG.mha").write_text("", encoding="utf-8")
    (case_dir / "metadata.json").write_text("{}", encoding="utf-8")

    payload = service.infer_dataset_structure_payload(case_dir.parent)

    assert payload["layout"] == "per_case_directories"
    assert any(path.endswith("metadata.json") for path in payload["ignored_files"])
    assert payload["dataset_entry"] == f"{case_dir.parent}:a:mha"
    assert "recommended_templates" not in payload


def test_design_config_strategy_requires_explicit_task_context(tmp_path: Path) -> None:
    service = _service(tmp_path)
    case_dir = tmp_path / "Dataset" / "case_001"
    case_dir.mkdir(parents=True)
    (case_dir / "MR.mha").write_text("", encoding="utf-8")
    (case_dir / "CT.mha").write_text("", encoding="utf-8")
    (case_dir / "MASK.mha").write_text("", encoding="utf-8")

    payload = service.design_config_strategy_payload(
        case_dir.parent,
        task="synthesis",
        group_roles={"MR": "input", "CT": "target", "MASK": "support"},
        workflows=["train", "prediction"],
        modeling_intent="2.5d",
        example="Synthesis",
    )

    assert payload["task"] == "synthesis"
    assert payload["group_roles"]["input"] == ["MR"]
    assert payload["selected_example"]["name"] == "Synthesis"
    assert payload["customization_options"]["can_write_local_components"] is True
    assert payload["customization_options"]["signature_tool"] == "inspect_object_signature"
    assert payload["unresolved_questions"] == []


def test_design_config_strategy_supports_multiple_datasets(tmp_path: Path) -> None:
    service = _service(tmp_path)
    train_case = tmp_path / "TrainDataset" / "case_001"
    eval_case = tmp_path / "EvalDataset" / "case_001"
    train_case.mkdir(parents=True)
    eval_case.mkdir(parents=True)
    (train_case / "MR.mha").write_text("", encoding="utf-8")
    (train_case / "CT.mha").write_text("", encoding="utf-8")
    (eval_case / "MR.mha").write_text("", encoding="utf-8")
    (eval_case / "CT.mha").write_text("", encoding="utf-8")

    payload = service.design_config_strategy_payload(
        dataset_dir=None,
        dataset_dirs=[train_case.parent, eval_case.parent],
        task="synthesis",
        group_roles={"MR": "input", "CT": "target"},
        workflows=["train", "evaluation"],
        modeling_intent="2.5d",
        example="Synthesis",
    )

    assert payload["dataset_dir"] is None
    assert payload["dataset_summary"]["count"] == 2
    assert payload["dataset_dirs"] == [str(train_case.parent), str(eval_case.parent)]
    assert len(payload["config_plan"]["dataset_entries"]) == 2
    assert payload["config_plan"]["dataset_entries"][0]["entry"].endswith(":a:mha")
    assert any("provided datasets" in question for question in payload["unresolved_questions"])


def test_leaderboard_payload_reads_latest_metrics(tmp_path: Path) -> None:
    service = _service(tmp_path)
    metric_dir = service.workspace_layout.evaluations_dir() / "RUN_01"
    metric_dir.mkdir(parents=True)
    metrics_path = metric_dir / "Metric_TRAIN.json"
    metrics_path.write_text(json.dumps({"aggregates": {"Dice": {"mean": 0.82}}}), encoding="utf-8")

    payload = service.leaderboard_payload(metric="Dice")

    assert payload["session"] == "default"
    assert payload["selected_metric"] == "Dice"
    assert payload["best"]["run_name"] == "RUN_01"
    assert payload["best"]["value"] == 0.82


def test_leaderboard_ranks_app_evaluation_trials(tmp_path: Path) -> None:
    """An app evaluate/pipeline writes its metrics under AppEvaluations/AppPipelines; the leaderboard must
    rank those tuned trials alongside train-branch runs so a refine loop can compare them.

    The fixture mirrors the REAL trees: an evaluate trial copies the bundle's Evaluations tree into
    AppEvaluations/<label>-<uuid8>/<train_name>/Metric_*.json (no intermediate 'Evaluations' level), a
    pipeline trial nests one (AppPipelines/<label>-<uuid8>/Evaluations/<train_name>/...). Every trial's
    inner directory repeats the SAME bundle train_name, so the trial dir is the only usable identity."""
    service = _service(tmp_path)
    workspace = service.workspace_layout.workspace_dir()
    for label, score in (("eval_app__iterations_100-aaaa1111", 0.70), ("eval_app__iterations_300-bbbb2222", 0.88)):
        metric_dir = workspace / "AppEvaluations" / label / "SEG_EVAL"
        metric_dir.mkdir(parents=True)
        (metric_dir / "Metric_TRAIN.json").write_text(
            json.dumps({"aggregates": {"Dice": {"mean": score}}}), encoding="utf-8"
        )
    pipeline_dir = workspace / "AppPipelines" / "pipe_app__spacing_2-cccc3333" / "Evaluations" / "SEG_EVAL"
    pipeline_dir.mkdir(parents=True)
    (pipeline_dir / "Metric_TRAIN.json").write_text(
        json.dumps({"aggregates": {"Dice": {"mean": 0.75}}}), encoding="utf-8"
    )

    payload = service.leaderboard_payload(metric="Dice")

    assert payload["selected_metric"] == "Dice"
    assert payload["best"]["value"] == 0.88
    # Both trials are visible, and their metrics_path names which parameters produced each score.
    paths = " ".join(row["metrics_path"] for row in payload["leaderboard"])
    assert "iterations_100" in paths
    assert "iterations_300" in paths
    # Every trial repeats the inner 'SEG_EVAL' train_name, so the row identity must be the trial label:
    # three rows all named 'SEG_EVAL' cannot be told apart, let alone addressed by get_run_metrics.
    assert {row["run_name"] for row in payload["leaderboard"]} == {
        "eval_app__iterations_100-aaaa1111",
        "eval_app__iterations_300-bbbb2222",
        "pipe_app__spacing_2-cccc3333",
    }
    # A specific trial is addressable by its label (not just the newest inner dir on mtime): the
    # leaderboard's labels must round-trip through get_run_metrics.
    trial = service.run_metrics_payload("eval_app__iterations_100-aaaa1111")
    assert trial["metrics"]["aggregates"]["Dice"]["mean"] == 0.70
    assert service.run_metrics_payload("pipe_app__spacing_2-cccc3333")["metrics"]["aggregates"]["Dice"]["mean"] == 0.75
    # The name the app's config gives its run reads the newest trial that bears it.
    assert service.run_metrics_payload("SEG_EVAL")["run_name"] == "SEG_EVAL"


def test_session_summary_blocks_evaluation_without_prediction_artifacts(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.workspace_layout.config_path("train").write_text(
        "Trainer:\n  train_name: DEMO\n  Dataset:\n    dataset_filenames:\n      - ./Dataset:a:mha\n",
        encoding="utf-8",
    )
    service.workspace_layout.config_path("prediction").write_text(
        "Predictor:\n  train_name: DEMO\n  Dataset:\n    dataset_filenames:\n      - ./Dataset:a:mha\n",
        encoding="utf-8",
    )
    service.workspace_layout.config_path("evaluation").write_text(
        "Evaluator:\n"
        "  train_name: DEMO\n"
        "  Dataset:\n"
        "    dataset_filenames:\n"
        "      - ./Dataset:a:mha\n"
        "      - ./Predictions/DEMO/Dataset:i:mha\n",
        encoding="utf-8",
    )
    (service.workspace_dir() / "Dataset").mkdir()

    summary = service.session_summary()

    assert summary["readiness"]["train"] is True
    assert summary["readiness"]["prediction"] is False
    assert summary["readiness"]["evaluation"] is False
    assert "run_evaluation" not in summary["next_actions"]


def test_validation_runner_creates_runtime_directories_for_setup(
    tmp_path: Path,
    monkeypatch,
) -> None:
    validate_root = tmp_path / "validate"
    workspace_dir = tmp_path / "session"
    workspace_dir.mkdir(parents=True)
    config_path = workspace_dir / "Config.yml"
    config_path.write_text("Trainer:\n  train_name: DEMO\n", encoding="utf-8")

    class DummyWorkflow:
        name = "DEMO"
        dataloader: ClassVar[list[object]] = []
        size = 1

        def setup(self, *_args) -> None:
            assert (validate_root / "Checkpoints").exists()
            assert (validate_root / "Statistics").exists()
            assert (validate_root / "Predictions").exists()
            assert (validate_root / "Evaluations").exists()

    monkeypatch.setattr("konfai.trainer.build_train", lambda **_kwargs: DummyWorkflow())
    payload = mcp_runner.validate_workflow_api(
        workflow="train",
        level="setup",
        workspace_dir=str(workspace_dir),
        config=str(config_path),
        validate_root=str(validate_root),
    )

    assert payload["ok"] is True


def test_validate_semantics_blocks_missing_local_model_source(tmp_path: Path) -> None:
    service = _service(tmp_path)
    config_path = service.workspace_layout.config_path("train")
    config_path.write_text(
        "Trainer:\n"
        "  Model:\n"
        "    classpath: Model:UNetpp5\n"
        "    UNetpp5:\n"
        "      outputs_criterions: None\n"
        "      Patch: None\n"
        "      dim: 2\n"
        "  Dataset:\n"
        "    groups_src:\n"
        "      MR:\n"
        "        groups_dest:\n"
        "          MR:\n"
        "            transforms: None\n"
        "            patch_transforms: None\n"
        "            is_input: true\n"
        "    Patch:\n"
        "      patch_size: [1, 32, 32]\n"
        "      extend_slice: 0\n"
        "    dataset_filenames:\n"
        "      - ./Dataset:a:mha\n"
        "  train_name: DEMO\n",
        encoding="utf-8",
    )
    (service.workspace_dir() / "Dataset").mkdir(exist_ok=True)

    payload = service.validate_semantics("train", "instantiate")

    assert payload["ok"] is False
    assert payload["blocked"] is True
    assert payload["error_type"] == "SemanticIssue"
    assert payload["blocking_issues"][0]["code"] == "missing_local_model_source"


class _PickleLoader:
    def __init__(self, dataset: object) -> None:
        self.dataset = dataset


class _PickleWorkflow:
    def __init__(self, dataset: object) -> None:
        self.dataloader = [[_PickleLoader(dataset)]]


class _CleanDataset:
    # Module-level on purpose: pickle serialises classes by reference, so a test-local class would
    # fail for the wrong reason (unimportable class) instead of the unpicklable member under test.
    value = 3


class _DirtyDataset:
    def __init__(self) -> None:
        self.transform = lambda x: x  # lambdas cannot be pickled for spawn transfer


def _validate_setup(
    tmp_path: Path, monkeypatch, dataloader: list[list[object]], num_workers: int | None = None
) -> dict:
    workspace_dir = tmp_path / "session"
    workspace_dir.mkdir()
    config_path = workspace_dir / "Config.yml"
    config_path.write_text("Trainer:\n  train_name: DEMO\n", encoding="utf-8")
    dataset = SimpleNamespace(_num_workers=num_workers)
    seen: list[object] = []
    workflow = SimpleNamespace(
        name="DEMO", size=1, dataset=dataset, dataloader=dataloader, setup=lambda *_: seen.append(dataset._num_workers)
    )
    monkeypatch.setattr("konfai.trainer.build_train", lambda **_kwargs: workflow)
    payload = mcp_runner.validate_workflow_api(
        workflow="train",
        level="setup",
        workspace_dir=str(workspace_dir),
        config=str(config_path),
        validate_root=str(tmp_path / "validate"),
    )
    assert seen == [0]  # a daemonic child spawns no worker: an unset count too, which setup would choose itself
    return payload


def test_validation_spawn_check_sees_the_configs_worker_request(tmp_path: Path, monkeypatch) -> None:
    # the check loads without a worker, and still knows the real run spawns two
    payload = _validate_setup(tmp_path, monkeypatch, [[_PickleLoader(_DirtyDataset())]], num_workers=2)
    assert payload["worker_spawn_check"]["requested_num_workers"] == 2
    assert payload["worker_spawn_check"]["picklable"] is False


def test_validation_counts_the_batches_of_each_rank_loader(tmp_path: Path, monkeypatch) -> None:
    # Trainer.dataloader is one list per rank: [training, validation]
    payload = _validate_setup(tmp_path, monkeypatch, [[[0] * 3, [0] * 2]])
    assert payload["setup"]["iterations_per_epoch"] == [3, 2]


def test_worker_spawn_picklability_check_catches_unpicklable_datasets() -> None:
    # Validation loads single-process, so an unpicklable dataset member passes validation and then
    # kills the real run's DataLoader workers at setup; the check reproduces the spawn pickling.
    clean = mcp_runner._check_worker_spawn_picklability(_PickleWorkflow(_CleanDataset()), 4)
    assert clean == {"requested_num_workers": 4, "checked": True, "picklable": True, "datasets": 1}

    dirty = mcp_runner._check_worker_spawn_picklability(_PickleWorkflow(_DirtyDataset()), 4)
    assert dirty["picklable"] is False
    assert "num_workers=4" in dirty["hint"]

    # num_workers=0 -> the real run spawns nothing; the check must not fire.
    skipped = mcp_runner._check_worker_spawn_picklability(_PickleWorkflow(_DirtyDataset()), 0)
    assert skipped == {"requested_num_workers": 0, "checked": False}


@pytest.mark.usefixtures("workspace_root")
def test_import_experiment_links_only_the_dataset(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    fastmcp = pytest.importorskip("fastmcp")
    source = tmp_path / "old_experiment"
    (source / "Dataset" / "P001").mkdir(parents=True)
    (source / "Checkpoints" / "OLD_RUN").mkdir(parents=True)
    (source / "Checkpoints" / "OLD_RUN" / "best.pt").write_text("ckpt", encoding="utf-8")
    (source / "Config.yml").write_text(yaml_dump({"Trainer": {"train_name": "OLD_RUN"}}), encoding="utf-8")
    (source / "Model.py").write_text("class MyNet:\n    pass\n", encoding="utf-8")
    (source / "notes.md").write_text("ignored", encoding="utf-8")

    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            imported = await client.call_tool("session", {"action": "import", "source_dir": str(source)})
            payload = imported.structured_content
            assert sorted(payload["copied"]) == ["Checkpoints", "Config.yml", "Model.py"]
            assert payload["linked"] == ["Dataset"]
            assert payload["skipped"] == ["notes.md"]

            # A training that overwrites OLD_RUN removes it from the session, never from the source.
            workspace = Path(mcp_server.WORKSPACE_LAYOUT.workspace_dir())
            assert (workspace / "Checkpoints" / "OLD_RUN" / "best.pt").read_text(encoding="utf-8") == "ckpt"
            shutil.rmtree(workspace / "Checkpoints" / "OLD_RUN")
            assert (source / "Checkpoints" / "OLD_RUN" / "best.pt").exists()

            read_back = await client.call_tool("read_file", {"path": "Config.yml"})
            assert "OLD_RUN" in read_back.structured_content["content"]

            again = await client.call_tool("session", {"action": "import", "source_dir": str(source)})
            assert "Config.yml" in again.structured_content["skipped"]

    asyncio.run(scenario())


def test_a_metric_ranks_one_way_for_every_run_that_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_mcp_server: Callable[[], ModuleType]
) -> None:
    """Which way is better belongs to the metric, not to one run. Files written by different KonfAI
    versions disagree (PSNR was declared minimize until it was fixed), and reading the direction off
    whichever file was globbed first ranked the board by luck and captioned it from another row."""
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    session = load_mcp_server().SESSION

    def write(run: str, direction: str, value: float) -> Path:
        out = session.workspace_layout.evaluations_dir() / run
        out.mkdir(parents=True, exist_ok=True)
        path = out / "Metric_TRAIN.json"
        path.write_text(
            json.dumps({"aggregates": {"PSNR": {"mean": value}}, "directions": {"PSNR": direction}}), encoding="utf-8"
        )
        return path

    old = write("old_run", "min", 20.0)
    new = write("new_run", "max", 30.0)
    os.utime(old, (1_000_000, 1_000_000))
    os.utime(new, (2_000_000, 2_000_000))

    board = session.leaderboard_payload(split="TRAIN")["leaderboard"]  # one metric: the selected board

    assert {row["direction"] for row in board} == {"max"}, "the newest run states the current definition"
    assert board[0]["run_name"] == "new_run", "and the ranking follows it"


def test_an_example_seeds_the_workflows_it_has(tmp_path: Path) -> None:
    service = _service(tmp_path)
    examples = service.examples_root

    # By default, a training example seeds its training config and an example without one seeds what it has.
    assert service.seeded_workflows(examples / "Segmentation", None) == ["train"]
    assert service.seeded_workflows(examples / "Transform", None) == ["transform"]
    assert service.seeded_workflows(examples / "Segmentation", ["train", "evaluation"]) == ["train", "evaluation"]
    # A workflow the example has no config for is refused, not silently skipped.
    with pytest.raises(ValueError, match=r"no config for \['train'\]; it provides \['transform'\]"):
        service.seeded_workflows(examples / "Transform", "train")

    # Examples are offered for the workflows they provide.
    transform_options = service.example_options(["CT"], ["transform"])
    assert [(option["name"], option["workflows"]) for option in transform_options] == [("Transform", ["transform"])]
    assert "Transform" not in {option["name"] for option in service.example_options(["CT", "SEG"], ["train"])}


# --- which config a run name leads to ----------------------------------------------------------------


def _config(run_dir: Path, name: str) -> Path:
    run_dir.mkdir(parents=True)
    (run_dir / name).write_text("{}\n", encoding="utf-8")
    return (run_dir / name).resolve()


def test_a_run_name_leads_to_the_config_its_directory_holds(tmp_path: Path) -> None:
    """An evaluation writes its config beside its outputs, not under Statistics/: every run the leaderboard ranks
    has a config to diff."""
    evaluation = _config(tmp_path / "AppEvaluations" / "eval_MR-9afa86c0" / "App", "Evaluation.yml")
    training = _config(tmp_path / "Statistics" / "FT_smoke", "Config_0.yml")

    assert run_config_path(tmp_path, "eval_MR-9afa86c0") == evaluation
    assert run_config_path(tmp_path, "FT_smoke") == training


def test_a_run_name_that_is_a_path_or_a_pattern_leads_nowhere(tmp_path: Path) -> None:
    """The name goes into a glob pattern under the session directory: '*' would match every run of the session,
    and a path would name a directory that is not a run's, in the session or out of it."""
    _config(tmp_path / "session" / "Statistics" / "RUN", "Config_0.yml")
    _config(tmp_path / "outside", "Config_0.yml")

    for name in ("../outside", "Statistics/RUN", "*", "RU?", "[R]UN"):
        assert run_config_path(tmp_path / "session", name) is None


def test_a_training_config_is_preferred_to_a_newer_evaluation_config(tmp_path: Path) -> None:
    """A finished run leaves one config per kind, and its evaluation's is the newest: it holds neither the model nor
    the losses nor the optimizer, which are what two runs differ by."""
    training = _config(tmp_path / "Statistics" / "RUN_A", "Config_0.yml")
    evaluation = _config(tmp_path / "Evaluations" / "RUN_A", "Evaluation.yml")
    os.utime(evaluation, (2_000_000_000, 2_000_000_000))  # the evaluation ran last

    assert run_config_path(tmp_path, "RUN_A") == training
