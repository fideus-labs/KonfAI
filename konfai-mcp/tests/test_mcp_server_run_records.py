# SPDX-License-Identifier: Apache-2.0
"""Run records: export_run_record, diff_run_configs, compare_runs, and read_training_curves."""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

fastmcp = pytest.importorskip("fastmcp")

from mcp_test_helpers import install_fake_konfai_runtime, metric_json, yaml_dump  # noqa: E402


@pytest.mark.usefixtures("workspace_root")
def test_run_records_diffs_comparison_and_curves(
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    monkeypatch.setenv("KONFAI_MCP_FAKE_SLEEP_S", "0.05")
    mcp_server = load_mcp_server()
    install_fake_konfai_runtime(monkeypatch, mcp_server)

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            await client.call_tool(
                "write_workflow_config",
                {"workflow": "train", "content": yaml_dump({"Trainer": {"train_name": "FAKE_RUN", "epochs": 1}})},
            )
            first = await client.call_tool("run_train", {})
            first_payload = first.structured_content
            done_first = await client.call_tool(
                "get_job_status",
                {"wait": True, "job_id": first_payload["job_id"], "timeout_s": 60.0, "poll_interval_s": 0.1},
            )
            # The snapshots and the manifest exist whatever the outcome, so without this a run that
            # ended in error would still satisfy every assertion below.
            assert done_first.structured_content["status"] == "done", done_first.structured_content
            await client.call_tool(
                "write_workflow_config",
                {"workflow": "train", "content": yaml_dump({"Trainer": {"train_name": "FAKE_RUN", "epochs": 2}})},
            )
            second = await client.call_tool("run_train", {"overwrite": True})
            second_payload = second.structured_content
            done_second = await client.call_tool(
                "get_job_status",
                {"wait": True, "job_id": second_payload["job_id"], "timeout_s": 60.0, "poll_interval_s": 0.1},
            )
            assert done_second.structured_content["status"] == "done", done_second.structured_content

            record = await client.call_tool("export_run_record", {"run_name": "FAKE_RUN"})
            record_data = record.structured_content
            assert record_data["job"]["job_id"] == second_payload["job_id"]
            assert record_data["manifest"]["environment"]["python"]
            assert "FAKE_RUN" in record_data["config_snapshots"]["Config.yml"]
            assert record_data["config_snapshots_meta"]["Config.yml"]["truncated"] is False

            # The first job's record holds the configuration that produced IT (epochs: 1), kept at its
            # completion, not the session file as edited since (epochs: 2).
            earlier = (
                await client.call_tool("export_run_record", {"job_id": first_payload["job_id"]})
            ).structured_content
            assert earlier["resolved_config_source"] == "job snapshot at completion"
            assert "epochs: 1" in earlier["resolved_config"] and "epochs: 2" not in earlier["resolved_config"]
            assert "epochs: 2" in earlier["current_config_preview"]

            diff = await client.call_tool(
                "diff_run_configs",
                {"job_id_a": first_payload["job_id"], "job_id_b": second_payload["job_id"]},
            )
            diff_data = diff.structured_content
            assert diff_data["identical"] is False
            assert "epochs" in diff_data["diff"]

            # Two runs' metrics, aligned comparison (Dice: higher wins).
            workspace = Path(mcp_server.WORKSPACE_LAYOUT.workspace_dir())
            for run, values in (
                ("RUN_A", {"CASE_000": 0.5, "CASE_001": 0.6}),
                ("RUN_B", {"CASE_000": 0.7, "CASE_001": 0.55}),
            ):
                metrics = workspace / "Evaluations" / run / "Metric_TRAIN.json"
                metrics.parent.mkdir(parents=True, exist_ok=True)
                metrics.write_text(metric_json("PRED:SEG:Dice", values), encoding="utf-8")
            compared = await client.call_tool("compare_runs", {"run_a": "RUN_A", "run_b": "RUN_B"})
            comparison = compared.structured_content["metrics"]["PRED:SEG:Dice"]
            assert comparison["direction"] == "max"
            assert comparison["cases"] == 2
            assert comparison["cases_better_b"] == 1 and comparison["cases_better_a"] == 1
            assert comparison["winner"] == "tie"

            # A score that is not finite is written null: its case is no measure of either run.
            path = workspace / "Evaluations" / "RUN_B" / "Metric_TRAIN.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["case"]["PRED:SEG:Dice"]["CASE_001"] = None
            path.write_text(json.dumps(payload), encoding="utf-8")
            compared = (await client.call_tool("compare_runs", {"run_a": "RUN_A", "run_b": "RUN_B"})).structured_content
            comparison = compared["metrics"]["PRED:SEG:Dice"]
            assert (comparison["cases"], comparison["mean_a"], comparison["winner"]) == (1, 0.5, "RUN_B")
            assert "1 of 2 cases are left out" in compared["warnings"][0]

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_read_training_curves_from_tfevents(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    pytest.importorskip("tensorboard")
    torch_utils = pytest.importorskip("torch.utils.tensorboard")

    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            workspace = Path(mcp_server.WORKSPACE_LAYOUT.workspace_dir())
            writer = torch_utils.SummaryWriter(log_dir=str(workspace / "Statistics" / "CURVE_RUN"))
            for step in range(10):
                writer.add_scalar("Loss/Dice", 1.0 / (step + 1), step)
            writer.close()

            curves = await client.call_tool("read_training_curves", {"run_name": "CURVE_RUN"})
            payload: dict[str, Any] = curves.structured_content
            assert payload["tags"], payload
            tag = payload["tags"][0]
            series = payload["curves"][tag]
            assert len(series) >= 2
            assert series[0]["value"] > series[-1]["value"]

            with pytest.raises(Exception, match="Available runs"):
                await client.call_tool("read_training_curves", {"run_name": "MISSING"})

    asyncio.run(scenario())


def test_a_recorded_input_keeps_the_dots_of_its_case_name() -> None:
    from konfai_mcp.metrics_service import cases_by_recorded_input

    recorded = {"P000": ["/flat/patient.2.nii.gz"], "P001": ["/flat/patient.nii.gz"]}
    assert cases_by_recorded_input(recorded, ["patient", "patient.2"]) == {"P000": "patient.2", "P001": "patient"}


@pytest.mark.usefixtures("workspace_root")
def test_two_runs_are_diffed_by_their_names(load_mcp_server: Callable[[], ModuleType]) -> None:
    """A run copied in, or launched by another server, has no job here: its directory still holds its config."""
    mcp_server = load_mcp_server()
    workspace = mcp_server.WORKSPACE_LAYOUT.ensure_session_workspace()
    for run, epochs in (("RUN_A", 1), ("RUN_B", 2)):
        config = workspace / "Statistics" / run / "Config_0.yml"
        config.parent.mkdir(parents=True)
        config.write_text(f"Trainer:\n  epochs: {epochs}\n", encoding="utf-8")

    diff = mcp_server.diff_run_configs(run_a="RUN_A", run_b="RUN_B")

    assert diff["identical"] is False and "+  epochs: 2" in diff["diff"]
    with pytest.raises(ValueError, match="No config found for run 'RUN_C'"):
        mcp_server.diff_run_configs(run_a="RUN_A", run_b="RUN_C")
    with pytest.raises(ValueError, match="one of the two"):
        mcp_server.diff_run_configs(job_id_a="job", run_a="RUN_A", run_b="RUN_B")
