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

"""set_live_tunables writes a jailed, revisioned control file for a running training job."""

import asyncio
import importlib
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import fastmcp
import pytest
from konfai.utils.live_control import LiveControl
from mcp_test_helpers import create_segmentation_dataset, resource_to_text, wait_for_live_metric, yaml_dump
from ruamel.yaml import YAML


class _Running:
    """A process handle that reads as still running (poll() -> None)."""

    def poll(self) -> None:
        return None


@pytest.mark.usefixtures("workspace_root")
def test_set_live_tunables_writes_a_revisioned_control_file(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()
    job_cls = importlib.import_module("konfai_mcp.server_jobs").Job

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            created = await client.call_tool("initialize_session", {"overwrite": True})
            session_dir = Path(created.structured_content["path"])

            # No running training job yet -> the tool refuses without writing anything.
            none_yet = await client.call_tool("control_training", {"it_validation": 5})
            assert none_yet.structured_content["ok"] is False

            run_dir = session_dir / "Statistics" / "RUN"
            run_dir.mkdir(parents=True)
            (run_dir / "Config.yml").write_text("Trainer: {epochs: 3, it_validation: 100}\n", encoding="utf-8")
            job = job_cls(
                job_id="job1",
                session="default",
                kind="train",
                command=["train"],
                cwd=session_dir,
                log_path=session_dir / "job.log",
                config_path=session_dir / "Config.yml",
                status="running",
                runtime_log_path=run_dir / "log_0.txt",
            )
            job.proc = cast(Any, _Running())
            mcp_server.JOB_REGISTRY.jobs[job.job_id] = job

            # A rate or an interval that is not positive is refused before any control file is written.
            for bad in ({"lr": -0.01}, {"lr": 0.0}, {"it_validation": 0}):
                with pytest.raises(fastmcp.exceptions.ToolError):
                    await client.call_tool("control_training", bad)
            assert not (run_dir / "control.json").exists()

            result = await client.call_tool("control_training", {"lr": 1e-4, "it_validation": 5})
            payload = result.structured_content
            assert payload["ok"] is True
            assert payload["revision"] == 1
            assert payload["requested"] == {"lr": 1e-4, "it_validation": 5}
            assert (payload["waiting"], payload["answers"]) == (1, [])  # sent, not applied yet
            assert payload["settings"] == {"Trainer.it_validation": 100}
            sent = json.loads((run_dir / "control.json").read_text(encoding="utf-8"))
            who, when = sent.pop("source")  # the sender and the time, as an app session's events say them
            assert who == "assistant" and datetime.fromisoformat(when).tzinfo is not None
            assert sent == {"revision": 1, "lr": 1e-4, "it_validation": 5}

            # The trainer answers a request in its log: a call with nothing to change reads what it did.
            trainer = LiveControl(run_dir / "control.json")
            pending = trainer.take() | {"source": ["assistant", "2026-12-06T16:21:27+01:00"]}
            changes = [{"key": "lr", "from": 0.001, "to": 0.0001}, {"key": "it_validation", "from": 100, "to": 5}]
            (run_dir / "log_0.txt").write_text(
                "Training : 4%| 20/500\n" + trainer.answer(20, changes, None, pending) + "\n", encoding="utf-8"
            )
            state = (await client.call_tool("control_training", {})).structured_content
            assert state["waiting"] is None
            assert state["answers"] == [
                {
                    "revision": 1,
                    "source": "assistant",
                    "sent": "2026-12-06T16:21:27+01:00",
                    "it": 20,
                    "changes": [
                        {"key": "lr", "from": 0.001, "to": 0.0001},
                        {"key": "it_validation", "from": 100, "to": 5},
                    ],
                    "refused": None,
                }
            ]

            # A second call bumps the revision so the trainer applies it once more.
            again = await client.call_tool("control_training", {"stop_after_epoch": True, "source": "studio-panel"})
            assert again.structured_content["revision"] == 2
            assert again.structured_content["waiting"] == 2
            sent = json.loads((run_dir / "control.json").read_text(encoding="utf-8"))
            assert sent.pop("source")[0] == "studio-panel"
            assert sent == {"revision": 2, "stop_after_epoch": True}

            # A run that ends before its next poll leaves the request unapplied, and says so.
            job.status = "done"
            ended = (await client.call_tool("control_training", {})).structured_content
            assert ended["waiting"] == 2 and "was not applied" in ended["detail"]
            refused = (await client.call_tool("control_training", {"lr": 1e-3})).structured_content
            assert refused["ok"] is False

            # next_actions must be real, registered tool names (anti-drift for this tool's own payload).
            registered = {tool.name for tool in await client.list_tools()}
            assert set(payload["next_actions"]) <= registered

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_validate_now_signals_a_training_job_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, load_mcp_server: Callable[[], ModuleType]
) -> None:
    """SIGUSR1 terminates a process that has no handler for it, which the ranks of a prediction are."""
    mcp_server = load_mcp_server()
    job = importlib.import_module("konfai_mcp.server_jobs").Job(
        job_id="prediction1",
        session="default",
        kind="prediction",
        command=["prediction"],
        cwd=tmp_path,
        log_path=tmp_path / "job.log",
        config_path=tmp_path / "Prediction.yml",
        status="running",
    )
    job.proc = cast(Any, _Running())
    mcp_server.JOB_REGISTRY.jobs[job.job_id] = job
    monkeypatch.setattr(mcp_server.JOB_REGISTRY, "notify", lambda *_: pytest.fail("a prediction was signalled"))

    assert mcp_server.control_training(job_id="prediction1", validate_now=True)["ok"] is False


@pytest.mark.usefixtures("workspace_root")
def test_a_metric_that_is_not_a_number_reaches_the_client_as_null(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """A Dice of 0/0 is NaN in the log, and fastmcp refuses a result that holds one: the tool answers null."""
    mcp_server = load_mcp_server()
    job_cls = importlib.import_module("konfai_mcp.server_jobs").Job

    async def scenario() -> dict[str, Any]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            created = await client.call_tool("initialize_session", {"overwrite": True})
            session_dir = Path(created.structured_content["path"])
            log = session_dir / "Statistics" / "RUN" / "log_0.txt"
            log.parent.mkdir(parents=True)
            log.write_text(
                "Training : Loss (UNet(0.001000) : Dice(1.00) : nan) Memory (1.00G (1.00 %)):  50% 1/2 "
                "[00:15<00:10, 10.27s/it]\n",
                encoding="utf-8",
            )
            job = job_cls(
                job_id="job1",
                session="default",
                kind="train",
                command=["train"],
                cwd=session_dir,
                log_path=session_dir / "job.log",
                config_path=session_dir / "Config.yml",
                status="running",
                runtime_log_path=log,
            )
            job.proc = cast(Any, _Running())
            mcp_server.JOB_REGISTRY.jobs[job.job_id] = job
            return (await client.call_tool("read_live_metrics", {"job_id": "job1"})).structured_content

    assert asyncio.run(scenario())["latest"]["flat_metrics"] == {"UNet:Dice": None}


@pytest.mark.usefixtures("workspace_root")
def test_set_live_tunables_needs_at_least_one_field(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            empty = await client.call_tool("control_training", {})
            assert empty.structured_content["ok"] is False

    asyncio.run(scenario())


@pytest.mark.slow
@pytest.mark.usefixtures("workspace_root")
def test_a_real_training_answers_its_live_requests_and_ends_after_the_epoch_it_is_asked_in(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    pytest.importorskip("SimpleITK")
    mcp_server = load_mcp_server()

    async def answered(client: Any, job_id: str, revision: int) -> dict[str, Any]:
        """The trainer's answer to request ``revision``, read the way an agent reads it."""
        for _ in range(600):
            state = (await client.call_tool("control_training", {"job_id": job_id})).structured_content
            found = [told for told in state["answers"] if told["revision"] == revision]
            if found or not state["running"]:
                assert found, f"request #{revision} was never answered: {state}"
                return found[0]
            await asyncio.sleep(0.2)
        raise AssertionError(f"request #{revision} was never answered")

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            created = await client.call_tool(
                "initialize_session", {"from_example": "Segmentation", "overwrite": True, "workflows": ["train"]}
            )
            session_dir = Path(created.structured_content["path"])
            create_segmentation_dataset(session_dir / "Dataset")
            config = YAML().load((session_dir / "Config.yml").read_text(encoding="utf-8"))
            trainer = config["Trainer"]
            trainer.update(train_name="STEERED", epochs=10000, it_validation=1000, manual_seed=0)
            trainer["Dataset"]["Patch"]["patch_size"] = [1, 32, 32]
            trainer["Dataset"].update(
                batch_size=8, use_cache=False, inline_augmentations=False, augmentations="None", validation=0.25
            )
            trainer["Model"]["UNet"]["parameters"]["channels"] = [1, 4, 8, 16, 32]
            await client.call_tool("write_workflow_config", {"workflow": "train", "content": yaml_dump(config)})

            launched = await client.call_tool(
                "run_train", {"cpu": 1, "overwrite": True, "quiet": True, "single_process": True}
            )
            job_id = launched.structured_content["job_id"]
            await wait_for_live_metric(client, job_id, lambda stage: bool(stage.get("flat_metrics")), timeout_s=120.0)

            sent = (await client.call_tool("control_training", {"job_id": job_id, "lr": 1e-5})).structured_content
            assert sent["waiting"] == sent["revision"]  # sent is not applied
            told = await answered(client, job_id, sent["revision"])
            rate = "Trainer.Model.UNet.optimizer.lr"
            assert [(change["key"], change["to"]) for change in told["changes"]] == [(rate, 1e-5)]

            # A loss is weighed and another added by the paths the tool lists, without a restart.
            state = (await client.call_tool("control_training", {"job_id": job_id})).structured_content
            assert state["settings"][rate] == 1e-5
            (loss,) = [path for path in state["settings"] if path.endswith("CrossEntropyLoss")]
            losses = {f"{loss}.schedulers.Constant.value": 0.5, f"{loss.rpartition('.')[0]}.FocalLoss": {}}
            sent = (
                await client.call_tool("control_training", {"job_id": job_id, "set_parameters": losses})
            ).structured_content
            told = await answered(client, job_id, sent["revision"])
            assert told["refused"] is None and {change["key"] for change in told["changes"]} == set(losses)

            panel = {"job_id": job_id, "stop_after_epoch": True, "source": "studio-panel"}
            stop = (await client.call_tool("control_training", panel)).structured_content
            ended = await answered(client, job_id, stop["revision"])
            assert [(change["key"], change["from"]) for change in ended["changes"]] == [("epochs", 10000)]

            done = await client.call_tool("get_job_status", {"wait": True, "job_id": job_id, "timeout_s": 300.0})
            if done.structured_content["status"] != "done":
                log = await client.read_resource(f"job://{job_id}/log")
                raise AssertionError(f"the run did not end cleanly: {done.structured_content}\n{resource_to_text(log)}")
            # The run kept the trace of both changes, each with the request that caused it, who sent it and when,
            # and its last epoch is the one it was asked in.
            assert (told["source"], ended["source"]) == ("assistant", "studio-panel")
            snapshot = YAML().load((session_dir / "Statistics" / "STEERED" / "Config.yml").read_text(encoding="utf-8"))
            assert [(entry["key"], entry["revision"], entry["source"][0]) for entry in snapshot["Interventions"]] == [
                (rate, 1, "assistant"),
                *((path, 2, "assistant") for path in losses),
                ("epochs", stop["revision"], "studio-panel"),
            ]
            assert all(datetime.fromisoformat(entry["source"][1]) for entry in snapshot["Interventions"])
            assert (session_dir / "Checkpoints" / "STEERED" / "resume_latest.pt").is_file()

    asyncio.run(scenario())
