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

import asyncio
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import pytest

fastmcp = pytest.importorskip("fastmcp")
sitk = pytest.importorskip("SimpleITK")

from konfai_mcp.metrics_service import metric_direction  # noqa: E402
from konfai_mcp.server_experiments import SessionService  # noqa: E402
from konfai_mcp.server_jobs import JobRegistry  # noqa: E402
from konfai_mcp.workspace import WorkspaceLayout  # noqa: E402
from mcp_test_helpers import metric_json, write_image  # noqa: E402


def _session_service(tmp_path: Path) -> SessionService:
    repo_root = Path(__file__).resolve().parents[2]
    layout = WorkspaceLayout(tmp_path)
    layout.ensure_session_workspace()
    return SessionService(
        examples_root=repo_root / "examples",
        workspace_layout=layout,
        job_registry=JobRegistry(workspace_layout=layout),
    )


def _create_alias_dataset(dataset_dir: Path) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(2):
        case_dir = dataset_dir / f"CASE_{idx:03d}"
        case_dir.mkdir()
        img = np.full((3, 8, 8), fill_value=idx + 1, dtype=np.float32)
        seg = np.zeros((3, 8, 8), dtype=np.uint8)
        seg[:, 2:6, 2:6] = idx + 1
        write_image(case_dir / "IMG.mha", img, sitk.sitkFloat32)
        write_image(case_dir / "SEG.mha", seg, sitk.sitkUInt8)


def _write_run_metrics(workspace: Path, run_name: str, metric_name: str, value: float, split: str = "TRAIN") -> None:
    metrics = workspace / "Evaluations" / run_name / f"Metric_{split}.json"
    metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics.write_text(metric_json(metric_name, {"CASE_000": value}), encoding="utf-8")


@pytest.mark.usefixtures("workspace_root")
def test_directory_backed_dataset_entries_are_discovered(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    dataset_dir = tmp_path / "dataset"
    for idx in range(2):
        case_dir = dataset_dir / f"CASE_{idx:03d}"
        zarr_store = case_dir / "CT.ome.zarr"
        zarr_store.mkdir(parents=True)
        (zarr_store / ".zattrs").write_text("{}", encoding="utf-8")
        dicom_series = case_dir / "MR"
        dicom_series.mkdir()
        (dicom_series / "slice0001.dcm").write_bytes(b"\x00")
        (case_dir / "SEG.mha").write_bytes(b"\x00")
        (case_dir / "notes").mkdir()
        (case_dir / "notes" / "readme.txt").write_text("x", encoding="utf-8")

    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            inferred = await client.call_tool(
                "inspect_dataset", {"dataset_dir": str(dataset_dir), "include_stats": False}
            )
            data = inferred.structured_content
            assert set(data["groups"]) == {"CT", "MR", "SEG"}
            assert data["groups"]["CT"]["extensions"] == ["omezarr"]
            assert data["groups"]["MR"]["extensions"] == ["dicom"]
            assert data["groups"]["CT"]["count"] == 2

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_layout_hint_tells_a_per_case_dataset_from_an_inverted_one(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    normal = tmp_path / "normal"  # three groups in four cases: the shared names are the groups
    for case in range(4):
        (normal / f"CASE_{case:03d}").mkdir(parents=True)
        for group in ("CT", "SEG", "MASK"):
            (normal / f"CASE_{case:03d}" / f"{group}.mha").write_bytes(b"\x00")
    inverted = tmp_path / "inverted"  # two folders holding the same five files: the folders are the groups
    for group in ("scans", "masks"):
        (inverted / group).mkdir(parents=True)
        for case in range(5):
            (inverted / group / f"case_{case:03d}.mha").write_bytes(b"\x00")

    mcp_server = load_mcp_server()

    async def scenario() -> list[str | None]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            return [
                (
                    await client.call_tool("inspect_dataset", {"dataset_dir": str(root), "include_stats": False})
                ).structured_content["layout_hint"]
                for root in (normal, inverted)
            ]

    normal_hint, inverted_hint = asyncio.run(scenario())
    assert normal_hint is None
    assert "inverted layout" in inverted_hint


@pytest.mark.usefixtures("workspace_root")
def test_a_transform_file_beside_the_images_is_one_group(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """A case's ``.h5`` is one transform, and does not decide how the images are read."""
    pytest.importorskip("h5py")
    dataset_dir = tmp_path / "dataset"
    for idx in range(2):
        case_dir = dataset_dir / f"CASE_{idx:03d}"
        case_dir.mkdir(parents=True)
        write_image(case_dir / "CT.mha", np.full((2, 4, 4), idx, dtype=np.float32), sitk.sitkFloat32)
        field = sitk.GetImageFromArray(np.full((2, 4, 4, 3), 5.0), isVector=True)
        sitk.WriteTransform(sitk.DisplacementFieldTransform(field), str(case_dir / "DVF.h5"))

    async def scenario() -> None:
        async with fastmcp.Client(load_mcp_server().mcp) as client:
            data = (await client.call_tool("inspect_dataset", {"dataset_dir": str(dataset_dir)})).structured_content
            assert {name: group["extensions"] for name, group in data["groups"].items()} == {
                "CT": ["mha"],
                "DVF": ["itktransform"],
            }
            assert data["dataset_entry"] == f"{dataset_dir}:a:mha"
            assert not data["statistics_missing_groups"]

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_dataset_inspection_and_aliasing(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    dataset_dir = tmp_path / "dataset"
    _create_alias_dataset(dataset_dir)

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            inferred = await client.call_tool(
                "inspect_dataset", {"dataset_dir": str(dataset_dir), "include_stats": False}
            )
            inferred_data = inferred.structured_content
            assert {"IMG", "SEG"} == set(inferred_data["groups"])

            # Role is knowledge, not a guess: is_input is left null for every group and settled by
            # design_config_strategy with the user, instead of a name-based guess that mis-wires
            # segmentation (CT input) against synthesis (CT target). What it means is documented in
            # that tool's description, paid once, not restated in every payload.
            suggested = inferred_data["suggested_groups_src"]
            assert suggested["IMG"]["groups_dest"]["IMG"]["is_input"] is None
            assert suggested["SEG"]["groups_dest"]["SEG"]["is_input"] is None

            inspected = await client.call_tool(
                "inspect_dataset",
                {
                    "dataset_dir": str(dataset_dir),
                    "groups": ["IMG", "SEG"],
                    "extension": "mha",
                    "max_cases_per_group": 1,
                },
            )
            inspected_data = inspected.structured_content
            assert inspected_data["groups"]["IMG"]["count"] == 2
            assert inspected_data["groups"]["IMG"]["sampled_cases"] == 1
            assert "design_config_strategy" in inspected_data["next_actions"]

            aliased = await client.call_tool(
                "prepare_dataset_aliases",
                {
                    "dataset_dir": str(dataset_dir),
                    "rename_map": {"IMG": "CT"},
                    "mode": "copy",
                },
            )
            aliased_data = aliased.structured_content
            assert aliased_data["created_count"] == 2
            assert all((dataset_dir / f"CASE_{idx:03d}" / "CT.mha").exists() for idx in range(2))

            ct_stats = await client.call_tool(
                "inspect_dataset",
                {
                    "dataset_dir": str(dataset_dir),
                    "groups": ["CT"],
                    "extension": "mha",
                    "max_cases_per_group": 1,
                },
            )
            ct_stats_data = ct_stats.structured_content["groups"]["CT"]
            assert ct_stats_data["sampled_cases"] == 1
            assert ct_stats_data["statistics"]["mean"]["count"] == 1

            strategy = await client.call_tool(
                "design_config_strategy",
                {
                    "dataset_dir": str(dataset_dir),
                    "task": "segmentation",
                    "group_roles": {"IMG": "input", "SEG": "target"},
                    "workflows": ["train", "prediction", "evaluation"],
                    "modeling_intent": "2d",
                    "example": "Segmentation",
                },
            )
            strategy_data = strategy.structured_content
            assert strategy_data["ok"] is True
            assert strategy_data["task"] == "segmentation"
            assert strategy_data["group_roles"]["input"] == ["IMG"]
            assert strategy_data["group_roles"]["target"] == ["SEG"]
            assert strategy_data["selected_example"]["name"] == "Segmentation"
            assert strategy_data["guidance_resources"]["overview"] == "guide://config-design"
            assert strategy_data["unresolved_questions"] == []

            created = await client.call_tool(
                "initialize_session",
                {
                    "from_example": "Segmentation",
                    "workflows": ["train", "prediction", "evaluation"],
                    "overwrite": True,
                },
            )
            created_data = created.structured_content
            assert created_data["seeded_from_example"] == "Segmentation"
            assert created_data["session"] == "default"
            assert created_data["workflows"] == ["train", "prediction", "evaluation"]
            assert "write_workflow_config" in created_data["next_actions"]

            session_dir = Path(created_data["path"])
            assert (session_dir / "Config.yml").exists()
            assert (session_dir / "Prediction.yml").exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["copy", "symlink", "move"])
@pytest.mark.parametrize(
    "rename_map", [{"CT": "CT"}, {"LINK": "CT"}, {"LINK": "LINK"}, {"CT": "LINK"}, {"CT.v2": "CT2"}]
)
def test_overwriting_an_alias_never_removes_the_image_it_names(
    tmp_path: Path, load_mcp_server: Callable[[], ModuleType], rename_map: dict[str, str], mode: str
) -> None:
    case = tmp_path / "dataset" / "CASE_000"
    case.mkdir(parents=True)
    (case / "CT.mha").write_text("the patient", encoding="utf-8")
    if "CT.v2" in rename_map:
        (case / "CT.mha").rename(case / "CT.v2.mha")
    else:
        (case / "LINK.mha").symlink_to("CT.mha")

    load_mcp_server().prepare_dataset_aliases(
        str(case.parent), rename_map, mode=mode, overwrite=True, allow_destructive=True
    )

    target = case / f"{next(iter(rename_map.values()))}.mha"
    assert target.read_text(encoding="utf-8") == "the patient"
    if rename_map == {"CT": "LINK"}:  # a link to the source is replaced as asked
        assert target.is_symlink() == (mode == "symlink")


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_prepare_dataset_aliases_rejects_path_traversal(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    # A rename_map target that climbs out of the case directory is an arbitrary-write primitive; the
    # tool must refuse it (writes never widen beyond the dataset) while a legit rename still works.
    dataset_dir = tmp_path / "dataset"
    _create_alias_dataset(dataset_dir)
    outside = tmp_path / "outside"
    outside.mkdir()

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            with pytest.raises(Exception, match=r"[Ii]nvalid target group|bare filename"):
                await client.call_tool(
                    "prepare_dataset_aliases",
                    {
                        "dataset_dir": str(dataset_dir),
                        "rename_map": {"IMG": "../../outside/PWNED"},
                        "mode": "copy",
                    },
                )
            assert not (outside / "PWNED.mha").exists()

            ok = await client.call_tool(
                "prepare_dataset_aliases",
                {"dataset_dir": str(dataset_dir), "rename_map": {"IMG": "CT"}, "mode": "copy"},
            )
            assert ok.structured_content["created_count"] == 2

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_review_config_semantics_surfaces_reasoning_warnings(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client
    model_source = (Path(__file__).resolve().parents[2] / "examples" / "Synthesis" / "Model.py").read_text(
        encoding="utf-8"
    )
    review_config = """
Trainer:
  Model:
    classpath: Model:UNetpp5
    UNetpp5:
      outputs_criterions: None
      Patch: None
      dim: 2
  Dataset:
    groups_src:
      MR:
        groups_dest:
          MR:
            transforms: None
            patch_transforms: None
    Patch:
      patch_size:
      - 1
      - 256
      - 256
      overlap: None
      mask: None
      pad_value: 0
      extend_slice: 0
    dataset_filenames:
    - ./Dataset:a:mha
    augmentations: None
    subset: None
    filter: None
    use_cache: false
    batch_size: 1
  train_name: REVIEW
""".strip()

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            await client.call_tool(
                "write_session_file",
                {
                    "relative_path": "Model.py",
                    "content": model_source,
                },
            )
            await client.call_tool(
                "write_workflow_config",
                {
                    "workflow": "train",
                    "content": review_config,
                },
            )

            review = await client.call_tool(
                "check_config",
                {
                    "workflow": "train",
                },
            )
            review_data = review.structured_content
            warning_codes = {warning["code"] for warning in review_data["warnings"]}
            assert review_data["strategy_hint"] == "2d"
            assert "input_channel_context_mismatch" in warning_codes
            assert "no_non_input_groups_declared" in warning_codes
            assert review_data["summary"]["dataset"]["input_groups"] == ["MR"]  # is_input left out is true
            assert review_data["summary"]["model"]["local_metadata"]["detected_contract"]["in_channels"] == 5
            assert "check_config" in review_data["next_actions"]

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_inspect_object_signature_supports_local_custom_components(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client
    loss_source = """
class DiceFocalLoss:
    \"\"\"Hybrid overlap and hard-example loss.\"\"\"

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, smooth: float = 1e-5):
        self.alpha = alpha
        self.gamma = gamma
        self.smooth = smooth
""".strip()

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            await client.call_tool(
                "write_session_file",
                {
                    "relative_path": "Loss.py",
                    "content": loss_source,
                },
            )
            inspected = await client.call_tool(
                "inspect_object_signature",
                {
                    "classpath": "Loss:DiceFocalLoss",
                },
            )
            inspected_data = inspected.structured_content
            assert inspected_data["ok"] is True
            assert inspected_data["source"] == "local"
            assert inspected_data["doc_summary"] == "Hybrid overlap and hard-example loss."
            assert inspected_data["signature"] == "DiceFocalLoss(alpha=0.25, gamma=2.0, smooth=1e-05)"
            assert inspected_data["defaults"]["gamma"] == 2.0
            assert any(parameter["name"] == "alpha" for parameter in inspected_data["parameters"])

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_inspect_object_signature_isolates_library_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """An installed-library classpath is imported in the spawn subprocess, not in the server process.

    AGENTS.md invariant: code that imports/executes runs isolated. A local File:Class is parsed
    statically and must stay in-process (no multi-second spawn on the common path).
    """
    mcp_server = load_mcp_server()

    subprocess_calls: list[tuple[str, dict[str, object]]] = []
    real_summarize = mcp_server.summarize_classpath_signature

    def spy_run_api_in_subprocess(target: str, kwargs: dict[str, object]) -> dict[str, object]:
        subprocess_calls.append((target, kwargs))
        # Delegate statically so the tool still returns a valid payload; the point is to record the
        # routing decision, not to spawn a real interpreter in the test.
        return real_summarize(**kwargs)

    monkeypatch.setattr(mcp_server, "_run_api_in_subprocess", spy_run_api_in_subprocess)

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            await client.call_tool(
                "write_session_file",
                {"relative_path": "Loss.py", "content": "class MyLoss:\n    def __init__(self, a: float = 1.0): ...\n"},
            )

            # Local File:Class is parsed statically, it must NOT be routed to the subprocess.
            local = await client.call_tool("inspect_object_signature", {"classpath": "Loss:MyLoss"})
            assert local.structured_content["source"] == "local"
            assert subprocess_calls == []

            # Installed-library classpath: its import MUST be isolated in the subprocess.
            imported = await client.call_tool("inspect_object_signature", {"classpath": "json.decoder.JSONDecoder"})
            assert imported.structured_content["source"] == "imported"
            assert imported.structured_content["ok"] is True
            assert len(subprocess_calls) == 1
            target, kwargs = subprocess_calls[0]
            assert target == "konfai_mcp.server_support:summarize_classpath_signature"
            assert kwargs["classpath"] == "json.decoder.JSONDecoder"

            # The colon form 'pkg:mod:Class' resolves to a dotted module ('json.decoder') and imports too --
            # its first token has no dot, so it must NOT be mistaken for a local File:Class and stay in-process.
            colon_form = await client.call_tool("inspect_object_signature", {"classpath": "json:decoder:JSONDecoder"})
            assert colon_form.structured_content["source"] == "imported"
            assert len(subprocess_calls) == 2
            assert subprocess_calls[1][1]["classpath"] == "json:decoder:JSONDecoder"

            # A single token naming an installed package is imported too: no session json.py answers to it.
            package = await client.call_tool("inspect_object_signature", {"classpath": "json:JSONDecoder"})
            assert package.structured_content["source"] == "imported"
            assert len(subprocess_calls) == 3

    # The review routes the same way: an import ('pkg:Class', a bare builtin) goes to the subprocess, a local
    # File:Class stays in-process, and a failed subprocess leaves the review without the signature.
    review_calls: list[str] = []

    def spy_review(target: str, kwargs: dict[str, object], timeout_s: float | None = None) -> dict[str, object]:
        review_calls.append(str(kwargs["classpath"]))
        return real_summarize(**kwargs)

    monkeypatch.setattr("konfai_mcp.runner.run_api_in_subprocess", spy_review)
    review = mcp_server.SESSION._component_signature_for_classpath
    (tmp_path / "Loss.py").write_text("class MyLoss:\n    def __init__(self, a: float = 1.0): ...\n")
    assert review(tmp_path / "C.yml", "json:JSONDecoder")["source"] == "imported"
    assert review(tmp_path / "C.yml", "Dice")["ok"]
    assert review(tmp_path / "C.yml", "Loss:MyLoss")["source"] == "local"
    assert review_calls == ["json:JSONDecoder", "Dice"]

    def timed_out(*_: object, **__: object) -> None:
        raise TimeoutError

    monkeypatch.setattr("konfai_mcp.runner.run_api_in_subprocess", timed_out)
    assert review(tmp_path / "C.yml", "json:JSONDecoder") is None

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_leaderboard_ranks_runs_by_metric(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            metrics = {
                "run_low": metric_json("PRED:SEG:Dice", {"CASE_000": 0.61}),
                "run_high": metric_json("PRED:SEG:Dice", {"CASE_000": 0.82}),
                "run_mid": metric_json("PRED:SEG:Dice", {"CASE_000": 0.73}),
            }
            for run_name, content in metrics.items():
                await client.call_tool(
                    "write_session_file",
                    {
                        "relative_path": f"Evaluations/{run_name}/Metric_TRAIN.json",
                        "content": content,
                    },
                )

            ranked = await client.call_tool(
                "leaderboard",
                {
                    "metric": "Dice",
                    "split": "TRAIN",
                },
            )
            ranked_data = ranked.structured_content
            assert ranked_data["selected_metric"] == "PRED:SEG:Dice"
            assert ranked_data["best"]["run_name"] == "run_high"
            assert [row["run_name"] for row in ranked_data["leaderboard"]] == ["run_high", "run_mid", "run_low"]

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_metric_direction_and_leaderboard_controls(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()

    # A criterion named DiceLoss must rank as minimize despite the 'dice' token.
    direction, source = metric_direction("PRED:SEG:DiceLoss")
    assert direction == "min"
    assert source == "heuristic:min"
    assert metric_direction("PRED:SEG:Dice")[0] == "max"

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            workspace = Path(mcp_server.WORKSPACE_LAYOUT.workspace_dir())
            _write_run_metrics(workspace, "RUN_A", "PRED:SEG:DiceLoss", 0.2)
            _write_run_metrics(workspace, "RUN_B", "PRED:SEG:DiceLoss", 0.5)

            board = await client.call_tool("leaderboard", {"metric": "DiceLoss"})
            board_data = board.structured_content
            assert board_data["best"]["run_name"] == "RUN_A"
            assert board_data["available_splits"] == ["TRAIN"]

            flipped = await client.call_tool("leaderboard", {"metric": "DiceLoss", "direction": "max"})
            assert flipped.structured_content["best"]["run_name"] == "RUN_B"

            run_metrics = await client.call_tool("get_run_metrics", {"run_name": "RUN_B"})
            run_data = run_metrics.structured_content
            assert run_data["metrics"]["case"]["PRED:SEG:DiceLoss"]["CASE_000"] == 0.5
            assert run_data["split"] == "TRAIN"

            with pytest.raises(Exception, match=r"Available runs: .*RUN_A"):
                await client.call_tool("get_run_metrics", {"run_name": "MISSING"})

            with pytest.raises(Exception, match="Available splits"):
                await client.call_tool("leaderboard", {"split": "TEST"})

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_design_config_strategy_accepts_multiple_datasets(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    dataset_a = tmp_path / "dataset_a"
    dataset_b = tmp_path / "dataset_b"
    _create_alias_dataset(dataset_a)
    _create_alias_dataset(dataset_b)

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            strategy = await client.call_tool(
                "design_config_strategy",
                {
                    "task": "segmentation",
                    "dataset_dirs": [str(dataset_a), str(dataset_b)],
                    "group_roles": {"IMG": "input", "SEG": "target"},
                    "workflows": ["train", "evaluation"],
                    "modeling_intent": "2d",
                    "example": "Segmentation",
                },
            )
            strategy_data = strategy.structured_content
            assert strategy_data["dataset_dir"] is None
            assert strategy_data["dataset_summary"]["count"] == 2
            assert len(strategy_data["config_plan"]["dataset_entries"]) == 2
            assert any("provided datasets" in question for question in strategy_data["unresolved_questions"])

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_browse_dataset_surfaces_nested_candidate_root(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    dataset_root = tmp_path / "dataset"
    nested_root = dataset_root / "AB"
    nested_root.mkdir(parents=True, exist_ok=True)
    image = np.ones((2, 6, 6), dtype=np.float32)
    mask = np.ones((2, 6, 6), dtype=np.uint8)
    for index in range(2):
        case_dir = nested_root / f"CASE_{index:03d}"
        case_dir.mkdir()
        write_image(case_dir / "MR.nii.gz", image, sitk.sitkFloat32)
        write_image(case_dir / "CT.nii.gz", image, sitk.sitkFloat32)
        write_image(case_dir / "MASK.nii.gz", mask, sitk.sitkUInt8)

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            browsed = await client.call_tool(
                "inspect_dataset",
                {
                    "browse": True,
                    "dataset_dir": str(dataset_root),
                    "depth": 3,
                    "max_entries": 50,
                },
            )
            browsed_data = browsed.structured_content
            assert browsed_data["requested_path"] == str(dataset_root)
            assert browsed_data["root"] == str(nested_root)
            assert browsed_data["root_inferred"] is True
            assert browsed_data["case_count"] == 2
            assert browsed_data["common_groups"] == ["CT", "MASK", "MR"]
            assert browsed_data["candidate_dataset_roots"][0]["relative_path"] == "AB"

            inferred = await client.call_tool(
                "inspect_dataset", {"dataset_dir": str(dataset_root), "include_stats": False}
            )
            inferred_data = inferred.structured_content
            assert inferred_data["groups"] == {}
            assert "inspect_dataset" in inferred_data["next_actions"]
            assert inferred_data["candidate_dataset_roots"][0]["relative_path"] == "AB"

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_inspect_dataset_recognizes_a_bare_zarr_store_root(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """A single OME-Zarr store handed in as the root is one image, not a case tree.

    Walking it as cases would report the multiscale levels ('scale0'...) as cases and hide the
    store; the payload must say layout=single_store and carry a warning explaining the expected
    '<root>/<case>/<group>.zarr' layout instead of a bogus dataset_entry.
    """
    store = tmp_path / "brain.ome.zarr"
    for level in range(3):
        (store / f"scale{level}").mkdir(parents=True)
    (store / "zarr.json").write_text("{}", encoding="utf-8")

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            inferred = await client.call_tool("inspect_dataset", {"dataset_dir": str(store), "include_stats": False})
            data = inferred.structured_content
            assert data["layout"] == "single_store"
            assert data["dataset_entry"] is None
            # The warning must reach the tool payload (not just the internal scan).
            assert any("single OME-Zarr store" in warning for warning in data["warnings"])
            # The store itself is the only entry; its levels are not cases.
            assert data["total_cases"] == 1

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_read_dataset_file_previews_text_and_refuses_binary(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """Bounded sidecar reader: structured CSV preview, truncation flag, binary refusal."""
    labels = tmp_path / "labels.csv"
    labels.write_text("case,grade\nCASE_000,2\nCASE_001,3\n", encoding="utf-8")
    long_txt = tmp_path / "cases.txt"
    long_txt.write_text("\n".join(f"CASE_{i:03d}" for i in range(500)), encoding="utf-8")
    binary = tmp_path / "weights.bin"
    binary.write_bytes(b"\x00\x01\x02" * 64)

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            index = await mcp_server.read_tool_index()
            registered = set(index["tools"])

            csv_read = await client.call_tool("read_file", {"path": str(labels)})
            data = csv_read.structured_content
            assert data["kind"] == "delimited"
            assert data["columns"] == ["case", "grade"]
            assert data["rows"] == [["CASE_000", "2"], ["CASE_001", "3"]]
            assert data["truncated"] is False
            # The tool's own next_actions must be registered tool names (AGENTS.md anti-drift rule).
            assert set(data["next_actions"]) <= registered

            bounded = await client.call_tool("read_file", {"path": str(long_txt), "max_lines": 10})
            bounded_data = bounded.structured_content
            assert bounded_data["returned_lines"] == 10
            assert bounded_data["truncated"] is True

            # a later page streams the range: the whole file is never read into memory
            with patch.object(Path, "read_text", side_effect=AssertionError("whole file read")):
                paged = await client.call_tool("read_file", {"path": str(long_txt), "offset": 9, "max_chars": 8})
            assert paged.structured_content["content"] == "CASE_001"
            assert paged.structured_content["truncated"] is True

            with pytest.raises(Exception, match="binary"):
                await client.call_tool("read_file", {"path": str(binary)})
            with pytest.raises(Exception, match="inspect_dataset"):
                await client.call_tool("read_file", {"path": str(tmp_path)})

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_read_file_answers_a_volume_with_its_header(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """Seen live: handed one image, an agent asks read_file for its header before anything else. The geometry
    is what it wants, and what preview_volume reports for the same file."""
    sitk = pytest.importorskip("SimpleITK")

    image = sitk.Image([8, 6, 4], sitk.sitkInt16)
    image.SetSpacing([1.0, 2.0, 3.0])
    image.SetOrigin([10.0, -5.0, 0.5])
    volume = tmp_path / "CT.mha"
    sitk.WriteImage(image, str(volume))

    mcp_server = load_mcp_server()
    client_cls = fastmcp.Client

    async def scenario() -> None:
        async with client_cls(mcp_server.mcp) as client:
            header = (await client.call_tool("read_file", {"path": str(volume)})).structured_content
            preview = (await client.call_tool("preview_volume", {"path": str(volume)})).structured_content
            registered = set((await mcp_server.read_tool_index())["tools"])

            await client.call_tool("initialize_session", {"overwrite": True})
            predicted = Path(mcp_server.WORKSPACE_LAYOUT.workspace_dir()) / "Predictions" / "CT.mha"
            predicted.parent.mkdir()
            predicted.write_bytes(volume.read_bytes())
            for path in ("Predictions/CT.mha", str(predicted)):  # inside the session, as outside of it
                read = (await client.call_tool("read_file", {"path": path})).structured_content
                assert read["kind"] == "volume_header" and read["volume"] == header["volume"], path

        assert header["kind"] == "volume_header"
        assert header["volume"]["size_xyz"] == [8, 6, 4]
        assert header["volume"]["spacing_xyz"] == [1.0, 2.0, 3.0]
        assert header["volume"]["origin_xyz"] == [10.0, -5.0, 0.5]
        assert (header["volume"]["components"], header["volume"]["pixel_type"]) == (1, "16-bit signed integer")
        assert preview["volume"].items() <= header["volume"].items()
        assert set(header["next_actions"]) <= registered

    asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_mcp_server_read_dataset_file_summarises_an_itk_transform_h5(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """A registration's Transform.h5 returns a structured summary instead of a binary refusal.

    Seen live: an agent asked to verify a known 5-voxel shift had the number in Transform.h5 and no
    tool that could open it. Linear transforms expose their parameters; dense fields a displacement
    summary. The same summary inside the session, where run_app writes it: never a text dump."""
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")

    transform = tmp_path / "Transform.h5"
    field = np.zeros((4 * 4 * 2, 3))
    field[:, 1] = 5.0
    with h5py.File(transform, "w") as handle:
        group = handle.create_group("TransformGroup/0")
        group.create_dataset("TransformType", data=[b"DisplacementFieldTransform_double_3_3"])
        group.create_dataset("TransformFixedParameters", data=np.array([4.0, 4.0, 2.0]))
        group.create_dataset("TransformParameters", data=field.reshape(-1))
        rigid = handle.create_group("TransformGroup/1")
        rigid.create_dataset("TransformType", data=[b"Euler3DTransform_double_3_3"])
        rigid.create_dataset("TransformParameters", data=np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0]))
        spline = handle.create_group("TransformGroup/2")
        spline.create_dataset("TransformType", data=[b"BSplineTransform_double_3_3"])
        spline.create_dataset("TransformParameters", data=field.reshape(-1))
    plain = tmp_path / "features.h5"
    with h5py.File(plain, "w") as handle:
        handle.create_dataset("data", data=np.ones(8))

    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            read = await client.call_tool("read_file", {"path": str(transform)})
            data = read.structured_content
            assert data["kind"] == "itk_transform"
            dense, linear, spline = data["transforms"]
            assert dense["type"] == "DisplacementFieldTransform_double_3_3"
            assert dense["displacement_summary"]["mean_xyz"] == [0.0, 5.0, 0.0]
            assert dense["displacement_summary"]["max_magnitude"] == 5.0
            assert linear["parameters"] == [0.0, 0.0, 0.0, 0.0, 5.0, 0.0]
            assert spline["parameter_count"] == 96 and "displacement_summary" not in spline  # stored axis by axis

            # An HDF5 that is NOT an ITK transform keeps the binary refusal.
            with pytest.raises(Exception, match="binary"):
                await client.call_tool("read_file", {"path": str(plain)})

            await client.call_tool("initialize_session", {"overwrite": True})
            in_session = Path(mcp_server.WORKSPACE_LAYOUT.workspace_dir()) / "Predictions" / "case" / "Transform.h5"
            in_session.parent.mkdir(parents=True)
            in_session.write_bytes(transform.read_bytes())
            diverged = in_session.with_name("Diverged.h5")
            with h5py.File(diverged, "w") as handle:
                group = handle.create_group("TransformGroup/0")
                group.create_dataset("TransformType", data=[b"TranslationTransform_double_3_3"])
                group.create_dataset("TransformParameters", data=np.array([np.nan, 0.0, 1.0]))
            read = await client.call_tool("read_file", {"path": str(diverged)})
            assert read.structured_content["transforms"][0]["parameters"] == [None, 0.0, 1.0]
            for path in ("Predictions/case/Transform.h5", str(in_session)):
                read = await client.call_tool("read_file", {"path": path})
                assert read.structured_content["kind"] == "itk_transform", path
                assert read.structured_content["transforms"][1]["parameters"] == [0.0, 0.0, 0.0, 0.0, 5.0, 0.0]

    asyncio.run(scenario())


def test_a_dense_field_summary_is_computed_in_bounded_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The summary of a displacement field never loads it whole: sliced accumulation must equal
    the single-pass numbers, or a bounded read would be a wrong read."""
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    from konfai_mcp import file_io

    rng = np.random.default_rng(7)
    field = rng.normal(size=(50, 3))
    transform = tmp_path / "Transform.h5"
    with h5py.File(transform, "w") as handle:
        group = handle.create_group("TransformGroup/0")
        group.create_dataset("TransformType", data=[b"DisplacementFieldTransform_double_3_3"])
        group.create_dataset("TransformParameters", data=field.reshape(-1))

    monkeypatch.setattr(file_io, "_DENSE_CHUNK_ELEMENTS", 9)  # 3 vectors per slice: many chunks
    summary = file_io._itk_transform_summary(transform)["transforms"][0]["displacement_summary"]

    magnitudes = np.linalg.norm(field, axis=1)
    assert summary["vectors"] == 50
    assert summary["mean_xyz"] == [round(float(v), 4) for v in field.mean(axis=0)]
    assert summary["std_xyz"] == [round(float(v), 4) for v in field.std(axis=0)]
    assert summary["mean_magnitude"] == round(float(magnitudes.mean()), 4)
    assert summary["max_magnitude"] == round(float(magnitudes.max()), 4)


def test_design_config_strategy_uses_per_root_extension(tmp_path: Path) -> None:
    mha_case = tmp_path / "MhaDataset" / "case_001"
    nii_case = tmp_path / "NiiDataset" / "case_001"
    mha_case.mkdir(parents=True)
    nii_case.mkdir(parents=True)
    (mha_case / "MR.mha").write_text("", encoding="utf-8")
    (nii_case / "MR.nii.gz").write_text("", encoding="utf-8")

    payload = _session_service(tmp_path).design_config_strategy_payload(
        dataset_dir=None,
        dataset_dirs=[mha_case.parent, nii_case.parent],
        task="synthesis",
    )
    entries = payload["config_plan"]["dataset_entries"]
    by_path = {entry["path"]: entry["entry"] for entry in entries}
    assert by_path[str(mha_case.parent)].endswith(":a:mha")
    assert by_path[str(nii_case.parent)].endswith(":a:nii.gz")


def test_browse_dataset_depth_is_inclusive_and_bounded(tmp_path: Path) -> None:
    dataset = tmp_path / "root"
    (dataset / "A" / "B" / "C").mkdir(parents=True)
    service = _session_service(tmp_path)

    depth1 = service.browse_dataset_payload(dataset, depth=1)
    assert depth1["entries"], "depth=1 must still list the immediate children"
    assert max(entry["depth"] for entry in depth1["entries"]) == 1
    assert {entry["path"] for entry in depth1["entries"]} == {"A"}

    depth2 = service.browse_dataset_payload(dataset, depth=2)
    paths = {entry["path"] for entry in depth2["entries"]}
    assert max(entry["depth"] for entry in depth2["entries"]) == 2
    assert "A/B" in paths
    assert "A/B/C" not in paths


@pytest.mark.usefixtures("workspace_root")
def test_a_config_is_checked_against_the_schema_when_written_and_reviewed(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """Every mistake comes back at once, at its key: a component KonfAI refuses blocks the run, a key it
    does not read is a warning, as the engine itself treats them."""
    mcp_server = load_mcp_server()
    segmentation = Path(__file__).resolve().parents[2] / "examples" / "Segmentation"
    example = (segmentation / "Config.yml").read_text()
    content = example.replace("  epochs:", "  epoch: 3\n  epochs:", 1).replace("Standardize:", "Standardise:", 1)

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("initialize_session", {"overwrite": True})
            model = (segmentation / "UNet.yml").read_text()
            await client.call_tool("write_session_file", {"relative_path": "UNet.yml", "content": model})
            written = await client.call_tool("write_workflow_config", {"workflow": "train", "content": content})
            errors = written.structured_content["schema_errors"]
            assert "Trainer: unknown key 'epoch' (did you mean 'epochs'?)" in errors
            assert any("unknown 'Standardise' (did you mean 'Standardize'?)" in error for error in errors)
            assert written.structured_content["next_actions"][0] == "write_workflow_config"

            review = (await client.call_tool("check_config", {"workflow": "train"})).structured_content
            blocking = [issue["message"] for issue in review["blocking_issues"] if issue["code"] == "config_schema"]
            unread = [warning["message"] for warning in review["warnings"] if warning["code"] == "config_key_unread"]
            assert len(blocking) == 1 and "Standardise" in blocking[0]
            assert unread == ["Trainer: unknown key 'epoch' (did you mean 'epochs'?)"]
            assert review["ok"] is False

            # A value of the wrong type is reported, not read by the semantic checks that follow.
            wrong_type = example.replace("extend_slice: 0", "extend_slice: [1, 2]", 1)
            await client.call_tool("write_workflow_config", {"workflow": "train", "content": wrong_type})
            review = (await client.call_tool("check_config", {"workflow": "train"})).structured_content
            assert [issue["code"] for issue in review["blocking_issues"]] == ["config_schema"]
            assert "extend_slice" in review["blocking_issues"][0]["message"]

            await client.call_tool("write_workflow_config", {"workflow": "train", "content": "Trainer: []\n"})
            review = (await client.call_tool("check_config", {"workflow": "train"})).structured_content
            assert [issue["message"] for issue in review["blocking_issues"]] == ["Trainer: [] is not a mapping"]

            fixed = await client.call_tool("write_workflow_config", {"workflow": "train", "content": example})
            assert fixed.structured_content["schema_errors"] == []

    asyncio.run(scenario())
