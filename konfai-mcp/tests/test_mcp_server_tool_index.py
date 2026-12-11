# SPDX-License-Identifier: Apache-2.0
"""Anti-drift guards: the tool index is generated from the registry, and every
next_actions token emitted by payload builders is a callable registered tool."""

import asyncio
import importlib.util
import json
import re
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

fastmcp = pytest.importorskip("fastmcp")


def _registered_names(mcp_server: ModuleType) -> tuple[set[str], set[str]]:
    async def scenario() -> tuple[set[str], set[str]]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            tools = {tool.name for tool in await client.list_tools()}
            prompts = {prompt.name for prompt in await client.list_prompts()}
            return tools, prompts

    return asyncio.run(scenario())


@pytest.mark.usefixtures("workspace_root")
def test_tool_index_is_generated_from_registry(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()
    tool_names, prompt_names = _registered_names(mcp_server)

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            index = await client.read_resource("guide://tool-index")
            payload = json.loads("\n".join(getattr(item, "text", str(item)) for item in index))
            assert payload["generated_from_registry"] is True
            assert set(payload["tools"]) == tool_names
            assert set(payload["prompts"]) == prompt_names
            assert all(description for description in payload["tools"].values())

    asyncio.run(scenario())


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_SKILLS = _PACKAGE_ROOT / "konfai_mcp" / "skills"
_TOOL_REFERENCE = _SKILLS / "konfai-experiments" / "references" / "tool-reference.md"


@pytest.mark.usefixtures("workspace_root")
def test_committed_tool_reference_matches_the_generator(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    load_mcp_server()
    spec = importlib.util.spec_from_file_location(
        "generate_tool_reference", _PACKAGE_ROOT / "scripts" / "generate_tool_reference.py"
    )
    assert spec is not None and spec.loader is not None
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)

    assert _TOOL_REFERENCE.read_text(encoding="utf-8") == asyncio.run(generator.render()), (
        "stale tool-reference.md: regenerate it with konfai-mcp/scripts/generate_tool_reference.py"
    )


@pytest.mark.usefixtures("workspace_root")
def test_job_payload_next_actions_are_registered_tools(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    mcp_server = load_mcp_server()
    tool_names, _ = _registered_names(mcp_server)

    from konfai_mcp.server_jobs import Job, JobRegistry

    registry = JobRegistry({"queued", "running"})
    for kind in (
        "train",
        "prediction",
        "evaluation",
        "transform",
        "infer",
        "finetune",
        "evaluate",
        "uncertainty",
        "pipeline",
    ):
        for status in ("running", "done", "error", "killed"):
            job = Job(
                job_id=f"{kind}-{status}",
                session="default",
                kind=kind,  # type: ignore[arg-type]
                command=["fake"],
                cwd=tmp_path,
                log_path=tmp_path / "job.log",
                config_path=tmp_path / "Config.yml",
                status=status,  # type: ignore[arg-type]
            )
            payload = registry.payload(job, lambda value: None)
            unknown = [action for action in payload["next_actions"] if action not in tool_names]
            assert not unknown, f"{kind}/{status} suggests unregistered tools: {unknown}"
            assert all(str(uri).startswith("job://") for uri in payload["next_resources"])

    # A tuned app run takes the refine branch, which suggests a different set of tools: cover it too.
    tuned = Job(
        job_id="infer-tuned",
        session="default",
        kind="infer",
        command=["fake"],
        cwd=tmp_path,
        log_path=tmp_path / "job.log",
        config_path=tmp_path / "Config.yml",
        status="done",
        set_parameters=["iterations=300"],
    )
    tuned_payload = registry.payload(tuned, lambda value: None)
    assert not [action for action in tuned_payload["next_actions"] if action not in tool_names]


@pytest.mark.usefixtures("workspace_root")
def test_design_strategy_asks_instead_of_ping_ponging(
    tmp_path: Path,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    dataset_dir = tmp_path / "dataset"
    case_dir = dataset_dir / "CASE_000"
    case_dir.mkdir(parents=True)
    (case_dir / "CT.mha").write_bytes(b"\x00")
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            planned = await client.call_tool(
                "design_config_strategy",
                {"task": "segmentation", "dataset_dir": str(dataset_dir)},
            )
            payload = planned.structured_content
            assert payload["unresolved_questions"]
            # An unambiguous single-root dataset must NOT loop back to dataset inspection:
            # the agent should ask the user, then re-call with group_roles/workflows.
            assert payload["next_actions"] == ["design_config_strategy"]
            assert "Ask the user" in payload["how_to_resolve_questions"]

    asyncio.run(scenario())


def test_stage_actions_name_only_registered_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """STAGE_ACTIONS drives every [now] step and button; a renamed tool would leave a stage pointing at
    nothing, and only job payloads had a drift guard until now."""
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()
    tool_names, _ = _registered_names(mcp_server)
    from konfai_mcp.experiment_state import STAGE_ACTIONS

    for stage, actions in STAGE_ACTIONS.items():
        missing = [action for action in actions if action not in tool_names]
        assert not missing, f"stage '{stage}' names unregistered tools: {missing}"


@pytest.mark.parametrize("workflow", ["transform", "Transform", "TRANSFORM", "train", "Train"])
def test_validated_config_names_only_registered_tools(
    workflow: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """The parameter is documented case-insensitive, so the launcher cannot be the raw string.

    The job-payload guard above never saw this builder, and an agent handed 'run_Transform' calls a
    tool that does not exist. A transform's plan also has to come first, as it does everywhere else.
    """
    monkeypatch.setenv("KONFAI_MCP_WORKSPACES_ROOT", str(tmp_path / "workspaces"))
    mcp_server = load_mcp_server()
    tool_names, _ = _registered_names(mcp_server)
    monkeypatch.setattr(mcp_server.SESSION, "validate_semantics", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(mcp_server.SESSION, "session_summary", lambda *a, **k: {"next_actions": []})

    actions = mcp_server.check_config(workflow=workflow, level="instantiate")["next_actions"]

    assert not [action for action in actions if action not in tool_names], actions
    if workflow.lower() == "transform":
        assert actions.count("run_transform") == 1


@pytest.mark.usefixtures("workspace_root")
def test_the_resources_the_skill_names_are_listed_by_the_client(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """The experiments skill sends its reader to resources/list and resources/templates/list for the live list."""
    skill = _SKILLS / "konfai-experiments" / "references" / "resources-and-clients.md"
    named = set(re.findall(r"`(\w+://[^`\s]+)`", skill.read_text(encoding="utf-8")))
    mcp_server = load_mcp_server()

    async def scenario() -> set[str]:
        async with fastmcp.Client(mcp_server.mcp) as client:
            resources = {str(resource.uri) for resource in await client.list_resources()}
            return resources | {template.uri_template for template in await client.list_resource_templates()}

    listed = asyncio.run(scenario())
    assert named, skill
    assert named <= listed, sorted(named - listed)


@pytest.mark.usefixtures("workspace_root")
def test_a_skills_client_lists_and_reads_the_served_skills(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """Every skill folder of the package is served over the Skills extension, file for file."""
    from fastmcp.skills import SkillsClientExtension

    mcp_server = load_mcp_server()
    names = sorted(path.parent.name for path in _SKILLS.glob("*/SKILL.md"))

    async def scenario() -> tuple[list[str], dict[str, bytes]]:
        async with fastmcp.Client(mcp_server.mcp, extensions=[SkillsClientExtension()]) as client:
            listed = sorted(str(skill.uri) for skill in await client.list_skills())
            return listed, (await client.read_skill("skill://konfai-experiments/SKILL.md")).files

    listed, files = asyncio.run(scenario())
    assert len(names) >= 5
    assert listed == [f"skill://{name}/SKILL.md" for name in names]
    assert files["SKILL.md"] == (_SKILLS / "konfai-experiments" / "SKILL.md").read_bytes()
    assert "references/tool-reference.md" in files


@pytest.mark.usefixtures("workspace_root")
def test_the_served_skills_name_tools_parameters_files_and_skills_that_exist(
    load_mcp_server: Callable[[], ModuleType],
) -> None:
    """An agent follows a skill to the letter: a tool, a parameter, a file or a skill it names must exist."""
    mcp_server = load_mcp_server()
    tools = {tool.name: set(tool.parameters["properties"]) for tool in asyncio.run(mcp_server.mcp.list_tools())}
    parameters = set().union(*tools.values())
    verbs = {name.split("_")[0] for name in tools}
    skills = {path.parent.name for path in _SKILLS.glob("*/SKILL.md")}

    wrong: list[str] = []
    for document in sorted(_SKILLS.rglob("*.md")):
        if document == _TOOL_REFERENCE:  # generated from the registry
            continue
        text, where = document.read_text(encoding="utf-8"), document.relative_to(_SKILLS)
        for name, arguments in re.findall(r"`(\w+)\(([^`]*)\)`", text):
            if name not in tools:
                wrong.append(f"{where}: {name}() is not a tool")
                continue
            wrong += [f"{where}: {name}() has no {p}" for p in re.findall(r"(\w+)=", arguments) if p not in tools[name]]
        for name in re.findall(r"`([a-z]+(?:_[a-z]+)+)`", text):
            if name.split("_")[0] in verbs and name not in tools and name not in parameters:
                wrong.append(f"{where}: {name} is neither a tool nor a parameter")
        for target in re.findall(r"\]\(([^)#]+)\)", text):
            if "://" not in target and not (document.parent / target).is_file():
                wrong.append(f"{where}: {target} is not a file of the skill")
        wrong += [
            f"{where}: no skill {name}" for name in re.findall(r"`(konfai-[a-z-]+)` skill", text) if name not in skills
        ]

    assert not wrong, "\n".join(wrong)
    assert not [name for name in skills if name not in mcp_server.SERVER_INSTRUCTIONS], "a skill the instructions omit"


@pytest.mark.usefixtures("workspace_root")
def test_the_server_instructions_fit_what_a_client_keeps(load_mcp_server: Callable[[], ModuleType]) -> None:
    """Claude Code keeps the first 2048 characters of a server's instructions: past that, the end is never read."""
    mcp_server = load_mcp_server()
    tools = {tool.name for tool in asyncio.run(mcp_server.mcp.list_tools())}

    assert len(mcp_server.SERVER_INSTRUCTIONS) <= 2048
    assert not [name for name in tools if name not in mcp_server.SERVER_INSTRUCTIONS]


@pytest.mark.usefixtures("workspace_root")
def test_the_listed_schemas_are_lean(load_mcp_server: Callable[[], ModuleType]) -> None:
    """An optional parameter lists as its type (no anyOf-null, no default null), a free-form output schema is not
    listed, and a call still accepts an explicit null."""
    mcp_server = load_mcp_server()

    async def scenario() -> None:
        async with fastmcp.Client(mcp_server.mcp) as client:
            for tool in await client.list_tools():
                assert tool.output_schema is None or tool.output_schema.get("properties"), tool.name
                for name, prop in tool.input_schema.get("properties", {}).items():
                    assert {"type": "null"} not in prop.get("anyOf", []), (tool.name, name)
                    assert not ("default" in prop and prop["default"] is None), (tool.name, name)
            result = await client.call_tool("check_component", {"classpath": "json", "kind": None})
            assert result.structured_content is not None

    asyncio.run(scenario())


def test_every_tool_call_leaves_a_line_in_the_usage_log(
    workspace_root: Path, load_mcp_server: Callable[[], ModuleType]
) -> None:
    mcp_server = load_mcp_server()

    async def scenario() -> bool:
        async with fastmcp.Client(mcp_server.mcp) as client:
            await client.call_tool("describe_konfai_capabilities", {})
            failed = await client.call_tool("get_job_status", {"job_id": "no-such-job"}, raise_on_error=False)
            return bool(failed.is_error)

    failed = asyncio.run(scenario())
    lines = [json.loads(line) for line in (workspace_root / "tool_calls.jsonl").read_text().splitlines()]
    assert [line["tool"] for line in lines[-2:]] == ["describe_konfai_capabilities", "get_job_status"]
    assert lines[-2]["ok"] is True and lines[-1]["ok"] is (not failed)
    assert "arguments" not in lines[-1] and set(lines[-1]) == {"ts", "tool", "session", "ok", "ms"}


_RETIRED_TOOLS = (
    "browse_dataset read_dataset_file read_session_file read_template_file check_external_dependency "
    "run_component_smoke_test review_config_semantics validate_config_semantics create_session switch_session "
    "delete_session import_experiment list_jobs wait_for_job request_validation set_live_tunables "
    "list_app_parameters export_app import_app register_app_source unregister_app_source list_scout_reports "
    "fidopt_list_datasets fidopt_describe_dataset fidopt_list_methods plan_transform"
).split()


def test_no_string_in_the_package_names_a_retired_tool() -> None:
    """Descriptions, messages, hints and docstrings name the tools a client can call, not the ones they replaced."""
    import ast

    pattern = re.compile(r"\b(" + "|".join(_RETIRED_TOOLS) + r")\b")
    offenders = []
    for source in sorted((_PACKAGE_ROOT / "konfai_mcp").glob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and pattern.search(node.value):
                offenders.append(f"{source.name}:{node.lineno}: {pattern.search(node.value).group(0)}")
    assert offenders == []


@pytest.mark.usefixtures("workspace_root")
def test_read_file_reads_a_resource_uri(load_mcp_server: Callable[[], ModuleType]) -> None:
    mcp_server = load_mcp_server()

    async def scenario() -> dict:
        async with fastmcp.Client(mcp_server.mcp) as client:
            result = await client.call_tool("read_file", {"path": "guide://tool-index", "max_chars": 500})
            return result.structured_content

    payload = asyncio.run(scenario())
    assert payload["uri"] == "guide://tool-index" and payload["truncated"] is True
    assert len(payload["content"]) == 500 and "tools" in payload["content"]
