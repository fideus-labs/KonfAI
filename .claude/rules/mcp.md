---
paths:
  - "konfai-mcp/**"
---

# The MCP server

**Safety**

- Workspace and app code runs through `run_api_in_subprocess`. A check reads a scratch copy beside the config and
  never writes the original.
- A workspace path goes through `resolve_workspace_relative_path`. Four tools write where the caller says, by design:
  `fetch_app(path=...)`, which refuses to replace a file without `overwrite=True`; `package_app_from_session`;
  `prepare_dataset_aliases`, which replaces a file only with `overwrite=True` and moves one only with
  `allow_destructive=True`; and `run_transform`, which writes wherever the config's `Write:` points, in the user's own
  tree. A bare name that becomes part of a path refuses separators.
- App code runs unasked only for an app of a catalogue source, matched exactly: never by prefix, never by where a
  folder sits. A Hugging Face source covers its branches and tags, not a pull request's ref (`refs/pr/N`) or a bare
  commit id, which anyone can publish. Everything else goes through `AppService._require_trust`. `fidopt_run` runs
  unasked only an app FidOpt's own catalogue lists, at no other revision.
- `cancel_job` kills the job's whole process group, the DDP ranks included.
- Over HTTP without a bearer token, the server binds to loopback only and answers loopback `Host` names only, unless
  `--i-know-this-is-insecure` is given.
- Scout's images reach a cloud model only with `allow_cloud_images`. The `fidopt_*` tools call FidOpt's own CLI, for
  the operations `KONFAI_MCP_FIDOPT_ALLOWED` names, and reimplement nothing of it.

**Changing a tool**

- Give each parameter a `Field(description=...)`. A tool that returns `next_actions` names registered tools, and its
  own test asserts it: `test_mcp_server_tool_index.py` covers job payloads, stage actions and `check_config`.
- After a change of description, run `python konfai-mcp/scripts/generate_tool_reference.py`.
- A workflow kind is one `WorkflowSpec` in `konfai_mcp/workflows.py` and its two `Literal` aliases.
- A skill is a folder of `konfai_mcp/skills/`, linked from `.claude/skills/`. It ships in the wheel and states only
  what the server does: follow it on the fixtures before committing it.

**Proving it works**

Drive a real objective through a `fastmcp.Client`, as `test_mcp_server_segmentation_pipeline.py` does, on the datasets
`konfai-mcp/tests/mcp_test_helpers.py` builds. Then check the job's status is `done` and open what it wrote (the config,
`Predictions/`, the `Metric_*.json`): a tool that returns without an error has proved nothing.
