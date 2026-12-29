# MCP workflows (MCP server)

Connect an MCP client to KonfAI so it can inspect datasets, write configurations,
launch jobs and read their results. If you want a ready-made chat interface, use
{doc}`studio`.

`konfai-mcp` implements the Model Context Protocol. The client operates the same YAML
workflows as the CLI, and each run keeps its configuration, logs and metrics.

## Running the server

Install the packages, then start the server:

```bash
pip install "konfai[imaging]" konfai-apps konfai-mcp

konfai-mcp            # stdio transport by default
```

To serve code you edited, install from a checkout:

```bash
pip install -e ".[dev,imaging]" -e ./konfai-apps -e ./konfai-mcp
```

Point your assistant at the `konfai-mcp` command, by its full path when it is in a virtual environment.

Claude Code:

```bash
claude mcp add konfai -- /path/to/venv/bin/konfai-mcp
```

Claude Desktop and Cursor, in `claude_desktop_config.json` or `.cursor/mcp.json`:

```json
{"mcpServers": {"konfai": {"command": "/path/to/venv/bin/konfai-mcp"}}}
```

Codex, in `~/.codex/config.toml`, here with a longer timeout for its tools and two optional variables, which the other
clients take in an `env` entry:

```toml
[mcp_servers.konfai]
command = "/path/to/venv/bin/konfai-mcp"
tool_timeout_sec = 3600

[mcp_servers.konfai.env]
KONFAI_MCP_WORKSPACES_ROOT = "/path/to/workspaces"
KONFAI_MCP_APP_CATALOG = "/path/to/my_apps.json"   # optional: your own app sources
```

## Try a first request

Ask the connected client to inspect a dataset before running a job:

> Inspect /path/to/my/data and list its cases and image groups. Find a published
> segmentation app that fits these inputs, then explain how to run and check it.

The client can run a published app, fine-tune it or train from a configuration.
Check the completed job status and written outputs before interpreting its metrics;
validation at its default level reads the config and builds nothing. Request
`check_config(level='train_step')` for a forward and backward pass.

An app of a catalogue source runs without a question, although it loads the app's Python code and can
install its requirements. You accept that when you add the source: `app_sources(action='add')` takes
`allow_untrusted_code=True`, and so does one call on an app outside the catalogue, or on a source's app at a
pull request's revision (`@refs/pr/N`) or at a bare commit id, which anyone can publish. Add only a source you
trust.
`list_apps` and `describe_app` only read metadata, except `describe_app(parameters=True)`, which imports the
app's model class in a subprocess. The catalogue can list remote app servers, but `run_app`
executes **local and Hugging Face apps only**.
Use the {doc}`Apps CLI <apps>` to execute an app on a remote app server.

## Host the MCP server remotely

Over the network, use the streamable HTTP transport with a token:

```bash
konfai-mcp --transport streamable-http --host 0.0.0.0 --port 8123 --bearer-token "$TOKEN"
```

A network address without a token is refused. `--stateless-http` (and `--json-response` for buffering
proxies) lets several replicas run behind a load balancer. Workspaces live on disk under
`KONFAI_MCP_WORKSPACES_ROOT`, but the list of running jobs is per process: point replicas at one workspace
folder and send a job's monitoring calls to the process that runs it.

## Tool surface at a glance

| Stage | Tools |
|---|---|
| Orient | `describe_konfai_capabilities`, `describe_config_schema`, `describe_extension_points`, `list_components`, `inspect_object_signature` |
| Dataset | `inspect_dataset(browse=True)`, `inspect_dataset`, `read_file`, `preview_volume`, `prepare_dataset_aliases`, `generate_folds` |
| Author | `design_config_strategy`, `initialize_session`, `write_workflow_config`, `write_session_file`, `describe_model_outputs` |
| Validate | `check_config`, `check_config(level='instantiate')`, `check_component` |
| Run | `run_train`, `run_resume`, `run_batch`, `run_prediction`, `run_evaluation`, `run_transform(dry_run=True)` → `run_transform` |
| Follow and steer | `get_job_status(wait=True)`, `read_live_metrics`, `read_job_log`, `control_training`, `cancel_job` |
| Compare and keep | `leaderboard`, `compare_runs`, `get_run_metrics`, `read_training_curves`, `diff_run_configs`, `export_run_record`, `delete_run` |
| Use an app | `list_apps`, `describe_app`, `describe_app(parameters=True)`, `run_app` (`infer`, `evaluate`, `uncertainty`, `pipeline`), `fetch_app` (modify-then-run), `run_registration_evaluate` |
| Adapt and package | `fine_tune_app`, `fetch_app` → `run_resume` (`weights_only=True`), `package_app_from_session`, `fetch_app(path=...)`, `app_sources(action='add')` |
| Inspect with Scout | `run_scout_inspection`, `read_scout_report` |
| Score with FidOpt | `fidopt_catalog`, `fidopt_table`, `fidopt_run` |
| Sessions | `session`, `summarize_session` |

Most answers include `next_actions`, the valid next calls. What each tool does and takes is in the
[generated reference](https://github.com/fideus-labs/KonfAI/blob/main/konfai-mcp/konfai_mcp/skills/konfai-experiments/references/tool-reference.md),
which the server also answers as `guide://tool-index`.

`session(action='import')` brings in an experiment made outside the server: configs, code, `Checkpoints/`,
`Predictions/` and the other outputs are copied, and `Dataset/` is linked (copied where links are not allowed).
`include_artifacts='copy'` copies the dataset too, `'none'` imports configs and code only.
