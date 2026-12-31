# MCP server

`konfai-mcp` lets your AI assistant use KonfAI: read a dataset, write a config, run it and compare the results. It works
with any client of the Model Context Protocol, such as Claude Code, Claude Desktop, Cursor or Codex. For a chat that is
ready to use, see {doc}`KonfAI Studio <studio>`.

## Connect your assistant

```bash
python -m pip install "konfai[imaging]" konfai-apps konfai-mcp
```

Then give the full path of the `konfai-mcp` command to your assistant. `which konfai-mcp` prints it.

**Claude Code**

```bash
claude mcp add konfai -- /path/to/venv/bin/konfai-mcp
```

**Claude Desktop** (`claude_desktop_config.json`) and **Cursor** (`.cursor/mcp.json`)

```json
{"mcpServers": {"konfai": {"command": "/path/to/venv/bin/konfai-mcp"}}}
```

**Codex** (`~/.codex/config.toml`)

```toml
[mcp_servers.konfai]
command = "/path/to/venv/bin/konfai-mcp"
tool_timeout_sec = 3600
```

The assistant works in `~/KonfAI_Workspaces`. {doc}`../reference/environment` lists the variables that change this folder and
the other settings.

## Try a first request

> Inspect /path/to/my/data and list its cases and images. Find a published segmentation app that fits them, then explain how
> to run it and check the result.

The assistant can run an app, train it further, or train from a config. Before a long training, ask it to check the config
with `check_config(level='train_step')`: it runs one step, where the default check only reads the file.

## Apps run code

An app runs its own Python code. The apps of the catalogue run without a question. For any other one, or
an app at a commit or a pull request that anyone could have published, the assistant must say that it accepts the code
(`allow_untrusted_code=True`). Add only sources you trust.

The server runs local and Hugging Face apps. To run an app on a remote app server, use the
{doc}`command line <../reference/app-server-api>`.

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

Most answers name the next useful calls. The
[full reference](https://github.com/fideus-labs/KonfAI/blob/main/konfai-mcp/konfai_mcp/skills/konfai-experiments/references/tool-reference.md)
says what each tool takes.

`session(action='import')` brings in an experiment made elsewhere: it copies the configs, the code and the outputs, and links
the dataset. `include_artifacts='copy'` copies the dataset too, and `'none'` takes the configs and the code only.

## Run it on another machine

```bash
konfai-mcp --transport streamable-http --host 0.0.0.0 --port 8123 --bearer-token "$TOKEN"
```

A network address without a token is refused. With several copies of the server behind a load balancer, add
`--stateless-http`, give them the same workspace folder, and send the calls about a run to the server that started it.
