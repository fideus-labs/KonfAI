# KonfAI MCP Server

`konfai-mcp` turns KonfAI into a backend an MCP client can *drive*. Give it a dataset
and a goal in plain language and it inspects the data, picks the cheapest path that
fits (reuse a published model, fine-tune one, or train from scratch), writes and
validates the config, runs training / prediction / evaluation, monitors the jobs, and
returns metrics with a record you can reproduce.

It is the counterpart of the CLI for an MCP client: the same framework and the same
YAML, exposed as structured tools instead of files you edit by hand.

## What you can ask for

Typical requests:

- reproduce a paper from a structured description
- train a model on a new dataset for a known task such as segmentation or synthesis
- run several experiments, evaluate them, and select the best run
- recover from invalid configs, missing artifacts, or dataset mismatches

## Installation

```bash
pip install konfai-mcp
```

This installs the `konfai-mcp` command. To read `.mha`/`.nii` data or to train, also
install the imaging extra in the same environment: `pip install "konfai[imaging]"`.
The wheel carries the repository's `examples/`, which are the templates a session
starts from (`templates://list`).

### From the KonfAI repository

For local development, install both the KonfAI core package and the MCP package:

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI

python -m pip install -U pip
pip install -e ".[dev]"
pip install -e ./konfai-mcp
```

### Directly from the MCP package directory

If the KonfAI core package is already available in your environment:

```bash
cd konfai-mcp
pip install -e .
```

## Running the Server

Launch the server with the installed command:

```bash
konfai-mcp
```

Or run the module:

```bash
cd konfai-mcp
python -m konfai_mcp.server
```

## Workspace Model

The server keeps each experiment in its own workspace, under one root. The default
root is:

```text
~/KonfAI_Workspaces
```

To change it:

```bash
export KONFAI_MCP_WORKSPACES_ROOT=/path/to/workspaces
```

A workspace holds the experiment's configs, its outputs and its job metadata. For
each job the server also keeps:

- its log
- its manifest
- a snapshot of the config, taken at launch
- the state it needs to recover the job after a server restart

Environment variables:

- `KONFAI_MCP_WORKSPACES_ROOT`: root directory for experiment workspaces
- `KONFAI_MCP_LOG_TAIL_LINES`: default log tail size exposed by the server

## How the MCP Server Works

A tool call never trains inside the server process. The server prepares the
experiment workspace, checks its state, and launches the workflow in a subprocess
(`konfai_mcp.runner`). The job registry then tracks the job's status, log, manifest
and snapshots.

## Main MCP Resources

The server exposes these resources:

- `server://info` / `server://capabilities`
- `guide://tool-index`: the full index of tools and prompts, generated from the registry
- `guide://config-design`, `docs://{index,compute,patching,modeling,configuration,dataset-mapping,prediction,examples}`
- `templates://list`, `template://{name}/summary`
- `sessions://list`, `session://current/{summary,config/{workflow},log,metrics}`
- `job://{job_id}/{status,log,manifest}`
- `apps://catalog`

A client reads them to recover state, inspect artifacts, or decide its next step.

## Skills

The tools say what each call does. The skills say in which order to call them for a goal, and
which rules keep the result correct. The server serves five, one per goal:

| Skill | Goal |
|---|---|
| `konfai-apps` | Get a result from a published model, score it, fine-tune it, package a session as an app |
| `konfai-registration` | Register a pair of images with the IMPACT-Reg presets, measure and tune the result |
| `konfai-dataset` | Read a dataset, fix its groups, split it into folds, prepare it with TRANSFORM |
| `konfai-experiments` | Train, predict and evaluate a model from YAML configs, compare runs |
| `konfai-scout` | Inspect one result visually with KonfAI Scout and read its report |

A client that supports the MCP Skills extension finds them with `skills/list`. Any other
client reads `skill://<name>/SKILL.md` as a resource, or through `read_file`. They live in
`konfai_mcp/skills/` and ship in the wheel, so an installed server needs no clone of the
repository.

## MCP Tools

Fifty tools, one per object: a variant of an operation is an argument of its tool
(`session(action=...)`, `check_config(level=...)`, `get_job_status(wait=True)`,
`read_file` for a session, dataset or template file), never a sibling tool.

Claude Code keeps six entry tools loaded (`describe_konfai_capabilities`, `list_apps`,
`run_app`, `initialize_session`, `write_workflow_config`, `summarize_session`) and
defers the rest until it searches for them. Every call appends one line (tool, session,
ok, ms; no argument) to `tool_calls.jsonl` in the workspaces root.

Each tool's contract (inputs, outputs, `next_actions`) is generated from the registry,
in two places:

- live: the `guide://tool-index` resource, with `describe_konfai_capabilities`
  as the place to start
- on disk: `konfai_mcp/skills/konfai-experiments/references/tool-reference.md`,
  regenerated by `konfai-mcp/scripts/generate_tool_reference.py`

The tools, by stage:

- **Discovery**: `list_components`, `inspect_object_signature`,
  `describe_konfai_capabilities`, `describe_config_schema`,
  `describe_extension_points`, `check_component`
- **Dataset onboarding**: `inspect_dataset(browse=True)`, `inspect_dataset`, `read_file`,
  `preview_volume`, `prepare_dataset_aliases`
- **Config authoring**: `design_config_strategy`, `initialize_session`,
  `write_workflow_config`, `write_session_file` / `read_file`
- **Validation & iteration**: `check_config`,
  `check_config(level='instantiate')`, `summarize_session`, `leaderboard`,
  `get_run_metrics`, `compare_runs`, `diff_run_configs`, `describe_model_outputs`,
  `check_component`
- **Execution & monitoring**: `run_train` / `run_resume` / `run_prediction` /
  `run_evaluation`, `run_batch`, `generate_folds`, `get_job_status` / `cancel_job`, `get_job_status(wait=True)`, `read_live_metrics`,
  `read_job_log`
- **Apps**: see [Use a published app](#use-a-published-app-instead-of-training)
- **Visual inspection (KonfAI Scout)**: `run_scout_inspection` (a tracked job: a vision
  model looks at the result, measures regions with KonfAI Eval, and reports localised
  defects with evidence), `read_scout_report`.
  Needs `pip install konfai-scout`; images reach a cloud model only with
  `allow_cloud_images=True`.
- **FidOpt (the benchmark)**: `fidopt_catalog`, `fidopt_table` read it through FidOpt's own code
  (`KONFAI_MCP_FIDOPT` names the `fidopt` executable of a checkout); `fidopt_run` launches
  the operations `KONFAI_MCP_FIDOPT_ALLOWED` lists (default `check`) as tracked jobs,
  with `scout=` to inspect the scored outputs.
- **Session lifecycle**: `session(action='create')` / `session(action='switch')` / `session(action='delete')`,
  `session(action='import')`, `export_run_record`

Hardware for device selection is a **resource, not a tool**: `server://capabilities`
reports per-GPU total / used / **free** VRAM and a recommended device. Every
train / predict / evaluate / fine-tune launch payload also carries a `vram_preflight`
block for the GPUs it will use, so a client sizes `batch_size` / `patch_size` to
the free VRAM without an extra call.

## Use a published app instead of training

Training from scratch is one of three ways to answer a request. Many tasks are
already solved by a **published KonfAI app**: a bundle of config, code and weights
on a local path, a HuggingFace repo, or a remote server. A client can use an app,
adapt it or package a new one, and so pick the cheapest path that fits the request
and the available data.

The `solve_task` prompt presents the three paths:

1. **Use an app as-is**, no training. Discover with `list_apps`, read each
   candidate's manifest with `describe_app` (judge fit from the app's own
   description and its declared inputs/outputs), then run it **as published**
   with `run_app`, whose `action` picks what runs:
   - `infer`: inference on the user's data
   - `evaluate`: score predictions with the app's own metrics
   - `uncertainty`: uncertainty maps
   - `pipeline`: infer → evaluate → uncertainty in one job
   - `describe_app(parameters=True)` / `set_parameters`: read tunable parameters (with
     their constraints) and override them per run
   - `fetch_app`: only when the app must be **modified** first. It copies the
     app (config + code + checkpoints) into the session so it runs as a normal
     experiment through `run_prediction` / `run_resume` / `run_evaluation`
2. **Fine-tune an app**: start training from a published model. `fine_tune_app`
   adapts it to the user's dataset in one call and writes a resolvable app bundle.
   For full control (custom losses, config changes), use `fetch_app` +
   `run_resume(weights_only=True)`.
3. **Train from scratch**: author a config (see [Typical workflow](#typical-workflow)) and, when done,
   `package_app_from_session` turns the trained model into a bundle too.

Both training paths **end at the same reusable artifact, a bundle**. `describe_app`
and `run_app` consume it, and `fetch_app(path=...)` snapshots it, tuned parameters
included, as the reproducibility record a challenge submission wants.

**App catalogue.** `list_apps` reads a layered catalogue of app sources: a
shipped default, an editable per-workspace file, and the `KONFAI_MCP_APP_CATALOG`
env file (same `{"apps": [...]}` shape as the `konfai-apps` server's `--apps`),
plus an ad-hoc `repos=[...]` override. `app_sources(action='add')` / `app_sources(action='remove')`
let a user pin their own HuggingFace repo or local app. A bare HuggingFace
`repo_id` or a `host:port` remote server entry is expanded into its apps.

An app of a catalogue source runs without a question, although it loads the app's Python code and can
install its requirements. You accept that when you add the source: `app_sources(action='add')` takes
`allow_untrusted_code=True`, and so does one call on an app outside the catalogue, or on a source's app at a
pull request's revision (`@refs/pr/N`) or at a bare commit id, which anyone can publish. Add only a source you
trust.
Metadata lookup with `list_apps` or `describe_app` does not load app code. Remote app servers may be listed in
the catalogue, but MCP execution tools refuse them. Use `konfai-apps` directly to run a remote app.

## Typical workflow

For a task that starts from a dataset, the loop is:

0. `list_apps` / `describe_app`: check whether a published app already solves it
1. `inspect_dataset`
2. `design_config_strategy`
3. `initialize_session`
4. `write_workflow_config` (and `write_session_file` for custom components)
5. `check_config`
6. `check_config(level='instantiate')`
7. `run_train`
8. `get_job_status(wait=True)` (or `read_live_metrics`; `run_resume` after an interruption)
9. `run_prediction`
10. `get_job_status(wait=True)`
11. `run_evaluation`
12. `summarize_session`
13. `leaderboard` / `get_run_metrics`

To improve a result, the client rewrites one or more configs, validates them again,
launches a new run, and compares the metrics across runs.

Many tool payloads include `next_actions`, so the model chains calls without
guessing the next valid step.

## Validation Strategy

`check_config(level='instantiate')` checks whether a workflow can be built, and
optionally set up, from the current experiment state and the available artifacts.
Run it before an expensive job. It catches errors such as:

- broken YAML roots
- missing model checkpoints for prediction
- invalid dataset mappings
- evaluator or predictor setups that cannot run with current artifacts

It goes through KonfAI's own build path, the one a real run takes.

## Codex / MCP Client Integration

An MCP client such as Codex launches the server through the installed `konfai-mcp`
command. An example `config.toml` entry:

```toml
[mcp_servers.konfai]
command = "/path/to/venv/bin/konfai-mcp"
cwd = "/path/to/KonfAI/konfai-mcp"
startup_timeout_sec = 20
tool_timeout_sec = 3600

[mcp_servers.konfai.env]
KONFAI_MCP_WORKSPACES_ROOT = "/path/to/KonfAI/mcp-workspace"
KONFAI_MCP_LOG_TAIL_LINES = "400"
```

Other MCP hosts have their own configuration format. Point them at the same
command.

What Codex does with these tools, measured with codex-cli 0.167:

- The tools hinted read-only run without approval: `describe_*` (except `describe_app` and
  `describe_model_outputs`), `inspect_dataset`, `read_*`, `get_*`, `list_*`, `leaderboard`, `compare_runs`,
  `diff_run_configs`, `design_config_strategy`, `preview_volume`, `fidopt_catalog`, `fidopt_table`.
- Every other tool asks for an approval. That includes the ones that can run code: `check_component`,
  `check_config`, `describe_model_outputs` and `describe_app` (session or app code), `inspect_object_signature`
  and `summarize_session` (an installed module a classpath names).
- An interactive session grants the approval. `codex exec` (non-interactive) refuses it, whatever
  `approval_policy` or `default_tools_approval_mode` says. So drive a session, a config or a job from Codex
  interactively, or from Claude Code.
- Two Codex defaults to raise: `tool_timeout_sec` (60 s; a `get_job_status(wait=True)` or a
  `run_*(wait=True)` outlives it) and `tool_input_schema_max_bytes` (5,000; every schema here fits, the
  largest is `run_app`).

## Testing

Run the full MCP test suite:

```bash
pytest konfai-mcp/tests
```

Useful subsets:

```bash
pytest konfai-mcp/tests/test_mcp_server.py
pytest konfai-mcp/tests/test_mcp_server_pipeline.py
pytest konfai-mcp/tests/test_mcp_server_segmentation_pipeline.py
pytest konfai-mcp/tests/test_mcp_server_reliability.py
```

The `test_mcp_server_segmentation_pipeline.py` end-to-end test drives a full
train -> prediction -> evaluation loop against the `examples/Segmentation`
template, so it requires the KonfAI imaging extras (`pip install -e ".[imaging]"`).

CI runs the suite in its own GitHub workflow, `.github/workflows/konfai_mcp_ci.yml`.

## Current Scope and Limitations

The server covers:

- KonfAI-style dataset onboarding
- config-template adaptation
- explicit train / prediction / evaluation loops
- run summaries, job monitoring, and experiment comparison

It has limits:

- it does not infer an arbitrary research architecture from a paper
- it assumes KonfAI-compatible datasets and configs
- some advanced workflows need custom Python files or a template adapted by hand

## Relationship to the Main Repository

The main KonfAI repository contains:

- the core ML framework in `konfai/`
- example templates in `examples/`
- the standalone MCP package in `konfai-mcp/` (code in `konfai-mcp/konfai_mcp/`,
  tests in `konfai-mcp/tests/`)

`konfai-mcp` depends on `konfai`, and `konfai` never depends on it.
