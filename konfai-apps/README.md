# KonfAI Apps

`konfai-apps` runs **packaged KonfAI workflows**, called apps. Use it when a
KonfAI workflow is stable and you want to:

- run inference and evaluation locally
- package the workflow as a reusable app
- run it remotely through a FastAPI server
- call it from external tools such as 3D Slicer or lightweight clients

In the KonfAI repository:

- `konfai` = the low-level workflow engine
- `konfai-apps` = the packaged app runtime
- [`apps/`](https://github.com/fideus-labs/KonfAI/tree/main/apps) = a collection of concrete published apps

## What This Package Provides

`konfai-apps` ships three interfaces:

- `konfai-apps` for local or remote app execution
- `konfai-apps-server` for hosting apps behind an HTTP API
- the Python API under `konfai_apps`

## Installation

From PyPI:

```bash
python -m pip install konfai-apps
```

The HTTP job server is an extra; running apps, locally or against a server, does not need it:

```bash
python -m pip install "konfai-apps[server]"
```

From a local checkout of this monorepo:

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI
python -m pip install -e .
python -m pip install -e "./konfai-apps[server]"
```

Check the entrypoints:

```bash
konfai-apps --help
konfai-apps-server --help
```

## App Identifiers

The `app` argument of `konfai-apps` takes three forms:

- Hugging Face app: `repo_id:app_name`
- local app directory: `/path/to/my_app`
- remote app execution: same app identifier, plus `--host ...`

A private or gated Hugging Face repository needs a token: log in once with `hf auth login`
(`huggingface-cli login` before huggingface_hub 0.34), or set `HF_TOKEN`, with an account that has access to it.
With `--host`, the server resolves the app, so the token belongs on the server.

Examples:

```bash
konfai-apps infer VBoussot/ImpactSynth:CBCT ...
konfai-apps infer /data/apps/MyApp ...
konfai-apps infer VBoussot/ImpactSynth:CBCT --host 127.0.0.1 --port 8000 ...
```

## Quick Start

> **Trust model.** Resolving an app **copies and imports its `.py` files**, so it
> **runs arbitrary code**, and it **pip-installs its `requirements.txt` by default**
> (only missing or mismatched packages; core packages like `torch`/`konfai` are never
> touched; opt out with `KONFAI_APPS_INSTALL_REQUIREMENTS=0`). **Only resolve apps
> from sources you trust.**

### Local inference

```bash
konfai-apps infer VBoussot/ImpactSynth:CBCT \
  -i input.mha \
  -o ./Output \
  --gpu 0
```

### Evaluation

```bash
konfai-apps eval VBoussot/ImpactSynth:CBCT \
  -i input.mha \
  --gt gt.mha \
  --mask mask.mha \
  -o ./Evaluation \
  --gpu 0
```

### Inspection

[KonfAI Scout](https://github.com/fideus-labs/KonfAI/tree/main/konfai-scout) (`pip install "konfai-scout[scout]"`) looks at a result as a reader does at a viewer and
writes a report of what is wrong, and where. `-i` takes what the app read, then what it wrote. `--gt` takes the
reference, when there is one. `--provider` chooses who reads: `scout` (the default, Scout's own model on this
machine), a model of yours (`codex`, `claude-code`, `anthropic`, `openai`), or `mock` (a heuristic).

```bash
konfai-apps inspect VBoussot/ImpactSynth:CBCT \
  -i input.mha \
  -i prediction.mha \
  -o ./Inspection \
  --gpu 0
```

### Full pipeline

```bash
konfai-apps pipeline VBoussot/ImpactSynth:CBCT \
  -i input.mha \
  --gt gt.mha \
  --mask mask.mha \
  -o ./Output \
  -uncertainty \
  --gpu 0
```

### Fine-tuning

```bash
konfai-apps fine-tune my_app MyCustomApp \
  -d ./Dataset \
  -o ./FineTune \
  --epochs 10 \
  --gpu 0
```

## Main Commands

The CLI has one command per workflow packaged in an app:

- `infer`
- `eval`
- `uncertainty`
- `pipeline`
- `fine-tune`

Common execution options:

- `--gpu 0` or `--gpu 0 1`
- `--cpu N`
- `--download`
- `--force_update`
- `--quiet`

Workflow-specific config overrides:

- `--prediction-file`
- `--evaluation-file`
- `--uncertainty-file`

## Python API

The same runtime is available from Python:

```python
from pathlib import Path

from konfai_apps import KonfAIApp

app = KonfAIApp("VBoussot/ImpactSynth:CBCT", download=False, force_update=False)
app.infer(
    inputs=[[Path("input.mha")]],
    output=Path("./Output"),
    gpu=[0],
    cpu=None,
    quiet=False,
    tmp_dir=None,
    ensemble=0,
    ensemble_models=[],
    tta=0,
    mc=0,
    uncertainty=False,
    prediction_file="Prediction.yml",
)
```

For remote execution:

```python
from konfai import RemoteServer
from konfai_apps import KonfAIAppClient

client = KonfAIAppClient(
    "VBoussot/ImpactSynth:CBCT",
    RemoteServer("127.0.0.1", 8000, "secret"),
)
```

## Remote Server

`konfai-apps-server` exposes packaged apps through a FastAPI service (the `server` extra).

A minimal example, where `apps.json` lists the apps the server exposes:

```bash
echo '{"apps": ["VBoussot/ImpactSynth:CBCT"]}' > apps.json
export KONFAI_API_TOKEN="secret"
konfai-apps-server \
  --host 0.0.0.0 \
  --port 8000 \
  --apps apps.json
```

Once the server is running, pass `--host` and the client runs the app on it:

```bash
konfai-apps infer VBoussot/ImpactSynth:CBCT \
  -i input.mha \
  -o ./Output \
  --host 127.0.0.1 \
  --port 8000 \
  --token secret \
  --cpu 1
```

A remote run goes through five steps:

1. upload inputs and parameters
2. schedule the job on the server
3. stream logs back to the client
4. download the packaged result archive
5. extract the final outputs locally

## What a KonfAI App Contains

A typical app directory contains:

```text
my_app/
├── app.json
├── Prediction.yml
├── Evaluation.yml            # optional
├── Uncertainty.yml           # optional
├── CV_0.safetensors          # one or more weight files
└── custom Python modules     # optional
```

`app.json` stores metadata such as:

- display name
- description
- short description
- TTA capability
- MC-dropout capability
- optional UI-oriented metadata

To write an app of your own, see [`apps/`](https://github.com/fideus-labs/KonfAI/tree/main/apps) in the main repository
and the documentation linked below.

## Repository Layout

Inside this monorepo:

- [`konfai-apps/konfai_apps`](https://github.com/fideus-labs/KonfAI/tree/main/konfai-apps/konfai_apps) contains the package runtime
- [`konfai-apps/tests`](https://github.com/fideus-labs/KonfAI/tree/main/konfai-apps/tests) contains package-specific tests
- [`apps/`](https://github.com/fideus-labs/KonfAI/tree/main/apps) contains published packaged workflows built on top of this runtime

## Development

Install both packages in editable mode:

```bash
python -m pip install -e .
python -m pip install -e "./konfai-apps[server]"
```

Run the package test suite:

```bash
pytest konfai-apps/tests
```

The unit tests are in `konfai-apps/tests/unit` and the integration tests in
`konfai-apps/tests/integration`. CI runs the core in
`.github/workflows/konfai_ci.yml` and this package in
`.github/workflows/konfai_apps_ci.yml`.

## Related Documentation

Useful entry points in the main repository:

- [`README.md`](https://github.com/fideus-labs/KonfAI/blob/main/README.md)
- [`apps/README.md`](https://github.com/fideus-labs/KonfAI/blob/main/apps/README.md)
- [`docs/source/usage/apps.md`](https://github.com/fideus-labs/KonfAI/blob/main/docs/source/usage/apps.md)
- [`docs/source/reference/app-server-api.md`](https://github.com/fideus-labs/KonfAI/blob/main/docs/source/reference/app-server-api.md)
- [`docs/source/reference/cli.md`](https://github.com/fideus-labs/KonfAI/blob/main/docs/source/reference/cli.md)

## Current Scope

`konfai-apps` runs and distributes workflows that are already mature. You still
author a workflow with `konfai` itself.
