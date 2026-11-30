# KonfAI Apps

`konfai-apps` is the standalone package for **packaged KonfAI workflows**.

It is the layer you use when a low-level KonfAI workflow is already stable and
you want a cleaner interface for:

- local inference and evaluation
- reusable app packaging
- remote execution through a FastAPI server
- integration in external tools such as 3D Slicer or lightweight clients

In the KonfAI repository, the split is intentional:

- `konfai` = the low-level workflow engine
- `konfai-apps` = the packaged app runtime
- [`apps/`](../apps) = a collection of concrete published apps

## What This Package Provides

`konfai-apps` ships three interfaces:

- `konfai-apps` for local or remote app execution
- `konfai-apps-server` for hosting apps behind an HTTP API
- the Python API under `konfai_apps`

This package depends on the core `konfai` framework, but it is versioned and
tested as a separate runtime surface.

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

The `app` argument accepted by `konfai-apps` supports three main forms:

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

> ⚠️ **Trust model.** Resolving an app **copies and imports its `.py` files**, so it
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

[KonfAI Scout](../konfai-scout) (`pip install "konfai-scout[scout]"`) looks at a result as a reader does at a viewer and
writes a report of what is wrong, and where. `-i` takes what the app read, then what it wrote; `--gt` the reference,
when there is one. `--provider` is who reads: `scout`, Scout's own model on this machine (the default), a model of
yours (`codex`, `claude-code`, `anthropic`, `openai`), or `mock`, a heuristic.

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

The CLI is organized around the packaged workflows available inside an app:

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

Minimal example, `apps.json` listing the apps the server exposes:

```bash
echo '{"apps": ["VBoussot/ImpactSynth:CBCT"]}' > apps.json
export KONFAI_API_TOKEN="secret"
konfai-apps-server \
  --host 0.0.0.0 \
  --port 8000 \
  --apps apps.json
```

Once the server is running, the client switches to remote mode as soon as
`--host` is provided:

```bash
konfai-apps infer VBoussot/ImpactSynth:CBCT \
  -i input.mha \
  -o ./Output \
  --host 127.0.0.1 \
  --port 8000 \
  --token secret \
  --cpu 1
```

The remote flow is:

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

The exact app authoring model is documented in the main repository under
[`apps/`](../apps) and in the Sphinx docs.

## Repository Layout

Inside this monorepo:

- [`konfai-apps/konfai_apps`](./konfai_apps) contains the package runtime
- [`konfai-apps/tests`](./tests) contains package-specific tests
- [`apps/`](../apps) contains published packaged workflows built on top of this runtime

This is why the folder is named `konfai-apps` and not just `apps`:
the package is the **runtime**, while `apps/` is the **catalog of concrete apps**.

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

The tests are split into:

- `konfai-apps/tests/unit`
- `konfai-apps/tests/integration`

GitHub Actions also separates the package from the core repository workflow:

- `.github/workflows/konfai_ci.yml`
- `.github/workflows/konfai_apps_ci.yml`

## Related Documentation

Useful entry points in the main repository:

- [`../README.md`](../README.md)
- [`../apps/README.md`](../apps/README.md)
- [`../docs/source/usage/apps.md`](../docs/source/usage/apps.md)
- [`../docs/source/reference/app-server-api.md`](../docs/source/reference/app-server-api.md)
- [`../docs/source/reference/cli.md`](../docs/source/reference/cli.md)

## Current Scope

`konfai-apps` is intentionally focused on packaged workflow execution.

It is not meant to replace the low-level `konfai` workflow authoring interface

Its job is narrower and more operational:
turn a mature KonfAI workflow into a reproducible, distributable application
surface.
