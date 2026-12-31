# CLI reference

Every command KonfAI installs, with its options, exit codes and environment variables.

| Command | Package | Purpose |
| --- | --- | --- |
| `konfai` | `konfai` | run a YAML workflow: train, predict, evaluate, transform |
| `konfai-cluster` | `konfai` (needs the `cluster` extra to submit) | submit those workflows to SLURM |
| `konfai-apps` | `konfai-apps` | run a packaged app |
| `konfai-apps-server` | `konfai-apps` | serve apps over HTTP |
| `konfai-mcp` | `konfai-mcp` | expose KonfAI to an MCP client |
| `konfai-studio` | `konfai-studio` | the web UI over `konfai-mcp` |

## `konfai`

| Command | Purpose | Default config | Root key |
| --- | --- | --- | --- |
| `TRAIN` | train a model | `./Config.yml` | `Trainer:` |
| `RESUME` | continue training from a checkpoint | `./Config.yml` | `Trainer:` |
| `PREDICTION` | run inference with one or more checkpoints | `./Prediction.yml` | `Predictor:` |
| `EVALUATION` | compute metrics on saved outputs | `./Evaluation.yml` | `Evaluator:` |
| `TRANSFORM` | prepare a dataset | `./Transform.yml` | `Transformer:` |
| `list` | print the components a config can name | | |

A run writes the resolved defaults back into its config file. A run that fails while building its workflow
leaves the file as you wrote it ({doc}`../config_guide/index`).

### Options

| Option | Meaning |
| --- | --- |
| `-c`, `--config` | The YAML file. |
| `-y`, `--overwrite` | Overwrite existing outputs without asking. Under `TRANSFORM` and `PREDICTION`, recompute cases that are already written. Without it, `PREDICTION` skips them, and refuses a `Prediction.yml` or checkpoints other than the ones they were written with. |
| `--gpu` | GPU ids (`--gpu 0 1`), which need a torch built for the GPU (CUDA or ROCm). Without it, the run is on the CPU. |
| `--cpu` | Number of CPU processes when no `--gpu` is given. Under `TRANSFORM`, the number of processes sharing the cases. |
| `-q`, `--quiet` | Less console output. |
| `-tb`, `--tensorboard` | Start TensorBoard on `127.0.0.1` (needs the `tensorboard` extra). Not for `EVALUATION` or `TRANSFORM`. |
| `--init` | Write the config file with every default resolved, and exit without running. |
| `--check` | List every mistake of the config file and exit, without running or writing it (`pip install 'konfai[check]'`). |

Per command:

| Command | Options |
| --- | --- |
| `TRAIN` | `--checkpoints-dir` (`./Checkpoints/`), `--statistics-dir` (`./Statistics/`) |
| `RESUME` | `--model` (required): the checkpoint; `--lr` to change the learning rate; the `TRAIN` directories |
| `PREDICTION` | `--models` (required): one or more checkpoints, several make an ensemble; `--predictions-dir` (`./Predictions/`) |
| `EVALUATION` | `--evaluations-dir` (`./Evaluations/`) |
| `TRANSFORM` | `--plan` prints the plan and stops; `--transforms-dir` (`./Transforms/`) holds the run logs |

An option has one spelling, with dashes: `--checkpoints_dir` is refused with a message that names
`--checkpoints-dir`. `konfai --version` prints the version.

Each run prints the devices it uses (`[KonfAI] Running on cuda:0`) and, when it ends, where it wrote its
outputs. An unknown GPU id is a usage error.

### Generating a config

```bash
konfai TRAIN --init -c Config.yml
```

`--init` creates the file if needed, fills in every default, and exits. It reads no data, so it works in an
empty folder. What the defaults cannot decide (an output name, a `Write` destination) is printed as what is
left to complete.

### Checking a config

```bash
pip install 'konfai[check]'
konfai TRAIN --check -c Config.yml
```

```text
Trainer: unknown key 'epoch' (did you mean 'epochs'?)
Trainer.Dataset.groups_src.CT.groups_dest.CT.transforms: unknown 'Standardise' (did you mean 'Standardize'?)
[KonfAI] 2 error(s), 0 warning(s) in 'Config.yml'.
```

`--check` lists every mistake of the file at once: misspelled keys, wrong types, unknown transforms or losses,
missing arguments. It builds nothing, reads no data and leaves the file as written. It exits 1 when the run
would refuse the config, so it fits a CI job.

A key KonfAI does not read is a warning, with two exceptions that are errors: any such key under `TRANSFORM`,
and a misspelling of a key the file leaves out, because the default would replace your value. Files, channels,
a model's own arguments and a key written one level above its block are checked when the workflow runs.

### Listing components

```bash
konfai list transform
```

`konfai list {transform,augmentation,criterion,reduction,scheduler,model,block}` prints the exact names
a config can use, with one line of description each. `konfai list model` covers the Python models
(`segmentation.UNet.UNet`) and the YAML catalog (`default|UNet.yml`).

### How a run is launched

A run with one device runs in the current process. With several, KonfAI starts one process per device.
Training and evaluation connect them through `torch.distributed`; prediction and transform processes work
on their own cases independently. On Windows, `TRAIN`, `RESUME` and `EVALUATION` run on one process only.

No workflow lets several processes write to a single-file format (`h5`). Ctrl+C stops a run with exit code
130. A process killed by the system for lack of memory ends the run with a message saying so.

## `konfai-apps`

Runs a packaged app ({doc}`../usage/apps`).

| Command | Purpose |
| --- | --- |
| `list` | list the apps of a repository |
| `show` | say what an app runs, what it needs and what `--set` tunes |
| `infer` | run inference |
| `eval` | evaluate against a ground truth |
| `uncertainty` | estimate uncertainty |
| `inspect` | have KonfAI Scout look at a result and report what is wrong, and where |
| `pipeline` | inference, evaluation, and optionally uncertainty and inspection; `--gt` is required |
| `fine-tune` | fine-tune the app on a dataset |
| `check` | say what an app supports, each capability run on a case |
| `bundle` | build an app bundle, optionally with an ONNX model |
| `download` | download an app's files for offline use |
| `publish` | upload a local app folder to a Hugging Face repository |
| `preset save` | keep a list of `--set` values as a preset of your own |

Options shared by `infer`, `eval`, `uncertainty`, `inspect`, `pipeline` and `fine-tune`:

| Option | Meaning |
| --- | --- |
| `app` | The app: a Hugging Face `repo:app`, a local folder, or a server's app. |
| `--host`, `--port`, `--token` | Run on a `konfai-apps-server` instead of locally. |
| `--https` | Reach that server over HTTPS. |
| `--ca-cert` | The certificate to check a self-signed server against; implies `--https`. With `--https` alone, the certificate is `KONFAI_API_CA_CERT`. |
| `-i`, `--inputs` | Input files; repeat the flag for each input group. An OME-Zarr store named by a URI (`s3://bucket/scan.ome.zarr`, `https://host/scan.ome.zarr`) is read in place, chunk by chunk, with `konfai[s3]` and the credentials of {doc}`components/storage-backends`. |
| `-o`, `--output` | Output directory. |
| `--gpu` / `--cpu` | The device (one or the other). |
| `--tmp-dir` | Where intermediate files go. |
| `-q`, `--quiet` | Less output. |
| `--download` | Download the whole app first. |
| `--force-update` | Download the app again. |

Per command:

| Command | Options |
| --- | --- |
| `infer` | `--ensemble` or `--ensemble-models`, `--tta`, `-uncertainty`, `--prediction-file`, `--dense-transforms`, `--session` |
| `eval` | `--gt` (left out for a measure of the prediction alone), `--mask`, `--evaluation-file` |
| `uncertainty` | `--uncertainty-file` |
| `inspect` | `--gt` (the reference, when there is one), `--mask`, `--provider` (who reads; `scout` by default), `--model`, `--base-url`, `--depth`, `--labels` (the labels' names, when not the app's), `--allow-cloud-images` |
| `pipeline` | those of `infer`, `eval` and `uncertainty`; `--inspect PROVIDER` to also have each result inspected, `--allow-cloud-images` |
| `fine-tune` | `name`, `-d/--dataset`, `--models` (which checkpoints), `--epochs`, `--it-validation`, `--lr`, `--batch-size`, `--config` |

`bundle NAME` takes `--out`, `--app-json`, `--config` and `--checkpoint` (none for an app without weights). `download APP [FILES…]` takes
`--no-force-update`. `publish FOLDER REPO` takes `--private`. Run `--help` on any of them for details.

### A session: the app kept loaded

`konfai-apps infer APP --session -o OUT` keeps the app loaded and takes the events it reads on its standard input,
one JSON a line. It answers with events too, each a line of its standard output after `konfai-session:`, and
appends every event it takes, and every prediction it makes, to its journal, `OUT/konfai-session.jsonl`: what the
client asked and what it got, in order. The schema is `konfai_apps/session.schema.json`.

```json
{"id": "<UUIDv7>", "type": "Image", "kind": "add", "path": "/images/a", "data": {"uri": "image.mha"}}
{"id": "<UUIDv7>", "type": "Object", "kind": "add", "path": "/images/a/objects/o",
 "data": {"inputs": [{"image": "a"}, {"points": [[12.5, -40.2, 88.0]], "kinds": ["positive"]}]}}
```

- `Session` (written by the session when it starts; sent by the client, a reset), `Image` (add, remove) and
  `Object` (add, update, remove: every input of the object, in the app's order). An `Object` add or update is
  answered with a `Prediction` whose `cause` is its id: each output's path, under `OUT/<prediction id>/` where and
  as `infer` writes it, and its hash.
- Points are physical, in millimetres, in LPS, in ITK's (x, y, z) order, as a `.fcsv` is read; each `positive`,
  `negative` or `box` (two opposite corners). A `.fcsv` of such points is taken as its points; another file the
  client gives (a mask edited by hand, landmarks) is kept under `OUT/inputs/` by the hash of its data.
- What KonfAI wrote of each run (`Prediction.yml`, `Weights.json`, `Plan.json`) is kept under `OUT/records/`.
- An event refused changes nothing; an event sent again gets its first answer. A run that fails ends the session:
  every event but a `Session` is refused until one comes.

It takes `infer`'s `--set`, `--tta`, `--ensemble`, `--prediction-file`, the patch overrides and one `--gpu` (none:
the CPU). The model is loaded once and an image read once: each prediction costs a prediction. This is what 3D
Slicer's interactive mode runs. With `--host`, the session is the server's ([sessions](app-server-api.md)), which
runs the app as it is: these options are refused there. An app
another needs is kept loaded in a process of its own, its output computed once an image.

`konfai-apps replay OUT/konfai-session.jsonl [--app APP] [--set ...] [-o REPLAY]` sends the journal's events again
to a new session and compares each prediction with the one of the same `cause`: identical (the same hash), else a
Dice for a mask or the largest difference for an image. `replay.json` says so, and whether identical results were
to be expected: the same app revision, KonfAI and device, and a seeded run (`Predictor.manual_seed`). With `--app`
or `--set`, it replays the same interactions with another app or setting, a benchmark of the two.

A batch `infer` writes the same journal beside its outputs: the app as it ran, then each case as the `Image` of each
input file, the `Object` of its inputs and the `Prediction` of its outputs (of its refusal, for a case the run set
aside). `replay` takes it too, each case on its own: one that fails there ends no other.

### Checking what an app supports

`konfai-apps check APP` runs each capability of the app as a user runs it and prints one line each: `ok`, `FAILED`, or `n/a` with why the app has none of it or why it was not run. It exits 1 when a line
failed.

| Line | What is checked |
| --- | --- |
| `app.json`, each config, `weights`, `settings` | read from the app alone: the manifest, every config by `konfai <WORKFLOW> --check`, its defaults all written so that a run changes nothing in it (`--init` writes them), the weights as safetensors, `konfai-apps show` |
| `infer` | one inference on the case: every output finite, a label map's labels named by the terminology, on the input's grid |
| `streaming` | how far the case streamed, as the run's log says: `streamed`, `buffered` or held whole, with the stage that holds it; the streamed run writes the values of the run held whole |
| `eval`, `fine-tune` | `Evaluation.yml` gives a finite score; one epoch of fine-tuning, then the new app's inference |
| `uncertainty`, `ensemble`, `test-time copies` | the stack of an app's models or copies mapped by `Uncertainty.yml`; one model alone; the copies `app.json` allows |

It needs no data: the case is a small grey volume made for the check, and the app's own output stands for the
reference. That says what runs, not how good the app is. `-i CASE` and `--gt REFERENCE` give a real case, which an app
that takes colour or several channels needs. `-o DIR` keeps the report (`check.json`), each command's log and its
outputs; `--no-fine-tune` skips the training; `--timeout` bounds each command.

### Holding an app to the authors' code

`konfai-apps compare OUTPUT EXPECTED` says whether an app that ports a method writes what the method's own code
writes: OUTPUT is the app's volume, EXPECTED the one the authors' code wrote on the same case, at the same version and
settings. It prints `OK` or `FAILED` with the distance, and exits 1 on `FAILED`.

| The volumes hold | Measure | Limit |
| --- | --- | --- |
| `labels` | share of voxels apart; Dice of each structure over 1000 voxels | 0.1 %; 0.98 |
| `instances` | the same, each instance first matched with the one it overlaps most | the same |
| `image` | L2 distance relative to EXPECTED | 0.001 |
| `field` | 99th percentile of the distance between the two vectors | 0.1 mm |

It tells them apart by how they are stored: integers are labels, floats with one component an axis a field, any other
floats an image. `--as` says it instead, for an instance map, a label map stored as floats or an image stored as
integers. `--again EXPECTED_2`, the authors' output from a second run, is for a method that does not repeat itself: the
limit becomes twice the distance between its two runs when that is larger. Two volumes on different grids fail, and so do two empty maps, which prove nothing.

### Tuning an app without editing it

`infer` and `pipeline` take the options below. `fine-tune` takes `--set`, `--batch-size` and `--seed`.

A preset is a named list of `--set`. End the app reference with `#PRESET` to run one (`konfai-apps show APP`
lists them); the run's own `--set` apply after it.

`konfai-apps preset save APP#PRESET NAME --set ...` saves the `--set` of PRESET, then the ones you give, as a
new preset NAME of the app. It goes in your presets file for an app of the Hugging Face cache, and in `app.json`
for a local app folder. Without `#PRESET`, it starts from the app's base config.

`konfai-apps infer APP#a APP#b ... -i ...` runs an ensemble of app references. Each reference is one run, with
its own `--ensemble`, `--ensemble-models` and `--tta` members. Every member is then reduced into
`<output>/<output>/<case>/` by the operator the apps declare for their checkpoints (`Mean` by default, `Median`,
`Vote`). The references may be presets of one app, or apps of matching outputs on the same grid.

With `-uncertainty`, the stack of every member is kept beside the result as `InferenceStack.<ext>`, and
the journal's Session event names the members in order. The stack takes the output's format when that format keeps the
member count (MetaImage, NRRD, OME-Zarr), and MetaImage otherwise.

Every member of an ensemble writes a registration's transform as its field, never in a native form (an affine,
a B-spline), because the members are averaged. `--dense-transforms` asks the same of a run whose result another
run averages or composes; a remote server's job receives it too.

`konfai-apps uncertainty APP -i STACK [--gt ...]` evaluates such a stack against the app's `Uncertainty*.yml`.
The references (an ensemble's landmarks, a segmentation it propagates) are staged as `eval` stages them.

| Option | Meaning |
| --- | --- |
| `--set NAME=VALUE` | Change a config value (repeatable). A name changes a model parameter (`--set iterations=300`), a nested one dotted from the model (`--set models.0.layers_mask=01`); a name from the config root is a full path (`--set Predictor.Dataset.batch_size=2`). The value is read as YAML. |
| `--patch-size` | The inference patch size (one value for a cube). |
| `--max-voxels N` | The pixels a pass holds before KonfAI resamples or tiles the image (`Patch.max_voxels`). Without it, KonfAI sizes it from the device. |
| `--no-downsample` | Never run an image on a coarser grid to make it fit: the run stops where the memory runs out. An app that cuts its images into patches is not concerned. |
| `--batch-size` | The batch size. Without it, the app decides (`batch_size: 0` measures it on the GPU). |
| `--output-format [OUTPUT=]FORMAT` | Write every output in FORMAT (`mha`, `nii.gz`, `omezarr`, ...), or one output with `OUTPUT=FORMAT` (repeatable). It writes the outputs' `dataset_filename` for you. |
| `--seed N` | The run's random seed (`manual_seed`). |

These options also work on a remote server; a server that does not support one refuses the job.

## `konfai-apps-server`

Serves apps over HTTP, or HTTPS with a certificate, for `konfai-apps --host …` ({doc}`app-server-api`).

| Option | Meaning |
| --- | --- |
| `--host`, `--port` | Bind address and port. |
| `--auth` | `off` or `bearer`. |
| `--token-env` | The environment variable holding the token. |
| `--token` | A token on the command line, for development. |
| `--apps` | A JSON file listing the apps. |
| `--download` | Download the apps and install their requirements at startup. |
| `--check` | Check the apps and exit without serving. |
| `--ssl-certfile`, `--ssl-keyfile` | Serve HTTPS with this certificate and its key. |

## `konfai-cluster`

Submits a `konfai` workflow to SLURM. Its options go **before** the workflow command:

```bash
konfai-cluster --name my_job --num-nodes 2 TRAIN -y --gpu 0 1 --config Config.yml
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--name` | required | Job name. |
| `--num-nodes` | `1` | Nodes. |
| `--memory` | `16` | Memory per node, in GB. |
| `--cpus-per-task` | `1` | CPU cores of each process, which its data loading shares. |
| `--time-limit` | `1440` | Time limit, in minutes. |

`--gpu` is required: the job runs one process per listed GPU on each node. `--plan` is refused (a plan
submits nothing).

## `konfai-mcp`

Runs the MCP server ({doc}`../usage/mcp`). Every option but `--i-know-this-is-insecure` also has an
environment variable ([below](#konfai-mcp-variables)).

| Option | Meaning |
| --- | --- |
| `--transport` | `stdio` (default), `sse` or `streamable-http`. |
| `--session` | Default session name. |
| `--workspace-root` | Where sessions and datasets live. |
| `--log-tail-lines` | Default number of log lines returned. |
| `--host`, `--port`, `--path` | Bind address, port and path, for SSE and HTTP. |
| `--log-level` | Server log level. |
| `--bearer-token` | Token required over SSE and HTTP. |
| `--stateless-http` | Streamable HTTP without sessions, for replicas behind a load balancer. |
| `--json-response` | Answer in plain JSON instead of an event stream, for buffering proxies. |
| `--i-know-this-is-insecure` | Allow a network address without a token. |

Over SSE or HTTP, the server refuses a network address without a bearer token, because anyone on the network
could run jobs and read files. On loopback without a token, it only answers `127.0.0.1`, `localhost` and `::1`.

## `konfai-studio`

Runs the Studio web UI ({doc}`../usage/studio`).

| Option | Meaning |
| --- | --- |
| `--host`, `--port` | Bind address (`127.0.0.1`) and port (`8730`). |
| `--proxy-headers` | Trust `X-Forwarded-*`, behind nginx or Caddy. |
| `--forwarded-allow-ips` | Proxies allowed to set them (`127.0.0.1`). |
| `--ssl-certfile`, `--ssl-keyfile` | Serve HTTPS. |
| `--i-know-this-is-insecure` | Allow a network address without `KONFAI_STUDIO_TOKEN`. |

```{warning}
Studio runs code on the host. A network address without `KONFAI_STUDIO_TOKEN` is refused. Set a token and
serve over TLS (`konfai-studio/docs/REMOTE.md`).
```

## Exit codes

`konfai`, `konfai-cluster`, `konfai-apps` and the app CLIs share one convention:

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | The command ran and failed (a refusal or an error). |
| `2` | Usage error: a missing or invalid argument. |
| `130` | Interrupted by Ctrl+C. |

A process stopped by a signal ends with it (a shell shows 128 plus the signal number). `impact-reg-konfai`
does not use `130` yet. The servers exit with `0` on Ctrl+C; `konfai-mcp` on `stdio` exits with `130`, or on
its own when its client closes.

ONNX export has no subcommand: it is a Python function ({doc}`../usage/python-api`).

## Environment variables

### Variables you may set

| Variable | Effect |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Which GPUs are visible. KonfAI sets it from `--gpu`; GPUs named by UUID are refused. |
| `KONFAI_API_CA_CERT` | The certificate `konfai-apps --https` checks a self-signed server against. |
| `KONFAI_API_TOKEN` | Bearer token of `konfai-apps` in remote mode and of `konfai-apps-server`. |
| `KONFAI_APPS_INSTALL_REQUIREMENTS` | `0` stops `konfai-apps` from installing an app's `requirements.txt` ({doc}`../usage/apps`). |
| `KONFAI_APPS_MAX_DATASET_BYTES` | Largest fine-tune dataset `konfai-apps-server` accepts (default 64 GiB; above, HTTP 413). |
| `KONFAI_APPS_MAX_SESSIONS` | Interactive sessions `konfai-apps-server` holds at once (default 4; above, HTTP 429). |
| `KONFAI_APPS_RESULT_RETENTION` | Seconds `konfai-apps-server` keeps a finished job's results (default 600). |
| `KONFAI_APPS_SESSION_IDLE_SECONDS` | Seconds without a request after which `konfai-apps-server` closes an interactive session (default 900). |
| `KONFAI_DECOMPRESSED_DIRECTORY` | Where compressed images are decompressed for region reads (default `~/.cache/konfai/decompressed`). |
| `KONFAI_TENSORBOARD_HOST` | The address TensorBoard binds (default `127.0.0.1`). TensorBoard has no authentication: from another machine, forward the port with `ssh -N -L <port>:127.0.0.1:<port> user@server`. |
| `KONFAI_DEBUG` | `1` shows the full traceback of a KonfAI refusal, and of an app that runs out of GPU memory. |
| `KONFAI_STREAMED_WRITES` | `0` turns off streamed prediction writes, to compare against. |
| `KONFAI_STREAM_WORTH_THRESHOLD` | The output size above which prediction streams, as a share of the budget (`0` always streams). |
| `KONFAI_ASYNC_WRITES` | Turns the background writer on or off. |
| `KONFAI_INLINE_SINGLE_RANK` | `0` runs a single process through the multi-process path, for a host that keeps its own CUDA context. |

Hugging Face's own variables (`HF_TOKEN`, `HF_HUB_OFFLINE`, …) apply to app downloads.

### Variables KonfAI sets

The CLI sets these for the run; you do not set them yourself.

| Variable | Purpose |
| --- | --- |
| `KONFAI_config_file`, `KONFAI_ROOT`, `KONFAI_STATE` | The config file, its root key and the command. |
| `KONFAI_CHECKPOINTS_DIRECTORY`, `KONFAI_STATISTICS_DIRECTORY`, `KONFAI_PREDICTIONS_DIRECTORY`, `KONFAI_EVALUATIONS_DIRECTORY`, `KONFAI_TRANSFORMS_DIRECTORY` | The output directories. |
| `KONFAI_OVERWRITE`, `KONFAI_VERBOSE` | `-y` and the inverse of `-q`. |
| `KONFAI_TENSORBOARD_PORT` | The TensorBoard port. |
| `KONFAI_CLUSTER` | Set under `konfai-cluster`. |
| `KONFAI_CONFIG_MODE`, `KONFAI_CONFIG_PATH` | The config binder's state. |
| `KONFAI_APPS_CONFIG` | The config an app runs. |
| `KONFAI_MASTER_PORT` | The port processes meet on. |
| `KONFAI_LOCAL_RANKS` | How many processes share the machine's memory budget. |
| `KONFAI_DECOMPRESSED_RUN` | This run's folder of decompressed images, removed at the end. |
| `KONFAI_DENSE_TRANSFORMS` | Set by a run that averages or composes the predictions it starts (an ensemble of apps, a tiled registration): each writes its displacement field, never an affine or a transform file. |
| `KONFAI_HOST_REPLACED_DATA_LIMIT` | The memory limit a run replaced with its own, for the processes it starts under it. |

### konfai-mcp variables

| Variable | Option | Effect |
| --- | --- | --- |
| `KONFAI_MCP_WORKSPACES_ROOT` | `--workspace-root` | Where sessions and datasets live. |
| `KONFAI_MCP_SESSION` | `--session` | Default session name. |
| `KONFAI_MCP_TRANSPORT` | `--transport` | `stdio`, `sse` or `streamable-http`. |
| `KONFAI_MCP_HOST`, `KONFAI_MCP_PORT` | `--host`, `--port` | Bind address and port. |
| `KONFAI_MCP_PATH` | `--path` | HTTP path. |
| `KONFAI_MCP_BEARER_TOKEN` | `--bearer-token` | Token over SSE and HTTP. |
| `KONFAI_MCP_LOG_LEVEL` | `--log-level` | Log level. |
| `KONFAI_MCP_LOG_TAIL_LINES` | `--log-tail-lines` | Default number of log lines. |
| `KONFAI_MCP_STATELESS_HTTP`, `KONFAI_MCP_JSON_RESPONSE` | `--stateless-http`, `--json-response` | `1` turns them on. |
| `KONFAI_MCP_APP_CATALOG` | | A JSON file of app sources added to the catalogue ({doc}`../usage/mcp`). |
| `KONFAI_MCP_SUBPROCESS_TIMEOUT` | | Seconds a validation or plan may take (default `1800`, `0` for no limit). |

The option wins over the variable.

### KonfAI Studio variables

| Variable | Effect |
| --- | --- |
| `KONFAI_STUDIO_TOKEN` | Shared bearer token. Unset means no authentication, so a network address is refused. |
| `KONFAI_STUDIO_INSECURE_COOKIE` | Drop the cookie's `Secure` flag, for plain-HTTP tests. |
| `KONFAI_STUDIO_LLM` | Model backend: `claude-code` (default), `anthropic`, or `openai` for a compatible endpoint. |
| `KONFAI_STUDIO_LLM_API_KEY` | Its key. |
| `KONFAI_STUDIO_LLM_BASE_URL` | The URL of an OpenAI-compatible server (vLLM, Ollama, LM Studio). |
| `KONFAI_STUDIO_MODEL`, `KONFAI_STUDIO_SIDE_MODEL` | The main model and the one for cheaper side calls. |
| `KONFAI_STUDIO_MAX_TOKENS`, `KONFAI_STUDIO_MAX_TURNS` | Limits per answer and per tool loop. |
| `KONFAI_STUDIO_TERMINAL` | Turn on the in-app terminal. |
| `KONFAI_STUDIO_SLICER` | The 3D Slicer executable to launch (default: `Slicer` on `PATH`). |
| `KONFAI_STUDIO_FIDLAB` | A FidLab checkout. Set, the FidLab button of the top bar opens its experiments. Unset, it says how to connect one. |
| `KONFAI_STUDIO_PROXY_HEADERS`, `KONFAI_STUDIO_LOOPBACK` | Set by `konfai-studio` itself from its options. |
