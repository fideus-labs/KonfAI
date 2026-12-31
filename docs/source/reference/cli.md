# CLI reference

| Command | What it is for | Package |
| --- | --- | --- |
| [`konfai`](#konfai) | Train, predict, evaluate or prepare a dataset from a YAML file | `konfai` |
| [`konfai-apps`](#konfai-apps) | Run, score, build and publish apps | `konfai-apps` |
| `impact-reg-konfai` | Register two images ({doc}`../usage/registration`) | `impact-reg-konfai` |
| [`konfai-apps-server`](#konfai-apps-server) | Serve apps over HTTP | `konfai-apps[server]` |
| [`konfai-cluster`](#konfai-cluster) | Submit a `konfai` command to SLURM | `konfai[cluster]` |
| [`konfai-mcp`](#konfai-mcp) | Let an AI assistant use KonfAI | `konfai-mcp` |
| [`konfai-studio`](#konfai-studio) | Open KonfAI Studio | `konfai-studio` |

`--help` after any command prints its options. {doc}`environment` lists the environment variables.

## `konfai`

| Command | What it does | Default file |
| --- | --- | --- |
| `konfai TRAIN` | Train a model | `./Config.yml` |
| `konfai RESUME` | Continue a training from a checkpoint | `./Config.yml` |
| `konfai PREDICTION` | Run one or several checkpoints on images | `./Prediction.yml` |
| `konfai EVALUATION` | Score outputs against references | `./Evaluation.yml` |
| `konfai TRANSFORM` | Prepare a dataset | `./Transform.yml` |
| `konfai list` | Print the names a config can use | |

### Options

| Option | Effect |
| --- | --- |
| `-c`, `--config` | The YAML file. |
| `--gpu 0 1` | The GPUs to use. Without it, the run is on the CPU. |
| `--cpu N` | The number of CPU processes. |
| `-y`, `--overwrite` | Replace what a previous run wrote, without asking. Without it, `PREDICTION` and `TRANSFORM` skip the cases already written. |
| `-q`, `--quiet` | Print less. |
| `-tb`, `--tensorboard` | Start TensorBoard (`TRAIN`, `RESUME` and `PREDICTION`; needs the `tensorboard` extra). |
| `--init` | Write every default into the file and stop. |
| `--check` | List the mistakes of the file and stop. |

| Command | Its own options |
| --- | --- |
| `TRAIN` | `--checkpoints-dir` (`./Checkpoints/`), `--statistics-dir` (`./Statistics/`) |
| `RESUME` | `--model` (required): the checkpoint; `--lr`: another learning rate; the folders of `TRAIN` |
| `PREDICTION` | `--models` (required): one or more checkpoints, several are combined; `--predictions-dir` (`./Predictions/`) |
| `EVALUATION` | `--evaluations-dir` (`./Evaluations/`) |
| `TRANSFORM` | `--plan`: print what the run would do and stop; `--transforms-dir` (`./Transforms/`): where the logs go |

`konfai --version` prints the version.

### Check a file, or fill it in

```bash
konfai TRAIN --check -c Config.yml
```

```text
Trainer: unknown key 'epoch' (did you mean 'epochs'?)
Trainer.Dataset.groups_src.CT.groups_dest.CT.transforms: unknown 'Standardise' (did you mean 'Standardize'?)
[KonfAI] 2 error(s), 0 warning(s) in 'Config.yml'.
```

`--check` needs `pip install "konfai[check]"`. It lists the misspelled keys, the wrong types, the unknown names and the
missing arguments. It reads no image, and does not change the file. It ends with exit code 1 when the run would refuse the
file. Whether the images exist, and whether a network's own arguments are right, is seen when the workflow runs.

`--init` writes every default into the file, and creates it if needed. It prints what is left for you to fill in, such as
the name of an output.

### List the components

```bash
konfai list transform
```

The kinds are `transform`, `augmentation`, `criterion`, `reduction`, `scheduler`, `model` and `block`. Each name comes with
one line of description.

### How a run is launched

With one device, everything runs in one process. With several, KonfAI starts one process per device. In a training or an
evaluation they work together; in a prediction or a transform, each takes its own cases.

- On Windows, `TRAIN`, `RESUME` and `EVALUATION` run on one process only.
- Several processes cannot write to one `h5` file: use another format.

## `konfai-apps`

| Command | What it does |
| --- | --- |
| `konfai-apps list REPO` | List the apps of a repository. `--task` keeps one task. |
| `konfai-apps show APP` | Say what an app does, what it needs and what `--set` changes. |
| `konfai-apps infer APP` | Run the app on images. |
| `konfai-apps eval APP` | Score results against references. |
| `konfai-apps inspect APP` | Have {doc}`KonfAI Scout <../usage/scout>` say where a result is wrong. |
| `konfai-apps uncertainty APP` | Compute an uncertainty map from the copies `infer -uncertainty` kept. |
| `konfai-apps pipeline APP` | `infer`, then `eval` when a `--gt` is given, then the other two when asked. |
| `konfai-apps download APP` | Download an app and all it needs, to run without a network. |
| `konfai-apps preset save` | Keep a list of settings under a name. |
| `konfai-apps fine-tune APP NAME` | Train the app further on your dataset. |
| `konfai-apps bundle NAME` | Build an app from a trained model. |
| `konfai-apps publish FOLDER REPO` | Upload an app to Hugging Face. |
| `konfai-apps check APP` | Test everything the app can do ({doc}`app-bundle`). |
| `konfai-apps compare OUTPUT EXPECTED` | Compare a ported app with the original ({doc}`app-bundle`). |
| `konfai-apps replay JOURNAL` | Run a recorded session again ({doc}`app-sessions`). |

`APP` is a Hugging Face `owner/repository:app`, a local folder, or an app of a server. `#PRESET` after it runs a preset.

### Inputs, outputs and device

`infer`, `eval`, `uncertainty`, `inspect` and `pipeline` share these options. `fine-tune` takes all but `-i` and `--tmp-dir`.

| Option | Effect |
| --- | --- |
| `-i`, `--inputs` | One or several images, or a folder: each is a case. Repeat `-i` for an app that reads several images of a case. An OME-Zarr store can be a URI, `s3://…` or `https://…` ({doc}`components/storage-backends`). |
| `-o`, `--output` | Where the results go. |
| `--gpu 0`, `--cpu N` | The device. Without them, the CPU. |
| `--tmp-dir` | Where the temporary files go. |
| `-q`, `--quiet` | Print less. |
| `--download`, `--force-update` | Download the whole app first; download it again. |
| `--host`, `--port`, `--token` | Run on a {doc}`server <app-server-api>`. `--https` uses HTTPS, `--ca-cert` names the certificate of a server that signed its own. |

### Change how an app runs

`infer` and `pipeline` take these options. `fine-tune` takes `--set`, `--batch-size` and `--seed`.

| Option | Effect |
| --- | --- |
| `--output-format nii.gz` | The format of the results: `mha`, `nii.gz`, `omezarr`… `OUTPUT=FORMAT` sets one output only. |
| `--ensemble N`, `--ensemble-models` | How many models of the app to combine, or which ones. |
| `--tta N` | Also predict N transformed copies of the image, and merge them. |
| `-uncertainty` | Keep every model's result, for `uncertainty`. |
| `--batch-size`, `--patch-size` | Patches per batch, and their size (one value for a cube). |
| `--max-voxels N` | The pixels one pass may hold. Without it, KonfAI works it out from the card. |
| `--no-downsample` | Never run an image on a coarser grid to make it fit: the run stops where the memory runs out. An app that cuts its images into patches is not concerned. |
| `--set NAME=VALUE` | Change a setting, as `konfai-apps show` names it (`--set iterations=300`). On this machine, a path from the first key of the config works too: `--set Predictor.Dataset.batch_size=2`. A server refuses it. |
| `--seed N` | The seed of the run. |
| `--prediction-file` | Another prediction config of the app. |
| `--dense-transforms` | Write a registration's transform as a displacement field, never as an affine or a B-spline. |

`infer --session` keeps the app loaded and reads events ({doc}`app-sessions`).

**Presets.** A preset is a named list of `--set`. `konfai-apps infer APP#PRESET` runs one, and your own `--set` come after.
`konfai-apps preset save APP#PRESET NAME --set …` keeps the settings of `PRESET` and yours under `NAME`: in the `app.json`
of a local app, or in your own presets file for a downloaded one.

**Combine several apps.** `konfai-apps infer APP_A APP_B -i …` runs each one and merges their results into
`<output>/<output name>/<case>/`, with the operator the apps declare (the mean by default). They must have the same outputs,
on the same grid. With `-uncertainty`, every result is kept beside as `InferenceStack`.

### Options of the other commands

| Command | Options |
| --- | --- |
| `eval` | `--gt`: the references; `--mask`: where to score; `--evaluation-file` |
| `uncertainty` | `-i`: the `InferenceStack` (`.mha`, `.nrrd` or OME-Zarr); `--gt`; `--uncertainty-file` |
| `inspect` | `--gt`, `--mask`; `--provider`: who reads (`scout`); `--model`, `--base-url`, `--depth`, `--labels`, `--allow-cloud-images` |
| `pipeline` | those of `infer`, `eval` and `uncertainty`; `--inspect PROVIDER`, `--allow-cloud-images` |
| `fine-tune` | `-d`: the dataset; `--epochs`, `--lr`, `--it-validation`; `--models`: which checkpoints; `--config` |
| `bundle` | `--out`, `--app-json`, `--config`, `--checkpoint`; `--model-py`, `--support-file`, `--support-root`, `--requirements`: your code ({doc}`../usage/packaging-apps`); `--onnx`, `--in-channels`, `--output-module`, `--patch-size`, `--extension`: for KonfAI Edge |
| `publish` | `--private` |
| `download` | names of files, to take only these; `--no-force-update` keeps the files already there |
| `preset save` | `--set`, `--description` |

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
environment variable ({doc}`environment`).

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
