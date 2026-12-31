# App server HTTP API

`konfai-apps-server` runs apps for other machines: they send an image, the server runs the app and gives the result back.

## Start a server

On the machine with the GPU, list the apps it may run, choose a token, and start it:

```bash
python -m pip install "konfai[imaging]" "konfai-apps[server]"
echo '{"apps": ["VBoussot/ImpactSynth:CBCT"]}' > apps.json
export KONFAI_API_TOKEN=choose-a-long-secret
konfai-apps-server --host 0.0.0.0 --port 8000 --apps apps.json
```

From another machine, with the same token:

```bash
export KONFAI_API_TOKEN=choose-a-long-secret
konfai-apps infer VBoussot/ImpactSynth:CBCT -i ./cbct.mha -o ./Output --gpu 0 --host my-server --port 8000
```

These two commands speak plain HTTP: the token and the images travel in the clear. Outside a network you trust, give the
server `--ssl-certfile` and `--ssl-keyfile`, and the client `--https`.

`--gpu 0` is then the GPU of the server. {doc}`cli` lists the options of the server. The rest of this page is for a program
that talks to it over HTTP; from Python, use `KonfAIAppClient` ({doc}`../usage/python-api`).

## Authentication

Every route, `/health` included, checks a bearer token:

- The server reads the token from the environment variable `KONFAI_API_TOKEN`.
- If it is unset or empty, authentication is off and every endpoint is open.
  `konfai-apps-server --auth off` clears it.
- If it is set, every request needs `Authorization: Bearer <token>`. A missing or
  non-bearer header returns **401 "Missing bearer token"**, a wrong value **401
  "Invalid token"**.
- Set it whenever anyone but the server's owner can reach the server.

```{warning}
Without `--ssl-certfile` and `--ssl-keyfile`, the server speaks plain HTTP: the
token and the uploaded volumes travel unencrypted. Serve HTTPS, or put a TLS
reverse proxy in front, before exposing it beyond localhost. Keep the `--apps`
allowlist short: it is what stops a token holder from making the server fetch
any repository. See {doc}`../usage/python-api`.
```

## Endpoints

### Health & system

| Method | Path | Params | Response |
| --- | --- | --- | --- |
| `GET` | `/health` | | `{"status":"ok"}` |
| `GET` | `/available_devices` | | `{"devices_index":[int], "devices_name":[str]}` |
| `GET` | `/ram` | | `{"used_gb":float, "total_gb":float}` |
| `GET` | `/vram` | `devices` (repeated int, required) | `{"used_gb":float, "total_gb":float}` |

### App repository

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/repo_apps_list` | `{"apps":[str,…]}`: the configured allowlist |
| `GET` | `/repo_apps/{app_id}` | App metadata & capabilities (display name, description, `task`, `checkpoints_name`, `maximum_tta`, `default_tta`, `mc_dropout`, `patch_size`, `inputs`/`outputs`, `terminology`, …). 404 if not allowlisted. |
| `GET` | `/repo_apps_config/{app_id}` | `application/zip` of the app's config files (no weights). |

### Job submission

All seven take a multipart form and return the same job envelope:

| Method | Path | Runs |
| --- | --- | --- |
| `POST` | `/apps/{app_name}/infer` | `konfai-apps infer` |
| `POST` | `/apps/{app_name}/evaluate` | `konfai-apps eval` |
| `POST` | `/apps/{app_name}/uncertainty` | `konfai-apps uncertainty` |
| `POST` | `/apps/{app_name}/inspect` | `konfai-apps inspect` |
| `POST` | `/apps/{app_name}/pipeline` | `konfai-apps pipeline` |
| `POST` | `/apps/{app_name}/fine_tune` | `konfai-apps fine-tune` |
| `POST` | `/apps/{app_name}/run` | an installed runner (`python -m konfai_apps.runner`) |

```json
{
  "job_id": "<12 hex>",
  "status_url": "/jobs/<id>",
  "logs_url":   "/jobs/<id>/logs",
  "result_url": "/jobs/<id>/result",
  "accepted_options": ["batch_size", "patch_size"]
}
```

`accepted_options` is always present, even as an empty list: it tells the client
that the tunables it sent were applied. `KonfAIAppClient` aborts a job on a server
too old to send it, so its overrides are never ignored.

**Multipart fields**, with their defaults in parentheses. A `*_groups` field is a
CSV list of group sizes, used to split the flat file list back into one folder per
group. Each size is a positive integer and they add up to the files sent, else
**422**.

- **infer**: `inputs` (files, required), `inputs_groups`, `ensemble` (0),
  `ensemble_models` (CSV), `tta` (the app's `default_tta`), `mc` (0), `uncertainty` (false),
  `prediction_file` (`Prediction.yml`), `dense_transforms` (false), `gpu` (CSV), `cpu` (1), `quiet` (false).
- **evaluate**: `inputs`, `gt` (files, required), `mask` (files), the matching
  `*_groups`, `evaluation_file` (`Evaluation.yml`), `gpu`/`cpu`/`quiet`.
- **uncertainty**: `inputs`, `inputs_groups`, `uncertainty_file`
  (`Uncertainty.yml`), `gpu`/`cpu`/`quiet`.
- **inspect**: `inputs` (files, required: what the app read, then what it wrote), `gt`
  (files: the reference), `mask` (files), the matching `*_groups`, `gpu`/`cpu`/`quiet`. Its `options`
  carry `provider` (`scout` or `mock`, the ones that stay on the server: a cloud model reads
  from the client's machine), `depth` and `labels`. The result is a report for each case.
- **pipeline**: the fields of infer, evaluate and uncertainty. Here `gt` is **required** and
  `uncertainty` defaults to **true**.
- **fine_tune**: `dataset` (one zip, required, bounded by
  `KONFAI_APPS_MAX_DATASET_BYTES`, see the limits below),
  `name` (`Finetune`), `epochs` (10), `it_validation` (1000), `models` (CSV),
  `config_file` (`Config.yml`), `lr` (optional), `gpu`/`cpu`/`quiet`.
- **run**: `runner` (required), `inputs` (files, required), `inputs_groups`,
  `runner_args` (repeated `NAME=VALUE` strings), `gpu`/`cpu`/`quiet`. `runner` names
  an entry point that a package installed on the server registers in the group
  `konfai_apps.runners` (IMPACT-Reg's `impact_reg_sampled` runs the sampled route for
  `--host`). An unknown name is **404**. Each `runner_args` entry reaches the runner as
  `--arg NAME=VALUE`; one starting with `-` is **422**.

Every route also takes **`options`**, a JSON object (default `"{}"`) for the tunables
the form fields cannot carry. An unknown key or a malformed value is rejected with
**422**.

| Key | Routes |
| --- | --- |
| `patch_size` | `infer`, `pipeline` |
| `max_voxels` | `infer`, `pipeline` |
| `batch_size` | `infer`, `pipeline`, and `fine_tune` (where it writes the training `Trainer.Dataset.batch_size`) |
| `config_overrides` | `infer`, `pipeline`, `fine_tune` |
| `provider`, `depth`, `labels` | `inspect` |
| `inspect` (who reads, as `provider`) | `pipeline` |

`config_overrides` is a list of `NAME=VALUE` strings, the `--set` of `konfai-apps`.
A `NAME` is a parameter of the app's model (`iterations=300`, `models.0.layers_mask=01`)
or a name the app declares in the `parameters` of its `app.json`. A path from the
config root (`Predictor.Dataset.batch_size=2`) is rejected with **422**: a job reaches
no dataset path, output path or classpath of the app's config. Three such paths pass,
those `--seed`, `--output-format` and a registration by tiles stand for: `manual_seed`,
`Dataset.Patch.mode`, and an output's `dataset_filename` on the path the app ships, in
another format. `fine_tune` also rejects a value that holds a mapping, and a
prediction rejects `outputs_criterions`: the app's own criteria measure its outputs.

A value stays inside the app as well. A class (`module:Class`) is one the app's config
writes, spelled the same. A model file (`repository:file`) is in a repository that
config names, or in a `repo_id` its `app.json` lists under `model_files`. Any other
value that holds a `/` or a `\` is rejected: a file of the app goes by its name alone.

The config-file fields (`prediction_file`, `evaluation_file`, `uncertainty_file`,
`config_file`) name a file of the app, installed in the job workspace: each must be
a relative path without `..`. An entry of `ensemble_models` or `models` must not
start with `-`. Either mistake is rejected with **422** naming the field.

### Job control

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/jobs/{job_id}` | `{"job_id","status","error"}`: status ∈ `queued/waiting/running/done/error/killed`. 404 unknown. |
| `GET` | `/jobs/{job_id}/logs` | `text/event-stream` (SSE): see below. |
| `GET` | `/jobs/{job_id}/result` | `application/zip` (`result.zip`); **202** while running; **422** with the message when the job refused its inputs or config; **500** on any other error, or once killed. |
| `POST` | `/jobs/{job_id}/kill` | `{"job_id","status","message"}`: SIGTERM → SIGKILL the process group (on Windows, kills the job and its descendants). |

**SSE log stream**: each event is `data: <line>\n\n`; a `: keepalive` comment is
sent every 15 s of silence. Terminal markers are `__DONE__` and `__ERROR__ <msg>`.
The server allows one stream per job (else 429) and 200 streams in all.

Stopping the server (SIGTERM, or Ctrl-C) cuts the requests still open after 5 s, stops the jobs and the sessions, and
removes their files.

### Interactive sessions

A session keeps one app's model loaded between predictions, for a front end that predicts after each prompt
(3D Slicer's interactive mode). It takes the events of `konfai-apps infer <app> --session` ({doc}`app-sessions`): an
image is sent once, by an `Image` event; each object's prompts and last mask by an `Object` event, answered with the
`Prediction` it caused.

| Method | Path | Request → Response |
| --- | --- | --- |
| `POST` | `/apps/{app}/sessions` | multipart `gpu` (one GPU id; empty: the first, or the CPU) → `{"session_id", "session"}` (its `Session` event: the app as it runs, the versions, the device). 404 unknown app, 400 unknown GPU, **429** past the session limit. |
| `POST` | `/sessions/{id}/events` | multipart `event` (one event, JSON) and `files`: each file the event names (an `Image`'s `uri`, an `Object` input's `file`), uploaded under that name. → the session's answer, JSON: the event as taken, the `Prediction` it caused, or `{"refused", "reason"}`. **422** when it names a file not sent with it or an image that cannot be read, **413** an image larger decoded than the per-file limit, **410** when the session's worker stopped (open a new one). |
| `GET` | `/sessions/{id}/files/{path}` | a file the session wrote, by its path in a `Prediction` (an output) or under `records/`; a MetaImage sent compressed. |
| `DELETE` | `/sessions/{id}` | `{"session_id","status"}`: the worker and its process group killed, the model's memory freed, the files removed. |

A prediction holds its GPU's semaphore only while it runs, so an open session does not block the jobs on that GPU.
A session nothing asks of for 15 minutes is closed. `konfai-apps infer <app> --session --host <server>` holds a
session on the server and sends it the events it reads; without `--host`, the app runs in that process.

An event sent again keeps the files it uploaded the first time. Only the last prediction's files are kept: an earlier
`Prediction` sent again is answered with an `error` saying its files went with a later one. An image's upload is
kept while the session holds the image, until its `Image` remove or a `Session` reset.

## Server limits & lifecycle

| Limit | Value | Effect |
| --- | --- | --- |
| Active jobs | `MAX_ACTIVE_JOBS = 32` | **429 "Server busy"** beyond it |
| Unknown/malformed `options` key | validated per operation | **422** with the offending key |
| Config-file field outside the workspace, model entry starting with `-` | checked per request | **422** naming the field |
| Per-file upload | 2 GB | **413** on overflow |
| Total upload | 6 GB | **413** on overflow |
| Fine-tune `dataset` zip | 64 GiB, set `KONFAI_APPS_MAX_DATASET_BYTES` (bytes) to change it | the archive, each member and the total extracted bytes are counted while written: **413** naming the variable on overflow |
| GPU scheduling | one semaphore per visible GPU | auto mode waits for any free GPU; explicit mode acquires all requested (400 unknown id, 503 if none) |
| Interactive sessions | 4 open at once, set `KONFAI_APPS_MAX_SESSIONS` to change it; closed after 900 s without a request, set `KONFAI_APPS_SESSION_IDLE_SECONDS` | **429** beyond the limit |
| Result retention | 600 s after completion, renewed by every download that starts; set `KONFAI_APPS_RESULT_RETENTION` (seconds) to change it | workspace and job are then removed: **download promptly** |

Each job runs in its own temporary workspace, and its command is launched without a
shell.

## curl example

```bash
TOKEN=changeme
BASE=http://127.0.0.1:8000

curl -H "Authorization: Bearer $TOKEN" $BASE/health
curl -H "Authorization: Bearer $TOKEN" $BASE/repo_apps_list

# submit an inference job (one input group of 2 files → inputs_groups=2)
JOB=$(curl -s -H "Authorization: Bearer $TOKEN" \
  -F "inputs=@case_0000.nii.gz" -F "inputs=@case_0001.nii.gz" \
  -F "inputs_groups=2" -F "tta=4" -F "ensemble=3" -F "gpu=0" \
  "$BASE/apps/VBoussot%2FImpactSynth:MR/infer" | jq -r .job_id)

curl -N -H "Authorization: Bearer $TOKEN" $BASE/jobs/$JOB/logs   # stream logs (SSE)
curl -H "Authorization: Bearer $TOKEN" -o result.zip $BASE/jobs/$JOB/result   # 202 until done
curl -X POST -H "Authorization: Bearer $TOKEN" $BASE/jobs/$JOB/kill
```

## Next steps

- {doc}`../usage/python-api`: `KonfAIAppClient`, which wraps this API.
- {doc}`cli`: the `konfai-apps-server` options.
- {doc}`../usage/apps`: what an app is, and how to run the server day to day.
