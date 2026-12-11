# App server HTTP API

The `konfai-apps-server` command, installed with the `server` extra
(`pip install "konfai-apps[server]"`), launches a FastAPI server
(`konfai_apps.app_server:app`) that exposes packaged apps as **remote,
asynchronous jobs**. This page is the complete endpoint contract. Start the
server with {doc}`cli` and drive it with the {doc}`../usage/python-api` (`KonfAIAppClient`)
or plain HTTP.

## Authentication

Every route (including `/health`) is behind a bearer-token dependency:

- The server reads the token from the env var **`KONFAI_API_TOKEN`**.
- If it is **unset or empty, authentication is disabled** and all endpoints are
  open. (`konfai-apps-server --auth off` explicitly clears it.)
- If set, every request needs `Authorization: Bearer <token>`; a missing or
  non-bearer header returns **401 "Missing bearer token"**, a wrong value **401
  "Invalid token"**.
- Set it whenever anyone but the server's owner can reach the server: a job's
  `config_overrides` can point the app's config at any path the server process
  can read or write (see Job submission below).

```{warning}
Without `--ssl-certfile` and `--ssl-keyfile` the server speaks **plain HTTP**: the
token and the uploaded medical volumes travel unencrypted. Serve HTTPS (or put a TLS
reverse proxy in front) before exposing it beyond localhost, and keep the `--apps` allowlist tightly scoped (it is the trust
boundary that stops a token holder from making the resolver fetch arbitrary
repos). See {doc}`../usage/python-api`.
```

## Endpoints

### Health & system

| Method | Path | Params | Response |
| --- | --- | --- | --- |
| `GET` | `/health` |: | `{"status":"ok"}` |
| `GET` | `/available_devices` |: | `{"devices_index":[int], "devices_name":[str]}` |
| `GET` | `/ram` |: | `{"used_gb":float, "total_gb":float}` |
| `GET` | `/vram` | `devices` (repeated int, required) | `{"used_gb":float, "total_gb":float}` |

### App repository

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/repo_apps_list` | `{"apps":[str,…]}`: the configured allowlist |
| `GET` | `/repo_apps/{app_id}` | App metadata & capabilities (display name, description, `checkpoints_name`, `maximum_tta`, `mc_dropout`, `patch_size`, `inputs`/`outputs`, `terminology`, …). 404 if not allowlisted. |
| `GET` | `/repo_apps_config/{app_id}` | `application/zip` of the app's config files (no weights). |

### Job submission

All seven accept a **multipart form** and return the same job envelope:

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

`accepted_options` is always present, empty list included: its presence is how the
client knows the tunables it sent were applied. A server too old to send it makes
`KonfAIAppClient` abort the job rather than let the overrides be ignored.

**Multipart fields** (files via `File`, scalars via `Form`; `*_groups` are CSV
group-size lists used to re-split the flat file list into per-group folders; each
size is a positive integer and they add up to the files sent, else **422**):

- **infer**: `inputs` (files, required), `inputs_groups`, `ensemble` (0),
  `ensemble_models` (CSV), `tta` (0), `mc` (0), `uncertainty` (false),
  `prediction_file` (`Prediction.yml`), `gpu` (CSV), `cpu` (1), `quiet` (false).
- **evaluate**: `inputs`, `gt` (files, required), `mask` (files), the matching
  `*_groups`, `evaluation_file` (`Evaluation.yml`), `gpu`/`cpu`/`quiet`.
- **uncertainty**: `inputs`, `inputs_groups`, `uncertainty_file`
  (`Uncertainty.yml`), `gpu`/`cpu`/`quiet`.
- **inspect**: `inputs` (files, required: what the app read, then what it wrote), `gt`
  (files: the reference), `mask` (files), the matching `*_groups`, `gpu`/`cpu`/`quiet`. Its `options`
  carry `provider` (`scout` or `mock`, what stays on the server: a cloud model reads
  from the client's machine), `depth` and `labels`; the result is a report for each case.
- **pipeline**: union of infer, evaluate and uncertainty; here `gt` is **required** and
  `uncertainty` defaults to **true**.
- **fine_tune**: `dataset` (single zip, required: extracted with zip-slip
  protection and bounded by `KONFAI_APPS_MAX_DATASET_BYTES`, see the limits below),
  `name` (`Finetune`), `epochs` (10), `it_validation` (1000), `models` (CSV),
  `config_file` (`Config.yml`), `lr` (optional), `gpu`/`cpu`/`quiet`.
- **run**: `runner` (required), `inputs` (files, required), `inputs_groups`,
  `runner_args` (repeated `NAME=VALUE` strings), `gpu`/`cpu`/`quiet`. `runner` names
  an entry point of the group `konfai_apps.runners` a package installed on the server
  registers (IMPACT-Reg's `impact_reg_sampled` runs the sampled route for `--host`); an
  unknown name is **404**, and a runner is never a module the client names. Each
  `runner_args` entry reaches it as `--arg NAME=VALUE`; one starting with `-` is **422**.

Every one of them also takes **`options`** (a JSON object, default `"{}"`): the
only channel for the tunables the plain form fields cannot carry: `patch_size` on
`infer`/`pipeline`, `batch_size` on those two and on `fine_tune` (where it writes the
training `Trainer.Dataset.batch_size`), `config_overrides` on all three, and
`provider`, `depth` and `labels` on `inspect`, `inspect` (who reads, as `provider`) on `pipeline`. An unknown key, or a malformed value, is rejected
with **422**.

`config_overrides` is a list of `NAME=VALUE` strings, the `--set` of `konfai-apps`.
A bare `NAME` is a parameter of the app's model; a dotted `NAME` is a path from the
config root and reaches any key the app's config holds, dataset paths, the model
classpath and output paths included. Whoever can submit a job can therefore make the server read and
write wherever its process can. That is why `KONFAI_API_TOKEN` should be set
whenever the server is reachable by anyone but its owner.

The config-file fields (`prediction_file`, `evaluation_file`, `uncertainty_file`,
`config_file`) name a file of the app, installed in the job workspace: each must be
a relative path without `..`. An entry of `ensemble_models` or `models` must not
start with `-`. Either mistake is rejected with **422** naming the field.

### Job control

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/jobs/{job_id}` | `{"job_id","status","error"}`: status ∈ `queued/waiting/running/done/error/killed`. 404 unknown. |
| `GET` | `/jobs/{job_id}/logs` | `text/event-stream` (SSE): see below. |
| `GET` | `/jobs/{job_id}/result` | `application/zip` (`result.zip`); **202** while running; **422** with the message when the job refused its inputs or config; **500** on any other error. |
| `POST` | `/jobs/{job_id}/kill` | `{"job_id","status","message"}`: SIGTERM → SIGKILL the process group (on Windows, kills the job and its descendants). |

**SSE log stream**: each event is `data: <line>\n\n`; a `: keepalive` comment is
sent every 15 s of silence. Terminal markers are `__DONE__` and `__ERROR__ <msg>`.
Admission control: at most one stream per job (else 429), and a global cap of 200.

### Interactive sessions

A session keeps one app's model loaded between predictions, for a front end that predicts after each prompt
(3D Slicer's interactive mode). It takes the events of `konfai-apps infer <app> --session` ([the CLI](cli.md)): an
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

Jobs run in an isolated temp workspace; the command is built as an argv list and
launched with `subprocess.Popen` (no shell), so there is no shell injection.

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

- {doc}`../usage/python-api`: `KonfAIAppClient` wraps all of this for you
- {doc}`cli`: `konfai-apps-server` options
- {doc}`../usage/apps`: what an app is and how to run the server day-to-day
