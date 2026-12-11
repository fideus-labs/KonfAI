# Recovering from failures

The tools emit `next_actions` for exactly this reason: follow them instead of guessing.
This file is the map from a symptom to the tool that diagnoses or fixes it.

## Golden rules

- **Never launch a run to "see if it works".** `run_train` / `run_prediction` /
  `run_evaluation` actually execute and write `Checkpoints/`, `Statistics/`,
  `Predictions/`, `Evaluations/` under the session workspace, they are destructive, not
  dry runs. Catch errors with `check_config(level='instantiate')` first, and
  `check_config(level='train_step')` before a training: each level includes the shallower
  ones and none writes to your config.
- **One job per device.** A launch is refused while another job holds the same device
  (`Session '<name>' already has active job(s) on conflicting device(s)`); jobs on different GPUs
  run side by side. Either `get_job_status(wait=True)` on the active one, `cancel_job` it, or
  pick another `gpu`. Creating, switching or deleting a session is refused while any job runs.
- **A server restart orphans running jobs.** The server does **not** kill the child on
  restart; it loses the in-memory process handle and marks every previously-active job
  `recovered=true`. A job whose process is still alive stays `status=running`: the server
  watches it by pid, reports how it ends, and `cancel_job` still stops it (it may be holding
  the GPU). A job whose process is gone becomes `status=error` ("the original process is
  gone"): relaunch it.

## Symptom → action

| Symptom | Diagnose / fix with |
|---|---|
| Config written but unsure it's valid | `check_config(level='instantiate')`; for a training, `check_config(level='train_step')` |
| `check_config` returns `blocking_issues` | Fix the YAML, re-write with `write_workflow_config`, review again. Do **not** proceed to validate. |
| `check_config(level='instantiate')` returns `ok=false` | Read `error_type` / `error`; a KonfAI refusal says what to change in its message. A `traceback` comes only with a crash (also one a refusal wraps): fix the offending object, using `inspect_object_signature` on the classpath it names to get its real parameters. |
| Unknown/ambiguous object name in YAML | `list_components` for that kind, then `inspect_object_signature` on the chosen classpath. |
| `outputs_criterions` key refused or a loss attached to the wrong output | `describe_model_outputs` lists the exact keys the model accepts. |
| An evaluated metric far worse than the validation metric | Compare the transform chains of `Config.yml` and `Prediction.yml`: a group preprocessed differently is silent. |
| "How is X even configured?" | `describe_config_schema` for the workflow; `inspect_object_signature` for one object. |
| Optional dependency error (`itk`, `h5py`, `lpips`, …) | `check_component` to confirm what's installed and get the install hint. |
| Prediction can't find a checkpoint | Confirm training finished (`get_job_status` → `done`) and that a checkpoint exists in the session workspace. `run_prediction` does **not** search outside the session for a missing checkpoint. |
| Evaluation reports missing predictions | Run/confirm `run_prediction` first; the evaluator does **not** infer missing predictions. |
| Dataset mapping looks wrong (`IMG` vs `CT`) | `inspect_dataset` → `prepare_dataset_aliases`, then re-`design_config_strategy`. |
| Job stuck / need to stop it | `cancel_job` (SIGTERM, waits ~5s, then SIGKILL). |
| Job failed: what next? | Read the payload's `diagnosis`, then `read_job_log(job_id, grep=...)` for the traceback. Fix, `check_config(level='instantiate')`, relaunch with the tool the payload's `next_actions` name. |
| Long training seems to "hang" | It probably isn't: `get_job_status(wait=True)` **with no `timeout_s`** waits until the job truly finishes. Use `read_live_metrics` / the `job://<id>/log` resource to watch progress. Only pass `timeout_s` when you deliberately want to bound the wait (on expiry it returns the current status with `timed_out=true`). |

## Job status lifecycle

`queued → running → done | error | killed`. Read it with `get_job_status` (reading a
status can itself transition a finished job). Status-driven next steps, straight from the
job payload:

- **queued / running** → `get_job_status`, `read_live_metrics`, read `job://<id>/log`, `cancel_job`
- **done** → `summarize_session`, then `leaderboard` to compare against other runs
- **error / killed** → `check_config(level='instantiate')`, then retry the same `kind`

## Where the artifacts and state live

- Per-job: `job://<id>/status`, `job://<id>/log`, `job://<id>/manifest` (the manifest
  captures the config snapshot taken at launch: the reproducible record of that run).
- Per-session: `session://current/summary`, `session://current/log`,
  `session://current/metrics`, `session://current/config/<workflow>`.
- Config snapshots are copied into a per-job configs dir at launch, so a later
  config edit never rewrites the history of a completed job.

## Validation quirks worth knowing

- Validation runs CPU-only (`CUDA_VISIBLE_DEVICES=''`) and forces overwrite on a
  throwaway workspace, so it cannot clobber real artifacts.
- Validating a **prediction** config without supplying `models` writes a tiny placeholder
  weight file into the scratch workspace so the build can complete: this is expected and
  is not a real checkpoint.
- Each validation builds in a fresh temporary directory (under `TMPDIR`), removed when it
  returns.
