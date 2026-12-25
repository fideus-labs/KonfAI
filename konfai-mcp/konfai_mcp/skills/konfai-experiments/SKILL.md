---
name: konfai-experiments
description: >-
  Train, predict and evaluate a KonfAI deep-learning model (medical imaging: segmentation, synthesis, registration)
  from YAML configs through the konfai-mcp server: plan the config from the dataset, write and check it, launch and
  follow the train, prediction and evaluation jobs, compare runs, cross-validate and iterate. Use when the user
  wants to train a model on their dataset, author or debug a KonfAI config (unknown key, wrong output name, missing
  checkpoint, dataset mismatch), follow or steer a training, or rank runs. Triggers: "train a model on my data",
  "run a segmentation experiment", "validate my config", "why did the job fail", "evaluate the run",
  "leaderboard", "cross-validation". When a published model may already do the job, use konfai-apps first.
---

# Training and evaluating a KonfAI model

A KonfAI experiment is described in YAML: the model, the data pipeline, the losses, the optimiser and the whole
train, predict and evaluate workflow. The `konfai-mcp` tools do the work; this skill gives their order and the
rules that keep a run correct. Tool names are bare here; a client may prefix them (Claude Code:
`mcp__konfai__run_train`). If the tools are absent, the server is not wired into this client: see
[references/resources-and-clients.md](references/resources-and-clients.md).

## Is training the shortest way?

- A published model may already produce the result, or need only a fine-tune: the `konfai-apps` skill.
- Aligning two images: the `konfai-registration` skill.
- A dataset that is not in KonfAI's layout, or needs resampling or converting: the `konfai-dataset` skill.
- Judging a result: the `konfai-scout` skill.

## The loop

**1. Read the dataset.** `inspect_dataset(dataset_dir)`: groups, shapes, spacings, intensity statistics. Which
group is the input and which the target cannot be read off a name: settle it with the user.

**2. Plan.** `design_config_strategy(task, dataset_dir, group_roles={...}, example=...)` returns a config plan,
the example templates that fit, and the questions still open. Answer those with the user before writing anything.

**3. Seed the session from a template.** `initialize_session(from_example=..., workflows=[...])` writes the
template's configs into the current session; `read_file("templates://list")` lists the templates. Every later
call resolves paths against this session. To keep a second experiment apart,
`session(action="create", name=..., from_example=...)` makes a new session and switches to it; a host
interface that pinned the session refuses it, and the current session is then the one to use.

**4. Write the configs.**
- A config that names a local class (`Model:MyNet`, `Loss:MyLoss`) needs that `.py` in the session first:
  `write_session_file`.
- Resolve every name before writing it: `list_components(kind)` says what exists, `inspect_object_signature`
  how one object is configured, `describe_config_schema(workflow)` which keys a workflow takes.
- `write_workflow_config(workflow, content)` checks the file against KonfAI's schema and returns every mistake at
  once in `schema_errors`, each with the nearest valid key. Fix them all and write again until there are none.
  This costs nothing: do it before any other check.
- A loss or a metric attaches to a named output of the model. `describe_model_outputs` lists the exact keys
  `outputs_criterions` and `outputs_dataset` accept. Never guess one.

**5. Check before any run.** Both calls:
- `check_config(workflow="all", level="instantiate")` builds every object of every config, the prediction and
  evaluation ones included.
- `check_config(workflow="train", level="train_step")` runs one forward and backward pass on one batch of the
  training config. It is the only check that proves the data pipeline, the model and the loss agree.

Both run on a scratch copy and write nothing of yours. Clear every `blocking_issues`. A `config_key_unread`
warning is a key KonfAI ignores, usually a typo: remove it.

**6. Train.** `run_train(gpu=[0])`; without `gpu` it trains on the CPU. Then:
- `read_live_metrics` and `read_training_curves(run_name)` show progress.
- `get_job_status(job_id, wait=True)` blocks until the end. Pass no `timeout_s` for a long run.
- `control_training(lr=..., validate_now=True)` steers a running training without restarting it, and
  `stop_after_epoch=True` ends it cleanly when the epoch under way ends. `control_training()` lists in `settings` each
  loss by its config path: `set_parameters={"<path>.schedulers.Constant.value": 0.5}` weighs one, a new name under the
  same `criterions_loader` adds one (`{"<criterions_loader>.NCC": {}}`), null removes one. A request is sent, not
  applied: call `control_training()` again to read what the trainer did with it, and at which iteration.
- `run_resume` continues an interrupted training from its last checkpoint.

**7. Predict, then evaluate.** `run_prediction` (a checkpoint of the session; `models=[...]` picks one), then
`run_evaluation`, then `get_run_metrics(run_name)`. The prediction config must preprocess each group exactly as
the training config did: a normalisation or a mask that differs is silent, the run succeeds and the output is
wrong. When an evaluated metric contradicts the validation metric by an order of magnitude, compare the two
transform chains before blaming the model.

**8. Compare and iterate.** `leaderboard(metric=...)` ranks the runs, `compare_runs(run_a, run_b)` gives the
per-case differences, `diff_run_configs(job_id_a, job_id_b)` what changed between two runs, and
`export_run_record` the reproducibility record of one. Change one thing per run and give each run its own
`train_name`.

**Cross-validation.** `generate_folds(dataset_dir, k=5)` writes the case lists, one config per fold takes its
own `train_name`, and `run_batch(config_files=[...])` trains them in sequence.

**Shipping.** `package_app_from_session` turns the trained model into an app others can run (the `konfai-apps`
skill).

Most payloads carry `next_actions`: follow them instead of guessing the next call.

## Rules

- **Check before you run.** `run_train`, `run_prediction` and `run_evaluation` write `Checkpoints/`,
  `Statistics/`, `Predictions/` and `Evaluations/`. They are not dry runs.
- **Get the user's go before spending compute or destroying data**, unless already given: the `run_*` tools,
  `prepare_dataset_aliases(mode="move")`, `delete_run`, `session(action="delete")`,
  `initialize_session(overwrite=True)`, and anything that needs `allow_untrusted_code=True` (a new app source, or
  an app outside the catalogue).
- **One job per device.** A launch is refused while another job holds the same GPU; jobs on different GPUs run
  side by side. Wait for the first with `get_job_status(wait=True)` or stop it with `cancel_job`.
- **A `get_job_status(wait=True)` that times out is not a failure**: it returns the current status with
  `timed_out=true`. Wait again.
- **A job that ends in `error` or `killed`**: read the payload's `diagnosis`, then
  `read_job_log(job_id, grep="Error|Traceback")`. Fix, run `check_config` again, relaunch.
- **A run rewrites its config** with every default resolved, so the file on disk after a run is the full record
  of what ran. `check_config` is the exception: it never touches your file.
- **Checks and runs import the session's `.py` files.** Run only code the user or you wrote, and vet an external
  library with `check_component` before naming it in a config.

## References (read on demand)

- [references/config-authoring.md](references/config-authoring.md): the four files, their root keys, how to name
  any object, the conventions.
- [references/troubleshooting.md](references/troubleshooting.md): from a symptom to the tool that fixes it, the
  job lifecycle.
- [references/tool-reference.md](references/tool-reference.md): every tool, prompt and resource, generated from
  the server's registry.
- [references/resources-and-clients.md](references/resources-and-clients.md): the resources, the environment
  variables, wiring the server into a client.
- [The glossary](https://konfai.readthedocs.io/en/latest/reference/glossary.html): the words with two meanings
  (`group`, fold, worker, workspace, bundle).

## Not in scope

This drives KonfAI-shaped workflows. A research architecture that is not in the catalogue still needs a custom
`.py` (`describe_extension_points` says how to write one, `write_session_file` adds it).
