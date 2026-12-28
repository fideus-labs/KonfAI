# Copyright (c) 2026 Fideus Labs LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Agent-facing guide prose for the MCP surface: tool descriptions and prompt text.

These strings are runtime API (an agent routes on them), so they live here as data,
keyed by tool name, and ``server.py`` only wires them to registrations. Editing a
description changes behaviour for every connected agent; moving one never should.
"""

from __future__ import annotations

#: Claude Code keeps the first 2048 characters of a server's instructions and drops the rest.
SERVER_INSTRUCTIONS = (
    "KonfAI trains, runs, evaluates and inspects medical-image deep-learning models (segmentation, registration, "
    "synthesis) from YAML configs, through a session workspace and tracked jobs. Before starting, read the skill that "
    "fits the goal, skill://<name>/SKILL.md (read_file reads it when the client cannot): konfai-apps (a result from a "
    "published model, fine-tuning), konfai-registration (align two images), konfai-dataset (read and prepare a "
    "dataset), konfai-experiments (train, predict, evaluate), konfai-scout (inspect a result). It gives the order of "
    "the calls and the rules that keep a result correct. Tools, by goal: apps (list_apps, describe_app, run_app, "
    "fine_tune_app, fetch_app, package_app_from_session, app_sources); dataset (inspect_dataset, read_file, "
    "preview_volume, prepare_dataset_aliases, generate_folds); config (design_config_strategy, "
    "describe_config_schema, list_components, inspect_object_signature, describe_extension_points, check_component, "
    "describe_model_outputs, write_workflow_config, write_session_file, check_config); runs (run_train, run_resume, "
    "run_batch, run_prediction, run_evaluation, run_transform, run_registration_evaluate); jobs (get_job_status, "
    "read_job_log, read_live_metrics, control_training, cancel_job); results (leaderboard, compare_runs, "
    "get_run_metrics, read_training_curves, export_run_record, diff_run_configs, delete_run, run_scout_inspection, "
    "read_scout_report); sessions (initialize_session, session, summarize_session); FidOpt (fidopt_catalog, "
    "fidopt_table, fidopt_run). describe_konfai_capabilities orients. Every run is a job: launch it (wait=True "
    "returns its final status), then get_job_status(wait=True), and read_job_log when it fails. "
    "An app from list_apps runs unasked; a new app source or any other app takes allow_untrusted_code=True: "
    "the user's decision, never yours. "
    "initialize_session(overwrite=True), delete_run and session(action='delete') destroy data. Resources: "
    "session://current/* the session, job://{job_id}/* one job, guide://tool-index every tool."
)

TOOL_DESCRIPTIONS: dict[str, str] = {
    "describe_konfai_capabilities": (
        "What KonfAI can do and which tool to reach for: the four workflows, the component kinds, the extension "
        "model, which actions are safe and which destroy data. Start here when orienting. Next: list_apps to reuse "
        "a model, inspect_dataset to train one."
    ),
    "describe_config_schema": (
        "One block of a workflow config's JSON Schema (train, prediction, evaluation, transform; the root block "
        "unless path names a nested one), the schema check_config validates against: the literal keys to write, "
        "each with its type and default, and those a config cannot leave out. Next: write_workflow_config."
    ),
    "list_components": (
        "Built-in KonfAI components of one kind (model, criterion for a loss or a metric, transform, augmentation, "
        "...): name, where it goes in the YAML, the classpath to inspect. Next: inspect_object_signature."
    ),
    "inspect_object_signature": (
        "Signature, defaults, doc and contract hints of any configurable classpath: built-in, local File:Class, "
        "external package.module:Class, or a declarative .yml model (its hyperparameters, loss-attachable leaves "
        "and how to adapt it, with the file's content: no read_file needed). Never built: a local file or a .yml is parsed, an installed class is imported in a subprocess. Next: write_workflow_config, check_config."
    ),
    "describe_extension_points": (
        "How to add a component of a kind (loss, metric, model, transform, augmentation, scheduler, pretrained "
        "model): the base class, the required methods, the YAML reference syntaxes (builtin, File:Class, "
        "package.module:Class) and the gotcha. Next: check_component, write_session_file."
    ),
    "check_component": (
        "Pre-flight a component before wiring it into a config. Without kind: whether the classpath's top-level "
        "package is importable (version, license, install hint), checked without importing it here. With kind: "
        "smoke-test the classpath on dummy tensors in an isolated subprocess (a transform's shape contract, a "
        "criterion's return and backward). The smoke test runs the code: only on code you or the user wrote."
    ),
    "describe_model_outputs": (
        "The addressable module paths of the session config's networks: the exact keys outputs_criterions and "
        "outputs_dataset accept (terminal=true marks output heads). Built side-effect-free. Next: "
        "write_workflow_config, check_config."
    ),
    "design_config_strategy": (
        "A config-writing plan from the task, the dataset root(s), the group roles and the modeling intent: dataset "
        "summary, config plan, customisation options, unresolved questions, compatible example templates. A "
        "group's role (input or target) cannot be read off its name: settle it here with the user. Writes "
        "nothing. Next: initialize_session, then write_workflow_config."
    ),
    "write_workflow_config": (
        "Write one workflow YAML (train, prediction, evaluation, transform) into the session and check it against "
        "KonfAI's schema: schema_errors lists every mistake with the nearest valid key; the file is written either "
        "way. Next: fix every error and write again, then check_config."
    ),
    "check_config": (
        "Check the session's workflow config. level 'review': schema and semantic checks only (blocking_issues, "
        "warnings; no runtime object built). 'instantiate' builds the KonfAI objects, 'setup' also the dataloader "
        "(a transform has none: run_transform(dry_run=True) plans it), "
        "'train_step' runs one forward and backward on one batch (train only): each in an isolated subprocess, "
        "nothing launched; every level includes the review's findings, one call is enough. Next: run_train, run_prediction, run_evaluation, or fix the config."
    ),
    "inspect_dataset": (
        "Groups, entry hints, ambiguities and sampled statistics (shapes channel-first) of one dataset root "
        "(include_stats=False for a "
        "fast structure scan, groups=[one] for focused statistics). browse=True returns instead a bounded file "
        "tree with candidate roots, for a path with nested cohorts or an unclear layout. Next: "
        "design_config_strategy."
    ),
    "read_file": (
        "Read a bounded text range of one file. A relative path reads the current session (configs, support code, "
        "config snapshots, evaluation JSON). An absolute path reads a dataset's small text file: CSV or TSV (with "
        "columns and rows), JSON or YAML sidecar, case list, an image volume's header (size, spacing, origin, "
        "direction), or a Transform.h5 summarised (type, parameters or displacement statistics). "
        "template=<example name> reads a file shipped with that template. A resource URI "
        "(skill://konfai-apps/SKILL.md, guide://tool-index, template://Segmentation/summary...) "
        "reads that resource, for a client that cannot read resources itself. Other binary files are refused. "
        "Never writes."
    ),
    "prepare_dataset_aliases": (
        "Copy, symlink or move dataset files under new group names when the content is right but the filenames "
        "do not match the intended config. Reports the created paths and missing_by_case. Next: inspect_dataset."
    ),
    "generate_folds": (
        "Split a dataset into K cross-validation folds: one case-list file per fold in the session, plus the "
        "subset stanzas to paste into each config ('folds/fold_0.txt' keeps those cases, '~file' the others). "
        "Next: write per-fold configs with distinct train_name, then run_batch."
    ),
    "preview_volume": (
        "One slice of a volume as a PNG (any SimpleITK-readable file), windowed between the 1st and 99th "
        "percentile and downsampled, for a visual check of a case or a prediction; the plane's min, max, mean and "
        "unique values come with it (a black image is a constant plane). Writes nothing in the session or the dataset."
    ),
    "run_transform": (
        "Batch-process a dataset with the session Transform.yml chain: read, transform, write. dry_run=True plans "
        "it first, always: it measures STREAM, LOAD, WHOLE-VOLUME, SKIP or REFUSED per case (touching the output "
        "stores) and over_budget says what the run would refuse. The run replans, skips what exists (overwrite "
        "recomputes) and refuses a case that fits neither streaming nor memory_budget. Returns a job payload. "
        "Next: get_job_status(wait=True), inspect_dataset on the output."
    ),
    "initialize_session": (
        "Create or reset the current session workspace, optionally seeded from an example template "
        "(read_file('templates://list') lists them; include_support_files=True copies its local .py). DESTRUCTIVE with overwrite=True: deletes Checkpoints/ "
        "and Predictions/ too; use session(action='create') for a fresh name instead. Next: write_workflow_config."
    ),
    "session": (
        "Manage session workspaces: action 'list' (says whether a host pinned the session); 'create' (name; switches to it; from_example seeds it in the same call, else the workspace is empty until initialize_session); 'switch' (name); 'delete' (the "
        "current one; force cancels its jobs); 'import' (adopt an on-disk KonfAI experiment from source_dir: its "
        "configs, code and outputs are copied, its Dataset is linked). create, switch and delete are refused while "
        "a job runs or when a host UI pinned the session. Next: initialize_session, summarize_session."
    ),
    "write_session_file": (
        "Write one support file into the current session (Model.py, Loss.py, a transform, a manifest). Not "
        "validated. Next: inspect_object_signature, check_config."
    ),
    "summarize_session": (
        "One compact snapshot of the current session: readiness, jobs, metric summaries, and on request the "
        "leaderboard, a log tail and a config validation. Next: check_config or a run_* tool."
    ),
    "get_job_status": (
        "The state of one job (job_id) or of every job of the session (no job_id). wait=True blocks until the job "
        "ends or timeout_s expires (timed_out=true then, not an error). The payload names next_actions and the "
        "job's log resource."
    ),
    "cancel_job": (
        "Stop a running job: requests cancellation and waits briefly for a clean shutdown. Artifacts are kept."
    ),
    "read_job_log": (
        "A job's console or runtime log: the last max_lines, or the lines matching a regex, to find the "
        "traceback. Next: check_config then the matching run_* tool, or cancel_job."
    ),
    "read_live_metrics": (
        "Parsed runtime metrics of a running or finished training, prediction or evaluation (latest snapshot, recent entries, per-stage "
        "summaries) instead of raw log lines. Does not block."
    ),
    "control_training": (
        "Steer a RUNNING training without restarting it. lr, it_validation, stop_after_epoch and set_parameters "
        "(add, remove, weigh or retune a loss by its config path) are requests the trainer answers at its next "
        "iteration (within 20 on several GPUs). Each change is written in the run's config with who sent it and when "
        "(Interventions), and a resume makes it again; validate_now=True runs a validation pass at the next "
        "iteration. With nothing to change, reads what the run is set to now (settings: config path -> value) and the "
        "answers: who sent each request, what it changed and at which iteration, a refusal, or the request still "
        "waiting. "
        "POSIX, local jobs."
    ),
    "get_run_metrics": (
        "Full evaluation metrics (per-case values and aggregates) of one run or app trial, from "
        "Evaluations/<run>/Metric_<split>.json. Does not rerun evaluation."
    ),
    "compare_runs": (
        "Two runs metric by metric on aligned cases: means, per-case deltas, a direction-aware winner (loss-like "
        "metrics count lower as better). Reads their Metric_<split>.json."
    ),
    "leaderboard": (
        "Ranked metrics across the session's completed runs, one metric and split, direction-aware, with the "
        "available metrics and splits. Next: get_run_metrics, compare_runs."
    ),
    "read_training_curves": (
        "A run's training curves (scalars over iterations) from its TensorBoard event files, downsampled to "
        "max_points. Needs the tensorboard package."
    ),
    "export_run_record": (
        "The reproducibility record of one run in one payload: the job manifest (command, devices, environment "
        "with package versions), the config as launched and as resolved, every split's metrics "
        "and a log tail."
    ),
    "diff_run_configs": (
        "Unified diff of the configs of two runs. A side named by a job reads its immutable launch-time "
        "snapshot; a side named by a run reads the config its run directory holds, which a run no job of this "
        "server launched has too."
    ),
    "delete_run": (
        "Delete one run's outputs of a kind (train: its Statistics and Checkpoints; prediction, evaluation, "
        "uncertainty: its folder; transform: its plan and log only), jailed to the session. Never a config or "
        "the dataset. Refused while a job of the session runs."
    ),
    "run_train": (
        "Launch a training job from the session Config.yml (after check_config). Omitting gpu trains on CPU. "
        "Returns a job payload, or a blocker payload naming what is missing. Next: read_live_metrics, "
        "get_job_status(wait=True)."
    ),
    "run_resume": (
        "Resume a training from a checkpoint (model, optimizer, scheduler and counters restored), or warm-start "
        "a fine-tune with weights_only=True (weights only; prefer fine_tune_app for an app used as published). "
        "Resumes the newest checkpoint of the configured run and trains up to the live config's epochs. Returns "
        "a job payload or a blocker."
    ),
    "run_batch": (
        "Run several training configs sequentially server-side (a sweep, fold training), blocking until the batch "
        "ends, with per-run outcomes. Each config needs a distinct train_name. Next: leaderboard, compare_runs."
    ),
    "run_prediction": (
        "Launch a prediction job from the session Prediction.yml with a checkpoint of the session (models picks "
        "which). Returns a job payload or a blocker. Next: get_job_status(wait=True)."
    ),
    "run_evaluation": (
        "Launch an evaluation job from the session Evaluation.yml on existing predictions. Returns a job payload "
        "or a blocker. Next: get_job_status(wait=True), leaderboard."
    ),
    "list_apps": (
        "Published KonfAI apps from the catalogue (shipped, workspace file, KONFAI_MCP_APP_CATALOG), HuggingFace "
        "repos expanded. Use first when the user wants a result from an existing model: an app can do any task, "
        "judge the fit from its description. Imports nothing. Next: describe_app, else design_config_strategy."
    ),
    "describe_app": (
        "One app's manifest: description, input and output modalities, inference, evaluation and uncertainty "
        "capabilities, checkpoints, terminology. parameters=True adds its tunable model parameters with their "
        "constraints (imports the app's code in an isolated subprocess). Next: "
        "run_app, fine_tune_app, fetch_app."
    ),
    "run_app": (
        "Run a published app as published on the user's data: action infer, evaluate (the app's own "
        "Evaluation.yml against gt), uncertainty, or pipeline (all three). A registration app runs through "
        'impact-reg-konfai (one of 2-D images only, "dimensions": [2] in its app.json, runs as any app): inputs '
        "[[fixed...], [moving...]] plus optional masks; outputs <output>/P000/Transform.h5 "
        "(fixed point to moving point, mm) and P000/Moved on the fixed grid; score it with "
        "run_registration_evaluate. set_parameters takes tunables by name or by full dotted config path. Imports "
        "the app's code and installs its requirements: an app of a catalogue source runs as is, any other needs "
        "allow_untrusted_code=True. Local and HuggingFace apps only. Next: get_job_status(wait=True)."
    ),
    "fine_tune_app": (
        "Fine-tune a published app's checkpoint on the user's dataset without authoring a config (epochs, "
        "it_validation, lr, batch_size as parameters; set_parameters for the model's tunables), as a tracked job "
        "that writes a runnable app bundle to output. The bundle joins the catalogue. An app outside the "
        "catalogue needs allow_untrusted_code=True. Next: get_job_status(wait=True), then run_app on the bundle."
    ),
    "fetch_app": (
        "Bring a published app into the session. Without path: import it as a normal experiment (configs, code "
        "and checkpoints copied, requirements installed) for config surgery, custom losses or "
        "run_resume(weights_only=True); an app outside the catalogue needs allow_untrusted_code=True. With path: "
        "export it as a local editable bundle there, set_parameters baked in, no code import. Refuses to replace a "
        "file, of the session or of the folder, unless overwrite=True. Local and HuggingFace apps only."
    ),
    "package_app_from_session": (
        "Package a model trained in this session into a runnable app bundle (app.json, config, checkpoint, "
        "optional Model.py, requirements, support_files, ONNX export) that describe_app and run_app consume. "
        "The bundle joins the catalogue. Does not upload."
    ),
    "app_sources": (
        "Edit the workspace app catalogue that list_apps merges: action 'add' persists an app path or HuggingFace "
        "repo across sessions, 'remove' drops it. The apps of a source run their code with no further question, so "
        "'add' takes allow_untrusted_code=True, once the user accepts it. Does not validate the reference: "
        "describe_app does."
    ),
    "run_registration_evaluate": (
        "Score a registration against what the pair has: labels (Dice), landmarks (TRE in mm, fixed points "
        "pushed through the transform), same-modality images (MAE), and a field's folded-pixel fraction. Pass "
        "the ORIGINAL moving data: the transform warps it. Every list holds one path per case, paired by order "
        "(or a single path reused for every case). Run with and without transforms to report the gain. "
        "A tracked impact-reg-konfai job, no trust gate; Evaluation_summary.json holds the aggregates."
    ),
    "run_scout_inspection": (
        "Have KonfAI Scout inspect one result visually (segmentation, registration or synthesis): a vision model "
        "looks at slices, zooms and overlays, measures regions with KonfAI Eval and reports localised defects "
        "with evidence, as a tracked job under Scout/<name>, a name with no report yet. Images reach a cloud model "
        "only with allow_cloud_images=True; provider='scout' is Scout's own model on a GPU of this machine. Next: "
        "get_job_status(wait=True), read_scout_report."
    ),
    "read_scout_report": (
        "A finished Scout inspection by name: verdict, observations (kind, defect, severity, confidence, box in "
        "mm, cited views and measurements), each measurement's values, each view's plane, place and image path, "
        "usage, budget; no image bytes. report_json holds the rest. Without name: the session's inspections "
        "listed."
    ),
    "fidopt_catalog": (
        "FidOpt's benchmark catalogue, read through fidopt catalog. Up to 100 matching datasets: one line each (task, "
        "anatomy, modalities, cases) and the methods, described when a single task is in play, by name otherwise. "
        "More, as with no filter: how many datasets each task and anatomy holds and each task's method names; "
        "task= and anatomy= narrow it. dataset=<name>: that dataset's descriptor (cases, truth, labels, license; a "
        "list past 30 entries is cut and counted) and its task's method names. corpus lists the datasets that have "
        "cases here (FIDOPT_DATA); a derived dataset reads its source's. Downloads no case. Next: fidopt_table, "
        "fidopt_run."
    ),
    "fidopt_table": (
        "A FidOpt dataset's board (fidopt table --json): one line per method and machine, published scores and "
        "local rows."
    ),
    "fidopt_run": (
        "Launch one FidOpt operation as a tracked job: check or run a method on a dataset's cases (only the "
        "operations KONFAI_MCP_FIDOPT_ALLOWED permits); scout='PROVIDER[:MODEL]' adds Scout's inspection of the "
        "scored outputs. A method fidopt_catalog does not list needs allow_untrusted_code=True. Next: "
        "get_job_status(wait=True), fidopt_table."
    ),
}

SOLVE_TASK_PROMPT = (
    "You are routing a KonfAI request. The user arrives with a dataset and a goal; choose the "
    "cheapest path that genuinely meets it, considering these options in order:\n\n"
    "Goal: {task}\n"
    "Dataset summary:\n{dataset_summary}\n\n"
    "1. USE AN EXISTING APP (no training). Call list_apps, then describe_app on each plausible "
    "candidate. Judge fit from the app's own description first, confirmed by its declared "
    "inputs/outputs. If one clearly does the job, run it with run_app (action infer, or pipeline to "
    "also score it): done. Use fetch_app instead only when the app must be MODIFIED before running.\n"
    "2. FINE-TUNE FROM AN APP. If no app is usable as-is but one is a close starting point, train "
    "from it with fine_tune_app on the user's dataset, producing a bundle you can then run.\n"
    "3. TRAIN FROM A BLANK SLATE. If no app is a useful starting point, author a config from scratch "
    "via design_config_strategy and the train loop.\n\n"
    "Prefer the earliest option that truly fits: do not train when an app already solves it, and do "
    "not start from scratch when a related app can be fine-tuned. Ask the smallest necessary "
    "clarifying question only when the choice is genuinely ambiguous. Do not invent the task; the "
    "user must specify it."
)

CLARIFY_TASK_AND_GROUPS_PROMPT = (
    "You are preparing a KonfAI workflow.\n\n"
    "Requested task: {task}\n"
    "Dataset summary:\n{dataset_summary}\n\n"
    "Ask no clarifying questions if the task, group roles, workflows, and split are already clear.\n"
    "Ask only the minimum clarifying questions needed when uncertainty would change "
    "the config, split, or workflow.\n"
    "Focus on identifying:\n"
    "- which groups are model inputs\n"
    "- which groups are supervision targets\n"
    "- which groups are support-only (masking, preprocessing, evaluation)\n"
    "- which workflows are intended now: train, prediction, evaluation\n"
    "- whether multiple dataset roots/cohorts should be merged or assigned different roles\n"
    "Do not invent the task; the user must specify it."
)

PLAN_CONFIG_STRATEGY_PROMPT = (
    "Design a KonfAI config-writing strategy.\n\n"
    "Task: {task}\n"
    "Modeling intent: {modeling_intent}\n"
    "Dataset summary:\n{dataset_summary}\n\n"
    "If the task, group roles, workflows, and split are already clear, proceed without "
    "asking questions.\n"
    "If something remains ambiguous and would materially change the config, state the "
    "smallest necessary clarifying question first.\n"
    "Use guide://config-design first, then the template resources only if needed.\n"
    "Explain the likely consequences for patch_size, extend_slice, dataset groups, "
    "and output definitions, but do not hardcode a final answer without reasoning."
)

DEBUG_CONFIG_WARNING_PROMPT = (
    "You are debugging a KonfAI config.\n\n"
    "Warnings:\n{warning_summary}\n\n"
    "Config summary:\n{config_summary}\n\n"
    "Explain what these warnings mean, what assumptions may be wrong, and what to check next "
    "before editing the YAML. Prefer reasoning from docs/resources over hardcoded rules."
)
