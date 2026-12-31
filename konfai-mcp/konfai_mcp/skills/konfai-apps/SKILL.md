---
name: konfai-apps
description: >-
  Get a result from a published KonfAI model through the konfai-mcp server, without training: segment a CT, CBCT or
  MR volume (TotalSegmentator, MRSegmentator, IMPACT-Seg), synthesise a CT from an MR or a CBCT (TotalSynth), score
  the result against a reference, map its uncertainty, fine-tune the model on the user's dataset, or package a
  trained session as an app. Use when the user wants a segmentation, a synthetic CT or any prediction from an
  existing model, asks which model fits their images, or wants to adapt a published model to their data. Triggers:
  "segment this CT", "which organs can you segment", "make a synthetic CT", "run TotalSegmentator", "is there a
  model for", "fine-tune this model on my data", "package my model as an app".
---

# Getting a result from a published app

An app is a published model with its config, code and weights. Running one takes minutes; training takes a dataset
and hours. Look for an app before training anything. Tool names are bare here; a client may prefix them.

## The loop

1. **Find.** `list_apps(include_summary=True)`: every app with its task, inputs and outputs. It imports nothing.
   An app's `ref` is `repo:app`, as the list prints it; a repository alone is refused.
2. **Choose from the manifest, not the name.** `describe_app(ref)` gives the modalities the model was trained on,
   what it outputs, its held-out scores, and the fields the next calls depend on: `inputs` (the roles, in order,
   and which are required), `checkpoints`, `maximum_tta`, `finetunable`, `presets`, `evaluation_configs`. A `3mm`
   variant trades detail for memory and time. Tell the user which app you chose and why.
3. **An app from the list runs as it is.** `run_app`, `fine_tune_app`, `fetch_app` without `path` and
   `describe_app(parameters=True)` import the app's Python code and install its requirements. The user accepted
   that for every source of the catalogue, so ask nothing. An app from anywhere else is refused: ask the user
   once, then add its source with `app_sources(action="add", ref=..., allow_untrusted_code=True)`. Never set that
   flag on your own.
4. **Run.** `run_app(ref, action="infer", inputs=[...], gpu=[0])` returns a job.
   `inputs` is a list of groups: one inner list per input role, in the order `describe_app` lists them, each
   holding one path per case. The groups pair by position, so they hold the same number of cases.
   - one CT, a one-input app: `[["/data/ct.nii.gz"]]`
   - two cases, a two-input app: `[["/data/a/mr.mha", "/data/b/mr.mha"], ["/data/a/mask.mha", "/data/b/mask.mha"]]`
5. **Wait and read.** `get_job_status(job_id, wait=True)`; only `done` is a result. Its `outputs` names the folder,
   the files, and `cases` (which input each `P000`, `P001` folder came from). On `error`, read the payload's
   `diagnosis`, then `read_job_log(job_id, grep="Error|Traceback")`.
6. **Look before reporting.** `preview_volume(path)` on an output returns a slice with its value range and
   unique values: a constant plane where there should be anatomy is a failed result, whatever the job status
   says. For a real quality check, follow the `konfai-scout` skill.

## Scoring and uncertainty

- **With a reference**: `run_app(ref, action="evaluate", inputs=[[predictions]], gt=[[references]])` runs the
  app's own evaluation. `evaluation_file` picks one of `evaluation_configs` when the app has several; `mask`
  restricts the scored region. The finished job's `outputs.evaluation_summary` holds the aggregates.
- **Uncertainty**: `run_app(action="infer", uncertainty=True)` keeps the stack of every checkpoint and
  augmentation, then `run_app(action="uncertainty", inputs=[[stacks]])` maps where they disagree.
- **All at once**: `action="pipeline"` infers, evaluates when `gt` is given, then maps uncertainty, in one job.

## Quality against cost

- `ensemble`: how many checkpoints are averaged (`0`: all of them); `ensemble_models` names them. Time grows with
  the count.
- `tta`: test-time augmentations, up to the app's `maximum_tta`; unset, the app's own number (`default_tta`).
- Leave `patch_size`, `batch_size` and `max_voxels` unset: KonfAI sizes them from the free memory. Set one only
  after a run failed on memory. To compare two runs of the same app exactly, pass the same `batch_size` to both.
- `gpu=[0]` picks a GPU, `gpu=[]` forces the CPU, `cpu` sets the worker processes.
- `set_parameters={"name": value}` changes a model tunable; `describe_app(ref, parameters=True)` lists them with
  their constraints.
- An app with `presets` runs one as `ref#preset`.

## The app is close but not right

1. Measure first: evaluate the published app on a few of the user's cases that have a reference. That number is
   the baseline every change is compared to.
2. `fine_tune_app(ref, dataset, epochs=..., gpu=[0])` when `finetunable` is true. The
   dataset is a KonfAI dataset (`<root>/<case>/<group>.<ext>`, see the `konfai-dataset` skill). It writes a new
   app bundle and adds it to the catalogue; `run_app` on that bundle's path, then evaluate on the same held-out
   cases as the baseline.
3. For custom losses or config changes, `fetch_app(ref)` copies the app into the
   session as a normal experiment: continue with the `konfai-experiments` skill (`run_prediction`, or
   `run_resume(weights_only=True)` to fine-tune).
4. `fetch_app(ref, path="/some/folder")` exports an editable local bundle instead, importing no code. That
   folder is a new source: add it before running it.

## Publishing a trained session

`package_app_from_session(name, display_name, description)` turns the session's model into a bundle. Check it as a
user would: `describe_app` on its path, then `run_app` on one case. Nothing is uploaded.
`app_sources(action="add", ref=...)` adds a local bundle or a HuggingFace repo to the catalogue `list_apps` reads.

## Limits

- A registration app runs differently (a pair in, a transform out): follow the `konfai-registration` skill.
- Only local and HuggingFace apps run here. An app served by a remote `host:port` server is not driven.
- A launch is refused while another job holds the same GPU; jobs on different GPUs run side by side.
