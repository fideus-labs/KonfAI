---
name: konfai-dataset
description: >-
  Understand and prepare a medical-imaging dataset for KonfAI through the konfai-mcp server: find the dataset root
  and its layout, read its groups, shapes, spacings and intensity ranges, settle which group is the input and
  which the target, rename groups, split cases into cross-validation folds, and batch-process the volumes
  (resample, clip, normalise, convert format, build a template, write augmented copies) with the TRANSFORM
  workflow. Use when the user points at a folder of images, asks what a dataset contains, hits a dataset or group
  mismatch, or needs the data resampled, converted or split before training. Triggers: "look at this dataset",
  "what is in this folder", "prepare my data", "resample the dataset", "convert to OME-Zarr", "make folds",
  "group not found", "the layout is wrong".
---

# Understanding and preparing a dataset

Every other KonfAI workflow starts from a dataset it can read. This skill covers reading one, fixing what does not
fit, and producing a new dataset from it. Tool names are bare here; a client may prefix them.

## The layout KonfAI reads

`<root>/<case>/<group>.<ext>`: one folder per case, one file per group, the same group names in every case
(`CT.mha`, `SEG.mha`). A group is one kind of volume: a modality, a segmentation, a mask.

## Reading a dataset

1. **Unclear path**: `inspect_dataset(dataset_dir, browse=True)` returns a bounded file tree with candidate
   roots. Use it when a folder holds several cohorts or nested levels.
2. **Structure**: `inspect_dataset(dataset_dir, include_stats=False)` is fast: the groups with their case
   counts, `layout_hint`, and `case_layouts` (which files the cases hold, so a case that lacks a group shows).
3. **Content**: `inspect_dataset(dataset_dir)` adds sampled shapes (channel-first), spacings and intensity
   statistics. `groups=["CT"]` focuses the statistics on one group when you need its range to choose a
   normalisation.
4. **Sidecars**: `read_file(path)` with an absolute path reads a CSV, a JSON, a case list or an image header.
5. **A look**: `preview_volume(path)` shows one slice with its value range.

Read `layout_hint` before anything else. A flat folder (one file per case) or an inverted one
(`<group>/<case>.<ext>`) is not a dataset KonfAI reads, and no tool here rebuilds it: tell the user, or build the
layout with one folder per case if you have a shell (symbolic links are enough).

## Roles are the user's call

Whether a group is the input, the target or a support mask cannot be read off its name: `SEG` may be the target of
one task and the input of another. State what you found and settle the roles with the user before any config is
written. `design_config_strategy(task, dataset_dir, group_roles={"CT": "input", "SEG": "target"})` then turns
them into a plan (the `konfai-experiments` skill continues from there).

## Fixing names and splitting

- **Group names that do not match the config**: `prepare_dataset_aliases(dataset_dir, rename_map={"IMG": "CT"})`
  copies the files under the new names; `mode="symlink"` links instead. `mode="move"` renames in place and is
  refused without `allow_destructive=True`: get the user's agreement first. Run `inspect_dataset` again after.
- **Cross-validation**: `generate_folds(dataset_dir, k=5)` writes one case list per fold into the session and
  returns, for each fold, the `subset` value of its training config and of its prediction and evaluation
  configs. It splits case folders: when one patient has several cases, check they land in the same fold.

## Producing a dataset: the TRANSFORM workflow

TRANSFORM reads a dataset, runs a chain of transforms on each case and writes the result where the chain says.
Resampling to one spacing, clipping, normalising, changing the storage format, building a template from a cohort
and writing augmented copies are all chains.

1. `initialize_session(from_example="Transform", workflows=["transform"])` seeds a working `Transform.yml`.
2. Resolve every stage before writing it: `list_components(kind="transform")`, then
   `inspect_object_signature(classpath)`. `describe_config_schema(workflow="transform")` gives the config's keys.
3. `write_workflow_config(workflow="transform", content=...)` and fix every line of `schema_errors`. A chain ends
   with a `Write` stage naming the destination.
4. **Plan first, always**: `run_transform(dry_run=True)`. It gives each case a verdict and writes none of the
   result:
   - `STREAM`: read and written region by region, the expected case.
   - `LOAD`: the format cannot be read by region and the case fits the budget, so it is read once.
   - `WHOLE-VOLUME`: a stage needs the whole volume; the plan names that stage.
   - `SKIP`: the output already exists.
   - `REFUSED`: the case fits neither route within the memory budget; `over_budget` lists those cases.
   `verdict_counts` gives the totals and `needs_attention` the cases that do not stream, with the reason.
   Change the stage the plan names, or raise `memory_budget`, until nothing is refused.
5. `run_transform(cpu=4)`, then `get_job_status(job_id, wait=True)`. The finished job's `outputs` says where the
   data landed. A second run skips what exists, so an interrupted run resumes; `overwrite=True` recomputes.
6. `inspect_dataset` on the output, and `preview_volume` on one case, before training on it.

## Rules

- The data a TRANSFORM writes lands in the user's own tree, wherever `Write` points, not in the session. Confirm
  the destination with the user before the first real run.
- Never preprocess a group differently for training and for prediction. A normalisation or a mask that differs
  between the two configs is silent: the run succeeds and the output is wrong.
- Geometry is `(x, y, z)` for spacing, origin and direction; arrays are channel-first `[C, (Z), Y, X]`.
- A chain that changes the geometry of an image must be applied the same way to its segmentation or mask.
  `Resample` interpolates a label dtype (`uint8`, `int64`, `bool`) by nearest neighbour on its own; a
  segmentation stored as float needs `interpolation: nearest`.
