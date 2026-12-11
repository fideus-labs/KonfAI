---
name: konfai-scout
description: >-
  Inspect one segmentation, registration or synthesis result visually with KonfAI Scout through the konfai-mcp
  server: a vision model looks at slices, zooms and overlays, measures regions, and reports where the result is
  wrong, how badly, and on what evidence, with or without a reference. Use when the user asks whether a result is
  good, wants a quality check before using a prediction, wants to know where a model fails rather than a single
  score, or has no ground truth to measure against. Triggers: "is this segmentation good", "check this result",
  "quality control", "where does the model fail", "inspect this registration", "QA this synthetic CT", "Scout".
---

# Inspecting a result with KonfAI Scout

A metric says how far a result is from a reference. It does not say where or why, and without a reference it says
nothing. Scout looks at one case as a person would at a viewer, measures the regions it doubts, and writes each
defect with its place, its severity and the evidence. Tool names are bare here; a client may prefix them.

## Which check for which question

- **A quick look**: `preview_volume(path)` shows one slice with its value range. Enough to catch an empty or
  constant output.
- **Many cases with references**: measure first (`run_app(action="evaluate")`, `run_evaluation`,
  `run_registration_evaluate`), then inspect the worst case and a typical one. One inspection reads one case.
- **No reference, or a score that needs explaining**: Scout.

## The loop

1. **Settle privacy with the user first.** Scout sends images of the case to a vision model. With a cloud provider
   (`anthropic`, `openai`, `claude-code`, `codex`) the inspection is refused unless `allow_cloud_images=True`. That
   decision is the user's: say which provider would receive images of which case, and wait for the answer. Never
   set it on your own. Two readers send nothing out and need no such agreement: KonfAI Scout's own model
   (`provider="scout"`, `gpu=[0]`: served on this machine by `vllm`, on a GPU of 24 GB, at the standard depth
   only), and a model served on the user's machine or network (`provider="openai"`, `base_url=...`,
   `local_provider=True`).
2. **Launch**: `run_scout_inspection(task, inputs={...}, labels={...}, notes="...", depth="standard")`. The
   paths by role, required ones in bold:
   - `segmentation`: **`image`**, **`prediction`**, `truth`, `mask`
   - `registration`: **`fixed`**, **`moving`**, and **`transform`** (an ITK transform file, such as a registration
     app's `Transform.h5`) or **`field`** (a displacement image in millimetres on the fixed grid); then
     `fixed_labels`, `moving_labels`, `warped_labels`, `fixed_landmarks`, `moving_landmarks`, `fixed_mask`
   - `synthesis`: **`source`**, **`synthetic`**, `target`, `mask`
3. **Wait**: `get_job_status(job_id, wait=True)`. An inspection takes minutes.
4. **Read**: `read_scout_report(name)`. Without `name` it lists the session's inspections. `report_md` is the
   path of the report written for a person, with the images of each finding beside it; `report_json` is the full
   record.

## What to give it

- `labels={"1": "liver", "2": "spleen"}` names each label value. Without a reference the name is what Scout
  judges the label against, so say what it holds: `"liver without its vessels"`.
- `notes`: the modality, the dataset, the method that produced the result.
- A reference when one exists (`truth`, `target`, labels or landmarks of a registration): disagreements are then
  measured, and an error can be confirmed. Without one, every finding stays a suspicion.
- `evaluation=[...]`: the `Metric_*.json` files already computed for this case. Scout starts from them.

## Reading the report

- **Verdict** (`conclusion.verdict`): `acceptable`, `defective` or `insufficient_evidence`. It is `defective`
  exactly when an error of severity major or critical is noted with a confidence of 0.5 or more.
  `insufficient_evidence` is not a pass.
- **Observations**, each with a kind, a defect, a severity (minor, moderate, major, critical), a confidence, a box
  in millimetres, and the views and measurements it cites. Three kinds, never to be confused:
  - `measured_property`: a number measured on the case, reported as is.
  - `suspected_error`: something that looks wrong in a view, not established by a measurement.
  - `confirmed_error`: a measured value past its threshold (Dice or surface Dice below 0.8, HD95 above 5 mm, ASSD
    above 2 mm, TRE above 3 mm, any folded voxel). MAE, PSNR and SSIM have no default threshold and confirm
    nothing.
- `reference_error` means the result follows the image where the reference does not: a doubt about the reference,
  not a defect of the result.

When you report to the user: the verdict, then each error with where it is, how severe, and whether it is
suspected or confirmed. Do not turn a suspicion into a fact, and do not summarise a `defective` case as "mostly
fine". To show a finding, `preview_volume(path, slice_index=..., axis=...)` at its box.

## Cost

- `depth="quick"` allows about 10 model calls, `"standard"` 25, `"deep"` 40 plus a blind second reading of each
  error. Use `quick` to triage, `deep` on a case that matters.
- `max_usd` stops an inspection at a cost.
- `provider="mock"` runs the whole loop with no model at all. It checks the wiring; its report is not a judgement.

Scout is a separate package: when the tool says it is not installed, the fix is `pip install konfai-scout`
beside the server.
