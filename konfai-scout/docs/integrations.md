# Integrations

Scout works alone: `konfai-scout inspect` with a case given by roles. The rest of the ecosystem calls it; Scout
calls only KonfAI Eval.

```
FidOpt ──scores with──▶ KonfAI Eval ◀──measures regions with── Scout
  │ optionally                                                    ▲
  └─────────────────── inspects a case with ──────────────────────┘
konfai-mcp ── exposes ── Scout (run_scout_inspection, read_scout_report)
           ── exposes ── a FidOpt adapter (fidopt_catalog,
                                            fidopt_table, fidopt_run)
konfai-studio ── drives konfai-mcp ── Scout panel: launch, follow the job, read the report, go to a region
konfai-apps ── inspects a result of an app with ── Scout (`konfai-apps inspect`, beside eval and uncertainty)
```

## KonfAI Eval

`konfai_scout.evaluation`:

- `load_prior(reports, case)` reads a KonfAI `Metric_*.json` and keeps the case's values. The model sees them only
  with `--no-blind`.
- `RegionEvaluator.measure(box)` crops the case's groups to the box, geometry kept, and calls `konfai.evaluate` with
  KonfAI's criteria by name. The criteria per kind are in `DEFAULT_CRITERIA`. Replace them through
  `ScoutConfig.criteria`, to set a tolerance or a dynamic range for instance.
- `DEFAULT_THRESHOLDS` says when a measured value is an error (Dice below 0.8, TRE above 3 mm, a folded field...).
  `ScoutConfig.thresholds` sets one for a criterion whose scale is the data's (MAE in HU). A confirmed error rests
  on such a value, and Scout measures every flagged box itself the same way.
- A registration is measured through its field. The moving labels and image are warped once with ITK's reading of
  the field (`x` matches `x + u(x)`), the fixed landmarks are carried the same way, and KonfAI scores Dice, MAE and
  TRE on the crop. The field's own statistics (Jacobian folding, minimum and log-std, bending energy, displacement
  lengths) need no reference.

Beyond the criteria, Scout reuses `konfai.data.geometry` (grids, world boxes, the affine of a voxel),
`konfai.utils.dataset` (the staged layout konfai-apps uses, region reads through every backend, landmarks),
`konfai.transform` with `Resample` and `TransformPoints` for the warped moving data and the carried landmarks, and
`konfai.utils.ITK.field_jacobian_determinant` for the Jacobian view. The Python API accepts the `None` target
KonfAI's configs use for a measure of the output alone.

## konfai-apps

`konfai-apps inspect APP` is the third check of an app's result, beside `eval` (its metrics against a reference)
and `uncertainty`. `KonfAIApp.inspect` builds the case from what the app declares and hands it to Scout.

- `-i` takes what the app read, in its order, then what it wrote. `--gt` takes its reference, when there is one (a
  registration's two label maps and its two landmark files), and `--mask` the region the scores are restricted to.
  `konfai_scout.case.run_roles` reads them as Scout's roles: the first input and the result of a segmentation or a
  synthesis, the first two inputs and the field (or the transform file) of a registration. An input past those (a
  mask) is left out. Several files to each flag are several cases, paired by position.
- The app's `app.json` says the rest: its `task` (an app of another task is refused) and its `terminology`, the
  names of a segmentation's labels (`--labels 1=liver,2=spleen` names them otherwise: a benchmark's own ids).
  An app ships nothing for Scout.
- `--provider` is who reads, any provider of Scout: `scout` by default, its own model on the machine. A cloud model
  is sent views of the case only under `--allow-cloud-images`.
- The output is one report per case, `<output>/P000/report.md` and `report.json`, with the views it looked at.
- On a konfai-apps server (`--host`), the inspection reads with what stays on the server: `scout`, on its GPU, or
  `mock`. A cloud model reads from the user's machine, under the user's login.

`konfai-apps pipeline APP -i ... --gt ... --inspect PROVIDER` ends with the same inspection of what it predicted
(`Inspections/` beside `Predictions/` and `Evaluations/`). A registration is inspected without a reference and without
a mask there, because its `--gt` is what its evaluation file reads. To give Scout its label maps, its landmarks and
its mask, use `konfai-apps inspect`.

3D Slicer's *Inspect* tab runs `konfai-apps inspect` on the app's result, on the machine or on a konfai-apps server.
It exports a segmentation through the app's terminology (a color table of its label values), so that the segments
reach Scout under the app's values whatever their order in the scene.

## konfai-mcp

The Scout tools and the FidOpt tools are in `konfai_mcp/server_scout.py`:

- `run_scout_inspection(task, inputs, ...)`: a tracked job running `konfai-scout inspect` on a case JSON written
  under the session (`Scout/<name>/`). `allow_cloud_images` must be passed to use a cloud provider.
- `read_scout_report(name)`: the report's summary and observations (no image). `read_scout_report()` lists the
  session's inspections.
- `fidopt_catalog`, `fidopt_table`: read-only, through FidOpt's own CLI and Python (`KONFAI_MCP_FIDOPT` names the
  `fidopt` executable).
- `fidopt_run(method, dataset, cases, scout)`: `fidopt run` as a tracked job, allowed only for the operations
  listed in `KONFAI_MCP_FIDOPT_ALLOWED` (default: `check`).

## konfai-studio

The *Scout* tab of Studio's right panel lists the session's reports and their observations. *Go to* loads the
case's image in the viewer and puts the crosshair at the observation's centre. Progress is the job stream Studio
already shows. The server routes are `/api/scout/reports`, `/api/scout/report` and `/api/scout/evidence`.

## FidOpt

`fidopt run METHOD DATASET --scout PROVIDER[:MODEL] [--scout-mode fixed|active] [--scout-allow-cloud]` inspects the
cases a run scored, and `fidopt tune` takes the same flags. After the rows are scored, each case is staged (the
images as `.mha`, the field, the truth the dataset gives) and inspected. The reports land beside the rows under
`results/<machine>/<method>/<dataset>.scout/<case>/` with a `summary.json`. The rows and the published scores do
not change: the reports are a complementary evaluation. Images of a test case leave the machine only under
`--scout-allow-cloud`, and `fidopt publish` never sends a report.

An agent that must not identify a case reads an export, never the report itself:

```bash
konfai-scout export results/<machine>/<method>/<dataset>.scout/<case> --level counts --out <case>.counts.json
```

`--level regions` adds the observations' boxes, defects, severities and measured values; `counts` keeps the verdict
and the counts by kind, defect and severity only (`docs/report.md`).
