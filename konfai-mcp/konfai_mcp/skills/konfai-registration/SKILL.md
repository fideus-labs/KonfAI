---
name: konfai-registration
description: >-
  Register a pair of medical images through the konfai-mcp server with the IMPACT-Reg apps (elastix, FireANTs,
  ConvexAdam): choose a preset from the modalities, run it, measure the result against labels, landmarks or images,
  and tune it when it falls short. Use when the user wants to align two images (MR to CT, CBCT to CT, two time
  points, two patients), needs a transform or a displacement field, asks whether a registration is good, or wants
  to compare registration methods. Triggers: "register these images", "align the MR to the CT", "CBCT to CT",
  "which registration preset", "the registration is off", "evaluate this registration", "TRE", "displacement
  field".
---

# Registering a pair of images

Registration runs published apps, one per engine, each with several presets (complete recipes). Work from a
preset and change it only where a measurement says so. Tool names are bare here; a client may prefix them.

## The loop

1. **Look at the pair.** Modalities, voxel sizes, fields of view, how far apart the images start, and what exists
   to measure with: segmentations of both images, landmarks, or the same modality on both sides.
   `preview_volume(path)` shows one slice of each.
2. **Pick a preset** from the table below. `describe_app(ref)` lists an app's `presets` with what each one does.
   A preset is addressed as `app#preset`, for example `VBoussot/ImpactReg:Elastix#rigid`.
3. **Measure the starting point**: `run_registration_evaluate` without `transforms` scores the pair as it is.
4. **Register**: `run_app(ref, action="infer", inputs=[[fixed], [moving]], gpu=[0])`, then
   `get_job_status(job_id, wait=True)`. An app from outside the catalogue is refused: see the `konfai-apps` skill.
5. **Measure the result**: the same `run_registration_evaluate` call, now with `transforms`. Report both numbers:
   a result means nothing without the starting point.
6. **Tune one thing at a time**, measure again, keep what helps (see *Tuning*).

## Inputs and outputs

- `inputs` holds 2 to 4 groups, in this order: the fixed images, the moving images, then optionally the fixed
  masks and the moving masks. Each group lists one path per pair: `[["/d/ct.mha"], ["/d/mr.mha"]]`, with a fixed
  mask `[["/d/ct.mha"], ["/d/mr.mha"], ["/d/ct_body.mha"]]`. The `mask` parameter is for scoring, not for this.
- Each pair gets a folder `P000`, `P001`, ... in the job's output: `Transform.h5` and `Moved` (the moving image on
  the fixed grid). The finished job's `outputs.cases` says which pair each folder is.
- `Transform.h5` maps a point of the **fixed** image to its partner in the **moving** image, in millimetres. The
  moved image is the moving image resampled through it. There is no inverse: for the other direction, register
  the other way round.
- `ensemble`, `ensemble_models`, `batch_size`, `patch_size` and `uncertainty` do not apply to a registration app
  and are refused. So is `run_app(action="evaluate")`: use `run_registration_evaluate`.

## Choosing a preset

| Pair | Start with | Then |
|---|---|---|
| any pair that starts far apart | `Elastix#rigid` (seconds, CPU) | a deformable preset: each has its own rigid or affine stage |
| same modality (CT/CT, MR/MR) | `ConvexAdam#composite`, or `FireANTs#syn` for brains | `FireANTs#anatomix` (slower, often better); `Elastix#rigid_bspline` on a CPU |
| MR/CT | `Elastix#impact_static`, with a body mask on the CT | `FireANTs#impact_mrct`; `ConvexAdam#impact_mrct` on the abdomen |
| CT/CBCT | `FireANTs#syn` | `FireANTs#impact`; `ConvexAdam#impact_cbct` (half a minute) |
| microscopy, non-medical | `FireANTs#syn` | `ConvexAdam#composite`, `Elastix#rigid_bspline` |

The three apps are `VBoussot/ImpactReg:Elastix`, `VBoussot/ImpactReg:FireANTs` and `VBoussot/ImpactReg:ConvexAdam`.

- Across modalities, grey values do not correspond: `FireANTs#syn` compares intensities and is the wrong tool for
  MR/CT. The `impact` presets compare the features of a segmentation network instead. Those networks were trained
  on human CT and MR: do not use them on microscopy.
- Give the fixed image a body mask whenever it shows what the other image does not: a table, a head rest, a wider
  field of view. A deformable stage otherwise pulls the moving image onto them. ConvexAdam ignores masks. When the
  user has no mask, a body segmentation from an app is one way to get it (the `konfai-apps` skill).
- elastix samples its metric at random: one run can land far from another on a hard pair. Compare presets over
  several pairs, not one run.

## Measuring

`run_registration_evaluate(transforms=[...], ...)` scores with what the pair has. Give at least one of:

- `fixed_seg` and `moving_seg`: Dice per label.
- `fixed_landmarks` and `moving_landmarks`: target registration error in millimetres.
- `fixed_images` and `moving_images`: mean absolute error, meaningful for the same modality only.

Pass the **original** moving data: the tool applies the transform itself. Every list holds one path per pair, in
the same order. A deformable result also reports the fraction of folded voxels: a field that folds is not
anatomically possible, whatever its Dice. The finished job's `outputs.evaluation_summary` holds the aggregates.

For a visual check of where a registration fails, follow the `konfai-scout` skill
(`inputs={"fixed": ..., "moving": ..., "transform": ".../P000/Transform.h5"}`).

## Tuning

`set_parameters={"name": value}` changes a preset's parameter; `describe_app(ref, parameters=True)` lists the
names. In this order:

1. **Starts far apart**: make sure a rigid stage runs first (every shipped deformable preset has one).
2. **Globally right, locally off**: more deformable iterations.
3. **Folding or noise**: more regularisation, or a coarser final grid.
4. **Pulled by irrelevant structures**: a mask.
5. **Across modalities and still off**: change the preset's features, not its optimiser.

## Large images

Never downsample a large pair to make it fit. The run plans itself from the free memory: whole, by tiles, or
sampled at native resolution. `max_voxels` moves the size above which it stops registering whole.
