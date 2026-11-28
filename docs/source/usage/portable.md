<!-- SPDX-License-Identifier: Apache-2.0 -->
# Run a KonfAI workflow without Python

`konfai.portable` compiles a TRANSFORM or PREDICTION config into a versioned JSON
program, and `konfai.portable_evaluation` an EVALUATION config. The portable runtime
executes that program on native platforms or in a browser. Python is needed to
compile the config and export the models, but not to execute the compiled program.
Training remains a Python workflow.

This is a source-build feature prepared for 1.9 (state of 2026-09-26). The runtime, KonfAI Edge (crate `konfai-edge`), is
distributed apart from the Python package, with its own README for the build
requirements and the executables. The Python wheel includes `konfai/portable.py`;
it does not contain a native executable, a wasm module, model weights, or the ONNX
export dependencies. Install the `export` extra when compiling a prediction. The
`konfai_edge_transform`, `konfai_edge_prediction` and `konfai_edge_manifest` keys name the
runtime that reads these programs, KonfAI Edge, and carry their version.

| Program | Key | Version | Read by |
| --- | --- | --- | --- |
| TRANSFORM | `konfai_edge_transform` | 4 | KonfAI Edge at 2026-09-26 (unreleased) |
| PREDICTION | `konfai_edge_prediction` | 3 (`checkpoints`) | the same |
| EVALUATION | `konfai_edge_evaluation` | 2 (`checkpoints`) | KonfAI Edge at 2026-10-22 (unreleased) |
| one model's manifest | `konfai_edge_manifest` | 5 (`patch.stride`), 6 with a `GaussianFloat16` blend or a patch combine of the app's extension | KonfAI Edge with `patch.stride` (unreleased) |

A bump on one side is a line in this table and in the runtime's README.

## Compile, inspect, execute

Work in the directory where your config's dataset paths resolve. Compilation
builds the KonfAI workflow first and reports its config errors before producing a
program. **It resolves defaults back into the config file.** Use a copy beside
the original if you need to preserve the authored YAML and its relative paths.

```python
from konfai.portable import compile_transform

compile_transform("Transform.yml", output="transform.json")
```

The runtime's TRANSFORM executable takes the program and the root the dataset
paths resolve against. With `--plan` it prints the plan and writes nothing: each
route is named and priced against the memory budget (`STREAM`, `LOAD`,
`WHOLE-VOLUME`, `REDUCE`, `SKIP`, or `REFUSED`). A whole-volume fallback states
which stage requires it. A refused plan writes no output. `--memory-budget BYTES`
overrides the budget the program carries.

A prediction also needs the checkpoints to export; a model with no parameters
needs none. The compiler writes their ONNX files beside the JSON program. Keep
them together when moving the program. The program's `checkpoints` names, for each
model, the file its weights are read from: the checkpoint as the app publishes it
beside its `app.json` (`best.pt` as `best.safetensors`), or, for a nested app's
model or a criterion's network, `<repo>@<commit>:<path>`, the file of that Hugging
Face repository at the commit the compiler read it at. A model whose module reads the case's
attributes (`accepts_attributes`) runs Python on the case and is refused. So is an
output written by another `name_class` than `OutputDataset`: the runtime assembles
the patches and writes them as `OutputDataset` does.

```python
from konfai.portable import compile_prediction

compile_prediction(
    "Prediction.yml",
    models=["Checkpoints/experiment/best.pt"],
    output="portable/prediction.json",
)
```

The runtime's PREDICTION executable takes the same two arguments and a backend:
ONNX Runtime loads the exported models as they are; a compiled-model backend
imports the architectures at build time and loads the corresponding weights at
run time, so a different architecture needs another build. The runtime's README
names the backends and the features each build enables.

Existing outputs are skipped. Run the same command again to resume, or pass
`--overwrite` to recompute. Dataset roots are resolved against `--root`; outputs
follow the compiled destinations. Inspect those destinations before executing.

The program's format is a JSON Schema, `konfai.portable_schema.program_schema()`,
committed beside the runtime's test fixtures. Every op a step may name, the keys
it may carry and the ones it must, are in that schema: a key outside it is one no
compiler writes, and the runtime refuses it by name rather than reading around it.

## Evaluate

`compile_evaluation` compiles an `Evaluation.yml`. Like a prediction, it builds the
workflow first, so it needs the dataset the config names, and it writes the ONNX of
every network the evaluation runs beside the program: the network of
`SAM_Perceptual` and the model of each nested app (`KonfAIInference`, resolved by
konfai-apps). `IMPACTReg` runs on the networks konfai-impact bakes, so the program
names its network instead.

```python
from konfai.portable_evaluation import compile_evaluation
from konfai_apps.bundle import export_nested_model

compile_evaluation(
    "Evaluation.yml",
    output="portable/evaluation.json",
    nested_exporter=export_nested_model,
)
```

The runtime writes what KonfAI writes: `Evaluations/<name>/Metric_TRAIN.json`, with
the same keys, values and layout, the map of each `DiceSaveMap` and `MAESaveMap`, and
what each `Save` of a group's chain writes. `konfai-edge-program --program
evaluation.json --root .` runs a program; `konfai-edge-apps eval` takes the arguments
of `konfai-apps eval`. A case whose groups are served region by region (`STREAM`) is
scored a slab at a time and its maps are written as they are scored; any other case
is held whole (`LOAD`, or `WHOLE-VOLUME` when a group runs a nested model or a
criterion runs its network on the whole volume, as `IMPACTReg` does).

| Criterion | Portable form |
|---|---|
| `Dice`, `DiceSaveMap` | `dice`: a label map counted exactly, a probability map per channel |
| `MAE`, `MAESaveMap` | `mae`, reduced by `mean` or `sum` |
| `PSNR` | `psnr` |
| `SSIM` | `ssim` |
| `Jaccard`, `VolumeDifference` | `jaccard`, `volume_difference`: each label of the reference, from the counts `dice` makes |
| `HD95`, `ASSD`, `SurfaceDice` | `hd95`, `assd`, `surface_dice` with its `tolerance`: each label's surfaces, in mm |
| `NMI` | `nmi`: its `bins`, each image's over its own range, or over `output_range` or `target_range` where stated |
| `NCC`, `LNCC` | `ncc`; `lncc` with its `kernel` |
| `JacobianFolding`, `JacobianMin`, `JacobianLogStd`, `BendingEnergy`, `Displacement` | `jacobian_folding`, `jacobian_min`, `jacobian_log_std`, `bending_energy`; `displacement` with its `statistic`: a displacement field's own, read with its geometry |
| `TRE` | `tre`, with its `percentile` when it states one: the distance between paired landmarks |
| `Quantile` | `quantile`, with its `q`: the quantile of the output's finite values |
| `PointSpread` | `point_spread`: per landmark, how far the members of an ensemble put it from each other |
| `SpreadCalibration` | `spread_calibration`: the rank correlation between that spread and the error of the members' mean point |
| `PointDistance` | `point_distance` with its `statistic`: the distance between the output's and the target's vectors where both are finite |
| `SAM_Perceptual` | `sam_perceptual`: its network as ONNX, with `L1Loss` on an input of three channels and the metric-tuned weights (`train: false`) |
| `IMPACTReg` | `impact_reg`: konfai-impact's configuration of the criterion, an encoder layer of a TotalSegmentator model normalized by fixed CT statistics (`TS/M291.pt`) on the whole volume (`in_channels: 1` and `shape: [0, 0, 0]`), with an `MSELoss` or `L1Loss` mean, no `distance` and no `pca`; KonfAI Edge scores it under its `impact` feature |
| Any other | Refused by name |

Also refused: a split into `TRAIN` and `VALIDATION`, a `KonfAIInference` run per
channel, with test-time copies or with config overrides, a `Crop` without `handed` after a stage that
moved the grid or the values (as in a transform chain: KonfAI finds the box in the
group as stored, the runtime in the volume it is handed), a stage of the prompts
(`PointsOnGrid`, `DrawPrompts`, a `Crop` with `points` or `onto`: the runtime hands an
evaluation chain the group it prepares, with only a `Resample`'s reference, field store and
stored transforms beside it, looked up in the evaluation's datasets), and an output and a target
on two pixel grids (KonfAI's `Dice` puts a target of another shape on the output's
grid; the runtime does not).

An app's `Uncertainty.yml` (the evaluation `konfai-apps uncertainty` runs on the
inference stack, one channel per member) compiles the same way, with
`compile_uncertainty` writing under `Uncertainties/`. `Variance`, `StandardDeviation`
and `SegmentationDisagreement` fold the stack's members and `Mean` scores the output
alone. The prediction program writes that stack when its output opens
`after_reduction_transforms` with an `InferenceStack`, and records its `members`
(each copy's checkpoint and test-time pass), so a runtime can run a subset of them.

## What the compiler warns about

A refusal is for a chain the two engines would read differently. Where the
difference is known and an author may want it, the compiler warns instead, by
key, as a `KonfAIWarning`:

| Key | What konfai does | What the program does |
|---|---|---|
| `Predictor.autocast: true` | Runs the forward in float16 | The ONNX graph runs in float32 |
| `Resample.precision: fast` | Computes the sampling coordinates in float32 | Computes them in float64; a voxel at a rounding boundary can read its neighbour |
| `Reduce.provenance: true` | Records the operator and the cases folded in the output's header | Writes the geometry alone |
| `OutputDataset.attributes` | Writes the listed entries into the output's header | Writes the geometry alone |
| `channels_last`, `cudnn_benchmark`, `torch_compile`, `gpu_checkpoints`, `data_log`, `check_training_transforms`, `checkpoint_cache_gib`, `Dataset.num_workers`, `pin_memory`, `prefetch_factor`, `persistent_workers` | Change how konfai runs, and nothing it writes | No counterpart; one grouped warning names the keys that left their default |
| A test-time `prob` or `prob_permute` share strictly between 0 and 1 | Draws the copies with torch's generator | Draws them with Python's generator from `manual_seed`: reproducible copies, not konfai's |

Parameters konfai reads that change no value in the compiled context, and so
raise no warning: `inverse` on a TRANSFORM stage (a TRANSFORM never undoes a
stage);
`Rotate.a_min` and `a_max` under `is_quarter: true` (a quarter turn draws from
90, 180 and 270 degrees whatever the bounds); `Write.downsample_method` and
`Save.downsample_method` (they average pyramid levels, and `scale_factors`, which
builds the levels, is refused).

## Coverage

The registry is closed: a stage outside it, a class of your own included, is
refused by name. The tables list every stage konfai ships.

### Transforms

| Transform | Portable form |
|---|---|
| `Argmax` | `argmax`; `dim` must be 0 |
| `Canonical` | `canonical`, onto RAS or the `orientation` it names, onto the nearest axes with `resample: false`; undone after the forward when `inverse` |
| `CaseStatistic` | `case_statistic`, in the chain of a group the model reads past its first: `halo`, and its class's `partial` (float64 `block` `[C, *spatial]` to `[K]`) and `finish` (`total` `[K]` to a 0-d `statistic`) as two float64 graphs beside the model |
| `Clip` | `clip`; a data-dependent bound reads the `mask` group beside the case |
| `Crop` | `crop`, its `source`, `points` and `onto` groups read beside the case; refused after a stage that moves the grid or the values, unless `handed` or to a `shape` |
| `Dilate` | `dilate` in a TRANSFORM chain or on a nested model's group; refused elsewhere in a prediction |
| `DrawPrompts` | `draw_prompts`, its `points` and `previous` groups read beside the case; the runtime computes the ball from its `radius`. In a prediction, in the chain of the first group the model reads: the graph takes every other group with the channels it is stored with |
| `Expand` | The chain's structure: the steps each copy runs, the copies' entry names and the seed |
| `Fill` | `fill` |
| `FlatLabel` | `relabel` |
| `Flatten` | Refused by name |
| `Flip` | `flip`; undone after the forward when `inverse` |
| `Foreign` | Refused by name |
| `Gradient` | `gradient` |
| `HistogramMatching` | `histogram_match`; reads the reference group beside the case |
| `InferenceStack` | The program's reduction, at the head of `after_reduction_transforms` over concatenated copies; refused elsewhere |
| `KeepLargestComponent` | `keep_largest_component` |
| `Magnitude` | `magnitude` |
| `Mask` | `mask` in a TRANSFORM chain; in a prediction, a step over a nested model's group in `before_reduction_transforms`; refused elsewhere |
| `MergeLabels` | The program's `merge_labels` reduction, at the head of `after_reduction_transforms`; refused elsewhere |
| `Norm` | `norm` |
| `Normalize` | `normalize`; undone after the forward when `inverse` |
| `OneHot` | `one_hot`; refused when `inverse` (its inverse is an argmax) |
| `Padding` | `pad`; constant modes only; undone after the forward when `inverse` |
| `Percentage` | `percentage` |
| `Permute` | `permute`; undone after the forward when `inverse` |
| `PointsOnGrid` | `points_on_grid`, its `reference` group read beside the case |
| `Reduce` | The chain's structure: the fold between the steps each case runs and the steps run once |
| `Resample` | `resample` onto a spacing (placed by konfai or by a `grid` rule), a shape or, in a TRANSFORM or an evaluation, a reference image, a NaN `fill` written `"nan"`; undone after the forward when `inverse` |
| `Save` | `save`, naming its destination; in a prediction, no step (see below) |
| `SegmentationDisagreement` | Refused by name |
| `SelectLabel` | `relabel` |
| `Softmax` | `softmax`; `dim` must be 0 |
| `Squeeze` | Refused by name |
| `StandardDeviation` | Refused by name |
| `Standardize` | `standardize`; a measured statistic reads the `mask` group beside the case, or the non-zero voxels with `nonzero`; undone after the forward when `inverse` |
| `Statistics` | No step: it records a fact and alters no value |
| `Sum` | Refused by name |
| `ThresholdLabels` | `threshold_labels`: one uint8 channel |
| `TransformPoints` | `transform_points` in an evaluation: the case's points through its stored transforms, looked up in its datasets |
| `TransformToField` | `transform_to_field` in an evaluation: the case's transform and the fixed image's grid looked up in its datasets |
| `TensorCast` | `cast`; undone after the forward when `inverse`, back to the stored dtype (refused past a reduction) |
| `UnNormalize` | `unnormalize` |
| `Variance` | Refused by name |
| `WorldCoordinates` | `world_coordinates` |
| `Write` | The chain's destination |

### Draws

A prediction's test-time augmentation carries `Flip`, `Permute` and a quarter-turn
`Rotate`, each undone on the copy's output before the reduction; a TRANSFORM
chain carries `Brightness` after an `Expand` marker. Every other draw is refused
by name, in either place.

| Draw | Portable form |
|---|---|
| `Brightness` | `brightness`, after an `Expand`; refused with `groups` |
| `ColorTransform` | Refused by name |
| `Contrast` | Refused by name |
| `ContrastAroundMean` | Refused by name |
| `CutOUT` | Refused by name |
| `Elastix` | Refused by name |
| `EulerTransform` | Refused by name |
| `Flip` | `flip`, with `vector_field` negating the mirrored components |
| `Foreign` | Refused by name |
| `Gamma` | Refused by name |
| `GaussianBlur` | Refused by name |
| `GaussianNoise` | Refused by name |
| `HUE` | Refused by name |
| `LumaFlip` | Refused by name |
| `Noise` | Refused by name |
| `Permute` | `permute`; with `prob_permute: None`, exactly two copies |
| `PlacedDraw` | Refused by name |
| `PlacedMask` | Refused by name |
| `Rotate` | `permute` and `flip` with `is_quarter: true`; free angles refused |
| `Saturation` | Refused by name |
| `Scale` | Refused by name |
| `SimulateLowResolution` | Refused by name |
| `Translate` | Refused by name |

### Reductions

| Reduction | As a `Reduce` operator | As the copies' `reduction` | As the models' `combine` |
|---|---|---|---|
| `Mean` | `mean` | `mean` | `mean`, when no `before_reduction_transforms` runs |
| `Median` | `median` | `median` | Refused with several models |
| `Std` | `std` | Refused | Refused with several models |
| `Vote` | `vote` | `vote` | Refused with several models |
| `Concat` | `concat` | `concat` | `concat`, then an `InferenceStack` or a `MergeLabels` |

konfai combines several models inside the forward, on each batch of patches,
before the overlap blend; a program folds each model's blended output. Only a
mean commutes with the blend. With a `before_reduction_transforms` chain, the
program averages each copy's models and runs the chain on that average, as
konfai does; the copies then fold by the output's `reduction`.

### An app's own classes

An app extends konfai with classes in its `.py` files, named by classpath in its
configs. KonfAI Edge runs the same classes from the app's extension: a
WebAssembly module written against `konfai-edge-ext`, which implements each
class under the same classpath. Pass it as `extension=...` to
`compile_prediction` or `compile_evaluation`: the program names the file, which
is copied beside it.

| Class of the app | In the program | What the extension is handed |
|---|---|---|
| `Transform` whose `patch_locality` is `POINTWISE` | an `extension` step | the volume, and what to undo when the stage is undone |
| `Transform` whose `patch_locality` is `HALO` | an `extension` step carrying its `halo` | a block with its neighbours and its grid |
| `Transform` of any other `patch_locality` (`WHOLE_VOLUME`, `REGRID`, ...) | an `extension` step marked `whole` | the whole volume and its grid, and what to undo |
| `DataAugmentation` whose `locality` is `POINTWISE`, as a test-time draw | an `extension` step carrying a `seed` | a copy to draw from the seed, then to undo |
| `Reduction` that is `voxel_local`, as the copies' `reduction` | an `extension_reduce` step | the copies |
| `Fold`, as the output's `patch_combine` | the manifest's `blend` | the patches, where they overlap |
| `Criterion`, in an evaluation | a criterion of `metric: extension` | the output and its targets |

The extension builds each class from the keys konfai binds it with, and is
handed its volumes voxel by voxel. A transform that reads past the voxel it
writes is handed the volume with its grid instead. With a halo it streams block
by block, keeps the grid and the channels and is not undone; its halo is the
one it declares for a grid, which the extension states again for each case's
grid when it depends on the spacing. Reading the whole
volume, it may leave another grid, which the extension states as
`transform_shape` does (one fitted to the values, bounded by another it states
first), and be undone after the model with what it measured on the volume, or
write other channels
(labels out of posteriors) and not be undone; the case is then held whole.
Undone past the reduction of the test-time copies (an `InferenceStack`), it is
replayed there with what it measured, and so is every other step undone there. Each
class is compiled on the channels and the axes its place in the chain hands it.
The extension is handed float32 values; a transform reading past the voxel is
also told the dtype they are held in. Such a transform may read the volume box by
box from the runtime instead of being handed it, for a volume past the 4 GiB an
extension's memory holds, and is then undone the same way.
At the end of the `final_transforms`, a class reading the whole volume may read
groups of the case as stored (`read_companion`), and a `Mask` may mask by one:
the program runs that end of the chain on the prediction, and reads those groups
with the case.
In an output chain, a pointwise transform that exports to ONNX is folded into a
graph, with or without an extension. Without an extension, a pointwise
transform before the model is folded into its graph and the other classes are
refused. A reduction takes no parameter.

`konfai-apps bundle --extension app.wasm` copies the extension into the bundle.
With `konfai-apps[extension]` installed, it also runs each class in Python and
from the extension on the same random voxels, and refuses a bundle whose two
halves disagree, on the values or on the grid a transform leaves. It checks
every config the bundle holds once updated, passed or kept, that KonfAI Edge
runs: a `Predictor` or an `Evaluator` config (`Prediction.yml`,
`Evaluation.yml`, `Uncertainty.yml`), never the `Trainer` one (`Config.yml`).
A test-time draw is opened and not compared: the extension
draws from the seed, konfai from torch's generator.

What a `Fold` enters a patch as is part of the model's graph. Several models
under a `Fold` are run as one: the program's `averaged` key names the models
whose outputs the runtime averages on each patch, its `enter` key the graph
their mean goes through, and a run selects among them by checkpoint. This form
takes one pass and no `InferenceStack`.

## Refusals, by name

Each refusal names the stage and says what konfai does instead, so the config can
be changed or run with konfai itself.

In either workflow:

- A stage outside the registry, and the stages of the tables above marked
  refused: `Squeeze` (konfai writes the entry back on the grid it kept),
  `Flatten` (ITK refuses the long axis it leaves), `Variance`,
  `StandardDeviation`, `SegmentationDisagreement` (they spread a stacked group's
  members, which a `Reduce` or a reduction folds instead), `Sum` (it sums the
  models' channels or a plain axis depending on the case), `Foreign` (only
  Python runs it).
- `Standardize` or `Normalize` with `lazy: true`: the statistic is recorded for a
  later stage, which the program does not carry.
- `Normalize` with `channels`: konfai rescales the named channels by their own
  extrema, the runtime every channel by the volume's.
- `Standardize` with several values for `mean` or `std`: the runtime applies one
  number to every channel.
- `Clip` with `save_clip_min` or `save_clip_max`: konfai records the bound as the
  volume's statistic, which a later `Normalize` reads in place of the extrema.
- `Padding` with a mode other than `constant` or `constant:<value>`.
- `Resample` with both `spacing` and `shape`, or with neither and no `reference`, field or
  `transforms`; with an interpolation other than `nearest`, `nearest_even`, `linear`, `cubic`
  or `bspline`; with a `reference` outside a TRANSFORM or an evaluation, or a reference whose
  group konfai cannot tell; with a `field` store outside a TRANSFORM or an evaluation; with
  `transforms` in a chain that names no datasets; or undone after the forward through a field
  or stored transforms without moving the grid. The runtime reads `cubic`
  only between grids whose axes keep their own (no permuted or oblique
  direction) and refuses it otherwise.
- A `Crop` after any stage that moves the grid or the values (`Clip`, a cast to
  an integer, `Mask`, `Flip`, `Permute`, `Resample`, `Padding`, another `Crop`,
  a pointwise transform compiled to a graph):
  konfai crops to the box of the group as stored, the runtime to the box of the
  volume in hand. A cast to a float, a `Statistics` and a `Save` move nothing;
  `handed: true` has konfai measure the box on the volume in hand too.
- `Softmax` or `Argmax` with `dim` other than 0.
- `Mask` with a `path` ending in `.mha`: the runtime reads a mask stored as a
  group of the case.
- A group with a `*` component, as a source group, a mask or a path: konfai
  resolves it by listing the dataset, the runtime reads the entry named.
- A dataset read at a resolution level other than 0 (`store:omezarr@2`).
- `Write` or `Save` with `scale_factors`; a `Write` naming no dataset; a chain
  that does not end with a `Write`; an empty chain.

In a TRANSFORM:

- `Reduce` with a `Save` in its chain, with an operator outside the five
  reductions, or writing a format konfai cannot write region by region (`mha`,
  `nii`, `omezarr` and `h5` can be); a stage after the fold that reads across
  space (konfai's own refusal).
- Any draw other than `Brightness` after an `Expand`; `Brightness` with
  `groups`.

In a PREDICTION:

- A model tiling its input by a `ModelPatch`: the export runs the whole patch
  through the network.
- A `patch_size` with some axes at zero or below and others not. Every axis at zero is one
  window per case: the graph is exported with its spatial axes free, and checked at another shape.
- No group with `is_input: true`.
- A test-time draw other than `Flip`, `Permute` or `Rotate` with `is_quarter`;
  `Permute` with `prob_permute: None` and a copy count other than 2.
- `OneHot` with `inverse: true`: the runtime undoes `cast`, `resample`, `pad`,
  `canonical`, `flip`, `permute`, `crop`, `standardize` and `normalize`, and the
  inverse of a one-hot is an argmax. The inverse of a `cast` restores the stored
  dtype, which no program op names, so past a reduction (several models or
  test-time copies) it is refused rather than hoisted.
- A program stage nothing builds: `Mask`, `Dilate`, `KonfAIInference`,
  `InferenceStack` or `MergeLabels` anywhere but where the compiler builds a
  step for it (the two reductions at the head of `after_reduction_transforms`,
  a `Mask` over a nested model's group in `before_reduction_transforms`, a
  `Dilate` on that group). A stage bound with no parameters (`Reduce:`) in a
  prediction chain.
- A stage that is neither a runtime op nor a pointwise torch transform; in the input chain, a
  runtime op after a folded transform. The export folds an input chain's pointwise transforms into
  the model's graph, and exports a run of them in an output chain as a graph of its own, which the
  program runs where the chain places it (`onnx`), except past a concatenation of models or copies.
- `patch_transforms` with a stage that is not pointwise or that is undone.
- A second input group whose chain runs a `resample`, `pad`, `crop`,
  `canonical` or `permute` (every group is patched on the first one's grid), or
  that carries `patch_transforms`.
- Several models combined by anything but `Concat`, or by `Mean` with a
  declared reduction; test-time copies reduced by a different reduction than
  the models are combined by, unless a `before_reduction_transforms` chain runs
  on the models' mean; copies reduced by `Std`.
- An `InferenceStack` over copies not concatenated (the models by `Concat`, and
  with test-time copies the output's `reduction: Concat` too).
- A `MergeLabels` with test-time passes, or, with several models, followed by a
  stage other than undoing an index selection or a nearest resample: the
  program merges each model's finished label map.
- A same-class ensemble whose run-once tail undoes anything but one resample
  (by `nearest`, `linear` or `cubic`), or runs an op other than `softmax`,
  `argmax` or `cast` past the reduction.
- A nested model's group with a stage other than `KonfAIInference`, `Resample`,
  `Dilate` or `Save`; a `Mask` reading a group no nested model builds; a nested
  `Resample` with `align`, `grid` or `antialias`, interpolating other than by
  `nearest`, `linear` or `cubic`, or stating no interpolation when the nested
  chain does not end on a cast; a nested model with several checkpoints; an
  ensemble export with no declared reduction (both through `konfai-apps`).

A `Save` in a prediction's input chain compiles to no step: konfai writes what
reaches it and, on a later run, reads that entry in place of the stages before
it; the program writes no cache and runs them again. In the output chains a
`Save` hands its input back and writes nothing, in both engines.

Formats: NIfTI with more than four axes (three spatial axes and an optional
channel axis are read, not a time series or a vector image), VTK legacy, a
single-file DICOM input, DICOM JPEG-LS and JPEG 2000 codecs, and a non-scanner
NIfTI whose sform and qform agree within ITK's tolerance without being identical,
differ by close to it, or state the same axes in another sign or order (ITK
settles them through its SVD's sign conventions; a scanner sform, identical forms
and forms that clearly disagree are read).

## Routes the plan declares slow

These routes run, and the plan names them (`reads ... whole`) so a case that does
not fit the budget is refused before anything is written:

- A `.npy` volume is read whole.
- An HDF5 store written before konfai's version 2 layout is copied whole.
- The companion a statistic reads (the `mask` of a `Clip` or a `Standardize`,
  the reference of a `HistogramMatching`) is read whole.
- A streamed prediction goes through a working store and a second pass.
- A `vote` reduction costs the square of the number of copies.

Native streaming reads regions of OME-Zarr stores, contiguous HDF5 store
entries, ITK transform fields, uncompressed NIfTI and MetaImage files, and
DICOM series, and writes regions into OME-Zarr stores, HDF5 store entries, ITK
transform fields, uncompressed NIfTI files and inline MetaImage files.
Streaming prediction currently takes a single-model program. Gzipped NIfTI,
compressed MetaImage, and the other formats use a priced whole read or write.
Sample values are held in float32, so float64 and wide integer payloads can lose
precision.

## Precision and reproducibility

With a Burn build of the runtime, use `--precision float32 --host-tail` for the
reference comparison route. The default tail keeps suitable operations on the
device; its float32 reductions can round differently from the host. An ONNX
Runtime build has neither flag: it runs the graph in float32 and the output
chain on the host, which is that route already. `float16` is an optional
execution mode, not the parity baseline. It requires compatible operators and,
in the browser, an adapter granting `shader-f16`.

Compare image geometry exactly: shape, spacing, origin, and direction. Compare
values separately and record the backend, precision, model digest, and whether
the run was cold or warm. KonfAI's prediction output rounding is not applied by
the portable runtime. Argmax maps can differ at nearly tied classes even when
logits are close; a percentage alone does not explain those differences.

Keep the JSON program, models, executable revision, device/driver description,
and any `<output>.autotune.json` record beside a measured result. That record
describes the tuning cache used by the native GPU backend; it does not embed a
runnable cache in a browser bundle. `--device-budget` limits managed prediction
buffers, not the total GPU allocation including tuning and allocator reserves.

## In the browser

The browser accepts local dataset files and runs the same pipeline with a CPU or
a WebGPU backend. It decodes each case whole. On WebGPU a prediction keeps each
model's blend on the GPU, with the operations the GPU runs after it, and reads
the rest of the output chain back a slab at a time. A test-time copy is flipped
back and averaged on the GPU too, and the operations after the average read
back a slab at a time. The plan prices that route
(`STREAM`) at what the tab holds and names what the GPU holds beside it; a model
whose blend the GPU cannot hold is priced on the CPU route. It refuses store
entries, OME-Zarr directories, DICOM series, and reference-image resampling by
name. The browser prices a case from its header before its voxels where the
format keeps one apart (NIfTI, MetaImage, NRRD, TIFF, npy, GIPL, an ITK
transform), and after decoding it otherwise; it does not reproduce the native
streaming plan or bound all JavaScript copies and GPU allocations. Use a
measured, nonempty small case for a live demo and keep a saved result as a
fallback.
