<!-- SPDX-License-Identifier: Apache-2.0 -->
# Run a KonfAI workflow without Python

`konfai.portable` compiles a TRANSFORM or PREDICTION config into a versioned JSON
program, and `konfai.portable_evaluation` does the same for an EVALUATION config.
KonfAI Edge, the portable runtime (crate `konfai-edge`), executes that program
natively or in a browser. You need Python to compile the config and export the
models, not to run the program. Training remains a Python workflow.

KonfAI Edge is not released yet: you build it from source. It ships apart from the
Python package, and its own README covers the build requirements and the
executables. To compile a prediction, install the `export` extra.

Each program carries the version of its format under a key that KonfAI Edge reads:

| Program | Key | Version |
| --- | --- | --- |
| TRANSFORM | `konfai_edge_transform` | 4 |
| PREDICTION | `konfai_edge_prediction` | 3 (`checkpoints`) |
| EVALUATION | `konfai_edge_evaluation` | 2 (`checkpoints`) |
| one model's manifest | `konfai_edge_manifest` | 5 (`patch.stride`), 6 with a `GaussianFloat16` blend or a patch combine of the app's extension |

## Compile, inspect, execute

Work in the directory where your config's dataset paths resolve. Compilation
builds the KonfAI workflow first, so it reports config errors before it produces a
program. **It also resolves defaults back into the config file.** To keep the YAML
as you wrote it, compile a copy placed beside the original, where its relative
paths still resolve.

```python
from konfai.portable import compile_transform

compile_transform("Transform.yml", output="transform.json")
```

The runtime's TRANSFORM executable takes the program and the root that the dataset
paths resolve against. With `--plan` it prints the plan and writes nothing. The
plan names each route (`STREAM`, `LOAD`, `WHOLE-VOLUME`, `REDUCE`, `SKIP` or
`REFUSED`), prices it against the memory budget, and says which stage requires a
whole-volume fallback. A refused plan writes no output. `--memory-budget BYTES`
overrides the budget the program carries.

A prediction also needs the checkpoints to export (a model with no parameters
needs none). The compiler writes their ONNX files beside the JSON program: keep
them together when you move the program. The program's `checkpoints` names, for
each model, the file its weights are read from: the checkpoint as the app
publishes it beside its `app.json` (`best.pt` as `best.safetensors`), or, for a
nested app's model or a criterion's network, `<repo>@<commit>:<path>`, the file of
that Hugging Face repository at the commit the compiler read it at.

```python
from konfai.portable import compile_prediction

compile_prediction(
    "Prediction.yml",
    models=["Checkpoints/experiment/best.pt"],
    output="portable/prediction.json",
)
```

The runtime's PREDICTION executable takes the same two arguments and a backend.
ONNX Runtime loads the exported models as they are. A compiled-model backend
imports the architectures at build time and loads the weights at run time, so a
different architecture needs another build. The runtime's README lists the
backends and the features each build enables.

Existing outputs are skipped. Run the same command again to resume, or pass
`--overwrite` to recompute. Dataset roots resolve against `--root`, and outputs go
to the destinations compiled into the program: check them before you run.

`konfai.portable_schema.program_schema()` gives the program's format as a JSON
Schema: every op a step may name, the keys it may carry and the ones it must. The
runtime refuses any other key by name.

## Evaluate

`compile_evaluation` compiles an `Evaluation.yml`. Like a prediction, it builds the
workflow first, so it needs the dataset the config names. It writes the ONNX file
of every network the evaluation runs beside the program: the network of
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

`konfai-edge-program --program evaluation.json --root .` runs a program, and
`konfai-edge-apps eval` takes the arguments of `konfai-apps eval`. The runtime
writes what KonfAI writes: `Evaluations/<name>/Metric_TRAIN.json` with the same
keys, values and layout, the map of each `DiceSaveMap` and `MAESaveMap`, and what
each `Save` of a group's chain writes.

A case whose groups are served region by region (`STREAM`) is scored a slab at a
time, and its maps are written as they are scored. Any other case is held whole:
`LOAD`, or `WHOLE-VOLUME` when a group runs a nested model or a criterion runs its
network on the whole volume, as `IMPACTReg` does.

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

Also refused:

- a split into `TRAIN` and `VALIDATION`;
- a `KonfAIInference` run per channel, with test-time copies or with config
  overrides;
- a `Crop` without `handed` after a stage that moved the grid or the values, as in
  a transform chain;
- a stage of the prompts (`PointsOnGrid`, `DrawPrompts`, a `Crop` with `points` or
  `onto`);
- an output and a target on two pixel grids. KonfAI's `Dice` puts a target of
  another shape on the output's grid; the runtime does not.

`compile_uncertainty` compiles an app's `Uncertainty.yml` the same way and writes
under `Uncertainties/`. That config is the evaluation `konfai-apps uncertainty`
runs on the inference stack, one channel per member: `Variance`,
`StandardDeviation` and `SegmentationDisagreement` fold the stack's members, and
`Mean` scores the output alone. A prediction program writes that stack when its
output opens `after_reduction_transforms` with an `InferenceStack`. It records the
stack's `members` (each copy's checkpoint and test-time pass), so a runtime can
run a subset of them.

## A network's layers for a loss

`compile_layers` writes the network of a `Prediction.yml` as one ONNX graph that
returns every output of its routed graph, each named by its dotted path as
`outputs_criterions` names it. A consumer that weighs layers at run time (a
registration's loss) reads the ones it needs and can drop the nodes the others
alone need when it loads the graph. Unlike a prediction, it needs no dataset.

```python
from konfai.portable import compile_layers

prepare, multiples = compile_layers("Prediction.yml", "fold_0.safetensors", "layers.onnx")
```

The graph takes `x` `[1, C, *spatial]`, its spatial axes free in multiples of
the network's downsampling factor (`multiples`), and `stats`, the
`[min, max, mean, std]` of `x`, its std over N − 1 as KonfAI measures a case. It keeps KonfAI's order: `prepare` lists the steps
of the input chain the consumer runs on the case first, in order, and the graph
runs the tail of clips, standardizations and normalizations after them, the first
of which may read `stats`. A 2-D network that reads a volume's slices (a patch
of one slice, with its `extend_slice` neighbours as more channels) takes the
case, a 3-D `x`: the graph stacks each slice's neighbours, reflected past the
first and the last slice, and returns each layer at every slice. Each output is
checked against torch on other sizes, by its relative distance, and an
`ArgMax`'s labels by the share of voxels they differ at.

`receptive_fields` reads, from the graph alone, how far each output reaches
into `x`, so that a consumer can compute a layer on a block of the case and
know how much of the surroundings to read:

```python
from konfai.export import receptive_fields

fields = receptive_fields("layers.onnx", shape=[1, 1, 64, 64, 64])  # {layer: [its field per spatial axis] or None}
```

Along each spatial axis, a layer's field is `2 h + 1`. Here `h` is the farthest
that a value at index `o` of a layer at stride `S` reads from `o S`, taken
over every phase of the upsamplings before it. Computing a block exactly means
reading `h` voxels around it. The field follows kernels, strides, dilations,
pads, crops and resamplings exactly. An instance normalization counts as
pointwise: the consumer measures its statistics on the whole case first. A
layer gets `None` when it reads the whole of `x` (a reduction over a spatial
axis, attention) or depends on an operator that the analysis does not follow.
`shape=[1, C, *spatial]` gives `x`'s extents: the crops and sizes a graph
computes from `x`'s shape are evaluated on a zero input of that shape, and the
extents a broadcast is checked on are inferred, or measured, there. Without it,
what follows such a crop, or a broadcast between extents shape inference cannot
give, is `None`. A statistic of the whole case that the consumer measures and hands the
graph, as it does an instance normalization's (a mean over the case), reads
nothing of `x`: pass the tensors it replaces as `handed`.

## What the compiler warns about

The compiler refuses a chain that the two engines would read differently. Where
the difference is known and you may want it anyway, it warns instead, by key, with
a `KonfAIWarning`:

| Key | What KonfAI does | What the program does |
|---|---|---|
| `Predictor.autocast: true` | Runs the forward in float16 | The ONNX graph runs in float32 |
| `Resample.precision: fast` | Computes the sampling coordinates in float32 | Computes them in float64; a voxel at a rounding boundary can read its neighbour |
| `Reduce.provenance: true` | Records the operator and the cases folded in the output's header | Writes the geometry alone |
| `OutputDataset.attributes` | Writes the listed entries into the output's header | Writes the geometry alone |
| `channels_last`, `cudnn_benchmark`, `torch_compile`, `gpu_checkpoints`, `data_log`, `check_training_transforms`, `checkpoint_cache_gib`, `Dataset.num_workers`, `pin_memory`, `prefetch_factor`, `persistent_workers` | Change how KonfAI runs, and nothing it writes | No counterpart; one grouped warning names the keys that left their default |
| A test-time `prob` or `prob_permute` share strictly between 0 and 1 | Draws the copies with torch's generator | Draws them with Python's generator from `manual_seed`: reproducible copies, not KonfAI's |

These parameters change no value in a compiled program, and raise no warning:

- `inverse` on a TRANSFORM stage: a TRANSFORM never undoes a stage.
- `Rotate.a_min` and `a_max` under `is_quarter: true`: a quarter turn draws from
  90, 180 and 270 degrees whatever the bounds.
- `Write.downsample_method` and `Save.downsample_method`: they average pyramid
  levels, and `scale_factors`, which builds the levels, is refused.

## Coverage

The registry is closed: a stage outside it, a class of your own included, is
refused by name. The tables list every stage KonfAI ships.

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
| `Padding` | `pad`; mode `constant` or `constant:<value>` only; undone after the forward when `inverse` |
| `Percentage` | `percentage` |
| `Permute` | `permute`; undone after the forward when `inverse` |
| `PointsOnGrid` | `points_on_grid`, its `reference` group read beside the case |
| `Reduce` | The chain's structure: the fold between the steps each case runs and the steps run once |
| `Resample` | `resample` onto a spacing (placed by KonfAI or by a `grid` rule), a shape or, in a TRANSFORM or an evaluation, a reference image, a NaN `fill` written `"nan"`; undone after the forward when `inverse` |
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
`Rotate`. Each is undone on the copy's output before the reduction. A TRANSFORM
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

KonfAI combines several models on each batch of patches, before the overlap
blend. A program folds each model's blended output, and only a mean gives the
same result both ways. With a `before_reduction_transforms` chain, the program
averages each copy's models and runs the chain on that average, as KonfAI does.
The copies then fold by the output's `reduction`.

### An app's own classes

An app extends KonfAI with classes in its `.py` files, named by classpath in its
configs. KonfAI Edge runs the same classes from the app's extension: a
WebAssembly module written against `konfai-edge-ext`, which implements each
class under the same classpath. Pass it as `extension=...` to
`compile_prediction` or `compile_evaluation`. The program names the file, which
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

The extension builds each class from the keys KonfAI binds it with, and is handed
float32 values. Two kinds of transform have rules of their own:

- A transform with a halo streams block by block, keeps the grid and the
  channels, and is not undone.
- A transform that reads the whole volume has its case held whole. It may leave
  another grid, which the extension states as `transform_shape` does, and be
  undone after the model with what it measured on the volume. Or it may write
  other channels (labels out of posteriors), and is then not undone. For a volume
  past the 4 GiB an extension's memory holds, it may read the volume box by box
  from the runtime.

At the end of the `final_transforms`, a class reading the whole volume may also
read groups of the case as stored (`read_companion`), and a `Mask` may mask by
one. A reduction takes no parameter.

Without an extension, the app's classes are refused, with one exception: a
pointwise transform is folded into the model's graph before the model and, when
it exports to ONNX, into a graph of its own in an output chain.

`konfai-apps bundle --extension app.wasm` copies the extension into the bundle.
With `konfai-apps[extension]` installed, it also runs each class in Python and
from the extension on the same random voxels. It refuses a bundle where the two
disagree, on the values or on the grid a transform leaves. The check covers the
bundle's `Predictor` and `Evaluator` configs (`Prediction.yml`, `Evaluation.yml`,
`Uncertainty.yml`), never the `Trainer` one (`Config.yml`). A test-time draw is
opened and not compared: the extension draws from the seed, KonfAI from torch's
generator.

Several models under a `Fold` run as one. The program's `averaged` key names the
models whose outputs the runtime averages on each patch, and its `enter` key the
graph their mean goes through. A run selects among them by checkpoint. This form
takes one pass and no `InferenceStack`.

## Refusals, by name

Each refusal names the stage and says what KonfAI does instead, so you can change
the config or run it with KonfAI itself. The tables above mark the stages and
options that are refused. These are the other refusals.

In either workflow:

- `Standardize` or `Normalize` with `lazy: true`.
- `Normalize` with `channels`.
- `Standardize` with several values for `mean` or `std`.
- `Clip` with `save_clip_min` or `save_clip_max`.
- `Resample` with both `spacing` and `shape`, or with neither and no `reference`,
  field or `transforms`; with an interpolation other than `nearest`,
  `nearest_even`, `linear`, `cubic` or `bspline`; with a `reference` outside a
  TRANSFORM or an evaluation, or with a reference whose group KonfAI cannot tell;
  with a `field` store outside a TRANSFORM or an evaluation; with `transforms` in
  a chain that names no datasets; or undone after the forward through a field or
  stored transforms without moving the grid. The runtime also refuses `cubic`
  between grids with a permuted or oblique direction.
- A `Crop` after a stage that moves the grid or the values: `Clip`, a cast to an
  integer, `Mask`, `Flip`, `Permute`, `Resample`, `Padding`, another `Crop`, or a
  pointwise transform compiled to a graph. A cast to a float, a `Statistics` and
  a `Save` move nothing. KonfAI crops to the box of the group as stored, the
  runtime to the box of the volume in hand: set `handed: true` to have KonfAI
  measure the box on the volume in hand too.
- `Mask` with a `path` ending in `.mha`: the runtime reads a mask stored as a
  group of the case.
- A group with a `*` component, as a source group, a mask or a path.
- A dataset read at a resolution level other than 0 (`store:omezarr@2`).
- `Write` or `Save` with `scale_factors`, a `Write` naming no dataset, a chain
  that does not end with a `Write`, or an empty chain.

In a TRANSFORM:

- `Reduce` with a `Save` in its chain, with an operator outside the five
  reductions, or writing a format KonfAI cannot write region by region (`mha`,
  `nii`, `omezarr` and `h5` can be).
- A stage after the fold that reads across space, which KonfAI refuses too.

In a PREDICTION:

- A model whose module reads the case's attributes (`accepts_attributes`).
- An output written by another `name_class` than `OutputDataset`.
- A model tiling its input by a `ModelPatch`.
- A `patch_size` with some axes at zero or below and others not. Every axis at
  zero is one window per case.
- No group with `is_input: true`.
- `OneHot` with `inverse: true`, and the inverse of a `cast` past a reduction
  (several models or test-time copies). The runtime undoes `cast`, `resample`,
  `pad`, `canonical`, `flip`, `permute`, `crop`, `standardize` and `normalize`.
- `Mask`, `Dilate`, `KonfAIInference`, `InferenceStack` or `MergeLabels` anywhere
  but where the compiler builds a step for it: the two reductions at the head of
  `after_reduction_transforms`, a `Mask` over a nested model's group in
  `before_reduction_transforms`, a `Dilate` on that group.
- A stage bound with no parameters (`Reduce:`) in a prediction chain.
- A stage that is neither a runtime op nor a pointwise torch transform, and, in
  the input chain, a runtime op after a folded transform. The export folds an
  input chain's pointwise transforms into the model's graph. It exports a run of
  them in an output chain as a graph of its own (`onnx`), except past a
  concatenation of models or copies.
- `patch_transforms` with a stage that is not pointwise or that is undone.
- A second input group that carries `patch_transforms`, or whose chain runs a
  `resample`, `pad`, `crop`, `canonical` or `permute`: every group is patched on
  the first one's grid.
- Several models combined by anything but `Concat`, or by `Mean` with a
  declared reduction.
- Test-time copies reduced by a different reduction than the models are combined
  by, unless a `before_reduction_transforms` chain runs on the models' mean.
- An `InferenceStack` over copies not concatenated: the models by `Concat` and,
  with test-time copies, the output's `reduction: Concat` too.
- A `MergeLabels` with test-time passes or, with several models, followed by a
  stage other than undoing an index selection or a nearest resample.
- A same-class ensemble whose run-once tail undoes anything but one resample
  (by `nearest`, `linear` or `cubic`), or runs an op other than `softmax`,
  `argmax` or `cast` past the reduction.
- On a nested model's group, a stage other than `KonfAIInference`, `Resample`,
  `Dilate` or `Save`.
- A nested `Resample` with `align`, `grid` or `antialias`, interpolating other
  than by `nearest`, `linear` or `cubic`, or stating no interpolation when the
  nested chain does not end on a cast.
- A `Mask` reading a group no nested model builds.
- Through `konfai-apps`: a nested model with several checkpoints, or an ensemble
  export with no declared reduction.

A `Save` in a prediction's input chain compiles to no step: the program writes no
cache and runs the stages before it again. In the output chains, a `Save` hands
its input back and writes nothing, as in KonfAI.

Refused formats:

- NIfTI with more than four axes. Three spatial axes and an optional channel axis
  are read, not a time series or a vector image.
- VTK legacy.
- A single-file DICOM input, and the DICOM JPEG-LS and JPEG 2000 codecs.
- A non-scanner NIfTI whose sform and qform agree within ITK's tolerance without
  being identical, differ by close to it, or state the same axes in another sign
  or order. A scanner sform, identical forms and forms that clearly disagree are
  read.

## Routes the plan declares slow

These routes run, and the plan names them (`reads ... whole`) so a case that does
not fit the budget is refused before anything is written:

- A `.npy` volume is read whole.
- An HDF5 store written before KonfAI's version 2 layout is copied whole.
- The companion a statistic reads (the `mask` of a `Clip` or a `Standardize`,
  the reference of a `HistogramMatching`) is read whole.
- A streamed prediction goes through a working store and a second pass.
- A `vote` reduction costs the square of the number of copies.

The native runtime streams these formats region by region:

- **Reads:** OME-Zarr stores, contiguous HDF5 store entries, ITK transform
  fields, uncompressed NIfTI and MetaImage files, and DICOM series.
- **Writes:** OME-Zarr stores, HDF5 store entries, ITK transform fields,
  uncompressed NIfTI files and inline MetaImage files.

Gzipped NIfTI, compressed MetaImage and the other formats use a priced whole read
or write. A streamed prediction takes a single-model program. Sample values are
held in float32, so float64 and wide integer payloads can lose precision.

## Precision and reproducibility

To compare a program's output with KonfAI's, use the reference route. With a
Burn build of the runtime, that is `--precision float32 --host-tail`: the default
tail keeps suitable operations on the device, where float32 reductions can round
differently from the host. An ONNX Runtime build has neither flag and runs that
route already, the graph in float32 and the output chain on the host. `float16`
is an optional execution mode, not the baseline for a comparison. It requires
compatible operators and, in the browser, an adapter granting `shader-f16`.

Compare the image geometry exactly (shape, spacing, origin and direction) and the
values separately. The runtime does not apply KonfAI's prediction output
rounding, and argmax maps can differ at nearly tied classes even when logits are
close.

Beside a measured result, keep the JSON program, the models, the executable
revision, the backend and precision, the device and driver description, and any
`<output>.autotune.json` record, which describes the tuning cache of the native
GPU backend. `--device-budget` limits the buffers a prediction manages, not the
total GPU allocation, which includes tuning and allocator reserves.

## In the browser

The browser accepts local dataset files and runs the same pipeline with a CPU or
a WebGPU backend. It decodes each case whole. It refuses store entries, OME-Zarr
directories, DICOM series and reference-image resampling by name.

On WebGPU, a prediction keeps each model's blend on the GPU, with the operations
the GPU runs after it, and reads the rest of the output chain back a slab at a
time. A test-time copy is flipped back and averaged on the GPU too. The plan
prices that route (`STREAM`) at what the tab holds and names what the GPU holds
beside it. A model whose blend the GPU cannot hold is priced on the CPU route.

The browser prices a case from its header where the format keeps one apart from
the voxels (NIfTI, MetaImage, NRRD, TIFF, npy, GIPL, an ITK transform), and after
decoding it otherwise. It does not reproduce the native streaming plan, and it
does not bound every JavaScript copy and GPU allocation.
