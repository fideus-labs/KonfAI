# Prediction configuration

Prediction is configured under the `Predictor` root, in `Prediction.yml`. This page shows how to run a model
or an ensemble, then lists every key.

```yaml
Predictor:
  Model:
    classpath: UNet.yml
    UNet:
      ...
  Dataset:
    ...
  outputs_dataset:
    ...
  train_name: SEG_BASELINE
```

## Running it

From the folder holding `Prediction.yml` and the training's `Checkpoints/`:

```bash
konfai PREDICTION -y --gpu 0 --config Prediction.yml \
  --models Checkpoints/SEG_BASELINE/SELECTED_MODEL.pt
```

`SELECTED_MODEL.pt` is the dated checkpoint training kept (not `resume_latest.pt` or `crash_*.pt`). Several
`--models` make an ensemble:

```bash
konfai PREDICTION -y --gpu 0 --config Prediction.yml --models ckpt_a.pt ckpt_b.pt ckpt_c.pt
```

- **Ensembles.** `combine` merges the members: `Mean`, `Median`, `Std`, `Vote`, `Concat`, or your own
  reduction. For a segmentation, save the `Softmax` output and apply `Argmax` in `final_transforms`, so the
  probabilities are averaged before the labels are chosen; or merge label maps with `Vote`. `Mean` refuses
  label maps.
- **Precision.** Members are combined in float16, which halves the memory of a many-class ensemble. Values
  above 65,504 overflow: keep model outputs in a normalised range and restore the scale in the output
  transforms.
- **Resume.** A case whose outputs are all written is skipped; `-y` predicts everything again. With another
  `Prediction.yml` or other checkpoints the run is refused, and the message says what differs.
- **Unreadable inputs.** A case whose file cannot be read (truncated, empty, corrupt) is set aside with a
  warning, and the others are predicted. Once they are written, the run fails naming the cases set aside.
  Those get no output, so a rerun predicts them once their files are fixed. Only read errors are set aside: a
  config error or an out-of-memory still stops the run.

A run that took more than a second ends with one line saying where the time went (loading, forward,
blending, writing). When the writer's time is close to the total, the disk is the limit.

## Top-level fields

| Field | Default | Effect |
| --- | --- | --- |
| `Model` | | The model, with the same `classpath` as in training. The weights come from `--models`. |
| `Dataset` | | The input data (below). |
| `outputs_dataset` | | What to write and how (below). |
| `combine` | `Mean` | How the members of an ensemble are merged. |
| `checkpoint_cache_gib` | `1.0` | Memory for keeping the ensemble's checkpoints loaded (below). |
| `train_name` | | Names the output folder `Predictions/<train_name>/`. |
| `manual_seed` | `null` | Seeds the test-time augmentation draws (with the case name, so a case's draws never depend on the others). |
| `autocast` | `false` | Mixed precision. Speed depends on the model and hardware; labels may change at boundaries. |
| `channels_last` | `false` | Channels-last layout: a little faster on top of `autocast`, on some models. |
| `cudnn_benchmark` | `false` | Fastest cuDNN kernels even with a seed, without exact replay. |
| `torch_compile` | `false` | Compile the model once for all the members. It pays off on long runs (TTA, many patches); the first run compiles. Where it cannot compile (no Triton), the model runs uncompiled. |
| `gpu_checkpoints` | `null` | Modules to place on other GPUs. |
| `data_log` | `null` | Outputs to log in TensorBoard. |

### Checkpoint memory

The members of an ensemble run one after the other in one model. Their weights stay in a host cache of
`checkpoint_cache_gib` (per process) and are reloaded when they do not fit. `0` turns the cache off.

On a GPU, the members stay loaded when their weights fit beside the batch. When they do not fit, they are
loaded for each batch instead. With deterministic kernels and a fixed batch size, both give the same outputs
to the bit.

Changing the batch size can change floating-point results, and `manual_seed` does not prevent it. This
includes the batch KonfAI sizes itself, which depends on the free VRAM. See
[PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html#batched-computations-or-slice-computations).

## `Predictor.Dataset`

| Field | Effect |
| --- | --- |
| `dataset_filenames` | Where the inputs are ({doc}`index`). |
| `groups_src` | The input groups and their transforms. In a prediction session (`konfai.api.PredictionSession`), a group with `from_output: <output group>` that a case is not handed reads that output of the same case as the session holds it: an interactive model starts from its previous mask. |
| `augmentations` | Test-time augmentation. A `Flip` gives each copy one of the distinct mirrors its `f_prob` allows, in turn, instead of drawing them (7 copies: all seven). |
| `Patch` | How the volume is cut (below). |
| `subset` | Which cases to predict. |
| `batch_size` | Patches per batch. `0`, the default, measures the largest batch that fits on the GPU. A batch the GPU cannot hold is halved. In a batch of several patches, a `0` patch axis takes the largest extent among the cases, the smaller ones padded up to it, so the patches share one shape: a small case predicted beside a larger one can differ by about 0.1% of its labels from the same case predicted alone. |
| `num_workers` | Loader workers (`null`: 0, or up to 4 when the format cannot read regions). Each worker holds the case it prepares, so more workers use more RAM. |
| `pin_memory`, `prefetch_factor`, `persistent_workers` | DataLoader settings, as in training. |

| `Patch` field | Default | Effect |
| --- | --- | --- |
| `patch_size` | `[128, 128, 128]` | The patch the model sees. A `0` lets KonfAI size that axis; `[]` is the whole case, 2-D or 3-D. |
| `min_size` | `null` | One size per axis: a free (`0`) axis shorter than it is padded up to it. `patch_size: [1, 0, 0]` with `min_size: [1, 288, 288]` reads each slice whole, a small one in the window the network was trained on. `null`: a free axis keeps the case's own size. |
| `overlap` | `null` | Voxels (`16`), a fraction (`0.2`), `"20%"`, or one per axis. `null`: 20%. |
| `pad_value` | `null` | What pads a patch past the volume (after it under `placement: pad`, half before and half after otherwise). `null`: the data's minimum; `edge`: the volume's edge voxel. |
| `placement` | `pad` | Where the patches of an axis sit. `pad`: every `patch - overlap` voxels, the last one cut at the volume's end and padded. `end`: the same step, the last one moved back to end on the last voxel. `spread`: the fewest patches that cover the axis at that step, spread evenly from its first voxel to its last. Under `end` and `spread` only an axis shorter than the patch is padded. A copy `Flip` mirrors is cut on the same windows under `spread`, mirrored with it. |
| `extend_slice` | `0` | 2.5-D: neighbouring slices added as channels (with `patch_size[0] == 1`). |
| `mode` | `tile` | What happens to a case over `max_voxels`: `tile` cuts it into patches, `resample` runs it whole on a coarser grid and brings the output back onto the case's grid. |
| `max_voxels` | `null` | The voxels a patch (`tile`) or a case's coarse grid (`resample`) holds. `null`: sized from the two costs below. |
| `vram_bytes_per_voxel`, `ram_bytes_per_voxel` | `null` | What a voxel costs on the GPU and in RAM. With `max_voxels` unset, KonfAI sizes the pass to the tighter of the free GPU memory and the process's RAM budget. |

### Letting KonfAI size the patch

```yaml
Patch:
  patch_size: [0, 0, 0]   # the whole volume when it fits; [1, 0, 0] for whole 2-D slices
  overlap: 0
```

A `0` axis starts at the whole extent. If the GPU runs out of memory, KonfAI measures what the forward
needed and cuts the axis into the fewest equal patches that fit, usually in one retry. A patch size without
`0` is never changed.

### Preprocessing must match training

Use the same input preprocessing as training, including normalization masks and
intensity ranges. A mismatch can change predictions without causing an execution error.
Check `Prediction.yml` against the training configuration before using a checkpoint.

## `outputs_dataset`

```yaml
outputs_dataset:
  Head:Tanh:
    OutputDataset:
      name_class: OutputDataset
      group: sCT
      same_as_group: MR:MR
      reduction: Mean
```

The key is the model output to save ({doc}`../reference/components/models`).

| Field | Effect |
| --- | --- |
| `name_class` | The writer class (`OutputDataset`). |
| `group` | The name of the written group. |
| `dataset_filename` | Where to write, and in which format. An output named as the inputs' folder (`./Dataset`) is written as a store when they are stores (OME-Zarr, DICOM). |
| `exact_format` | `false` by default. `true`: the output keeps the format `dataset_filename` names, whatever the inputs'. `konfai-apps --output-format` sets it. |
| `same_as_group` | `source:destination` groups whose geometry the output takes. |
| `before_reduction_transforms` | Transforms applied to each copy before the copies are merged. |
| `reduction` | How the test-time augmentation copies are merged (`Mean`, `Vote` for labels, …). |
| `after_reduction_transforms` | Transforms after the merge. |
| `final_transforms` | Transforms just before writing (an `Argmax`, an inverse normalisation). |
| `attributes` | Header values to set, as `key=value` (`key=` removes one). |
| `state` | `false` by default. `true`: a prediction session keeps this output for the case's next prediction (`from_output`) and does not hand it back; a batch prediction writes it as any other. |
| `box_fill` | Unset by default. A value: the network answers with a box of its case and not the case, and records the box on it (`konfai.network.prompted.boxed`); the output is the answer put back in the case, this value around it. The case is one patch, without test-time copies. |
| `patch_combine` | How overlapping patches are blended: `Trim` (default), `Mean`, `Cosinus`, `Gaussian` (`sigma_scale`, default `0.125`; under `placement: end` a patch's weight is floored at `0.001`). Label maps take only `Trim`. `MostConfident` (`ignore_classes`) blends nothing: a patch of class probabilities leaves a label map, each voxel the class of the patch surest of it, and several models under `combine: Concat` leave one each. |

`GaussianFloat16` is a `patch_combine` too: a Gaussian window (`sigma_scale`, default `0.125`) whose sums are
kept in float16. Give the model `full_precision_outputs` so nothing rounds before it.

A `patch_combine` can also be a class of your own, named by classpath (`fusion:MostConfident`). Subclass
`konfai.data.patching.Fold` and write:

- `fold(held, patch)`: what the voxels a patch covers hold once the patch is folded in;
- `enter(patch)`: what a patch of the model's output is folded as (by default, the tensor itself);
- `leave(held)`: what is written (by default, the tensor itself).

All three read one voxel at a time, so the output still streams. With several `--models`, their outputs go
through `combine` first, then `enter`.

### Writing a layer as it is

`OutputDataset` writes an output on the grid of an input group (`same_as_group`) and undoes that group's
transforms. To write an output that lives on a grid of its own, such as an intermediate layer or features
at a lower resolution, use `OutputLayerDataset`:

```yaml
outputs_dataset:
  UNetBlock_0:UNetBlock_1:DownConvBlock:Activation_1:   # features after the first pooling, half size
    OutputDataset:
      name_class: OutputLayerDataset
      group: Features
```

It takes the same keys except `same_as_group`. No input transform is undone.
The output keeps the case's origin and scales its spacing by the ratio between
the input and layer sizes: a layer half the input's size gets twice the spacing.
With several patches, their positions must scale to whole voxels.

`OutputDataset` writes completed slabs as patches arrive when it can
({doc}`../usage/large-images`). `OutputLayerDataset` assembles the layer output
in memory and refuses an output whose estimated size exceeds `memory_budget`.

The first output voxel is placed on the first input voxel. This matches some
strided convolutions, but the writer does not infer the layer's actual sampling
grid from its stride, crop or padding. Pooling can shift voxel centres. Check the
physical alignment before using an intermediate layer as a registered medical image.

## Examples

- `examples/Segmentation/Prediction.yml`
- `examples/Synthesis/Prediction.yml`

Next: {doc}`evaluation`, to score the predictions.
