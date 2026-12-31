# Prediction configuration

`konfai PREDICTION` reads `Prediction.yml`, whose first key is `Predictor`:

```bash
konfai PREDICTION -y --gpu 0 --config Prediction.yml --models Checkpoints/MY_RUN/<date>.pt
```

`--models` takes the checkpoint named after its date in `Checkpoints/<train_name>/`, not `resume_latest.pt`. The outputs
are written in `Predictions/<train_name>/Dataset/<case>/`.

```yaml
Predictor:
  train_name: MY_RUN
  Model: ...            # the same as in Config.yml, without the losses and the optimizer
  Dataset: ...          # the same images and the same transforms
  outputs_dataset: ...  # what to write
```

```{important}
Prepare the images exactly as in the training: same transforms, same values. A difference gives wrong results without
any error.
```

A case already written is skipped. `-y` predicts every case again. If the config or the checkpoints changed since, the
run is refused and says what differs. A file that cannot be read is set aside: the other cases are predicted, then the
run fails and names it.

## `outputs_dataset`

Each key is an output of the network ({doc}`../reference/components/models`), and says how to write it:

```yaml
outputs_dataset:
  UNetBlock_0:Head:Softmax:
    OutputDataset:
      dataset_filename: Dataset:mha     # the folder and the format
      group: PRED                       # the name of the file: PRED.mha
      same_as_group: CT:CT              # the image whose grid the output takes
      final_transforms:
        Argmax: {}
        TensorCast: {dtype: uint8, inverse: false}
```

| Key | Effect |
| --- | --- |
| `dataset_filename` | Where to write, and in which format. An output named as the inputs' folder (`./Dataset`) is written as a store when they are stores (OME-Zarr, DICOM). |
| `group` | The name of the written image. |
| `same_as_group` | The input whose size, spacing and origin the output takes, as `source:destination`. The transforms of that input are undone, unless they say `inverse: false`. |
| `final_transforms` | Transforms just before writing, such as `Argmax` or an inverse normalisation. |
| `patch_combine` | How overlapping patches are blended: `Trim` (default), `Mean`, `Cosinus` or `Gaussian`. See {ref}`below <patch-combine>`. |
| `reduction` | How the copies of a test-time augmentation are merged: `Mean`, `Vote` for labels… |
| `before_reduction_transforms`, `after_reduction_transforms` | Transforms before and after that merge. |
| `attributes` | Values to write in the header, as `key=value`. `key=` removes one. |
| `exact_format` | `true` keeps the format of `dataset_filename`, whatever the inputs'. |
| `name_class` | The class that writes: `OutputDataset`, or `OutputLayerDataset` ({ref}`below <output-layer>`). |
| `state`, `box_fill` | For {doc}`tools that answer to prompts <../usage/external-tools>`. |

## `Dataset`

{doc}`index` explains `dataset_filenames`, `groups_src` and `subset`. A prediction adds:

| Key | Effect |
| --- | --- |
| `batch_size` | Patches per batch. `0`, the default, measures what the GPU can hold. A batch too large is halved. |
| `Patch` | How the image is cut (below). |
| `augmentations` | Test-time augmentation: the image is also predicted flipped, for example, and the results are merged. With `Flip`, 7 copies give the seven mirrors of a 3D image. |
| `num_workers` | Loading processes. `null`: 0, or up to 4 when the format cannot be read by region. Each one holds a case in memory. |
| `pin_memory`, `prefetch_factor`, `persistent_workers` | As in {doc}`training`. |

### `Patch`

The keys are those of the training ({ref}`patch-keys`): `patch_size`, `overlap`, `extend_slice`, `pad_value`,
`min_size`, `placement`, `mode`, `max_voxels`, `vram_bytes_per_voxel` and `ram_bytes_per_voxel`.

A `0` in `patch_size` takes the whole axis, and KonfAI cuts it when the GPU runs out of memory:

```yaml
Patch:
  patch_size: [0, 0, 0]   # the whole image when it fits; [1, 0, 0] for whole 2D slices
  overlap: 0
```

A size without `0` is never changed. With `mode: resample`, an image too large is predicted whole on a coarser grid and
the result is brought back to its own grid. With `mode: whole`, it is predicted as it is, and the run stops where the
memory runs out.

## Several models

```bash
konfai PREDICTION -y --gpu 0 --config Prediction.yml --models fold_0.pt fold_1.pt fold_2.pt
```

`combine` says how their outputs are merged: `Mean` (default), `Median`, `Std`, `Vote`, `Concat`, or a
{doc}`class of your own <../usage/custom-models>`. For a segmentation, write the `Softmax` output with an `Argmax` in
`final_transforms`, so that the probabilities are averaged before the labels are chosen. To merge label maps, use `Vote`:
`Mean` refuses them.

## `Predictor`

| Key | Default | Effect |
| --- | --- | --- |
| `Model`, `Dataset`, `outputs_dataset` | | The blocks above. |
| `train_name` | | Names the folder `Predictions/<train_name>/`. |
| `combine` | `Mean` | How several models are merged. |
| `autocast` | `false` | Mixed precision. A few labels may change at the borders. |
| `manual_seed` | `null` | Seed of the test-time augmentation. |
| `data_log` | `null` | Outputs shown in TensorBoard. |
| `gpu_checkpoints` | `null` | Modules to place on other GPUs. |
| `checkpoint_cache_gib` | `1.0` | Memory that keeps the checkpoints of an ensemble loaded, for each process. `0` keeps none. |
| `torch_compile` | `false` | Compile the network: worth it on long runs only. |
| `channels_last` | `false` | A little faster with `autocast`, on some networks. |
| `cudnn_benchmark` | `false` | Fastest GPU kernels even with a seed; the run is then no longer replayed exactly. |

## Special cases

(patch-combine)=
### Blend the patches your way

`Gaussian` takes `sigma_scale` (`0.125` by default). `GaussianFloat16` does the same with half the memory; give the
network `full_precision_outputs` with it. A label map takes only `Trim`. `MostConfident` turns patches of class
probabilities into a label map: each pixel takes the class of the patch that is the surest (`ignore_classes` leaves some
out). With several models and `combine: Concat`, it writes one map per model.

To write your own, subclass `konfai.data.patching.Fold` and name it by classpath (`fusion:MyFold`):

- `fold(held, patch)` merges a patch into what is held for its pixels;
- `enter(patch)` changes a patch before that, and `leave(held)` changes the result before it is written. Both are
  optional.

Each works on one pixel at a time, so the output can still be written as it comes. With several models, `combine` comes
first.

(output-layer)=
### Write a layer of the network

`OutputDataset` puts an output on the grid of an input. For features at a lower resolution, use `OutputLayerDataset`,
which takes the same keys except `same_as_group`:

```yaml
outputs_dataset:
  UNetBlock_0:UNetBlock_1:DownConvBlock:Activation_1:   # features after the first pooling, half size
    OutputDataset:
      name_class: OutputLayerDataset
      group: Features
```

The spacing follows the size: a layer of half the size gets twice the spacing. The origin stays on the first pixel of the
input, so check the alignment before you use the layer as an image: pooling can shift it. The layer is assembled in
memory, and refused when it is larger than `memory_budget`. The input's transforms are not undone.

### Get the same numbers twice

The size of a batch can change the last digits of a result, and KonfAI sizes it from the free GPU memory. To compare two
runs, set `batch_size`. With a `0` in `patch_size`, a small case predicted in the same batch as a larger one is padded to
its size, which can change about 0.1 % of its labels.

The outputs of an ensemble are averaged in half precision (float16), whose largest value is 65,504. Keep the outputs of
the network in a normalised range, and restore the scale in `final_transforms`.

### See where the time goes

A run longer than a second ends with one line: loading, network, blending, writing. When writing takes most of it, the
disk is the limit.

## Examples

`examples/Segmentation/Prediction.yml` and `examples/Synthesis/Prediction.yml` are complete files.

Next: {doc}`evaluation`, to score the predictions.
