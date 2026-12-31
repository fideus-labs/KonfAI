# Training configuration

`konfai TRAIN` reads `Config.yml`, whose first key is `Trainer`:

```bash
konfai TRAIN -y --gpu 0 --config Config.yml
```

Without a GPU, use `--cpu 1` instead of `--gpu 0`. {doc}`../getting-started/your-data` shows a short, complete
`Config.yml` that runs. This page lists every key, by block. To resume a training, change it while it runs or
cross-validate, see {doc}`training-runs`.

## `Model`

```yaml
Trainer:
  Model:
    classpath: default|UNet.yml
    UNet:                          # the class's arguments go under its name
      parameters: {dim: 2, channels: [1, 32, 64, 128, 256], nb_class: 2}
      optimizer:
        name: AdamW
        lr: 0.001
      outputs_criterions:          # the losses and metrics, below
        ...
```

| Key | Effect |
| --- | --- |
| `classpath` | The network: `default\|<Name>.yml`, a KonfAI name or a class of your own ({doc}`index`). |
| `optimizer` | `name` is a `torch.optim` class; the other keys are its arguments. |
| `schedulers` | Learning-rate schedulers, by name ({doc}`../reference/components/losses-metrics`). |
| `outputs_criterions` | The losses and metrics, for each output of the network (below). |
| `dim` | 2 or 3. |
| `pretrained_from` | Start from another framework's weights ({doc}`../reference/components/models`). |
| `allow_head_resize` | Take a checkpoint with another number of classes, and use the part that matches. |
| `ModelPatch` | Cut the image a second time inside the network, with the keys of `Patch` and `patch_combine` ({doc}`../usage/large-images`). |
| `graphs` | For KonfAI Edge only: the sub-networks it runs on their own ({doc}`../reference/components/models`). |

On a GPU the optimizer uses the faster "fused" step when PyTorch has one; `fused: false` turns it off.

### `outputs_criterions`

A loss is attached to a named output of the network, and compares it with a target:

```yaml
outputs_criterions:
  UNetBlock_0:Head:Conv:         # an output of the network
    targets_criterions:
      SEG:                       # compared with this group of the dataset
        criterions_loader:
          CrossEntropyLoss:
            is_loss: true
```

`UNetBlock_0:Head:Conv` is the output's path in the network. {doc}`../reference/components/models` gives the paths of
each network. One output can carry several losses, and several outputs can each have theirs: the example of
`examples/Segmentation` puts a cross entropy on `UNetBlock_0:Head:Conv` and a Dice on `UNetBlock_0:Head:Softmax`.
A training needs at least one loss.

Each entry of `criterions_loader` takes the arguments of its own class, and:

| Key | Effect |
| --- | --- |
| `is_loss` | `true` to train on it, `false` to only log it. Left out, `PSNR` and `SSIM` are logged and the others train. |
| `schedulers` | Its weight over time. `Constant: {value: 0.5}` halves it. |
| `start`, `stop` | The iterations between which it is active. |
| `group` | The losses of one `group` are summed. |
| `accumulation` | Accumulate its gradient over several patches. |

## `Dataset`

{doc}`index` explains the keys of every `Dataset` block: `dataset_filenames`, `groups_src`, `subset` and `validation`.
A training adds these:

| Key | Default | Effect |
| --- | --- | --- |
| `Patch` | | The patches (below). |
| `batch_size` | `1` | Patches per batch. |
| `validation` | `0.2` | The cases held out: a share, or a list or file of names. |
| `augmentations` | `null` | Random changes of the images ({doc}`../reference/components/transforms`). |
| `inline_augmentations` | `false` | Draw the augmented copies again at each epoch. |
| `validation_augmentations` | `false` | Validate on augmented copies too. |
| `shuffle` | `true` | Shuffle the patches. |
| `memory_budget` | `auto` | The memory the images may take (below). |
| `shuffle_window` | `null` | Shuffle a few cases at a time (below). |
| `num_workers` | `null` | Loading processes. `null`: 0 when the images are in memory, up to 4 otherwise. |
| `pin_memory` | `false` | Pinned memory, for faster copies to the GPU. |
| `prefetch_factor` | `null` | Batches each process prepares ahead (2). |
| `persistent_workers` | `null` | Keep these processes between epochs (yes, except with `inline_augmentations`). |

### `groups_src`

Beside `transforms` and `is_input` ({doc}`index`), a group takes `patch_transforms`: transforms applied to each patch
instead of the whole image. A group without `transforms` reaches the network as it is stored.

(patch-keys)=
### `Patch`

| Key | Default | Effect |
| --- | --- | --- |
| `patch_size` | `[128, 128, 128]` | The patch the network sees, `[z, y, x]`. `0` takes the whole axis, `[]` the whole case. |
| `overlap` | `null` | Overlap between patches: pixels (`16`), a share (`0.2` or `"20%"`), or one per axis. `null`: 20 %. |
| `extend_slice` | `0` | Give a 2D network the neighbouring slices as extra channels (with `patch_size[0]` at 1). |
| `pad_value` | `null` | What fills a patch past the image. `null`: the image's minimum. `edge`: its edge pixel. |
| `min_size` | `null` | For a `0` axis, the size under which it is padded. `patch_size: [1, 0, 0]` with `min_size: [1, 288, 288]` reads each slice whole, a small one padded to 288. |
| `placement` | `pad` | Where the patches sit. `pad`: at a regular step, the last one padded past the image. `end`: the last one moved back inside the image. `spread`: as few patches as cover the axis, evenly spaced; a copy `Flip` mirrors is cut on the same ones, mirrored with it. |
| `mode` | `tile` | In a prediction, what to do with an image over `max_voxels`: `tile` cuts it, `resample` runs it whole on a coarser grid ({doc}`prediction`). |
| `max_voxels` | `null` | The pixels a pass may hold. `null`: worked out from the free memory and the two keys below. |
| `vram_bytes_per_voxel`, `ram_bytes_per_voxel` | `null` | What a pixel costs on the GPU and in memory, when you measured it. |

With a `0` axis, KonfAI starts from the whole axis. If the GPU runs out of memory at the first step, it starts again with
the fewest equal patches that fit. A size without `0` is never changed.

### `memory_budget`

KonfAI compares the size of the dataset with the budget at startup, and prints what it decides:

- the dataset fits: every image is prepared once and kept in memory, which is the fastest;
- it does not: images are read as they are needed, by region when the format and the transforms allow it.

`auto` is 80 % of the machine's memory (or of the container's limit), shared between its processes. Write a number to
set it, for one process: `24` is 24 GiB, and `"24GB"`, `"32GiB"` or `"512MB"` work too. A small budget forces the second
way. Leave some room: the estimate counts 4 bytes per pixel and one copy per augmentation.

When cases must be loaded whole, `shuffle_window: 8` keeps eight of them at a time and shuffles their patches together,
so that each case is read about once per epoch.

## `Trainer`

| Key | Default | Effect |
| --- | --- | --- |
| `Model`, `Dataset` | | The two blocks above. |
| `train_name` | `TRAIN_01` | Names the run and its folders. |
| `epochs` | `100` | Number of epochs. |
| `it_validation` | `null` | Validate and save every N iterations. `null`: once per epoch. |
| `save_checkpoint_mode` | `BEST` | `BEST` keeps the model with the lowest validation loss, `ALL` keeps every save. |
| `EarlyStopping` | `null` | Stop when the score no longer improves (below). |
| `autocast` | `false` | Mixed precision: less GPU memory. The speed depends on the network and the card. |
| `ema_decay` | `0` | Above 0, also keep a moving average of the weights. |
| `it_lr_update` | `null` | Step the learning-rate schedulers every N batches. `null`: once per epoch. |
| `manual_seed` | `null` | Seed of the model, the split and the order. `null` draws one and records it. |
| `data_log` | `null` | Groups or outputs shown as images in TensorBoard. |
| `gradient_checkpoints` | `null` | Modules to compute again in the backward pass: less memory, more time. |
| `gpu_checkpoints` | `null` | Modules to place on other GPUs. |
| `channels_last`, `torch_compile` | `false` | Two PyTorch speed options, faster on some networks and slower on others: measure on yours. |
| `cudnn_benchmark` | `false` | Fastest GPU kernels even with a seed; the run is then no longer replayed exactly. |

### `EarlyStopping`

| Key | Default | Effect |
| --- | --- | --- |
| `monitor` | `null` | The logged losses or metrics whose sum is the score. `null`: the losses. |
| `patience` | `10` | Validations without improvement before stopping. |
| `min_delta` | `0.0` | The smallest change that counts as an improvement. |
| `mode` | `min` | `min` or `max`: the direction that improves. |

## Examples

`examples/Segmentation/Config.yml`, `examples/Synthesis/Config.yml` and `examples/Synthesis/Config_GAN.yml` are
complete files.

Next: {doc}`prediction`, to use the trained model.
