# Training configuration

Training is configured under the `Trainer` root, in `Config.yml`. This page shows how to start and resume
training, then lists every key.

```yaml
Trainer:
  Model:
    classpath: UNet.yml
    UNet:
      ...
  Dataset:
    ...
  train_name: SEG_BASELINE
  epochs: 100          # examples/Segmentation ships 5, so a first run finishes quickly
```

## Running it

```bash
konfai TRAIN -y --gpu 0 --config Config.yml
```

Without a GPU, use `--cpu 1` instead of `--gpu 0`.

Add `-tb` to start TensorBoard; KonfAI prints the address to open. TensorBoard has no authentication, so it
listens on `127.0.0.1` only. From a remote machine, forward the port with
`ssh -N -L <port>:127.0.0.1:<port> user@server`, or set `KONFAI_TENSORBOARD_HOST`. Without the `tensorboard`
extra, training still runs, without the curves.

Checkpoints go to `Checkpoints/<train_name>/`, curves and the resolved config to `Statistics/<train_name>/`
(`--checkpoints-dir` and `--statistics-dir` move them).

### Resuming

```bash
konfai RESUME -y --config Config.yml --model Checkpoints/SEG_BASELINE/resume_latest.pt
```

- `resume_latest.pt` is the latest checkpoint saved at the end of an epoch. Resuming from it continues
  exactly where training stopped: optimizer, schedulers, EMA, early stopping and random generators included.
- A checkpoint saved in the middle of an epoch holds weights for prediction and cannot be resumed.
- `epochs` counts from the start of training: to train longer, raise it.
- An early stop is decided again with the configured `patience`: raise it to train on.
- A save after a crash is named `crash_<date>.pt`. KonfAI never deletes it.

The resumed run is bit for bit the same on the CPU with `num_workers: 0` and no augmentation; otherwise it
continues at the next epoch and says the replay is not exact.

### Changing a run while it trains

The learning rate, the validation interval and the losses can change without a restart. Add a loss, remove one, or
change its weight or any of its arguments: training continues from the same weights, with the new setting, at the next
iteration (within 20 iterations on several GPUs). KonfAI Studio does it from the training's page, an agent with the
`control_training` tool of the [MCP server](../usage/mcp.md). A script writes the request itself, in
`Statistics/<train_name>/control.json`:

```json
{
  "revision": 1,
  "set_parameters": {
    "Trainer.Model.UNet.optimizer.lr": 0.0005,
    "Trainer.Model.UNet.outputs_criterions.UNetBlock_0:Head:Conv.targets_criterions.SEG.criterions_loader.CrossEntropyLoss.schedulers.Constant.value": 0.5,
    "Trainer.Model.UNet.outputs_criterions.UNetBlock_0:Head:Softmax.targets_criterions.SEG.criterions_loader.FocalLoss": {}
  }
}
```

- Each entry is a path of the config and its new value; `null` removes the key. A `.` inside a name is written `%2E`.
- Raise `revision` with each request. The run's log answers it, with what changed or why nothing did.
- A request that cannot be met changes nothing: an unknown argument, no loss left, a metric early stopping monitors.
- The config kept in `Statistics/<train_name>/` follows the run, and lists every change under `Interventions`: when, by
  whom, from what to what. A checkpoint keeps the same list: `RESUME` brings the run to the changes its checkpoint was
  trained under, whether you give it the first config or the one kept there.
- Adding a loss, removing one or changing its arguments changes what the score sums, as a loss that starts late (`start`)
  or ends (`stop`) does: the best checkpoint so far is kept, and the search for the best, early stopping and a plateau
  schedule start again. A change of weight does not.

### Seeds and the validation split

Without `manual_seed`, training draws a seed and records it in `Statistics/<train_name>/Seed.txt`. `RESUME`
reads it back, and setting `manual_seed` to it replays the run.

The train/validation split is drawn on the cases found at each launch. If cases were added, removed or
renamed, `RESUME` warns and names the cases that changed side. To keep a split fixed, give `validation` as a
list of case names.

### Cross-validation

Write the held-out cases of each fold in a text file, one name per line. Train once per fold, with its file and a
name of its own:

```yaml
Trainer:
  train_name: FOLD_0
  Dataset:
    validation: ./folds/fold_0.txt
```

Then `konfai PREDICTION --models` takes the checkpoints of all the folds and combines them as an ensemble. An
assistant connected to the {doc}`MCP server <../usage/mcp>` can write the files with `generate_folds`.

## Top-level fields

| Field | Default | Effect |
| --- | --- | --- |
| `Model` | | The model (below). |
| `Dataset` | | The data (below). |
| `train_name` | `TRAIN_01` | Names the run and its output folders. |
| `manual_seed` | `null` | Seeds the model, the split and the batch order. `null` draws one and records it. |
| `epochs` | `100` | Number of epochs. |
| `it_validation` | `null` | Validate and save every N iterations. `null`: once per epoch. |
| `it_lr_update` | `null` | Step the schedulers every N batches. `null`: once per epoch. |
| `autocast` | `false` | Mixed precision. Measure speed and numerical differences on your model and hardware. |
| `channels_last` | `false` | Channels-last memory layout. Faster on some models and slower on others: measure it with `benchmarks/perf/bench_train_step.py`. |
| `cudnn_benchmark` | `false` | Let cuDNN pick the fastest kernels even with a seed, at the cost of an exact replay. |
| `torch_compile` | `false` | Compile the network with `torch.compile`. Compilation adds startup cost; speed depends on the model and hardware. |
| `gradient_checkpoints` | `null` | Modules to run with gradient checkpointing (less memory, more compute). |
| `gpu_checkpoints` | `null` | Modules to place on other GPUs. |
| `ema_decay` | `0` | Keep an exponential moving average of the weights when above 0. |
| `data_log` | `null` | Groups or outputs to log as images in TensorBoard. |
| `EarlyStopping` | `null` | Stop when the score stops improving (below). |
| `save_checkpoint_mode` | `BEST` | `BEST` keeps the checkpoint with the lowest validation loss, `ALL` keeps every save. |

### `EarlyStopping`

| Field | Default | Effect |
| --- | --- | --- |
| `monitor` | `null` | The logged losses or metrics summed into the score, each from its `start` to its `stop`. `null`: the losses. |
| `patience` | `10` | Validations without improvement before stopping. |
| `min_delta` | `0.0` | The smallest change that counts as an improvement. |
| `mode` | `min` | `min` or `max`: the direction that improves. |

## `Trainer.Model`

A `classpath` selects the model; its arguments go in a section named after the class:

```yaml
Model:
  classpath: UNet.yml
  UNet:
    optimizer:
      name: AdamW
      lr: 0.001
```

| Field | Effect |
| --- | --- |
| `classpath` | The model: a catalog `.yml`, a Python class, or `default\|<Name>.yml` ({doc}`../reference/components/models`). |
| `optimizer` | `name` is a `torch.optim` class; the other keys are its arguments. |
| `schedulers` | Learning-rate schedulers, by name. |
| `outputs_criterions` | The losses and metrics, by model output (below). |
| `ModelPatch` | A second level of patching inside the network ({doc}`../usage/large-images`). |
| `dim` | 2 or 3. |
| `allow_head_resize` | Let a checkpoint with a different number of classes initialise the part that matches. |
| `pretrained_from` | Start from another framework's weights ({doc}`../reference/components/models`). |
| `graphs` | Sub-networks KonfAI Edge runs as graphs of their own, their forward handed to the app's extension ({doc}`../reference/components/models`); training ignores it. |

On a GPU the optimizer uses its fused step when torch has one; `fused: false` keeps the default one.

### `outputs_criterions`

Losses and metrics are attached to named outputs of the model:

```yaml
outputs_criterions:
  UNetBlock_0:Head:Conv:
    targets_criterions:
      SEG:
        criterions_loader:
          CrossEntropyLoss:
            is_loss: true
            schedulers:
              Constant:
                nb_step: 0
                value: 1
```

- The key is a path in the model's graph (`UNetBlock_0:Head:Conv`).
- `targets_criterions` names the target: a dataset group, or another output by its path.
- `criterions_loader` lists the criteria. Each takes `is_loss`, `group` (criteria of one group are summed),
  `start` and `stop` (the iterations it is active), `accumulation`, `schedulers` (its weight over time), and
  its own arguments.
- Without `is_loss`, a criterion takes its own role: a loss, except `PSNR` and `SSIM`, which are metrics.

An output can carry several criteria: `examples/Segmentation` puts a cross entropy on
`UNetBlock_0:Head:Conv` and a Dice loss on `UNetBlock_0:Head:Softmax`. A model with no loss is refused.

## `Trainer.Dataset`

| Field | Default | Effect |
| --- | --- | --- |
| `dataset_filenames` | `["default\|./Dataset:mha"]` | Where the cases are ({doc}`index`). |
| `groups_src` | | The groups to load and their transforms (below). Required in practice. |
| `augmentations` | `null` | Augmentations ({doc}`../reference/components/transforms`). |
| `inline_augmentations` | `false` | Build augmented copies when they are needed, drawing them again each epoch. |
| `Patch` | | Patch extraction (below). |
| `memory_budget` | `auto` | Memory for the data: the dataset stays in RAM if it fits, otherwise it streams (below). |
| `subset` | `null` | Which cases to use: a case-list file, a list of names, or a `start:end` slice. |
| `batch_size` | `1` | Batch size. |
| `num_workers` | `null` | DataLoader workers. `null`: 0 when the dataset is in RAM, up to 4 when it streams. |
| `pin_memory` | `false` | Pinned host memory for faster copies to the GPU. |
| `prefetch_factor` | `null` | Batches prepared ahead per worker (2 by default). |
| `persistent_workers` | `null` | Keep workers between epochs (yes by default; off with inline augmentations). |
| `validation` | `0.2` | A share of the cases, or a list or file of case names. |
| `validation_augmentations` | `false` | Also validate on augmented copies. |
| `shuffle` | `true` | Shuffle the training order. |
| `shuffle_window` | `null` | Keep only this many cases in play at a time (below). |

### `Patch`

| Field | Default | Effect |
| --- | --- | --- |
| `patch_size` | `[128, 128, 128]` | The patch the model sees. A `0` lets KonfAI size that axis; `[]` is the whole case, 2-D or 3-D. |
| `min_size` | `null` | One size per axis: a free (`0`) axis shorter than it is padded up to it. `patch_size: [1, 0, 0]` with `min_size: [1, 288, 288]` reads each slice whole, a small one in the window the network was trained on. `null`: a free axis keeps the case's own size. |
| `overlap` | `null` | Overlap between patches: voxels, a fraction, `"20%"`, or one per axis. `null`: 20%. |
| `pad_value` | `null` | What pads a patch past the volume (after it under `placement: pad`, half before and half after otherwise). `null`: the data's minimum; `edge`: the volume's edge voxel. |
| `placement` | `pad` | Where the patches of an axis sit. `pad`: every `patch - overlap` voxels, the last one cut at the volume's end and padded. `end`: the same step, the last one moved back to end on the last voxel. `spread`: the fewest patches that cover the axis at that step, spread evenly from its first voxel to its last. Under `end` and `spread` only an axis shorter than the patch is padded. A copy `Flip` mirrors is cut on the same windows under `spread`, mirrored with it. |
| `extend_slice` | `0` | 2.5-D: neighbouring slices added as channels (with `patch_size[0] == 1`). |
| `mode` | `tile` | What a prediction does with a case over `max_voxels`: `tile` cuts it into patches, `resample` runs it whole on a coarser grid. See {doc}`prediction`. |
| `max_voxels` | `null` | The voxels a patch (`tile`) or a case's coarse grid (`resample`) holds. `null`: sized from the two costs below. |
| `vram_bytes_per_voxel`, `ram_bytes_per_voxel` | `null` | What a voxel costs on the GPU and in RAM. With `max_voxels` unset, KonfAI sizes the pass to the tighter of the free GPU memory and the process's RAM budget. |

With a `0` in `patch_size`, KonfAI starts from the whole axis and, on a GPU out-of-memory at the first step,
restarts with the fewest equal patches that fit. A size without `0` is never changed.

### Loading: in RAM or streamed

KonfAI estimates the dataset's size from the image headers:

- if it fits `memory_budget`, every case is loaded and preprocessed once and kept in RAM (the default for
  most datasets);
- otherwise each patch is read from its region of the file (**stream**), or, for a case whose transforms
  need the whole volume, the case is loaded into a small buffer.

The decision and the numbers behind it are printed at startup. A budget below the dataset's size forces
streaming.

| `memory_budget` | Read as |
| --- | --- |
| `24` | 24 GiB |
| `"24GB"`, `"512MB"` | powers of 10 |
| `"32GiB"`, `"512MiB"` | powers of 2 |
| `"1024b"` | bytes |
| `auto` (default) | 80% of the memory (or of the container's limit), split between the processes on the machine |

The budget is per process. The estimate counts 4 bytes per voxel and one copy per augmentation: leave some
headroom.

`shuffle_window` helps a streamed dataset whose cases must be loaded whole. Shuffling all patches reloads a
case for almost every patch. With a window, KonfAI keeps `shuffle_window` cases in play and shuffles their
patches together, so each case is read about once per epoch. It works with several GPUs.

### `groups_src`

Each source group on disk gives one or more tensors:

```yaml
groups_src:
  CT:
    groups_dest:
      CT:
        transforms:
          Standardize:
            lazy: false
            mean: None
            std: None
            mask: None
            inverse: false
        patch_transforms: None
        is_input: true
```

- `transforms` preprocesses the case. When the dataset streams, it is replayed on each region.
- `patch_transforms` runs on each patch.
- `is_input` marks the model's inputs; the other groups are targets.

Without `transforms`, the group reaches the model as stored.

## Examples

- `examples/Segmentation/Config.yml`
- `examples/Synthesis/Config.yml`
- `examples/Synthesis/Config_GAN.yml`

Next: {doc}`prediction`, to predict with the trained model.
