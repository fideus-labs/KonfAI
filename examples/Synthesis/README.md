# Synthesis Example

This example trains a model that turns an MR volume into a synthetic CT, predicts with it, and scores
the result inside the body mask. It shows how KonfAI combines YAML configs with local Python code: a
custom model loaded through `classpath`, a custom postprocessing transform, and a GAN variant that
shares its prediction and evaluation configs with the baseline. The same structure adapts to CBCT to
CT or to another paired image-to-image task.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fideus-labs/KonfAI/blob/main/examples/Synthesis/Synthesis_demo.ipynb)

**To run it**, open `Synthesis_demo.ipynb` and run every cell. It downloads the demo
data, trains, predicts, evaluates, and plots the synthetic CT beside the real one.

The generator wraps `segmentation_models_pytorch`, which the base install does not include. The
notebook installs `konfai[smp]` for you. Install it yourself before you run from the command line.

## What you will find in this folder

```text
examples/Synthesis/
├── Config.yml
├── Config_GAN.yml
├── Prediction.yml
├── Evaluation.yml
├── Model.py
├── UNetpp5.yml
├── README.md
├── Synthesis_demo.ipynb
└── UnNormalize.py
```

- `Config.yml`: training
- `Config_GAN.yml`: GAN training, with a 2D generator and a 3D discriminator
- `Prediction.yml`: inference, for a baseline checkpoint or for the generator of a GAN checkpoint
- `Evaluation.yml`: evaluation, for both variants
- `Model.py`: the baseline `UNetpp5`, the `Discriminator`, and the full `Gan`
- `UNetpp5.yml`: the baseline `UNetpp5` generator as a declarative YAML (same layers, different state names)
- `UnNormalize.py`: a local custom postprocessing transform

## Demo dataset

The public demo dataset is hosted on Hugging Face:

- `https://huggingface.co/datasets/VBoussot/konfai-demo`

The notebook fetches it. To fetch the demo subset by hand, use the Hugging Face CLI:

```bash
python -m pip install -U "huggingface_hub[cli]"
hf download VBoussot/konfai-demo \
  --repo-type dataset \
  --include "Synthesis/**" \
  --local-dir Dataset
mv Dataset/Synthesis/* Dataset/
rmdir Dataset/Synthesis
rm -rf Dataset/.cache
```

Your local layout then looks like this:

```text
examples/Synthesis/
├── Dataset/
│   ├── CASE_001/
│   │   ├── MR.mha
│   │   ├── CT.mha
│   │   └── MASK.mha
│   └── ...
├── Config.yml
├── Config_GAN.yml
├── Prediction.yml
├── Evaluation.yml
├── Model.py
└── UnNormalize.py
```

The example uses three groups:

- `MR`: the model input
- `CT`: the ground-truth target
- `MASK`: the mask used for preprocessing and masked evaluation

## Quick start

`Synthesis_demo.ipynb` runs all three steps below and plots the result. To do it by hand instead, run
every command from this directory:

```bash
cd examples/Synthesis
pip install "konfai[smp]"   # the generator wraps segmentation_models_pytorch
```

### 1. Train

```bash
konfai TRAIN -y --gpu 0 --config Config.yml
```

Without a GPU, use `--cpu 1` instead of `--gpu 0`.

This creates `Checkpoints/TRAIN_01/` and `Statistics/TRAIN_01/`.

### 2. Predict

A checkpoint is named after the moment it was written, and this example keeps only the best one, so
a glob on the date matches exactly one file. `resume_latest.pt` beside it is a training continuation,
not a model to predict with.

```bash
konfai PREDICTION -y --gpu 0 --config Prediction.yml --models Checkpoints/TRAIN_01/[0-9]*.pt
```

This creates `Predictions/TRAIN_01/`.

### 3. Evaluate

```bash
konfai EVALUATION -y --config Evaluation.yml
```

This creates `Evaluations/TRAIN_01/`.

## How good is the demo result?

`epochs: 1` is sized so the notebook finishes. One pass over the two demo cases takes about six minutes
on a GPU and reaches roughly:

| Metric (inside `MASK`) | Value |
|---|---|
| MAE  | ~98 HU |
| PSNR | ~26.5 dB |
| SSIM | ~0.92  |

That is a demonstration, not a trained model. Real training is 100 epochs on far more than two cases:
raise `epochs` in `Config.yml`.

### The prediction transforms must mirror the training transforms

`Config.yml` standardizes the MR on whole-volume statistics (`Standardize` with `mask: None`). If
`Prediction.yml` standardizes inside the body mask instead, the network receives an intensity scale it
never saw in training. The same checkpoint then scores **409 HU instead of 98**, four times worse, with
no error message. Training with the masked statistics does not fix it: measured on this data, it lands
at 143 HU.

Whatever preprocessing you change, change it in both files.

## Two ways to define the model

The baseline generator ships in both forms, like the Segmentation UNet: swap the
`classpath` in `Config.yml`. A YAML model reads the block named after its file, so both forms read
the same `Trainer.Model.UNetpp5` block, and both expose the `Head:Tanh` output. They hold the same
layers under different state names, so a checkpoint trained with one form does not load into the
other:

```yaml
Model:
  classpath: Model:UNetpp5  # Python form (Model.py)
  # classpath: UNetpp5.yml  # declarative form: the same smp UNet++ + Tanh, node-for-node
```

`UNetpp5` wraps `segmentation_models_pytorch.UnetPlusPlus` (a ResNet-34-encoder UNet++, ~117
conv layers) with a `Tanh` head, so `UNetpp5.yml` is large. It shows that an encoder-backed model
can be fully declarative. To declare the smp backbone compactly, use
`classpath: segmentation.smp.SMP` with `arch` and `encoder_name` as parameters.

The GAN (`Config_GAN.yml`) stays in Python: `Gan` composes a generator and a discriminator
with its own adversarial `forward`, which a feed-forward graph cannot express. As a rule, write a
feed-forward graph in YAML, and a model with a custom `forward` or a multi-network training loop in
Python.

## GAN variant

`Config.yml` trains `Model:UNetpp5` directly. `Config_GAN.yml` trains `Model:Gan`, which contains the
same `UNetpp5` generator plus a 3D discriminator. Both come from `Model.py`.

The generator class is named `UNetpp5` in both variants, so the same `Prediction.yml` reloads either a
baseline checkpoint from `TRAIN_01` or the generator weights saved inside a GAN checkpoint from
`TRAIN_GAN_01`.

### Why there are two patch definitions

`Config_GAN.yml` declares two patching scopes in the same model graph:

- `Dataset.Patch` is the 3D patch given to the whole GAN, a chunk like `[32, 128, 128]`. The
  discriminator judges that chunk in 3D.
- `Model.Gan.UNetpp5.ModelPatch` is the generator's own patch. It reprocesses that chunk as
  `[1, 128, 128]` with `extend_slice: 4`, so the generator predicts a 2D slice with its neighboring
  slices as 2.5D context.

### What `;accu;` means here

The `;accu;` marker names a module's patch-wise outputs, before re-assembly:

- `Generator_A_to_B:;accu;Head:Tanh` receives the generator's reconstruction loss.
- `Discriminator_pB:Head:Conv` runs after the generator output has been re-assembled as a 3D chunk.

The generator predicts slice-wise patches, KonfAI accumulates and re-assembles them into a 3D chunk,
and the 3D discriminator receives that chunk.

### GAN commands

Train the GAN variant:

```bash
konfai TRAIN -y --gpu 0 --config Config_GAN.yml
```

As written, this config needs more than 24 GB of GPU memory. With a chunk of 16 slices
(`Dataset.Patch.patch_size: [16, 128, 128]`) and `strides = [2, 2, 1, 1, 1]` in the `Discriminator` of
`Model.py`, it trains in 16.6 GB.

Set `train_name` in `Prediction.yml` to `TRAIN_GAN_01`, so the outputs are written to the right folder.
Then predict with the generator weights saved inside the GAN checkpoint:

```bash
konfai PREDICTION -y --gpu 0 --config Prediction.yml --models Checkpoints/TRAIN_GAN_01/[0-9]*.pt
```

In `Evaluation.yml`, point both `train_name` and the prediction folder to `TRAIN_GAN_01`, then evaluate:

```bash
konfai EVALUATION -y --config Evaluation.yml
```

## Pretrained models

To test inference without training, use the pretrained models from:

- `https://huggingface.co/VBoussot/Synthrad2025`
- `https://huggingface.co/VBoussot/ImpactSynth`

The `Synthrad2025` repository holds challenge checkpoints, which also serve as an example of ensemble
prediction.

## What to adapt for your own project

The fields you will usually change first:

1. `dataset_filenames`
2. input and target groups
3. preprocessing transforms
4. patch size
5. batch size
6. model class and model hyperparameters
7. losses and monitored metrics
8. `train_name`

Once a workflow is mature, you can package it as a KonfAI app. For a ready-to-use synthesis app, see
`apps/impact_synth`.
