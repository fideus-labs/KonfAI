# Examples

Every example here except the Quickstart is a notebook you can open and run top to bottom. Each one
downloads or generates its own data, runs the KonfAI commands, and ends by showing you the result.

They all work from a fresh environment, including Google Colab: click the badge in any example's
README, then *Runtime > Run all*.

## Start here

Start with [`Segmentation/TwoClasses`](Segmentation/TwoClasses/), the
[Quickstart](https://konfai.readthedocs.io/en/latest/quickstart.html). It trains, predicts and
evaluates a two-class segmentation on four synthetic cases, on one CPU, and checks every file it
writes. It is the one example you run from a shell rather than a notebook.

## The framework examples

These four use the framework directly: a YAML config and the `konfai` CLI.

| Example | What you get | Time on a GPU |
|---|---|---|
| [`Registration`](Registration/) | Train a `VoxelMorph` to align real pelvis CT slices, and measure how much of a *known* deformation it recovered. | ~3 min |
| [`Segmentation`](Segmentation/) | Train a UNet on five pelvis CT cases, predict the labels, score them with Dice. | ~7 min |
| [`Synthesis`](Synthesis/) | Turn an MR volume into a synthetic CT, scored with MAE / PSNR / SSIM inside the body mask. | ~7 min |
| [`Transform`](Transform/) | Fold a cohort into one template, and expand each case into drawn copies: dataset preparation. | ~1 min, CPU |

Which one to open first:

- `Registration` is the shortest way to see the whole `TRAIN -> PREDICTION -> EVALUATION` loop.
- `Segmentation` is the best template to copy for your own data.
- `Synthesis` shows a custom Python model, a perceptual loss, test-time augmentation, and an
  optional GAN variant.
- `Transform` is the quickest. It prepares a dataset, with nothing to train and nothing to download.

The training runs are short: long enough to see the pipeline work end to end, too short to produce
a usable model. Each README says what score to expect and which key to raise.

## Then: run a published model

These examples need no training and no config. Each one is a KonfAI **app**: a model published on
the Hugging Face Hub behind a single command. The model downloads on first use, so allow a few
hundred MB and prefer a GPU.

| Example | Command | Task |
|---|---|---|
| [`TotalSegmentator`](TotalSegmentator/) | `totalsegmentator-konfai segment total` | whole-body CT segmentation |
| [`MRSegmentator`](MRSegmentator/) | `mrsegmentator-konfai segment` | multi-organ MR segmentation |
| [`ImpactSeg`](ImpactSeg/) | `impact-seg-konfai segment coarse-3d` | multimodal / multi-organ segmentation |
| [`ImpactSynth`](ImpactSynth/) | `impact-synth-konfai synthesize MR` | synthetic CT from MR or CBCT |
| [`ImpactReg`](ImpactReg/) | `impact-reg-konfai register FireANTs#syn` | register two real patients, scored on their reference labels |

`ImpactReg` aligns two different patients, so there is no known deformation to compare with. It
scores the result on labels instead: it propagates one patient's 41-label reference through the
recovered displacement field and measures its Dice against the other patient's reference.

## Two more notebooks

- [`BringYourModel`](BringYourModel/) trains and runs a model you already have, through
  `konfai.train_model` and `konfai.predict_model`, with no YAML.
- [`LargeImages`](LargeImages/) reads a 2.4 GB public OME-Zarr volume from S3 chunk by chunk, then
  streams one of its levels to a local file under a memory budget.

## Demo data

The public demo dataset lives on the Hugging Face Hub at
[`VBoussot/konfai-demo`](https://huggingface.co/datasets/VBoussot/konfai-demo). It provides a
`Segmentation/` subset (pelvis CT with a 41-label reference) and a `Synthesis/` subset (paired MR /
CT / body mask). Every notebook fetches what it needs, and the Hub caches it after the first run.
`Registration` and `ImpactReg` both build on the pelvis CT.

## Running from the command line instead

The notebooks only call the CLI, so you can run the same commands by hand. From `Segmentation/`:

```bash
konfai TRAIN      -y --gpu 0 --config Config.yml
konfai PREDICTION -y --gpu 0 --config Prediction.yml --models Checkpoints/SEG_BASELINE/[0-9]*.pt
konfai EVALUATION -y          --config Evaluation.yml
```

`SEG_BASELINE` is that example's `train_name`; `Registration` uses `REG_BASELINE` and `Synthesis`
`TRAIN_01`. A checkpoint is named after the moment it was written, so the glob saves you looking
the file name up. The glob starts with a digit to match that dated file only. `resume_latest.pt`
beside it is a training continuation, and naming both would run an ensemble of the two.

Each run writes a workspace keyed by `train_name`: `Checkpoints/`, `Statistics/` (TensorBoard logs
and the resolved config), `Predictions/`, and `Evaluations/` (the metric JSON).

## Where to go next

- Adapt an example to your own dataset: each example's `README.md` lists the fields to change first.
- Package a mature workflow as an app of your own: see [`apps/`](../apps/).
- Drive KonfAI from an LLM agent: see [`konfai-mcp/`](../konfai-mcp/).
