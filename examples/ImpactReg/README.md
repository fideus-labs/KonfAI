# IMPACT-Reg Example

This example registers **two different patients** with [IMPACT-Reg](https://github.com/vboussot/ImpactLoss),
run through the KonfAI runtime. The images are real pelvis CT, and the score is computed on the
patients' reference segmentations.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fideus-labs/KonfAI/blob/main/examples/ImpactReg/register_demo.ipynb)

**Run all the cells of `register_demo.ipynb`.** It downloads the public pelvis CT subset, aligns
`1PC032` onto `1PC006`, scores the result before and after, and plots both, in about one minute on a
GPU.

The `Segmentation` and `Synthesis` examples run `konfai TRAIN -> PREDICTION -> EVALUATION` themselves.
Here, a registration *preset* is a self-contained KonfAI **app**. It writes the displacement field on
the fixed grid as an ITK transform (`Transform.h5`), and the CLI derives from it the moving image
resampled onto the fixed grid (`Moved`). The `impact-reg-konfai` CLI runs one or more presets,
ensembles their fields, evaluates, and estimates uncertainty.

## What you will find in this folder

```text
examples/ImpactReg/
├── README.md
└── register_demo.ipynb
```

## How the result is scored

Both patients come with a 41-label reference segmentation. `impact-reg-konfai eval` propagates the
moving patient's labels through the recovered displacement field and measures their Dice against the
fixed patient's labels. Run it with no `--transform` for the score **before**, and with the
`Transform.h5` that `register` wrote for the score **after**.

On `1PC032 -> 1PC006` with the `FireANTs#syn` preset, mean Dice over the 23 labels present goes from
**0.29 to 0.60**, and 20 of the 23 improve. Bone and muscle land around 0.83-0.90. A few small
structures get worse, so the notebook plots a per-label chart rather than a single number.

## Quick start (CLI)

```bash
# Both from this checkout: the app pins konfai-apps== its own setuptools_scm version, which only
# exists on PyPI at a release tag.
pip install . ./konfai-apps ./apps/impact_reg

impact-reg-konfai register FireANTs#syn \
  -f fixed.mha -m moving.mha \
  -o Output --gpu 0
```

This writes `Output/P000/{Transform.h5, Moved.mha}` on the fixed grid. Then score it:

```bash
impact-reg-konfai eval \
  -f fixed.mha -m moving.mha \
  --gt-fixed-seg fixed_seg.mha --gt-moving-seg moving_seg.mha \
  --transform Output/P000/Transform.h5 \
  -o Output/after
```

`eval` also takes `--gt-fixed-fid` / `--gt-moving-fid` for landmark TRE, and `--mask` to restrict the
score to a region.

The presets are external model apps on the Hugging Face repo `VBoussot/ImpactReg`. FireANTs needs a
CUDA GPU. To run offline, set `KONFAI_IMPACTREG_REPO` to a local bundle directory.

## A volume too large for one pass

You have nothing to add. `--out-of-core auto` (the default) registers a pair whole where it fits the
device. For a pair that does not fit, the route depends on the preset's engine:

- An elastix, ConvexAdam or FireANTs preset goes `sampled`: it registers at native resolution, never
  resampled, and reads its images from files by boxes.
- A preset of another engine that declares a tile pass is tiled after one global pass on a coarse copy.
- Any other preset is registered whole on a coarser grid.

```bash
impact-reg-konfai register FireANTs#syn -f fixed.mha -m moving.mha -o Output --gpu 0 --region-size 96
```

What fits follows the device's free memory. You can override the defaults:

- `IMPACT_REG_MAX_VOXELS` pins what fits.
- `--region-size` sets the side of a box of the sampled route.
- `--samples` sets how many voxels an iteration draws.
- `--out-of-core whole`, `tiled` or `sampled` forces a route.

## What to adapt first

1. **Preset**: `register ConvexAdam#composite ...` (itk-impact, GPU) or `register Elastix#rigid ...` (elastix, CPU).
2. **Ensemble**: pass several presets as positionals (`register FireANTs#syn ConvexAdam#composite ...`). The fields
   are averaged, and `--uncertainty` keeps the per-preset fields for an `impact-reg-konfai uncertainty` map.
3. **Large volumes**: `--region-size` and `--samples` tune how a pair too large for the device is read (above).
4. **Inputs**: the same command reads OME-Zarr or DICOM directly. KonfAI detects the store format.
