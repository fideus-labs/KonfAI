# Train on your own images

You have CT images and a mask for each one. This page trains a model on them, with the three files of the
{doc}`../quickstart`. It takes a few cases to try, and works on a CPU.

## 1. One folder per case

KonfAI reads one folder per case, with the same file names in each:

```text
Dataset/
├── patient001/
│   ├── CT.nii.gz
│   └── SEG.nii.gz
└── patient002/
    ├── CT.nii.gz
    └── SEG.nii.gz
```

If your images are in one folder and your masks in another, with the same names, this script copies them into that
layout. Save it as `make_dataset.py` beside the two folders, and run `python make_dataset.py`:

```python
from pathlib import Path
import shutil

for image in sorted(Path("images").glob("*.nii.gz")):
    case = Path("Dataset", image.name.removesuffix(".nii.gz"))
    case.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, case / "CT.nii.gz")
    shutil.copy2(Path("masks", image.name), case / "SEG.nii.gz")
```

The mask must have the size and the spacing of its image. It holds whole numbers: `0` for the background, `1` for the
structure to find, then `2`, `3`… when there are several.

## 2. The three files

Copy the three files of the example beside `Dataset/`:

```bash
git clone --branch "v$(konfai --version)" https://github.com/fideus-labs/KonfAI.git
cp KonfAI/examples/Segmentation/TwoClasses/*.yml .
```

Then change these lines:

| Line | Write |
| --- | --- |
| `train_name`<br>in the three files | a name for your run, such as `MY_RUN` |
| `dataset_filenames`<br>in the three files | `./Dataset:a:nii.gz` instead of `./Dataset:a:mha`, for NIfTI images |
| `dataset_filenames`, second line<br>in `Evaluation.yml` | `./Predictions/MY_RUN/Dataset:i:mha` |
| `Standardize`<br>in `Config.yml` and `Prediction.yml` | the two lines below, the same in both files |
| `validation`<br>in `Config.yml` | `0.2`, to hold out whole images for about 20 % of the patches, at least one |
| `validation`<br>in `Evaluation.yml` | `./Statistics/MY_RUN/Validation_0.txt`, to score the held-out cases apart |

```yaml
Clip: {min_value: -1000, max_value: 1000}
Standardize: {inverse: false}
```

`Clip` limits the intensities of a CT to that range. `Standardize` then brings each image to a mean of 0 and a deviation
of 1. For an MR, whose intensities have no fixed scale, write `Standardize` alone.

**More than one structure?** Set `nb_class` in `Config.yml` and `Prediction.yml` to the number of labels, background
included, and `labels` in `Config.yml` and `Evaluation.yml` to the labels to score, such as `[1, 2, 3]`.

**With a GPU**, give images of 512 × 512 pixels a larger network and larger patches. The
{doc}`pelvis example <../examples/segmentation>` uses `channels: [1, 32, 64, 128, 256]`, `patch_size: [1, 256, 256]`
(both in `Config.yml` and `Prediction.yml`) and `batch_size: 8`.

## 3. Train, predict, evaluate

```bash
konfai TRAIN -y --cpu 1 --config Config.yml
konfai PREDICTION -y --cpu 1 --config Prediction.yml --models Checkpoints/MY_RUN/[0-9]*.pt
konfai EVALUATION -y --cpu 1 --config Evaluation.yml
```

With a GPU, write `--gpu 0` instead of `--cpu 1`.

| You get | Where |
| --- | --- |
| The trained model | `Checkpoints/MY_RUN/<date>.pt` |
| A mask for each case | `Predictions/MY_RUN/Dataset/<case>/PRED.mha` |
| The scores of the held-out cases | `Evaluations/MY_RUN/Metric_VALIDATION.json` |
| The scores of the training cases | `Evaluations/MY_RUN/Metric_TRAIN.json` |

Judge the model on the held-out cases: it has seen the others. If the scores are still rising when the training ends,
raise `epochs`.

`konfai TRAIN --check -c Config.yml` lists the mistakes of a file before you run it. It needs
`pip install "konfai[check]"`.

## The files in full

As they are in the example, before your changes.

**`Config.yml`**, the training:

```{literalinclude} ../../../examples/Segmentation/TwoClasses/Config.yml
:language: yaml
```

**`Prediction.yml`**, which writes the masks:

```{literalinclude} ../../../examples/Segmentation/TwoClasses/Prediction.yml
:language: yaml
```

**`Evaluation.yml`**, which scores them:

```{literalinclude} ../../../examples/Segmentation/TwoClasses/Evaluation.yml
:language: yaml
```

## Next

- {doc}`../config_guide/index`: what these files say, key by key.
- {doc}`../config_guide/training-runs`: resume a training, follow its curves, cross-validate.
- {doc}`../usage/adopting-konfai`: use your own network or loss.
- {doc}`../usage/packaging-apps`: turn the model into an app others can run.
