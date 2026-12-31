# Package an app

Turn a model you trained into an app that others run with one command. An app is a folder with your three config files, the
weights and your code.

This page packages the model of the {doc}`../quickstart`: run it first, and stay in its `konfai-first-run` folder. To
package your own network or a tool you already have, start from {doc}`adopting-konfai`.

## 1. Describe it

Save this as `app.json`:

```json
{
  "display_name": "Two-class CT segmentation",
  "short_description": "Quickstart segmentation",
  "description": "Segments the foreground in the synthetic quickstart data.",
  "task": "segmentation",
  "inputs": {"CT": {"display_name": "CT", "volume_type": "VOLUME", "required": true}},
  "outputs": {"PRED": {"display_name": "Mask", "volume_type": "SEGMENTATION", "required": true}},
  "terminology": {"1": {"name": "foreground", "color": "#F4A261"}},
  "tta": 0,
  "mc_dropout": 0
}
```

`inputs` and `outputs` are what 3D Slicer and KonfAI Studio show. An output has the name of the `group` that
`Prediction.yml` writes, here `PRED`. `terminology` names the labels of a segmentation, and `tta` is the number of test-time
copies the app allows. `default_tta` (0 when it is left out) is how many a run makes when `--tta` is not given: write there
the number the method's authors make by default.

## 2. Adapt the configs

An app does not know the names of your files. It calls the images `Volume_0`, `Volume_1`… in the order of `-i`, and the
references `Reference_0`… in the order of `--gt`. This script writes copies of your configs with these names. Save it as
`prepare_app.py`:

```python
from pathlib import Path
from ruamel.yaml import YAML

yaml = YAML()
root = Path("app-source")
root.mkdir(exist_ok=True)

config = yaml.load(Path("Config.yml"))
config["Trainer"]["Dataset"]["validation"] = 0.2  # others have other cases than CASE_003
yaml.dump(config, root / "Config.yml")

prediction = yaml.load(Path("Prediction.yml"))
groups = prediction["Predictor"]["Dataset"]["groups_src"]
groups["Volume_0"] = groups.pop("CT")
for outputs in prediction["Predictor"]["outputs_dataset"].values():
    outputs["OutputDataset"]["same_as_group"] = "Volume_0:CT"
yaml.dump(prediction, root / "Prediction.yml")

evaluation = yaml.load(Path("Evaluation.yml"))
dataset = evaluation["Evaluator"]["Dataset"]
dataset["dataset_filenames"] = ["./Dataset:mha"]
groups = dataset["groups_src"]
groups["Volume_0"] = groups.pop("PRED")
groups["Reference_0"] = groups.pop("SEG")
yaml.dump(evaluation, root / "Evaluation.yml")
```

## 3. Build it

```bash
python prepare_app.py
konfai-apps bundle CT_SEG \
  --out dist \
  --app-json app.json \
  --config app-source/Config.yml app-source/Prediction.yml app-source/Evaluation.yml \
  --checkpoint Checkpoints/CT_TWO_CLASSES/[0-9]*.pt
```

The app is the folder `dist/CT_SEG/`. Its weights are a `.safetensors` file, without what only a training needs.

With code of your own, add it to the command:

- `--model-py Model.py`: your network;
- `--support-root . --support-file MyLosses.py=MyLosses.py`: each other file, as `name in the app=file`. Repeat
  `--support-file` for several;
- `--requirements requirements.txt`: the packages it needs. Without it, the command drafts one from the imports of
  `Model.py`: read it before you share the app.

## 4. Try it

```bash
konfai-apps infer ./dist/CT_SEG \
  -i ./Dataset/CASE_000/CT.mha -o ./AppCheck --cpu 1
```

The mask is `AppCheck/CT_TWO_CLASSES/Dataset/P000/PRED.mha`. It must be the same as the prediction of the quickstart for
`CASE_000`. `konfai-apps check ./dist/CT_SEG` tests the rest: scoring, fine-tuning, reading by region.

You can already share the folder: anyone with `konfai-apps` runs it this way.

## 5. Publish it on Hugging Face

Log in once with `hf auth login`, with a token that can write, then:

```bash
konfai-apps publish ./dist/CT_SEG your-name/my-apps
```

Every file of the folder is uploaded, whatever a `.gitignore` says: remove anything private first. `--private` creates a
private repository. An app that does not load is refused before anything is sent. Run
`konfai-apps check` first: it says whether the app works.

Your colleagues then run:

```bash
konfai-apps infer your-name/my-apps@main:CT_SEG -i ./scan.mha -o ./Output
```

`@main` takes what you published last. After an update, add `--force-update` to download it again.

{doc}`../reference/app-bundle` says how the app gets a picture on the
[Apps page](https://fideus-labs.github.io/KonfAI/apps.html), and lists the other options: settings users can change, an app
that reads the output of another, how to retire one.

## Fine-tune an app

An app that holds a `Config.yml` can be trained further on your images. Keep the group names of its config in your
dataset (here `CT` and `SEG`), and choose a new output folder:

```bash
konfai-apps fine-tune ./dist/CT_SEG CT_SEG_TUNED \
  -d ./Dataset -o ./FineTune --epochs 2 --cpu 1
```

This starts from the weights of the app and writes a new app in the output folder. When an app has several models,
`--models CV_0 CV_1` picks those to train, each on its own; without it, the first one is trained.

From Python, see {doc}`python-api`.
