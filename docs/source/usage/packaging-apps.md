# Package and fine-tune an app

This guide packages the quickstart model as an app, checks it, publishes it on
Hugging Face and fine-tunes it. An app holds the configuration, checkpoints and any
custom code needed to run a workflow.

Already have a network and its weights, outside KonfAI? Read {doc}`adopting-konfai` first: it names your
class in the configuration, loads your weights, or runs the code you have.

Install `konfai-apps` as described in {doc}`apps`. Start with the completed
{doc}`CPU quickstart <../quickstart>` and stay in its `konfai-first-run` directory.

## Package the quickstart

Create an `app.json` file with this content:

```json
{
  "display_name": "Two-class CT segmentation",
  "description": "Segments the foreground in the synthetic quickstart data.",
  "short_description": "Quickstart segmentation",
  "tta": 0,
  "mc_dropout": 0
}
```

`tta` is the most test-time copies the app allows, and `default_tta` (0 when it is left out) how many a run makes when
`--tta` is not given: write there the number the method's authors make by default.

An app that declares `outputs` names each one after the `group` its `Prediction.yml` writes, which is the name
of the file `infer` writes; its `display_name` is the name a viewer shows. An app whose output names another
group is refused when it loads.

The Apps CLI stages `-i` inputs as `Volume_0`, `Volume_1`, and so on, and `--gt`
references as `Reference_0`, `Reference_1`. Adapt copies of the prediction and
evaluation configs to those source names. Keep the destination names that the
model and metrics use. Save this as `prepare_app.py`:

```python
from pathlib import Path
import shutil
from ruamel.yaml import YAML

yaml = YAML()
root = Path("app-source")
root.mkdir(exist_ok=True)
shutil.copy2("Config.yml", root / "Config.yml")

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

Prepare the configs and build the app:

```bash
python prepare_app.py
konfai-apps bundle CT_SEG \
  --out dist \
  --app-json app.json \
  --config app-source/Config.yml app-source/Prediction.yml app-source/Evaluation.yml \
  --checkpoint Checkpoints/CT_TWO_CLASSES/[0-9]*.pt
```

The result is `dist/CT_SEG/`. Each checkpoint is written as a `.safetensors` file
holding the model weights only: the optimizer state and the training counters stay in
the run's `.pt`. An app still reads the `.pt` weights of an older bundle, and takes the
`.safetensors` when both are there.

The quickstart uses the shipped YAML model, so there is no custom Python file to
include. For your own model:

- Add `--model-py Model.py`.
- Use `--support-file DESTINATION=SOURCE` with `--support-root` for helper files. A
  helper file cannot end in `.pt` or `.safetensors`: an app reserves those for its models.
- Where the bundle holds no `requirements.txt` (passed with `--requirements`, a
  support file, or one it keeps), the command drafts one from the imports of its
  `Model.py`. Check it before distributing the app. A line naming `konfai` or
  `konfai-apps` installs nothing: it states the version the app needs, and a run on
  another one is refused.

## Check the packaged result

```bash
konfai-apps infer ./dist/CT_SEG \
  -i ./Dataset/CASE_000/CT.mha -o ./AppCheck --cpu 1
```

The label image is `AppCheck/CT_TWO_CLASSES/Dataset/P000/PRED.mha`. Compare it and its geometry
with the quickstart prediction for CASE_000. Once checked, the `CT_SEG/` folder
can be shared as a local app or published on Hugging Face.

## Publish it on Hugging Face

Log in once with `hf auth login`, using a token that can write, then:

```bash
konfai-apps publish ./dist/CT_SEG your-name/my-apps
```

Every file of the folder is uploaded, whatever a `.gitignore` says: remove anything
private first.

The command first loads the folder as an app: an `app.json` that does not load, or a
missing checkpoint, stops it before anything is sent. Then it:

- creates the repository when needed, private with `--private`;
- uploads the folder as `CT_SEG/`, and removes there the files an earlier publish left
  that the folder no longer holds;
- sets `library_name: konfai` in the repository's model card. Hugging Face then shows
  the KonfAI library on the model page, with the commands to list and run its apps.

Anyone who can read the repository runs it with
`konfai-apps infer your-name/my-apps@main:CT_SEG -i ./Dataset/CASE_000/CT.mha`.
`@main` reads what you just published even where the repository carries a release tag,
and `--force-update` fetches it again over an earlier download.

## How it appears

The [Apps page](https://fideus-labs.github.io/KonfAI/apps.html) and KonfAI Studio draw a card from the files of the
repository. No app is written in them, so yours looks like the others as soon as it is published. The page lists the public
repositories with `library_name: konfai` that hold an app it can read, without those marked `"legacy": true`, and shows
yours under **From other authors**. To have it scored beside other methods,
[propose it to FidOpt](https://fidopt.io/#/contribute). FidOpt asks for more than KonfAI does: `task`, `license`, `trained_on`
and `training_license` in `app.json`, a `LICENSE` file, and how the app compares with the authors' code
([its guide](https://docs.fidopt.io/add-method.html)).

```{figure} ../_static/apps/contract.webp
:alt: The files of VBoussot/ImpactSynth beside the app's window on the page. Numbers link each file or key to what it shows.
:width: 100%

A repository is a card of the page. The card opens the app, and each app folder is one of its models.
```

| On the page | Comes from | Without it |
| --- | --- | --- |
| The picture | `preview.webp` (or `.png`) in the app folder | The app's name, in colours |
| The other side of the light | `preview_input.webp` (or `.png`) | The same picture, in grey |
| The sentence | `short_description` in `app.json` | Required |
| What "Read more" opens under it | `description` in `app.json`: text, with `<b>`, `<i>`, `<cite>`, `<code>`, `<br>`, lists and https links | Required |
| The kind, written in Studio, a colour on the page | `task` in `app.json`: `segmentation`, `synthesis` or `registration` | "App" |
| Evaluation, uncertainty, training | An `Evaluation.yml`, an `Uncertainty.yml`, a `Config.yml` in the app folder | Not offered |
| The title and the line under it | `title` and `short_description` at the top of the repository's `README.md` | The repository's name |

**One picture or two.** A segmentation needs one: its structures show in colour on one side of the light, and in grey
on the other. A synthesis needs two, the result and what it started from, framed the same way. A registration needs
two as well: the two scans one over the other, once registered and as they were given.

**A good picture** is a real result on a transparent ground, 800 pixels high or so, with no text and no margin. One
more than twice as wide as it is high, such as a whole body lying down, passes under the light.
Use a scan you may publish, and credit it in the `README.md`.

The page lists the public repositories whose card declares `library_name: konfai`, which `konfai-apps publish` sets.
A search finds an app by its words, the scans it reads and the structures its `terminology` names.

**Retire an app.** Set `"legacy": true` in its `app.json` and publish it again. The app stays on Hugging Face and still
runs by its reference, and the page, Studio, 3D Slicer and `konfai-apps list` no longer show it. Say in its
`short_description` what replaces it.

## Extend the app

**Uncertainty.** An app can ship `Prediction_uncertainty.yml` alongside `Prediction.yml` when recording
uncertainty needs a different prediction pipeline. `konfai-apps infer -uncertainty` uses that file when available.
An explicit `--prediction-file` with a different filename takes precedence. `Uncertainty.yml` reads the resulting
inference stack.

**Another app's output.** To have the app read another app's output, declare it in `app.json` as
`"needs": {"body": "CT_BODY_SEG"}`. Before it predicts, the app runs the needed app on the same inputs (as many
as that app declares) and stages its output for each case as the group `body`, beside `Volume_0`. A stage of the
config then reads it, for example `Crop: {source: body, labels: [10, 11], margin_mm: 20}`. A bare name is a
sibling of the app (the same folder, or the same Hugging Face repository); `repo_id:app_name` or a path names
any other.

**Parameters.** `--set NAME=VALUE` reaches the model's parameters by name. To expose another key of the
prediction config, such as an argument of a transform stage, map a name to its dotted path from the config root in
`app.json`:
`"parameters": {"crop_shape": "Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.model:CentreCrop.shape"}`.
`konfai-apps show` and a UI's parameters dialog then list `crop_shape` with its value and the constraints the
stage's types declare, and `--set crop_shape=[160,192,160]` writes that key. A name the model already takes, or a
path the config does not have, is refused.

## Fine-tune it

The app includes `Config.yml`, which describes its training inputs and loss.
Choose a new output directory and keep your dataset's group names:

```bash
konfai-apps fine-tune ./dist/CT_SEG CT_SEG_TUNED \
  -d ./Dataset -o ./FineTune --epochs 2 --cpu 1
```

Fine-tuning starts from the first checkpoint with a fresh optimizer and schedule.
`--models CV_0 CV_1` selects named checkpoints and trains each independently.
The resulting app is written under the output directory. A directory containing
its own `Dataset` is refused so the run cannot replace your data.

See {doc}`python-api` to package from Python, or {doc}`../reference/cli` for all
bundle and fine-tuning options.
