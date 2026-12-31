# App bundle reference

What an app folder can hold, how it is shown, and how to check it. {doc}`../usage/packaging-apps` builds one step by step.

## The files

| File | What it is |
| --- | --- |
| `app.json` | The app's name, description, inputs, outputs and options |
| `Prediction.yml` | What `infer` runs |
| `*.safetensors` | The weights, one file per model. An older app may hold `.pt` files instead |
| `Evaluation.yml` | What `eval` runs |
| `Uncertainty.yml` | What `uncertainty` runs |
| `Config.yml` | What `fine-tune` runs |
| `Model.py`, other `.py` files | Your network, losses and transforms |
| `requirements.txt` | Packages to install at the first run. A line naming `konfai` or `konfai-apps` installs nothing: it gives the version the app needs, and another one is refused |
| `model.onnx`, `manifest.json`, a `.wasm` file | What KonfAI Edge runs in the browser: `bundle --onnx` writes the first two, `--extension` adds the third |
| `preview.webp`, `preview_input.webp` | The pictures of its card |

Only `app.json` and `Prediction.yml` are needed, with the weights when there are some.

## The options of an app

**Name the outputs.** Under `outputs`, each output has the name of the `group` its `Prediction.yml` writes, which is also
the name of the file. `display_name` is what a viewer shows. An app that names another group is refused.

**Read the output of another app.** With `"needs": {"body": "CT_BODY_SEG"}`, the app `CT_BODY_SEG` runs first on the same
inputs, and its output becomes the group `body` of each case. A stage of the config then reads it, for example
`Crop: {source: body, labels: [10, 11], margin_mm: 20}`. A bare name is an app of the same folder or repository;
`repo_id:app_name` or a path names any other.

**Let users change a setting.** `--set NAME=VALUE` reaches the arguments of the model by name. To open another key of
`Prediction.yml`, give it a name:

```json
"parameters": {"crop_shape": "Predictor.Dataset.groups_src.Volume_0.groups_dest.Volume.transforms.model:CentreCrop.shape"}
```

`konfai-apps show` then lists `crop_shape`, and `--set crop_shape=[160,192,160]` writes that key. A name the model already
takes, or a path the config does not have, is refused.

**Record the uncertainty differently.** `infer -uncertainty` runs `Prediction_uncertainty.yml` when the app has one, instead
of `Prediction.yml`. `--prediction-file` comes before both.

**Retire an app.** Set `"legacy": true` and publish it again. It still runs by its name, and the lists no longer show it. Say
in `short_description` what replaces it.

## How it is shown

The [Apps page](https://fideus-labs.github.io/KonfAI/apps.html) and KonfAI Studio draw a card from the files of the
repository. The page lists the public repositories with `library_name: konfai` in their model card, which
`konfai-apps publish` sets, and shows yours under **From other authors**.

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

To have the app scored beside other methods, [propose it to FidOpt](https://fidopt.io/#/contribute). It also asks for
`task`, `license`, `trained_on` and `training_license` in `app.json`, a `LICENSE` file, and a comparison with the authors'
code ([its guide](https://docs.fidopt.io/add-method.html)).

## Check what an app supports

```bash
konfai-apps check ./dist/CT_SEG
```

`check` runs each thing the app can do and prints one line for each: `ok`, `FAILED`, or `n/a` with the reason. It ends with
exit code 1 when a line failed. It needs no data: it makes a small grey image, and the app's own output stands for the
reference. So it says what runs, not how good the app is.

| Line | What is checked |
| --- | --- |
| `app.json`, each config, `weights`, `settings` | The files alone: `app.json` loads, each config passes `--check` and has all its defaults written (`--init` writes them), the weights are `.safetensors`, `konfai-apps show` works |
| `infer` | One inference gives finite values on the grid of the image, with labels that the `terminology` names |
| `streaming` | How the image was read and written: `streamed`, `buffered` or whole, and which stage decides it. The result is the same either way |
| `eval`, `fine-tune` | A score is computed; one epoch of fine-tuning runs, then the new app |
| `uncertainty`, `ensemble`, `test-time copies` | The app runs with an uncertainty map, with one model alone, and with the copies `app.json` allows |

`-i CASE` and `--gt REFERENCE` give a real case, which an app that reads colour or several channels needs. `-o DIR` keeps
the report (`check.json`), the logs and the outputs. `--no-fine-tune` skips the training, and `--timeout` limits each
command.

## Compare a ported app with the original

```bash
konfai-apps compare OUTPUT EXPECTED
```

`OUTPUT` is what the app wrote, `EXPECTED` what the authors' code wrote on the same case, with the same version and
settings. `compare` prints `OK` or `FAILED` with the distance, and ends with exit code 1 on `FAILED`.

| The images hold | Measure | Limit |
| --- | --- | --- |
| `labels` | The share of pixels that differ, and the Dice of each structure over 1000 pixels | 0.1 %, and 0.98 |
| `instances` | The same, once each instance is matched with the one it overlaps most | the same |
| `image` | L2 distance relative to `EXPECTED` | 0.001 |
| `field` | 99th percentile of the distance between the vectors | 0.1 mm |

Integers are read as labels, floats with one component per axis as a field, other floats as an image. `--as` says it when
that guess is wrong. When the method does not repeat itself, give a second run of the authors' code with
`--again EXPECTED_2`: the limit becomes twice the distance between the two runs, if that is larger. Images on different
grids fail, and so do two empty label maps.
