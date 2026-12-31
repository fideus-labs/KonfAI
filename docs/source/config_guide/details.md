# Config files in detail

What you need once your first configs run.

(config-editor)=
## Completion in your editor

Each file has a JSON Schema, with which an editor completes the keys, shows the defaults and underlines the mistakes. In
VS Code, install the YAML extension by Red Hat and add to your settings:

```json
"yaml.schemas": {
  "https://konfai.readthedocs.io/en/stable/schema/Config.schema.json": "**/Config.yml",
  "https://konfai.readthedocs.io/en/stable/schema/Prediction.schema.json": "**/Prediction.yml",
  "https://konfai.readthedocs.io/en/stable/schema/Evaluation.schema.json": "**/Evaluation.yml",
  "https://konfai.readthedocs.io/en/stable/schema/Transform.schema.json": "**/Transform.yml"
}
```

`stable` is the latest release. Write `latest` if you run KonfAI from `main`, or your version (`v1.9.0`). For a file with
another name, put `# yaml-language-server: $schema=<schema URL>` on its first line.

The arguments of a network, and of a class named `module:Class`, are not checked.

## Share a block between files

`!include` puts a block of another file in place, for example the `Dataset` that two configs share:

```yaml
Predictor:
  Dataset: !include shared.yml#Predictor.Dataset
```

| You write | It reads |
| --- | --- |
| `!include shared.yml` | the whole file, looked for beside the file that names it |
| `!include shared.yml#Predictor.Dataset` | that block of the file |
| `!include owner/name@v1.8.7:App/Prediction.yml#Predictor.Dataset` | that block of a file on Hugging Face, at that revision |

It stands for a block, not for a single value. When a run writes the defaults back, it keeps the `!include` line as it is.
The copy kept with the results holds the whole block, so it can be read alone.

## When a key does not work

- The first key must match the command: `Trainer:` for `TRAIN`.
- A key must be the exact name of an argument. `TRANSFORM` refuses an unknown key. The other commands warn, and refuse
  it when your value would be lost (`epoch: 20`, or a key written one level too high).
- The arguments of a class go under its name (`Trainer.Model.UNet`). A class decorated with `@config("Key")` takes them
  under `Key`.
- A value of the wrong kind is refused with its path: `2.5` for an integer, a list for a single object.
- `Trainer: {}` takes every default; an empty `Trainer:` is `null`.
- A `.py` file named by `classpath` must be in the folder you run from.

`konfai TRAIN --check` finds most of these at once ({doc}`../reference/cli`).

## Where a bare name is looked up

| Kind | Python module |
| --- | --- |
| losses and metrics | `konfai.metric.measure` |
| transforms | `konfai.data.transform`, then `konfai.data.augmentation` |
| augmentations | `konfai.data.augmentation` |
| networks | `konfai.models.python` |
| learning-rate schedulers | `torch.optim.lr_scheduler`, then `konfai.metric.schedulers` |
| loss-weight schedulers | `konfai.metric.schedulers` |
| `patch_combine` | `konfai.data.patching` |
| `combine`, `reduction`, `Reduce` | `konfai.data.reduction` |

An optimizer is a `torch.optim` class, named by `name`. In the code, a default written `default|TRAIN_01` means
`TRAIN_01` unless the config says otherwise.

## Case selections

- A slice of `subset` counts on the cases sorted by name: `0:5` takes the first five.
- A slice of `validation` counts on the cases `subset` kept, in the order of the run.
- A file of case names is read in UTF-8. With accents in the names, run under a UTF-8 locale (`LC_ALL=C.UTF-8`).

## Build an object from a config yourself

The commands set `KONFAI_config_file` (the path of the config) and `KONFAI_CONFIG_MODE` (`Done` reads the file, `Import`
builds the objects without it). Set both yourself only to build KonfAI's classes from a notebook or a test.
