# Segmentation

A multiclass segmentation baseline you can read in one sitting and adapt to your
own data: a 2D slice-wise UNet, patch-based training, 41 classes.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fideus-labs/KonfAI/blob/main/examples/Segmentation/Segmentation_demo.ipynb)

**To run it**, open `Segmentation_demo.ipynb` and run every cell. It downloads the data, trains, predicts, evaluates and shows
the result in about 7 minutes on a GPU.

To start without a GPU or a download, or to train on your own images, use the smaller two-class example of `TwoClasses/`:
the [quickstart](https://konfai.readthedocs.io/en/latest/quickstart.html) runs it, and
[Train on your own images](https://konfai.readthedocs.io/en/latest/getting-started/your-data.html) adapts it.

## The files

| File | What it holds |
| --- | --- |
| `Config.yml` | training: model, dataset, losses, optimizer |
| `Prediction.yml` | inference: which outputs are written, under which names |
| `Evaluation.yml` | scoring: predictions against references |
| `UNet.yml` | the model as a declarative graph |
| `Model.py` | the same model as a Python class |
| `Segmentation_demo.ipynb` | the whole loop, cell by cell |

## The data

One folder per case, with `CT.mha` and `SEG.mha`: labels 0 for the background, 1 to 40 for the structures. The notebook
downloads it from [VBoussot/konfai-demo](https://huggingface.co/datasets/VBoussot/konfai-demo). By hand:

```bash
python -m pip install -U "huggingface_hub[cli]"
hf download VBoussot/konfai-demo --repo-type dataset \
  --include "Segmentation/**" --local-dir Dataset
mv Dataset/Segmentation/* Dataset/ && rmdir Dataset/Segmentation && rm -rf Dataset/.cache
```

## Two ways to write the model

Both files build the same network under the same state names, so `Config.yml`
and `Prediction.yml` take either, and a checkpoint trained with one predicts with
the other:

```yaml
Model:
  classpath: UNet.yml      # declarative, the default here
  # classpath: Model:UNet  # the same network in Python
```

They take their settings from different places: `UNet.yml` reads `dim`,
`channels` and `nb_class` under `UNet.parameters`, `Model:UNet` takes them as
its own arguments, directly under `UNet`. Move them when you swap: a key the
model does not read is reported as unknown and its default is used instead.

The YAML form can be shared safely: it only uses known building blocks. The Python form is for a network with a `forward`
of its own, as in the Synthesis example. Both have the same outputs, so `outputs_criterions` does not change.

## Two losses on two named outputs

Every module output of a KonfAI graph has a name, and a loss attaches to one of
them. Here the same head feeds two:

```yaml
outputs_criterions:
  UNetBlock_0:Head:Conv:      # raw logits
    ...CrossEntropyLoss
  UNetBlock_0:Head:Softmax:   # class probabilities
    ...Dice
```

That is the mechanism to reuse: any number of losses, on any named output,
including intermediate ones for deep supervision. The key is the module's dotted
path in the graph, so `UNet.yml` and the config have to agree on it.

## Reading the demo score

`epochs: 5` keeps the notebook short: the score says that the workflow runs, not how good the model is.
`validation: 0.2` holds out about 20 % of the data, at least one case: one of the five here. `Dice.labels: None` averages over
every label of the reference; set it in `Evaluation.yml` to the labels you want to score.
