# Bring your own model

You have a PyTorch network, and maybe a loss of your own. This page trains them with KonfAI and turns the result into one
command for your colleagues. Neither needs to be rewritten.

The example uses the images and the configs of the {doc}`../quickstart`: work in a copy of its `konfai-first-run` folder,
after `python quickstart.py prepare`. For your images, see {doc}`../getting-started/your-data`.

## 1. Your network

Put it in a `.py` file beside the configs. Here is `Model.py`, plain PyTorch:

```python
import torch


class SmallNet(torch.nn.Module):
    def __init__(self, features: int = 16) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(1, features, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(features, 2, 1),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)
```

It receives `[batch, channel, y, x]`. For 3D images, write it with `Conv3d`: it receives `[batch, channel, z, y, x]`.

## 2. Your loss

Put it in another file, here `MyLosses.py`. It subclasses `Criterion`:

```python
import torch

from konfai.metric.measure import Criterion


class FocalCrossEntropy(Criterion):
    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, output: torch.Tensor, *targets: torch.Tensor) -> torch.Tensor:
        loss = torch.nn.functional.cross_entropy(output, targets[0][:, 0].long(), reduction="none")
        return ((1 - torch.exp(-loss)) ** self.gamma * loss).mean()
```

To keep a loss of KonfAI, MONAI or PyTorch, skip this step and name it in the config: `Dice`, `monai.losses:DiceLoss`,
`torch:nn:L1Loss`.

## 3. Name them in the configs

In `Config.yml`, replace the `Model` block:

```yaml
Trainer:
  Model:
    classpath: Model:SmallNet          # file:class
    SmallNet:
      features: 16                     # the arguments of __init__
      optimizer:
        name: AdamW
        lr: 0.01
      outputs_criterions:
        Model:                         # the output of your network
          targets_criterions:
            SEG:                       # compared with the masks
              criterions_loader:
                MyLosses:FocalCrossEntropy:
                  is_loss: true
                  gamma: 2.0
```

In `Prediction.yml`, replace the `Model` and `outputs_dataset` blocks:

```yaml
Predictor:
  Model:
    classpath: Model:SmallNet
    SmallNet:
      features: 16
      outputs_criterions: None
  outputs_dataset:
    Model:
      OutputDataset:
        dataset_filename: Dataset:mha
        group: PRED
        same_as_group: CT:CT
        before_reduction_transforms: None
        after_reduction_transforms: None
        final_transforms:
          Argmax: {}                   # from the scores of each class to labels
          TensorCast: {dtype: uint8, inverse: false}
```

The output of a plain PyTorch network is always called `Model`. Then run the three commands as before:

```bash
export OMP_NUM_THREADS=1
konfai TRAIN -y --cpu 1 --config Config.yml
konfai PREDICTION -y --cpu 1 --config Prediction.yml --models Checkpoints/CT_TWO_CLASSES/[0-9]*.pt
konfai EVALUATION -y --cpu 1 --config Evaluation.yml
```

## 4. One command for your colleagues

Prepare `app.json` and `prepare_app.py` as {doc}`packaging-apps` shows, then build the app with your two files:

```bash
python prepare_app.py
konfai-apps bundle MY_SEG --out dist --app-json app.json \
  --config app-source/Config.yml app-source/Prediction.yml app-source/Evaluation.yml \
  --checkpoint Checkpoints/CT_TWO_CLASSES/[0-9]*.pt \
  --model-py Model.py \
  --support-root . --support-file MyLosses.py=MyLosses.py
```

`--model-py` adds your network, and each `--support-file` another file it needs. Your colleagues only need `konfai-apps`:

```bash
konfai-apps infer ./dist/MY_SEG -i ./scans -o ./Results --gpu 0
```

Give them the folder `dist/MY_SEG`, or publish it with `konfai-apps publish`.

## Other starting points

### A network of MONAI or another package

Name any installed class with `module:Class`. For MONAI, `python -m pip install "konfai[monai]"`, then:

```yaml
Model:
  classpath: monai.networks.nets:UNet
  UNet:
    spatial_dims: 2
    in_channels: 1
    out_channels: 2
    channels: [8, 16, 32]
    strides: [2, 2]
    optimizer:
      name: AdamW
      lr: 0.01
    outputs_criterions:
      Model:
        targets_criterions:
          SEG:
            criterions_loader:
              CrossEntropyLoss:
                is_loss: true
```

### A network with trained weights

`pretrained_from` starts a training from the weights of another framework, and checks that both networks give the same
outputs. {doc}`../reference/components/models` lists the KonfAI networks whose weights match those of MONAI, torchvision,
nnU-Net or segmentation-models-pytorch. Keep the image preparation, the order of the classes and the normalisation of the
original.

From Python, `konfai.utils.pretrained.transfer_weights_by_execution_order` copies the weights layer by layer and refuses a
mismatch. It does not compare the outputs, and neither does `pretrained_from` for a 2D network used on 3D images: compare
them yourself.

### A network you hold in Python

Two calls train it and use it, without a YAML file:

```python
import konfai
import torch
from konfai.metric.measure import CrossEntropyLoss
from konfai.data.transform import Argmax, TensorCast

if __name__ == "__main__":
    model = torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Conv2d(16, 2, 1),
    )
    checkpoints = konfai.train_model(
        model, "./Dataset:mha", inputs="CT", targets="SEG", loss=CrossEntropyLoss(),
        patch=[1, 256, 256], epochs=20, batch_size=8, transforms={"SEG": [TensorCast(dtype="int64")]},
    )
    konfai.predict_model(
        model,
        "./Dataset:mha",
        inputs="CT",
        patch=[1, 256, 256],
        output="./Pred:mha",
        checkpoints=sorted(checkpoints.glob("[0-9]*.pt"))[-1],
        final_transforms=[Argmax(), TensorCast(dtype="uint8")],
    )
```

`inputs` and `targets` are the names of the images in each case, and `patch` the size the network sees. The model with the
best score is the file named after a date in the folder `train_model` returns. Without `checkpoints`, `predict_model` uses
the weights the network holds.

This runs on one GPU, and cannot be resumed from another process. For that, use the YAML files above.

### A MONAI Bundle

`konfai.import_bundle` reads one, and gives the `Model` block and the checkpoint for a `Prediction.yml`:

```python
imported = konfai.import_bundle("./spleen_ct_segmentation")
imported.model_tree()     # the Model block
imported.checkpoint       # models/konfai_model.pt, for `konfai PREDICTION --models`
imported.untranslated     # its preparation of the images, for you to write as KonfAI transforms
```

The other way, `export_bundle` writes a trained network as a bundle that MONAI loads:

```python
konfai.export_bundle(network, torch.zeros(1, 1, 96, 96, 96), "./my_bundle", name="my_model")
```

(run-code-you-already-have)=
### A tool that is not a PyTorch network

A package, a GitHub repository or a command-line tool runs in KonfAI too: {doc}`external-tools`.

## Attach a loss inside the network

A plain PyTorch network has one output. To attach a loss to a layer inside it, or to save that layer, write the network as
a KonfAI `Network`, which names every layer: {doc}`custom-models`.

## What KonfAI adds, and what it does not

KonfAI adds the work around the network: reading the images with their spacing and orientation, patches, images larger
than memory, ensembles, test-time augmentation, scoring, and apps that run in a terminal, on a server or in 3D Slicer.

| If you mainly want | Use |
| --- | --- |
| A strong segmentation baseline that configures itself | nnU-Net |
| The largest choice of medical networks, losses and transforms | MONAI. Its networks and losses also work inside KonfAI |
| A general training loop for any kind of data | PyTorch Lightning |
| One file per step, from the images to an app others run | KonfAI |

A `classpath` and an app run Python code: use those of people you trust. The networks written in YAML only use known
building blocks.
