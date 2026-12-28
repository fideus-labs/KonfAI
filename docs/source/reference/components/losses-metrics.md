# Losses and metrics

Losses and metrics are the same kind of object, a criterion (`konfai.metric.measure`). A criterion is
attached to a model output and a target, under `outputs_criterions:` in training or `metrics:` in
evaluation. A bare name (`Dice`) is a KonfAI criterion; `torch:nn:L1Loss` or `monai.losses:DiceLoss` name
one from another library.

## Loss or metric

`is_loss: true` makes a criterion a loss (its value is back-propagated); `is_loss: false` only logs it. In
`Evaluation.yml` every criterion is a metric. Without `is_loss`, a criterion takes its own role: a loss,
except `PSNR` and `SSIM`, which are metrics.

- `PSNR` cannot be a loss (it grows as the output improves): train on `MSE`.
- `SSIM` with `is_loss: true` minimises `1 - SSIM` and still reports the SSIM.

## Attaching a criterion

```yaml
outputs_criterions:
  UNetBlock_0:Head:Conv:          # a model output
    targets_criterions:
      SEG:                        # the target group ("CT;MASK" adds a mask)
        criterions_loader:
          CrossEntropyLoss:
            is_loss: true
            schedulers:
              Constant: { nb_step: 0, value: 1 }   # the loss weight over time
            group: 0              # losses of one group are summed (a GAN's generator vs discriminator)
            start: 0              # first iteration it is active
            stop: None            # last iteration (None: never stops)
            accumulation: false
            reduction: mean       # any other key is the criterion's own argument
```

In evaluation, the same without `is_loss`, `schedulers` or `group`:

```yaml
metrics:
  sCT:
    targets_criterions:
      CT;MASK:
        criterions_loader:
          MAE:  { reduction: mean }
          PSNR: { dynamic_range: 4095 }
          SSIM: { dynamic_range: 4095 }
```

Each value is logged as `output:target:Name`. The same criterion twice on one output (in list form) is logged
as `Dice` and `Dice#2`.

A mask is a target placed after the image (`CT;MASK`): a voxel counts where the mask is not 0. Several masks
keep the voxels inside all of them.

Logged values are averaged over the patches of the validation or of the last training steps, whatever the
batch size and the number of GPUs. Criteria computed on the batch as a whole (`Dice`, `PSNR`, `LPIPS`, a `sum`
reduction, a criterion from another library) are averaged per batch instead.

## Regression

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `MSE` | Mean squared error. | `reduction="mean"` |
| `MAE` | Mean absolute error. | `reduction="mean"` |
| `ME` | Mean signed error (bias). | |
| `PSNR` | Peak signal-to-noise ratio. Metric only. | `dynamic_range=4095.0` |
| `SSIM` | Structural similarity. A metric unless `is_loss: true`. | `dynamic_range=4095.0` |
| `NCC` | Normalised cross-correlation, over the image or a mask (a second target): one modality. Streams. | |
| `LNCC` | Local normalised cross-correlation, the mean of `cov^2 / (var_a var_b)` over `kernel`-wide windows: one modality, intensities that drift. Streams with its halo. | `kernel=9` |
| `NMI` | Normalised mutual information `(H(A) + H(B)) / H(A, B)`, 1 to 2, whatever the modalities. Streams when both ranges are given. | `bins=64, output_range=None, target_range=None` |
| `MAESaveMap` | MAE that also writes the error map. | `reduction="mean", dataset=None, group=None` |

## Segmentation and classification

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `Dice` | Dice per label; the loss is `1 - mean`. Takes probabilities (after a `Softmax`) or a label map; logits are refused. | `labels=None` (every label present) |
| `CrossEntropyLoss` | Cross entropy, on logits. | `weight=None, reduction="mean"` |
| `FocalLoss` | Focal loss; `alpha` weights each label. | `gamma=2.0, alpha=None, reduction="mean"` |
| `Accuracy` | Classification accuracy. | |
| `DiceSaveMap` | Dice that also writes the error map. | `labels=None, dataset=None, group=None` |
| `Jaccard`, `VolumeDifference` | Per label, as Dice: intersection over union; relative volume difference `abs(V_out - V_ref) / V_ref`. Both stream. | `labels=None` |
| `HD95`, `ASSD` | Per label, in the reference's spacing (mm): the 95th percentile Hausdorff distance; the average symmetric surface distance. A label the output lacks scores the grid's diagonal; one the reference lacks is NaN and left out of the mean. | `labels=None` |
| `SurfaceDice` | Per label, the share of both surfaces within `tolerance` mm of the other (normalised surface distance). A label the reference lacks is NaN and left out of the mean. | `tolerance=1.0, labels=None` |
| `MissingLabels` | How many labels of the reference the output lacks: the structures a segmentation did not find, or those a registration's warp lost. Metric only. | `labels=None` |

## Adversarial and perceptual

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `BCE` | Binary cross entropy against a constant real/fake target. | `target=0` |
| `PatchGanLoss` | Least-squares GAN loss. | `target=0` |
| `Gram` | Style loss on Gram matrices. | |
| `PerceptualLoss` | Feature loss through a pretrained KonfAI network. | `model_loader`, `path_model`, `modules`, `shape` |
| `LPIPS` | Learned perceptual similarity (`konfai[lpips]`), slice by slice on volumes. It ignores global intensity scale: pair it with `MAE` or `PSNR`. | `model="alex"` |

## Registration and other

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `TRE` | Target registration error: the distance between paired landmarks, their mean and each landmark's own; with `percentile`, that percentile of a case's landmark errors as one value. | `percentile=None` |
| `JacobianFolding`, `JacobianMin`, `JacobianLogStd` | How regular a displacement field is (the output, read with its geometry): the fraction of voxels where its Jacobian determinant is at most 0, the minimum, the standard deviation of its log. A target is a mask on the field's grid, and the statistic is over the voxels inside it; `None` is the whole field. For Learn2Reg's SDlogJ, give `JacobianLogStd` `offset=3, margin=2`: 3 is added to the determinant and 2 voxels are left out at each face. | `offset=0.0, margin=0` (`JacobianLogStd`) |
| `BendingEnergy` | The mean squared second derivative of a displacement field (the output, read with its geometry), in 1/mm^2: 0 for an affine map. The target is not read. | |
| `Displacement` | The length of a displacement field's vectors: their `mean`, `p95` or `max`. The target is not read. | `statistic="mean", name=None` |
| `PointDistance` | The distance between the output's and the target's vectors, voxel by voxel: `mean`, `p95` or `max`, NaN left out. On two `WorldCoordinates` images, a round trip's error. | `statistic="mean", name=None` |
| `PointSpread` | The spread of landmarks pushed through every member of an ensemble (`TransformPoints` through a stack, `[B, M, N, 3]`), in mm per landmark: the root mean square distance of the members' points to their mean. The target is not read. | |
| `SpreadCalibration` | The Spearman rank correlation, across the landmarks, between their spread and the error of the ensemble's mean point against the target's: whether the uncertainty predicts the error. | |
| `Quantile` | The `q` quantile of the output's finite values: with `Mean`, an uncertainty map's size and tail. The target is not read. | `q=0.95, name=None` |
| `GradientImages` | Gradient smoothness (or gradient difference with a target). | |
| `KLDivergence` | VAE KL term, against the prior N(`mu`, `std`²). | `shape` (required), `dim=100, mu=0, std=1` |
| `Variance`, `Mean` | Variance or mean of the output (uncertainty). | |
| `monai.losses:GlobalMutualInformationLoss` | Mutual information (needs MONAI). | |
| `torch:nn:TripletMarginLoss` | Triplet loss. | |
| `torchmetrics.image.fid:FrechetInceptionDistance` | FID, over the whole prediction set, never per case. | |

## IMPACT criteria

These compare images in the feature space of a pretrained network. They download it from Hugging Face on
first use, so they need network access once. They read the image statistics that the `Statistics` transform
records, so add `Statistics` to the chains of the groups they compare. A mask goes after the images
(`Reference;Mask`).

The models are read at a fixed revision of `VBoussot/impact-torchscript-models`: an update of that repository changes no
result. To read another revision, give `IMPACTReg` or `IMPACTSynth` a whole reference as the model name:
`VBoussot/impact-torchscript-models@main:TS/M291.pt`.

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `IMPACTReg` | Registration loss on the features of a TorchScript model. | `model_name="TS/M291.pt", shape=[0,0], in_channels=3, loss="torch:nn:L1Loss", weights=[0,1]` |
| `IMPACTSynth` | Content and style loss for synthesis, on two models. | `model_content_name`, `model_style_name` (required) |
| `SAM_Perceptual` | Perceptual criterion on SAM2 features (2D). | `train=False, model_name="SAM2.1_Small.pt", weights=None` |

## Schedulers

There are two kinds, in two different places.

**Loss weights**, in a criterion's `schedulers:` block:

| Name | Purpose | Arguments (defaults) |
| --- | --- | --- |
| `Constant` | A fixed weight. | `value=1`, `nb_step` |
| `CosineAnnealing` | From `start_value` down to `eta_min` over `t_max`. | `start_value=1, eta_min=1e-5, t_max=100`, `nb_step` |

`nb_step` is how many iterations a scheduler lasts; several chain one after the other, and `nb_step: 0` lasts
until the end.

**Learning rates**, in the model's `schedulers:` block. Any `torch.optim.lr_scheduler` class works
(`StepLR`, `ReduceLROnPlateau`, `CosineAnnealingLR`, …), plus two from KonfAI:

```yaml
schedulers:
  StepLR: { step_size: 20, gamma: 0.5 }
```

| Name | Purpose | Arguments (defaults) |
| --- | --- | --- |
| `Warmup` | Linear warm-up. | `warmup_steps=10`, `nb_step` |
| `PolyLRScheduler` | Polynomial decay: `initial_lr * (1 - min(step, max_steps) / max_steps) ** exponent`. | `initial_lr`, `max_steps` (required), `exponent=0.9`, `nb_step` |

## Next steps

- {doc}`models`: the outputs criteria attach to.
- {doc}`../../config_guide/training`: the `optimizer` and `schedulers` blocks.
- {doc}`../../usage/custom-models`: writing your own criterion.
