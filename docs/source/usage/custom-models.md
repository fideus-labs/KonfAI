# Write your own loss, transform or network

When KonfAI does not have what you need, write a Python class in a `.py` file beside your config, and name it `file:Class`.
There is nothing to register: the arguments of `__init__` are the keys of the config.

| To add | Subclass | Write | Name it under |
| --- | --- | --- | --- |
| [a loss or a metric](#a-loss-or-a-metric) | `konfai.metric.measure.Criterion` | `forward` | `criterions_loader` |
| [a transform](#a-transform) | `konfai.data.transform.Transform` | `__call__` | `transforms` |
| [an augmentation](#an-augmentation) | `konfai.data.augmentation.DataAugmentation` | `_state_init`, `_compute`, `_inverse` | `data_augmentations` |
| [a network](#a-network) | `torch.nn.Module`, or `konfai.network.network.Network` to name its layers | the network | `Model.classpath` |
| [a reduction](#a-reduction) | `konfai.data.reduction.Reduction` | `__call__` | `combine`, `reduction`, `Reduce` |
| [a storage format](#a-storage-format) | `konfai.utils.dataset.AbstractFile` | reading and writing | the format of a dataset path |

If a class is not found, check that you run `konfai` from the folder of the file. To share the class inside an app, see
{doc}`packaging-apps`.

## A loss or a metric

```python
import torch

from konfai.metric.measure import Criterion

class BoundaryMAE(Criterion):
    def __init__(self, weight: float = 1.0) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, output: torch.Tensor, *targets: torch.Tensor) -> torch.Tensor:
        return self.weight * torch.nn.functional.l1_loss(output.float(), targets[0].float())
```

```yaml
criterions_loader:
  MyLosses:BoundaryMAE:
    is_loss: true      # false for a metric that is only logged
    weight: 1.0        # your argument
```

`forward` returns a tensor, or a tensor and the value to show in the log. The keys KonfAI adds, such as `is_loss` and
`schedulers`, are in {doc}`../config_guide/training`.

| Base class | When | Signature |
| --- | --- | --- |
| `Criterion` | the usual case | `forward(output, *targets)` |
| `CriterionWithInit` | it needs the network before the training | adds `init(model, output_group, target_group)` |
| `CriterionWithAttribute` | it needs the spacing or the position of the images | `forward(output, *targets, attributes=...)` |

Four class attributes say how to use it: `maximize` (higher is better), `reducible` (a large image can be scored patch by
patch), `batch_mean` (the value is a mean over the patches of the batch), `default_is_loss` and `loss_capable` (what it is
when the config does not say `is_loss`, and whether it can be a loss).

## A transform

A transform receives one image, `[channel, (z), y, x]`, the name of the case, and an `Attribute` that holds its spacing,
origin and any value you add. `TransformInverse` also undoes itself on the output of a prediction:

```python
import torch

from konfai.data.transform import TransformInverse
from konfai.utils.dataset import Attribute

class Clamp01(TransformInverse):
    def __init__(self, inverse: bool = False) -> None:
        super().__init__(inverse)

    def __call__(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        cache_attribute["original_min"] = tensor.min()
        cache_attribute["original_max"] = tensor.max()
        return tensor.clamp(0, 1)

    def inverse(self, name: str, tensor: torch.Tensor, cache_attribute: Attribute) -> torch.Tensor:
        return tensor
```

```yaml
transforms:
  MyTransforms:Clamp01:
    inverse: false
```

Two more methods, when you need them: `transform_shape`, if the size of the image changes, and `self.datasets`, to read
another image of the case, as `Mask` does.

A transform of MONAI or another library can be named directly, when it keeps the size of the image:

```yaml
transforms:
  monai.transforms:ScaleIntensity:
    minv: 0.0
    maxv: 1.0
```

Take the version that works on arrays (`ScaleIntensity`, not `ScaleIntensityd`). To undo it or change the size, call it from
a `Transform` of your own.

This is enough for images that fit in memory. For larger ones, see [below](#let-a-transform-work-on-large-images).

## An augmentation

`_state_init` draws the random values once per case, `_compute` applies them to one image, and `_inverse` undoes them. Write
`_inverse` even when it does nothing.

```python
import torch

from konfai.data.augmentation import DataAugmentation
from konfai.utils.dataset import Attribute

class AddNoise(DataAugmentation):
    def __init__(self, sigma: float = 0.1, groups: list[str] | None = None) -> None:
        super().__init__(groups=groups)
        self.sigma = sigma

    def _state_init(self, index: int, shapes: list[list[int]], caches_attribute: list[Attribute]) -> list[list[int]]:
        return shapes

    def _compute(self, name: str, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + torch.randn_like(tensor.float()) * self.sigma

    def _inverse(self, index: int, a: int, tensor: torch.Tensor) -> torch.Tensor:
        return tensor
```

```yaml
augmentations:
  DataAugmentation_0:
    data_augmentations:
      MyAugmentations:AddNoise:
        sigma: 0.1
        prob: 0.5
    nb: 1
```

`a` is the number of the copy. If a draw changes the size of the image, `_stream_shape` gives the new one.

## A network

A plain PyTorch network needs no change: {doc}`adopting-konfai` trains one. It has a single output. Write it as a KonfAI
`Network` when you want to attach a loss to a layer inside it, or save that layer. Each name given to `add_module` becomes
an output:

```python
import torch

from konfai.data.patching import ModelPatch
from konfai.network import blocks, network


class MySegNet(network.Network):
    def __init__(
        self,
        optimizer: network.OptimizerLoader = network.OptimizerLoader(),
        schedulers: dict[str, network.LRSchedulersLoader] = {
            "default|ReduceLROnPlateau": network.LRSchedulersLoader(0)
        },
        outputs_criterions: dict[str, network.TargetCriterionsLoader] = {
            "Softmax": network.TargetCriterionsLoader()
        },
        patch: ModelPatch | None = None,
        dim: int = 2,
    ) -> None:
        super().__init__(
            in_channels=1,
            optimizer=optimizer,
            schedulers=schedulers,
            outputs_criterions=outputs_criterions,
            patch=patch,
            dim=dim,
        )
        self.add_module("Backbone", torch.nn.Conv2d(1, 8, kernel_size=3, padding=1))
        self.add_module("Head", torch.nn.Conv2d(8, 2, kernel_size=1))
        self.add_module("Softmax", torch.nn.Softmax(dim=1))
        self.add_module("Argmax", blocks.ArgMax(dim=1))
```

```yaml
Trainer:
  Model:
    classpath: Model:MySegNet
    MySegNet:
      dim: 2
      outputs_criterions:
        Softmax:                  # a loss needs an output with a gradient: not Argmax
          targets_criterions:
            SEG:
              criterions_loader:
                Dice:
                  is_loss: true
                  group: 0
                  schedulers:
                    Constant:
                      nb_step: 0
                      value: 1
```

Attach a loss to an output that has a gradient: `Softmax` here, never `Argmax`. A layer inside a block is named with `:`, as
`UNetBlock_0:Head:Softmax`.

A network can hold others. Give them as arguments with a default, and each gets its own block in the config:

```python
class Gan(network.Network):
    def __init__(self, generator: UNetpp5 = UNetpp5(), discriminator: Discriminator = Discriminator()) -> None:
        super().__init__()
        self.add_module("Generator", generator)
        self.add_module("Discriminator", discriminator)
```

The arguments of a network go under its class name. `@config("Key")` on the class puts them under `Key` instead.

## Advanced

### Let a transform work on large images

By default a transform gets the whole image. To let KonfAI read and write the image piece by piece, say what one output
pixel depends on:

```python
from konfai.data.transform import LocalityKind, Transform


class Threshold(Transform):
    locality = LocalityKind.POINTWISE

    def __call__(self, name, tensor, cache_attribute):
        return (tensor > 0.5).to(tensor.dtype)
```

| One output pixel depends on | Declare | Also write |
| --- | --- | --- |
| the same pixel | `POINTWISE` | nothing |
| its neighbours | `HALO`, with `halo` (radius per axis) | nothing |
| the image flipped or permuted | `ORIENTATION` | `stream_region_source` |
| a part of the image | `CROP` | `stream_region_source` |
| another grid | `REGRID` | subclass `Resample` |
| the same pixel and a statistic of the whole image | `GLOBAL_STAT`, with `stat_keys` | nothing |
| the whole image | nothing (the default) | nothing |

```{warning}
KonfAI does not check the declaration. A wrong one gives seams in the result, without an error. When unsure, declare
nothing.
```

{doc}`../config_guide/transform` has a complete example. For the rarer cases:

- `patch_locality(cache_attribute)`, instead of the attribute, when the answer depends on the case. It only reads the
  attribute, and answers `WHOLE_VOLUME` when a key is missing.
- `write_stream_cache_attribute`, called once per case with its full size, when the transform changes the geometry.
- `single_process = True` when it cannot run in a loading process.
- `memoize_shape = True` when `transform_shape` measures the image, and depends on nothing but the case, its size and its
  attributes: the answer is then computed once.
- An augmentation declares the same in `_patch_locality`. Noise drawn again at each call must stay `WHOLE_VOLUME`; the
  built-in `Noise` depends on the position of the pixel.
- `patch_transforms` takes only `POINTWISE` and `GLOBAL_STAT` transforms.

### A reduction

A reduction merges several images into one: the results of an ensemble or of a test-time augmentation, or the cases of a
dataset in `TRANSFORM`.

```python
# my_reduction.py
import torch

from konfai.data.reduction import Reduction

class TrimmedMean(Reduction):
    """Mean after dropping each pixel's min and max."""

    voxel_local = True      # each output pixel reads only the same pixel of each input
    incremental = False     # needs every input at once
    working_multiple = 4.0  # buffers allocated on top of the inputs, in inputs-worth

    def __call__(self, tensors: list[torch.Tensor]) -> torch.Tensor:
        if len(tensors) < 3:
            raise ValueError("TrimmedMean needs at least three members")
        stack = torch.stack([tensor.float() for tensor in tensors])
        trimmed = stack.sum(dim=0) - stack.amax(dim=0) - stack.amin(dim=0)
        return trimmed / (len(tensors) - 2)
```

- `voxel_local = True` lets KonfAI merge large images piece by piece. It must be true: a wrong one corrupts the result.
- `incremental = True`, with `start`, `accumulate` and `finalize`, takes the images one at a time.
- `working_multiple`, or `working_multiple_for(cases)`, says how much memory it needs beside the images.
- `output_channels(channels, cases)`, if the number of channels changes, as in `Concat`.

### A storage format

```python
# chunked_backend.py
from konfai.utils.dataset import AbstractFile, Attribute, BACKENDS
from konfai.utils.errors import DatasetManagerError

class ChunkedFile(AbstractFile):
    """One case per store, decoded in blocks."""

    def __init__(self, filename: str, read: bool) -> None:
        try:
            import mychunklib  # noqa: F401
        except ImportError as e:
            raise DatasetManagerError(
                "mychunklib is required to read '.blk' stores.",
                "Install it with: pip install mychunklib",
            ) from e
        ...

    def __enter__(self): ...
    def __exit__(self, exc_type, value, traceback): ...
    def file_to_data(self, group, name): ...                  # read a whole entry and its Attribute
    def file_to_data_slice(self, group, name, slices): ...    # read one region
    def data_to_file(self, name, data, attributes=None): ...  # write a whole entry

    def read_granularity(self, name):
        return (1, 64, 64, 64)                               # the block a region read decodes

BACKENDS["blk"] = ChunkedFile
```

- Add the extension to `SUPPORTED_EXTENSIONS` (`konfai.utils.utils`) so files are found on disk.
- Raise a `DatasetManagerError` naming the missing package when the library is not installed, at use and not
  at import.
- `read_granularity` tells the planner the block a region read really costs.
- `bounded_region_reads` answers whether a region read decodes only that region (default `False`).
- `can_stream` and `open_data_stream` add region writes; without them, writes go whole through
  `data_to_file`.
