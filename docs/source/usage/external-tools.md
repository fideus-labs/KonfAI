# Run a tool you already have

A tool that is not a PyTorch network (a package, a GitHub repository, a command-line program) can run inside KonfAI. It then
reads and writes every format KonfAI does, and can be shared as an app.

## Wrap the tool

Write one function, the *engine*. It takes the images of a case and the number of the GPU (-1 on the CPU), and returns the
result as an array on the grid of the first image, channel first. `ExternalNet` calls it for each case.

```python
# model.py, next to Prediction.yml
import numpy as np
import SimpleITK as sitk
from konfai.network.external import ExternalNet
from konfai_apps.pinned import pinned_source


def engine(image: sitk.Image, mask: sitk.Image | None, device: int) -> np.ndarray:
    source = pinned_source("mytool", "https://github.com/me/mytool", "<commit>")  # cloned once, then cached
    ...  # run the tool on `image`, e.g. import it from `source` or call it with subprocess
    return labels[None]  # (1, z, y, x)


class Net(ExternalNet):
    def __init__(self) -> None:
        # one image and its mask (branch 1, None when it holds only ones), one output named Segmentation
        super().__init__(engine, 2, (1,), "Segmentation", 3)
```

```yaml
Predictor:
  Model:
    classpath: model:Net
```

The arguments of `Net.__init__` become keys of the config: put the settings of the tool there. Users then change them with
`--set`.

`konfai_apps.pinned` downloads what the tool needs once, into `$KONFAI_TOOLS_CACHE`: `pinned_source` takes a repository at a
commit, `fetch` and `pinned_archive` a file or a release checked by its hash. `gpu_environment` gives a subprocess the
GPU of the app.

**A registration** takes four images, the fixed and the moving one then their masks:
`ExternalNet(engine, 4, (2, 3), "DisplacementField", ...)`. The engine returns the displacement in millimetres on the fixed
grid.

**A large image** is given whole by default. With a `Patch` in `Prediction.yml`, the engine gets one patch at a time and
KonfAI blends the results. Use it only for a tool that needs neither the whole image nor its position in space.

To share the tool, package it as an app without weights: `"models": []` in `app.json`, and no `--checkpoint`
({doc}`packaging-apps`).

## A tool that answers to clicks or boxes

`PromptedNet` runs a tool that segments one object from *prompts*: clicks, a box, and the last mask to correct.

- The prompts are a file of points, as 3D Slicer writes it (`.fcsv`). Each point is named `positive`, `negative`, or `box`
  for each of the two opposite corners of a box.
- The last mask is an image, empty at first.

The engine gets the points as pixels of the image:

```python
# model.py, next to Prediction.yml
import numpy as np
import SimpleITK as sitk
from konfai.network.prompted import PromptedNet, Prompts, kept


def load(device: int):  # the tool and its weights
    ...


def engine(image: sitk.Image, prompts: Prompts, device: int) -> np.ndarray:
    tool = kept(("mytool", device), lambda: load(device))  # loaded once
    for voxel, positive in prompts.clicks:  # (z, y, x), in the order they were given
        ...
    ...  # prompts.box: two corners [low, high), or None; prompts.previous: the last mask, or None
    return mask[None]  # (1, z, y, x)


class Net(PromptedNet):
    def __init__(self) -> None:
        super().__init__(engine)  # branches: the image, the points, the last mask; output: Segmentation
```

```yaml
Predictor:
  Model:
    classpath: model:Net
  Dataset:
    dataset_filenames: [./Dataset:a:mha]  # the .fcsv beside the images is read as its own format
    groups_src:
      IMAGE: {groups_dest: {IMAGE: {transforms: None, is_input: true}}}
      PROMPT: {groups_dest: {PROMPT: {transforms: None, is_input: true}}}
      PREVIOUS: {groups_dest: {PREVIOUS: {transforms: None, is_input: true}}}
    Patch: {patch_size: [0, 0, 0]}
  outputs_dataset:
    Segmentation:  # the one output of a PromptedNet
      OutputDataset: {dataset_filename: Dataset:mha, group: PRED, same_as_group: IMAGE:IMAGE}
```

To correct a result, add a point to the file and predict again with `--overwrite`. For several objects, make several cases
that share the image. `write_landmarks(points, path, labels)` writes the file from Python.

The image is given whole, so keep `patch_size: [0, 0, 0]`.

### Stay loaded between two clicks

A front end keeps the app loaded with a session ({doc}`../reference/app-sessions`), or in Python with
`konfai.api.PredictionSession`:

- `kept(key, make)` keeps what must stay from one prediction to the next, such as the weights or the encoded image. A global
  variable of your module does not: it is dropped after each run.
- `state: true` on an output keeps it for the next prediction of the case instead of returning it. A group with
  `from_output: <output group>` reads it when the caller gives none: this is how a tool starts from its last mask.

### Read only parts of a large image

A module with `reads_on_host = True` gets the image unread. `image[0, 0, 10:20]` then reads those slices only, and applies
the transforms to them. Any other operation reads the whole image. In `konfai.network.prompted`:

- `of_image(header, key, make)` keeps what comes from the image alone, such as the encoding of a slice, as long as there is
  room;
- `stored(stage, group, name)` gives a transform of yours the stored image piece by piece, to measure it (`box`,
  `percentiles`) in `transform_shape`;
- `boxed` returns only the box around the object. The output then needs `box_fill`, the value to write around it.
