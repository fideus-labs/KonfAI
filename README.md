<a id="readme-top"></a>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/konfai-logo.png">
    <img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/konfai-logo-light.png" alt="KonfAI" width="300">
  </picture>
</p>

<p align="center">
  <strong>From reproducible methods to autonomous discovery.</strong><br>
  Medical-imaging AI: one method, built once, then checked, scored, improved and shipped.
</p>

<p align="center">
  <a href="https://pypi.org/project/konfai/"><img src="https://img.shields.io/pypi/v/konfai?style=flat-square&color=52b89b&label=PyPI" alt="PyPI version"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-38b3cc?style=flat-square" alt="Python 3.11+"></a>
  <a href="https://github.com/fideus-labs/KonfAI/actions/workflows/konfai_ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/fideus-labs/KonfAI/konfai_ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://konfai.readthedocs.io/en/latest/"><img src="https://img.shields.io/readthedocs/konfai?style=flat-square&label=Docs" alt="Documentation"></a>
  <a href="https://huggingface.co/models?library=konfai"><img src="https://img.shields.io/badge/Hugging%20Face-90%20apps-e0a64a?style=flat-square&logo=huggingface&logoColor=white" alt="90 apps on Hugging Face"></a>
  <a href="https://www.arxiv.org/abs/2508.09823"><img src="https://img.shields.io/badge/arXiv-2508.09823-ee7f72?style=flat-square" alt="arXiv 2508.09823"></a>
  <a href="https://github.com/fideus-labs/KonfAI/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-8b7cf6?style=flat-square" alt="Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://fideus-labs.github.io/KonfAI/"><strong>Website</strong></a>
  ·
  <a href="https://konfai.readthedocs.io/en/latest/"><strong>Documentation</strong></a>
  ·
  <a href="https://konfai.readthedocs.io/en/latest/quickstart.html"><strong>Quickstart</strong></a>
  ·
  <a href="https://fideus-labs.github.io/KonfAI/apps.html"><strong>Apps</strong></a>
  ·
  <a href="https://www.arxiv.org/abs/2508.09823"><strong>Paper</strong></a>
</p>

<br>

<p align="center">
  <a href="https://fideus-labs.github.io/KonfAI/"><img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/docs/source/_static/readme/konfai-ecosystem.webp" alt="KonfAI: medical-imaging AI, from the dataset to the browser. The life of a method in six stages: your images, built and trained by KonfAI, inspected by Scout, scored by FidOpt, shipped as Apps and Edge; FidLab, soon, changes the method and scores it again until it is better. You drive from the command line, Python, 3D Slicer or KonfAI Studio, or an agent does through KonfAI MCP." width="1280" /></a>
</p>

**KonfAI describes a medical-imaging method in YAML files and runs it.** One file per workflow trains a model,
predicts with it, scores it or prepares a dataset, for segmentation, synthesis and registration, on images of any
size. The method is a network KonfAI trains, or an algorithm that needs no training, such as an elastix
registration.

A published method is often hard to run again: its settings live in the code, scattered across scripts. In KonfAI
the whole experiment is declared in text files you version like code: read them, compare them, run them again.
Methods declared this way are compared fairly, on the same cases with the same scoring, so a score says what a
method really does.

A task becomes automatable when its result is easy to verify, so the same files let an agent work on a method. A
language model is stochastic by nature: it needs a deterministic substrate you can trust, and a harness it cannot
game. The agent edits a file, KonfAI checks it before anything runs, a benchmark the agent cannot change scores
the result, and what it did can be read and run again.

Around the engine: published models you run in one command, 3D Slicer extensions, an assistant in your browser,
an agent that inspects results, tools for any MCP client, and an open benchmark that scores every method the same
way.

## Where to start

<table>
  <tr>
    <td width="50%" valign="top">
      <sub>YOU HAVE SCANS</sub><br>
      <a href="#run-a-published-app"><strong>Run a published app →</strong></a><br>
      A segmentation, a synthetic CT or a registration in one command, with no training.
    </td>
    <td width="50%" valign="top">
      <sub>YOU HAVE A DATASET</sub><br>
      <a href="#train-your-own"><strong>Train your own →</strong></a><br>
      Install, then run the first example from start to finish, on a CPU.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <sub>YOU HAVE A PYTORCH OR MONAI MODEL</sub><br>
      <a href="https://konfai.readthedocs.io/en/latest/usage/adopting-konfai.html"><strong>Bring your model →</strong></a><br>
      The engine around it in two calls: patches, blending, streamed writes.
    </td>
    <td width="50%" valign="top">
      <sub>YOU WOULD RATHER ASK</sub><br>
      <a href="https://konfai.readthedocs.io/en/latest/usage/studio.html"><strong>Open KonfAI Studio →</strong></a><br>
      Say it in plain words; an assistant does it with you, on your machine.
    </td>
  </tr>
</table>

## Run a published app

```bash
pip install "konfai[imaging]" konfai-apps
konfai-apps infer VBoussot/TotalSegmentator-KonfAI:total -i ct.nii.gz -o Output/ --gpu 0
```

The weights come from Hugging Face on the first run. 90 apps are published in ten repositories, and every one
takes the same commands (`infer`, `eval`,
`uncertainty`, `fine-tune`), from a terminal, from Python, from a server or from 3D Slicer.

<p align="center">
  <a href="https://fideus-labs.github.io/KonfAI/apps.html"><img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/docs/source/_static/readme/konfai-apps.webp" alt="Six published apps, each a result under a plane of light: IMPACT-Reg aligns a moving CT onto a fixed one, TotalSegmentator labels the organs and bones of a trunk, IMPACT-Synth makes a CT from a head MR, IMPACT-Seg labels a whole body, MRSegmentator the abdomen, and DentalSegmentator the jaws and teeth of a skull." width="100%"></a>
</p>

| App | What it does |
| --- | --- |
| [**TotalSegmentator-KonfAI**](https://huggingface.co/VBoussot/TotalSegmentator-KonfAI) | The TotalSegmentator models: 117 structures on CT, 50 on MRI. 4.4× faster than the original on a standard CT, with 12× less memory |
| [**MRSegmentator-KonfAI**](https://huggingface.co/VBoussot/MRSegmentator-KonfAI) | 40 structures on an MR or a CT, a five-fold ensemble |
| [**DentalSegmentator-KonfAI**](https://huggingface.co/VBoussot/DentalSegmentator-KonfAI) | Jaws, teeth and mandibular canal of a CT or a CBCT |
| [**IMPACT-Seg**](https://huggingface.co/HCedric/IMPACTSeg) | 126 structures on CT, CBCT and MRI, with one network |
| [**IMPACT-Synth**](https://huggingface.co/VBoussot/ImpactSynth) | A synthetic CT from an MR or a CBCT |
| [**IMPACT-Reg**](https://huggingface.co/VBoussot/ImpactReg) | Aligns two scans of any modality: 11 presets over elastix with IMPACT, ConvexAdam and FireANTs |
| [**IMPACT-Seg-Lesion**](https://huggingface.co/HCedric/IMPACT-Seg-Lesion) | One lesion of a CT, an MR or a PET, from clicks or a box |
| **FidOpt baselines** | 68 published methods, ported to run in KonfAI: [segmentation](https://huggingface.co/fideus-labs/fidopt-segmentation), [registration](https://huggingface.co/fideus-labs/fidopt-registration) and [synthesis](https://huggingface.co/fideus-labs/fidopt-synthesis) |

In 3D Slicer, [SlicerKonfAI](https://github.com/vboussot/SlicerKonfAI) runs every app on the volumes of a scene,
and [SlicerImpactReg](https://github.com/vboussot/SlicerImpactReg) the registration presets. A model you trained
ships the same way: one folder with its configs and weights.
[**Apps guide**](https://konfai.readthedocs.io/en/latest/usage/apps.html)

## Train your own

**A dataset is folders of cases.** One folder per case, one file per group (a named volume such as `CT` or `SEG`),
in MetaImage, NIfTI, NRRD, DICOM, HDF5 or OME-Zarr.

**One file per workflow.** Each command reads one YAML file:

| Command | File | It does |
| --- | --- | --- |
| `konfai TRAIN` | `Config.yml` | Fits the model and keeps its checkpoints (`RESUME` continues it) |
| `konfai PREDICTION` | `Prediction.yml` | Turns inputs into outputs with any method: a checkpoint, an ensemble, or an algorithm with no training |
| `konfai EVALUATION` | `Evaluation.yml` | Scores the outputs against references, case by case |
| `konfai TRANSFORM` | `Transform.yml` | Prepares a dataset: reads it, runs a chain on each case, writes the result |

**The file is the experiment.** Each key is an argument of a class: the model, the data, the losses, the optimizer.
You change an experiment by editing the file, not the code. After a run, KonfAI writes every default it resolved
back into the file, so the file is the complete record of what ran.

```yaml
# from examples/Segmentation/TwoClasses/Config.yml
Trainer:
  epochs: 20
  Model:
    classpath: default|UNet.yml            # a shipped model, or any class of yours
    UNet:
      parameters: {dim: 2, channels: [1, 4, 8, 16, 32], nb_class: 2}
      outputs_criterions:
        UNetBlock_0:Head:Softmax:          # a loss attaches to a named output of the network
          targets_criterions:
            SEG:
              criterions_loader:
                Dice: {is_loss: true, labels: [1]}
      optimizer: {name: AdamW, lr: 0.01}
  Dataset:
    dataset_filenames: [./Dataset:a:mha]   # the folder and its format
    Patch: {patch_size: [1, 32, 32]}
    batch_size: 4
```

**Out of core by construction.** Images stay on storage: every workflow can read them as patches and write its
result back patch by patch, blending the overlaps. Memory is a budget you give the run, not the size of the image,
and KonfAI takes the fastest route that fits it: what fits stays in memory, and a volume larger than memory is
trained on, predicted and prepared all the same. A stage that needs a whole volume says so before the run, and
that case then has to fit the budget.

### Quickstart

Four small CT volumes, one CPU, nothing to download. The last step checks the files the run wrote.

```bash
python -m venv .venv && . .venv/bin/activate
python -m pip install "konfai[imaging]"
git clone --branch "v$(konfai --version)" https://github.com/fideus-labs/KonfAI.git
cp -r KonfAI/examples/Segmentation/TwoClasses konfai-first-run && cd konfai-first-run

export OMP_NUM_THREADS=1
python quickstart.py prepare
konfai TRAIN -y --cpu 1 --config Config.yml
konfai PREDICTION -y --cpu 1 --config Prediction.yml --models "$(python quickstart.py checkpoint)"
konfai EVALUATION -y --cpu 1 --config Evaluation.yml
python quickstart.py verify
```

The [**Quickstart**](https://konfai.readthedocs.io/en/latest/quickstart.html) explains each file. Then
[`Segmentation_demo.ipynb`](https://github.com/fideus-labs/KonfAI/blob/main/examples/Segmentation/Segmentation_demo.ipynb)
trains 41 classes on real pelvis CT, and the
[examples](https://konfai.readthedocs.io/en/latest/examples/index.html) cover synthesis and registration.

<details>
<summary><strong>Bring a PyTorch or MONAI model, with no YAML</strong></summary>

<br>

The engine takes a model you already have: the patches, the overlap blending, the streamed writes and the run
record come with it.

```python
import konfai
from monai.networks.nets import UNet
from konfai.data.transform import Argmax, TensorCast
from konfai.metric.measure import CrossEntropyLoss

if __name__ == "__main__":
    model = UNet(spatial_dims=2, in_channels=1, out_channels=41, channels=(32, 64, 128, 256), strides=(2, 2, 2))
    checkpoints = konfai.train_model(model, "./Dataset:mha", inputs="CT", targets="SEG", loss=CrossEntropyLoss(),
                                     patch=[1, 256, 256], epochs=20, batch_size=8,
                                     transforms={"SEG": [TensorCast(dtype="int64")]})
    konfai.predict_model(model, "./Dataset:mha", inputs="CT", patch=[1, 256, 256], output="./Pred:mha",
                         checkpoints=sorted(checkpoints.glob("[0-9]*.pt"))[-1],
                         final_transforms=[Argmax(), TensorCast(dtype="uint8")])
```

A MONAI Bundle imports the same way (`konfai.import_bundle`). The four workflows are Python functions too:
`konfai.train`, `predict`, `evaluate` and `transform` return structured results, for a sweep or a notebook.
See [Adopt from PyTorch or MONAI](https://konfai.readthedocs.io/en/latest/usage/adopting-konfai.html) and
[Python workflows](https://konfai.readthedocs.io/en/latest/usage/python-api.html).

</details>

## Built on the engine

**You drive, or an agent does.** Every stage runs from the command line, from Python or from 3D Slicer. It runs
from a conversation too: a chat in KonfAI Studio, or your own AI assistant through KonfAI MCP.

<table>
  <tr>
    <td width="50%"><img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/studio-viewer.webp" alt="KonfAI Studio: the assistant checks a pelvis CT dataset against a published app on the left; a CT beside its coloured label map on the right." /></td>
    <td width="50%"><img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/scout-verdict.webp" alt="KonfAI Scout's verdict on a pelvis CT segmentation, with its confidence and the errors found." /></td>
  </tr>
  <tr>
    <td><strong>KonfAI Studio</strong>: say what you want; the assistant writes the configs, runs them on your machine and shows the result.</td>
    <td><strong>KonfAI Scout</strong>: a score says how good a result is. Scout reads it like a person at a viewer and says where it is wrong, and why.</td>
  </tr>
  <tr>
    <td><img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/slicer-inference.webp" alt="3D Slicer with the KonfAI Apps panel: IMPACT-Seg has run on a pelvis CT, and its structures are drawn over three slices and in 3D." /></td>
    <td><img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/edge-segmentation.webp" alt="KonfAI Edge in a browser: TotalSegmentator has run on a CT of the trunk, and the structures it found are in colour over three slices and in 3D." /></td>
  </tr>
  <tr>
    <td><strong>3D Slicer</strong>: the published apps and the registration presets, on the volumes of a scene.</td>
    <td><strong>KonfAI Edge</strong>: the same apps in a browser tab, on your GPU, with no server.</td>
  </tr>
</table>

| Piece | What it is | Get it |
| --- | --- | --- |
| **KonfAI** | The engine: train, predict, evaluate and prepare datasets from YAML | `pip install "konfai[imaging]"` |
| **KonfAI Apps** | A trained model packaged with its configs and weights, run with one command | `pip install konfai-apps` |
| **KonfAI Studio** | A chat in your browser over your datasets, with a viewer, on your own model endpoint | `pip install konfai-studio` |
| **KonfAI MCP** | The whole loop as tools for Claude Code, Codex or any MCP client | `pip install konfai-mcp` |
| **KonfAI Scout** | Visual inspection of one result, with located defects and their measurements | `pip install konfai-scout` |
| **FidOpt** | The open benchmark: public datasets, the same rules for every method | [fidopt.io](https://fidopt.io/) |
| **KonfAI Edge** | The same apps in a browser tab, on your GPU, with no server | [open an app](https://fideus-labs.github.io/KonfAI/apps.html) |
| **FidLab** | An agent that improves a method round after round, scored by FidOpt | coming |

**Reproducible methods today, autonomous discovery next.** KonfAI, its apps, Studio, MCP, Scout, Edge and
FidOpt are here today. FidLab is coming.

## Research, from craft to scale

By hand, a method is scored on a benchmark of its own, with metrics of its own, after its settings were tuned to
that one dataset. The tools around KonfAI take each of the three to scale:

| By hand | At scale |
| --- | --- |
| A benchmark of your own | [**FidOpt**](https://fidopt.io/): 355 public datasets, the same for every method |
| Metrics of your own | One scoring per task, the same for every method and every case (TRE, Dice, HD95 and folding for a registration) |
| Settings tuned to one dataset | [**FidLab**](https://fideus-labs.github.io/KonfAI/fidlab.html) (coming): an agent searches across datasets, and a gain counts only if it beats a rerun |

**When the score becomes the target**, it stops being a good measure (Goodhart's law): a method developed for a
metric can win a benchmark and stop being a good method. Four things push back: several metrics read together,
good ground truth, many datasets, and [KonfAI Scout](https://konfai.readthedocs.io/en/latest/usage/scout.html), which says what the
metrics do not.

## Put to the test

<table>
  <tr>
    <td width="33%" align="center" valign="top">
      <h2>6</h2>
      top-ranking results at MICCAI 2024 and 2025 challenges, with KonfAI for the training, the trials or the evaluation<br>
      <sub><a href="https://github.com/vboussot/Synthrad2025_Task_1">SynthRAD2025 Task 1</a> · <a href="https://github.com/vboussot/Synthrad2025_Task_2">Task 2</a> · <a href="https://github.com/vboussot/CurvasPDACVI">CURVAS-PDACVI 2025</a> · <a href="https://github.com/vboussot/CURVAS">CURVAS 2024</a> · <a href="https://github.com/vboussot/Panther">PANTHER</a> · <a href="https://github.com/vboussot/TrackRAD2025">TrackRAD2025</a></sub>
    </td>
    <td width="33%" align="center" valign="top">
      <h2>4.4×</h2>
      faster than the original TotalSegmentator on a standard CT, with 12× less host memory<br>
      <sub><a href="https://github.com/fideus-labs/KonfAI/tree/main/apps/totalsegmentator">the measurements</a></sub>
    </td>
    <td width="33%" align="center" valign="top">
      <h2>90</h2>
      published apps, from ten repositories, that run with the same four commands<br>
      <sub><a href="https://huggingface.co/models?library=konfai">on Hugging Face</a></sub>
    </td>
  </tr>
</table>

In print: [KonfAI: A Modular and Fully Configurable Framework for Deep Learning in Medical Imaging](https://www.arxiv.org/abs/2508.09823)
(Boussot & Dillenseger, 2025).

## Home of IMPACT

A network trained to segment builds internal representations of anatomy: its deep layers hold structures and their
borders, whatever the modality. IMPACT works in that space, for three tasks. Registration measures how well two
scans line up there ([IMPACT](https://arxiv.org/abs/2503.24121)), synthesis keeps the anatomy there while the
appearance changes ([IMPACT-Synth](https://arxiv.org/abs/2609.29387)), and one network names those structures on
CT, CBCT and MRI ([IMPACT-Seg](https://arxiv.org/abs/2611.32903)). The losses are KonfAI components
(`IMPACTReg`, `IMPACTSynth`), and the three are published apps.

## What you can configure

Everything below is named in YAML. Any other importable class works too, in the `module:Class` form
(`monai.losses:DiceLoss`, `torch:nn:L1Loss`, or a local `Model:MyNet`).

| Kind | Examples |
| --- | --- |
| [Models](https://konfai.readthedocs.io/en/latest/reference/components/models.html) | `UNet`, `NestedUNet`, `ResNet`, `UNETR`, `VAE`, `VoxelMorph`, GAN and diffusion families |
| [Losses and metrics](https://konfai.readthedocs.io/en/latest/reference/components/losses-metrics.html) | `Dice`, `MAE`, `PSNR`, `SSIM`, `LPIPS`, `FID`, `CrossEntropyLoss`, `TRE`, `IMPACTReg`, `IMPACTSynth` |
| [Transforms](https://konfai.readthedocs.io/en/latest/reference/components/transforms.html) | `Standardize`, `Normalize`, `Clip`, `Resample`, `OneHot`, `Crop`, about forty in all |
| [Augmentations](https://konfai.readthedocs.io/en/latest/reference/components/transforms.html#augmentations) | `Flip`, `Rotate`, `Elastix`, `Noise`, `CutOUT`, about fifteen in all |
| [Storage](https://konfai.readthedocs.io/en/latest/reference/components/storage-backends.html) | ITK formats, HDF5, DICOM series, OME-Zarr (on disk or on S3) |

## Documentation

Everything is on **[konfai.readthedocs.io](https://konfai.readthedocs.io/en/latest/)**, starting with
[the big picture](https://konfai.readthedocs.io/en/latest/overview.html):

- [Quickstart](https://konfai.readthedocs.io/en/latest/quickstart.html): the first run, file by file
- [Core concepts](https://konfai.readthedocs.io/en/latest/config_guide/index.html): how a YAML file becomes Python objects
- [Large images](https://konfai.readthedocs.io/en/latest/usage/large-images.html): what streams, and how memory is bounded
- [Apps](https://konfai.readthedocs.io/en/latest/usage/apps.html): run, evaluate, fine-tune and package a model
- [CLI reference](https://konfai.readthedocs.io/en/latest/reference/cli.html) and
  [glossary](https://konfai.readthedocs.io/en/latest/reference/glossary.html)

## Install

```bash
pip install "konfai[imaging]"     # the engine and every imaging format (recommended)
pip install konfai                # the engine alone
```

The other extras (`monai`, `smp`, `lpips`, `export`, `cluster`, …) and a reproducible Pixi setup are in the
[installation guide](https://konfai.readthedocs.io/en/latest/getting-started/installation.html). A Docker image
is published as `vboussot/konfai`.

## Contributing

```bash
git clone https://github.com/fideus-labs/KonfAI.git && cd KonfAI
pixi install
pixi run test      # the test suite
pixi run check     # lint, format check and tests, before a pull request
```

Contributions are welcome: examples, docs, tests, models, transforms or apps. Read
[`AGENTS.md`](https://github.com/fideus-labs/KonfAI/blob/main/AGENTS.md) first (conventions, commands and the
rules of the repository) and the [developer guide](https://konfai.readthedocs.io/en/latest/development.html).

## Citation

```bibtex
@article{boussot2025konfai,
  title   = {KonfAI: A Modular and Fully Configurable Framework for Deep Learning in Medical Imaging},
  author  = {Boussot, Valentin and Dillenseger, Jean-Louis},
  journal = {arXiv preprint arXiv:2508.09823},
  year    = {2025}
}
```

<br>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/konfai-logo.png">
    <img src="https://raw.githubusercontent.com/fideus-labs/KonfAI/main/site/assets/konfai-logo-light.png" alt="KonfAI" width="140">
  </picture>
  <br>
  <sub>Licensed under <a href="https://github.com/fideus-labs/KonfAI/blob/main/LICENSE">Apache-2.0</a> · <a href="#readme-top">Back to top</a></sub>
</p>
