# The big picture

*From reproducible methods to autonomous discovery.*

KonfAI is an engine that describes a medical-imaging method in YAML files and runs it, and a family of tools
built on that engine. The whole experiment is declared in text files you version like code, so a method can be
run again as it was, and compared fairly with another: same cases, same scoring. A task becomes automatable when
its result is easy to verify, so an agent can then work on the method. A language model is stochastic by nature:
it needs a deterministic substrate you can trust, where KonfAI checks a file before anything runs and the file
says exactly what ran, and a harness it cannot game, where the scoring is not the agent's to change.
This page is the map: what each piece is, how they follow one another, and where its guide is.

## The life of a method

A method goes through the same stages whatever its task: segmentation, synthesis or registration. You drive
each stage, or an agent does: from the command line, from Python, from 3D Slicer, from a chat in KonfAI Studio, or
from your own AI assistant through KonfAI MCP.

```{raw} html
<figure class="kf-diagram">
  <ol class="kf-flow" style="--n: 6" aria-label="The life of a method">
    <li class="kf-step"><span>Data</span><b>Your images</b></li>
    <li class="kf-step"><span>Build</span><b>One YAML file</b></li>
    <li class="kf-step"><span>Run</span><b>Train, predict</b></li>
    <li class="kf-step kf-h-coral"><span>Inspect</span><b>Scout</b></li>
    <li class="kf-step kf-h-steel"><span>Score</span><b>Evaluate</b></li>
    <li class="kf-step kf-h-teal"><span>Ship</span><b>An app</b></li>
    <li class="kf-back kf-h-steel" style="grid-column: 2 / 6; --span: 4"><span><b>Improve</b>Not better yet? Change the method, score it again</span></li>
  </ol>
</figure>
```

| Stage | What happens | With | Guide |
| --- | --- | --- | --- |
| Data | Your images are read where they are, in their own format. A cohort can be resampled or converted first. | `konfai TRANSFORM` | {doc}`usage/making-data` |
| Build | One YAML file describes the method: its data, and a network to train or an algorithm to run as it is, such as a registration engine. | `Config.yml`, `Prediction.yml` | {doc}`config_guide/index` |
| Run | `TRAIN` fits a network. `PREDICTION` turns inputs into outputs with any method. | `konfai TRAIN`, `konfai PREDICTION` | {doc}`quickstart` |
| Inspect | A score says how good a result is. Scout reads one result like a person at a viewer and says where it is wrong. | `konfai-scout inspect` | {doc}`usage/scout` |
| Score | Predictions are compared with references, case by case. [FidOpt](https://fidopt.io/) scores a method on public datasets, with the same rules for everyone. | `konfai EVALUATION` | {doc}`config_guide/evaluation` |
| Improve | Not better yet? Change the method, run it and score it again. FidLab, not released yet, lets an agent do it round after round. | | |
| Ship | The trained model is packaged once, then run from a terminal, a server or 3D Slicer. | `konfai-apps infer` | {doc}`usage/apps` |

When a score becomes the target, it stops being a good measure. So score several metrics on several datasets,
which FidOpt does with the same rules for everyone, and let Scout say what the metrics do not.

## The engine in four ideas

### One file per workflow

An experiment runs three commands in order: `TRAIN` fits a model, `PREDICTION` writes its outputs and
`EVALUATION` scores them. `RESUME` continues a training that stopped. `TRANSFORM` stands apart: it prepares
a dataset. Each command reads one YAML file.

| Command | File | It does |
| --- | --- | --- |
| `konfai TRAIN` / `RESUME` | `Config.yml` | Fits the model and keeps its checkpoints |
| `konfai PREDICTION` | `Prediction.yml` | Turns inputs into outputs with any method: a checkpoint, an ensemble, or an algorithm with no training |
| `konfai EVALUATION` | `Evaluation.yml` | Scores the outputs against references |
| `konfai TRANSFORM` | `Transform.yml` | Reads a dataset, runs a chain on each case and writes the result |

Every option of these commands is in the {doc}`reference/cli`.

### The file is the experiment

A config says which Python objects to build and how they connect: the model, the data, the losses, the
optimizer and the training loop. Each key is an argument of a class. You change an experiment by editing the
file, not the code. After a run, KonfAI writes the file back with every default it resolved, so the file is
the complete record of what ran.

Start with {doc}`config_guide/index`.

### A dataset is folders of cases

One folder per case, and one file per group. A group is a named volume of the case, such as its `CT` or its
`SEG`.

```text
Dataset/
├── CASE_001/
│   ├── CT.mha
│   └── SEG.mha
└── CASE_002/
    ├── CT.mha
    └── SEG.mha
```

The config names the folder and its format, as in `./Dataset:mha`. KonfAI reads MetaImage, NIfTI, NRRD,
DICOM series, HDF5 and OME-Zarr. See {doc}`reference/components/storage-backends`.

### Out of core by construction

Images stay on storage. Every workflow can read an image as patches and write its result back patch by patch,
blending the overlaps. With a format read by region, an image larger than memory never enters it whole: that is
how it is trained on, predicted and prepared.

Memory is a budget, not the size of the image, and KonfAI takes the fastest route that fits it: what fits stays in
memory, what does not is streamed.

See {doc}`usage/large-images`.

## What is built on the engine

| Piece | What it is | Guide |
| --- | --- | --- |
| KonfAI Apps | A trained model packaged with its weights and its configuration, run with one command. | {doc}`usage/apps`, {doc}`usage/packaging-apps` |
| IMPACT-Reg | Registration presets that align two images of any modality. | {doc}`usage/registration` |
| KonfAI MCP | A server that lets an agent inspect data, write configs, run jobs and compare runs. | {doc}`usage/mcp` |
| KonfAI Studio | A chat in your browser that does the same, with a viewer for the results. | {doc}`usage/studio` |
| KonfAI Scout | An agent that inspects one result and reports located defects. | {doc}`usage/scout` |
| 3D Slicer | [SlicerKonfAI](https://github.com/vboussot/SlicerKonfAI) runs the apps on the volumes of a scene. | {doc}`usage/apps` |
| KonfAI Edge | The published apps in a browser tab, on your GPU, with nothing to install and no server. | [KonfAI Edge](https://fideus-labs.github.io/KonfAI/edge.html) |
| FidOpt | The open benchmark: public datasets, the same cases and the same scoring for every method. | [fidopt.io](https://fidopt.io/) |
| FidLab | An agent that improves a method round after round, scored by FidOpt. Not released yet. | |

## Where to start

- You have images and want a result now: {doc}`usage/apps`.
- You want to train your own model: {doc}`quickstart`, then {doc}`config_guide/index`.
- You already have a PyTorch or MONAI model: {doc}`usage/adopting-konfai`.
