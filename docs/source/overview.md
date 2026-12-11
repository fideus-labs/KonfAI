# The big picture

KonfAI is an engine that runs medical-image deep learning from YAML files, and a family of tools built on
that engine. This page is the map: what each piece is, how they follow one another, and where its guide is.

## The life of a method

A method goes through the same stages whatever its task: segmentation, synthesis or registration. You drive
each stage from the command line, from Python, from 3D Slicer, or from a conversation.

```{mermaid}
flowchart LR
    D[Data<br/>your images]:::cfg --> B([Build<br/>train and predict]):::cmd
    B --> S([Score<br/>evaluate]):::cmd
    S --> I([Inspect<br/>Scout]):::cmd
    I --> A[Ship<br/>an app]:::out
    I -. not good enough yet .-> B
```

| Stage | What happens | With | Guide |
| --- | --- | --- | --- |
| Data | Your images are read where they are, in their own format. A cohort can be resampled or converted first. | `konfai TRANSFORM` | {doc}`usage/making-data` |
| Build | One YAML file trains a model, a second one predicts with it. The model can be an algorithm that needs no training, such as a registration engine. | `konfai TRAIN`, `konfai PREDICTION` | {doc}`quickstart` |
| Score | Predictions are compared with references, case by case. [FidOpt](https://fidopt.io/) scores a method on public datasets, with the same rules for everyone. | `konfai EVALUATION` | {doc}`config_guide/evaluation` |
| Inspect | An agent reads one result like a person at a viewer and reports where it is wrong. | `konfai-scout inspect` | {doc}`usage/scout` |
| Ship | The trained model is packaged once, then run from a terminal, a server or 3D Slicer. | `konfai-apps infer` | {doc}`usage/apps` |

One score on one dataset says little, and a method tuned for a score stops being measured by it. Score several
metrics on several datasets, which FidOpt does with the same rules for everyone, and let Scout look at what no
metric says.

## The engine in four ideas

### One file per workflow

An experiment runs three commands in order: `TRAIN` fits a model, `PREDICTION` writes its outputs and
`EVALUATION` scores them. `RESUME` continues a training that stopped. `TRANSFORM` stands apart: it prepares
a dataset. Each command reads one YAML file.

| Command | File | It does |
| --- | --- | --- |
| `konfai TRAIN` / `RESUME` | `Config.yml` | Fits the model and keeps its checkpoints |
| `konfai PREDICTION` | `Prediction.yml` | Runs one or several checkpoints and writes the outputs |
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

Images stay on storage. Every workflow reads an image as patches and writes its result back patch by patch,
blending the overlaps. With a format read by region, the whole image never enters memory. That is how a volume
larger than memory is trained on, predicted and prepared.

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
| KonfAI Edge | A workflow compiled to run without Python, natively or in a browser. Not released yet. | {doc}`usage/portable` |

## Where to start

- You have images and want a result now: {doc}`usage/apps`.
- You want to train your own model: {doc}`quickstart`, then {doc}`config_guide/index`.
- You already have a PyTorch or MONAI model: {doc}`usage/adopting-konfai`.
