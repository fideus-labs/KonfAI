# Installation

KonfAI needs **Python 3.11 or newer** and runs on Linux, macOS and Windows.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install "konfai[imaging]" konfai-apps
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

`[imaging]` adds the image readers (NIfTI, MetaImage, NRRD, DICOM, HDF5, OME-Zarr): `konfai` alone cannot open an
image. `konfai-apps` runs the published models.

Check the result:

```bash
konfai --version
konfai-apps --help
```

Next: {doc}`../usage/apps` runs a published model, {doc}`../quickstart` trains a first one.
If a command is missing or an import fails, see {doc}`../troubleshooting`.

## GPU

Check that PyTorch sees your card:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If it prints `False` on a machine with an NVIDIA card, install the
[PyTorch build for your CUDA version](https://pytorch.org/get-started/locally/), then KonfAI again.

- **macOS**: KonfAI does not use Apple's Metal (MPS), so every command runs on the CPU, with `--cpu N`.
- **Windows**: `TRAIN`, `RESUME` and `EVALUATION` run on one process (`--cpu 1` or one GPU). `PREDICTION` and
  `TRANSFORM` can use several.

## Other ways to install

- **In a project**: pin the version, `konfai[imaging]==X.Y.Z`. A release may change what a config means, and the
  [changelog](https://github.com/fideus-labs/KonfAI/blob/main/CHANGELOG.md) says how to follow.
- **With Pixi**: `pixi add konfai`.
- <a id="docker"></a>**With Docker**: {doc}`../usage/docker`.
- **From source**, to work on KonfAI: {doc}`../development`.

## The extras

`[imaging]` is enough for most work. Take another one when you need what it adds, for example
`python -m pip install "konfai[imaging,tensorboard]"`.

| Extra | Adds |
| --- | --- |
| `imaging` | Every image format: `itk`, `hdf5`, `dicom` and `omezarr` together |
| `itk` | ITK formats only (`.mha`, `.nii.gz`, …) |
| `hdf5` | HDF5 datasets |
| `dicom` | DICOM series |
| `omezarr` | OME-Zarr |
| `s3` | A dataset read from `s3://` ({doc}`../reference/components/storage-backends`) |
| `tensorboard` | Training curves in TensorBoard |
| `monitoring` | GPU monitoring |
| `monai` | MONAI networks and losses, MONAI Bundles ({doc}`../usage/adopting-konfai`) |
| `smp` | segmentation-models-pytorch networks, needed by the Synthesis example |
| `lpips` | The `LPIPS` metric |
| `vtk` | VTK rendering and mesh features |
| `check` | `konfai <WORKFLOW> --check` ({doc}`../reference/cli`) |
| `cluster` | SLURM submission with `konfai-cluster` |
| `export` | ONNX export ({doc}`../usage/python-api`). Needs PyTorch 2.7 or later, but not 2.9. KonfAI turns off the usage data ONNX Runtime sends to Microsoft; `ORT_DISABLE_TELEMETRY=0` leaves it on |
| `all` | Everything above but `monai`, plus `huggingface_hub`, which downloads the networks of the `IMPACT` losses |
| `dev` | Tests, lint and documentation tools |

`konfai-apps[server]` adds the {doc}`app server <../reference/app-server-api>`.
