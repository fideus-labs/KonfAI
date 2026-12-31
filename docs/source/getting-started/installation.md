# Installation

KonfAI needs **Python 3.11 or newer**. This is the line most people want:

```bash
python -m pip install "konfai[imaging]"
```

`konfai` on its own has **no image reader**, so it cannot open a `.mha`. The
`[imaging]` extra adds the readers for all four storage backends (ITK, HDF5,
DICOM, OME-Zarr). You do not need `[dicom]` or `[omezarr]` on top of it.

For a project, pin the version you start with (`konfai[imaging]==X.Y.Z`): a release may change what a config or a
call means, and the [changelog](https://github.com/fideus-labs/KonfAI/blob/main/CHANGELOG.md) says how to follow.

Check the result:

```bash
python -c "import konfai; print(konfai.__version__)"
konfai --help
```

The wheel does not contain the examples. To run them, install from a checkout:

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI
python -m pip install ".[imaging]"
```

## GPU

KonfAI depends on `torch` but cannot pick the wheel that matches your drivers
and CUDA version. If your PyTorch already matches your machine, there is nothing
to do. For a specific CUDA or a CPU-only build, install PyTorch first, then
KonfAI. The `export`, `all` and `dev` extras need PyTorch 2.7 or later, but not
2.9. For containers, see [Docker](#docker) below.

## Platforms

KonfAI runs on Linux, macOS and Windows. Two things differ outside Linux:

- **GPUs are CUDA devices.** KonfAI does not use Apple's Metal (MPS) backend, so
  on macOS every workflow runs on the CPU: leave `--gpu` out and choose the
  number of processes with `--cpu N`.
- **Windows runs TRAIN, RESUME and EVALUATION on one process** (`--cpu 1` or a
  single `--gpu`) and refuses more. PREDICTION and TRANSFORM can use several. See
  [How a run is launched](../reference/cli.md#how-a-run-is-launched).

## The extras

Take one when you need a specific reader, metric or tool. `[all]` takes
every extra but `monai`, `[dev]` adds the test, lint and docs tooling.

| Extra | Pulls in | Use it for |
| --- | --- | --- |
| `imaging` | `SimpleITK`, `h5py`, `pydicom`, `zarr`, `ngff-zarr`, `dask` | all four storage backends at once: ITK, HDF5, DICOM, OME-Zarr |
| `itk` | `SimpleITK` | ITK formats only (`.mha`, `.nii.gz`, …) |
| `hdf5` | `h5py` | HDF5-backed datasets |
| `dicom` | `pydicom` | DICOM series, see {doc}`../reference/components/storage-backends` |
| `omezarr` | `zarr`, `ngff-zarr` | OME-Zarr / OME-NGFF, see {doc}`../reference/components/storage-backends` |
| `s3` | `s3fs`, `aiohttp` | reading a dataset root from `s3://`, see {doc}`../reference/components/storage-backends` |
| `tensorboard` | `tensorboard` | TensorBoard logging |
| `monitoring` | `nvidia-ml-py` | GPU monitoring |
| `smp` | `segmentation-models-pytorch` | the SMP model bridge, **required by `examples/Synthesis`** |
| `monai` | `monai` below 1.6 | MONAI networks and losses named by classpath (`monai.networks.nets:UNet`) and MONAI Bundles, see {doc}`../usage/adopting-konfai` |
| `lpips` | `lpips` | the `LPIPS` metric |
| `vtk` | `vtk` | VTK rendering and mesh features |
| `export` | `onnx`, `onnxruntime`, `onnxscript` 0.6.1+, `onnx-ir` 0.1.15+, `torch>=2.7,!=2.9.*` | ONNX export, see {doc}`../usage/python-api`. KonfAI turns off the usage data ONNX Runtime sends to Microsoft; `ORT_DISABLE_TELEMETRY=0` leaves it on |
| `check` | `jsonschema` | `konfai <WORKFLOW> --check`, see {doc}`../reference/cli` |
| `cluster` | `submitit` | the `konfai-cluster` submitter |
| `all` | everything above but `monai`, plus `huggingface_hub` | one shot; `huggingface_hub` serves the `IMPACT*` criteria's feature-extractor downloads |
| `dev` | pytest, ruff, mypy, sphinx, … | working on KonfAI itself |

## Running packaged apps

Apps live in their own package:

```bash
python -m pip install konfai-apps
```

It gives you the `konfai-apps` and `konfai-apps-server` commands, plus the
Python API under `konfai_apps`. Check them with `konfai-apps --help` and
`konfai-apps-server --help`. The server needs the `server` extra
(`python -m pip install "konfai-apps[server]"`). `konfai-cluster` ships with `konfai` itself. The
`cluster` extra adds `submitit`, which a SLURM submission needs.

To work on one of the bundled apps (`apps/impact_seg`, `apps/impact_synth`,
`apps/impact_reg`, `apps/mrsegmentator`, `apps/totalsegmentator`), install the
three packages from the same checkout:

```bash
python -m pip install -e . -e konfai-apps -e apps/impact_seg
```

A released bundle pins `konfai` and `konfai-apps` to its own version.

## Pixi

[Pixi](https://pixi.sh) pins system libraries as well as Python packages, so it
is the reproducible option and the one to use when working on KonfAI itself.

```bash
pixi add konfai        # a released version, in your own project
```

From a checkout:

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI
pixi install           # every environment, locked
pixi run test-fast     # the iteration loop
pixi run lint          # ruff over the source tree
pixi run check         # lint + format + tests, before pushing
```

{doc}`../development` has the full task list.

## From source, without Pixi

An editable install works when Pixi is not available or when you already have an
environment:

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI
python -m pip install -e ".[imaging,dev]"
pytest tests/
```

## If something is missing

{doc}`../troubleshooting` covers the install-time symptoms: a
`ModuleNotFoundError`, a missing command, a GPU that PyTorch sees and KonfAI
does not.

```{include} ../../../docker/README.md
:heading-offset: 1
```

The `docker run` examples above mount the current directory as `/workspace`:
run them from the directory that contains your configs, data, and checkpoints.

Next: {doc}`../quickstart` trains, predicts and evaluates four synthetic CT
volumes on CPU, then verifies the outputs. {doc}`../reference/cli` lists every
command and flag.
