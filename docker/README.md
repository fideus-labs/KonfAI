# Docker

Run the KonfAI commands from a container, on a workspace you mount. Pull the published image, or
build your own with the two files of this directory:

- `Dockerfile`: builds a KonfAI image with PyTorch preinstalled
- `entrypoint.sh`: forwards commands to `konfai` and related CLIs

## Docker Hub

The official image is available on Docker Hub as `vboussot/konfai`. Pull it:

```bash
docker pull vboussot/konfai
```

Every release also has its own tag:

```bash
docker pull vboussot/konfai:1.9.0
```

If you build the image locally instead, replace `vboussot/konfai` with your local tag, such as `konfai`, in the examples below.

Run the default help command:

```bash
docker run --rm vboussot/konfai
```

## What the image provides

The image provides the KonfAI commands:

- `konfai`
- `konfai-apps`
- `konfai-apps-server`
- `konfai-cluster`

With no command, the container runs `konfai --help`.
If the first argument is a program on the image's `PATH` (`konfai-apps`, `python`, `bash`, ...), it runs as
given. Anything else is forwarded to `konfai`, so `TRAIN ...` runs `konfai TRAIN ...`.

## GPU runtime

The default image installs the newest PyTorch and torchvision that `TORCH_INDEX_URL` serves (CUDA 12.8
by default). GPU access also depends on the host runtime.

Check CUDA:

```bash
docker run --rm -it --gpus all vboussot/konfai \
  python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

If CUDA is not visible inside the container, check:

- NVIDIA drivers on the host with `nvidia-smi`
- Docker GPU support with `docker run --rm --gpus all nvidia/cuda:12.8.1-runtime-ubuntu24.04 nvidia-smi`
- `nvidia-container-toolkit` installation on the host

## Run KonfAI

Run the commands from the directory that holds the configs and the data: a relative path such as
`./Dataset`, and a local classpath such as `Model:UNetpp5`, resolve against that directory. The
commands below run from `examples/Segmentation`, with its demo data downloaded as its README shows.

Train:

```bash
docker run --rm -it \
  --gpus all \
  -v "$(pwd):/workspace" \
  -w /workspace \
  vboussot/konfai TRAIN --gpu 0 -c Config.yml
```

Run prediction or evaluation:

```bash
docker run --rm -it \
  --gpus all \
  -v "$(pwd):/workspace" \
  -w /workspace \
  vboussot/konfai PREDICTION --models Checkpoints/SEG_BASELINE/[0-9]*.pt --gpu 0 -c Prediction.yml
```

```bash
docker run --rm -it \
  -v "$(pwd):/workspace" \
  -w /workspace \
  vboussot/konfai EVALUATION -c Evaluation.yml
```

The `Synthesis` example also needs `segmentation_models_pytorch`: build the image with
`--build-arg KONFAI_EXTRAS=imaging,smp` to run it (see "Local build" below).

## Run KonfAI apps

The named volume `konfai-cache` keeps the apps downloaded from Hugging Face from one run to the
next. Without it, `--rm` discards them and every run downloads the app again. Mount
`/root/.cache/huggingface` and not all of `/root/.cache`: a run keeps decompressed copies of its
compressed inputs under `/root/.cache/konfai`, and a stopped container would leave them in the
volume.

Run an app command:

```bash
docker run --rm -it \
  --gpus all \
  -v "$(pwd):/workspace" \
  -v konfai-cache:/root/.cache/huggingface \
  -w /workspace \
  vboussot/konfai konfai-apps infer my_app -i input.mha -o ./Output
```

Run the apps server, where `apps.json` lists the apps it exposes:

```bash
echo '{"apps": ["VBoussot/ImpactSynth:CBCT", "VBoussot/ImpactSynth:MR"]}' > apps.json
docker run --rm -it -p 8000:8000 \
  --gpus all \
  -v "$(pwd):/workspace" \
  -v konfai-cache:/root/.cache/huggingface \
  -w /workspace \
  -e KONFAI_API_TOKEN=my-token \
  vboussot/konfai konfai-apps-server --host 0.0.0.0 --port 8000 --apps apps.json
```

## Local build

The image installs the wheels it finds in `dist/`, so build them first. Empty `dist/` before you
build: each build adds its own version there, and the image refuses two wheels of one package.

```bash
rm -rf dist
python -m build --wheel --outdir dist .
python -m build --wheel --outdir dist ./konfai-apps
docker build -f docker/Dockerfile -t konfai .
```

A local build ships the working tree. For a published release, pull its tag rather than rebuilding
it.

Build with additional optional dependencies:

```bash
docker build -f docker/Dockerfile \
  --build-arg KONFAI_EXTRAS=imaging,cluster \
  -t konfai .
```

Build a CPU-only image:

```bash
docker build -f docker/Dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  -t konfai-cpu .
```
