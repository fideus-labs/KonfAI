# Run a published app

A KonfAI app packages a trained model, its weights and its configuration. This guide runs
ImpactSeg on one CT, MR or CBCT image and writes a segmentation with 11 labels.
For a fixed/moving image pair, use {doc}`registration`.

## Install and run

Use Python 3.11 or newer in your working environment. See {doc}`../getting-started/installation`
for environment and GPU setup.

```bash
python -m pip install "konfai[imaging]" konfai-apps
konfai-apps infer VBoussot/ImpactSeg:body -i ./scan.mha -o ./Output --gpu 0
```

Replace `./scan.mha` with your image path. `--gpu 0` selects the first GPU;
use `--cpu 1` instead to run on the CPU. The first run downloads the app's weights
and installs any missing app requirements, so it takes longer than later runs.

An app imports Python code and installs its requirements by default. Use a source
you trust. Set `KONFAI_APPS_INSTALL_REQUIREMENTS=0` to manage requirements yourself.

An OME-Zarr store in object storage is read where it is, chunk by chunk, with
`pip install "konfai[s3]"` and the usual credentials (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`,
`FSSPEC_S3_ENDPOINT_URL` for another S3 endpoint, `FSSPEC_S3_ANON=true` for a public bucket):

```bash
konfai-apps infer VBoussot/ImpactSeg:body -i s3://bucket/study/scan.ome.zarr -o ./Output --gpu 0
```

A store a web server serves is read the same way, from its `https://` (or `http://`) address. Only a
store is read in place: a `.mha` or `.nii.gz` there is a whole file, copy it first. The output is
always written locally.

## Check the result

For this app, open `Output/ImpactSeg-Body/Output/P000/Output.mha`. The command
prints the files written for each case and keeps the run logs. Open the label image
alongside your input in an image viewer, such as 3D Slicer: check that they align and
that the labels identify the expected anatomy. A successful command does not establish
accuracy on your data.

For an example that downloads its own input and displays the result, open the
[ImpactSeg notebook](https://github.com/fideus-labs/KonfAI/blob/main/examples/ImpactSeg/ImpactSeg_demo.ipynb).
The {doc}`gallery <../examples/visual-gallery>` shows other completed app runs.

## Choose another app

| App reference | Input | Output |
| --- | --- | --- |
| `VBoussot/ImpactSeg:body` | CT, MR or CBCT | 11-label segmentation |
| `HCedric/IMPACTSeg:fine-3d` | CT, MR or CBCT | 126-label segmentation |
| `VBoussot/ImpactSynth:MR` | MR | Synthetic CT |
| `VBoussot/ImpactSynth:CBCT` | CBCT | Synthetic CT |
| `VBoussot/MRSegmentator-KonfAI:MRSegmentator` | MR | 40-label segmentation |
| `VBoussot/TotalSegmentator-KonfAI:total` | CT | 117-label segmentation |

Replace the app reference in the command above. App-specific notebooks are listed in
{doc}`../examples/index`; each bundle's README describes its variants and benchmarks.

A reference is `owner/repository:app` or a local app folder. To select an exact revision,
use `owner/repository@revision:app`. Without a revision, the installed release tries its
matching version tag, then `main`. `konfai-apps download APP` fetches an app, its weights,
the model files its `app.json` lists and the apps it needs, and installs their requirements, so
that the app then runs with no network; replace `APP` with the reference you chose.

## Evaluate or estimate uncertainty

These operations depend on the configurations the app provides:

| Operation | Input it needs | Result |
| --- | --- | --- |
| `infer` | Original image | Prediction |
| `eval` | Prediction and matching reference | Metrics |
| `uncertainty` | Saved multi-channel inference stack | Uncertainty map |
| `pipeline` | Original image; reference for evaluation | Inference and supported follow-up stages |

For example, evaluate an ImpactSynth prediction against its paired CT:

```bash
konfai-apps eval VBoussot/ImpactSynth:MR -i ./prediction.mha --gt ./reference_ct.mha
```

Replace both paths with aligned images from the same case. To retain the copies needed
for uncertainty, pass `-uncertainty` to `infer`. The `uncertainty` command consumes that
saved stack, not the original input image. See {doc}`../reference/cli` for the options.

## Inspect a result

`inspect` has [KonfAI Scout](https://github.com/fideus-labs/KonfAI/tree/main/konfai-scout) (`pip install "konfai-scout[scout]"`)
look at a result as a reader does at a viewer. It writes, for each case, a report of what is wrong and where:
`report.md`, `report.json` with each error's box in millimetres, and the views it looked at. The app ships nothing
for it: its `task` (a segmentation, a registration or a synthesis) and the names of its labels are enough.

```bash
konfai-apps inspect VBoussot/ImpactSynth:MR -i ./mr.mha -i ./prediction.mha --gt ./reference_ct.mha --gpu 0
```

`-i` takes what the app read, in its order, then what it wrote; `--gt` the reference, when there is one: what the
result gets wrong is then measured against it. `--provider` is who reads:

| `--provider` | Reads with | Needs |
| --- | --- | --- |
| `scout` (the default) | KonfAI Scout's own model, on this machine: no image leaves it | a GPU of 24 GB (`--gpu`), `vllm` on the `PATH` |
| `codex`, `claude-code` | ChatGPT or Claude, under your login | the Codex CLI or Claude Code, `--allow-cloud-images` |
| `anthropic`, `openai` | the API (`--model`), or a server of yours (`--base-url`) | a key and `--allow-cloud-images`, or the server |
| `mock` | a heuristic, no model | nothing |

A finding is a place to look at, not a verdict. `pipeline --inspect PROVIDER` ends with this inspection of what it
predicted (`Inspections/` in its output), `--gt` being its reference for a segmentation or a synthesis; a
registration is inspected there without a reference and without a mask.

## Run on a server or from Slicer

A remote run uploads the inputs, streams logs and downloads the result. Install
`"konfai-apps[server]"` on the server and follow the {doc}`server reference <../reference/app-server-api>`
for its app allowlist, authentication and deployment.

[SlicerKonfAI](https://github.com/vboussot/SlicerKonfAI) runs apps from 3D Slicer,
locally or on a server, and loads their outputs into the scene.

## The ecosystem around an app

| Tool | Use it to |
| --- | --- |
| KonfAI | Train, predict, evaluate or prepare data from a configuration |
| KonfAI Apps | Run and distribute a packaged workflow |
| KonfAI MCP | Operate those workflows through MCP tools |
| KonfAI Studio | Use those tools through a chat interface |

To adapt weights or distribute your own model, continue with {doc}`packaging-apps`.
