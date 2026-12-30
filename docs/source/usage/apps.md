# Run a published app

A KonfAI app packages a trained model, its weights and its configuration. This guide runs
ImpactSeg on one CT, MR or CBCT image and writes a segmentation with 11 labels.
For a fixed/moving image pair, use {doc}`registration`.

## Install and run

Use Python 3.11 or newer in your working environment. See {doc}`../getting-started/installation`
for environment and GPU setup.

```bash
python -m pip install "konfai[imaging]" konfai-apps
konfai-apps infer HCedric/IMPACTSeg:coarse-3d -i ./scan.mha -o ./Output --gpu 0
```

Replace `./scan.mha` with your image path. `--gpu 0` selects the first GPU;
use `--cpu 1` instead to run on the CPU. The first run downloads the app's weights
and installs any missing app requirements, so it takes longer than later runs.

An app imports Python code and installs its requirements by default. Use a source
you trust. Set `KONFAI_APPS_INSTALL_REQUIREMENTS=0` to manage requirements yourself.

## Check the result

The segmentation is `Output/ImpactSeg-coarse-3d/Output/P000/Output.mha`. The command
prints the files written for each case and keeps the run logs. Open the label image
beside your input in a viewer such as 3D Slicer, and check that they align and
that the labels identify the expected anatomy. A successful command does not establish
accuracy on your data.

For an example that downloads its own input and displays the result, open the
[ImpactSeg notebook](https://github.com/fideus-labs/KonfAI/blob/main/examples/ImpactSeg/ImpactSeg_demo.ipynb).
The {doc}`gallery <../examples/visual-gallery>` shows other completed app runs.

## Choose another app

90 apps are published, in ten Hugging Face repositories:

| Repository | Apps | What they do |
| --- | --- | --- |
| `VBoussot/TotalSegmentator-KonfAI` | `total`, `total-3mm`, `total-3mm-crop`, `total_mr`, `total_mr-3mm`, `lung_vessels`, `teeth`, `craniofacial_structures` | Whole-body segmentation of a CT or an MR, and three finer tasks |
| `VBoussot/MRSegmentator-KonfAI` | `MRSegmentator` | 40-label segmentation of an MR or a CT |
| `VBoussot/DentalSegmentator-KonfAI` | `DentalSegmentator` | Jaws, teeth and mandibular canal of a CT or a CBCT |
| `HCedric/IMPACTSeg` | `fine-3d`, `fine-2.5d`, `coarse-3d`, `coarse-2.5d` | 126 structures, or 11 body regions, of a CT, an MR or a CBCT |
| `VBoussot/ImpactSynth` | `MR`, `CBCT`, `MR_CBCT`, `Finetune` | Synthetic CT from an MR or a CBCT |
| `VBoussot/ImpactReg` | `Elastix`, `ConvexAdam`, `FireANTs` | Registration of a pair, see {doc}`registration` |
| `HCedric/IMPACT-Seg-Lesion` | `IMPACT-Seg-Lesion` | One lesion of a CT, an MR or a PET, from clicks or a box |
| `fideus-labs/fidopt-segmentation` | 35 apps: `SynthSeg`, `MedSAM2`, `nnInteractive`, ... | Published segmentation methods, ported to run in KonfAI |
| `fideus-labs/fidopt-registration` | 21 apps: `NiftyReg`, `UniGradICON`, `RoMa`, ... | Published registration methods, ported to run in KonfAI |
| `fideus-labs/fidopt-synthesis` | 12 apps: `SynthSR`, `nnsyn_MR_AB`, ... | Published synthesis and denoising methods, ported to run in KonfAI |

`konfai-apps list VBoussot/ImpactSynth` names the apps of a repository, and `konfai-apps show` says what one needs.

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

`inspect` asks {doc}`KonfAI Scout <scout>` (`pip install "konfai-scout[scout]"`)
to look at a result the way a reader does in a viewer. For each case it writes a report of what is wrong and where:
`report.md`, `report.json` with each error's box in millimetres, and the views it looked at. The app needs nothing
extra: its `task` (a segmentation, a registration or a synthesis) and the names of its labels are enough.

```bash
konfai-apps inspect VBoussot/ImpactSynth:MR -i ./mr.mha -i ./prediction.mha --gt ./reference_ct.mha --gpu 0
```

`-i` takes what the app read, in its order, then what it wrote. `--gt` takes the reference, when there is one:
errors are then measured against it. `--provider` chooses who reads:

| `--provider` | Reads with | Needs |
| --- | --- | --- |
| `scout` (the default) | KonfAI Scout's own model, on this machine: no image leaves it | a GPU of 24 GB (`--gpu`), `vllm` on the `PATH` |
| `codex`, `claude-code` | ChatGPT or Claude, under your login | the Codex CLI or Claude Code, `--allow-cloud-images` |
| `anthropic`, `openai` | the API (`--model`), or a server of yours (`--base-url`) | a key and `--allow-cloud-images`, or the server |
| `mock` | a heuristic, no model | nothing |

A finding is a place to look at, not a verdict.

`pipeline --inspect PROVIDER` ends with this inspection of what it predicted, written to `Inspections/` in its
output. For a segmentation or a synthesis, `--gt` is its reference. A registration is inspected there without a
reference and without a mask.

## Read an image from object storage

An OME-Zarr store in object storage is read where it is, chunk by chunk. Install the `s3` extra with
`pip install "konfai[s3]"` and set the usual credentials: `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`,
`FSSPEC_S3_ENDPOINT_URL` for another S3 endpoint, `FSSPEC_S3_ANON=true` for a public bucket.

```bash
konfai-apps infer HCedric/IMPACTSeg:coarse-3d -i s3://bucket/study/scan.ome.zarr -o ./Output --gpu 0
```

Only a store is read in place. A `.mha` or `.nii.gz` in a bucket is a whole file: copy it first. The
output is always written locally.

## Run on a server or from Slicer

A remote run uploads the inputs, streams logs and downloads the result. Install
`"konfai-apps[server]"` on the server and follow the {doc}`server reference <../reference/app-server-api>`
for its app allowlist, authentication and deployment.

In 3D Slicer 5.10 or later, open the Extensions Manager and install **PyTorch** and
**KonfAI** ([SlicerKonfAI](https://github.com/vboussot/SlicerKonfAI)), or **ImpactReg**
([SlicerImpactReg](https://github.com/vboussot/SlicerImpactReg)) for a registration. They run
apps locally or on a server and load the outputs into the scene.

## The ecosystem around an app

| Tool | Use it to |
| --- | --- |
| KonfAI | Train, predict, evaluate or prepare data from a configuration |
| KonfAI Apps | Run and distribute a packaged workflow |
| KonfAI MCP | Operate those workflows through MCP tools |
| KonfAI Studio | Use those tools through a chat interface |
| KonfAI Scout | Inspect a result and report where it is wrong |

To adapt weights or distribute your own model, continue with {doc}`packaging-apps`.
