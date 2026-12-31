# Changelog

Each version's section is the body of its GitHub Release. How a section is written:
[Cutting a release](docs/source/development.md#cutting-a-release).

## Unreleased

### ✨ Features

- `app.json`'s `default_tta`: the test-time copies the authors run by default, which `konfai-apps infer` and a session
  make when `--tta` is not given. `tta` stays the most an app allows, and `--tta 0` asks for none.
- `Resample(grid: ceil_nifti)`: lab2im's `resample_volume` to the voxel on a tilted case too.
- `Resample(grid: faces, case_axis_first: true)`: on the way back, the case's spacing decides which axis is resampled
  apart before the one asked for does.
- IMPACT-Reg's FireANTs engine takes `winsorize_mi`: `false` leaves the images of a stage scored by mutual information to
  FireANTs' own scaling.

### 🐛 Bug Fixes

- Under `placement: spread`, a copy `Flip` mirrors is cut on the case's own windows, mirrored: the network reads each
  window mirrored. Where the padding is odd, or a start rounds to one side, the copy's windows sat a pixel aside.
- A preset may set a key the app names among its `parameters`.
- `Normalize` and `Standardize` refuse a case that holds NaN: its statistics are NaN, and the map came out empty without a
  word.

## v1.9.2 (2026-12-28)

### 💥 Breaking changes

#### The portable program is gone

`konfai.portable`, `konfai.portable_schema` and `konfai.portable_evaluation` no longer exist: KonfAI Edge reads the
workflow YAML and the app's files itself, so the compiled program has no reader left. `konfai-apps bundle --onnx` writes
`model.onnx` and `manifest.json` only, never `program.json`. konfai-apps' `export_portable_into_bundle` is now
`export_graph_into_bundle`, and no longer takes `extension`, `prediction_config` nor `root`: write the new name, the old
one is gone.

What stays is the graph export of `konfai.export`: `export_prediction()` exports the model of a `Prediction.yml` on the
window and the inputs the config states. The arguments that carried program steps go with the compiler: `preprocessing`
and `fold_pre` of `export_layers`, `fold_post`, `write_manifest`, `model_filename`, `input_group`, `output_group`,
`patch_overlap`, `patch_stride`, `placement`, `extend_slice` and `pad_value` of `export_to_onnx`, and the functions
`export_folds`, `export_case_statistic` and `floats_cast_to_integers`. The manifest no longer repeats what the configs
state. A stage of your own that declared `alters_values` can drop it: only the compiler read it.

#### Two model YAMLs lose a parameter that did not do what it said

`PlainConvUNet.yml` no longer takes `n_conv_per_stage` nor `n_conv_per_stage_decoder`, which it did not read: use
`segmentation.plainconvunet.PlainConvUNet` for another number of convolutions. `UNETR.yml` no longer takes `cat8`: its
widths `f1`, `f2`, `f4` and `f8` are set one by one, where another value than the default stopped the model.

#### Studio: no Deploy pane

Studio no longer serves `/api/apps/web` nor `/api/apps/web/file`, and its apps window has no Deploy button: the pane ran
the programs `konfai.portable` compiled.

#### Export the ONNX bundles again

`konfai-apps bundle --onnx` writes a `manifest.json` of version 8, the one KonfAI Edge reads. A bundle exported by an
earlier version is refused there: export it again with this one.

#### impact-reg: the ConvexAdam presets need torch 2.14

They run on itk-impact 0.2.3, whose wheels are built against torch 2.14 (0.2.2: 2.12). Install that torch alongside:
`pip install -U impact-reg-konfai "torch==2.14.*"`. The elastix and FireANTs presets take any torch, as before.

#### `LocalAppRepository.download_evaluation` and `download_uncertainty` are gone

`install_evaluation` and `install_uncertainty` put the same files in the workspace.

#### `KonfAIApp.fine_tune` and `ImpactFeatureModel.volume` lose two arguments each

`fine_tune` no longer takes `keep_training_artifacts` nor `artifacts_root`: the training's `Checkpoints/` and
`Statistics/` are not kept. `volume` no longer takes `patch` nor `overlap`: it reads the image in one pass, and takes
`statistics` and `norms` by name. Update impact-reg-konfai together with konfai: the one of 1.9.1 passes the two
arguments that are gone.

#### IMPACT's models are read at a fixed revision

The losses (`IMPACTReg`, `IMPACTSynth`, `SAM_Perceptual`) read their models at the revision KonfAI pins, as registration
already did, no longer at the latest of `VBoussot/impact-torchscript-models`. Of its 35 models, 32 are the same file, and
three differ:

- `Dino/DinoV2_Small.pt` gives four layers of patch tokens, where the latest gives one class-token layer: a loss on it
changes value.
- `Anatomix/Anatomix.pt` gives the same values but takes only sides that are multiples of 16.
- `Dino/DinoV2_Small_PatchTokens.pt` is absent: write `Dino/DinoV2_Small.pt`, which gives the same layers bit for bit.

To read the latest file instead, give `model_name` the whole reference:
`VBoussot/impact-torchscript-models@main:Dino/DinoV2_Small_PatchTokens.pt`.

#### A `konfai-apps-server` before 1.9.2 is refused

The client no longer guesses what an earlier server does not send of an app (its `task`, `finetunable`,
`inputs_uncertainties`): the server is refused by a message that names them. Upgrade konfai-apps on the server with the
client.

#### A job of `konfai-apps-server` sets its app's parameters only

On a server, a `--set` names a parameter of the model or a name the app declares in `parameters`. A path from the config
root is refused (422), but for the seed, the patch mode and the format of an output. Its value names nothing the app
does not ship: a classpath passes only when the app's config writes it as it is, a model file (`<repository>:<file>`)
comes from a repository the config names or from a `repo_id` of the `model_files` of `app.json`, and no other value
holds a `/` or a `\`. A fine-tune refuses a value that holds a mapping, and a prediction refuses `outputs_criterions`.
Declare the setting in the app's `parameters`, or run on your own machine, where `--set` takes what it took.

#### A `KonfAIInference` stage names the app it runs

`repo_id`, `model_name` and `checkpoints_name` are required, and a stage that leaves one out is refused by name: it ran
MRSegmentator's `fold_0`. To keep that model, write `repo_id: VBoussot/MRSegmentator-KonfAI`,
`model_name: MRSegmentator` and `checkpoints_name: [fold_0]`. `DEFAULT_INFERENCE_REPO_ID` and
`DEFAULT_INFERENCE_MODEL_NAME` are gone from konfai-apps.

#### An app's patch size is read from its `Prediction.yml`

The `patch_size` of `app.json` is no longer read: write it under `Predictor.Dataset.Patch.patch_size`. No published app
held the key.

#### A prediction of an earlier version does not resume

A prediction resumes only when its folder recorded every key this version writes of its recipe. One that 1.9.1 left
unfinished is refused by a message that names the key: run it again with `--overwrite`.

#### `features.mind.MIND` has no weights: its earlier checkpoints are refused

The descriptor reads an image's neighborhoods by position, no longer by convolutions, which a GPU rounded (see Bug
Fixes). A training checkpoint that holds it is refused on `Descriptor.conv1.weight` and `Descriptor.conv2.weight`. They
were constants: remove them from the file, with the state of the optimizers, which counted them.

```python
import torch

checkpoint = torch.load("checkpoint.pt", weights_only=False)
for states in (checkpoint["Model"], checkpoint.get("Model_EMA", {})):
    for state in states.values():
        for key in ("Descriptor.conv1.weight", "Descriptor.conv2.weight"):
            state.pop(key, None)
for key in [key for key in checkpoint if key.endswith("_optimizer_state_dict")]:
    del checkpoint[key]
torch.save(checkpoint, "checkpoint.pt")
```

`konfai RESUME --model checkpoint.pt` then continues from its weights and its epoch, with new optimizers at the
config's learning rate (`--lr` gives another).

#### A training of `ResNet` with basic blocks resumes without its optimizer's state

`ResNet` and `ResNet.yml` run the shortcut of a basic block (ResNet-18 and 34) where torchvision does. The weights of an
earlier checkpoint load as before, for a prediction as for a training. The state of its optimizer follows the order of
the layers, which changed, so `konfai RESUME` stops at the first step: remove that state from the file, as the last loop
of the script above does, and the training continues with a new optimizer.

#### A command-line option is written with dashes

`konfai`, `konfai-cluster`, `konfai-apps` and `impact-reg-konfai` took some of their options with underscores as well
(`--checkpoints_dir`, `--patch_size`, `--out_of_core`). An option written with an underscore is refused by a message
that names its spelling: write `--checkpoints-dir`, `--patch-size`, `--out-of-core`.

#### `konfai list` names a kind in the singular

`konfai list` took the kinds in the plural, and `konfai.api.list_components` took the plurals, `loss`, `losses`,
`metric` and `metrics` as well. A kind has one spelling everywhere: `transform`, `augmentation`, `criterion`,
`reduction`, `scheduler`, `model` or `block`. Write `konfai list criterion` for `konfai list criteria`; another name is
refused by a message that lists the kinds.

#### An app that asks for another KonfAI is refused

A line of an app's `requirements.txt` that names `konfai` or `konfai-apps` is compared with the installed version, and
an app whose line is not met is refused by a message that names the line and that version: the line was skipped, and the
app failed further on. Upgrade KonfAI, or correct the line. An installation of 1.9.1 still skips it.

#### An OME-Zarr store that holds several time points is refused

A store whose `t` axis is longer than 1 was read at its first time point without a word. A dataset now refuses it: write
each time point as a store of its own. `read_ome_zarr_data_slice` and `plan_ome_zarr_reads` no longer read the first one
by default: pass `timepoint`.

#### impact-reg: `Elastix#impact_jacobian` is no longer a preset

IMPACT-Reg publishes eleven presets. For a CT/CBCT pair, run `FireANTs#syn`, `FireANTs#impact` or
`ConvexAdam#impact_cbct`. The Jacobian mode of the three engines stays.

#### konfai-mcp: `describe_config_schema` answers with KonfAI's schema

It returns one block of the JSON Schema `check_config` validates against, under `schema`: the keys to write in
`properties`, each with its type and default, and those a config cannot leave out in `required`. `fields`, `root_key`
and `classpath` are gone from its response: read `schema`. `path` follows the YAML keys, a name the config chooses (a
group, a network) included.

#### konfai-mcp: a workflow and a kind have one spelling

`describe_config_schema` takes `train`, `prediction`, `evaluation` or `transform`; `list_components` takes `transform`,
`augmentation`, `criterion` (a loss or a metric), `reduction`, `scheduler`, `model` or `block`;
`describe_extension_points` takes `loss`, `metric`, `model`, `augmentation`, `transform`, `scheduler` or `pretrained`.
Another spelling (`trainer`, `eval`, `losses`, `metrics`) is refused by a message that lists them.

#### konfai-mcp: no `docs://` resources

The eight `docs://` guides are gone, with the entries that named them in `guidance_resources`, `next_resources`,
`suggested_next_checks`, `related_docs` and `server://info`. Read the skills the server serves (`skill://...`) or Read
the Docs; `guide://tool-index` stays.

#### konfai-mcp: `control_training` has no `kind`

Without `job_id`, a request goes to the latest training job: drop `kind` from the call.

#### konfai-mcp: no `single_process`

`run_train`, `run_resume`, `run_batch`, `run_prediction`, `run_evaluation` and `run_transform` no longer take it. With
several ranks it processed the cases of the first one only and the job ended `done`; with one rank it changed nothing.
Drop it from the call: a run on one device or with `cpu=1` already stays in one process.

#### konfai-mcp: the FidOpt tools follow FidOpt's commands

`fidopt_catalog` relays `fidopt catalog` and needs FidOpt 0.1.1 or later: an earlier one is refused by a message that
says so. A method is a KonfAI app, `<repository>:<App>[#<preset>]`: its line no longer holds `app` nor `variants`, and
`KONFAI_MCP_FIDOPT_PYTHON` is no longer read. `fidopt_run` has no `tune` operation (give a `run` the flags
`--dev --set NAME=VALUE` in `extra`), and a `check` on a dataset takes exactly one case.

#### konfai-mcp: `KONFAI_MCP_VALIDATE_ROOT` is gone

Only `validate_workflow_api` called from Python read it: pass the scratch folder as `validate_root`.

#### Studio: the `sessions.json` of an earlier version is refused

Studio keeps one object per experiment in `sessions.json`. A file in another form is refused at start by a message that
names it: delete it or move it away. Studio then lists the experiments it finds on disk under their ids. Their titles,
dataset paths, devices, chosen backend and model, and the conversation Claude Code resumes are not read back; the chat
shown in the window is kept.

#### Studio: `KONFAI_STUDIO_LLM` takes three names

`claude-code`, `anthropic` or `openai`. Write `claude-code` for `claude`, `subscription` or `agent-sdk`, and `openai`
for `local`, `vllm` or `ollama`: another name is refused by a message that lists the three.

#### Scout: a setting it does not know is refused

A `--config` JSON that holds a setting Scout does not know is refused by name, with the settings a config holds: it was
ignored, and the inspection ran on the default. Correct the name or remove the setting.

#### A key one level above its block is refused

A key that nothing reads, written one level above a block that reads it, stops TRAIN, PREDICTION and EVALUATION, with
the path to move it to. It was a warning, and the run went on without its value. A misspelt key was already refused so.

#### Each network of a GAN reads its own block

The generator and the discriminator of `Gan`, `DiffusionGan`, `DiffusionGanV2` and `DiffusionCycleGan` read their
arguments (`dim`, `channels`, `nb_batch_per_step`, the `name` of the `optimizer`) under their own name, where the
settings of their optimizer are. Both read them beside the two names, and what their own blocks held was ignored. A
config that still holds one there is refused, one that an earlier KonfAI completed too. Move them:

```yaml
Model:
  classpath: generation.gan.Gan
  Gan:
    Generator: {dim: 2}
    Discriminator: {dim: 2}
```

#### A stage that takes a statistic says which

`PatchLocality` no longer has `takes_present`. A stage of your own that takes the statistic an earlier one records
names it in `takes` (`takes=frozenset({"Min", "Max"})`) and leaves in `stat_keys` what it measures itself. `Normalize`
and `Standardize` were the only stages of KonfAI that set it.

#### A `Subset` of your own selects on the case names alone

`Subset.__call__` takes `names` and no longer `infos`, each case's shape and header, which no `subset` of a config read:
an override drops the argument.

#### A group is read under its own name

A name of `groups_src` that holds a `*` is refused by a message that gives it: declare one entry for each group to read.

#### The storage backends are named on `Dataset`

`konfai.utils.dataset` no longer exports `SitkFile`, `H5File`, `OmeZarrFile`, `DicomFile` and `ItkTransformFile`: write
`Dataset.SitkFile`, as the backends were already addressed. `File` and `backend_for` are in
`konfai.utils.dataset.backend`, `region_geometry` and `displacement_field_to_data` in `konfai.utils.dataset.attribute`,
and `entry_links` in `konfai.utils.dataset.staging`.

#### Helpers of the Python API that nothing called are gone

| Gone | Instead |
|---|---|
| `LocalAppRepository.save_default_parameters` | `save_preset`: the tuned values under a name, the app's defaults kept |
| `konfai_apps.app.AbstractKonfAIApp` | `KonfAIApp` and `KonfAIAppClient`, which no longer share a base |
| `konfai_apps.app.run_remote_job` | `KonfAIAppClient.run_remote_job` |
| `konfai_apps.cli.add_common_konfai_apps` | the `konfai-apps` command |
| `konfai.utils.dicom.sort_series` and `read_volume` | `read_dicom_series`, or `read_dicom_series_slice` for a region |
| `get_ome_zarr_info(...)["geometry"]` | its `axes`, `scale` and `translation`, in the store's order |
| `index` of `Dataset.get_names` | the list it returns, sorted, indexed by the caller |
| `classification.resnet.AbstractResBlock` | `ResBlock` or `ResBottleneckBlock` |

### 🔀 Behavior changes

- `konfai[monai]` installs MONAI below 1.6: six of its losses give other values from 1.6 on, and a training keeps the
ones it had.
- a position or a slice of `subset` counts on the cases every group holds, as one of `validation` does. It counted on
each group's own cases, in each of its folders: where a group lacked a case, `0:5` kept fewer than five cases, or none.
- `Normalize` and `Standardize` measure the volume they are handed. They took the `Min` and `Max`, or the `Mean` and
`Std`, that another run left in the header of the file, or that an earlier stage of the chain had already applied: a
second `Normalize` landed outside its range, and `Standardize(mean, std)` left its own numbers for the header's. They
still take what a stage before them in the chain leaves for them: the bounds a `Clip` saves, or what the same stage
measured with `lazy`. In an output's `before_reduction_transforms` and `final_transforms`, they measure the output, not
the input's range or its header's. A volume clipped by one run and normalized by another is now mapped from its own
extrema: put the `Clip` in the chain that normalizes to keep its bounds.
- a `Resample` that changes the spacing or the size of a sagittal, coronal or oblique volume no longer gives
`sitk.Resample`'s values to the bit. It reads as an axial volume always did: a blend agrees with ITK's to float
rounding, a nearest pick exactly half-way between two pixels can take the other one, and a float32 infinity stays an
infinity where ITK writes the largest float32. A resample onto a grid of another direction keeps ITK's values.
- a linear or cubic `Resample` whose target pixel lies exactly on a source pixel takes that pixel: a NaN or an infinity
beside it no longer enters the value.
- **impact-reg**: `--out-of-core sampled` turns a pair along LPS only where a run on the whole pair does: with IMPACT's
models for elastix and FireANTs, with a model other than MIND for ConvexAdam. On grey values, elastix and FireANTs now
take a pair with a flipped or permuted header as it came, so their sampled result on such a pair changes and follows the
run on the whole pair.
- **impact-reg**: ConvexAdam on MIND alone no longer turns a pair along LPS: it registers the images on their own axes,
as its authors' code does. The field of a pair with a flipped or permuted header changes.
- **impact-reg**: the presets are read as konfai-apps reads any app, at the tag of its own release (`main` on a development
build). They were read at a revision written in the package: `impact_reg_konfai.PRESETS_REVISION` is gone, and
`register.json` records the commit each preset was read at (`revisions`).
- `Flatten` keeps the channel axis, as its plan says: `[1, 4, 5, 6]` gives `[1, 120]`, where it gave `[120]`.
- `InferenceStack` writes its stack under the group its `name` gives: it wrote `InferenceStack` whatever the name. A
config that gives no `name`, or that one, keeps its outputs.
- `InferenceStack(mode='median')` on an even number of members averages the two middle ones, as the `Median` reduction
does: it took the lower.
- `HD95`, `ASSD` and `SurfaceDice` report NaN for an asked label the reference lacks and leave it out of the mean, as
`Dice` does: the label's key was missing from the result.
- a model of several networks (a GAN) stops once every learning rate has decayed to zero, where it ran to its last
epoch; a model whose root is at zero while a nested network keeps a rate of its own trains on, where it stopped.
- a negative integer `overlap` of a `Patch` is refused: it was replaced by the default fraction without a word.
- a training's score sums the losses under way only, those started (`start`) and not ended (`stop`). A loss alone that
started late gave a score of 0 until then, which no later checkpoint could beat, and one that had ended kept its last
values in the sum. When a loss starts or ends, the best checkpoint so far is kept, and the search for the best, early
stopping and a plateau schedule start again: they took the jump of the sum for a training that no longer improved. A
checkpoint saved before a loss has filled its first window carries no score.
- `Interventions`, the changes made to a running training, names the config path of each one
(`Trainer.Model.UNet.optimizer.lr`) where it named `lr` and `it_validation`. A checkpoint now keeps the list too. One of
1.9.1 does not: resume it with the config of its run folder, not the first one, to keep the list. A validation interval
of 0 asked of a running training is refused, where it was read as 1.
- a name of `EarlyStopping.monitor` that no loss and no metric of the training has is refused before the training, where
it stopped the run at its first validation.
- `KONFAI_DEBUG` no longer records the last layer reached in `KONFAI_DEBUG_LAST_LAYER`.
- `PlacedMask` without SimpleITK raises `TransformError`, as the transforms do, where it raised `AugmentationError`: the
message names the same extra to install.
- **apps**: a job sent to `konfai-apps-server` without `gpu` waits for any one free GPU, as the API reference says: it
waited for every GPU of the server and kept them all. Name the ids in `gpu` to run on several.
- **impact-reg**: with `--out-of-core auto`, a pair KonfAI resampled to fit the device gives a warning on stderr that
says to how many pixels, with `--quiet` too. The result does not change.
- **mcp**: the config review no longer warns (`specialized_components_require_review`) about a loss or a metric outside
a list of eleven names.
- **mcp**: the server no longer appends every tool call to `tool_calls.jsonl` in the workspaces root.
- **mcp**: `template://{name}/summary` no longer returns `model_summaries`, whose fields are in `config_summaries`, nor
`authoring_questions`, which `guide://config-design` gives.
- **mcp**: `inspect_dataset` names an OME-Zarr store `omezarr`, the token `dataset_filenames` documents, where it said
`zarr`.
- **apps**: `konfai-apps-server --download` installs the requirements of the apps too, before it starts serving.
- a `VoxelMorph` training starts from a displacement near zero, as its constructor stated. The initialization of the
model redrew the head of the field at `init_gain` (0.02), so a run with the same seed ends on other weights.
- `ResNet`, `ConvNeXt` and the generators of `Gan`, `DiffusionGan` and `cStyleGan` read their input whole unless the
config gives them a `ModelPatch`, as every other model does. Their default cut it into blocks of 128×128×128, and stopped
on a 2-D image. A config that an earlier version completed holds that patch, and keeps it.
- the catalog's `VNet.yml` drops whole channels in training, as MONAI's `VNet` does, where it dropped isolated pixels. A
prediction does not change.

### ✨ Features

New stages and arguments for a chain:

- `Gaussian`: scipy's `gaussian_filter` (sigma in pixels or in mm, its four borders, `truncate`), or ITK's recursive
filter with `recursive`.
- `FillHoles`: the holes of a mask, or of each label with `per_label`, of any size or up to `max_size` pixels.
- `KeepLargestComponent(min_size)`: every component of at least that many pixels instead of the largest alone.
- `Normalize(percentiles: [1, 99])`: two percentiles of the volume mapped onto `min_value` and `max_value`.
- `Otsu(bins, midpoint)`: `bins: 256` with `midpoint: true` is scikit-image's `threshold_otsu`.
- `Mean`: the mean over an axis, beside `Sum`.
- `Crop(empty: keep)`: a case with no foreground is kept whole, where it is refused by default or written as `fill`.
- `Crop` takes `nonzero` beside `source`: what the source's box holds of the volume is cropped again, to its pixels other
than 0. `nonzero` was ignored there.
- A chain takes several `Crop`, each with its own box, where the second was refused: nnU-Net's crop of the zeros after a
resampling, behind a crop to another app's mask.
- `Resample(grid: ceil)` and `Resample(grid: floor)`: `ceil(n s / s')` or `floor(n s / s')` pixels of exactly the spacing
asked for, the lower outer faces aligned. `ceil` is lab2im's `resample_volume`, `floor` torch's
`interpolate(scale_factor=...)`. With them: `scale` (the density as a multiple of the case's), `tolerance` (a case
already that close to the spacing asked for keeps its grid), `antialias_sigma` and `antialias_border`.
- `patch_combine: MostConfident`: a label map that takes each pixel from the patch surest of its class. The models of an
ensemble (`combine: Concat`) fold side by side when they have as many classes each, and are refused otherwise.
- `InferenceStack(mode: Labels)`: one label map per checkpoint, voted.

A model YAML declares several networks under `networks`, and a module holds one by its name (`network: Generator`): a
GAN trains without a Python class. Each network reads its optimizer, schedulers, criteria and patch in the block of its
name.

The losses of a running training can be changed, beside its learning rate and its validation interval: add a loss, remove
one, change its weight or any of its arguments, and the training goes on from the same weights at its next iteration
(within 20 on several GPUs). A request that cannot be met changes nothing, and the log says why. The run's copy of its
config follows each change and lists it, and `RESUME` brings the run to the changes its checkpoint was trained under. In
KonfAI Studio, the training's page weighs, adds and removes them. With konfai-mcp, `control_training` takes
`set_parameters`, a config path and its new value each, and lists in `settings` what a request may set. A script writes
`control.json` in the run's folder.

Models: `PlainConvUNet(deep_supervision: false)` builds the finest head alone, which is what a published inference
checkpoint holds, and `ResidualEncoderUNet(norm_mode=...)` takes weights trained with batch normalization. The defaults do
not change.

konfai-apps exports `case_volumes`, `entry_of` and `is_stack`: the volumes each case of a run wrote, in whatever format,
so an app that writes OME-Zarr works inside a chain (`KonfAIInference`). konfai-apps now installs konfai's OME-Zarr
extra.

- **export**: a model naming sub-networks under `Model.graphs` exports each as a graph of its own. The graph takes any
batch and any image size where it gives what torch gives on other sizes, and keeps the size of the case it was exported
on otherwise, with a warning when the model reads each image whole. Each graph is run again on the calls the model's
forward made, and refused when it differs from torch, as is a sub-network the forward leaves something on between two
calls. An app of several checkpoints is refused when a sub-network reads
a weight of another part of the model: its graph would keep the first checkpoint's. The manifest names every output of
`outputs_dataset`
- **export**: a sub-network that reads the size of its image as a tensor (`torch.tensor([width - 1])`) keeps that size
free
- **export**: a sub-network that returns points, as many as it finds, may order equal scores otherwise than torch does,
and find one point in a thousand more or fewer
- **export**: a model with a deformable convolution exports a graph ONNX Runtime loads: it states opset 19, the first that
holds the operator
- **export**: the graph of a `Prediction.yml` takes any number of patches at once. A model whose answer for a patch
depends on the others of its batch is refused, with the first layer that mixes them; under `batch_size: 1`, or where its
answers hide whether it does (a mask that is empty on every window of the check), its graph takes one patch at a time
- **export**: a `Prediction.yml` with `Patch: None` exports a graph that takes each image whole, at the sizes its
network takes
- **export**: `manifest.json` says when the model keeps its outputs in float32 (`full_precision_outputs`), as a run does
- **export**: `manifest.json` says whether the model holds weights (`parameters`), so KonfAI Edge runs a model without
any (a threshold, a filter) with no checkpoint
- **export**: `manifest.json` keeps the arguments the model was exported with (`arguments`), which its graph holds: KonfAI
Edge refuses a run that changes one, where it answered with the exported one without a word
- **apps**: checkpoints of other shapes than the first (TotalSegmentator's parts, which differ in classes) each get their
graph, `model_<n>.onnx`, one per shape
- **export**: `manifest.json` states what a run pads an image read whole to (`forward.multiples`) for a model naming its
sub-networks (`Model.graphs`): KonfAI Edge ran the forward on the image as it came
- **export**: `manifest.json` states the parameters of the config's own classes, with their types, defaults and
descriptions: KonfAI Edge, which imports no Python class, reads them there
- **export**: an app whose `patch_combine` is a class of its own has its `enter` exported as a graph that `manifest.json`
names
- **apps**: `check_extension` refuses a bundle whose extension states of a class that it reads otherwise around
the pixel (the pixel alone, a halo or the whole volume), other groups read beside the volume or another dtype written
than the Python class has, and names the class
- **impact-reg**: `register`, `show` and `--set` take an app of any repository by the name konfai-apps gives it,
`<repository>[@<revision>]:<App>[#<preset>]`, on a server (`--host`) too; a bare name stays a preset of IMPACT-Reg's own
- **impact-reg**: the FireANTs presets take `deformable_method=bspline`, elastix's cubic B-spline deformation in place of
the dense warp, its control points every `bspline_spacing` pixels, with `bspline_bending`, elastix's bending energy
penalty. A volume registered whole gets an ITK `BSplineTransform` with its affine; `--out-of-core tiled` and `sampled`
take it too, and write a field
- **impact-reg**: `--fill` of `register` and `apply` is what the moved image holds where the transform leaves the moving
image, `-1000` for a CT (0 by default, as before; a label map of `apply --labels` holds 0)
- **mcp**: `diff_run_configs` names a side by a run (`run_a`, `run_b`) as well as by a job: a run no job of the server
launched is compared too
- **mcp**: `read_scout_report` also returns `created_at`, `duration_s`, `second_reading` and, for each view, `sent` and
`size_px`
- **models**: the catalog's `SegResNet.yml` takes `dropout`, MONAI's `dropout_prob`: the probability of dropping a whole
channel after the first convolution, in training (0 by default)
- **cli**: `konfai-cluster --cpus-per-task` asks SLURM for that many processors a GPU, 1 by default as before, for the
loader's workers and the transforms. The loader of the Segmentation example, its cases read from disk, hands out 185
batches a second on 8 processors and 42 on 1, without the model. The `cluster` of a konfai-mcp job takes
`cpus_per_task` too
- **data**: `patch_size: []` is the whole case whatever its axes: one config takes 2-D and 3-D images, cut or coarsened
when a case holds more than `max_voxels`
- **data**: `min_size` of a `Patch` block is the least size of a free (`0`) axis. With `patch_size: [1, 0, 0]` and
`min_size: [1, 288, 288]`, a 2.5-D model reads each slice whole, and pads a slice smaller than its training window as a
patch of that window did
- **export**: `patch_size: [1, 0, 0]` exports the 2-D network with both sides free

### 🐛 Bug Fixes

- **runtime**: a training on several processes no longer risks an abort at its very end (`terminate called without an
  active exception`), once its work was done: a module torch imports during the run kept the process group alive.
- **impact**: an image thinner than the smallest input of an IMPACT feature model is padded up to it, and the padding is
left out of the features and of their normalization. Anatomix stopped on a cardiac MR of 10 slices, and the ImpactSeg and
TotalSegmentator models ran on less than their registry asks for
- **impact-reg**: a FireANTs preset in `mode: Jacobian` names the sizes its model takes when a level does not have them
(Anatomix: 32 pixels at least, in multiples of 16), in place of an operator's error
- **impact-reg**: a FireANTs preset on Anatomix in `mode: Jacobian` can take a level in pieces: it stopped when it counted the
cells of a piece
- **data**: `max_voxels` beside `patch_size: None` is refused: it was ignored
- **train**: an accumulated loss (`accumulation: true`) trains when another one of its group has not started (`start`) or
has ended (`stop`): their backward waited for a value of each, and none of them trained outside that loss's iterations
- **network**: an image of fewer axes than the network convolves, a 2-D image given to a 3-D network, is refused by name
before the training or the prediction. With `Patch: None` or `patch_size: [0, 0]`, torch read the batch as one volume:
the run wrote a wrong result, or ended on an error of torch
- **resample**: a label map brought back from `grid: zoom` takes the pixel scipy's `zoom` takes where a position falls
exactly between two, as at the center of an axis going from an even to an odd size: on about one CT in five, one plane of
a TotalSegmentator app's labels was a pixel off the authors' tool
- **resample**: a volume already at the spacing asked for keeps its size where its header holds the spacing in float32:
198 pixels of 1.49999988 mm gave 197 of 1.5 mm
- **resample**: a volume holding NaN or infinities reads the same region by region as whole when the resample leaves an
axis alone
- **resample**: a result brought back from `shape`, `scale` or `grid: zoom` is right for a case whose header lacks a
spacing, an origin or a direction: most of it came back as zeros
- **train**: a learning rate given while a training runs, or with `--lr` on a resume, starts the decay of a
`PolyLRScheduler` that has a `current_step`: the next step went on from `current_step`, so the rate fell at once
- **data**: a `Mask` of one channel masks every channel of a volume, where it stopped with an `IndexError`
- **model**: a residual block with a stride and as many channels out as in (`UNet` with `block_type: Res`) strides its
skip too, where the sum stopped on two sizes
- **model**: `ConvNeXt` refuses `widths` and `depths` of different lengths: with fewer widths, the last stages were left out
- **model**: `VoxelMorph` takes two images of one channel by default, and `CycleGanGeneratorV1` an image of one: the
default of each expected more channels than it is given, and stopped at the first convolution
- **config**: a parameter annotated `Annotated[int, Range(1, 8)] | None` takes the value of the file, which was ignored
- **transform**: a case written region by region stays in the memory budget: its regions took all of it, beside the
chunks kept in memory
- **api**: `dataset_options` takes a `Path` or a NumPy number
- **train**: a score that is NaN, as a Dice over background alone, is no score: as the first one, it stayed the best, so
`save_checkpoint_mode: BEST` deleted every later checkpoint and early stopping ended the run
- **predictor**: a prediction keeps the weights it began with. Run with `resume_latest.pt` beside its training, it read
each new epoch's weights between two patches, and it stopped on a checkpoint the training had deleted. An ensemble that has
to read a member again stops if its file changed
- **apps**: two apps run in one process each import their own modules: a file beside the first one's `model.py` was used
for the second one's file of the same name, once a preset or `--set` had read the first model
- **metric**: the `PSNR` of a case equal to its target is infinite by patches too, where the evaluation stopped
- **augmentations**: a second group of a case, on a grid of its own, is drawn at its own size: its copies were cut or
padded to the first group's. An augmentation of yours that changes the shape has to give it in `_stream_shape` too
- **augmentations**: with `inline_augmentations: true` and patches, a `Permute` or a quarter turn on a volume that is not a
cube no longer stops the second epoch with an `IndexError`
- **augmentations**: a class of another framework (MONAI, torchvision) draws the same whatever the threads that fill the
cache: two threads shared one random state, so an image and its label could differ
- **memory**: after a region the card could not hold, the next ones stay at half its height, as the message says: the height
doubled again, and the card ran out again
- **model**: a parameter that a model's YAML does not have is refused, with those it has: `chanels` for `channels` was
ignored, and the default network trained
- **dataset**: a group is read from its own file only: `CT.mask.nii.gz` could be read as `CT`, where `CT` was missing or
stored under another format than the one declared
- **apps**: an app's configs are read from its complete listing, not from what the cache holds (#405)
- **apps**: `--max-voxels` or `--patch-size` on an app whose `Patch` is not a mapping (`Patch: None`) is refused with what
to write, where it ended on Python's `'str' object does not support item assignment`
- **reduction**: `Vote` takes label maps in uint16, uint32 and uint64 with torch 2.12, which orders none of them, and
holds the memory it declares: five planes instead of eight on three maps in uint8
- **apps**: a parameter whose default is written `default|X` is listed with the value a run takes, `X`
- **export**: a graph takes every checkpoint of the app: a bias of zeros, or two equal weights, were dropped from it, and
KonfAI Edge then refused the checkpoint that holds them. A buffer no checkpoint holds (`persistent=False`) is a constant
of the graph, no longer a weight the checkpoint misses
- **export**: an export sends nothing to Microsoft: ONNX Runtime 1.32 sends usage data (the processor, the program's
path, a hash of the graph) unless `ORT_DISABLE_TELEMETRY` is set, and KonfAI now sets it. Your own value stays
- **export**: a model whose forward leaves torch (NumPy, SciPy) is refused with the line of the model that does
- **export**: a graph holds one branch of the forward, so no size a branch of the forward hangs on is left free: the graph
keeps the size it was exported at, with a warning that says where it holds. An export that reads each image whole is
refused there, with the setting that lets it pass (the multiples `downsampling_factor()` returns, or a fixed
`patch_size`). The export prints the other conditions the graph takes of the sizes left free, but for those it answers as
torch without, and `manifest.json` lists them: under `conditions`, by sub-network under `forward.conditions` for a model
naming them (`Model.graphs`), and under `patch_combine` for the graph an app's own `Fold` enters a patch by
- **export**: a graph is compared with torch before it is written, at a fixed patch size too, on other batches and sizes,
and refused where it answers otherwise. A label map is compared by the share of pixels that differ, so a near tie between
two classes no longer refuses an export
- **export**: a size divided by `//` is rounded down in the graph as in Python: the crop of an odd size, or of an image
larger than the canvas it is centered on, was one pixel off
- **export**: an output of the image's size takes the names the graph gives the image's axes, where torch gave it others
(a volume padded, then cropped back): KonfAI Edge copied the whole output, 4.5 GB for SynthSeg's 102 channels
- **export**: a sub-network that writes over its input is exported as it was called, and one that draws at random is
refused by name
- **apps**: `bundle --onnx` removes the graphs an earlier export wrote and this one does not. It removes no file that
its manifest does not name: export a bundle of 1.9.1 into an empty folder, or delete its `program.json` and the graphs
that file names
- **apps**: `bundle` without `--onnx` removes the graph of the weights it replaces: the bundle held the new weights beside
a graph of the old ones
- **export**: a model with modules that run in training alone (`training: true`), such as a GAN, is exported as it
predicts: the export ran them, and stopped on the image they read
- **mcp**: `initialize_session(overwrite=True)` forgets the jobs of the session it empties: their failures still counted
- **mcp**: `package_app_from_session(onnx=True)` exports a model naming sub-networks (`Model.graphs`) on the session's
cases
- **apps**: `bundle` takes a checkpoint from the Hugging Face cache, where its name links to a file without a suffix: it
was refused as unreadable weights
- **predictor**: a prediction whose chain was reordered between two runs no longer resumes: it kept the cases written and
predicted the others with the new order, without a word. The order of the stages, of the augmentations and of the input
groups counts, a stage's parameters have none, and the refusal says what differs
- **apps**: `--output-format h5` on an ensemble writes one `<output folder>.h5` of every case (`Output/Dataset.h5`); it
exited 0 and wrote no volume. An ensemble whose runs wrote nothing it can read is refused, and so is
`--output-format memory`, which leaves nothing on disk
- **apps**: `--output-format nii.gz` (or any other format, or a `--set` of `dataset_filename`) is kept on an OME-Zarr or
DICOM input by an app whose output folder is named `Dataset`, as the inputs' is: the output took the input's form.
Without a format asked for, it still does. In a `Prediction.yml`, `exact_format: true` beside `dataset_filename` keeps
the format
- **impact-reg**: a preset whose `Prediction.yml` holds an `!include` registers with `--out-of-core sampled` or in tiles; it
stopped before the registration.
- **impact-reg**: `Elastix#impact_static` runs to its end; it stopped at the third level of its B-spline
- **impact-reg**: `register --output-format h5`, or a `--set` of `dataset_filename` that names it, is refused before it
runs; it registered, then failed, or with `--fields-only` wrote the field outside its case's folder
- **metric**: `KLDivergence` on an output of a `LatentDistribution` the network has, as `Latent.Concat` of `LinearVAE`,
scores that distribution; it added a second one after it, and trained that one
- **impact-reg**: `--tta` above the copies a preset's app allows runs as the number it allows: with none allowed, the
transform came out as a dense field and the pair was resampled onto the fixed grid, as for a run with copies
- **impact-reg**: `apply` on a 2-D image keeps every channel, and takes a 2-D B-spline: it kept the first channel of an
OME-Zarr store, and refused the B-spline
- **impact-reg**: a 2-D pair registers with `--output-format mha` or `nii.gz`; it failed once registered
- **impact-reg**: after a preset run by `--out-of-core sampled`, the next one finds the card free: up to 4.2 GiB stayed
held, and it was sized without them
- **impact-reg**: `register --host --gpu 1` resamples on this machine's card 1 if it has one, else on its processor: it
stopped on a machine without that card once the server had registered
- **impact-reg**: a run on several cards is sized from the smallest, which holds cases as the others do
- **impact-reg**: elastix's own error is reported when its log cannot be kept (a full disk, a log of another user)
- **impact-reg**: the LibTorch the elastix install downloads is checked against its sha256, as the elastix archive is
- **apps**: an ensemble with `--output-format omezarr -uncertainty` no longer fails when the app writes its stack in
another format, and a session writes each output in its own format beside an OME-Zarr store
- **apps**: a session's `write` names the file of an output in a compressed format (`mha.gz`, `nrrd.gz`) or spelled
`zarr`, not its folder
- **apps**: `check_extension` no longer counts among the groups a class reads those of a volume the class refused
- **apps**: `bundle --extension` checks the extension against a config that holds an `!include`; it left that config out of
the check without a word
- **apps**: `check_extension` calls the interface KonfAI Edge's extensions have today, where it refused those holding a
transform or a forward; a class that computes with what KonfAI Edge alone lends it is opened, not compared
- **apps**: a remote app reports its task (`get_task()`) and its patch size (`get_patch_size()`), as a local one does
- **apps**: an app of the Hub is read at one commit for a whole run, a pipeline or a session: when its repository moved
meanwhile, the config of one commit could run with the files of another. A program that keeps an app open sees an
update another run downloaded at its next run, a minute later at most; `--force-update` alone downloads one, as before
- **apps**: `--cpu` with `--host` runs on the server's CPU: it was ignored when the server had a GPU
- **apps**: a message to a session that stopped is answered with what the session last said, not `Broken pipe`
- **apps**: a run lists the Hub once instead of once a file, and never with `HF_HUB_OFFLINE` set
- **apps**: a download or a listing cut short no longer leaves the cache on a commit it holds in part, which an offline
run then took for the whole app
- **apps**: an app in a subfolder of its repository (`a/b`) downloads its own files, not those of its siblings; a
repository's listing fetches `README.md` alone, not every file whose name starts with it
- **apps**: `list` reads each app's description at the commit it listed, and links again a checkpoint the cache holds
- **apps**: an image given by a link whose file has another extension, or none, is read under the link's name: a file
`hf download` or `snapshot_download` left in the Hugging Face cache was refused as an unsupported format.
- **apps**: `konfai-apps download` takes the model files of an app at the revision its run reads. An entry of
`model_files` without a `revision` was taken at the repository's latest one, and the run did not find it offline: the
IMPACT presets of ImpactReg were concerned.
- **apps**: a run of fewer checkpoints than the app declares no longer asks the Hub for the others, which failed offline
- **apps**: an app whose config holds an `!include` takes `--batch-size`, `--tta`, `--uncertainty`, `--set`, its
presets, `--output-format`, `--seed` and a fine-tune's epochs inside the included block, also from a config in a
subfolder: the edit crashed or was lost. `show`, its parameters and its patch size read the block too
- **apps**: saving `--set` values as the defaults of an app whose config includes a block is refused by name; exporting
the tuned app writes the block in place
- **apps**: a prediction, evaluation, uncertainty or training config named by an absolute path or through `..` is
refused: the run wrote outside its workspace
- **apps**: an app whose files are read-only (a shared cache) runs, and runs again in the same folder: its copied files
were read-only as well
- **apps**: `--prediction-file configs/Other.yml` takes `--output-format` and `--seed`, and with `--force-update` both
are read off the refreshed app
- **apps**: `--tta` sets the number of copies of a config that lists its augmentation groups
- **apps**: a config without `outputs_dataset` installs without uncertainty
- **apps**: `--set` of a whole `Patch`, or a `null` cost in `tiling`, keeps the memory cost `app.json` declares
- **apps**: a `--set` value is checked against its declared choices and range in a model whose module postpones its
annotations (PEP 563)
- **apps**: an ensemble folds with the operator a named parameter of `app.json` sets, and a saved preset replays a
repeated `--set` in its last position
- **apps**: `.ome-zarr`, `.ome_zarr`, `.omezarr` and any case of them are staged as the OME-Zarr stores they are
- **apps**: a staging folder konfai-apps did not write is refused before any other is cleared
- **apps**: two app runs, or a run and a session, on two threads of one process no longer change the working directory
under each other: the second is refused
- **apps**: two clients of a server's app no longer mix the configs they download
- **apps**: a session whose seed is unset is declared unseeded
- **apps**: `show` reads the app's root files beside nested ones of the same name, the model a preset runs, a local
folder whose name holds a `#` and an empty model file; a wrong preset of an unlisted app is named as such
- **apps**: `list` and `show` print the control characters of an `app.json` escaped
- **config**: what a config read through a link names, an `!include` or a model's YAML, is looked for beside the link,
then beside its target: in the Hugging Face cache it named no file
- **config**: loading a config no longer makes every other round-trip `ruamel.yaml` of the process read `!include`
- **dataset**: writing a DICOM series over one with other file names, or in subfolders, replaces it: both stayed, and
the next read refused the folder. A folder that holds several series is refused and keeps them
- **dataset**: a DICOM input without `pydicom` stops on the package to install; its group was said not to exist
- **dataset**: an app that installs `h5py` writes its `h5` or ITK transform output on that first run: h5py was looked for
only when KonfAI was imported, before the app's requirements were installed
- **dataset**: a DICOM case whose pixels cannot be decoded is set aside by PREDICTION and EVALUATION, as any unreadable
case; a slice wider than 65535 pixels is refused before anything is written
- **dataset**: an ITK transform written over the file its header names is no longer deleted, and a displacement field in
a text file (`.tfm`) is read whole, as ITK decodes it
- **omezarr**: a read after a write through the same dataset returns the store just written; a local path that holds a
`#` or a `?` opens, and an affine written there no longer replaces the folder named before the `#`; a pyramid scale factor below 1 is refused by name
- **dataset**: `C:\out:omezarr@2` keeps its drive, and `./x:y:omezarr@2` its path `./x:y`
- **trainer**: a training on several GPUs averages their gradients at every step. With `nb_batch_per_step: 1`, the default,
it never did: each GPU trained a model of its own on its share of the cases, and the checkpoint held the first one's.
With more, it did, but stopped when a weight took no gradient, that of a head without a criterion for one. Every release
since 1.4.5 at least is concerned, a training on one GPU is not. `RESUME` reads the checkpoint of such a run and averages
from there
- **trainer**: `ema_decay` works on several GPUs: since 1.8.2 the run stopped as it started its processes
- **trainer**: on several GPUs, `ReduceLROnPlateau`, the default schedule, reads the mean loss of the GPUs: each read its
own, and their learning rates could part
- **trainer**: the processes of `--cpu 2` or more each step on weights of their own; they moved the same ones, each in turn
- **trainer**: the EMA copy is in evaluation mode from the start. In the validation a fine-tune runs before its first epoch
its dropout drew, and its batch normalization read the batch and moved its statistics
- **patching**: a model trained through a `ModelPatch` that blends its patches (`Mean`, `Cosinus`, `Gaussian`) goes
backward through the reassembled output; torch refused the blend, which wrote each patch into a shared buffer
- **network**: the discriminator of a GAN trains. Since 1.5.5 its weights were still frozen by the generator's branch when
its loss went backward, so no step moved them: a GAN trained with 1.5.5 to 1.9.1, that of `examples/Synthesis` included,
kept the discriminator it started with. Train it again. One read patch by patch, under a `ModelPatch` of its own with
`;accu;` criteria, trains too
- **models**: the adaptive augmentation of `DiffusionGan`'s discriminator follows its `PatchGanLoss` on the real images. The
loss was looked for under a name no config gives it, so the augmentation only grew, to its maximum in 1,333 iterations,
validations included.
- **models**: `LinearVAE` keeps the channel axis, `[B, 1, N]`. It gave `[B, N]`, which a loss compared with the targets of
every case of the batch.
- **models**: `ResNet` and `ResNet.yml` take torchvision's ResNet-18 and 34 with `pretrained_from`, which refused them
- **models**: `NestedUNet` refuses an `activation` it does not have; it gave raw values without a word.
- **network**: a model made of networks alone, a GAN, reloads from a `.safetensors` file; it was refused for the weights
the model itself does not have
- **network**: the networks of a model step after the last backward: a generator declared after its
discriminator went backward through weights the discriminator had just moved
- **network**: under autocast, a network whose criteria all `start` later waits for them; the first step stopped on an
error of torch
- **network**: a training loss declared on a network without weights, a `MIND` inside a model, is refused with where to
declare it: that network has no step to take
- **network**: a model that trains refuses a `ModelPatch` blended by `GaussianFloat16`, whose gradient overflows; it stopped
on an error of torch at the first batch
- **transform**: the memory plan counts every copy of an `Expand`, not the first two, and the channels a copy's own
stages add
- **transform**: behind a `Save`, a statistic is of the volume the stage reads. A masked or `nonzero` one was measured on
the file of the case when the case was read by regions, and what a stage before the `Save` left was taken from that
file's header when the cache keeps none (`.nii`). It is now taken again from the stages before the `Save`. A stage of
`patch_transforms` cannot, and is refused with the formats that keep it
- **data**: a `Clip` in `patch_transforms` no longer writes into the loaded case, where the patches that overlap it and
the next epoch read its values again
- **data**: a stage that writes into its input, a `Clip`, takes a volume stored without geometry (`.npy`) region by
region: it wrote into the file's read-only map, which ended the process
- **data**: a run that resumes from a `.nii` cache places the volume by that cache's header. Where the source was itself
written by KonfAI, the output took the source's origin and spacing with the resampled pixels
- **predictor**: in `before_reduction_transforms`, a `Normalize` after a `Clip` that saves its bounds scales on them;
they were lost between the two
- **predictor**: a case read by regions through two `Save` is written: the second cache lost what an invertible stage
before the first had recorded, and the prediction stopped on it
- **transform**: a copy resumes past the `Save` it already wrote, and a `Save` after an existing one is planned at that
one's grid
- **transform**: a chain no region of which fits the memory budget takes the whole-volume route or is refused as the
plan says, and a case whose write failed is no longer held in memory while the next one runs
- **transform**: the plan warns that small regions change the values only for a chain whose stages they change
- **predictor**: `Concat` with no `after_reduction_transforms` is refused before the run: no image holds the stack it
leaves
- **evaluator**: a run resumed after a stop in the middle of a case's row keeps the next case's score
- **mind**: `features.mind.MIND` gives on a GPU the descriptor of the processor. PyTorch rounds a convolution's input to
TF32 there by default, which moved the descriptor by up to 0.14, its values going from 0 to 1
- **impact**: a model is probed at the smallest input its registry gives: `Anatomix/AnatomixDevViT`, which takes 128
pixels, was refused
- **impact-reg**: an elastix preset registered on a server with `--out-of-core sampled` keeps its field: its compact
transform replaced it
- **dataset**: a file's geometry reads the same from its header as from its pixels: once another tool had changed the
header of a file KonfAI wrote, the header read returned the earlier geometry
- **config**: each `default|` key of a dictionary default takes its own value: a second one took the first's
- **config**: a RESUME, a PREDICTION or an EVALUATION started with `-c` on the config its own run folder recorded no
longer stops on `SameFileError`
- **h5**: a write to an HDF5 file that is not open is refused, where it returned without writing
- **cluster**: a submission without `submitit` is refused before the dataset is built, and names `konfai[cluster]`
- **dataset**: `Dataset.read_image`, `Dataset.read_transform` and `read_ome_zarr_affine` without SimpleITK name the
extra to install
- **tensorboard**: a TensorBoard that cannot start is refused by a config error that names the variable
- **reduction**: a `Reduce` after a stage that changes the number of channels (`OneHot`, `Argmax`) is planned at the
width its members land on: the slabs and the write probe took the stored width. The values written were right
- **transform**: `Canonical` passes a 2-D case through, as its plan says: it stopped on a torch error
- **transform**: `Crop` finds its own box on a `.mha` or `.h5` that an earlier run wrote cropped: it took the box that run
left in the header and cut the volume there
- **data**: a run that resumes from a `Save` cache cuts a `Crop` placed after it to the box it measures, not to the one of
the run that wrote the cache: after a click had moved, the output was written at the old place
- `Crop(handed: true)` reads the case under the declared `memory_budget` in TRANSFORM, EVALUATION and TRAIN: the budget
was not known yet, and the box was found under the machine's memory
- **transform**: a `Crop(shape: ...)` after an `Expand` cuts each copy to its own box, where every copy took the first
one's. A `Crop` to a foreground, to another group or around a prompt is refused after a draw, which moves the copy
- **prediction**: an output that undoes a `Crop`, a `Resample` or another stage of the grid, but not the next one
(`inverse: false`), is refused by name: its header placed it elsewhere
- **prediction**: a `Crop` in the `final_transforms` or another list of an output is refused by name: it cropped nothing,
and the volume was written whole
- **transform**: `Clip` takes a `uint16` or a `uint32` volume, and a bound its type cannot hold becomes the nearest
value it holds (`-1024` on `uint16` clips at 0): both stopped on a torch error. The volume keeps its type
- **data**: when a `Save` sweep fails, the whole case is loaded in its place only within the memory budget, as TRANSFORM
does
- **metric**: the map `DiceSaveMap` writes holds 255 where two labels are further apart: the difference wrapped, and labels
2 and 1026 showed no error
- **impact**: the LNCC distance is bounded at 1, as the `LNCC` criterion is: on maps far from 0, a map compared with
itself scored -39062504. `IMPACTReg(distance="LNCC")` and the FireANTs engine of impact-reg read it
- **metric**: `Gram` stays finite under `autocast: true`: its products were summed in float16, and a large patch gave an
infinite loss
- **metric**: `GradientImages` runs without a target, as its reference says: it stopped on an `IndexError`
- **predictor**: in `mode: resample`, a card too small for a network that brings every image to one size ends the run on
the memory error, which says what the network needs. The run coarsened the case and started again, without end
- **vram**: when a card runs out of memory and the groups of a case cannot be cut into smaller patches together (an
image and a prompt of shape `[3]`), a prediction or a training ends on the memory error, after a line that says the
patch axes cannot be planned again: it ended on a refusal about the patch grid
- **data**: a prediction that ran out of memory and started again writes the case whose chain changes its grid
(`Resample` with `inverse: true`): it stopped at the end of that case on `'Size' is not in the case's attributes`
- **data**: an output undoes a `Normalize` or a `Standardize` by the statistics that stage applied, and a `TensorCast` by
the type it was given, when a later stage of the kind has `inverse: false` or a `Clip` saves its bounds: it took those of
the later stage, and the output came back at another scale or type
- **train**: a loss named by a dotted classpath (`regression.MSE`) takes the weight its `schedulers` give: it trained at
weight 1. An output, a target or a group whose name holds a dot reads its own block too, in an evaluation as well
- **train**: a YAML model whose `name` is not its file's reads its optimizer, its schedulers, its losses and its patch
under the file's name, where its other keys are: they were read under `name`, so the block written was ignored
- **train**: a RESUME or a fine-tuning on a checkpoint that does not fit the model names it and the tensors missing or
in excess, as a prediction does: it ended on a Python traceback
- **train**: a RESUME on a file without a `Model` entry is refused, as in a prediction: it trained from new weights. On a
checkpoint of a training that holds no optimizer state, it says that a new optimizer starts
- **train**: `PolyLRScheduler` follows its formula from the second epoch of any training: it repeated the first rate, then
stayed one epoch behind, as it did after `--lr`, a live change, a fine-tuning or a RESUME without the schedule's state.
Its `current_step` holds past the first epoch, where the rate went back to the start of the schedule
- **train**: the validation that opens a fine-tuning runs under `autocast`, as the later ones do: it ran in full
precision, which takes more memory
- **train**: the training's progress bar shows the training loss when an iteration validates: it showed the
validation's
- **train**: a live control file that is not UTF-8 is ignored, as any malformed one is: it ended the training
- **network**: a model split by `gpu_checkpoints` into more parts than the run has devices is refused in those words: the
run ended on `max() iterable argument is empty`
- **network**: on a RESUME of a model split over two GPUs (`gpu_checkpoints`), the optimizer state of a parameter goes
to that parameter's device: the first step raised
- **apps**: `pipeline` evaluates and inspects what this run predicted: an output folder that held an earlier run's
predictions, or an app that writes two groups a case, was refused on a count of volumes
- **apps**: `torchvision` or `torchaudio`, named by an app and not installed, is installed: the line was skipped, and the
app stopped on `No module named 'torchvision'` on a new installation. One already there is left as it is
- **apps**: the `requirements.txt` that `konfai-apps bundle` drafts names `scipy` and `torchvision` when the app imports
them, and no longer what KonfAI installs (`SimpleITK`, `ruamel.yaml`, `safetensors`)
- **apps**: a `KonfAIInference` stage whose app is not found prints the refusal alone: it came with a traceback
- **impact-reg**: `register` refuses an app of 2-D images only (the keypoint matchers of `fidopt-registration`) with
the `konfai-apps infer` command that runs it: it said nothing of it on a color pair, and failed inside the app on a gray
one
- **apps**: `inspect` leaves the files of yours in `<output>/<case>/work`: it emptied that folder once Scout had read
the case
- **apps**: `pipeline` refuses two inference stacks of one case: the stack an earlier run left was measured as a second
case
- **apps**: an ensemble member whose case folder holds two outputs and one stack is refused, and the message says to
give each output a folder of its own: the second output was reduced from the members of the first
- **apps**: an app that declares a required input after an optional one is refused when the inputs given stop before it:
only the number of required inputs was compared with the number given
- **apps**: an ensemble reads a quoted `--set "Predictor.combine='Median'"` as its members' runs read it: the operator
was refused with its quotes
- **apps**: `konfai-apps list --task` lists an app whose `app.json` writes `"task": null`, as one that declares no task:
it was left out
- **apps**: a remote `pipeline` takes `--ensemble-models`: its job ended at once on two options that exclude each other
- **apps**: a server that stops, stops its jobs and removes their files, within 5 s and 3 s a job at most. The jobs
went on without it, on the GPU, and `/tmp` kept the images sent to them
- **apps**: the server answers its other clients while it copies and extracts an upload
- **apps**: a client that waits for a job another one killed is told so at once; it waited 10 minutes
- **apps**: a server leaves no `<app>_configs` folder nor zip beside an app it serves by an absolute path
- **apps**: a server's job runs an app its `apps.json` names by a relative path, as its sessions did; it failed
- **apps**: the app server answers 429 to a second log stream of a job (`GET /jobs/{job_id}/logs`) and to a stream past
the 200 it allows, as its reference says: the client received a 200 and a stream that broke off
- **impact-reg**: `apply` refuses an output that would replace the folder holding the transform, the fixed image or an
image to move (a DICOM series named like a case folder of `-o`)
- **impact-reg**: FireANTs with `feature_map_update_interval` keeps the linear alignment at the faces of the grid: a pixel
that a run sent off the grid lost it, and the next run read the moving image through that jump. The field changes there
- **impact-reg**: FireANTs no longer prints that the feature extraction does not fit whole when the preset gave a
`feature_patch`, and both ConvexAdam refusals name the preset's `requirements.txt` for the itk-impact to install
- **impact-reg**: two presets that one work folder would hold (`A#b` and an app `A_b`) are refused before anything runs:
the second run wrote over the first
- **impact-reg**: an output an engine wrote as a header and its pixel file (`Transform.mhd` and `Transform.raw`) is
found by its header: the pixel file was taken, which nothing reads alone
- **mcp**: `session(action='import')` keeps a job's writes inside the session: `include_artifacts='link'` links the
dataset alone and copies the checkpoints, predictions, evaluations and statistics. A job of the session wrote into the
source experiment, and `run_train(overwrite=True)` removed its checkpoints
- **mcp**: a client gets the server's four prompts (`solve_task`, `clarify_task_and_groups`, `plan_config_strategy`,
`debug_config_warning`): each one ended on an error, in 1.9.1 too
- **mcp**: a job's end is read from its log after a server restart: a job that ended cleanly while the server was down
became an error, and one killed without a trace became done. A job an earlier server launched and that still runs across
the upgrade ends as an error
- **mcp**: `delete_run` is refused while a job of the session runs: it removed the outputs the job was writing
- **mcp**: `run_transform(dry_run=True)` answers with the plan the launch enforces: several GPUs on one single-file
destination passed the dry run and were refused at launch
- **mcp**: `check_config` on a transform opens no destination at `setup`: the plan, which probes each one, is
`run_transform(dry_run=True)`
- **mcp**: a job keeps the config it was launched with, under its name, and `diff_run_configs` compares those by
default: a training launched from another file was compared with an unrelated `Config.yml`
- **mcp**: `inspect_dataset` reads `P001/CT.v2.mha` as the group `CT.v2`, as KonfAI does: the file was listed as ignored
- **mcp**: `inspect_dataset` counts 0 for a statistic that is NaN in every sampled case, as an evaluation does: the
count was NaN
- **mcp**: `check_config` no longer blocks a prediction that has no checkpoint, which `run_prediction` launches, and
`run_prediction` refuses a missing dataset before the launch
- **mcp**: `inspect_object_signature` returns the keyword-only and positional-only parameters, `*args` and `**kwargs` of
a class of the session
- **mcp**: `control_training(validate_now=True)` refuses a job that is not a training: the signal ended a prediction or
an evaluation
- **mcp**: `describe_extension_points('pretrained')` describes `Model.pretrained_from`, the config block that loads
external weights: it said KonfAI had none
- **mcp**: the tail of a job's log comes in whole lines and whole characters: a progress bar came out as replacement
characters
- **mcp**: the command a workflow job shows names the entry point it runs
- **mcp**: `run_app` runs a registration app of 2-D images only (`"dimensions": [2]` in its `app.json`) as any app, its
evaluation too: it was sent to impact-reg-konfai, which registers volumes of one channel
- **mcp**: `inspect_dataset` reads the statistics of a case by blocks: a case larger than the memory left took the
server down. A case's standard deviation is now the sample one, as KonfAI computes it
- **studio**: `/files/volume` and `/api/slicer/open` serve a file whose name ends with a volume extension: any readable
`.gz` file was served
- **studio**: the preview panel keeps a run's TensorBoard reader between calls and reads only what was written since:
each call read every event file of the run again
- **dataset**: replacing a MetaImage keeps a pixel file another header still reads, and a cleanup keeps the backup of
another entry and one a live writer still holds. A region of a point set keeps the labels of its own points
- **metrics**: `Dice` refuses a label the probability map has no channel for on every route, a masked loss no longer lets
a NaN or an infinity outside its mask into its value or its gradient, and the perceptual loss refuses a missing target
by name
- **transform**: a stack of segmentations over 256 classes is written in `int16`: `uint8` wrapped the classes past 255
- **transform**: `CoarseLabelDilate` dilates nothing on a case that fits its cap: it took the widest radius of the other
cases
- **reduction**: a reduction over cases that land on different numbers of channels is refused: one channel was repeated
over the others'
- **augmentation**: `GaussianBlur(in_plane: true)` blurs both axes of a 2D image: the first one stayed sharp
- **memory**: the budget reads a cgroup's use on Linux before 5.18, whose `memory.stat` has no `kernel` line
- **studio**: the scores table lists the metric files the leaderboard ranks: a region Scout measured was shown as a run
- **studio**: an app's picture is served without importing the app's `model.py`, which a preset in the reference did
- **studio**: a text begun before the experiments were listed was lost when Studio opened the latest one: it stays on
the new experiment being written
- **studio**: FastAPI 0.132 or later is required: an older one read a JSON body of no stated type, so a web page open in
the same browser could call a Studio running without a token
- **network**: on the CPU, an app's external tool, and elastix in impact-reg, may take the memory the machine has free:
the program was held to the run's memory budget, and stopped on an allocation the machine could give
- **network**: a loaded checkpoint is freed with its last reference: its tensors stayed in memory until Python's
garbage collector ran
- **apps**: a needed app or a member of an ensemble that sets a case aside is freed before the next one runs: its
network stayed in memory, on the GPU too, until the end
- **impact-reg**: on Windows, a preset named by its folder, `C:\presets:Reg`, is read there: it was looked for in a
Hugging Face repository named `C`
- **impact-reg**: ConvexAdam refuses `fine` stages given different models under `levels`: the last one's ran in all of
them, without a word
- **impact-reg**: `register --out-of-core sampled --gpu N` runs all its steps on GPU `N`. With `N` above 0, a transform
of the same run could find no such GPU, or run on GPU 0
- **predictor**: an app that gives its network the whole image (`Patch: None`) and fills the GPU says how much memory the
image needs, how much was free and what to do; PyTorch's own message is in the run's log, and shown by `KONFAI_DEBUG=1`
for an app, which keeps no log of a run that failed
- **predictor**: `batch_size: 2` or more with a free (`0`) patch axis takes cases of different sizes: each patch is
padded to the largest case, as under `batch_size: 0`. The patches did not stack, and the run stopped
- **predictor**: a `batch_size` the GPU cannot hold is halved before any patch is cut smaller, and where no axis is free,
which ended the run
- **predictor**: with `mode: resample`, the pixel budget is compared with the largest case, no longer with the box around
every case's grid: a pair whose images differ in shape was coarsened although each fits, and
`impact-reg-konfai --out-of-core whole` computed its field, then refused it
- **dataset**: a compressed case goes on being read region by region once its uncompressed copy is written. Where that
copy took more than a quarter of the disk's free space, KonfAI answered yes before writing it and no after.
- **evaluator**: an image with a one-pixel axis is evaluated on its own grid. Larger than the `memory_budget`, a single
slice scored with SSIM stopped on an `IndexError`; the error map of a 96 × 96 × 1 image was written 1 × 96 × 96.
- **mcp**: `prepare_dataset_aliases(overwrite=True)` no longer deletes the source image when both names give one file: a
  group mapped to itself, a link made by an earlier call, a disk that ignores case.
- **mcp**: `run_resume` without `model` resumes the configured run only, as its description says: with no checkpoint of
  that run it took the newest one of another.
- **mcp**: `check_config(level='train_step')` no longer refuses a dataset read by patches whose `num_workers` is unset.
- **mcp**: the config a run's record holds is the one KonfAI wrote in the run's folder. It was read from the session's
  file when the job was next looked at, and could be the config of the following run.
- **mcp**: `fetch_app` without `path` refuses to replace a file of the session unless `overwrite=True`, as it does with
  `path`: it replaced a `Model.py` or a `Config.yml` of the user without a word.
- **mcp**: `run_prediction` without `models` and `package_app_from_session` no longer take a `crash_*.pt`, which a
  training stopped by an error leaves beside its checkpoints.
- **mcp**: `compare_runs` leaves out the cases without a score in one of the runs, and says how many: it stopped on them.
- **mcp**: `preview_volume` shows the first component of a multi-component image, such as a displacement field: it
  showed a strip as wide as the number of components.
- **mcp**: an app named at a revision that may be a pull request's asks for `allow_untrusted_code=True`, however the
  revision is written, and so does `fidopt_run` for a method `fidopt_catalog` does not list.
- **mcp**: `run_scout_inspection` refuses a name that has a report, and its default name holds the case's folder: the
  second patient of a folder replaced the report of the first.
- **mcp**: `inspect_dataset` reads a case's `.h5` as the one transform it is, and each group with its own format: a
  `Transform.h5` beside the images left every group without statistics and gave a `dataset_entry` KonfAI refuses.
- **mcp**: `read_file` no longer gives displacements for a B-spline or a 2-D field, whose numbers it read in the wrong
  order.
- **mcp**: `package_app_from_session` renames a group in every setting that names it (`Crop.source`, `DrawPrompts.points`,
  a `Resample`'s `transforms`, ...), and reads its relative paths from the session.
- **mcp**: `describe_extension_points` gives the signatures an augmentation has, and says that a class of another library
  is named directly.
- **mcp**: `check_component` no longer advises `pip install Loss` for a module of the session, `pip install Dice` for a
  component of KonfAI, nor `pip install cv2` for a library whose package has another name: `pip` would have installed
  whatever package holds that name. It says that the first two need no install, and gives a command only for a package
  KonfAI itself requires.
- **mcp**: `read_file` answers a volume of the session with its header, as it does one outside: it returned its bytes as
  text. A transform that holds a NaN is read too.
- **mcp**: the config review and the template summaries read the name and the dimension of a model declared in YAML: the
  name was `yml`, the dimension empty, and no warning about a 2D or 3D patch could show.
- **mcp**: `list_apps(include_summary=True)` summarizes an app named with a preset (`org/repo:App#fast`), and
  `inspect_dataset` a group of landmarks, which has no spacing.
- **mcp**: a session made from an example names, among the files it left out, the module of a stage written as a key
  (`UnNormalize:UnNormalize`), and `session(action='import')` names every file it did not copy.
- **scout**: `side_by_side` keeps the synthetic image on the left when the grid is flipped, as that of a RAS NIfTI is: the
two images were swapped under the same legend, and `px_to_mm` was off by the width of one of them
- **scout**: an inspection run again in the same folder reads nothing of the one before: the field, its Jacobian and
their measurements were those of the first transform file, and a result given under another extension was not read. An
input that lies in the folder's `work/` is refused, not erased
- **scout**: from Python, `inspect(provider=...)` asks for `allow_cloud_images` when the blind reader, made from the
config, is a cloud model: it was sent views without it
- **scout**: a second reading that stops leaves the report of the inspection, with its error: the whole report was lost,
as when an observation named a plane that does not exist. `note` now refuses such a plane
- **scout**: a 2-D registration is inspected: the survey of any 2-D case failed, the views of its field too, and a
region of it could not be measured
- **scout**: in the `fixed` mode, the model is told what each view draws, its colours and its sides, as in `active`; the
second reader reads the scale of a difference and of a Jacobian too
- **scout**: the blind arbiter of a disagreement is shown the contours of the label in question, on the slice where it
differs most, and told its name: with several labels it was shown them all. A lead of `report.json` names its `label`
- **scout**: a survey, `region_stats` or `measure` over more pixels than the memory takes is refused with the reason: the
system stopped the inspection, without a report
- **studio**: a message sent after the page was reloaded or closed mid-answer gets its own answer: it got the end of the
  previous one, and with the Claude API or a local model every later message could be refused.
- **studio**: deleting an experiment stops its running job first, and deletes nothing when the job cannot be stopped: it
  went on, held the GPU and wrote the folder again.
- **studio**: every run of an experiment is listed: past 8, the most recent ones were missing. A run's tab shows the
  status of its latest job.
- **studio**: `KONFAI_STUDIO_LLM` and `KONFAI_STUDIO_MODEL` win over the assistant saved in the workspace, as the guide
  says.
- **studio**: the viewer shows an `.mhd` volume, whose pixels are in a `.raw` or `.zraw` file beside it: it showed nothing
  and said nothing. A volume that cannot be opened says why.
- **studio**: changing the assistant or its key waits for the answers under way, in every experiment: it cut them.
- **studio**: a text file of the dataset is no longer read, or opened for editing, as the experiment's file of the same
  name: the page says that only volumes open from the dataset.
- **studio**: the axis of a training curve counts points of the log and says so: it called them iterations.
- **studio**: closing Compare frees the second volume.
- **scout**: `--case` given with `--task`, `--name`, `--input`, `--labels` or `--evaluation` is refused: they were
ignored
- **scout**: a `firm` threshold set for one task keeps those of the others: they fell to 0.5
- **scout**: `render` and `export` refuse a JSON that is not a report of Scout: they wrote an empty one
- **studio**: a local model whose tool call cannot be read is asked to make it again: the tool ran without its arguments,
  and every later message could be refused.
- **studio**: a listing cut at its limit says how many folders and files it leaves out, and shows up to 500 of each. The
  panel names every checkpoint and every prediction of an experiment: it stopped at 50.
- **studio**: a case of the scores table opens where its own run or app trial predicted it, and the panel says when no
  prediction of that run is left.
- **studio**: a run that has no log yet shows no images: it showed those of another run.
- **studio**: a second click on Browse files opens the listing again.
- **studio**: a config check or a leaderboard that fails says why.
- **studio**: a first message stays in the composer when its experiment cannot be created: it was lost.
- **studio**: Stop stays while an answer is running: the title written at the end of the previous one removed it.
- **studio**: the terminal opened again after its shell ended starts one shell: it started two.
- **studio**: two windows that open TensorBoard together share one server.
- **studio**: the list of experiments survives a write cut short.
- **studio**: a local model server is no longer asked for a Claude model when no model is named: the message says to name
  one.
- **studio**: on a phone Compare puts its two views one above the other, and an enlarged curve shows its grid.
- **apps**: a line of `requirements.txt` whose marker does not hold on this machine (`; python_version < "3.10"`) is
  skipped, as pip skips it.
- **apps**: `fine_tune` copies its bundle once when `output` lies inside `tmp_dir`, and a training config kept in a folder
  of the app finds the files beside it.
- **apps**: submissions that arrive together no longer pass `konfai-apps-server`'s limit of active jobs.

### ⚡ Performance

- **resample**: a change of spacing or size is read one axis at a time on every volume, sagittal, coronal and oblique
included, forward and inverse, and on the CPU a block at a time, which stays in cache. From 1 to 1.5 mm, 4 threads, a
linear resample of 128 × 512 × 512 pixels takes 0.04 s instead of 0.15 s on an oblique volume and 0.04 s instead of
0.26 s on a straight one. It holds 34 MiB beside its input instead of 125 MiB and 297 MiB. On SynthSeg's
320 × 320 × 208 oblique MR at 0.8 mm, 12 threads, the inverse takes 0.02 s instead of 0.41 s (nearest) or 0.08 s
instead of 0.73 s (linear); with torch's 24 threads the inverse nearest took 22 s. End to end on the GPU, SynthSeg runs
in 11.2 s instead of 12.8 s, SynthSeg_v1 in 8.0 s instead of 9.3 s and SynthSR in 4.3 s instead of 5.1 s.
- **resample**: `grid: zoom` and `grid: faces` share the products of their taps and give the same values bit for bit. A
slab of 112 × 1094 × 1094 pixels at order 1, 8 threads, takes 2.5 s instead of 5.6 s, a cubic of 240 × 240 × 240
pixels 1.3 s instead of 2.3 s.
- **resample**: `interpolation: bspline` and the `faces` and `zoom` grids are computed by torch, on the card in a
prediction whose loader has no worker, on the processor where that card has no room. The values are the same bit for
bit. A float16 output kept in a B-spline's inverse can differ by its last bit in 0.006 % of its pixels. A CT of
300 × 512 × 512 pixels brought to 1.5 mm takes 0.4 s on an RTX 3080 and 3.0 s on 8 threads, instead of 9.9 s, and
nnsyn_MR_AB runs in 14 s instead of 31 s.
- **predictor**: a streamed case releases the rows a patch finishes before it blends the patch, in slabs of 128 MiB in
half precision, and moves the rows it keeps in place. A case is counted one window of its patches' rows on the card
instead of three, so one that was blended on the host is blended on the card: TotalSegmentator's `total` on windows of
128 × 128 × 128 pixels, 122 classes, runs in 21 to 25 s instead of 44 s on an RTX 3080.
- **predictor**: a prediction reads the SHA-256 of `.safetensors` weights from their name in the Hugging Face cache
instead of hashing them: 0.5 s less on SAM2's 898 MB.
- **network**: a branch of the graph is freed once no later module reads it. A 96 × 96 × 96 window on the CPU peaks at
540 MiB instead of 875 MiB for a `PlainConvUNet` of 6 stages, and at 911 MiB instead of 1381 MiB with a final softmax
over 118 classes.
- **metric**: the metrics of a displacement field's Jacobian share one pass over it: three of them on a field of
300 × 512 × 512 pixels take 13 s instead of 102 s, and the statistics of `PointDistance` 9 s instead of 16 s
- **metric**: `BendingEnergy` takes six second derivatives of the nine, and reads the planes around a slab for the one
along z alone: 3 s instead of 15 s on a field of 40 × 512 × 512 pixels, 4 threads, to the same value
- **transform**: `SegmentationDisagreement` counts the votes of an ensemble by its members, whatever the number of labels:
0.08 s instead of 19 s on 5 label maps of 30 × 512 × 512 pixels with 60 labels, 4 threads, to the same values. The
uncertainty of an ImpactSynth app on 5 synthetic CTs of 151 × 160 × 192 pixels takes 5.8 s instead of 8.9 s
- **transform**: `StandardDeviation`, `Variance`, `Magnitude`, `Gradient` and the metric `PointDistance` fold a member or a
component at a time on the CPU, where torch's reduction over a leading axis is slow: the uncertainty of two displacement
fields of 233 × 512 × 512 pixels takes 4.7 s instead of 11 s, on a busy computer of 24 threads
- **metric**: `LNCC` sums its windows one axis after the other, a slab at a time: 0.65 s instead of 1.7 s on
300 × 512 × 512 pixels on an RTX 3080, in 1.8 GiB instead of 5.9, and 3.2 s instead of 33 s on 64 × 512 × 512 pixels on
8 cores
- **metric**: a loss or a metric on the 3-D features of a pretrained network checks the network on 128 pixels a side
instead of 224: 3.5 s instead of 18 s on a busy computer
- **apps**: an app without requirements starts 0.15 s sooner: the installed packages are no longer listed at each step
- **apps**: opening an interactive session on a server starts one process there instead of two (1.1 s less on a small
app), and a session started again keeps it
- **apps**: `konfai-apps download` leaves out the graphs and the `web/` folder of an app, which no KonfAI run reads
- **impact-reg**: an IMPACT preset on a pair not along LPS brings its field back by reordering its pixels: 0.13 s instead
of 0.51 s on 384 × 384 × 200 pixels
- **impact-reg**: a linear or elastix transform is written as a field in float32 all along: 354 MB instead of 708 on
384 × 384 × 200 pixels
- **impact-reg**: ConvexAdam loads the ITK modules it runs, not all those itk-impact depends on: 0.5 s instead of 16 s
on a busy laptop. A run on the demo pair peaks at 2.0 GB of host memory instead of 2.7 GB.
- **transform**: `Crop(handed: true)` with `nonzero` or `labels` finds its box region by region where the stages before
it do not fit the memory budget whole. A CT of 1,598 slices was refused on a machine of 8 GB; its box is now found there
in 2 to 7 s, with a peak of 1.7 GB.
- **transform**: `Crop(handed: true)` with `nonzero` or `labels` reads two opposite corners of the case, then slabs from
each face inward, and stops at the foreground. A CT of 512 × 512 × 325 pixels resampled to 1.5 mm, 8 threads, is planned
in 1.0 s instead of 5.3 s, and in 2.4 s instead of 4.7 s when its borders are 0. The boxes are the same, except
after a `Resample(interpolation: bspline)`, where one may differ.
- **apps**: a graph `konfai-apps bundle --onnx` exports reads its weights in the `.safetensors` beside it instead of
holding them a second time: the 87 graphs of 67 published apps go from 15.4 GB to 0.04 GB. Keep the two files in one
folder, under their names. Where the two are symbolic links, as in the Hugging Face cache, ONNX Runtime opens the graph
(1.24.1 refuses it), and the `onnx` package does not: give it a plain copy
(`hf download <repository> --local-dir <folder>`). An app whose checkpoint is a `.pt` keeps the weights in its graph.
- **export**: a model that reads an axis with `index_select` and an int32 index is exported as one `Gather` of that axis,
and the index stays int32, the integer WebGPU has. A model no longer has to move that axis first and back, which cost
ANTs_Denoise more than half of its time on the CPU.
- **data**: a result that fits the memory budget whole is priced once before it is written in regions. On a chest pair of
223 × 151 × 210 pixels, the B-spline of an elastix preset spent 34 s of 73 s pricing smaller regions first.
- **data**: the percentiles of a stored volume are found by counting its values 16 bits at a time, in the same passes
for all those a stage asks for. On one thread, 52 million pixels take 0.15 s instead of 1.2 s in int16 and 0.55 s instead
of 3.4 s in float32, with the same answers. konfai-mcp and konfai-scout read theirs so too.
- **data**: a percentile, a mean, a deviation or a `Standardize(nonzero=True)` that follows a stage changing the values
is measured region by region where the case does not fit the memory budget, and the case then streams. The whole volume
was loaded, whatever the budget. On a scan of 512 × 512 × 799 pixels with a budget of 2 GB, a CBCT to CT synthesis holds
1.1 GiB instead of 1.6, and writes the same pixels.
- **predictor**: a case that fits the memory budget and whose chain measures a statistic is read once: it was measured in
a pass of its own, then read again.
- **data**: a compressed input is decompressed once, for the plan of its case and for its read, while the uncompressed
copies fit the memory budget and the disk has room for as much again. The read of a CT of 512 × 512 × 325 pixels takes 0.1 s instead of 0.8 s after the plan.
- **data**: a run that may not enter its cache directory (a container, `sudo -u`) reads a compressed image without its
uncompressed copy; it refused the case
- **data**: a prediction reads a streamed case in slabs of whole patches, as many as 256 MiB hold, instead of 64 rows:
the rows two patches share are read and resampled once. On an RTX 3080, DentalSegmentator on a CBCT of 400 × 512 × 512
pixels takes 5.4 s instead of 6.0 s, and TotalSegmentator's `total-3mm` on a CT of 1,598 slices 10 s instead of 14 s,
with the same pixels. What a slab reads stays within the memory budget: that CT peaks at 5.3 GB of host memory instead
of 2.3 GB, at 4.5 GB with a budget of 8 GB, and still at 2.3 GB with one of 1.5 GB.
- **data**: `Crop(handed: true)` finds the box above the 5th percentile region by region too, where the volume does not
fit the memory budget. A stage of your own measures its input the same way with `Transform.measure_handed`.
- **resample**: a B-spline transform (elastix's, FireANTs' B-spline) and a displacement field are read by torch's linear
sampling, on the card and on the processor: 8 reads a pixel for the 64 control points of a cubic B-spline. On a CT of
512 × 512 × 233 pixels, an RTX 3080 reads elastix's transform in 0.9 s instead of 2.3 s and a dense field in 0.6 s
instead of 0.7 s, in 4.0 GiB instead of 6.7. The image moved through elastix's transform is written in 2.9 s instead of
4.1 s, the same pixels.
- **scout**: each label is compared with its reference, and measured, in its own window instead of the whole map. On 100
labels of 300 × 512 × 512 pixels, one thread, the comparison takes 0.8 s instead of 522 s and the labels' figures 0.6 s
instead of 46 s: together they took most of the 900 s an inspection has.
- **studio**: Studio answers while it exports, reads or deletes an experiment. During an export of 2 GB another request
waited up to 0.58 s; it now waits 0.004 s at most.
- **train**: the check that a patch covers one place in every group of a case reads the corners of the case, not those of
each patch: 500 cases of 3 groups and 100 slices, cut into slices, are prepared in 0.8 s instead of 6.6 s.
- **evaluator**: an evaluation without a patch size reads the headers of the cases it evaluates alone: 20 instead of
1,010 for 10 predictions beside a folder of 1,000 references. `mode: resample` does the same with the stores of an
OME-Zarr folder: one case among 1,000 is planned in 0.7 s instead of 3.8 s.
- **omezarr**: a displacement field in millimeters is written as it is held, with no copy in float64: 512 × 512 × 300
pixels take 0.9 s instead of 1.4 s, and 1.5 GiB less.
- **predictor**: a patch is blended into its case with no buffer of its size: 27 windows of 96 × 128 × 128 pixels and 25
classes take 18 ms instead of 37 ms on an RTX 3080, in 220 MiB less, and 0.45 s instead of 0.96 s on 8 threads. The
values move by their rounding alone.
- **predictor**: a prediction that runs out of GPU memory starts again on the cases it had not written; it ran them all
again. Where the restart cuts the patches otherwise, it still does, so that every case is cut alike.

## v1.9.1 (2026-12-17)

### 💥 Breaking changes

#### OME-Zarr displacement fields of 1.9.0 and earlier

An OME-Zarr displacement-field store written by KonfAI 1.9.0 or earlier is refused by name: before 1.8.3 its component
axis is not discrete and holds ITK's order; from 1.8.3 it declares a displacements transformation on itself. Write the
field again from its source, or convert it with the release that wrote it (TRANSFORM to `.mha` or `:itktransform`).

#### Interactive sessions: `konfai-apps infer --session`

`python -m konfai_apps.interactive` is gone: an interactive session runs as `konfai-apps infer <app> --session -o
<folder>` (`konfai_apps/session.schema.json`), and the server's session routes take events
(`POST /sessions/{id}/events`). Running the module exits with an error naming the new command (#371, #402).
SlicerKonfAI needs its session release (vboussot/SlicerKonfAI#10).

#### An app's icon: `get_previews()`

An app's icon is read from `get_previews()`; `get_icon_path()` is gone (#370).

#### `impact-reg-konfai register --epochs`

`--epochs` is gone: the sampled route draws its samples as points, as elastix does, and the number of iterations comes
from the preset (#367). SlicerImpactReg drops its "Passes per block" setting (vboussot/SlicerImpactReg#7).

#### `impact-reg-konfai --set` prefixes

`--set` takes no `global:` or `tile:` prefix: the tile pass is derived from the app's `Prediction.yml` (#380).

### 🔀 Behavior changes

- a PREDICTION run that set a case aside (an unreadable input) exits with
an error once the other cases are written (#371).
- CPU ranks run under a host memory limit (`RLIMIT_DATA`), so a run that
used to swap is refused instead (#373).
- the resolved config is written through a symbolic link to the file it
points at, rather than replacing the link; a read-only target is refused
(#392).
- a linear `Resample` blends exactly the same way whatever region a pixel
falls in, about 10% slower than 1.9.0's fused blend (#371).

### ✨ Features

- **apps**: a preset may hold keys of its publisher's (#399)
- **apps**: konfai-apps compare and the konfai-port skill (#398)
- **apps**: konfai-apps check says what an app supports (#397)
- **export**: read each layer's receptive field from its graph (#385)
- **export**: export a network's layers as one graph for a loss (#379)
- **apps**: an app's own forward for KonfAI Edge, seeded by its case (#378)
- agent skills, a redesigned Studio and a site that is a hub (#370)
- **apps**: prediction sessions, incremental outputs, prompted reads (#371)
- **portable**: free windows, one graph for a network's heads, an app's own Fold (#373)
- **portable**: models combined by Mean run as one, averaged on each patch (#356)
- **portable**: an UnNormalize runs on the models' average (#355)
- **portable**: Canonical carries its orientation into the program (#354)
- **portable**: name each model's checkpoint in its program (#365)
- **portable**: compile a registration's evaluations (#360)
- **impact-reg**: run FireANTs on fusedcc, write standard RFC-5 fields (#368)
- **impact-reg**: draw the sampled route's samples as points, as elastix does (#367)
- **metric**: a field's Jacobian statistics within a mask (#361)
- **apps**: inspect an app's result with KonfAI Scout (#359)
- **scout**: lead for a label left out, greedy local decoding (#358)
- **apps**: support a separate uncertainty prediction config

### 🐛 Bug Fixes

- **geometry**: two regions that share a face read up to the same row, so a streamed inverse resample no longer stops on a row it dropped (#404)
- defects found while translating KonfAI to Rust (#400)
- **deps**: keep torch below 2.16, which removes TorchScript (#401)
- **transform**: undo only the axis a squeeze removed, refuse the rest (#383)
- **config**: keep a linked, private or commented config on write-back (#392)
- **dataset**: keep a linked or transferred entry's pixels (#389)
- **transform**: keep the channel axis a fold over the channels leaves (#386)
- **uri**: refuse a local root behind a denied directory (#393)
- **network**: bind a criterion named by a dotted classpath (#390)
- **transform**: map back only the channels a Normalize rescaled (#391)
- **cli**: let --check read a config that includes a block (#394)
- **runtime**: refuse a run log linked out of the output directory (#395)
- **measure**: keep the perceptual model on the CPU for a CPU output (#396)
- **impact**: pin the registry whose fov the graphs give (#388)
- **impact-reg**: weigh every tile on a coarse layer's blend (#382)
- **predictor**: sum the models when combine is Sum (#381)
- **apps**: leave an app's web/ folder to KonfAI Edge (#364)
- **impact-reg**: replace a cached elastix-IMPACT of another release (#357)
- **runtime**: --gpu on a torch built without CUDA (#369)

### ⚡ Performance

- **impact-reg**: bring the sampled route to the whole run's speed (#366)

### ♻️ Refactoring

- **apps**: derive ImpactReg's tile pass from Prediction.yml (#380)

## v1.9.0 (2026-11-26)

### 🌟 Highlights

- **KonfAI Scout**, the new `konfai-scout` package: a vision-language model inspects one segmentation, registration or
  synthesis result as a person would at a viewer, and writes a report of localised defects, each resting on a measured
  value it checks itself.
- **KonfAI Edge programs**: `konfai.portable` compiles a TRANSFORM, PREDICTION or Evaluation config into a program that
  runs without Python, natively or in the browser from Studio's Deploy pane, and refuses by name what it cannot
  reproduce.
- **The ported apps in full**: the stages TotalSegmentator's tasks, SynthSeg and the other ported apps need, streamed
  and compiled, every op's dtype matched to konfai's.
- **Prompted models and interactive segmentation**: models that segment from clicks and boxes as 3D Slicer writes
  them, and sessions that keep an app's model loaded between corrections, locally or on a konfai-apps server.
- **IMPACT-Reg out of core**: `--out-of-core sampled` registers a pair larger than memory at its native resolution.
- **Apps and agents**: app presets, ensembles of apps and apps that need another's output, `konfai-apps publish` to
  Hugging Face, and konfai-mcp in 50 tools, one per object.

### 💥 Breaking changes

#### NumPy 2 and torch 2.5

konfai requires `numpy>=2` and `torch>=2.5`, where it took any NumPy and `torch>=2.3`: konfai-apps' packager loads a
run's checkpoint under `torch.serialization.safe_globals`, which torch has since 2.5, and lets through the NumPy
scalar types of `numpy._core` and `numpy.dtypes`, which NumPy has since 2.0. Upgrade an environment pinned below
either. `konfai[omezarr]` and `konfai[imaging]` take `ngff-zarr>=0.49`, and konfai-mcp `fastmcp>=4`.

#### OME-Zarr geometry in standard transformations

KonfAI writes an OME-Zarr store as NGFF 0.6: each level's scale and translation, an RFC-5 rotation (an affine for a
reflection or mixed units) and RFC-4 LPS axes, so another NGFF reader recovers the grid. The private `Origin`,
`Spacing` and `Direction` attributes are no longer written, and a store whose geometry lives only there is refused
rather than read without its direction: write it again from its source with this version. Standard NGFF 0.4 and 0.5
scale/translation stores still read.

#### KonfAI Edge manifests at version 5

An exported model's manifest is keyed `konfai_edge_manifest`, at version 5, or 6 for a model that blends by
`GaussianFloat16` or by a patch combine of the app's extension (a runtime reading 5 alone refuses it), and states
`patch.placement` (and `patch.stride` under `end` and `spread`). A manifest or a program exported before this
version is refused: export the model again with this version (`konfai-apps bundle --onnx`).
konfai-apps' `export_onnx_into_bundle` is replaced by `export_portable_into_bundle`. Studio's Deploy pane no longer
runs a bare `model.onnx`: `/api/apps/manifest` and `/api/apps/model` are removed, and an app without a `web/` folder
(the published bundles, until theirs ship) is answered with a 404 that says so.

#### konfai-mcp: 50 tools instead of 68, one per object

The MCP surface merges every list/read/create/switch variant into the tool of its object, with the variant as an
argument: `session(action=...)` replaces create_session, switch_session, delete_session and import_experiment;
`read_file` replaces read_session_file, read_dataset_file and read_template_file; `check_config(level=...)` replaces
review_config_semantics and validate_config_semantics; `inspect_dataset(browse=True)` replaces browse_dataset;
`run_transform(dry_run=True)` replaces plan_transform; `check_component` replaces check_external_dependency and
run_component_smoke_test; `get_job_status(wait=True)` replaces wait_for_job and `get_job_status()` list_jobs;
`control_training` replaces set_live_tunables and request_validation; `describe_app(parameters=True)` replaces
list_app_parameters; `fetch_app` replaces import_app and export_app (`path`); `app_sources(action=...)` replaces
register_app_source and unregister_app_source; `read_scout_report()` lists the reports; `fidopt_catalog` replaces
fidopt_list_datasets, fidopt_describe_dataset and fidopt_list_methods. The server now declares instructions (what
it does, when to search its tools), marks six entry tools to load upfront under Claude Code's tool search, and
describes every tool in one short paragraph; listed schemas drop pydantic's `anyOf [T, null]`, `default: null` and
the free-form output schemas: the tool list a client loads drops from ~26,600 to ~14,800 tokens.
Every call appends one line (tool, session, ok, ms) to `tool_calls.jsonl` in the workspaces root.
A Claude Code run driving the server end to end (session, dataset, config, training) reported what a client
meets: `read_file` now reads a resource URI (`docs://`, `guide://`, `template://`) for clients that cannot read
resources; no message, hint or description names a retired tool any more (a test scans every string); the
`specialized_components_require_review` warning no longer fires on `CrossEntropyLoss` or `DiceLoss`; `cpu`
parameters say what they are (KonfAI `--cpu` worker processes); `session(action='list')` says whether a host
pinned the session; `summarize_session` names the missing configs and carries the latest job's last metrics;
`read_live_metrics` drops repeated entries; `check_config` says every level includes the review. A second run
(training, prediction, evaluation) added: `preview_volume` returns the plane's min, max, mean and unique values
beside the image; a clean `check_config` review suggests the matching `run_*`; launch payloads no longer repeat
`get_job_status`; `check_config` reports `setup.world_size` (was `size`); readiness says `prediction_config_present`
(was `prediction_requires_models`). A third run added: `initialize_session` seeds a workspace that holds only
directories without `overwrite`; a finished train, prediction or evaluation job lists its `outputs`;
`design_config_strategy` selects the best compatible template and names its seed; the redundant readiness flag is
gone (`blocked.prediction.missing_models` says it); `write_workflow_config` always returns `schema_errors`; the
CUDA notice stays quiet when `cpu` was asked for. A fourth run added: `inspect_object_signature` resolves a bare
builtin name (`Dice`) through the catalog; a checkpoint path given to `check_config` is the session's when relative;
`session(action='create', from_example=...)` creates and seeds in one call; the step-0 tqdm line of a stage (which
repeats the previous stage's values) is no longer parsed as a metric; an isolated subprocess error starts with the
exception's own line; `leaderboard` without a metric no longer carries an empty `leaderboard` list; one wording for
every `gpu` and `cpu` parameter. A fifth run (no tool error left) asked for `wait=True` on `run_train`,
`run_resume`, `run_prediction`, `run_evaluation` and `run_transform`: the launch then returns the job's final status,
one call instead of two; `split` descriptions say that an evaluation run writes `Metric_TRAIN.json` whatever cases it
scored.
A run on real data (a lung segmentation app on Learn2Reg CT scans, stored in HU + 1024, which the agent
diagnosed and corrected through `set_parameters`) added: the Scout service follows a session switch (reports
landed in `default`); an app job's manifest maps `P000`... to the source files of each input group; `read_file` on
an unknown resource URI lists the resources; `preview_volume` reports the volume's size, spacing, origin and
direction from the header; `inspect_dataset` says when a folder is flat (one file per case) and repeats a
statistics-failure reason once; `set_parameters` says a dotted config path works; `run_scout_inspection` accepts
the `claude-code` and `codex` providers (no API key).
A run registering a Learn2Reg inspiration/expiration pair with impact-reg presets (Dice 0.839 unregistered, 0.842
rigid, 0.915 B-spline; Scout inspected the field) added: `run_registration_evaluate` writes its output inside the
session like every app job and reserves no GPU when it scores only label maps or landmarks; the device-conflict
error says `gpu=[]` is a CPU-only job; a finished app job lists its outputs and carries `Evaluation_summary.json`
when it wrote one; the `mask` parameter of `run_app` says how a registration takes its masks.
A run fine-tuning a local MR-to-sCT app on 75 SynthRAD cases (one epoch, 64 min on the GPU; the fine-tuned
model lost every bone, which whole-volume MAE missed and Scout caught) added: `run_app`, `fine_tune_app` and
`run_registration_evaluate` take `wait` like the workflow launchers; `leaderboard` and `summarize_session` report
whole metrics only (a 117-label Dice is one row, `per_label_metrics` counts the rest); a single-token classpath
(`konfai_apps:X`) is imported when a package answers to the name instead of being mistaken for a session file; the
server instructions name `docs://index`; `describe_app` checks a local bundle's configs against the installed KonfAI's
schema (`config_checks`), so an obsolete key is known before the first job instead of after three failed ones.
Three more runs (FidOpt's catalogue, adopting an on-disk experiment and packaging it, a transform pipeline on
Learn2Reg CT) added: tools are hinted read-only or destructive (Codex runs the read-only ones without approval);
`fidopt_run` refuses a dataset the corpus lacks before launching, names one folder per launch, reserves no GPU
unless `--gpu` says so, and takes `wait`; `fidopt_catalog` is one line per dataset with `task=`/`anatomy=` filters,
the methods of the task, and the corpus state; the FidOpt adapter follows a session switch; `read_file` honours
`offset` on dataset text files; `package_app_from_session` resolves relative config names in the session and loads
checkpoints with KonfAI's own loader (konfai-apps); `compare_runs` pairs a metric under two names and cases by order
when the runs named them differently; `read_training_curves` keeps one point per step, in order; `run_transform`
takes `config_file` and reports its real devices; `inspect_dataset` names an inverted layout; a finished app job
carries its case names; `docs://dataset-mapping` states the layout.
A run steering a training (live tunables, cancel, resume, compare, delete) added: the check subprocess forces
single-process loading on what KonfAI now reads (`_num_workers`), so `check_config(train_step)` no longer dies on
`num_workers > 0`; `check_config(setup)` reports `iterations_per_epoch`; a cancelled or failed training lists its
outputs and `newest_checkpoint`.
A synthesis experiment from scratch (one epoch on 34 SynthRAD abdomen cases, evaluated inside the body) added:
`inspect_dataset` warns about a group holding one value (a mask of ones), two groups with identical statistics and
groups on different grids; `read_file` pages through a dataset text file with `offset`; the check's
`iterations_per_epoch` says it is counted on the data the check built.
Driving KonfAI Studio in a browser (dataset chosen, a lung training designed and run by its Claude Code brain,
prediction, evaluation, viewer, Scout) added: Studio's model list and defaults name the current Claude 5 family; a
job whose process just exited gets a few seconds before the feed paints it failed (a finished Scout inspection read
as a failed run); the pane beside the file tree shrinks with its column at laptop widths; `summarize_session`
answers for a session whose workspace is not made yet; the packager's weights-only load also admits ruamel's
`Anchor` and `ScalarString`, which every checkpoint written from a YAML config carries. A plain static site for the
ecosystem lives under `site/`.
Studio's SCOUT tab shows the whole report: verdict band (confidence, case, task, model, mode, when, budget, cost),
the conclusion, one card per observation (kind, severity, location in mm, notes, the blind second reading, the
measurements it cites, a filmstrip of the views it cites with a lightbox), the uncited views collapsed, report.md on
demand; `/api/scout/report` carries the views' metadata, the date and the duration. Studio's design rests on one
token set (type, spacing, radii, colour roles), with a light theme following the system preference, tool-call cards
collapsed to one line (open when the call failed), and a readable measure for the assistant's prose.
Studio is responsive: three panes from 1200 px, the experiments rail as a drawer between 768 and 1199 px, one
column under 768 px with an app bar, a Conversation · Workspace · Scout · Runs bar, a sticky composer whose
selectors fold into a settings popover, chips and the Scout filmstrip scrolling sideways, the terminal as a bottom
sheet, full-screen modals; one control height per pointer (32 px, 40 px touch), inline SVG icons, no horizontal
page scroll at 360, 390 and 430 px (a Playwright spec at 390x844 keeps it so). The site gains a curated
documentation section (`site/docs/`: get started, configuration, workflows, datasets, apps, agents and MCP, Scout,
Studio, Edge) written from the repository's own docs, and a GitHub Pages workflow triggered by hand only.
The site's landing is a designed page in the fidopt.io family: a pill bar with a search over the pages, the docs,
the fifty tools and the apps; a hero over a canvas-drawn volume with drifting slice planes (30 fps cap, still under
prefers-reduced-motion, stopped when hidden); one card per piece (engine, apps, Edge, Studio, MCP, Scout, FidOpt);
how it works in three steps; interactive at-a-glance bars; a terminal-style footer. No dependency, no build.
The site's colours: a tinted ink ground, one hue per piece (engine sage, apps teal, Edge violet, Studio amber, MCP
steel blue, Scout coral) carried by kickers, card rails, bars and each inner page's accent, a sage-to-violet glow
behind the hero; the inner pages share the landing's pill bar, search, footer and dark ground. Contrast measured
at AA or better on every text role.
The site's own identity, under `site/design/` (tokens with one hue per piece, self-hosted Archivo and IBM Plex,
components, the volume hero as a module); Studio takes its type and hues while keeping its density; the landing's title sits on three lines at 1280 px and two at 1440, cards rise on scroll,
figures count up.
`measure`-style payloads are unchanged; `next_actions` name the new tools.

#### impact-reg: presets are `APP#PRESET`

impact-reg-konfai runs the three engine apps of `VBoussot/ImpactReg` (ConvexAdam, Elastix, FireANTs), the twelve
former apps being their presets, and the old names no longer resolve: `FireANTs_SyN` is `FireANTs#syn`,
`Generic_Rigid` is `Elastix#rigid`, `ConvexAdam_Composite` is `ConvexAdam#composite`;
`apps/impact_reg/docs/presets.md` lists all twelve.

#### impact-reg: the native transform

`transform_type: affine` is gone from the elastix and FireANTs engines: `native`, the default, writes the transform
the engine found, an affine for a linear map, elastix's rigid then B-spline as a composite, a field for what is
dense. A single-preset registration's `Transform.h5` therefore holds that transform rather than a field (42.7 KB for
`Elastix#rigid_bspline` on a HippocampusMR pair, where the field weighs 6.3 MB). `--set transform_type=field` gives
the field back. An ensemble, a TTA or a tiled run still writes a field.

#### impact-reg: evaluation through konfai-apps

`impact-reg-konfai eval` is `konfai-apps eval` of the transform with the configs it ships, which take the transform
as `Volume_0` and the fixed and moving data as `Reference_0` and `Reference_1`. The Jacobian is reported under the
criteria's keys: `Transform:Jacobian:folded_fraction`, `:min` and `:sd_log` become
`Transform:Transform:JacobianFolding`, `JacobianMin` and `JacobianLogStd`; every other key is unchanged.
`Evaluation_with_jacobian.yml` is now `Evaluation_no_reference.yml`, its results under `NoReference/`. konfai-apps'
default evaluation mask is one channel, which a masked metric broadcasts over a multi-channel image as before.

#### impact-reg: ensembles and uncertainty on the stack

`register --keep-fields` and the `Ensemble/*.h5` folder are gone: `register --uncertainty` keeps the stack of the
members (`InferenceStack.<ext>`) when there are members to stack, two or more presets, or one preset with `--tta` on
a 3-D pair registered whole; a 2-D or tiled run of one preset keeps none and says so. `uncertainty --dvf FIELDS`
becomes `uncertainty -i STACK` on that stack, and its measures go under `<output>/<case>/Uncertainty/`.

#### impact-reg: large pairs by boxes

`--max-voxels` is gone: `IMPACT_REG_MAX_VOXELS` sets the size above which `--out-of-core auto`, the default,
registers a pair by boxes. FireANTs' `feature_overlap` is gone. ConvexAdam drops its affine pre-alignment:
`linear`, `linear_iterations` and `linear_sampling` are refused by name and `moments_init` takes their place; on 27
public pairs the composite preset gives the same TRE in 0.55 of the time. The presets are read at a revision that
needs itk-impact 0.2.2 and elastix-IMPACT 1.2.0, which they install, and `FireANTs#impact` compares l2-normalised
features by local correlation (TRE 0.82 mm instead of 2.03 on three PsCBCTThorax cases, 1.27 before registration).
The IMPACT feature models move to `6d9a85f`, re-exported to take their normalisation statistics from outside, their
features unchanged.

### ✨ Features

- scout: KonfAI Scout, the new `konfai-scout` package, inspects one segmentation, registration or synthesis result as a
  person would at a viewer. A vision-language model receives coverage montages, asks for slices, zooms and overlays
  (checkerboard, difference, field magnitude, Jacobian, deformed grid, labels, landmarks), measures regions through
  `konfai.evaluate`, and writes a versioned report of localised defects in millimetres, each citing its views and
  measurements. A deterministic survey first gives the model leads (a boundary the image does not support, a fold, a
  cluster of error), and the report closes only once each has been looked at. A confirmed error rests on a measured
  value past its criterion's threshold, which Scout checks itself; the model does not see the case's name, notes or
  prior scores. `--depth quick|standard|deep` trades cost against thoroughness (`deep` adds a blind second reading of
  every error that names its box). Providers: the Anthropic and OpenAI APIs, any OpenAI-compatible local server, and,
  without an API key, Claude Code (`claude-code`) and the Codex CLI (`codex`). Images go to a cloud provider only under
  `--allow-cloud-images` (`allow_cloud_images` in a config file or a konfai-mcp call); a server named by `--base-url`
  receives them without it when its address is loopback or when `--local-provider` declares it local, which may be
  another machine of your network. konfai-mcp runs it (`konfai-mcp[scout]`, `run_scout_inspection(depth=...)`) and
  Studio shows its report. On 70 defects planted in held-out public images (ISLES 2022, Yale brain metastases, SynthRAD
  2023) and 22 clean controls, Scout at `standard` with Claude through Claude Code found 61 of 70 and called no clean
  control defective, in 49 s and $0.19 a case.
- scout: a view can be framed on a lead by its id: `zoom` and `box_mm` take it, and the view shows the lead with 1.3
  times its box around it, 100 mm at the least, the slice going through it. `--max-context-tokens`
  (`max_context_tokens`) gives a local model's window: the model is told to conclude before a request overflows it.
- portable: `konfai.portable` compiles a TRANSFORM or PREDICTION config, and `konfai.portable_evaluation` an
  `Evaluation.yml` or an `Uncertainty.yml`, into a versioned JSON program that KonfAI Edge, the native and browser
  runtime, runs without Python; a prediction's checkpoints are exported to ONNX beside it, a model that reads several
  groups included. The workflow is built first, so every refusal KonfAI makes happens before a program exists; a stage,
  a parameter or an output sink the runtime does not reproduce, or a model that runs Python on the case, is refused by
  name, and a key with no counterpart is warned about. A program records its members, the inference stack, the window
  placement, the edge pad and fill, and the precision KonfAI blends at: on a CT through CT-FM's whole-body model, 0 of
  2,951,889 labels differ from KonfAI's CPU prediction, where 411 did, all on class boundaries, when the program blended
  at float32. `konfai.portable_schema` is the contract as a JSON Schema. Compiling never writes the caller's config.
  `docs/source/usage/portable.md` says what compiles.
- studio: the Deploy pane runs an app on KonfAI Edge in the browser (WebGPU), with the engine and the compiled
  programs of the app's `web/` folder; it takes the members of the chosen ensemble from the app, shows the output
  over the input in NiiVue and offers it as a download. `onnxruntime-web` is dropped.
- patching: `Patch.placement` chooses where the windows of an axis sit: `pad` (the default, as before), `end` (the
  last window moved back to end on the volume's last voxel, and a `Gaussian` blend floored at 1e-3) or `spread` (the
  windows spread evenly from the first voxel to the last). Under `end` and `spread`, an axis shorter than the window
  is padded on both sides. `Patch.pad_value: edge` and `Resample(fill: edge)` pad with the border value. MONAI's
  wholeBody CT bundle ported with `placement: end` differs from `monai.bundle run` on 0.001 to 0.02 % of the labels.
  Published apps keep `pad`: no output changes. `GaussianFloat16` multiplies each patch by a float16 Gaussian window
  and keeps the sum and the sum of the windows in float16, one divided by the other at the end, whole or streamed.
- network: `konfai.network.external.ExternalNet` runs code that is not a PyTorch module (a package, a repository at
  a commit, a command-line tool, a binary release) as a KonfAI model: an app's `model.py` writes a function of the
  case's images, and the tool gets KonfAI's readers, writers and patching. `konfai_apps.pinned` fetches what it needs
  once into `$KONFAI_TOOLS_CACHE` (a repository at a commit, a file checked by its hash, a uv environment), safely
  under parallel runs. See "Run code you already have" in the adoption guide.
- config: `!include FILE[#KEY.KEY]` puts in place of a block the block another config file holds: a path relative to
  the including file, an absolute one, or `owner/name[@revision]:path` in a Hugging Face repository. Apps that share a
  `Dataset` section or a model's settings keep it in one file. The write-back keeps the `!include` line, not the
  block; a cycle, a missing key or a value that is not a block is refused by name.
- dataset: a `.gz` on a format token writes the entry compressed, wherever a format is declared (`dataset_filename`,
  `Save`, `Write`, evaluation maps): `mha.gz`, `mhd.gz`, `nrrd.gz`, `tif.gz` and `tiff.gz` beside `nii.gz` and
  `gipl.gz`. MetaImage, NRRD and TIFF compress inside the file, which keeps its suffix and reads back under the plain
  token; a compressed entry is written whole, not by region. A cohort of synthetic CTs takes about 4 GB instead of
  45. `:nrrd.gz`, accepted and then refused at write time, now writes a compressed `.nrrd`.
- dataset: a `dataset_filenames` entry may name a YAML or JSON manifest (`./cases.yml:i:omezarr@1`) giving
  `CASE: {GROUP: path-or-uri}`, the entries of a case wherever they sit; `:omezarr` reads it, read-only. konfai-apps'
  `-i`, `--gt` and `--mask` take an OME-Zarr URI (`s3://bucket/scan.ome.zarr`) and read the store in place, chunk by
  chunk; a typo or a missing credential is refused at staging. On a public S3 bucket: staging 1.1 s, one 8³ region
  2.3 s, nothing else transferred. `--host`, `uncertainty` and a server upload refuse a URI.
- dataset: 2-D transforms are stored and read back: the codec holds Euler2D and the 2-D affine and B-spline beside
  the 3-D kinds (a translation, a versor or a similarity is stored as the affine it is), the `itktransform` backend
  reads and writes a 2-D field by region as a 3-D one, and a 2-D image warps through a stored 2-D map as SimpleITK
  warps it.
- konfai-apps: an app holds presets, named ways to run it, declared in its `app.json` as a description and a list of
  `NAME=VALUE`, and chosen with `#`: `VBoussot/ImpactReg:ConvexAdam#composite`, or `host:port:app#preset|token` on a
  server. A preset applies after `Prediction.yml` and before the run's own `--set`, and changes method parameters
  only. `konfai-apps show APP#PRESET`; `list` shows each app's presets;
  `konfai-apps preset save APP[#PRESET] NAME --set ...` keeps one of your own under `~/.konfai/presets`
  (`$KONFAI_PRESETS_DIR`), which never hides a published one of the same name. The Python API and the app server
  take `get_presets`, `use_preset` and `save_preset`; konfai-mcp's app tools take `ref#preset`.
- konfai-apps: `infer`, `pipeline` and `fine-tune` take `--output-format [OUTPUT=]FORMAT` and `--seed N`. A dotted
  `--set` name starts at the model (`--set models.0.layers_mask=01`); a full path from `Predictor.` or `Trainer.`
  keeps its meaning. Every inference writes `konfai-run.json` beside its outputs: the app, its revision, its preset,
  every `--set` in order, and an `identity` shared by every run of the same configuration.
- konfai-apps: `eval` and `pipeline` score a registration from the transform it wrote: a `.tfm`, or a `.h5` no ITK
  image reader takes, is read as a transform, and the evaluation config pulls the moving side through it
  (`Volume_0`). `--gt` is optional, for a measure of the output alone. `TransformPoints` pushes landmarks through
  stored transforms, so a TRE needs no inverted field; `JacobianFolding`, `JacobianMin` and `JacobianLogStd` measure
  a field with its geometry, a 2-D field as one plane; a field stored as a vector image (ANTs' `Warp.nii.gz`) reads
  as a transform. On affine and field transforms in `.h5`, `.itk.txt` and `.mha`, the MAE and the TRE are
  SimpleITK's and the Dice within 3e-4.
- konfai-apps: `infer APP#a APP#b ...` ensembles app references: one run per reference, every member (a preset, a
  checkpoint, a TTA copy) reduced once by the app's `combine` (`Mean`, `Median`, `Vote`), so a vote counts every
  member. With `-uncertainty` the stack of all members is kept beside the output: one volume, member-major channels,
  `konfai_members: M` in its header (a MetaImage beside a NIfTI or an ITK transform output).
  `konfai-apps uncertainty APP -i STACK` evaluates it with the `Uncertainty*.yml` an app declares
  (`inputs_uncertainties`).
  `Resample` and `TransformPoints` apply each member of a stacked transform, and spread criteria read a stack: the
  spread of a field's vectors, of landmarks pushed through every member with its calibration against the TRE, and
  the disagreement of a propagated segmentation.
- data: a registration writes the transform it found wherever no mean is taken of it: a prediction's header may name
  a transform file, which an `:itktransform` output writes in place of the field. A TTA mean, an ensemble member or
  a tile writes the field (a TTA of an affine wrote the first copy's matrix as the mean's). `TransformToField`
  samples a stored transform on the fixed image's grid, so the measures of a field read it.
- metric: the measures a registration benchmark reports, streamed as the existing criteria are: Jaccard, the relative
  volume difference, HD95, ASSD and the surface Dice at a tolerance; NMI, NCC and LNCC for images without
  annotation (moments in float64, so they hold on MR and CT intensities); a field's bending energy and displacement
  lengths; with `Fill` and `WorldCoordinates`, the share of the fixed grid sent outside the moving image and an
  inverse consistency (`PointDistance`); `worst30`, the mean of a metric's worst 30 % of cases (Learn2Reg's DSC30 and
  TRE30). impact-reg-konfai's configs gain them, and `Evaluation_inverse_consistency.yml` measures a registration
  against the one registered back.
- metric: `MissingLabels` counts the labels of the reference the output lacks (a structure a segmentation missed or a
  warp lost), and `TRE(percentile=...)` reports that percentile of a case's landmark errors. New stages: `Otsu()`, a
  body mask from ITK's Otsu threshold; `KeepLabels(group)`, the labels another group of the case also holds, read
  block by block; `Displace(field_group)`, landmarks moved by the case's displacement field.
- impact-reg: `register --out-of-core sampled` registers a pair larger than memory at its native resolution, in one
  pass, never resampled nor held whole. The inputs are read once, by bands, into uncompressed twins the engines map
  or read by boxes, and each engine scores the pair by boxes: elastix through elastix-IMPACT 1.2.0's `-out-of-core`,
  ConvexAdam through itk-impact 0.2.2, FireANTs box by box with its warps on the device, in host memory or in files.
  `--out-of-core auto`, the default, registers a pair whole where it fits and by boxes where it does not, case by
  case; `--samples`, `--region-size` and `--epochs` set the sampled mode. One-slice and oblique planes, `--seed`,
  `--output-format`, `--host` and `--tta` work on every route; by boxes, `--tta` refuses a moving image with no axis
  along a mirrored axis of the fixed one.
- measure: a network run in float16 with gradients scales them so they neither underflow nor overflow; the Static
  IMPACT presets run their networks in float16.
- apps: `POST /apps/{app}/run` runs a runner an installed package declares (entry point `konfai_apps.runners`), as
  impact-reg's `--host` does for the sampled route; `--set` writes apply in the order given.
- impact-reg: ConvexAdam's `deformable_masked: false` registers the whole image, its masks unread, as the
  authors' `convex_adam_MIND` does: on an AbdomenMRCT pair, Dice 0.721 masked,
  0.805 unmasked, 0.804 for the authors' code. It defaults to `true`: the presets run as before.
- transform: `Resample(grid: konfai | faces | zoom | centers)` sets how a new spacing counts and places the voxels:
  `faces` keeps the outer faces where the case's are, `zoom` aligns the corners as scipy's `zoom`, `centers` keeps
  voxel 0's center. `interpolation: bspline` is scipy's prefiltered cubic B-spline and `nearest_even` a nearest
  neighbour whose ties go to the even voxel; `inverse_interpolation` brings a prediction back by an interpolation of
  its own (logits linearly after an image resampled by B-spline); `antialias: triangle | gaussian` filters a
  downsampling as torchvision and PIL, or scikit-image, do. Neither scipy nor scikit-image becomes a dependency.
- transform: `Crop` takes its box from another group of the case (another app's output, its `labels`, a `margin_mm`
  and a `fill`), from the non-zero voxels of the volume (`nonzero`), or from the volume as the stages before it
  leave it (`handed`). `Standardize(nonzero=True)` standardizes over the voxels that are not 0; `ThresholdLabels`
  decides a sigmoid head's labels by threshold and priority.
- transform: `Canonical(orientation=...)` reorients onto any three-letter orientation (`RAS` stays the default): a model
  trained on arrays in DICOM order takes `LPS`, where a volume stored RAS reached it mirrored. And
  `Canonical(resample=False)` permutes and flips an oblique volume onto its nearest axes instead of resampling it.
- konfai-apps: an app's `app.json` `needs` another app's output as one of its groups: `konfai-apps infer` runs that
  app first on the same cases, and a cycle is refused by name. An app without weights bundles (`--checkpoint` is
  optional).
- konfai-apps: `konfai-apps publish FOLDER REPO [--private]` uploads an app folder to a Hugging Face model
  repository. The folder is loaded as an app first, so a missing weight is refused before anything is sent; the
  repository is created if needed and its card declares `library_name: konfai` (KonfAI is a registered Hub library);
  the remote app folder becomes a copy of the local one, other apps of the repository untouched.
- network: models that segment from prompts. `konfai.network.prompted.PromptedNet` runs an engine on one object
  and hands it the image, the prompts (points in voxels of the image it is handed, their kinds, the last mask) and the
  device. A prompt is a fiducial file as 3D Slicer writes it, each point labelled `positive`, `negative` or `box`:
  `read_landmarks` returns the labels and `write_landmarks` takes them. A set of points is handed whole, never cut into
  patches. `KONFAI_KEEP_MODEL=1` keeps the last prediction's model loaded in the process, for a session that predicts
  one correction after another.
- transform: prompts as data in the chain. `DrawPrompts` draws a case's prompts and its last mask as channels of the
  image, `PointsOnGrid` puts points on the grid the chain leaves, and `Crop(points=..., onto=...)` takes a window
  around the points and pastes its result back onto a group. KonfAI Edge runs them in the chain of the first group a
  model reads: an nnInteractive case comes out 0 voxels apart from KonfAI's.
- konfai-apps: interactive sessions. `python -m konfai_apps.interactive APP` keeps an app's model loaded and predicts
  again on each request it reads, for a front end that predicts after every prompt (3D Slicer's interactive mode).
  With `--host` the session lives on a `konfai-apps-server`: the image is sent once, and each prediction sends only
  the prompts and the last mask. The server gains `POST /apps/{app}/sessions`, `POST /sessions/{id}/predict` and
  `DELETE /sessions/{id}`; a prediction holds its GPU only while it runs, and `KONFAI_APPS_MAX_SESSIONS` (4) and
  `KONFAI_APPS_SESSION_IDLE_SECONDS` (900) bound how many stay open and for how long.
- transform: `Crop(shape=...)` crops and pads the volume's centre to that many voxels per axis, streamed, as is its
  inverse. `Clip` to a `percentile:<p>` streams, the percentile measured on the stored volume. `KeepLargestComponent`
  keeps the largest component of a foreground, found slab by slab. `TensorCast(round: true)` rounds half to even
  before the cast, and `Resample(inverse_fill=...)` sets the value its inverse reads outside the grid.
- predictor: a `patch_size` of 0 on every axis makes the whole case one window, and the output streams along the axis
  its grid is swept.
- portable: the compiler takes these stages and the ported apps' chains, and every op's result dtype is konfai's: a
  table of 468 op and dtype pairs, the same on torch 2.12 and 2.15, names the 46 a stage refuses. The pointwise stages
  of an output chain export as a graph of their own.
- konfai-apps: `konfai-apps bundle` builds its update on a copy that replaces the bundle only once the export and the
  check of its KonfAI Edge extension pass. An app's `app.json` `"parameters"` maps names to paths of its config, for
  `--set`.
- impact-seg: `impact-seg-konfai` runs the IMPACT-Seg apps of `HCedric/IMPACTSeg` (`fine-3d`, `fine-2.5d`,
  `coarse`), where it ran the body app of `VBoussot/ImpactSeg`.

### 🐛 Bug Fixes

- dataset: a fiducial file stored under the same entry as another file of its group (`CT.fcsv` beside `CT.mha`)
  stood in for the image in silence, since `.fcsv` is looked for first. Such an entry is now refused, naming both
  files, on every read and on every write, a streamed write included.
- transform: `Flip` of a uint16 or uint32 volume raised on the CPU, where torch has no flip for them, so a uint16 MR
  failed at the apps' `Canonical`; both are now flipped.
- portable: a test-time copy flipped the group a stage alone reads beside the case (the mask of
  `Clip: {mask: MASK}`, which konfai hands the stage as stored), so on KonfAI Edge the clip read a flipped mask. A copy
  now draws only the groups the model takes. A group the model reads as stored that a stage also reads is refused by
  name: the program cannot tell the two apart.
- network: the weights of a network held by a plain module were not loaded, without an error, strict load included.
- reduction: a statistic stage after a `Reduce` (a percentile `Clip`, a `CaseStatistic`) measured each region alone.
  It is refused by name unless it reads only the statistics the pass over the reduction measures (Min, Max, Mean, Std).
- portable: a cast from a float to an integer or bool dtype is no longer folded into an exported graph, where backends
  saturate what torch wraps; it stays a step of the program.
- metric: a masked SSIM averages its map over the mask's voxels in the cropped extent, as SynthRAD's evaluation
  does. Every voxel outside the mask compared two zeros and scored 1 (a constant image scored 0.93 on an AutoPET
  case), so a masked SSIM reported before is higher than the same SSIM now.
- metric: a masked `Dice`, `DiceSaveMap`, `Jaccard` or `MissingLabels` whose reference sits on another grid than the
  output raised a broadcast error; the reference and its masks are put on the output's grid first.
- augmentation: undoing a test-time flip of a displacement field raised `KeyError`, so no registration app could run
  with TTA; a test-time mirror records its grid's directions as a training draw does.
- predictor: an oblique case whose finalize chain undoes a `Resample` then a `Canonical` came out with the wrong
  shape; such a stage now takes the buffered path. A failed streamed write aborts and removes its temporary file
  instead of raising `BufferError`.
- evaluator: a whole-case error map is written on its output's grid, in the format the config asks for; it took the
  header of whichever group came first and could come out as a `.npy`.
- omezarr: an RFC-5 `affine` whose matrix sits in an array of the store, as ngff-zarr 0.52 writes it, reads in the
  `:omezarr` backend and in impact-reg's `apply` and `eval`, where it raised `KeyError: 'affine'`.
- runtime: a DDP rank no longer aborts or hangs at exit: `cleanup()` collects the DistributedDataParallel wrapper
  before destroying its process group (on two cores, 0 of 30 runs failed, 9 of 30 before).
- predictor: a case that runs the GPU out of memory after its forwards (a `Resample` inverse bringing every channel
  back to the case's grid, 2.7 GiB on a 512 x 512 x 135 CT, or a case's accumulator beside the next forward) failed
  even at batch 1. Its blend, reduction and finish now move to the host for the rest of the run; any other
  out-of-memory error restarts as before.
- predictor: in `resample` mode, a run whose groups differ per axis (a fixed 89 x 512 x 512 and a moving
  202 x 512 x 512) restarted on the same voxel count after its first out-of-memory error, until a timeout ended it;
  each restart now halves the largest group of one case.
- omezarr: a store whose axes carry an orientation other than the six LPS terms (`dorsal-to-ventral`, as the Allen
  CCF atlases write) raised on opening; it reads with an identity direction.
- apps: a private or gated Hugging Face repository was reported as a missing one. The errors now say to log in
  (`hf auth login`, `huggingface-cli login` before huggingface_hub 0.34) or set `HF_TOKEN` on the machine that
  resolves the app, the server's with `--host`. A download error carries the original error, without the signed query
  of a CDN URL.
- runtime: an `auto` memory budget is measured once, before the ranks spawn, and each rank takes its share less what
  it holds itself.

### ⚡ Performance

- resample: a stored B-spline's region is bounded by the control points around it rather than the whole lattice's
  range, so one large coefficient no longer widens every window: a cube of a 976 GB hemisphere scan on S3, through a
  B-spline with coefficients up to 64.8 mm, streams in 26 s at a 1.17 GiB peak where it was planned whole-volume.
  Pricing a region takes 0.2 to 0.7 ms instead of 0.03.
- dataset: a multi-channel volume is handed to SimpleITK as a contiguous array: a 134 MB float32 volume of four
  channels writes in 0.16 s instead of 0.24, the same bytes.

### 📝 Documentation

- New pages and sections: running a workflow without Python (`usage/portable.md`), "Run code you already have" in the
  adoption guide, "Sharing a block between files" in the config guide, a manifest of explicit entries and the
  OME-Zarr geometry KonfAI writes in the storage backends reference, and the design notes on presets and ensembles.
- The landing site, the README and Read the Docs show the KonfAI family in one identity: the life of a method from
  your images to KonfAI Edge, each stage with the command a person types, and Read the Docs themed on the site.

## v1.8.8 (2026-11-02)

### 💥 Breaking changes

#### Preset lengths in voxels

IMPACT-Reg now measures a preset's lengths (a step, a B-spline grid, a smoothing, a feature model's
`voxel_size`) in voxels of the fixed image's finest level: a length of 1 is one voxel, where it was
one millimetre. The shipped presets are rewritten, and on 2 mm anatomy give what they gave. A preset
of your own, or a length passed to `--set`, written in millimetres must be divided by the fixed
image's finest spacing. In FireANTs, the new `translation_lr` steps the translation; `affine_lr` now
steps the rotation and the matrix alone.

#### Generic_Rigid writes an affine

`Generic_Rigid` declares `transform_type: affine`: its `Transform.h5` holds an ITK `AffineTransform`
instead of a displacement field, and `Transform:omezarr` an RFC-5 `affine`. A reader that takes any
ITK transform is unaffected; one that reads displacement vectors out of the file is not, and `eval`
reports no Jacobian for it. An ensemble, `--tta` and a tile pass work on fields, so they refuse it by
name. `--set transform_type=field` gives the field back.

### ✨ Features

- impact-reg: a preset declares the form of its transform with `transform_type`, `field` or `affine`,
  on elastix and on FireANTs without a deformable stage; a non-linear map is refused. An affine is
  written as an ITK `AffineTransform` or, with `Transform:omezarr`, as an OME-Zarr 0.6 store holding
  the RFC-5 `affine` alone, which ngff-zarr reads. The moved image, `apply`, `eval` and 2-D runs read
  both forms. On a 50 × 680 × 535 organoid `Transform.ome.zarr` goes from 95 MB to 4 kB, for the same
  registration.
- impact-reg: 2-D images register as they come, on elastix, FireANTs and ConvexAdam's 2-D MIND model.
  The field and the moved image come back in 2-D, and `apply`, `eval` and `uncertainty` read them. A
  pair mixing 2-D and 3-D, a 3-D model with no 2-D version, and the IMPACT presets on elastix and
  FireANTs are refused with a message.
- impact-reg: elastix takes `moments_init` as FireANTs does, `cof` by default or `com`, the centres of
  mass. `Generic_Rigid`, `Generic_Rigid_BSpline` and `FireANTs_SyN` declare `com`, so two sparse
  subjects far apart find each other: on an organoid pair 36 µm apart, `Generic_Rigid` goes from a
  correlation of -0.06 to 0.90. On the MR/CT tutorial pair `Generic_Rigid` holds (Dice 0.858, TRE
  2.62 mm) and `FireANTs_SyN` moves from Dice 0.690, TRE 2.98 mm to 0.679, 3.31 mm. A pair covering
  different lengths of a body has its centres of mass apart where the anatomy is not: keep `cof` there
  with `--set moments_init=cof`.
- impact-reg: `register` takes `--host`, `--port` and `--token` and runs each preset pass on a
  konfai-apps server, its budgets sized on that server's GPU and RAM.
- impact-reg: `register` warns of a pair 20 times apart or more on every axis, more likely a matter of
  units than of anatomy. It prints the two sizes and runs.
- konfai-apps: `konfai-apps-server --ssl-certfile --ssl-keyfile` serves HTTPS. Clients take `--https`
  and `--ca-cert` (or `KONFAI_API_CA_CERT`), and an app id prefixed `https://` reaches its server that
  way. The server's certificate is always checked. Without these, a server is reached over HTTP as
  before.
- Each workflow config has a published JSON Schema (`schema/<File>.schema.json` in the docs), so an
  editor completes keys and stage names and flags mistakes as you type.
  `konfai <WORKFLOW> --check`, with `konfai[check]`, lists every mistake in one pass without building
  anything and exits 1 when the run would refuse the config. konfai-mcp's `write_workflow_config`
  returns them as `schema_errors`, and `review_config_semantics` starts from them.
- Published apps ship their weights as `.safetensors`, read without pickle. `konfai-apps bundle` and
  konfai-mcp's `package_app_from_session` write them, fine-tuning reads and writes them, and the
  bundles tagged `v1.8.8` hold them. A bundle holding only `.pt` still loads. Training checkpoints stay
  `.pt`, since RESUME needs the optimizer state. `safetensors` joins the core dependencies.
- Python 3.14 joins the test matrix.

### 🐛 Bug Fixes

- impact-reg: `Transform:omezarr` wrote an ordinary 3-channel image in millimetres, which no RFC-5
  reader could apply. On an axis-aligned grid it now writes an OME-Zarr 0.6 store with a
  `displacements` entry, in the axes' order and unit. An oblique grid gets no such entry: RFC-5 places
  a field by a scale and a translation, so its rotation stays in a sidecar only KonfAI reads.
  `Transform.h5` stays the default and is unchanged for a field.
- impact-reg: the moved image and the ensemble mean are written in a root of their own: a `.mha`
  written beside a store was lost.
- impact-reg: the moved image of an OME-Zarr store without a suffix, an HCS well or a symlink, is kept.
  It was deleted with the intermediates.
- impact-reg: `register` refuses a store of several time points, which registered its first time point
  without a word, and says how to get one out.
- Prediction no longer hangs at 100 % of one core on an OME-Zarr store without a pyramid past the
  voxel budget in `mode: resample`.
- konfai-apps: an app's requirements install with `uv` in an environment without pip, as `uv venv`
  makes. pip's package sources set without uv's own are refused rather than ignored.

## v1.8.7 (2026-10-05)

### 💥 Breaking changes

#### Explicit transform and augmentation chains

An omitted transform chain or augmentation chain now means no stages. Declare the preprocessing
and draws your experiment needs explicitly; an empty chain no longer inserts defaults.

#### Non-zero masks

Masks select every non-zero voxel. Check configs that relied on a particular label value.

#### Positional IMPACT masks

IMPACT takes its mask by position rather than by an assumed group name. Check configs that relied
on an implicit mask binding.

#### Reduction imports

Reference reductions under `konfai.data.reduction` (for example `konfai.data.reduction.Median`),
instead of the removed `konfai.predictor` aliases.

#### Output dataset name

Use `OutputDataset` instead of the removed `OutSameAsGroupDataset` alias.

#### Nested app inference classpath

Name a nested app stage `konfai_apps.transforms:KonfAIInference`; the bare-name loader shim is removed.

#### Repeated chain entries

Repeated chain entries use a YAML list or the occurrence form `Name#2`, not `Name/N`.

#### Python model classpaths

Python model classpaths use `konfai.models.python` or the relative model spelling; the pre-1.6
absolute paths no longer resolve.

#### Prediction preprocessing check

PREDICTION no longer compares its preprocessing chain with a training config beside the checkpoint.
Remove `check_training_transforms`; the caller must still use the preprocessing the model trained
with. Unread keys are reported, not silently treated as active settings.

#### Unified MCP app workflow

The MCP app workflow uses one `run_app` tool, whose outputs stay inside the session.

#### MCP memory figures

Clients must use the per-device memory figures instead of the removed aggregate `vram_gb`.

#### Studio transcript storage

Studio no longer adopts transcripts from the MCP workspace.

#### App job server installation

Install `konfai-apps[server]` to run the app job server.

#### SSIM extra removed

The unused `konfai[ssim]` extra is removed; KonfAI's built-in SSIM remains available.

### ✨ Features

- impact-reg: elastix, ConvexAdam and FireANTs share one IMPACT loss contract for feature models,
  layers, distances, weights, PCA, channel selection, sampling and Static/Jacobian modes. Unsupported
  combinations are refused before a run. All three engines support 2-D networks, masks and a seed.
- impact-reg: large-image registration uses a resampled global pass and tiled deformable passes,
  with a declared memory budget per card. `list`, `show`, `apply` and checked `--set` overrides
  expose the recipe; each rank records the plan it actually completed. ConvexAdam presets pin
  `itk-impact==0.1.6`, and the preset repository is pinned to a commit rather than following `main`.
- impact-reg: the elastix engine installs elastix-IMPACT 1.1.0, with the CUDA 13.0 binary when the
  installed torch is the one that binary was built against.
- Prediction patches can use `tile` or `resample`, bounded by `max_voxels` and the available host/GPU
  budgets. Resampled labels preserve thin structures, and OME-Zarr inputs can use their pyramid level.
  An output layer can also be written on its own grid without borrowing an input group's geometry.
- Compressed ITK inputs can serve regions from a decompressed copy made once per run. Raw and gzip
  NRRD inputs now have a region-read route too, so a streamable chain need not decode the whole image
  for every patch.
- Test-time flips visit distinct mirrors in turn rather than repeatedly drawing the same ones.

### 🐛 Bug Fixes

- Config binding refuses misspelled keys, invalid values and incompatible arguments with their paths.
  A failed workflow build leaves the original config unchanged; `--init` can still write the defaults
  resolved so far. Python API calls preserve the caller's file and restore the runtime environment.
- Training and RESUME preserve recorded seeds, splits and run state. Criteria use their declared
  metric/loss role; training without a loss is refused. Checkpoints with incompatible tensors or
  unreadable archives fail by name instead of producing a partial or unexplained load.
- GAN prediction runs through the generator alone. GAN-family default sub-networks belong to each
  model instance; constructing a second model no longer shares the first model's generator or
  discriminator. IMPACT TorchScript models are mapped to the device on which they execute.
- Patch resampling follows ITK's index conventions on permuted and oblique grids, and CUDA selects
  the same voxels as the host. Transform shapes, crop geometry, axis reductions, integer draws,
  mask handling and displacement-field units are corrected across the streamed routes.
- Storage backends preserve geometry and metadata, invalidate stale DICOM reads and bound scans.
  Truncated writes fail without publishing a partial output. Formats that would silently discard
  channels or spatial planes are refused, and multi-file outputs are published together.
- App inputs pair by case rather than incidental file order; run summaries name skipped inputs and
  written outputs. Fine-tuning refuses to overwrite user data, multi-rank writes that would lose
  cases are refused, and an out-of-memory exit remains distinguishable from other errors.
- MCP refreshes dataset inventories when a case's groups change, tolerates broken links and unreadable
  child directories, and preserves valid root OME-Zarr stores. Studio shows the server's saved state,
  rebuilds curves after reconnecting and reports job failures.
- Unsupported `torch_compile` environments fall back to ordinary execution. Runtime, CLI and sibling
  package fixes cover Windows as well as Linux and macOS; cancellation reaps spawned jobs.

### ⚡ Performance

- Ensemble prediction keeps checkpoints on the GPU when they fit and measures the batch beside
  them. It no longer unloads the weights solely to double the batch; existing memory fallbacks remain.
  Finalizing an ensemble slab also avoids an unnecessary copy that could trigger an OOM and CPU restart.
- In the constrained-VRAM five-fold synthesis comparison, two runs per side took 80.832 seconds
  before and 65.954 seconds after the residency change: **18.4% less wall time**. The five-fold
  MRSegmentator comparison reduced peak VRAM from 15.846 to 13.854 GiB and completed without an OOM.
  These are measured scenarios, not a general speedup guarantee.
- At a fixed batch size, resident and reloaded predictions match exactly, including geometry.
  Changing the batch shape can change floating-point results: the two synthesis cases measured a
  maximum difference below 0.889 HU and a mean absolute difference below 0.013 HU. The final
  MRSegmentator labels matched, while a small number of intermediate member labels differed.
  These numerical checks do not establish clinical equivalence.
- Value-transform chains reuse their first result, HDF5 datasets retain their chunk cache with the
  pooled file handle, and raw MetaImage/NIfTI reads use their mapped block. Whole multi-channel
  MetaImage/NRRD writes use the region writer. The affected paths retain the previous voxels and geometry.
- TTA traverses copies along the streamed axis and folds uncertainty one copy at a time; a whole-case
  route is used when it fits the declared budget. Lazy imports reduce CLI and MCP startup work.
- A prediction config without `batch_size` now measures its batch on the GPU (the default was 1);
  set `batch_size` to pin it.
- Performance gates now refuse missing memory evidence instead of omitting the check or writing `NaN`.
- The release timing series holds its 94 facts on the reference host. Against that host's v1.8.3
  baseline, the training-epoch benchmark takes 18 to 20% longer per epoch: since the split fix, the
  example trains on four of its five cases instead of three and validates on one instead of two.
  The per-step benchmark stays within 5% of the baseline.

### 📝 Documentation

- Reworked the user journeys, config guides, component references, examples and troubleshooting;
  added a glossary and clarified app packaging, registration and memory-planning contracts.
  Source links now point to actual code anchors.

## v1.8.6 (2026-09-23)

### 💥 Breaking changes

- The draw that crops a case to a stored mask at a random position is `PlacedMask`, no longer
  `konfai.data.augmentation.Mask`: a bare `Mask` names the transform alone.

### ✨ Features

- impact-reg: the FireANTs engine reads IMPACT features the way the elastix engine does, in one of two
  modes. `Jacobian` extracts them inside the loss at every optimiser step, as before. `Static` extracts
  them once per image and registers the feature volumes themselves: no network in the optimisation
  loop, far less device memory, and the only path a whole-image model such as anatomix can take. The
  extraction is tiled and blended with KonfAI's own patch grid, so a volume larger than the card still
  goes through, and `feature_multiple` rounds it up to the size a model accepts (anatomix wants a
  multiple of 16). `feature_chunk` compares the feature channels a few at a time, which is what lets
  two feature models share one card, and `pca` reduces each model's channels instead. Measured on ten
  PSMAReg pairs: 0.145 Dice unregistered, 0.743 with anatomix and MIND features in Static.
- impact-reg: `deformable_masked` keeps the masks for the centre of mass, the rigid and the affine
  stages but lets the deformable stage see the whole image. A tight or ragged mask hides the subject's
  outline, and the deformable stage cannot pull into place an end it does not see.
- predictor: the batch is measured on the GPU -- one patch, then two, then what the free memory holds
  -- instead of being declared ahead of time, and a case with free axes splits them evenly.
- ome-zarr: stores are written as NGFF 0.5 in a zarr v3 layout.
- studio: `compare` fills the pane that was clicked last.

### 🐛 Bug Fixes

- impact: the IMPACT models were handed their intensity statistics in the wrong order and nested,
  `[min, mean, max, std]` where itk-impact reads a flat `[min, max, mean, sigma]`. Every model that
  normalises from them -- the MRI TotalSegmentator models among them -- was normalising from the wrong
  two numbers.
- impact-reg: a Jacobian patch is sized by the receptive field it has to cover. The field of view the
  model repository publishes, `2^l+3`, holds for a segmenter's first layer and understates every layer
  after it; measured on TS/M730 the reach is 5, 11, 19 and 43 voxels for layers 1 to 4. A two-layer
  mask now asks for 11 voxels instead of 5.
- impact-reg: the ConvexAdam refinement smooths its control grid the way ConvexAdam does. The method
  averages the grid over a 3x3x3 window three times at every iteration -- that smoothing is what keeps
  the field regular while it moves, and it shapes the regulariser too. The filter could do it and no
  preset could ask for it, so the stage ran on an unsmoothed grid; `control_grid_smoothing` exposes it
  and defaults to the method's three passes.
- impact-reg: the elastix-IMPACT install knows a CUDA 13 torch. It only ever asked for the CUDA 12.8
  asset, so `pip install torch`'s current default -- a CUDA 13 build -- silently got the CPU binary and
  the IMPACT presets ran without a card. The installer now picks the asset that matches the CUDA torch
  was built against, checks the driver against that CUDA's own floor, and falls back to the CPU asset,
  saying so, when the release carries no such asset.
- impact-reg: elastix's own messages reach the log, and a GPU the engine cannot see is explained
  rather than reported as an absent CUDA.
- impact-reg: an empty fixed mask gives a zero field rather than a registration of the whole patch,
  background included; the mask sentinels take the form of the images they stand beside, OME-Zarr
  included; half precision is off on the CPU and an exact override cannot turn it back on; a previous
  elastix install is replaced instead of extracted over.
- predictor: a re-plan that tiles free axes keeps its blend window, and registration memory is freed
  between tiles.
- omezarr: a store's geometry is read in millimetres, and the unit is declared when one is written.
- reduction: `Std` folds a region the way it folds the whole volume.
- runtime: a single rank starts no process group.
- logging: one line per write and one prefix, so a run log reads.

### 📝 Documentation

- OME-Zarr: the `Direction` matrix travels in the attributes sidecar, and a store written without one
  reads back axis-aligned; `write_ome_zarr` names its keyword-only arguments.

## v1.8.5 (2026-09-14)

### 💥 Breaking changes

- The three app exceptions (`AppRepositoryError` among them) live in `konfai_apps` and no longer
  resolve under `konfai.utils.errors`. SlicerKonfAI carries the one-line import fix; ship it before
  this konfai reaches its users.
- A config naming a built-in model by the pre-1.6.0 absolute path is refused. Write
  `<kind>.<file>:<Class>` or `default|<Name>.yml`.

### ⚡ Performance

- Training on streamed patches with a statistic behind a stage that changes the values (a
  `Standardize` after a `Resample`, a `Clip('min', 'max')`) no longer loads every case whole: the
  statistic is measured once per case and copy at the warm-up and serves every epoch, and a store
  seed rides its own stage's plan, so a patch transform or a Save header never sees it. On a 60-case
  bench the epoch goes from 36.0 to 29.5 s; planning per redraw 7.0 to 2.1 s, startup 11.7 to 6.6 s.
- A free `Rotate` or `Scale` samples a region exactly where the whole volume lands, so their copies
  stream bit for bit; a training `Elastix` draws its grid on the header the chain lands on.
- The heap, the cache fill and the statistics scan are bounded and the cache sized as landed; one
  element size and one device out-of-memory answer serve PREDICTION and TRANSFORM.
- A streamed read's region record costs 17 us instead of 50, and a rotation settles its axis remap
  with the draw instead of on every window.
- Trainer: `cudnn_benchmark` and `torch_compile` knobs; a NaN loss stops the run instead of
  training on.

### ✨ Features

- The intensity augmentations medical imaging needs: `GaussianNoise`, `GaussianBlur` (with
  `in_plane`), `SimulateLowResolution`, `Gamma`, `ContrastAroundMean`; `Rotate(in_plane: true)` turns
  a 2.5D stack about its slice axis. Each declares the locality its values need, so the copies stream.
- impact-reg: `moments_init: none` for a pair the caller centred.

### 🐛 Bug Fixes

- `Crop` on a case read from a dataset kept the source origin on every route, and its inverse then
  dropped the geometry, so PREDICTION wrote `.npy` instead of `.mha`. The origin moves to the box's
  near corner, ITK's own rule, on a sheared direction too; `Padding` shifts the same way.
- `Resample` and an oblique `Canonical` with `interpolation` unset blended int64 (an `Argmax`
  output) and bool volumes into labels that were in no input; they take the nearest voxel, as
  `uint8` did.
- The dependency self-check failed on a correct install; the elastix probe runs under the loader
  path it needs; the DICOM plane cache charges no scope for what it filled.
- A prediction pipe stage behind a region stage is told where its block sits.

## v1.8.4 (2026-09-09)

### ✨ Features

- Python API: `konfai.train_model` and `konfai.predict_model` take any `torch.nn.Module` with a
  dataset root, the groups it reads, a loss and a patch; `konfai.import_bundle` and
  `konfai.export_bundle` read and write MONAI Bundles. Two examples: `BringYourModel` and
  `LargeImages` (a public ExaSPIM OME-Zarr store, streamed).
- Config: a chain (`transforms:`, `patch_transforms:`, criteria) can be written as a YAML list;
  a repeated class binds under occurrence keys (`Clip`, `Clip#2`). One scalar coercion applies on
  every binding path, typed containers, unions and tuples included.
- Apps: files declared at export (`--support-file DESTINATION=SOURCE`) travel with the bundle and
  are listed in `app.json`; an existing bundle is replaced file by file. Remote uploads stream
  (multipart, `requests-toolbelt`).
- A two-class CPU segmentation quickstart (`examples/Segmentation/TwoClasses`): four synthetic
  volumes, twenty epochs in about seven seconds, Dice 0.98 on the held-out case.
- RESUME restarts from an epoch-boundary cursor (`resume_latest.pt`, per-rank RNG and measure
  state); scheduler and AMP scaler state ride the checkpoint.
- `Predictor.checkpoint_cache_gib`: a bounded checkpoint cache (1 GiB by default) with
  memory-mapped loads for ensembles and folds.

### 🐛 Bug Fixes

- Checkpoint selection (`BEST`) and `ReduceLROnPlateau` score what each loss minimizes: a Dice
  reporting its coefficient summed with a cross-entropy kept the worst epoch.
- Prediction and evaluation keep two cases loaded whatever the batch size: the training-sized
  case buffer kept whole cases loaded, and a cohort's RAM grew by a case per case.
- Refusals where a run used to go wrong in silence: a TRAIN without an optimizer, a weightless or
  EMA-only checkpoint, a masked selection with an empty denominator, an unsigned Dice, a Trim on a
  padded patch, a 2.5D context on the region route.
- One DDP context over forward and backward, with deferred nested optimizer steps.
- Apps: honest cancellation and lease races on the server, bundles kept whole on repackaging,
  portable roles. MCP: validation reads an owned scratch copy beside the config, a failed spawn is
  cleaned up, a job's resolved config is recorded once, when it ends. Studio: bounded log feeds,
  lazy panels, browser tests.
- A model YAML named by a relative path is anchored to the config file that names it, on every
  entry point.

### ⚡ Performance

- TRANSFORM sizes regions by price for the first one and by what the last held for the next,
  decides LOAD from the store's read capability, and halves on a CUDA out-of-memory. ExaSPIM
  (513x1331x1775 uint16): 1G 24.5 to 18.8 s, 2G 17.5 to 11.2 s, 16G 7 to 5.5 s.
- `benchmarks/perf`: a benchmark series (startup, training step and epoch, prediction, evaluation,
  transform, tests), a committed baseline and `pixi run perf-check` as the release gate; the apps
  measured against the tools they wrap on the same input, torch and GPU (TotalSegmentator 1.8 to
  3.9x faster, MRSegmentator at five folds 1.2 to 1.7x, 2 to 5x less host RAM).
- Training examples default to autocast, `channels_last` on 2D and pinned memory.

### 📝 Documentation

- The site folds from 63 pages to 37; every old URL redirects to its new home.

### 👷 Build, CI, dependencies

- mypy in the pre-commit hook and in CI; representative lanes on pull requests, the full matrix on
  main; one torch thread per test worker (the suite 8x faster on 24 cores).

## v1.8.3 (2026-09-02)

### ✨ Features

- `konfai <COMMAND> --init` generates a resolved default config: the file is created when
  missing (seeded with its root key), every default is bound into it, and the command exits
  without running. The former `KONFAI_CONFIG_MODE` generation modes
  (`default`, `interactive`, `remove`) are gone; `Done` and `Import` remain.
- `konfai list {transforms,augmentations,criteria,reductions,models,blocks}` prints each
  component family as the exact YAML spelling plus a one-line doc; the same catalog is
  `konfai.list_components(kind)` in Python.
- `Model.pretrained_from` config entry: a fresh TRAIN seeds its model from another framework's
  checkpoint (MONAI, torchvision, nnU-Net) by building the reference from `builder` + `args`,
  loading `checkpoint` into it, and transferring weights in forward-execution order. The
  transfer fills every target tensor or raises.
- `Model.allow_head_resize` (default false): checkpoint loads now refuse shape mismatches with
  an error naming the tensor and both shapes; the opt-in warm-starts the overlapping slice for
  fine-tuning across a different head.
- Tracked `benchmarks/` harness behind the documented performance claims: `bench_streaming.py`
  reproduces the bounded-memory claim in one command, `bench_hotpaths.py` pins the framework
  hot paths; docs gained a "Benchmarks and protocol" page and the site publishes `llms.txt` /
  `llms-full.txt`.
- Transform authoring is a tiered contract: tier 0 is `__call__` alone (whole volume, nothing
  breaks), tier 1 is the `locality` class attribute (plus `halo`), tier 2 the streaming-aware
  method overrides; 25 method overrides collapsed into declarations.
- Storage backends are declarative: `AbstractFile` carries the per-backend facts as class
  attributes (`single_store`, `concurrent_write_safe`, `case_file_suffix`, `reads_remote`,
  `writes_pyramid`, `lists_case_entries`, `can_stream`) and `BACKENDS` is the one
  token-to-class registry; a new format is one module plus one entry.
- DICOM series stream first-class: `read_granularity` answers the plane, a budget-capped
  decoded-plane cache serves region reads, and a region no longer pays one full `dcmread` per
  touched slice.
- Elastix-based transforms stream: fields are held as the control lattice only and evaluated
  per region; masked `Standardize`/`Clip` are `GLOBAL_STAT` via masked dataset statistics.
- konfai-mcp: `fine_tune_app` restored as the one-call tier next to
  `import_app` + `run_resume(weights_only=True)`, proven by an end-to-end fine-tune test.

### 🐛 Bug Fixes

- Config binder: wrong-shaped YAML (a nested block or list where a scalar is taken) is refused
  with the dotted path instead of silently bound; an explicit `name: null` binds `None`, the
  disabled spelling, instead of reactivating the default.
- RESUME never re-splits: the seed every preparation draw comes from is recorded in
  `Statistics/<train_name>/Seed.txt` and read back on RESUME, so unseeded runs are reproducible
  by default.
- Evaluation persists per case (JSONL beside the metric JSON) and prediction skips cases whose
  outputs already exist (printed count, `--overwrite` recomputes), so both workflows resume
  after a mid-cohort failure.
- Honest exits: no checkpoint junk on restart/no-progress exits, crash saves are named
  `crash_*.pt` and never contend for best; TensorBoard is optional (no-op writer plus one
  warning naming the extra); one startup line names the resolved devices; no CUDA probe at
  import.
- Network/torch protocol: `state_dict()` honors the torch signature and returns the flat
  torch-native dict (checkpoint files on disk unchanged); `network_states()` is the KonfAI
  aggregate; `graph_parameters()` / `graph_apply()` carry the KonfAI traversals and torch's
  native `parameters`/`named_parameters`/`apply` are back; EMA pairs both sides with the same
  native traversal.
- Two distinct nested networks sharing a name are refused (the name is the checkpoint key);
  a shared object under several module names is visited once.
- Alias-based weight remapping is segment-aligned (`layer1` no longer claims `layer10.*`) and
  an alias shortfall raises a `ConfigError` naming the module.
- Criterion results are one typed contract (`CriterionResult`): losses, `(value, labels)`
  pairs and maps normalize through it, a non-tensor return is refused naming the criterion;
  mid-forward host syncs removed from the masked-loss family, Dice and TRE (deferred one-batch
  readout); FID, TripletLoss, MutualInformationLoss, L1LossRepresentation and WGP deleted in
  favor of classpath routes (torchmetrics/MONAI/torch); LPIPS scores every batch item instead
  of the first; FocalLoss `alpha=None` means uniform; PSNR and SSIM share the CT dynamic-range
  default 4095.
- Models: residual `Add` is a sequential fold (no stacked copy, ONNX `Add` nodes), attention
  uses `scaled_dot_product_attention`, the YAML registry gained the modern atoms (SiLU, Mish,
  ConstantPad, PixelShuffle, ...), GeneratorV3's head wiring fixed (it could never forward),
  `Gan()` no longer shares import-time default subnetworks.
- Data manager: destination groups with disagreeing patch counts are refused at `prepare()`
  naming case, groups and chains; one-pass DDP shards are balanced by patch load; the
  batch-size-1 evaluation path collates a view instead of a copy; `subset` and `validation`
  share one selector grammar (`~` exclusion, negative slice ends, mixed lists).
- Patching/reduction: sweep pricing keyed to the segment it prices; the REDUCE route probes
  the run's first fold and replays the stat pass's regions.
- API: `predict` model lists normalized, unspellable sweep trees refused.
- `konfai.data.transform.inference` moved to `konfai_apps.transforms`; the bare stage name
  `KonfAIInference` still resolves through the loader when konfai-apps is installed and
  refuses with the install hint otherwise.
- CutOUT `cutout_size` is a fraction of the extent per axis in `(0, 1]` (was an int voxel
  size); `c_prob` deleted.
- A declared `memory_budget` below 256 MiB warns: the stack cannot honor less.

### ⚡ Performance

- Residual junctions no longer materialize an N-tensor stack; attention runs through SDPA
  (measured max abs diff 7.15e-7 against the MONAI ViT parity pin).
- One-pass workflows batch a singleton as a view; deferred criterion values transfer once per
  device per step.
- Remote datasets pay no per-patch path-resolution round trips; H5 read-chunk caches and the
  DICOM plane cache take their slice of the declared budget.

### 👷 Build, CI, dependencies

- `lxml`, `requests` and `huggingface_hub` are no longer hard dependencies (stdlib XML and
  urllib; `huggingface_hub` moved to the `all` extra for the IMPACT criteria); the orphaned
  `fid` extra is gone; konfai-apps declares its own `requests` + `huggingface_hub`.
- One dev-dependency list, one mypy config, `py.typed` everywhere.
- CI: suites run under pytest-xdist with pip caching and CPU torch wheels on Linux; the five
  `apps/*` bundle suites run in CI; publish uploads recover from partial runs
  (`skip-existing`); the studio wheel's built front is verified.
- konfai-mcp pins `konfai==` / `konfai-apps==` at its scm version like konfai-apps does.
- New docs job builds the Sphinx site with `-W` on every docs/core change; docs deps unified
  on `docs/requirements.txt`.

### 💥 Breaking changes

- **Python callers of `Network` checkpoints**: `Network.state_dict()` now returns the
  torch-native flat dict; build/unpack KonfAI checkpoints through `network_states()`.
  Checkpoint files on disk are unchanged; RESUME/PREDICTION read them as before.
  `parameters(pretrained)` / custom `apply()` are now `graph_parameters(pretrained=...)` /
  `graph_apply()`.
- **Checkpoint loads refuse shape mismatches by default**: set `Model.allow_head_resize: true`
  to restore the warm-start overlap copy.
- **`CutOUT.cutout_size`** is now a fraction in `(0, 1]` per axis; `c_prob` is gone.
- **Deleted criteria**: `FID`, `TripletLoss`, `MutualInformationLoss`, `L1LossRepresentation`,
  `WGP`. Classpath replacements: `torchmetrics.image.fid:FrechetInceptionDistance`,
  `torch:nn:TripletMarginLoss`, `monai.losses:GlobalMutualInformationLoss`.
- **SSIM's default `dynamic_range` moved 4024 to 4095** (the shared CT constant): default-config
  SSIM numbers shift on the order of 1e-3.
- **`Dice` (soft route) and `TRE` return `(loss, LabelledValues)`** instead of `(loss, dict)`:
  an out-of-tree caller reading `[1]` as a dict must materialize it.
- **Config generation modes removed**: `KONFAI_CONFIG_MODE=default|interactive|remove` no
  longer exist; use `konfai <COMMAND> --init`.
- **`validation` given a Python `int`** (`DataTrain(validation=1)`) now selects that position
  instead of refusing. A config binds a bare number as a share in TRAIN (`validation: 1` is
  refused) and as a case name in EVALUATION; positions are written as a list, `validation: [1]`.
- **`TrainSubset` deleted**: it was an identity subclass; spell `Subset`.
- **Python 3.11 or later** is required (`requires-python` was `>=3.10`).
- **OME-Zarr displacement fields written by KonfAI 1.8.2 or earlier are refused**: their component
  axis is typed but declares no component order. Rewrite them from their source transform.
- **`konfai` package private re-exports removed**: the nine package `__init__`s no longer
  re-export single-underscore names; import from the defining submodule.

## v1.8.2 (2026-08-31)

The streaming engine now prices its reads on the block the store actually decodes, a dataset root
can sit on object storage, and the nine largest modules are packages, one module per responsibility
(`data/transform`, `data/patching`, `data/data_manager`, `data/augmentation`, `utils/dataset`,
`utils/runtime`, `network/network`, `metric/measure`, `predictor`). Every public name is re-exported
from its package, so published configs and `konfai.*` imports keep resolving, and the split changes
no value.

### ✨ Features

- **transform**: a stored displacement field streams: a region reads the window it needs off the
  store instead of decoding every voxel of every member, and the plan prices those reads
- **evaluator**: a halo metric's patches stream under the memory budget
- **predictor**: PREDICTION warns at checkpoint load when an input group is preprocessed unlike
  training (`check_training_transforms`), for a checkpoint whose resolved config is within reach
- **patching**: a sweep that cannot hold its read-ahead gives the read-ahead up and runs serial
  before refusing, and a channel-folding chain streams its write
- **data**: a dataset root reads from object storage (any fsspec-routed scheme), and remote
  OME-Zarr roots keep working under ngff-zarr 0.44 and later
- **network**: a graph lays itself out channels-last on request

### 🐛 Bug Fixes

- **budget**: the plan prices reads on the block the store decodes (zarr and HDF5 chunks, a
  memmap's band), charges what the process already holds, and prices the device's region ceiling
  like every other block; a sweep is cut on the store's own blocks
- **geometry**: a displacement is bounded by where it reaches, so a warp's read window always
  includes the identity
- **impact-reg**: a FireANTs/elastix mask restricts the IMPACT feature metric instead of feeding
  it, MIND receives the four statistics it was traced against, and the masked state is an explicit
  contract between the engine and the loss, never inferred from channel widths
- **runtime**: gloo pins to the loopback on a single-node world, and each platform is asked only
  for what it has
- **omezarr**: a stepped selection the chunked read cannot serve is refused with the reason, and a
  store's chunks are keyed by one spelling of its path
- **predictor**: the blend gets a window on every patch axis
- **data**: `pin_memory` reaches the batch it is meant to pin
- **api**: `evaluate` scores the stored values when it declares no chain

### ⚡ Performance

- **transform**: a sweep overlaps its read, its chain and its write, and the resampler is handed
  its grid, one cast and one copy
- **trainer**: fewer DDP syncs, a fused EMA, a threaded checkpoint, and the optimizer step fuses
  where the graph runs on CUDA
- **metric**: Dice comes from one confusion matrix, SSIM runs in torch
- **predictor**: an ensemble folds in place
- **config**: a run resolves against one tree and each case is built once

### ♻️ Refactoring

- the nine monolithic modules split into packages; a bare reduction name (`Median`) and
  `OutSameAsGroupDataset` keep resolving for published configs, and the backends stay
  addressable as `Dataset.<Backend>`

## v1.8.1 (2026-08-19)

TRANSFORM, the dataset-preparation workflow, is the bulk of this release: the plan reads no voxel,
more stages stream, the memory budget is right in a container and on a cluster, and one failing case
no longer stops a run. Two things a run already wrote come out differently, see the behaviour changes.

### ✨ Features

- **transform**: the chain runs on the rank's device (`--gpu`), in taller slabs than on a CPU, and
  writes the same bytes; a nested `KonfAIInference` runs there too
- **augmentation**: free rotations, scales, noise and cutouts stream, so an `Expand` copy that draws
  them no longer takes the whole-volume path
- **transform**: `Mask` and `Padding` stream, on the reader's regions and on the writer's slabs alike
- **transform**: `Transform.working_multiple` declares what a stage allocates beyond its input and
  output (`Resample` 3, `Gradient` 8, `Dilate` 3); the plan sizes the whole-volume fallback with it
- **reduction**: the plan prices the reads of a `Reduce` whose members sit on a store that cannot
  serve a bounded region
- **transform**: `outputs.json` names the path on disk beside the dataset root, and Studio shows one
  Browse per chain of a transform run
- **mcp**: transform runs steer GPUs, a finished job carries its `outputs`, and `read_dataset_file`
  summarises an ITK transform HDF5
- **apps**: batch size as a first-class fine-tune knob (`--set`, `install_fine_tune`)
- **transform**: a `Resample` on an intensity chain may declare `precision: fast`, a float32
  coordinate walk over half the bytes; `exact` (float64, the default) stays bit-identical to
  `sitk.Resample`, and any other chain is refused with the reason
- **config**: the binder reads a file strictly. `strict_config(root)` records, per level, what the
  file holds against what the binder read, and reports the difference by path with the keys read
  at that level and the closest one. TRANSFORM refuses; TRAIN, PREDICTION and EVALUATION warn

### 🐛 Bug Fixes

- **transform**: the plan prices the route on what the chain reads: a destination that does not
  exist yet is not a read, so h5 to mha and h5 to omezarr stream instead of loading
- **transform**: `Crop` keeps the last row of foreground on every axis. The scan reports the last
  foreground INDEX and the box carries the margin after it, so converting one into the other left
  the far margin one voxel too large and the crop stopped short of that row
- **transform**: `Crop` finds its box by a bounded quantile scan (exactly `numpy.quantile`) instead
  of holding the volume, and the plan reads no voxel for a global statistic: the rank reads it at
  first access, a LOAD case on the volume it holds
- **transform**: a case's copies do not depend on its position in the run, and `Noise` draws its
  field from the copy's own seed
- **transform**: a failing case does not stop the rank's shard; the rank finishes, lists the failures
  and exits non-zero (`on_fallback: error` goes through the same channel)
- **transform**: the ranks run without a process group: no port, no rendezvous, no `scontrol`
- **transform**: an interrupt aborts the stream and leaves no `.tmp` behind
- **runtime**: the auto budget reads the process's own cgroup (not the mount root), subtracts the
  memory it holds and not the page cache, honours a SLURM grant, and reads `--mem=0` as the whole node
- **runtime**: shards are balanced by bytes, and an inline run puts the caller's RNG (CPU and CUDA)
  and cudnn flags back
- **runtime**: the per-rank thread share bounds ITK's pool as well as torch's, and counts as applied
  only once it is. The two take that share differently: torch's is capped at 12 (past memory-bus
  saturation its intraop pool only adds contention), ITK's takes it whole, because its resampler
  keeps scaling with it (one fold region: 10.98 s at 1 thread, 1.11 s at 12, 0.65 s at 24). Capping
  ITK at torch's number left a third of a 24-core node idle: 15 s on a measured fold
- **dataset**: a dead writer's debris is told apart portably (`psutil.pid_exists`), Windows included
- **dataset**: a streamed `.mha` writes MetaIO's `TransformMatrix`, which is the TRANSPOSE of
  ITK's `Direction`: a non-symmetric orientation used to read back mirrored
- **dataset**: an entry whose writer was killed between moving the old version aside and
  publishing the new one is served again. The previous, complete version survived under the
  `<name>.replaced-<pid>` backup that every listing hides, so the output was preserved and not
  served, which reads as data loss. A single backup from a writer that no longer runs is put back
  (h5, MetaImage/NIfTI and OME-Zarr alike) with a warning saying which write to run again; a live
  writer's backup is still left alone
- **dataset**: an h5 replace keeps the old entry until the new one is in place; a streamed transform
  entry lands under the `.h5` name; an entry whose attributes fail is not left behind; one staging
  marker for every backend's temporary; the reader's own `ITK_*` keys do not travel with the volume
- **cli**: `--plan` takes explicit flags, shards the way the run will, and takes back the entry and
  the store its probe created
- **omezarr**: each scale factor shrinks the level above it, as the docs said (`[2, 2]` gives three
  levels at 1, 1/2, 1/4)
- **omezarr**: a coarser level reads its own geometry. The sidecar describes the level the writer
  was handed, so taken at its word on level 1 it put level 0's spacing and origin on level 1's
  voxels: a volume read at `@1` came back four times too small in world coordinates
- **reduction**: `Median` selects the middle with a network of element-wise min/max up to five
  members instead of sorting the stack, and charges what that route holds. Same values to the
  bit (`torch.quantile` is the reference), a fraction of the time (three members: 7.20 to
  0.45 ms on CUDA, 55 to 26 ms on the host) and a third of the working set, so the planner
  cuts taller slabs for the same budget. A `Reduction` may now answer `working_multiple_for`
  per cohort size; the class attribute stays the contract and the worst case
- **transform**: a bare stage name past the `Expand` marker is the draw (`Flip`, `Mask`, `Permute`,
  `Foreign` exist as both); the qualified spelling still forces either
- **transform**: the working set counts what the widest stage allocates; a `Save` cache the run
  sweeps is priced as a bounded source; the plan says own pass for the last copy of a case; the
  slab-height note names only the chains it applies to
- **data**: a case present in two roots is read from the first, and a warning says so
- **augmentation**: a singleton axis sits at 0 in the affine sampler, as `affine_grid` places it
- **api**: a workflow releases its h5 read handles on return
- **network**: a criterion is moved onto the output's device before it is called
- **studio**: a fresh workspace tree, and a job launch brings its run forward
- **mcp**: `Transform.yml` is exempt from the model lint
- **predictor**: a built-in reduction (`Mean`, `Median`, `Concat`) binds from its own block like a
  custom one; the `Mean:` block a resolved config carries was read by nothing

### ⚡ Performance

- **transform**: taller slabs when the chain runs on a GPU (500³ `Clip` 3.4 to 2.6 s)
- **transform**: a streamed `Resample` walks its coordinates on the rank's device, out of core and
  slabbed under the machine's budget: a three-specimen ExaSPIM template round folds in 127 s where
  the host baseline did not finish in 1 h 47, at 4.5 GiB of VRAM, and the same bytes every run
- **transform**: on a host with no GPU that `Resample` goes through ITK's own resampler, 27 ns per
  voxel against the host walk's 326: the full CPU fold of the same round, 2005 s to 892 s
- **runtime**: ITK's pool takes the rank's whole share instead of torch's cap: on a 24-core node
  the resample of a measured fold goes 61.1 s to 46.6 s, the round 104 s to 97 s
- **omezarr**: a pyramid appended to a streamed store no longer rewrites level 0, the coarser
  levels are derived from it lazily (that round's update pass 103 s to 53 s, the 4.9 GB template's
  level 1 53 s to 4 s), and a store is created empty for zarr to fill (2.3 s where the rechunk took 14.4)
- **reduction**: a fold runs on the rank's device, `Vote` counts along the case axis (2 s per 512³
  where the pass it replaces took 31 s) and `Median` reads the middle off a sort (1.5-2x on CPU,
  3.5x on CUDA); the folds a statistics pass computed are kept for the write pass when they fit
- **transform**: a case is planned without listing the whole output directory
- **dataset**: a volume's statistics come from one block walk, folded in cache-sized pieces, and a
  `.npy` entry answers its shape from the header instead of reading the array
- **cli**: `import konfai` 0.9 to 0.08 s, `konfai --help` 2.9 to 0.3 s: torch, dicom and ome-zarr
  load on first use

### ♻️ Refactoring

- **data**: `CaseMaterializer` (`konfai/data/materialize.py`) is the TRANSFORM engine, out of
  `DatasetManager`; one `RegionWriter` for the three engines; one `WorkItem` for the plan, the
  shards and the run; the report is assembled from per-block helpers
- **utils**: the memory budget lives in `konfai.utils.budget`; `State` in `konfai.utils`, importable
  without torch
- **data**: `DataSources` holds what the four workflow datasets share (the roots, the case names
  common to every group, one manager per destination group and case, the resolved budget); `Data`
  adds the batch-loading mechanics and `DataTransform` builds on `DataSources` alone, so it no
  longer forwards eleven loader parameters it never used. The managers and case names are public
  on the base, which is what `Transformer` now reads

### ⚠️ Behaviour changes

- **An `Expand` copy is a different volume than before.** A copy's draws are keyed by the case name,
  not by its index in the run, and `Noise` derives its field from the voxel position and the copy's
  seed. Same config, same seed: the copies written by this version are not the ones an earlier version
  wrote. **An `Expand` output partly written before this version and resumed after it mixes the two
  rules**: the cases already on disk keep the old draws, the resumed ones get the new. Run those
  outputs once with `--overwrite`.
- **A `Median` reduction plans differently, in both directions.** Its working set is now what its
  route holds rather than one flat number: 1.0 of the cohort at three members and 1.5 at two or
  five, where it was 2.0, so those fold in taller slabs than before; but 2.5 at four members and 4.0
  past five, so a cohort of six that streamed within a few percent of the budget may now be refused
  (a reduction has no whole-volume path). The plan says which it is.
- **A failing case does not stop the run.** The rank finishes its shard and exits non-zero with the
  list; a caller that relied on the first failure raising mid-run reads the list instead.
- **The auto memory budget is larger on a host that has streamed a cohort** and smaller under a
  SLURM grant that no cgroup enforces; the plan's header names which bound won.
- **A `Crop` output is one voxel wider per axis than every earlier version wrote.** The box kept
  the last foreground index as the far margin, so the crop stopped one row short and dropped that
  row on each axis. Same config, same data: the volume this version writes is not the one an
  earlier version wrote, and an output partly written before and resumed after mixes the two.
  Run those outputs once with `--overwrite`, and re-derive anything (a model, a metric) that was
  trained or measured on a cropped dataset if the missing row mattered.
- **A streamed `.mha` written by an earlier version can carry mirrored geometry.** The streamed
  writer wrote the `Direction` where MetaIO expects its transpose, so an entry whose orientation
  is not symmetric (an oblique acquisition, an axis-permuting direction) reads back mirrored.
  Entries written whole are unaffected, as are symmetric orientations (an axis-aligned volume).
  Compare the stored `TransformMatrix` against the source's `Direction`, and rewrite the affected
  entries with this version.
- **The written geometry sidecar no longer carries `ITK_*` keys** the reader had added; a consumer
  that read them from a KonfAI output finds them absent.
- **A `Config.yml`, `Prediction.yml` or `Evaluation.yml` carrying a key nothing reads now warns**
  at build, naming the key by path. Files written back by earlier versions carry a few
  (`Patch.mask`, `Model.<name>.yaml_str`, `schedulers.<name>.verbose`, `is_input` under an
  evaluation group): remove them; the run is otherwise unchanged. A `Transform.yml` refuses them, as
  it already refused a typo'd structural key, and the check now covers a `Reduce` operator's own
  parameters and a wrapped foreign class's.

## v1.8.0 (2026-08-07)

### 💥 Breaking changes

Three, and each one names what to change.

- **One `Resample`, and no other spelling.** `ResampleToResolution`, `ResampleToShape`,
  `ResampleToReference`, `ResampleTransform` and `Warp` are gone: five names for one stage. A config
  now names `Resample` and says which grid it targets (`spacing`, `shape` or `reference`) and which
  map it goes through (`field`, `transforms`). So `ResampleToResolution: {spacing: [...]}` becomes
  `Resample: {spacing: [...]}`, and `Warp: {field: ...}` becomes `Resample: {field: ...}`. Two
  `Resample` stages in one chain spell the second module-qualified,
  `konfai.data.transform:Resample`. The Hugging Face bundle configs move with the `konfai` version
  they pin, so a published app keeps working.
- **A field carries no recorded bound.** `DISPLACEMENT_BOUND_ATTRIBUTE`, `displacement_bound` and
  `MaxDisplacement` are removed from `konfai.utils.ome_zarr`. A store that still carries the
  attribute is read fine; the value is ignored. The run now sizes each region's pull from the field
  values it actually reads, and the plan says it prices those reads as a zero field.
- **A backend token is not an extension, and `h5py` is no longer optional for it.** `:itktransform`
  writes `<group>.h5`, so nothing on disk is ever named `.itktransform`; validating a spec against
  the extension list used to reject the format the write side had just produced, which meant a run
  could write a transform it could not read back. Backend tokens live in
  `SUPPORTED_BACKEND_FORMATS` now, and a `path[:flag]:format` spec is checked against the union.
  The backend also stops degrading in silence when `h5py` is missing: it used to hold the whole
  field in float64, so peak memory turned on whether an optional import had succeeded. Install
  `konfai[hdf5]`.

### ✨ Features

- **transform**: resample a case onto the grid of a declared reference
- **data**: cubic interpolation for `Resample`, beside nearest and linear
- **impact-reg**: a preset declares only its field; the moved image and the ensemble are derived
- **transform**: compose the grid change and the warp into one pass
- **data**: give a chain a per-component statistic
- **studio**: show a transform run, and point Browse at the data rather than its log
- **mcp**: let an agent plan and run a transform, and read the table for what it accepts
- **transform**: a fifth workflow that reads a dataset, applies a chain, and writes it
- **transform**: give a reference resample an `interpolation`, as the warped path already had
- **data**: Vote, the reduction operator that folds segmentations without inventing a label
- **data**: declare an OME-Zarr pyramid from a Write
- **impact-reg**: seed the rigid from the centre of mass, not only the frame
- **studio**: bundle icons through the app interface, and a way to stop Studio (#75)
- **examples**: a Transform example: a template folded out of a cohort, and drawn copies of a case

### 🐛 Bug Fixes

- **transform**: sample a label map by nearest on the warped path too, instead of blending labels
- **api**: spell numpy scalars into the config tree, and copy a caller's config file rather than rewriting it
- **data**: a text transform and a stepped region read reach the backend that serves them
- **data**: the backend rewrite lands on `.h5`, and `Std` prices the buffers it allocates
- **impact-reg**: order cases numerically past P999, and refuse an output name that collides with the derived one
- **cli**: the `--gpu` help shows the space-separated form argparse accepts, not `0,1,2`
- **transform**: build the resample grid on the volume's device, so a GPU-resident case does not raise
- **data**: cap an OME-Zarr chunk instead of taking the writer's whole trailing plane
- **data**: keep the store's chunking when a Write appends pyramid levels
- **data**: refuse a statistic after a Reduce that an earlier post stage invalidates
- **data**: budget a reduction for what its operator allocates over the buffer it holds
- **data**: refuse a geometry key `grid: strict` cannot compare, instead of skipping it
- **data**: stop a chained sweep at the first failure, so the recorded reason is the cause
- **data**: record the landed state only for a plan that holds
- **data**: restore the CUDA generators a draw's seeding touched
- **transform**: name the argument the stage actually takes in a field refusal
- **transform**: count a chain's Reduce markers where its Expand markers were already counted
- **konfai-mcp**: require the konfai that has the module it imports at load
- **studio**: refuse /api/quit when a proxy header arrives and the peer cannot be trusted
- **examples**: install scikit-image where SSIM is evaluated, and ask for a GPU that exists
- **transform**: plan a resampled case on the grid it lands on
- **transform**: refuse a stage key that names something not a class
- **transform**: print the plan's reduction and dropped lines once
- **transform**: give refusals their true remedy and name
- **transform**: hold on_fallback error at run time too
- **transform**: refuse unknown roots and typo'd stage arguments
- **mcp**: name the launcher from the normalized workflow, and plan a transform first
- **mcp**: offer the workflow a session actually wrote, not the one the stage table names
- **data**: refuse two chains that name the same destination group
- **studio**: actually carry a transform's data directory to the panel
- **mcp**: guard plan_transform's config from a child that never returns
- **transform**: report the dtype the plan probed with, not a constant beside it
- **transform**: refuse two chains that share an intermediate Save
- **budget**: size the transform plan against the node's ranks, not the cluster's
- **patching**: drop a recorded sweep failure when the Save boundary flips
- **budget**: split a node-scoped auto budget across the node's ranks, not the cluster's
- **transform**: let a WHOLE_VOLUME declaration say why, and make the resample use it
- **data**: make a read plan's pull maps picklable, so a plan can cross the spawn
- **data**: bind a group's chain once, however often prepare is called
- **metric**: let Dice and FocalLoss take the integer label map a segmentation target is
- **transform**: refuse a Reduce grid policy that names no reference case
- **omezarr**: publish derived levels by rename, so the original is never the gap
- **transform**: ask a field store for its groups by the name Dataset exposes
- **dataset**: record a long array whole instead of NumPy's elided print
- **config**: refuse a nested block where a value is expected, instead of binding its repr
- **dataset**: normalize an attribute's value at construction, not only on assignment
- **data**: sweep a chain's pending Saves before serving a region, not after failing on one

### ⚡ Performance

- **data**: chunk a store on the region shape its writer declares
- **runtime**: run a single rank in this process instead of a child (#76)

### ♻️ Refactoring

- one home for what was written several times: the region-kind set, the statistics-seed rule, the entry resolver, the plan's verdict cascade, the workflow launcher and the CLI builders

- **data**: share the fallback constants and the Welford kernel
- **data**: move the reduction operators out of the predictor, into one shared vocabulary
- **data**: give the resolved memory budget a type that knows its own scope
- **data**: name what patching shares with the transform workflow, instead of reaching into privates
- **transform**: state each sampling rule once, over the two gathers that share the one arithmetic
- **ci**: pin every action to a commit SHA, and take the release notes from the committed changelog

### ⚠️ Behaviour changes

Beyond the renames above, the following answer differently for a config that was not touched.
Several are new refusals: what they refuse was being done before, silently and wrongly.

- **`reduction: Median` returns a different number on an even count.** `torch.median` hands back the
  lower of the two middle values, which over two tensors is the element-wise minimum; it now averages
  the middle pair as `numpy.median` does. A 2-model ensemble or a 2-draw TTA that reduced to `1.0`
  over `[1.0, 3.0]` now reduces to `2.0`. On an odd count the two agree.
- **`Mean` and `Median` widen an integer input to float32**, including the single-tensor path that
  previously returned the tensor untouched. Rounding an average back onto an integer grid is a wrong
  number, not a narrower one, but a `uint8` prediction output now lands as float32, four times the
  bytes on disk, and a downstream stage sees the wider dtype.
- Together those two make **`Median` the wrong operator for a label map**: it can answer with a
  label that was in no input (over 1 and 5 it gives 3), and over exactly two cases it *is* `Mean`.
  Fold segmentations with the new **`Vote`**, which picks the label the most cases agree on and
  keeps the dtype.
- **A whole-volume statistic after a `Reduce` is refused when an earlier post stage changes the
  values.** The stat pass measures the fold, so `[Reduce, Clip, Normalize]` normalised by the
  *unclipped* statistic and wrote a volume its own header did not describe. The per-case planner
  already refused this; the reduction now does too. Split the chain at the value-changing stage.
- **Two source groups may no longer declare the same destination group name.** The name is the key
  everything downstream indexes by, so the second chain used to be built and then silently dropped;
  it is now refused when the dataset is prepared, in every workflow. Give the chains distinct names
  and say `group:` on each `Write` to store both under one group.
- **A `uint8` label map resampled through a `field` now takes the nearest voxel.** The warped path
  consulted no interpolation rule, so it blended labels and truncated: over a source holding
  `{0, 100}` it returned 29, 79 and 99. Anything stored as another integer dtype needs
  `interpolation: nearest` spelled out, since a dtype cannot tell a label map from a CT.
- **A chain declaring two `Reduce` markers is refused at parse time**, naming the cardinality
  marker, where the second one used to fall past the split and be reported as an ordinary stage
  reading across space.
- **`grid: strict` refuses a geometry key no header records**, rather than skipping the comparison
  it promised. A missing `Direction` is a flip that shows in neither extent nor spacing. Use
  `grid: shape_only` for a cohort that means to fold on extent alone.
- **New OME-Zarr stores are chunked to a size a reader can open.** A streamed writer declaring the
  whole trailing plane produced a chunk of a gigabyte at 2048², past what zarr holds in one buffer
  at 4096². Existing stores keep their own chunking; zarr is self-describing.

## v1.7.0 (2026-07-29)

### ✨ Features

- **studio**: a truthful, guided chat over konfai-mcp
- **mcp**: restore app execution and harden the job runtime
- **py**: sweep the axis whose reassembly window is smallest
- **omezarr**: let an output declare what it writes, fields included
- **py**: select the most central patch when no combine is declared
- **py**: add Trim, a selection combine that keeps the most central patch
- **impact-reg**: accept a displacement field written as an OME-Zarr store
- **omezarr**: store a displacement field as an RFC-5 vector field
- **apps**: port the median ensemble reduction
- **apps**: compile a masked / TTA synthesis bundle to a program
- **apps**: export a multi-model ensemble to a program.json
- **apps**: export a bundle to onnx + manifest
- **export**: fold pointwise transforms into the onnx graph
- **studio**: React chat, NiiVue viewer, live feed, leaderboard, deploy
- **studio**: FastAPI BFF and pluggable agent brains
- **mcp**: studio-driving tools and run published apps as experiments
- **apps**: tunables, session-root runs, and download_bundle
- **core**: live training control and on-demand validation for the Studio feed
- **apps**: honour tunables on the remote path via a per-op option contract
- **network**: error on a named in_branch no module has produced
- **apps**: IMPACT tuning priors + full FireANTs feature distances
- **core**: run a weightless model with no checkpoint
- **mcp**: scaffold a parameter-refine loop for app reuse
- **apps**: fine-tune --set overrides and per-parameter descriptions
- **predict**: say when a case is not window-bounded
- **data**: materialize an unsatisfied Save by a streamed sweep
- **predict**: stream the linear resample inverse by default
- **predict**: stream a SLAB before-reduction transform per slab
- **data**: stream Mask slab by slab in the finalize chain
- **train**: size free patch axes for training through a shared helper
- **predict**: size a free patch axis to the model's valid input multiple
- **network**: read the model's input divisor from its downsampling graph
- **predict**: stream TTA through a slab-synchronized reduce
- **data**: declare slab-local side writes and stream InferenceStack
- **data**: add SlabAligner to merge per-copy slab streams
- **data**: interleave prediction TTA patches along the slab axis
- **data**: a missing memory_budget means auto
- **eval**: stream the SaveMap error maps under a memory budget
- **predict**: reserve the accumulation footprint in the shrink budget
- **train**: shrink free patch axes and restart training on CUDA OOM
- **predict**: shrink free patch axes and restart on CUDA OOM
- **predict**: VRAM shrink-step kernel for the OOM restart loop
- **eval**: memory-bounded evaluation from reducible metric partials
- **data**: per-axis free patch axes and rich overlap specs
- **predict**: stream geometry-inverse finalize chains to the write
- **data**: compose region stages and schedule slabs through them
- **data**: add the write mirror of the patch-streaming contracts
- **predict**: stream prediction outputs slab by slab
- **data**: add region-write streams to the dataset backends

### 🐛 Bug Fixes

- **mcp**: close a stdin that devnull could not replace
- close the CodeRabbit findings on the review branch
- **runtime**: fold the console mirror's bar frames off a terminal
- **evaluator**: use the run's device, and rank PSNR/SSIM as maxima
- **dataset**: make an entry visible across objects and processes
- **py**: keep an off-axis sweep off the streamed write path
- **omezarr**: let ngff-zarr write the streaming-store metadata
- **py**: no combine when nothing is tiled
- **py**: keep a patch whole when Trim has no central band to keep
- **impact-reg**: clear the Moved stem in the ensemble path too
- **deps**: relock ngff-zarr for the RFC-5 constraint
- **impact-reg**: refuse an image store as a field, and leave one output per stem
- **impact-reg**: re-read a store copied over one already read
- **impact-reg**: round-trip the displacement-field Direction through OME-Zarr
- **omezarr**: guard RFC-5 writes on zarr v3 and cover Direction
- **apps**: type-narrow the export paths and guard nested ensembles
- Windows signal guard and the CodeRabbit review findings
- **mcp**: fresh YAML per call and survive an unreadable subdirectory
- **apps**: reject an empty override name at validation
- **runtime**: harden log cleanup against symlinks and train_name traversal
- **metric**: keep the feature loss finite when no voxel is scored
- **config**: bind Optional[Literal] as a literal, not an object
- **data**: skip a crashed writer's temporary in the full sitk read too
- **data**: keep a heavy KonfAIInference nested run within VRAM
- **data**: keep the free-axis overlap default after an OOM re-plan
- **data**: skip a crashed writer's temporary in the sitk path resolver
- **network**: schedule criteria on the owning network's iteration counter
- **runtime,dataset**: keep run logs across overwrite, header-only get_infos
- **mcp**: register the real device reservation for app jobs
- **metric,config**: follow the input device in FID, skip typing-only union origins
- **pretrained**: refuse a tied buffer, not only a tied parameter
- **dataset**: normalize the rebased path to forward slashes on every OS
- **pretrained**: refuse a weight-tied target instead of mis-loading it
- **dataset**: keep an OME-Zarr entry recoverable while it is replaced
- **dataset**: match Attribute stack keys exactly, not by prefix
- **predict**: write an h5 prediction output as a file, not a hidden dotfile
- **data**: keep the train/val split disjoint on the worker and re-plan paths
- **metric**: apply every PerceptualLoss loss to the target
- **metric**: run LPIPS and IMPACTReg on the input device, not a fixed GPU 0
- **network**: validate nested-network losses against the root graph
- **predict**: log prediction measures rank-locally
- **train**: seed the train/validation split so RESUME keeps it
- **data**: keep augmentations diverse across epochs and split loaders
- **metric**: make FID runnable and Accuracy per-batch
- **transform**: resample through SimpleITK so geometry is honoured
- **network**: resume a nested network's optimizer under its dotted key
- **config**: keep a union value's type over lossy coercion
- **mcp**: make trial labels round-trip and reach every launcher
- **apps**: make the local-ref contract hold end to end
- **mcp**: identify an app trial by its label, not the shared RUN dir
- **apps**: honour the engine contracts the annotations promise
- **apps**: resolve model constraints from a package classpath, not only a bundled .py
- **core**: make the weightless path fail-closed in ModelComposite
- **apps**: address review on the moved IMPACT-Reg engines
- **apps**: survive a broken symlink when resolving an app on Windows (#58)
- **data**: flatten nested composite transforms before serializing
- **train**: extract image layers once per model, not per network
- **predict**: give a forward orientation the volume extent, not the slab
- **network**: count AvgPool and seed nested blocks from all inputs
- **network**: see strides inside opaque leaves; align 2D factors
- **data**: split the auto eval budget across local ranks
- **data**: round each case's free patch axis to the model multiple
- **data**: make stream finalize single-shot; address review findings
- **predict**: harden the sweep and the TTA gate, share their duplicated paths
- **data**: give every stream its own temporary and unlock pooled h5 reads
- **data**: keep a streamed entry invisible until it finalizes
- **data**: resolve free patch axes in the accumulator and blend window
- **predict**: budget the slide and in-flight blocks in the VRAM gate
- **predict**: harden streamed-TTA edge cases
- **predict**: measure each restart attempt against its own CUDA peak
- **data**: widen the resample source window to the nearest-picked voxel

### ⚡ Performance

- **apps**: stop revalidating the whole HF cache before every app job
- **omezarr**: keep a resident array out of the ngff disk cache
- **py**: normalise the patch blend per share, not by an accumulated weight
- **dicom**: memoise the per-series header scan
- **predict**: one worth rule for every case, not only TTA
- **predict**: keep a memory-light TTA case off the streamed reduce
- **data**: stream on a single window, not a double-length buffer
- **data**: cache chunked reads on the h5 and zarr paths
- **data**: slide the streaming window instead of ringing it
- **predict**: overlap disk writes with the prediction loop
- **data**: reuse blend staging and ring the streaming window
- **eval**: stream evaluation data instead of caching the dataset

### ♻️ Refactoring

- **py**: emit the patch grid with the sweep axis outermost
- **py**: make the reassembly window slide along a declared axis
- split the Studio BFF god-module and App state
- remove reviewed redundancies
- **mcp**: carve workspace, config IO, and file IO out of server_support
- **mcp**: split SessionService dataset and metrics halves into mixins
- **mcp**: move tool descriptions and prompt text into guide.py
- **tests**: fold micro-files into per-module homes
- **mcp**: one WorkflowSpec table behind every workflow-kind registry
- **apps**: replace the FromHF isinstance dispatch with a refresh hook
- **config**: decompose the apply_config binder into per-kind helpers
- **dataset**: one sitk transform codec for the three copy sites
- **models**: share the nnU-Net UNetDecoder between the two backbones
- **metric**: one masked feature-loss engine for the IMPACT family
- **apps**: define IMPACT-Reg engines once in impact_reg_konfai
- deduplicate the evaluator, budget and trainer sizing paths
- **utils**: raise ConfigError for overlap spec mistakes
- **data**: retire the use_cache config knob

## v1.6.0 (2026-07-16)

### 💥 Breaking changes

- fully-qualified references 'konfai.models.<task>.<Module>:<Class>' become
'konfai.models.python.<task>.<Module>:<Class>' (no compatibility alias).

### ✨ Features

- **data**: name a class from another framework where a transform goes
- **data**: windowed sampler, memory budget and patch_transform checks
- **data**: stream patch regions through the declared localities
- **data**: declare patch locality on transforms and augmentations
- **models**: block-level YAML catalog for ResEnc and UNet++ models
- **models**: add parametric ResidualEncoderUNet catalog model and ResidualBlockD
- **apps**: impact_reg orchestrator, declared-default optional inputs, and app CLI smoke tests
- **core**: auto-detect OME-Zarr/DICOM store format and add IMPACTReg PCA loss
- **mcp**: add the konfai-mcp agent experimentation server
- **apps**: expose app capabilities for MCP-driven workflows
- **examples**: registration example and model in YAML and Python forms
- **core**: declarative YAML model catalog, registry and pretrained bridge

### 🐛 Bug Fixes

- **data**: four promises the code did not keep, and the docs that repeated them (#46)
- **data**: give the process back the random state a foreign draw borrowed
- **config**: bind a callable whose module writes its annotations as text
- **data**: refuse a region stage that records geometry nowhere
- **data**: keep every rank's epoch the same length and size the cache by its copies
- synthesised input defaults on a multiscale dataset
- **config**: honour a None default for an optional nested object
- **core**: correct silent-correctness bugs and guard optional imports
- unblock Slicer inference (restore current_free_vram + file_system tensor sharing) (#35)

### ⚡ Performance

- **dataset**: stream sitk statistics and warn on unstreamable reads

## v1.5.9 (2026-07-06)

### ✨ Features

- tunable app parameters with type-derived constraints (#33)
- **apps**: derive patch size + VRAM plan from config, install requirements by default
- **apps**: add impact-reg-konfai (IMPACT registration orchestrator)
- **apps**: add impact-seg-konfai (multimodal body segmentation app)
- **apps**: expose patch/batch flags in per-app CLIs
- **core**: registration primitives (Norm, Flip vector-field, Attribute)
- **apps**: add --patch-size/--batch-size inference override
- **apps**: multi-checkpoint fine-tune and core fixes for released apps (#15)
- add app bundle command (#14)
- add ONNX model export (#13)
- add declarative YAML model builder (#8)
- add OME-Zarr (ngff-zarr) and DICOM dataset backends (#7)

### 🐛 Bug Fixes

- **predict**: fall back to CPU when the gate-approved blend OOMs
- **transform**: sample Clip percentile bounds from a host view
- **transform**: device-transparent finalize and precedence label merge
- **patching**: floor blend weights at the dtype's smallest normal
- **predict**: per-case finalize device and free-VRAM accumulation gate
- **network**: clear the patch buffer between model-patch iterations
- **pixi**: dedupe lint tasks so bare pixi run check works again
- **predict**: default OutputDataset device to CPU on CPU-only runs
- **patching**: keep overlap-blend reassembly in the patch dtype
- **predict**: co-locate load-added modules onto the model's device
- **examples**: use SAM_Perceptual loss in the Synthesis example
- **apps**: harden the app server, tighten security and packaging
- **train**: checkpoint, resume and IO safety
- **data**: correctness fixes across the lazy patch pipeline
- **core**: correctness fixes across metric, network and models
- **config**: preserve dict defaults and dotted keys on write-back

### ⚡ Performance

- **predict**: GPU-resident accumulation + device-transparent finalize (#34)
- **predict**: stage per-patch GPU->CPU offload via pinned memory
- **predict**: GPU channel reduction (argmax) when it fits VRAM
- **patching**: separable blend windows; drop the distance-map Cosinus, add Gaussian
- **init**: defer requests and torch imports to point of use
- **runtime**: make CPU-utilization telemetry non-blocking
- **transform**: compute Dilate as separable 1-D max-pools
- **data**: device-side accumulator alloc + float32 clamp fast path
- **dicom**: thread series info through slice reads, kill O(Z^2) stats
- **dataset**: memoize Dataset.get_infos across setup passes
- **predict**: cache ensemble state_dicts in RAM
- **patching**: make Accumulator.is_full O(1) via a filled counter

## Earlier releases (v1.0.0 – v1.5.8)

The history before `v1.5.9` predates Conventional Commits and is not rendered here. The main
releases, as announced by their commit messages:

| Version | Date | Announced as |
| --- | --- | --- |
| `1.4.1` | 2025-11-27 | Fix the missing resource package on Windows; handle `CUDA_VISIBLE_DEVICES` when CUDA is unavailable |
| `1.4.0` | 2025-11-26 | Enable Windows inference and improve konfai-apps |
| `1.0.0` | 2025-06-02 | First functional version of KonfAI |

For anything finer: `git log --oneline v1.5.8`.
