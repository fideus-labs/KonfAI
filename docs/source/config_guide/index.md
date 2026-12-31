# How a config works

A KonfAI config is a YAML file that describes one step of an experiment. Each command reads one file, and each page of
this section gives the keys of one file.

## Four files, four commands

| Command | File | First key | Writes |
| --- | --- | --- | --- |
| `konfai TRAIN` / `RESUME` | `Config.yml` | `Trainer:` | `Checkpoints/<train_name>/`, `Statistics/<train_name>/` |
| `konfai PREDICTION` | `Prediction.yml` | `Predictor:` | `Predictions/<train_name>/` |
| `konfai EVALUATION` | `Evaluation.yml` | `Evaluator:` | `Evaluations/<train_name>/Metric_*.json` |
| `konfai TRANSFORM` | `Transform.yml` | `Transformer:` | the folder each `Write:` names, logs in `Transforms/<name>/` |

`train_name` names the experiment: write the same one in its three files. {ref}`what-a-run-writes` lists the files of
each folder.

## The main blocks

A training config has four blocks:

```yaml
Trainer:
  train_name: MY_RUN
  epochs: 100
  Model:                       # the network, its losses and its optimizer
    classpath: default|UNet.yml
  Dataset:                     # which images, and how they are prepared
    dataset_filenames: [./Dataset:mha]
    Patch:                     # the piece of image the network sees
      patch_size: [1, 256, 256]
    batch_size: 8
```

- **`Model`** picks a network with `classpath` and holds its arguments, its losses (`outputs_criterions`) and its
  `optimizer`. See {doc}`training`.
- **`Dataset`** names the folder of images, the images to read in each case and the transforms applied to them. It is
  the same block in the four files, described below.
- **`Patch`**, inside `Dataset`, gives `patch_size` in the order `[z, y, x]`. `[1, 256, 256]` is a 2D slice,
  `[96, 96, 96]` a 3D patch, and `0` takes the whole axis.

`Prediction.yml` has the same `Model` and `Dataset` blocks, and says which outputs to write. `Evaluation.yml` has a
`Dataset` and the metrics.

## The `Dataset` block

### Layout

One folder per case, one file per *group*. A group is an image that every case has, such as its `CT` or its `SEG`; the
file name is the group's name.

```text
Dataset/
├── CASE_001/
│   ├── CT.mha
│   └── SEG.mha
└── CASE_002/
    ├── CT.mha
    └── SEG.mha
```

{doc}`../getting-started/your-data` shows how to get there from a folder of images and a folder of masks. A DICOM series
is a folder (`CASE_001/CT/*.dcm`), and so is an OME-Zarr store (`CASE_001/CT.ome.zarr/`).
{doc}`../reference/components/storage-backends` lists the formats.

### `dataset_filenames`

A list of folders with their format: `./Dataset:mha`, `./Dataset:nii.gz`, `./DicomDataset:dicom`,
`./OmeDataset:omezarr`.

With several folders, a letter between the two says how their cases combine: `a` adds the cases, `i` keeps only the cases
present in every folder. An evaluation reads the references and the predictions this way:

```yaml
dataset_filenames:
- ./Dataset:a:mha
- ./Predictions/MY_RUN/Dataset:i:mha
```

When your images do not follow the layout above, a
{doc}`manifest file <../reference/components/storage-backends>` lists them one by one.

### `groups_src` and `groups_dest`

```yaml
Dataset:
  groups_src:
    CT:                    # the file read in each case
      groups_dest:
        CT:                # the name the model and the losses use
          transforms:      # applied in this order
            Clip: {min_value: -1000, max_value: 1000}
            Standardize: {inverse: false}
          is_input: true   # given to the model
    SEG:
      groups_dest:
        SEG:
          transforms:
            TensorCast: {dtype: int64}
          is_input: false  # used by the losses only
```

One file can give several `groups_dest`, each with its own `transforms`. {doc}`../reference/components/transforms` lists
the transforms.

### `subset` and `validation`

`subset` picks the cases to use, `validation` the cases held out of the training. Both take:

- a list of case names, `[CASE_003, CASE_007]`;
- a text file with one case name per line, `./cases.txt`, or `~./cases.txt` for every case but those;
- a slice, `0:10`, or `0:-2` to leave the last two out;
- a list mixing these.

`validation` also takes a share: `0.2` holds out whole cases for about 20 % of the patches, at least one case. They are
picked at random, or are the last ones when `subset` has `shuffle: false`.
`null` uses every case, and holds out none.

## `classpath`

`classpath` picks the class to build. Its arguments go under the class's name.

| You write | Example | You get |
| --- | --- | --- |
| `default\|<Name>.yml` | `default\|UNet.yml` | a network of the {doc}`YAML catalogue <../reference/components/models>` |
| a bare name | `Dice`, `Standardize`, `segmentation.UNet.UNet` | a component of KonfAI |
| `module:Class` | `monai.losses:DiceLoss`, `Model:UNetpp5` | a class of an installed package, or of a `.py` file in the folder you run from |

`konfai list model` prints the names KonfAI knows, and so do `transform`, `augmentation`, `criterion`, `reduction`,
`scheduler` and `block`. {doc}`../usage/adopting-konfai` starts from your own model.

## How YAML becomes objects

Each key is an argument of a Python class. KonfAI reads the class's signature, takes each argument from the key of the
same name, and builds the nested blocks the same way:

```{raw} html
<figure class="kf-diagram">
  <ol class="kf-flow" style="--n: 3" aria-label="How a YAML block becomes an object">
    <li class="kf-step"><span>The YAML</span><pre>Trainer:
  epochs: 100
  Model:
    classpath: UNet.yml</pre></li>
    <li class="kf-step"><span>The object</span><code>Trainer(epochs=100, model=…)</code><small>each key is the argument of <code>Trainer.__init__</code> with its name</small></li>
    <li class="kf-step kf-h-amber"><span>Written back</span><b>Config.yml</b><small>with every default it resolved</small></li>
    <li class="kf-back" style="grid-column: 1 / 3; --span: 2"><span><b>Model:</b>built the same way</span></li>
  </ol>
</figure>
```

```{note}
**Running a config rewrites it**: every default is written into the file, so after a run the file records the whole
experiment. A run that fails while it builds leaves the file as it was.
```

- A missing key takes its default, and an error names a required one.
- `null`, or nothing after the colon, means "none": it turns the feature off.
- A misspelled key is reported with the closest valid name.

(config-discover)=
## Finding a component's arguments

- `konfai TRAIN --init` writes every key and its default into `Config.yml`, for you to edit.
- `konfai TRAIN --check` lists every mistake of the file without running it. It needs
  `pip install "konfai[check]"`.
- Your editor can complete the keys as you type: {ref}`config-editor`.

(what-a-run-writes)=
## What a run writes

| Folder | Files |
| --- | --- |
| `Checkpoints/<train_name>/` | the best model, named after its date, and `resume_latest.pt`, from which `RESUME` continues. `crash_*.pt` is saved when a run stops on an error |
| `Statistics/<train_name>/` | the `Config.yml` that ran, `Train_0.txt` and `Validation_0.txt` (the cases of each side), `Seed.txt`, `log_0.txt`, and the TensorBoard curves in `tb/` |
| `Predictions/<train_name>/` | `Dataset/<case>/` with the outputs, the `Prediction.yml` that ran, `Weights.json` (which checkpoint wrote each case), `Plan.json` (how the images were read) and `log_0.txt` |
| `Evaluations/<train_name>/` | `Metric_TRAIN.json` with the scores, `Metric_VALIDATION.json` when the config holds cases out, the `Evaluation.yml` that ran and `log_0.txt` |

`log_0.txt` is the console output.

## Next

- {doc}`training`, {doc}`prediction`, {doc}`evaluation` and {doc}`transform`: every key of each file.
- {doc}`details`: share a block between files, completion in the editor, what to check when a key does not work.
