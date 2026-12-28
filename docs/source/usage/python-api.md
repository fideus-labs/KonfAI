# KonfAI in Python

The four commands are Python functions: `konfai.transform` (and `konfai.plan_transform`, which only plans),
`konfai.evaluate`, `konfai.predict` and `konfai.train`. They build the same config a YAML file would hold and
run the same workflow.

```python
import konfai
from konfai.data.transform import Clip, Write

if __name__ == "__main__":
    result = konfai.transform(
        "prepared",
        "./Dataset:mha",
        {"CT": {"CLIPPED": [
            Clip(min_value=-100, max_value=100),
            Write(dataset="./Prepared:mha"),
        ]}},
        memory_budget="128M",
    )
    result.outputs      # where each chain's Write landed
    result.config       # the resolved YAML of the run: keep it to reproduce the experiment
```

A chain is a list of stage objects (the classes the YAML names, with the same arguments), or the same thing
as a dictionary (`{"Clip": {...}, "Write": {...}}`), or a tree loaded from a YAML file and modified.

| Workflow | Python |
| --- | --- |
| TRANSFORM | `konfai.transform(name, datasets, chains, ...)` with stage objects |
| EVALUATION | `konfai.evaluate(name, datasets, metrics={"PRED": {"GT": [MAE(), Dice()]}}, ...)` |
| PREDICTION | `konfai.predict(models=[...], config=tree_or_path, ...)` |
| TRAIN / RESUME | load the YAML into a dictionary, change what you study, `konfai.train(config=tree)` |

`train` and `predict` accept `config` as a file path or dictionary. `evaluate` takes
datasets and metrics; `transform` and `plan_transform` take datasets and chains.
Each executed workflow keeps its resolved configuration. For example, after the
{doc}`CPU quickstart <../quickstart>`:

```python
import konfai
from konfai.metric.measure import Dice

if __name__ == "__main__":
    result = konfai.evaluate(
        "quick-check",
        ["./Dataset:mha", "./Predictions/CT_TWO_CLASSES/Dataset:mha"],
        metrics={"PRED": {"SEG": [Dice(labels=[1])]}},
        cpu=1,
    )
    print(result.metrics)
```

## How a call behaves

- **Errors raise.** A refusal is a `KonfAIError` with its message and remedy; your code decides what to do.
- **Results are objects.** `transform` returns the outputs and workspace; `evaluate` returns an
  `EvaluationResult` whose `metrics` field holds the results.
- **A config file passed to `train` or `predict` is not modified.** The resolved defaults go to a scratch
  copy.
- **One workflow at a time per process.** The `KONFAI_*` environment and the memory budget are restored
  after each call.
- **Run it under `if __name__ == "__main__":`.** Worker processes import your script again; without the
  guard, each would start the workflow.
- **A local classpath works as on the CLI**: `Model:UNet` finds `./Model.py` in the working directory.
- **`gpu=[...]`** takes the same ids as `--gpu`.
- The first call sets torch's, ITK's and zarr's thread pools for the life of the process.

`konfai.plan_transform(...)` takes the same arguments as `transform` and returns the plan without running
anything. To build a workflow without running it, use `konfai.trainer.build_train`,
`konfai.predictor.build_predict`, `konfai.evaluator.build_evaluate` or `konfai.transformer.build_transform`.

## A session: one model, many predictions

`PredictionSession` builds a prediction once and runs it again and again, for a program that calls the same model
many times: an interactive tool (one click after another), a server, apps chained without files. The config and
its checkpoints are loaded once; every run's cases are handed and its outputs taken in memory (the `:memory`
{doc}`format <../reference/components/storage-backends>`), and each run gives what `predict` would write.

```python
from konfai.api import PredictionSession
from konfai.utils.dataset.attribute import image_to_data

with PredictionSession(["model.safetensors"], "Prediction.yml", gpu=[0]) as session:
    for image in images:  # SimpleITK images
        outputs = session.run({"P000": {"Volume_0": image_to_data(image)}})
        values, attributes = outputs["P000"]["Segmentation"]
```

- Only the cases change from one run to the next. Another model or config is another session.
- A run reads its cases afresh: a case name handed again may hold another image.
- It runs in this process, on one GPU or on the CPU, one run at a time. While it is open, no other workflow runs in
  the process.
- A run that fails fails alone: the session keeps its model and its outputs, and runs again. Closing it releases the
  model, its stores and what its stages kept between runs (`konfai.network.prompted.kept`).

## Signatures

```{eval-rst}
.. currentmodule:: konfai.api

.. autofunction:: transform
   :no-index:

.. autofunction:: plan_transform
   :no-index:

.. autofunction:: evaluate
   :no-index:

.. autofunction:: predict
   :no-index:

.. autofunction:: train
   :no-index:

.. autofunction:: train_model
   :no-index:

.. autofunction:: predict_model
   :no-index:

.. autoclass:: PredictionSession
   :members: run, load, close
   :no-index:

.. autofunction:: import_bundle
   :no-index:

.. autofunction:: export_bundle
   :no-index:

.. autoclass:: TransformResult
   :members:
   :no-index:

.. autoclass:: EvaluationResult
   :members:
   :no-index:
```

The workflow classes (`Trainer`, `Predictor`, `Evaluator`, `Transformer`, `TransformPlan`) are in the
{doc}`module reference <../reference/api/index>`.

## Apps: the `konfai_apps` package

`konfai_apps` (installed separately, {doc}`../getting-started/installation`) runs apps from Python, locally or
on a server, like the {doc}`konfai-apps CLI <../reference/cli>`.

```python
from pathlib import Path
from konfai_apps import KonfAIApp

app = KonfAIApp("VBoussot/ImpactSynth:MR", download=False, force_update=False)
app.infer(
    inputs=[[Path("case_0000.nii.gz")]],   # a list of input groups, each a list of files
    output=Path("./Output"),
    ensemble=3, tta=4, gpu=[0],
)
```

`KonfAIApp` takes a local folder or a Hugging Face reference (`repo:app`, or `repo@revision:app`). Its methods
are `infer`, `evaluate`, `uncertainty`, `pipeline` and `fine_tune` ([signatures](#app-signatures)). `inputs`,
`gt` and `mask` are lists of groups: one group per modality.

`KonfAIApp.session` keeps an app open from one prediction to the next, on a prediction session: its config
installed and its model loaded once, the inputs and outputs in memory. Cases are named by the caller; an image held
by `session.image` is read once and shared by every case that names it:

```python
with app.session(gpu=[0]) as session:
    image = session.image("case_0000.nii.gz")
    outputs = session.predict({"lesion_1": [image, (points, kinds)]})  # points: [N, 3] in LPS
    mask = outputs["lesion_1"]["Segmentation"]  # a SimpleITK image
```

To run on a {doc}`server <../reference/app-server-api>`, use `KonfAIAppClient` with the same methods:

```python
from pathlib import Path
from konfai import RemoteServer
from konfai_apps import KonfAIAppClient

client = KonfAIAppClient("VBoussot/ImpactSynth:MR", RemoteServer("127.0.0.1", 8000, token="changeme"))
client.pipeline(
    inputs=[[Path("case_0000.nii.gz")]],
    gt=[[Path("ref_0000.nii.gz")]],
    output=Path("./RemoteOutput"),
    tta=4, ensemble=3, gpu=[0],
)
```

It uploads the inputs, streams the logs, downloads the result into `output`, and stops the remote job if
you interrupt it.

`RemoteServer` speaks plain HTTP by default. For a server beyond localhost, serve it
over HTTPS (`konfai-apps-server --ssl-certfile … --ssl-keyfile …`) and pass `https=True`,
or `ca_cert="server.pem"` when no system authority signed its certificate.

An app runs its Python code and installs its requirements by default. Use a source
you trust. Set `KONFAI_APPS_INSTALL_REQUIREMENTS=0` to manage requirements yourself.
On a server, the `--apps` list decides which apps can run.

### Bundles and ONNX export

`konfai_apps.bundle` builds an app folder from Python, and can export its model as an ONNX graph (experimental):

```python
from konfai_apps.bundle import assemble_bundle, export_graph_into_bundle

bundle = assemble_bundle(
    "MR", "dist", "app.json",
    ["Prediction.yml", "Evaluation.yml"], ["CV_0.pt", "CV_1.pt"],
    model_py="Model.py",
)
export_graph_into_bundle(bundle, checkpoints=["CV_0.pt", "CV_1.pt"])   # model.onnx + manifest.json
```

`konfai-apps bundle <name> --onnx` does the same from the command line. It writes `model.onnx` and `manifest.json`, the
graph reading the first checkpoint's weights in its `.safetensors`, which stays beside it: every checkpoint of the same
shapes shares it. A checkpoint of other shapes (a model whose `load` builds a layer to the checkpoint's, as
TotalSegmentator's parts differ in classes) gets a graph of its own, `model_<n>.onnx`, one per architecture, which the
manifest's `members` names by the checkpoint's file.
A bundle that holds a `Config.yml`, and whose model is one graph, also gets `model.train.onnx`, the graph KonfAI Edge
fine-tunes the app from: every module a loss may name is one of its outputs, and it runs the dropouts. `model.valid.onnx` comes beside it when the
network answers otherwise in validation. The manifest names both under `trained`, and they read the same `.safetensors`.
Where a network does not export as it trains, a warning says why, and the bundle is the one prediction reads.
Exported without a checkpoint, the graphs hold the weights a training starts from (`initial` in the manifest): those of
`Model.pretrained_from`, else a draw of the network's `init_type`. KonfAI Edge starts a `TRAIN` of a Python class there.
A buffer out of the model's `state_dict` (`persistent=False`) is a constant of the graph, named `const.<path>`: no
checkpoint holds it. The window, the input groups and the outputs the graph ends on come from the inference config
(`konfai.export.export_prediction`). The graph takes any number of patches at once. A model whose answer for a patch
depends on the others of its batch is refused, or exported for one patch at a time when the config says `batch_size: 1`.
So is a model whose answers hide whether it does (a mask that is empty on every window of the check) and whose layers do
not rule it out, with a warning. The check runs on a few windows: a dependence that shows on none of them goes unseen. A
`patch_size` of zeros, or `Patch: None`, exports a graph that takes each image whole, at the sizes its network takes.
The export compares the graph with torch on a few of them, so a model that branches on a size none of them takes goes
unseen. The manifest says whether the model keeps its outputs in float32 (`full_precision_outputs`), whether a
checkpoint sets weights of the model (`parameters`), and of each sub-network (`forward.parameters`), and whether the
model reads its inputs by parts (`forward.reads_on_host`). It also holds,
under `defaults` and `schemas`, the default arguments and the schema of each class the config names by a classpath (the
model's, an app's own stage such as `model:Crop`): KonfAI Edge reads a model's parameters there, since it imports no
Python class. An output whose `patch_combine` is an app's own `Fold` with an `enter` of its own also gets that `enter`
as a graph, `model.<classpath>.enter.onnx`, named under `patch_combine` with the channels and dtype it returns: KonfAI
Edge runs `fold` and `leave` in the app's extension and `enter` from that graph. The export takes the outputs of a
feed-forward model. A model with a custom `forward` (diffusion, StyleGAN) exports the sub-networks it names under
`graphs` instead, each as a graph of its own ({doc}`../reference/components/models`).

### App signatures

```{eval-rst}
.. currentmodule:: konfai_apps

.. autoclass:: KonfAIApp
   :members:
   :show-inheritance:
   :no-index:

.. autoclass:: KonfAIAppClient
   :members:
   :show-inheritance:
   :no-index:

.. currentmodule:: konfai

.. autoclass:: RemoteServer
   :members:
   :show-inheritance:
   :no-index:

.. autofunction:: check_server
   :no-index:
.. autofunction:: get_available_devices
   :no-index:
.. autofunction:: get_ram
   :no-index:
.. autofunction:: get_vram
   :no-index:
```

## Next steps

- {doc}`making-data`: preparing a dataset, in YAML and in Python.
- {doc}`adopting-konfai`: `train_model` and `predict_model` on a model you already have.
