---
name: konfai-port
description: >-
  Port a published method to a KonfAI app and prove the app writes what the authors' own code writes: its network and
  weights, every step before and after it as KonfAI stages, its windows and blending, its training config, then the
  proof (konfai-apps compare against the authors' output at every setting the app offers, konfai-apps check for every
  feature, memory that does not grow with the case). Use when the user wants to port, wrap or convert a method, a model
  or a repository (PyTorch, MONAI, nnU-Net, Keras, TorchScript) to KonfAI, replace an app that only calls the authors'
  code, make an app stream, or find why a port differs from the original. Triggers: "port this method to KonfAI", "make a KonfAI app of this
  repository", "convert these weights", "my port gives a different result", "make this app stream".
---

# Port a method to a KonfAI app

A port rewrites a method in KonfAI's terms: the network in `model.py`, every step before and after it a KonfAI
transform, the authors' defaults as the config's. It streams, ensembles, fine-tunes and takes `--set` like any app. It
is done when it **writes what the authors' code writes, by the same operations**, at their defaults and at every setting
and preset it offers, and not before.

- [references/porting.md](references/porting.md): what to read in the authors' code, then weights, stages, windows,
  postprocessing, configs.
- [references/proof.md](references/proof.md): running the authors' code, comparing, measuring memory, reading the results.
- The stages: `docs/source/reference/components/transforms.md`. The commands: `docs/source/reference/cli.md`.
  Packaging: `docs/source/usage/packaging-apps.md`.

## Choose the form: the first yes decides

1. **A cascade** (a model that crops around another's organs): one app a model. The second's `app.json` `"needs"` the
   first, and its `Crop` reads that group (`source`, `labels`, `margin_mm`, `fill`).
2. **A trained network**, whatever the framework: port it (A). A postprocessing that is not tensors (non-maximum
   suppression, clustering, components) does not change that: it is a Python stage.
3. **A registration by optimisation**: an app whose model is a registration engine (B).
4. **No weights**: read the source. A step that reads the geometry (mm, spacing) is a KonfAI stage; anything else is a
   model without parameters (C).
5. **A tool that cannot be ported** (a compiled program, a pipeline of several packages): a model built on
   `ExternalNet` (`konfai/network/external.py`) calls it. It runs, but does not stream, fine-tune or ensemble: say so
   in `app.json`.

## Before any code

- **The licence**, of the code and of the weights, each on its own page. They can differ, and a newer checkpoint can
  carry another licence than the one before. None stated: stop and ask.
- **A pin**: a commit or a release of the code, a hash for each weights file.
- **Their settings**: list every one their tool takes (its config class, its command's options). One that changes the
  result becomes a setting of the app, its default theirs: a parameter of the model, `--patch-size`, `--tta`, or a key
  of the config named in `app.json` `"parameters"`. One that is left out is named in the report, with the reason.
- **The authors' output first.** Run their code, untouched, on two or three cases where it finds something, the largest
  included, and one at another spacing than the network's when the method resamples. Twice: many tools do not repeat
  themselves.

## A. A network

1. **Read the authors' inference, all of it**: their config, the checkpoint's keys, the prediction code, for an archive
   what it runs. Write one line a step in `model.py`'s docstring: theirs, then the KonfAI one. The checklist is in
   porting.md.
2. **The network**: KonfAI's catalogue when it is weight-exact (`konfai/models/python/segmentation/`, and
   `konfai/models/yaml/` for MONAI's), otherwise `model.py`. It never reads the case's attributes. Networks whose
   outputs are summed or averaged inside the method are one network with sub-modules. Models that each write their own
   classes into one map are `"models"` of `app.json` with `combine: Concat`, an `Argmax` a model, then `MergeLabels`. A
   constant input that is not the image (a text prompt) is computed once and kept as a buffer.
3. **The weights**: a `convert.py` beside `model.py` fetches them by URL and SHA-256, loads them, checks the port's
   logits against the authors' network on a random input (0 to 2e-5 when faithful) and writes `.safetensors` with
   `save_weights` (`konfai/utils/runtime/environment.py`).
4. **The steps**: KonfAI's built-in stages wherever one is exact. When one is only close, measure both before writing
   your own. A custom stage goes in `model.py` and declares its `patch_locality`, or the case is held whole.
5. **The windows and the output**: `patch_size`, `overlap`, `placement`, `patch_combine` and the blend's precision, all
   the authors'.
6. **The other configs**: `Evaluation.yml`, `Uncertainty.yml` when the app has several models or test-time copies,
   `Config.yml` (the authors' training) when it can be fine-tuned.
7. **Bundle it**, each config with every default written (`konfai PREDICTION --init -c Prediction.yml`, and so on for
   the others):

   ```bash
   konfai-apps bundle MyMethod --out apps --app-json app.json --config Prediction.yml Evaluation.yml Config.yml \
     --checkpoint weights.safetensors --requirements requirements.txt --support-root . --support-file model.py=model.py
   ```

8. **Prove it** (below), on the bundle.

## B. A registration by optimisation

A `Prediction.yml` whose model is an engine of `apps/impact_reg/`, every hyperparameter a key, the authors' settings as
the defaults. The output is a displacement field, in mm along the world axes. Compare the field itself
(`infer --dense-transforms`), with the authors' second run as `--again`: these tools seldom repeat themselves.

## C. A model without parameters

The algorithm in torch, step by step as the authors' source does it, down to its bin edges and its rounding:
`downsampling_factor()` returns `None`, `full_precision_outputs = True`. A statistic of the whole image needs one window
that holds the case.

## Prove it

```bash
konfai-apps infer apps/MyMethod -i case.nii.gz -o out          # the authors' settings, their copies included (default_tta)
konfai-apps compare out/.../Output.mha authors/case.nii.gz     # the same result: OK, or how far
konfai-apps infer apps/MyMethod -i case.nii.gz -o out2 --set threshold=0.3   # then each setting moved, on both sides
#   --as labels for a label map stored as floats; --again authors/case_run2.nii.gz when their two runs differ
konfai-apps check apps/MyMethod -i case.nii.gz --gt truth.nii.gz   # every feature of the app runs
```

| claim | proved by |
| --- | --- |
| the authors' result | `konfai-apps compare`, on every case of "Before any code" |
| the authors' operations | both codes read side by side, line by line (proof.md, "Every operation") |
| the same at every setting | `konfai-apps compare`, each preset, and each setting moved from its default (proof.md, "Every setting") |
| streaming, ensemble, copies, evaluation, uncertainty, fine-tuning | `konfai-apps check`, one line each |
| a case of any size | the same peak memory on the largest case and on it grown twice (proof.md) |
| the browser | `konfai-apps compare`, the page's result against the port's ("In the browser") |

**When it differs**, find the step, never widen the limit: (a) dump the network's input on both sides, (b) dump the map
before the way back, (c) run the authors' code with the suspected step switched to the port's, and compare both ways.

## In the browser

KonfAI Edge runs the app in a browser tab, on the reader's GPU, with nothing to install. Add `--onnx` to the
`konfai-apps bundle` of step 7, each time you bundle (it needs `pip install 'konfai[export]'`): it writes the network
beside the weights, `model.onnx` and `manifest.json`, with `model.train.onnx` when the app has a `Config.yml`. The
window, the inputs and the outputs are read from `Prediction.yml`, and a graph that does not give what the network gives
is refused.

- **The modules your network holds are exported**, those you wrote in `model.py` too, whatever their `forward` does in
  torch. When every step around the network is one of KonfAI's stages, there is nothing more to do.
- **A `forward` of the `Network` class of your own** (it calls one network a click, a detector then its classifier) is
  refused: name the networks it calls in `graphs` (`docs/source/reference/components/models.md`, "Sub-networks"), or
  write its steps as modules of the network.
- **A stage or a registration engine of your own** is Python, which a browser does not run, and so is the `forward` that
  calls the networks of `graphs`, once they are exported. The export does not look at the stages: the page names the one
  it cannot run. Each takes a WebAssembly module (`--extension`), which KonfAI's maintainers write for now: bring the
  Python app, and name those classes in the report. Before that, look again for a stage of KonfAI that is exact.

Try the bundled folder before publishing it: serve [references/try.html](references/try.html) on `localhost`
(`python -m http.server`), open it in Chrome 137 or later, choose the folder, run the case, save the output from its
link under Run (it has the name of its group), and hold it to the port's own:

```bash
konfai-apps compare Output.mha out/.../Output.mha
```

When the page finds no graphics card on Linux, start Chrome with `--enable-unsafe-webgpu --enable-features=Vulkan`.

## Report

A `REPORT.md` in the app's folder: the form and why, the cases, each comparison's numbers with the authors' own spread,
a line a setting (its values, how far the port is from the authors, how far the setting moves their result and the port's),
every operation that is not the authors', when it shows and what it costs,
the peak memory at both sizes, whether it runs in the browser, what the port leaves out and what that costs, the
licences of the weights and of their training data. It is published with the app: no local path, machine name or
working note.

Never change a limit, a stage of KonfAI or the authors' code to make a port pass (`--again` changes none: it is the
authors' own spread). Never publish an app without the user's word.
