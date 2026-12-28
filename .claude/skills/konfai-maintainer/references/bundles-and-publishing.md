# Publishing & updating an app bundle (HF + Slicer)

The recurring maintainer workflow that `konfai-apps` covers only in fragments: turn a trained workflow into
a published app bundle, push it to Hugging Face, and keep the Slicer extensions that consume it working.

**No external repo is cloned by this skill, and no address is hard-coded here**: they rot. The canonical
sources are: the **README "App bundles" / "Ecosystem" tables** (the current HF repo IDs and the Slicer repo
URLs), the bundle's own **`app.json`** (its repo/app identity), and your **local checkouts** of the Slicer
repos (which you must have for the grep step below).

## What a bundle is

A bundle is a directory in **HF layout**: `app.json` (metadata) + one or more configs (`Prediction.yml`,
optional `Evaluation.yml`) + `.safetensors` weights (one per model; `konfai-apps bundle` writes them from a run's `.pt`) + an optional custom `Model.py` + `requirements.txt`,
optionally `model.onnx` + `manifest.json` for KonfAI Edge. Its configs use **bundle-relative
classpaths** (`ResidualEncoderUNet.yml`, `Model:RegistrationNet`), never KonfAI's internal module paths, that is why the `models`→`models.python` move did not break bundles. A bundle resolves from a **Local dir**,
an **HF repo** (`repo_id:app_name`), or a **Remote server**.

## Assemble (local)

`konfai-apps bundle` writes the HF layout locally; it does **not** upload.

```bash
konfai-apps bundle <name> --out ./bundles --app-json app.json \
  --config Prediction.yml [Evaluation.yml] --checkpoint CV_0.pt [CV_1.pt …] \
  [--model-py Model.py] [--requirements requirements.txt] [--onnx]
```

- Omit `--requirements` and a draft is derived from `Model.py` imports: review it; the app runtime
  pip-installs it by default (trust boundary, opt out with `KONFAI_APPS_INSTALL_REQUIREMENTS=0`).
- `--onnx` also exports the graphs KonfAI Edge runs and their `manifest.json` (patch size / channels read from the
  config unless overridden): `model.onnx`, `model_<n>.onnx` for a checkpoint of other shapes, one graph per
  sub-network a model names (`docs/source/usage/python-api.md`). From an MCP session, `package_app_from_session`
  does the equivalent.

## Validate before publishing

- **Load the bundle's config on a COPY**: reading a config *mutates it in place*; validating the original
  rewrites the file you are about to ship.
- Run the app end to end on a real input (`konfai-apps infer <local-bundle-dir>:<name> -i … -o …`) and open
  the output: a green resolve is not proof. For a multi-model ensemble, confirm the label
  merge is `MergeLabels`, not a cumulative `Sum` (the 1.4.0 regression).

## Publish

`konfai-apps publish <local app folder> <owner/name>` loads the folder as an app, then uploads it
(`docs/source/usage/packaging-apps.md`). Fetch it back once with `konfai-apps download <repo_id>:<name>`. The repository
IDs are in the README's app table.

## Keep the Slicer extensions working

The contract is in `.claude/rules/apps.md`. A new bundle needs no change in Slicer. A change of the extension is a commit
in its own repository, and a manual reinstall in 3D Slicer.
