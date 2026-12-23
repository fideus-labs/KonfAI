# KonfAI Agent Guide

KonfAI is a deep-learning framework for medical imaging. YAML describes the whole experiment (model, data, losses,
training, prediction, evaluation, dataset preparation) and a reflection engine maps it onto Python objects.

This file holds what applies to every change. The constraints of one area live in `.claude/rules/`: Claude Code loads
a rule when it opens a matching file, and **any other agent reads the area's rule before editing there**.

| You touch | Read first |
|---|---|
| `konfai/utils/config.py`, `config_schema.py`, `api.py`, `main.py` | `.claude/rules/config.md` |
| `konfai/data/`, `utils/dataset/`, `utils/utils.py`, `predictor/`, `evaluator.py`, `transformer.py` | `.claude/rules/data.md` |
| `konfai/network/`, `metric/`, `models/`, `trainer.py`, `utils/model_builder.py`, `utils/pretrained.py` | `.claude/rules/network.md` |
| `konfai-apps/`, `apps/`, `konfai/__init__.py`, a bundle | `.claude/rules/apps.md` |
| `konfai-mcp/` | `.claude/rules/mcp.md` |
| `konfai-scout/` | `.claude/rules/scout.md` |
| `pyproject.toml`, a `setup.py`, `MANIFEST.in`, `.github/workflows/`, a release | `.claude/rules/packaging.md` |

Elsewhere: user documentation in `docs/source/`, words with two meanings (group, fold, worker, workspace, bundle) in
`docs/source/reference/glossary.md`, extension points in `docs/source/usage/custom-models.md` and the docstring of
each base class, setup and tasks in `docs/source/development.md`. Task skills are in `.claude/skills/`.

## 6. Commands

```bash
pixi run test-fast      # the loop, ~25 s; before it, the one test file of the module you touched
pixi run check          # lint, format, core and apps tests, ~3 min: once, before finalising
pixi run format
pixi run --environment dev typecheck
```

`konfai-apps`, `konfai-mcp`, `konfai-studio` and `konfai-scout` are separate packages, and `pixi run test` runs none
of their suites. Install, then test: `pixi run --environment dev python -m pip install -e "./konfai-mcp"`, then
`pixi run --environment dev python -m pytest konfai-mcp/tests`. The extras are `konfai-apps[server,extension]` and
`konfai-scout[dev]`. Studio's front must be built first (`npm ci && npm run build` in `konfai-studio/frontend`), or
two of its tests skip and the run still reads green.

## 7. Invariants

- **A route that can stream never loads a whole volume.** Read by region (`can_stream_patch`, `read_data_slice`),
  never through an implicit `read_data()`. The exceptions are listed in `.claude/rules/data.md`: a stage that cannot
  serve a region, the statistic pass, what fits the memory budget, and a model whose window is the whole case.
- **Arrays are channel-first `[C,(Z),Y,X]`; spacing, origin and direction are `(x,y,z)`.**
- **Reading a config rewrites its file.** Work on a scratch copy, never on the author's file. `KONFAI_config_file` and
  `KONFAI_CONFIG_MODE` are set before any `Config()`.
- **Patches are written in the order they are read**, and all the patches of a predicted or evaluated case stay on one
  rank.
- **A declaration about streaming is a promise nothing checks at run time**: a wrong `transform_shape()`,
  `patch_locality` or `voxel_local` corrupts the output in silence.
- **What the ranks share (checkpoints, the config copy, TensorBoard) is written by `global_rank == 0` only.** Each
  rank writes its own log and its own per-rank files.
- **Core never imports `konfai_apps`.** A chain names such a stage by classpath
  (`konfai_apps.transforms:KonfAIInference`).

## 7b. Contracts with other repositories

SlicerKonfAI and SlicerImpactReg import symbols of `konfai` and `konfai_apps`, run the `konfai-apps` command and read
its JSON. Hugging Face bundles hold configs written against the public API. A rename breaks them in silence.
`tests/unit/test_slicer_core_api_contract.py` and `konfai-apps/tests/test_slicer_*.py` pin most of the Slicer side, not
all of it: search the Slicer checkouts before renaming any public symbol. A symbol used only by those tests is in use.
`konfai-apps` and `apps/impact_reg` import private helpers of `konfai` too (`konfai.api`, `konfai.utils.config`,
`konfai.utils.dataset`, `konfai.data.patching`, ...): search both before renaming one.

## 7c. Security boundaries

Three places decide what is trusted:

1. **The YAML model builder** builds registry types only: no `eval`, no import, no `.` in a module name, and a
   `default|` name is a bare file name.
2. **Resolving an app runs its `.py` files and pip-installs its `requirements.txt`**
   (`KONFAI_APPS_INSTALL_REQUIREMENTS=0` skips the install). Resolve only apps from sources you trust.
3. **`konfai-mcp`** runs workspace and app code in a spawned subprocess, never in the server, and its writes stay in
   the session, except for the tools `.claude/rules/mcp.md` names (`run_transform` among them). Reads of the host are
   open by design; writes never widen.

## 7d. What looks like proof and is not

- An **editable install** hides a wheel that ships no `konfai/models/python` or catalog `.yml`: test the wheel.
- A green **`check_config`** builds nothing at its default level (`review`) and trains nothing at `instantiate`: only
  `level='train_step'` runs a forward and a backward.
- A run whose `Prediction.yml` preprocesses a group **differently from the `Config.yml` it trained on** succeeds with
  a wrong output. When a metric contradicts the training loss by an order of magnitude, compare the two chains first.
- The suite covers the single-network path. **Composite models, several GPUs and `overlap > 0` end to end** need a
  test of their own when a change reaches them.

## 8. Conventions

- 120 columns (Ruff), type annotations on public functions, `pathlib.Path`, the error classes of `utils/errors.py`.
- A new source file starts with the SPDX header and copyright line of `CONTRIBUTING.md`. Existing notices stay.
- `SimpleITK`, `h5py`, `pydicom`, `zarr` and other optional packages are imported where they are used, and a missing
  one raises an error naming the extra to install.
- No new runtime dependency without an explicit request, and then `pyproject.toml` changes in the same commit.
- A break may ship in any release: refuse the old spelling with a message that names the new one, and keep no alias.
- One logical change per pull request, on a branch: never commit to `main` or merge your own pull request.
- Conventional Commits, imperative, under 72 characters, signed off (`git commit -s`). Never `--no-verify`.
- A commit an agent writes ends with its co-author trailer, naming the model
  (`Co-Authored-By: Claude <model> <noreply@anthropic.com>`), before the sign-off. A pull request it opens ends with
  `🤖 Generated with [Claude Code](https://claude.com/claude-code)`, or its own line.
- When they are available, use CocoIndex Code for a search by concept and Serena for symbols and references.
