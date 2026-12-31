# Development

How to set up KonfAI from its source, test a change and send it. Run every command from the root of a clone.

## Prerequisites

- **Python 3.11 or later**: the minimum version declared in `pyproject.toml`
- **Pixi**: install once with:

  ```bash
  curl -fsSL https://pixi.sh/install.sh | bash
  ```

  See [pixi.sh](https://pixi.sh) for alternative installers.
- **git**

## Clone and install

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI
pixi install       # resolves and installs all Pixi environments
```

`pixi install` creates isolated environments under `.pixi/` and does **not**
touch your system Python or any other virtual environment.

## Repository map

Where each part of the codebase lives:

| Package | Responsibility |
| --- | --- |
| `konfai.main` | CLI entrypoints for low-level workflows and cluster mode |
| `konfai.trainer` | Training workflow and training loop |
| `konfai.predictor` | Prediction workflow and export logic |
| `konfai.evaluator` | Evaluation workflow and metric export |
| `konfai.transformer` | Dataset preparation workflow (TRANSFORM) |
| `konfai.data` | Dataset discovery, transforms, augmentations, and patching |
| `konfai.network` | Model graph composition, optimizer/scheduler loaders, criterion routing |
| `konfai.metric` | Metrics, losses, and schedulers |
| `konfai.utils` | Config system, dataset helpers, distributed runtime utilities |
| `konfai_apps` | Standalone package (in `konfai-apps/`) for local/remote app execution and the app server |
| `konfai_mcp` | Standalone package (in `konfai-mcp/`) exposing KonfAI workflows and Apps to MCP clients via a FastMCP server |
| `konfai_studio` | Standalone package (in `konfai-studio/`): the web interface over `konfai-mcp` |
| `konfai_scout` | Standalone package (in `konfai-scout/`): the agent that inspects a result visually |

The standalone packages each live in their own directory with their own
`pyproject.toml`, dependencies, and tests. They are installed and tested
separately from the core package (see below).

## Available tasks

Run tasks with `pixi run <task>`:

| Task | Command | Description |
| --- | --- | --- |
| `test` | `pytest -n auto --dist loadfile tests/` with `OMP_NUM_THREADS=1` | Run the full test suite (about 3 min on 24 cores; one torch thread per worker) |
| `test-fast` | `pytest -n auto --dist loadfile -m "not slow and not integration" tests/` with `OMP_NUM_THREADS=1` | The iteration loop: skips the slow oracle and integration tests (about 25 s on 24 cores) |
| `test-cov` | `pytest --cov=konfai tests/` | Run tests with coverage report |
| `lint` | `ruff check konfai konfai-apps/konfai_apps konfai-mcp/konfai_mcp konfai-studio/konfai_studio apps tests examples benchmarks docs` | Lint the source tree; the pre-commit hook and the CI `lint` job cover the same paths |
| `format` | `ruff format konfai konfai-apps/konfai_apps konfai-mcp/konfai_mcp konfai-studio/konfai_studio apps tests examples benchmarks docs` | Auto-format source files |
| `format-check` | `ruff format --check ...` | Check formatting without modifying files |
| `typecheck` | `python -m mypy konfai konfai-apps/konfai_apps konfai-mcp/konfai_mcp konfai-studio/konfai_studio` | Static type checking of the four packages; the pre-commit hook and the CI `typecheck` job run the same command |
| `build` | `python -m build` | Build sdist and wheel |
| `test-apps` | `pytest konfai-apps/tests` | Run the konfai-apps test suite |
| `check` | lint + format-check + test + test-apps | Full pre-push gate; run it once before finishing any change (needs konfai-apps installed) |

Always run `pixi run check` before pushing or opening a PR.

## Without Pixi

```bash
python -m pip install -e ".[imaging,dev]"
pytest tests/
ruff check konfai konfai-apps/konfai_apps konfai-mcp/konfai_mcp konfai-studio/konfai_studio apps tests examples benchmarks docs
ruff format konfai konfai-apps/konfai_apps konfai-mcp/konfai_mcp konfai-studio/konfai_studio apps tests examples benchmarks docs
```

To work on an app of the repository (`apps/impact_seg`, `apps/impact_synth`, `apps/impact_reg`, `apps/mrsegmentator`,
`apps/totalsegmentator`), install it with the two packages it needs, from the same clone:

```bash
python -m pip install -e . -e konfai-apps -e apps/impact_seg
```

A released app only accepts the `konfai` and `konfai-apps` of its own version.

## Pre-commit hooks

The repository's `.pre-commit-config.yaml` checks source files and validates commit messages. Install both hook
types once:

```bash
# with Pixi:
pixi run pre-commit-install

# or with pip:
python -m pip install pre-commit
pre-commit install --hook-type pre-commit --hook-type commit-msg
```

After installation, `git commit` runs file checks plus Conventional Commit validation. Run all file checks manually
with:

```bash
pre-commit run --all-files
```

## Branches, commits, and pull requests

Never commit directly to `main`. Create a focused feature branch for every change:

```bash
git switch -c fix/short-description
```

Use a Conventional Commit message such as `fix(config): improve YAML validation errors`. A commit an agent
writes carries its co-author trailer, as `AGENTS.md` describes. The `commit-msg` hook validates
the Conventional Commit structure.

Before pushing, run `pixi run format`, `pixi run check`, and `pre-commit run --all-files`. Push the feature branch,
open a pull request, and leave it open for a maintainer to review and merge; do not merge your own PR.

## Writing and running tests

Tests live under `tests/unit/` and `tests/integration/`. Follow the conventions established there:

- one file per module under test (e.g. `tests/unit/test_config.py`)
- use `pytest` fixtures and `monkeypatch` for environment variables
- never import `SimpleITK` or `h5py` unconditionally: guard with `pytest.importorskip`

Run a single test file:

```bash
OMP_NUM_THREADS=1 pixi run --environment dev python -m pytest tests/unit/test_config.py -v
```

`pixi run test` runs the whole suite; a single file goes through pytest
directly.

### What CI runs

The GitHub Actions workflow in `.github/workflows/konfai_ci.yml` runs `pytest`
across Python `3.11` to `3.13` on Linux, macOS, and Windows.

### The konfai-apps test suite

The `konfai-apps` package carries its own tests, including an integration test
for the `konfai-apps pipeline` flow in
`konfai-apps/tests/integration/test_konfai_apps.py`. They are **not** part of
`pixi run test`. Install the package first, then run its suite:

```bash
pip install -e "./konfai-apps[server,extension]"
pytest konfai-apps/tests
```

### The konfai-mcp test suite

`konfai-mcp` is a separate package too, with its own suite (and its own CI). It
is likewise **not** part of `pixi run test`:

```bash
pip install -e ".[imaging]" -e ./konfai-mcp
pytest konfai-mcp/tests
```

The segmentation end-to-end test needs the imaging extra (`konfai[imaging]`),
installed above alongside the package.

### Validate an example manually

Some changes are best validated end to end against a shipped example:

1. run a shipped example
2. inspect `Checkpoints/`, `Predictions/`, `Evaluations/`, and `Statistics/`
3. confirm that the generated config copy matches the intended run

## Working on examples

Examples in `examples/` are part of the user-facing documentation. When you
change an example's YAML or notebooks:

- keep commands runnable from the example directory
- keep dataset group names and folder layouts explicit
- prefer adapting an existing example over inventing a new undocumented pattern

## Building the documentation

The documentation uses Sphinx with the MyST parser for Markdown files.

Build the HTML output:

```bash
pixi run -e docs build-docs
```

Or in live-reload mode during authoring:

```bash
pixi run -e docs dev-docs
```

Without Pixi:

```bash
pip install -r docs/requirements.txt
make -C docs html
```

`docs/requirements.txt` is the single source for the docs toolchain: it is what
ReadTheDocs and the CI docs job install, and the `[dev]` extra carries the same
list. The `make` route writes to `docs/build/html/`; the live-reload task
(`dev-docs`) serves from `docs/_build/html/`.

### The pictures of the gallery

`docs/scripts/generate_visual_gallery.py` writes the transforms and the augmentations, `generate_scale_gallery.py` the
large image (`--root <root> --output <folder>`, with the case as `<root>/822175/Volume.ome.zarr` and `Mask.ome.zarr`), and
`generate_registration_proof_gallery.py` the registration. On a public case:

```bash
hf download VBoussot/konfai-demo Segmentation/1PC006/CT.mha \
  --repo-type dataset --local-dir /tmp/konfai-doc-gallery
pixi run --environment dev python docs/scripts/generate_visual_gallery.py \
  --input /tmp/konfai-doc-gallery/Segmentation/1PC006/CT.mha \
  --slice-index 49 \
  --transforms-dir /tmp/konfai-doc-gallery/transforms \
  --augmentations-dir /tmp/konfai-doc-gallery/augmentations
```

Without the two output folders, the script overwrites `docs/source/_static/gallery/`. This case is not the one of the
published pictures: `_static/apps/ASSET_PROVENANCE.md` records theirs, with their hashes.

### Documentation style

Documentation should stay aligned with the codebase, examples, and tests. When
updating the docs:

- prefer code-backed statements
- state what the code does as a fact; check it against the code or a run
  rather than saying how it was found
- avoid documenting private helpers unless they are essential extension points
- update cross-links when you rename or move pages, and add the old URL to
  `_REDIRECTS` in `docs/source/conf.py` so it keeps resolving
- extend an existing page before adding one, say each thing on one page only,
  and give every published number the script that produced it

(reproduce-the-numbers)=
## Reproduce the performance numbers

The scripts in [`benchmarks/`](https://github.com/fideus-labs/KonfAI/tree/main/benchmarks) measure every performance
number of this documentation again.

- **Reading by region**: `python benchmarks/bench_streaming.py --gib 16 --budget 1` writes a 16 GiB image, runs a
  `TRANSFORM` on it with a budget of 1 GiB, and prints the peak memory and the time. `--gib 4`, the default, is faster.
- **Apps**: `benchmarks/perf/bench_apps.py` measures an app and the original tool on the same cases, listed in a manifest
  (`apps_manifest.example.json`). The weights, the original tools and the cases are not in the repository.
- **Protocol**, for `benchmarks/perf/`: a benchmark refuses to run on a busy machine (`--force` runs it anyway, with a
  warning). It records the commit, the versions, the hardware and the power profile. The time is the median of three runs
  after a warm-up (one run for the apps), and the memory is the peak of all the processes together.

## Packaging and release

The repository contains a publish workflow in `.github/workflows/publish.yml`
that builds a **10-package matrix**, all sharing a tag-derived version:

- `konfai` (the core framework)
- `konfai-apps`, `konfai-mcp`, `konfai-scout` and `konfai-studio` (the standalone Apps, MCP,
  Scout and Studio packages. konfai-mcp is wheel-only, the wheel carrying the repository's
  examples; Studio is too, and its build job runs `npm ci && npm run build` first
  because the built React front is not in git, only its source)
- the five App bundles: `impact-synth-konfai`, `impact-seg-konfai`,
  `mrsegmentator-konfai`, `totalsegmentator-konfai`, `impact-reg-konfai`

The bundles pin `konfai==` and `konfai-apps==` the same version, so the whole
matrix releases in lockstep. A change to the core package can therefore affect
the framework, the sibling packages, and every published App.

### Breaking changes

A change may break a published config, checkpoint or call in any release. A
renamed key, class or argument is refused with a message that names the one to write instead:
there is no deprecation period, and no table of removed names to keep. The
changelog lists each break under its own heading.

### Cutting a release

Versions are **tag-derived**: `setuptools_scm` reads the tag, so no *package*
version is committed anywhere. The Docker image carries none either: it installs
the wheels found in `dist/`, which the release workflow fills from the tag's own
build, so it never waits on PyPI.

`CHANGELOG.md` is drafted from the commit history and then edited. The publish
workflow takes the committed section for the tag it is running on **verbatim** as
the GitHub Release body, and the job fails when that section is missing or empty.
So **the changelog is written before the tag**.

A tag carrying a pre-release segment (`v1.8.0rc1`, `v1.8.0.dev1`) publishes as a
pre-release and does not take `latest`; a post-release (`v1.8.0.post1`) is stable
and does.

The generated draft is a starting point. It sees commit subjects only, so a
squash merge collapses to one line and a subject with no conventional prefix is
dropped. Take the draft, then say what a *user* of the package gets that they did
not have, and re-read it against anything that landed after you drafted it. The
command regenerates the whole file from the commits, edited sections included:
keep the new section and restore the rest from git before committing.

```bash
# 1. Draft the section for the version you are about to cut, then edit it
uvx --from commitizen cz changelog --unreleased-version vX.Y.Z --start-rev v1.5.8

# 2. Commit it
git commit -am "ci: changelog for vX.Y.Z"

# 3. Sign, tag and push: this is what triggers the publish workflow
git tag -s vX.Y.Z -m "vX.Y.Z"
git push origin vX.Y.Z
```

Releases are signed. `tag.gpgsign = true` already signs an annotated tag on a
machine that has a key configured. `-s` is spelled out for the machine that does
not: it refuses rather than publishing an unsigned release in silence.

`cz bump --dry-run` is a useful second opinion on whether the commits imply a
major, minor or patch bump. Do not rely on `cz bump` to tag: with
`version_provider = "scm"` there is no version file for it to write, so once the
changelog is current it has nothing to commit and stops without tagging.

`--start-rev v1.5.8` is required. Conventional Commits only took hold at
`v1.5.9`: rendering further back emits version headings with nothing under them.
Everything older is summarised in the changelog's own closing section.

## Repository rules

Read `AGENTS.md` at the repository root before making changes. It is the canonical source for branch and PR
rules, Conventional Commits, commit trailers, coding norms, checks, and project-specific pitfalls.

## Next steps

- {doc}`config_guide/index`: how the config engine, data pipeline, and model graph fit together before you change them.
- {doc}`examples/index`: the shipped workflows to run when validating a change end-to-end.
- {doc}`reference/api/index`: the curated API surface your extensions and fixes build against.
