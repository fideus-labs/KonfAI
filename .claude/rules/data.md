---
paths:
  - "konfai/data/**"
  - "konfai/utils/dataset/**"
  - "konfai/utils/utils.py"
  - "konfai/predictor/**"
  - "konfai/evaluator.py"
  - "konfai/transformer.py"
---

# Data, patches and streaming

The contract of a stage, a draw, a reduction or a backend is the docstring of its base class (`Transform`,
`PatchLocality`, `DataAugmentation`, `Reduction`, `AbstractFile`). Read it before declaring anything.

- **A volume is read whole in these cases only.** A stage cannot serve a region: TRANSFORM's plan says `WHOLE-VOLUME`,
  sizes it with `working_multiple` and refuses a case over the budget; a loader names the stage. The read fits the
  memory budget: the TRAIN cache, an EVALUATION case, a PREDICTION case with TTA copies (`DatasetIter._loads_whole`), or
  one whose `GLOBAL_STAT` stage follows one that changes its input (`DatasetManager.warm_stream_statistics`). Over the
  budget that statistic is measured by regions, except under a mask, for a stage's own `Statistic:`, for a draw's, or
  behind a `Save` still to write. A model has `patch_size` 0 on every axis.
- A `WHOLE_VOLUME` that comes from the configuration carries a `reason`: the plan prints it, and the user has nothing
  else to act on.
- A new stage or a changed locality passes `tests/unit/test_transform_locality_contract.py`, which compares the
  streamed result with the whole one for every built-in.
- A copy's draws are keyed by the case's **name**, never its index, so an `Expand` or a TTA copy is the same whatever
  the subset. Training copies redraw each epoch.
- A one-pass reader calls `DatasetManager.release_case()` as it leaves a case, or the uncompressed twins pile up on
  disk. What only plans it (a handed crop's box, the statistic pass) passes the memory budget, and the read that
  follows finds the twin made.
- A format token that is not a file suffix (`:itktransform` writes `<group>.h5`) goes in `SUPPORTED_BACKEND_FORMATS`,
  not in `SUPPORTED_EXTENSIONS`, which is what the disk is probed for.
- `read_errors` lists what the library raises on a bad entry: PREDICTION and EVALUATION set that case aside, and
  anything else stops the run.
- `Attribute` stores strings: only scalars and flat arrays survive the round trip. Read them with `get_np_array`.
- In `Resample`, a `spacing` or `shape` of 0 or less keeps that axis as the source has it.
- `KONFAI_STREAMED_WRITES=0` is the control for streamed **writes**: same values, same geometry, with an overlap. In
  PREDICTION the reads are the same on both sides: they stream, unless `_loads_whole` takes the case whole (a chain that
  serves no region, TTA copies that fit the memory budget). A chain with a `Save` or a `Write` still to be written (every
  TRANSFORM) reads the case whole on the control side.
