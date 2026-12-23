# How to prove each invariant

The invariants are stated in `AGENTS.md` §7 and `.claude/rules/`. This table says what shows a change respects them.

| The diff touches | Prove it with |
|---|---|
| `utils/config.py` | The bytes of the config before and after a load that fails. A `test_config.py` case for a new type, with a value of a later union member (a float where `int` comes first, a list). |
| `data/patching/`, `data/data_manager/` | An identity through the pipe, byte-identical, with `overlap > 0` and a shape the patch does not divide. Without an overlap, the blend never runs. |
| `data/transform/` | `test_transform_locality_contract.py`. Give the stage a case in its table when its defaults are not a meaningful streaming case. |
| `data/reduction.py` | A cohort folded streamed and whole. The plan's peak against the measured RSS of the operator. |
| `konfai/api.py` | `tests/unit/test_api.py`, and the caller's file unchanged after a run. |
| `transformer.py` | `test_transformer_workflow.py` pins the verdicts and the plan's lines. `--plan` writes a real region to each destination, then removes it: it is not read-only. |
| `utils/dataset/` | `test_itk_transform_backend.py`, `test_imaging_formats.py`. No whole read on the streamed path. A replaced entry stays readable until the new one is complete. |
| geometry | A known translation along one axis lands on the expected axis and position. |
| `network/network/` | A composite model built, saved, loaded and resumed: optimizer, scheduler and iteration count go on. |
| `metric/measure/` | The criterion on a small CPU tensor. No state carried from the training split to the validation one. |
| `predictor/` | `KONFAI_STREAMED_WRITES=0` as the control: same values, same geometry. Check that the path streamed (a streamed MetaImage has no `CenterOfRotation`). |
| DDP prediction | Two ranks with unequal shares: a collective call per batch deadlocks. |
| `konfai-mcp` jobs and paths | A path outside the session is refused, and so is a separator in a bare name. A cancelled job leaves no child process. |
| `konfai-mcp` workflow kinds | `konfai-mcp/tests/test_workflow_registry.py`. |
