---
paths:
  - "konfai/network/**"
  - "konfai/metric/**"
  - "konfai/models/**"
  - "konfai/trainer.py"
  - "konfai/utils/model_builder.py"
  - "konfai/utils/pretrained.py"
---

# Model graph, criteria and weights

- `add_module` wires a register of branches named by strings: `0` is the input, modules run in the order they are
  added, and `out_branch=[-1]` marks a head whose output goes nowhere else (deep supervision).
- An `outputs_criterions` key is the module's path in the graph, `UNetBlock_0:Head:Softmax`: the separators and the
  module names are public, and renaming a module breaks configs and checkpoints.
- `alias` lists are positional: reordering one maps pretrained weights to the wrong modules without an error.
- `state_dict` stops at a nested `Network`, which owns its optimizer and its state. Saving and loading use the dotted
  key of `get_networks()`: test a change on a composite model, saved then resumed.
- `transfer_weights_by_execution_order` fills every target tensor or raises. A partial load is never a success.
- A criterion's class attributes (`Criterion` in `metric/measure/base.py`) must match what `forward` computes. Three
  are read by EVALUATION and not declared on the base: `voxelwise_targets`, `any_target_grid = True` for a metric that
  never compares the target position by position (`Mean`, `Gram`), `resamples_target = True` for one that puts a
  target of another shape on the output's grid itself (`Dice`, `FocalLoss`).
- A criterion on an optional package goes through `_require_optional`.
- `konfai/models/python` has no `__init__.py`, on purpose (`.claude/rules/packaging.md`).
