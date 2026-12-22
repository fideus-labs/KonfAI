---
paths:
  - "konfai/utils/config.py"
  - "konfai/config_schema.py"
  - "konfai/api.py"
  - "konfai/main.py"
  - "tests/unit/test_config*.py"
  - "tests/unit/test_api.py"
---

# Config binding and the Python API

- The file is written once, when the workflow is built, by a temporary file and `os.replace`. A build that fails
  leaves it byte-identical, except under `--init`. A reader must never see a truncated file and bind every default.
- Everything a workflow reads from its file is bound at construction: a key a later callable would read is reported as
  unknown (TRANSFORM refuses it, the other workflows warn).
- A union-typed key needs a test with a value of a later member: coercion follows the declaration order, and
  `overlap: 0.25` once bound `0`.
- A `dict[str, X]` whose keys name components is registered in the `chains` table of `config_schema.py`, or the schema
  refuses the arguments of those components.
- `konfai.api` copies a caller's config file before reading it, restores the `KONFAI_*` environment and the memory
  budget around the call, and raises `KonfAIError` for a refusal: only the CLIs catch it and exit.
- A model YAML named by a relative path resolves beside the config that names it. An entry point that writes a config
  elsewhere makes that path absolute first, as `_config_copy` does.
- A new workflow kind touches several maps of core: `_COMMANDS` and `_INIT_TARGETS` in `main.py`, `State`, `api.py`.
  Extend these tables rather than adding a registry.
- A change of binding comes with its documentation (`docs/source/config_guide/`) and a case in
  `tests/unit/test_config.py`.
