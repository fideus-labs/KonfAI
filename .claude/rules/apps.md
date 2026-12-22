---
paths:
  - "konfai-apps/**"
  - "apps/**"
  - "konfai/__init__.py"
---

# Apps, Slicer and Hugging Face bundles

- `konfai-apps` and `apps/impact_reg` also import private helpers of `konfai` (from `konfai.api`,
  `konfai.utils.config`, `konfai.utils.dataset`, `konfai.data.patching`, ...): search both before renaming one.
- **Slicer.** Before changing a name, a parameter or an attribute of `konfai_apps.app_repository`, or any public symbol
  of `konfai`, search the SlicerKonfAI and SlicerImpactReg checkouts. The contract tests do not list every symbol they
  use (`MEMBERS_ATTRIBUTE` and `DISPLACEMENT_FIELD_ATTRIBUTE` are missing). Dropping
  `current_free_vram` broke Slicer once, with no error here. An object Slicer passes in (its own `RemoteServer`) is
  duck-typed. The flags of the command and the JSON it prints are pinned by
  `konfai-apps/tests/test_slicer_cli_json_contract.py`.
- **Bundle configs name classes relative to the bundle** (`ResidualEncoderUNet.yml`, `Model:RegistrationNet`), never
  by a module path inside KonfAI. Validate a bundle on a copy: reading its config rewrites it.
- An app named without a version resolves to the tag `v<konfai-apps version>` of its repository, else `main`.
- The packages an app may never replace (`torch`, `konfai`, ...) are matched by PEP 503 canonical name. What their
  dependencies pull in is not policed: do not document it as if it were.
