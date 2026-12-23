---
name: konfai-maintainer
description: >-
  Review or release changes to KonfAI itself (core, konfai-apps, konfai-mcp, konfai-studio, konfai-scout). Use to judge
  whether a framework change is safe to merge, prove a streaming, geometry or performance change, check compatibility
  with Slicer and the Hugging Face bundles, publish an app bundle, or prepare a release. To run workflows, use
  konfai-cli; to run experiments through MCP, konfai-experiments.
---

# Maintaining KonfAI

The invariants are in `AGENTS.md` and in the rule files of `.claude/rules/` it names. This skill says how to **prove**
a change respects them, and how to release.

## Reviewing a change

1. Read the rule file of each area the diff touches, then the whole of each changed function, not the hunk.
2. Prove the invariant at risk with the check of [references/review-checklist.md](references/review-checklist.md): a
   green suite does not cover it all (AGENTS.md §7d).
3. For a performance change, follow [references/perf-and-release.md](references/perf-and-release.md): identical output
   first, then memory, then time.
4. For a public symbol, search the Slicer checkouts (`.claude/rules/apps.md`).

## Releasing

`docs/source/development.md` ("Cutting a release") gives the commands. Before the tag, everything in the release gate
of [references/perf-and-release.md](references/perf-and-release.md) is green.

## Publishing a bundle

[references/bundles-and-publishing.md](references/bundles-and-publishing.md).

`scripts/check_env_doc_parity.py` lists the `KONFAI_*` variables the code reads and the documentation leaves out.
