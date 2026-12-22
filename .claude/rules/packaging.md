---
paths:
  - "pyproject.toml"
  - "**/pyproject.toml"
  - "**/setup.py"
  - "MANIFEST.in"
  - ".github/workflows/**"
  - "CHANGELOG.md"
---

# Packaging and release

- Versions come from the git tag (`setuptools_scm`): never write one by hand.
- `konfai/models/python` is a PEP 420 namespace package, without `__init__.py`, and the catalog `.yml` files are
  package data. Either breaks the wheel in silence: `pytest tests/unit/test_packaging.py -m slow` installs it and
  checks.
- Sibling packages pin each other through `_sibling` in their `setup.py`: exact at a tag, a floor from a working tree.
  A new package keeps that helper.
- `konfai-mcp` and `konfai-studio` ship as wheels only: an sdist would lack the examples of one and the built front of
  the other.
- The release procedure is `docs/source/development.md` ("Cutting a release"), and what must be green before the tag
  is in `.claude/skills/konfai-maintainer/references/perf-and-release.md`.
