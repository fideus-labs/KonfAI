---
paths:
  - "konfai-scout/**"
---

# KonfAI Scout

What it does and the report's schema: `konfai-scout/docs/how-it-works.md` and `konfai-scout/docs/report.md`.

- Scout depends on `konfai` alone and takes from it the geometry, the region reads, the warping and **every metric**.
  It adds the viewer, the tools, the loop, the report and the providers.
- The rules on evidence are enforced by code (`note`), not by the prompt: an error cites a view that shows its box, a
  figure comes from a cited measurement, a confirmation needs a value past its threshold (`DEFAULT_THRESHOLDS`). Do
  not move one into the prompt.
- The model is blind by default to the case's name, its notes and its prior scores.
- Images leave the machine only under `allow_cloud_images`. The `regions` and `counts` levels of `export` never carry
  what identifies the case: its name, a path, an image, free text.
- `synthetic.py` builds clean cases beside the planted ones: count the defects invented there when you change the
  loop.
