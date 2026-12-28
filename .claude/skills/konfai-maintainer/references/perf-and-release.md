# Performance review + release gate

## A/B protocol for a performance change

Never judge a KonfAI perf change by wall-clock alone: memory decides whether a case runs at all, and a
faster path that changes a voxel is a regression.

1. **Pin both sides.** Hold the app bundle, the input, and everything except the code under test identical.
   For core changes, pin `konfai` to two worktrees (main vs the branch) so a checkout switch can't perturb
   the run; propagate the pin through `mp.spawn` workers (env-gated `sitecustomize`).
2. **Byte-identity first.** A/B against the relevant kill-switch and require **0 mismatched voxels + identical
   geometry** before reading any timing:
   - `KONFAI_STREAMED_WRITES=0`: streamed vs whole-volume writer (the general control).
   - Confirm the path actually streamed via the writer fingerprint (a streamed MetaImage sink omits
     `CenterOfRotation`): this defeats the "silently disabled → trivially equal" false pass.
3. **Measure memory.** Peak host RSS over the process tree and peak VRAM (`nvml` `memory.used` over baseline,
   ~50 ms sampling). Report with the case shape, patch size, overlap, TTA, ensemble size, and cache/stream
   mode: a memory number without those is not reproducible.
4. **Interpret honestly.** Streaming wins only when the volume is large along Z, the accumulator (not the
   forward) is the VRAM bottleneck, and the channel count is modest. Say when a config lands on a
   non-window-bounded path (whole-volume / buffered / host-accumulate): do not claim a universal win.
5. **Watch for self-inflicted regressions.** A device/placement gate keyed on a *process-lifetime* CUDA peak
   demotes every case after the first big one to CPU; per-patch work that belongs per-case; a resident
   footprint that grows and pushes cases off the GPU-accumulate gate (which works *against* streaming).

## Release gate

The procedure and its commands are in `docs/source/development.md` ("Cutting a release"). Before the tag:

1. No pull request meant for this release is still open.
2. `pixi run check` and `pixi run --environment dev typecheck` are green.
3. The four sibling suites are green: `konfai-apps`, `konfai-mcp`, `konfai-studio`, `konfai-scout` (AGENTS.md §6).
4. `pytest tests/unit/test_packaging.py -m slow` is green. It tests the wheel, which is what users get, where the rest of
   the suite tests the source tree. `KONFAI_WHEEL=dist/` tests a wheel already built.
5. `pixi run perf-check --against vX.Y.Z`, the last release, names no slower stage on a quiet machine, or the release
   notes name it (`benchmarks/perf/README.md`).
6. If a public symbol changed: the Slicer checkouts were searched, and the contract tests pass.
7. `CHANGELOG.md` holds the section of this version, edited: the publish workflow fails without it.
8. Every bundle repository on Hugging Face holds the checkpoints its configs name, and is tagged `vX.Y.Z` once they are
   final: an app named without a version resolves to that tag.
