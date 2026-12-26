# benchmarks/perf: the numbers KonfAI publishes, from scripts

Every performance figure a page of this repository carries should come from one of these scripts,
run on a quiet machine, with the commit and the machine state written beside it. This folder is the
harness for that; `benchmarks/bench_streaming.py` stays where it is and the transform bench here
reuses it.

## Protocol (enforced, not promised)

1. **A quiet machine, or nothing.** `harness.machine_gate()` refuses to time when the 1-minute load
   is above 3, the power profile is not `performance`, the machine runs on battery (the GPU is then
   power-capped: its benches measured 1.3 to 1.8x slower), the GPU is in use by another process, or a
   process outside the run holds more than half a core. `--force` records the numbers anyway and
   stamps every warning into the result. The audit of 2026-09-06 measured a 2x spread on every
   absolute number from the profile and the load alone. Ratios measured back to back help compare
   paths on that machine, but are not portable limits across CPUs, filesystems or shared runners.
2. **A fingerprint beside every number.** Commit (and dirty flag), versions, CPU and its temperature,
   GPU and driver, power profile, load average, thread pin. `harness.fingerprint()`; written by `write_result`. The
   commit is this tree's, so the gate also refuses when the interpreter imports `konfai` from anywhere
   else (an editable install of another checkout, for instance): run from a worktree with that
   worktree on `PYTHONPATH`, or with its own environment.
3. **Warmup, then a median**: of the repeats for a run of seconds (three to five) and of the steps for
   a training step (200), every one kept in the JSON; of the calls that fit in a second for a call of
   milliseconds (`steady_ms`), the median alone. Device timing is synchronized (`cuda_timer`, CUDA
   events on both ends).
   A compiled variant runs on an inductor cache of its own: a process that loads a cached
   compilation steps faster than the one that compiled it (13.1 against 16.5 ms on the 2D example).
   A bench that times one thread (`startup`, `stages`, `reads`) holds the performance cores of a
   hybrid CPU (`hold_performance_cores`): on an efficiency core a millisecond read took 1.2 to 2.1 ms
   where it takes 0.9 on a performance one.
4. **Memory is the whole process tree** (`PeakSampler`, RSS at 50 ms and the process's own kernel
   high-water mark; children count) and the GPU's
   used memory (`GpuSampler`, 250 ms, baseline recorded): a working budget is not a cap on a process.
5. **Correctness is part of the timing**: a bench that produces an output compares it (voxels and
   geometry through SimpleITK, never bytes: the MHA header spelling differs between writers) against
   the reference before it reports a time.
6. **The framework's own clocks are parsed, not re-implemented**: `[KonfAI] startup ...`,
   `[KonfAI] epoch ...`, `[KonfAI] prediction ...`, `[KonfAI] sweep ...` (`parse_clock_lines`).
7. **Profilers are real ones**: `torch.profiler` for kernel time by family (`kernel_families`),
   `cProfile` for host time with the share of a named family (`cprofile_summary`), `tracemalloc`
   where a host allocation is the question, `nvidia-smi`/NVML for the device. `perf`, `nsys` and
   `ncu` are on this machine and documented per bench; `py-spy`, `memray`, `scalene` and
   `pyinstrument` are not installed and are named where they would add something.

## What to profile, with which tool (the map)

| Question | Bench | Tool | What the number is |
|---|---|---|---|
| What does a process pay before the first byte? | `bench_startup.py` | `python -X importtime`, RSS after import | import wall by top module (konfai, torch, dask, ngff_zarr), `konfai --help` wall, RSS |
| Where does one training step go, and what does autocast / channels_last do? | `bench_train_step.py` | CUDA events per phase, `torch.profiler` kernel families | ms per phase (h2d, forward, loss, backward, optimizer) fp32 / autocast / channels_last / both; kernel time by family |
| Where does an epoch go, host side? | `bench_train_epoch.py` | the trainer's `[KonfAI] epoch` clock, tree RSS, GPU peak, optional `cProfile` of the child | wall per phase (wait(data), forward, criteria, backward, validation), peaks; first vs second epoch |
| What does a resume cost, and does it pick up where the checkpoint left? | `bench_resume.py` | the `[KonfAI] startup` clock (checkpoint load is its own phase), `[KonfAI] epoch` lines, tree RSS | TRAIN then RESUME walls, checkpoint load, the resumed epoch; valid only when exactly the remaining epochs run |
| What does prediction cost, and does streaming change the result? | `bench_predict.py` | the loop's `[KonfAI] prediction` clock, tree RSS, GPU peak, SimpleITK voxel identity | whole-volume vs streamed (`KONFAI_STREAM_WORTH_THRESHOLD=0`): wall, phases, peaks, 0 differing voxels |
| What does evaluation cost outside its loop? | `bench_evaluate.py` | `[KonfAI] startup`, wall | wall vs loop |
| What does the framework add over a plain loop, and how does the region height matter? | `bench_transform.py` | `bench_streaming.py` reused, a 25-line numpy+h5py baseline, a budget sweep, `cProfile` share of the statistics scan | s/GiB over the naive loop, peak RSS, wall vs budget curve, the scan's share |
| What do TRANSFORM's other routes cost: a fold, copies, the whole-volume fallback? | `bench_transform_routes.py` | the `[KonfAI] done` and `sweep` clocks, tree RSS | wall per route on the Transform example's cohort; valid only when the done line reports the route and the outputs exist |
| Does a resample through a displacement field hold what it was given? | `bench_transform_field.py` | the `[KonfAI] held` line, SimpleITK voxel identity | one case warped through a smooth field per budget (256M, 512M, 1G): what the run held above the process floor against the budget, and 0 difference from SimpleITK's whole-volume resample; the plan prices a field as no displacement, so this is the route the plan does not see |
| What does one stage cost on a whole region, and does it still hold what it held? | `bench_stages.py` | a fresh process per stage pinned to one thread, the kernel's resident high-water mark reset before the call | per stage and stored dtype (`Normalize`, `Standardize`, `UnNormalize`, `Clip`, `Resample` linear, cubic and oblique, the coordinate walk): ms per call, float32 volumes held over the tensor handed in (a fact: within the bound written beside the scenario), voxels differing from the formula written plainly (a fact: 0) |
| What does a region read cost through `Dataset`, per layout an HDF5 store comes in? | `bench_reads.py` | wall of shuffled one-row reads and of one pass in whole chunks, each layout against the contiguous one | one volume stored contiguous, chunked unfiltered (small and large chunks), gzip and byte shuffle: ms per layout and h5py's own bytes on every read (a fact); raw `mha`, `nii` and `nrrd` whole reads versus one full window; NRRD versus MetaImage region reads; one-channel versus four-channel whole writes. Voxels must match. Times and their ratios are measurements, not fixed ratios for shared CI runners. |
| What does a training epoch cost when its patches are read from the store instead of held in RAM, per backend? | `bench_train_stream.py` | the trainer's `[KonfAI] epoch` clock (`wait(data)` against the rest), tree RSS | a fresh `konfai TRAIN` of the Segmentation example on synthetic cases per backend (`mha`, `mha-gz`, `h5`, `omezarr`) and regime (`loaded` at a 64G budget, `streamed` at 128M); a run that chose the other regime is rejected |
| Does a case reduction hold what its plan prices? | `bench_reductions.py` | the CUDA caching allocator's peak | per operator, dtype and member count, the fold's peak against the members, buffers and output the plan charges; a fact per fold that the peak stays within the price |
| How long is the test suite, and what does the thread pin do? | `bench_tests.py` | `pytest` wall and CPU-seconds, `OMP_NUM_THREADS` 1 vs unset | test-fast pinned/unpinned, CPU-s, failures |
| Chunked store, region height (2026-09-07, quiet: 1G 18.8 s, 2G 11.2 s, 4G 8.1 s, 8G 5.5 s, 16G 5.5 s; before the growth 24.5 / 17.5 / 8.7 / 5.9 / 7 s) | `bench_exaspim_budget.sh` | wall, peak RSS, the sweep clock, three slices against a reference | a 513x1331x1775 uint16 OME-Zarr chunked at 256^3 resampled through an ITK transform, one run per budget (`KONFAI_EXASPIM_BENCH` names the bench directory, which is not in the tree) |
| The apps against the tools they wrap, same input, torch and GPU | `bench_apps.py` | wall, whole-tree peak RSS, GPU memory added, the labels the output carries | one run per case (S/M/L) per tool after a warm-up; a manifest names the apps, the two command lines and the cases (`apps_manifest.example.json` is the shape; the inputs are not in the tree), the originals run in their own venv (`--venv`) |
| Not covered yet (next) | | | multi-GPU DDP (needs two cards), the data path in isolation (`__getitem__` per patch), backend read/write high-water marks |

## Traps the harness knows about

- `getrusage(RUSAGE_SELF).ru_maxrss` is inherited across `exec` on Linux: a child of a parent that
  imported torch reports the parent's 650 MB peak. A child measures its own peak from
  `/proc/self/status` (`VmHWM`); the parent measures the child's tree with `PeakSampler`.
- zsh does not word-split an unquoted `$VAR`: a flag list in a shell variable reaches Python as one
  argument. Use arrays or `${=VAR}` in shell wrappers.
- The MHA header is spelled differently by the streamed writer and by SimpleITK: compare voxels and
  geometry, never bytes.
- The framework's clock lines (`[KonfAI] startup|epoch|prediction|sweep`) print only above one second: a
  0.0 in a result means under a second, not zero.
- `cProfile` puts time on calls that did not take it: `bench_train_epoch.py --cprofile` reads 24 s for
  twenty `torch.flip` that take 0.09 s under a wall clock. A profile says where to look; only two wall
  clocks, run back to back, say what a change is worth.
- Temporary volume allocations can add page faults to a stage's arithmetic. `bench_stages.py`
  measures each stage's time and peak memory, and compares its values with the out-of-place formula;
  it does not time that reference formula.
- The framework pins its own threads (`rank_cpu_share`) and the pixi test tasks pin `OMP_NUM_THREADS=1`;
  a bare `pytest` does not, and the tests bench measures both states on purpose.

## Running

```bash
# the facts of a run, on any machine
pixi run --environment dev python benchmarks/perf/facts.py results/<host>/<run>.json
# one bench, on a quiet machine (the gate refuses otherwise)
pixi run --environment dev python benchmarks/perf/bench_train_step.py
# the series (run_all.BENCHES), sequentially, into results/<host>/<stamp>-<sha>.json + .md;
# bench_apps.py, bench_train_stream.py and bench_exaspim_budget.sh are run on their own
pixi run --environment dev python benchmarks/perf/run_all.py            # add --quick for a smoke pass
```

## Did this version slow down?

```bash
pixi run perf-check --against v1.9.1                   # this checkout against a release, about 15 minutes
pixi run perf-check --against v1.9.1 --only training   # one of its runs
pixi run perf-check --against old/bin --new new/bin    # any programs with the same command line
```

`perf-check` runs six public apps, one per path of the code, by the old version and the new one in turn (old, new, new,
old, old, new) on the same machine, and compares every stage the `[KonfAI]` clocks name, the wall and the peak memory. A
stage is slower when its median is more than 10 % higher **and** every new take is above every old one, twice: a
stage that looks slower is taken again. Anything else is noise. The table names what changed; every take is in the
JSON.

- It exits **0** when nothing is slower, **1** when a stage is, **2** when it cannot tell: a machine that is not quiet
  (checked before the first run and after each series), a run that failed. `--force` times anyway and
  exits 2.
- A side is a git revision, a checkout, or a folder of programs named `konfai`, `konfai-apps` and `impact-reg-konfai`
  (links will do) that take the same command line and print the same clocks. A run whose program a folder lacks
  is not compared, and the table says so.
- A revision and a checkout run in the current environment, which must hold what the registrations need
  (`itk-impact`, `itk-elastix`). `HF_HUB_CACHE` chooses the apps both sides read.

Every bench accepts `--force` (time on a busy machine, warnings recorded), `--repeats N` (`--steps`
for the training step, `--seconds` for the reads) and `--quick` (smaller inputs, one repeat: a smoke
test of the bench itself, never a number to publish). Results are git-ignored.

## Reading a result

A result is `{"bench", "fingerprint", "result"}`. Two results compare only when they come from one machine and one
session: the driver, the power profile and the load move a time more than most changes do. A series (`run_all.py`) checks the load once, before
its first bench: the load average a later bench records includes the series' own work, so it is kept
in the fingerprint and not compared. A `--force` result carries `"gate_warnings"`: it is a
diagnostic.

## Facts and times

A bench states two kinds of results. Its **facts** carry their expected value: the streamed route
wrote the voxels of the whole-volume route (`differing_voxels_whole_vs_stream == 0`), the transform
equals the plain loop to float32 rounding (`max_abs_diff_konfai_vs_naive <= 1e-6`), the sweep's held peak stayed
within its budget, a stage held no more volumes than its bound and returned the voxels of its plain
formula, every storage layout returned the reference voxels, no test failed. `facts.py RUN.json` checks them on any machine. Its
**times and memory** say what one machine measured; whether a version is slower than another is `perf-check`'s question.

In CI, `perf_pr_gate` runs the CPU lanes on a GitHub runner for every pull request touching `konfai/` or the benches
(`startup`, `transform`, `stages`, `reads`, `predict --synthetic`: random 256^3 cases and a seeded random model through
the Python API, so the two routes' identity is checked at scale with nothing to download). `facts.py` gates them; the
times are in the sticky comment, reported only.

## The numbers this folder was built to pin (audit of 2026-09-06, quiet machine, performance profile)

| Bench | Figure | Re-measured by |
|---|---|---|
| train step, 2D example | 39.5 ms fp32, 22.4 ms autocast (1.76x); backward 65 %, forward 30 %, criteria 4 %. This folder, 2026-09-07: 38.2 / 20.4 (1.88x) / channels_last 35.1 / both 17.0 ms (2.25x) | `bench_train_step.py` |
| train loop, 3D 64^3 toy | fp32 2.60 s, autocast 3.88 s, autocast + channels_last 2.23 s | none: the audit's own run |
| train step, SynthRAD 2025 Task 1 UNet++ (2.5D, batch 32 of 5x320x320, 26 M) | fp32 852 ms, autocast 521 (1.63x), channels_last 741 (1.15x), both 387 ms (2.20x) | this folder, 2026-09-07, `bench_train_step.py --model-classpath UNetpp:UNetpp5 --sys-path <clone>/KonfAI --shape 32,5,320,320` |
| train step, CURVAS ResidualEncoderUNet (3D, batch 2 of 128x160x160, 102 M) | fp32 1244 ms / 17.6 GB, autocast 617 (2.02x) / 9.6 GB, channels_last 1532 (0.81x), both 779 ms (1.60x): channels_last hurts this model | this folder, 2026-09-07, `--model-classpath Model:ResidualEncoderUNet --sys-path <clone>:<clone>/dynamic-network-architectures --shape 2,1,128,160,160 --steps 10 --profile-steps 0` (at 1x1x112x224x288 the channels_last variant ran 40 min at the VRAM limit without finishing) |
| prediction, 2D example | loop 4.1 s whole, 4.4 s streamed, voxel-identical | `bench_predict.py` |
| transform, 2 GiB h5 | 7.8 s / 1.14 GiB vs naive 4.0 s / 0.24 GiB; flat past 4-8 chunk rows. This folder, fresh processes, 2026-09-07: 7.4-7.9 s / 0.9-1.0 GiB vs 4.1-4.6 s / 0.23 GiB; sweep 15.6 / 10.9 / 9.1 / 7.6 / 7.7 / 7.8 / 7.6 s; statistics scan 2.4 s cumulative, 0.6 s own (not 72 %) | `bench_transform.py` |
| tests | test-fast 181 s unpinned, 21.6 s pinned (quiet). This folder under load 4-5: 116.5 vs 26.4 s, the three known failures listed | `bench_tests.py` |
| startup | `import konfai.trainer` 2.0 s, 604 MB; OME-Zarr chain +0.28 s idle | `bench_startup.py` |
