# Proving a port

## Run the authors' code

- Untouched, at the pin, in an environment of its own, outside KonfAI. When the original one no longer installs (an old
  Python, an old CUDA), make it with `uv venv -p <version>` and map the names that are gone at import time; never edit
  their files. `REPORT.md` says which versions ran.
- On the cases the app is compared on, in the units the method expects, with the authors' own command: at its defaults
  first, then at every setting the app offers ("Every setting").
- Twice, to know its spread. A GPU run, dropout, a random sampling or a parallel sum can each change the result.
- Give it the memory it wants: an original often holds the whole case several times over.
- Their downloader no longer answers: fetch the weights by hash and replace, at run time, the function that looks for them.
- A patch to their code does not reach worker processes they start: put it in a `sitecustomize.py` on `PYTHONPATH`.

## Compare

`konfai-apps compare OUTPUT EXPECTED` reads the two volumes as they were written and holds one to the other; its limits
are in `docs/source/reference/cli.md`. Give `--again` the second run of a method that does not repeat itself, and
`--as instances` for instance maps, whose numbers mean nothing, `--as labels` for a label map stored as floats, which is
otherwise measured as an image.

- Run the app with the settings of the authors' run: `default_tta` in `app.json` when they mirror the case, `--ensemble 1` against one fold.
- EXPECTED is on the case's grid, in the app's own label numbers and units. A step between the two (a map brought back to
  the image's grid, labels renumbered) belongs to the comparison: write down what it is.
- Read the result:
  - few voxels apart, all on boundaries, every large structure above 0.98: faithful;
  - over the limit but on boundaries: usually one step KonfAI does another way. Run the authors' code with that step
    switched to the port's: the share it explains is the step's cost. Thin structures move with any change of the input:
    measure how far the authors' own result moves under a small one;
  - apart inside structures: a step differs. Find it;
  - an image 1e-4 apart: `full_precision_outputs` is missing, or TF32 is on for one side only.
- Two runs of one port on a shared GPU can be 1e-5 apart: run them back to back before blaming a change.

## Every operation

Equal results on a few cases do not say that both codes do the same thing: a clipping left out shows only on an image with
outliers, a resampled orientation only on a tilted one. Once the port is written, read both codes again side by side,
theirs at the pin, in the order a case goes through them, from the reader to the file written:

- one line an operation, with the file and line on each side, and its verdict: the same, the same result written another
  way, different, missing, or added;
- the branches the cases at hand do not take too: thick slices, a tilted image, a single slice, an empty mask, an image
  smaller than the window;
- an operation written another way is held to theirs on its own, both functions on one small array of the case's type that
  holds what can part them: ties (`round` against `floor(x + 0.5)`), zeros, the bounds of a clip, the edge of a window;
- one that is different, missing or added is brought to theirs. Where that cannot be done, the port is not the authors'
  method there: the report says so, with when it shows and what it costs.

Have it read by someone, or an agent, who did not write the port.

## Every setting

The same result at the defaults does not say that the settings mean the same: a threshold can be `>` on one side and `>=`
on the other, an overlap be rounded to another step, a preset leave a stage out. On one case where the method finds
something:

- every preset of the app, against the authors' tool with those settings;
- every setting `konfai-apps show` lists that their tool has too, and `--patch-size` and `--tta` when it has theirs, moved
  from its default on both sides: a number once on each side its range allows, a choice at each of its values;
- a setting their tool lacks has nothing of theirs to be held to: move it too, against the app's own default, and say in
  the report that it is the app's own;
- several moved together, with the copies on, for what only shows between them;
- in the browser too: the page's result with each setting it offers moved, against the port's; the report names those not
  run.

What two values cannot show (`>` against `>=`, a rounding) is read in both codes, or tried at a value the case takes
exactly. When the authors have the setting, moving it should change their own result: give that number beside the port's
distance, and when it is 0, take a case the setting does change, or say that none was found. A value their tool takes
and the port cannot follow is refused by the app or named in the report, never answered with something else.

## Every feature runs

`konfai-apps check APP -i CASE --gt REFERENCE -o DIR`. It says that each feature runs, not that the app is right: that is
`compare`. A large network on the CPU: `--no-fine-tune`, and the fine-tune line is then still to prove on a GPU.

## Memory that does not grow with the case

Measure the peak RAM and VRAM on the largest case, then on it grown twice. Scripts in
[../scripts/](../scripts/), run from the repository's root:

1. **Grow it**: `python .claude/skills/konfai-port/scripts/grow.py CASE GROWN.nii.gz s` writes the case and its mirror end
   to end along the axis KonfAI sweeps (the body's long axis, after `Canonical`). `pads` adds air instead, for an app that
   crops to an organ, which a mirror would double. Grow a mask with its image.
2. **Run both**: `python .claude/skills/konfai-port/scripts/measure.py RUN.json -- konfai-apps infer APP -i CASE -o out --gpu 0`
   (Linux), in a scope of its own (`systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0`): `cgroup_peak_gib`
   is then the exact peak of the RAM, page cache included (outside one, it is the whole session's). The sums and the VRAM are polled.
3. **Read it**: within 10 % or 0.5 GiB of each other, the app is bounded. Otherwise the log names what holds the case
   ("materialized whole", "read whole once", "takes the whole-volume path"). Run the pair again with
   `KONFAI_STREAM_WORTH_THRESHOLD=0`: flat then, KonfAI chose to hold a small case whole; still growing, a stage holds it.
4. **Grow it four times** before blaming a stage: KonfAI sizes its batch and its reads to the memory it is given, so a
   peak can rise from one size to two and stop there. `Plan.json` gives every stage's locality.

Bounded along the slices is not yet bounded: the streamed window holds whole planes. Grow the plane once too, along
each of the two axes that `s` did not take (grow.py prints the one it took).

To claim a smaller card than the one at hand, KonfAI must see its size: `PYTHONPATH=.claude/skills/konfai-port/scripts/sim10g`
makes NVML and torch report a 10 GB card, with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
`PYTORCH_CUDA_ALLOC_CONF=per_process_memory_fraction:<9.69 GiB over the card>` (torch 2.12 takes it, an older one may not).
