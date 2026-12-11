# Transform: the workflow that makes a dataset

`konfai TRANSFORM` reads a dataset, applies a chain of transforms, and writes a
dataset: it is the dataset-preparation workflow. Reach for it when what you
need is data rather than a prediction or a score.

This example has two configs, one for each direction in which the number of
cases can change.

| File | Shape | What it builds |
| --- | --- | --- |
| `Transform.yml` | N → 1 | One median template from a cohort that does not share a grid |
| `Transform_expand.yml` | 1 → N | Four drawn copies of every case |

Everything runs on CPU in under a minute, on ~3.5 MB of synthetic data this
directory generates. Nothing is downloaded.

## Run it

```bash
pip install "konfai[imaging]"                     # make_dataset.py writes .mha through SimpleITK
python make_dataset.py                            # ./Raw/<case>/CT.mha, 6 cases

konfai TRANSFORM --config Transform.yml --plan    # read the plan first
konfai TRANSFORM --config Transform.yml           # ./Template/template/CT_template.mha

konfai TRANSFORM --config Transform_expand.yml    # ./Augmented/<case>_r01..r04/
```

`--plan` does not write the dataset, but it is not read-only: it opens a region write on
each destination and removes it, so the output store itself may be created.

## What the cohort looks like, and why that matters

`make_dataset.py` writes six volumes that agree on nothing: extents differ by
a few voxels, spacings by up to 30%, origins by more than a voxel. A cohort as
acquired usually looks like that, and `Reduce` refuses it as stored:

```text
case 'CASE_001' lands on extent [44, 60, 52] where 'CASE_000' lands on [48, 56, 56]
```

`Resample: {reference: ...}` puts every member on one named member's grid
(extent, spacing, origin and direction). `grid: strict` then passes because the
cohort really is on one grid, not because the check was relaxed.

```{warning}
`grid: shape_only` and `grid: reference:<case>` will happily average volumes
that do not overlap. The result still looks like a volume. Put the cohort on one
grid first.
```

## Read the plan first

`--plan` prints the route and its estimated working set, then stops before
producing the dataset. For the supplied configuration:

```text
  CT -> CT_template (Clip -> Resample -> Reduce -> Write Template/:mha): REDUCE 6 case(s) -> 1 output 'template': REDUCE
    24.3 resident region(s) of 48 row(s) = 0.01 GiB  (every case resident per region)
    peak ~= 14.77 MiB vs the regions' share of the budget, 953.67 MiB of 1.86 GiB per rank
```

The resident-region figure includes the cases and the buffers used to resample
and reduce them. `Median` needs all six members to select the middle values.
`Mean` can fold them one at a time: change `operator` to `Mean` and compare the plan.

The plan also reports how much of the reference each member actually covers:

```text
NOTE: case 'CASE_005' covers 76.4% of reference 'CASE_000'; the rest of what it writes is fill (0)
```

Read that note. A member that covers 60% of the reference contributes fill to
nearly half the template, and nothing in the written volume would look wrong.

## Where the cardinality changes

In `Transform.yml`, everything above `Reduce` runs once per case and everything
below it runs once, on the folded result:

```yaml
Clip: {min_value: 0.0, max_value: 400.0}      # per case
Resample: {reference: CASE_000, ...}          # per case
Reduce: {operator: Median, output: template}  # <- N becomes 1 here
Write: {dataset: ./Template:mha}              # once
```

Only voxel-local stages may follow a `Reduce`, because each is handed one
*region* of the result. Anything reading across space belongs in a second chain
that reads the written template back.

`Transform_expand.yml` is the mirror image: `Expand` marks where one case
becomes four, and the draws go **after** it. A draw declared before the marker
would be applied once per case, which is a random transform rather than an
augmentation, so the run refuses it.

Because `Brightness` is pointwise, the four copies share a single read pass over
the source: the plan says `4 STREAM (shared read pass), 0 STREAM (own pass)`. A draw that moves voxels
around (`Rotate`, `Flip`) cannot share it, and each copy gets its own pass.

## Reproducibility

`manual_seed` in `Transform_expand.yml` makes an image chain and its mask chain
draw the *same* copies when both start from the same grid with the same spatial
stages before `Expand`, use the same `Expand` (`nb`, `pattern`, and the same `seed`
or none) and list the same spatial draws with the same parameters in the same order. Each chain derives its draws
from `(seed, the case's name, the draw's class and its rank among the draws of
that class)`, so the two agree, and a case keeps its copies
whatever subset of the cohort a run covers.

Always set the seed. A mask rotated by a different angle than its image ruins
the dataset without raising an error.

## Next

- The full reference: [TRANSFORM configuration](https://konfai.readthedocs.io/en/latest/config_guide/transform.html)
- Chains that embed a trained model (`KonfAIInference`), streaming rules and the
  memory budget are all documented there.
