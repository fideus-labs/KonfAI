# Transform

`konfai TRANSFORM` prepares a dataset: it reads images, applies a list of transforms and writes new images. This example has
two configs:

| File | It makes |
| --- | --- |
| `Transform.yml` | one median image from six cases |
| `Transform_expand.yml` | four random copies of each case |

It runs on the CPU in about a minute, on images that a script writes. `Transform_demo.ipynb` runs it cell by cell.

## Run it

```bash
git clone https://github.com/fideus-labs/KonfAI.git
cd KonfAI/examples/Transform
pip install "konfai[imaging]"
python make_dataset.py                            # ./Raw/<case>/CT.mha, 6 cases

konfai TRANSFORM --config Transform.yml --plan    # read the plan first
konfai TRANSFORM --config Transform.yml           # ./Template/template/CT_template.mha

konfai TRANSFORM --config Transform_expand.yml    # ./Augmented/<case>_r01..r04/
```

## Images that do not share a grid

The six images have different sizes, spacings and origins, as acquired images do. `Reduce` refuses to merge them as they are:

```text
case 'CASE_001' lands on extent [44, 60, 52] where 'CASE_000' lands on [48, 56, 56]
```

So `Resample: {reference: CASE_000, …}` comes first, and puts every case on the grid of one of them. `grid: strict` then
checks that they match.

```{warning}
`grid: shape_only` and `grid: reference:<case>` skip that check, and average images that may not overlap.
```

## Read the plan first

`--plan` says how each case would be processed, and the memory it needs:

```text
  CT -> CT_template (Clip -> Resample -> Reduce -> Write Template/:mha): REDUCE 6 case(s) -> 1 output 'template': REDUCE
    24.3 resident region(s) of 48 row(s) = 0.01 GiB  (every case resident per region)
    peak ~= 14.77 MiB vs the regions' share of the budget, 953.67 MiB of 1.86 GiB per rank
```

`Median` needs the six cases together. `Mean` takes them one at a time: change `operator` and compare the plans.

The plan also says how much of the reference each case covers:

```text
NOTE: case 'CASE_005' covers 76.4% of reference 'CASE_000'; the rest of what it writes is fill (0)
```

Read this note: a case that covers little of the reference adds zeros to the result.

## What runs once, and what runs per case

In `Transform.yml`, the transforms before `Reduce` run on each case, and those after it once, on the result:

```yaml
Clip: {min_value: 0.0, max_value: 400.0}      # per case
Resample: {reference: CASE_000, ...}          # per case
Reduce: {operator: Median, output: template}  # the six cases become one image
Write: {dataset: ./Template:mha}              # once
```

After a `Reduce`, only transforms that work on each pixel alone are accepted. For any other, read the written image in a
second run.

In `Transform_expand.yml`, `Expand` makes the copies, and the random transforms go after it.

`manual_seed` makes the copies the same at each run. Always set it. An image and its mask get the same copies when their
two lists match: [the conditions](https://konfai.readthedocs.io/en/latest/usage/making-data.html).

## Next

- [Prepare a dataset](https://konfai.readthedocs.io/en/latest/usage/making-data.html): the same, as a guide.
- [Transform configuration](https://konfai.readthedocs.io/en/latest/config_guide/transform.html): every key.
