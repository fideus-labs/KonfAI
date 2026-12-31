# Prepare a dataset

`konfai TRANSFORM` reads the images of a dataset, applies a list of transforms to each case and writes a new dataset: the
same spacing for every case, another format, clipped intensities, or several cases merged into one.

```bash
konfai TRANSFORM --config Transform.yml --plan   # print what it would do
konfai TRANSFORM --config Transform.yml          # do it
```

A case already written is skipped, so a run that stopped can be started again. An image larger than your memory is
processed piece by piece, unless a transform needs the whole of it: `--plan` says so.

## Prepare every case

This `Transform.yml` brings every CT to a spacing of 1 mm and writes OME-Zarr:

```yaml
Transformer:
  name: RESAMPLE_TO_ISO
  Dataset:
    dataset_filenames: [./Raw:mha]
    groups_src:
      CT:
        groups_dest:
          CT_iso:
            transforms:
              Resample: {spacing: [1.0, 1.0, 1.0]}
              Write:    {dataset: ./Out:omezarr}
```

It writes `./Out/<case>/CT_iso.ome.zarr/` for each case. The transforms run in the order of the list, and `Write` ends it.
{doc}`../reference/components/transforms` lists them.

## Merge the cases into one image

`Reduce` combines all the cases pixel by pixel into one image, such as the median of a population. The transforms before it
run on each case, those after it on the result.

```yaml
transforms:
  Resample: {reference: atlas_000, reference_group: CT, transforms: {reg: false}}
  Reduce:   {operator: Median, output: template, grid: strict}
  Write:    {dataset: ./Template:mha}
```

`Resample` first puts every case on the grid of `atlas_000`, through a registration computed before (`transforms:`), so that
the same pixel is the same place of the body in every case. `grid: strict` checks that the grids match.

<ul class="kf-example-grid kf-example-grid--compact" aria-label="Four registered pelvis CT cases merged into one image">
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/capabilities/fold-source.png"><img src="../_static/gallery/capabilities/fold-source.png" alt="One of the four pelvis CT cases of the dataset." width="460" height="460" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">IN</span><strong>One of four cases</strong><span>Each carried onto the reference by its own registration.</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/capabilities/fold-median.png"><img src="../_static/gallery/capabilities/fold-median.png" alt="The median template built from the four registered cases." width="460" height="460" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">OUT</span><strong>Median template</strong><span>One image, whatever the number of cases.</span><span class="kf-example-stats">operator: Median</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/capabilities/fold-std.png"><img src="../_static/gallery/capabilities/fold-std.png" alt="Standard deviation of each pixel over the cases: high at the body outline, low in the aligned interior." width="460" height="460" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">OUT</span><strong>Where the cases differ</strong><span>Same chain, one word changed.</span><span class="kf-example-stats">operator: Std</span></figcaption></figure></li>
</ul>

`operator` says how they are combined: `Mean`, `Median` or `Std` for intensities, `Vote` for label maps, `Concat` to stack them.

<ul class="kf-example-grid kf-example-grid--compact" aria-label="The same label maps merged with Vote and with Mean">
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/capabilities/fold-vote.png"><img src="../_static/gallery/capabilities/fold-vote.png" alt="Label maps merged with Vote: each structure keeps one label." width="460" height="460" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">Vote</span><strong>Labels that exist</strong><span>For each pixel, the label most cases agree on.</span><span class="kf-example-stats">KEEPS uint8</span></figcaption></figure></li>
  <li><figure class="kf-example-card"><a class="kf-example-media" href="../_static/gallery/capabilities/fold-labelmean.png"><img src="../_static/gallery/capabilities/fold-labelmean.png" alt="The same label maps merged with Mean: structures smeared into labels that were in no input." width="460" height="460" loading="lazy" decoding="async"></a><figcaption><span class="kf-example-step">Mean</span><strong>Labels that do not</strong><span>The average of labels 16 and 17 is 16.5, a structure nobody has.</span><span class="kf-example-stats">float32 · 82 DISTINCT VALUES</span></figcaption></figure></li>
  </ul>

The same four label maps, twice: use `Vote` for labels, because a mean of labels is not a label.

## Turn one case into many

`Expand` does the opposite: it makes several copies of each case. The transforms before it run once per case, those after it
once per copy.

```{raw} html
<div class="kf-diagram kf-fans">
  <figure class="kf-fan">
    <figcaption>Reduce: N cases to one</figcaption>
    <div>
      <ul><li>case 1</li><li>case 2</li><li>case N</li></ul>
      <svg viewBox="0 0 12 6" preserveAspectRatio="none" aria-hidden="true"><path d="M0 1 12 3M0 3h12M0 5 12 3"/></svg>
      <b>Reduce</b>
      <i class="kf-arrow" aria-hidden="true"></i>
      <ul><li>one image, named by <code>output</code></li></ul>
    </div>
  </figure>
  <figure class="kf-fan kf-h-violet">
    <figcaption>Expand: one case to N</figcaption>
    <div>
      <ul><li>one case</li></ul>
      <i class="kf-arrow" aria-hidden="true"></i>
      <b>Expand</b>
      <svg viewBox="0 0 12 6" preserveAspectRatio="none" aria-hidden="true"><path d="M0 3 12 1M0 3h12M0 3 12 5"/></svg>
      <ul><li>copy 01</li><li>copy 02</li><li>copy N</li></ul>
    </div>
  </figure>
</div>
```

This writes eight rotated copies of each case:

```yaml
transforms:
  Clip:   {min_value: 0.0, max_value: 400.0}   # once per case
  Expand: {nb: 8, pattern: "{name}_r{a:02d}"}
  Rotate: {a_min: -15, a_max: 15}              # per copy
  Write:  {dataset: ./Augmented:omezarr}
```

**An image and its mask** get the same rotation in copy `k` when both lists have:

- the same starting grid, and the same changes of geometry before `Expand`;
- the same `Expand` (`nb`, `pattern`, and `seed` if you set one);
- the same random transforms, with the same values, in the same order;
- the same `manual_seed`, if they are in two runs and `Expand` has no `seed`.

A list holds one `Reduce` or one `Expand`, not both. To make copies and then merge them, use two runs.

## Write for another tool

`:itktransform` writes a displacement field as an ITK transform file, which 3D Slicer opens:

```yaml
transforms:
  Write: {dataset: ./Fields:itktransform}   # -> ./Fields/<case>/DVF.h5
```

For OME-Zarr, `scale_factors: [4]` in `Write` also writes the reduced levels that a viewer needs.

## Read the plan

`--plan` says for each case how it would be processed:

```text
  CT -> CT_iso: 120 case(s) -- 100 STREAM, 18 LOAD, 2 WHOLE-VOLUME, 0 SKIP (output already written)
```

`STREAM` cases are processed piece by piece, and `LOAD` cases fit in memory. `WHOLE-VOLUME` means that a transform needs the
whole image: the plan names it. {doc}`../config_guide/transform` explains each word, and what to do.

## In Python

The same workflow is a function, which takes the transforms as a list:

```python
import konfai
from konfai.data.transform import Reduce, Resample, Write

konfai.transform("template", "./Cohort:mha",
    {"CT": {"CT": [Resample(reference="atlas_000", reference_group="CT"),
                   Reduce(operator="Median", output="template", grid="strict"),
                   Write(dataset="./Template:mha")]}})
```

`konfai.plan_transform(...)` takes the same arguments and returns the plan
without running anything. See {doc}`python-api`.

## Next

- {doc}`../examples/transform`: both configs, ready to run on images they write themselves.
- {doc}`../config_guide/transform`: every key of `Transform.yml`.
- {doc}`large-images`: images larger than memory.
