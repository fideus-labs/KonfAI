# Working out of core

Use region-readable storage and compatible transforms to process images larger than RAM.
This guide explains storage choices, memory settings and stages that require a whole volume.

```{raw} html
:file: ../_includes/scale-figure.html
```

A real read from AIND ExaSPIM specimen `822175` (CC BY 4.0): one coarse plane to find the field of view,
then one 512² region at full resolution and the same region of the mask. The 512² window is 0.50 MiB of the
1.98 GiB source. {ref}`The gallery <gallery-scale>` gives the command that writes these panels.

## A dataset that streams

```yaml
Dataset:
  dataset_filenames:
    - ./Dataset:omezarr
  memory_budget: auto
  batch_size: 2
  num_workers: 4
  Patch:
    patch_size: [64, 128, 128]
    overlap: 16
```

Prediction, evaluation and transform stream by default. With test-time augmentation, prediction loads a case
once for all the copies when that fits `memory_budget`: the region its chain reads, when a `Crop` lands a window
of the case, or the case whole. Training keeps the dataset in memory unless it is larger than `memory_budget`: set
a budget below the dataset's size to make training stream too.

The format decides how cheap a region read is:

| Format | Region reads |
| --- | --- |
| OME-Zarr, HDF5 | yes, natively (`omezarr@1` reads pyramid level 1) |
| DICOM series (`:dicom`) | yes, slice by slice |
| MetaImage, NIfTI, NRRD | yes; a compressed file (`.nii.gz`, compressed `.mha` or `.nrrd`) is first decompressed once per run into `~/.cache/konfai/decompressed` |
| GIPL, TIFF | correct but slow: the whole volume is decoded for every region |

Set `KONFAI_DECOMPRESSED_DIRECTORY` to put the decompressed copies on another disk (see
[compressed files](../reference/components/storage-backends.md#compressed-files)). An OME-Zarr dataset holds
one store per case and group (`Dataset/CASE_001/CT.ome.zarr/`); chunks much larger than your patches waste
reads, very small ones waste decompression time.

A public example needs no complete local copy: with `pip install "konfai[s3]"` and `FSSPEC_S3_ANON=true`, the entry
`s3://aind-open-data/exaSPIM_822174_2026-04-28_12-29-55_processed_2026-07-09_03-49-09:omezarr` streams
ExaSPIM specimen `822174` (513 × 1331 × 1775, CC BY 4.0) region by region. The large-images notebook on
{doc}`../examples/index` reads it. A store that does not sit in a `<root>/<case>/<group>` layout is named in a
[manifest](../reference/components/storage-backends.md#a-manifest-of-explicit-entries) instead.

## What to tune, in order

1. **`memory_budget`.** Give it what the machine can spare. A larger budget means larger regions and fewer
   repeated reads: on one 513 × 1331 × 1776 OME-Zarr volume, the same resampling takes 5 s at 4 GiB and 49 s
   at 256 MiB. `auto` takes 80% of the memory (or of the container's limit), split between processes. A bare
   number is GiB; `"24GB"` and `"512mb"` also work.
2. **`patch_size`.** A `0` on an axis lets KonfAI choose it: the whole axis when it fits, otherwise equal
   parts. Otherwise use the size your model needs.
3. **`batch_size`.** A prediction measures it when you leave it out and its patches share one shape. In training, start at 1 and raise it while
   watching speed and GPU memory.
4. **`overlap`.** Only as much as the borders need: more overlap is more reads and more forward passes.
5. **`num_workers`.** Raise it until the disk or the CPU is saturated.
6. **`pin_memory`.** Measure before keeping it: the copy to the GPU gets faster, but the step rarely does.

`memory_budget` limits the buffers KonfAI holds for your data, including the OME-Zarr chunk cache (a third of
it). Python, torch, the model and the workers come on top, so the peak memory of a run is the budget plus a
fixed floor.

## Two levels of patching

- **`Dataset.Patch`** cuts what the loader hands the model. Its keys:
  - `patch_size` (default `[128, 128, 128]`).
  - `min_size`: the least size of a free (`0`) axis, one per axis; a shorter case is padded up to it.
  - `overlap`: voxels, a fraction or a per-axis list; `null` means 20%.
  - `pad_value`: `null` pads with the minimum, `edge` with the edge voxel.
  - `extend_slice`: 2.5-D context when `patch_size[0] == 1`.
  - `placement`: where the patches of an axis sit. `pad` (the default) puts one every `patch - overlap` voxels,
    the last one cut at the volume's end and padded. `end` moves the last one back to end on the volume's last
    voxel. `spread` spaces them evenly from the first voxel to the last. Under `end` and `spread`, only an axis
    shorter than the patch is padded, on both sides. A port declares its source's placement.
- **`Model.ModelPatch`** cuts again inside the network: for a heavy part of the network, or a 2-D model
  inside a 3-D workflow. `patch_combine` blends the overlaps: `Mean`, `Cosinus`, `Trim` or `Gaussian`.

Start with `Dataset.Patch`. Add `ModelPatch` only when part of the network has its own memory or dimension
needs, as in the `examples/Synthesis` GAN (3-D blocks for the GAN, 2-D slices in the generator).

## Patch streaming

When every stage of a chain can work on a region, each patch reads only the part of the file it needs, and
the output is written slab by slab as it completes. KonfAI chooses the route from the chain. Stages that need
a whole volume and `OutputLayerDataset` require additional case-sized memory.

```{raw} html
<figure class="kf-diagram">
  <ol class="kf-flow" style="--n: 5" aria-label="One patch, from the file to the result">
    <li class="kf-over" style="grid-column: 1 / 4">per patch</li>
    <li class="kf-step"><span>Read</span><b>One region</b><small>only what the patch needs, from the file</small></li>
    <li class="kf-step"><span>Transform</span><b>The chain</b><small>runs on the region</small></li>
    <li class="kf-step kf-h-violet"><span>Infer</span><b>The model</b><small>one patch at a time</small></li>
    <li class="kf-over kf-h-steel" style="grid-column: 4 / 6">per slab</li>
    <li class="kf-step kf-h-steel"><span>Blend</span><b>Accumulate</b><small>overlaps blended</small></li>
    <li class="kf-step kf-h-steel"><span>Write</span><b>Slab by slab</b><small>as each one completes</small></li>
  </ol>
</figure>
```

Under `TRANSFORM`, peak memory follows `memory_budget`, not the volume:
`python benchmarks/bench_streaming.py --gib 16 --budget 1` reports the peak of a 16 GiB volume under a 1 GiB
budget ([Reproducing the numbers](#reproducing-the-numbers)).

### Faster than the original tools

Streaming also makes published models faster and lighter. Same weights, same GPU, against the original tools, on one
CT of 512 × 512 × 325 pixels (KonfAI 1.9.2, December 2026):

| Model | Time | Peak host RAM | Peak VRAM |
| --- | --- | --- | --- |
| TotalSegmentator, KonfAI | 28 s | 2.6 GiB | 9.4 GiB |
| TotalSegmentator, original | 121 s | 32.0 GiB | 11.7 GiB |
| MRSegmentator, five folds, KonfAI | 57 s | 2.6 GiB | 12.3 GiB |
| MRSegmentator, five folds, original | 428 s | 51.3 GiB | 15.9 GiB |

How each was measured is on the [MRSegmentator](https://github.com/fideus-labs/KonfAI/tree/main/apps/mrsegmentator) and
[TotalSegmentator](https://github.com/fideus-labs/KonfAI/tree/main/apps/totalsegmentator) app pages.

### Which chains stream

Each stage declares what it reads for one output voxel. A chain streams when every stage reads a bounded
region:

| Kind | Stages |
| --- | --- |
| the same voxel | `Argmax`, `Softmax`, `Sum` (over channels), `OneHot`, `MergeLabels`, `UnNormalize`, `Mask`, `Clip` with fixed bounds, `TensorCast` to `float32`/`float64` |
| a whole-volume statistic, read once | `Normalize`, `Standardize`, `Clip` with `'min'`/`'max'` bounds |
| a neighbourhood | `Dilate`, `Gradient` |
| a flip or permutation | `Flip`, `Permute`, `Canonical` (axis-aligned) |
| a sub-box | `Crop` |
| another grid | `Resample`, `Padding` |

Augmentations declare it per copy: flips, permutations, quarter turns, intensity changes, `Noise`, `CutOUT`,
`Translate`, free rotations and `Scale` stream; `Elastix` and `PlacedMask` load the volume.

A chain loads the whole volume when:

- a stage needs it (percentile `Clip` under a mask, `HistogramMatching`, `Canonical` on an oblique volume, a reduction
  over a spatial axis);
- a statistic comes after a stage that changes values, as in `[Clip, Standardize]`, where the statistic
  stored with the volume is not the one of `Standardize`'s input. Put a `Save` in between: the saved copy is
  written slab by slab once, and the rest of the chain streams from it;
- a neighbourhood is wider than half the region.

In training, prediction and evaluation, a statistic after a value-changing stage is measured once per case, then
the case streams. Where the case fits the memory budget, it is measured on the whole volume (the loader says how
many), and a prediction keeps that volume and reads its patches from it. Where it does not, it is measured region by
region: percentiles then take two passes over the case, a mean or an extremum one.

`transforms` defines case preprocessing, replayed on regions when streaming. `patch_transforms`
runs on each patch and accepts only same-voxel and statistic stages; a statistic there is the patch's own.

### The output

The output streams too: each slab is written when its patches are done, and inverse transforms
(`Canonical`, `Flip`, `Permute`, `Padding`, `Resample`) are applied slab by slab on the way out. This is
where streaming pays most: a multi-class probability map resampled back to the native grid can be tens of GB
whole.

The log says which path a case's output takes, `streamed`, `buffered` or `whole-volume`, and why, each reason once. A
case announced `streamed` whose stages cannot be planned region by region is then said `buffered`:

```text
[KonfAI] streaming: case 'CASE_000' takes the whole-volume path: <reason>.
```

The reasons of a `whole-volume` path: a test-time augmentation that flips the slab axis, a case too small to be worth it,
or a reduction that is not voxel-by-voxel. A stage that needs the whole volume, or a destination format without region
writes, takes the `buffered` path: the slabs are gathered in one buffer, and the rest runs from it. The patches of a
`whole-volume` case are assembled in memory, on the network's grid; its inverse transforms are still applied and
written block by block where the stages and the format allow it.
`KONFAI_STREAMED_WRITES=0` turns streamed writes off, to compare against.

### Is the result the same?

A streamed patch is identical to the same patch cut from the loaded volume for same-voxel, neighbourhood,
flip and crop stages. Two cases differ by a tiny, bounded amount:

- a statistic (`Mean`, `Std`) summed in another order, a few float32 units in the last place;
- a linear `Resample` through a rotation or a displacement field, on the GPU or on an oblique volume: about
  1e-5 of the data's range (within 1 on integer volumes).

Nearest, cubic and axis-aligned resampling are identical. A `Resample` with no map (a change of spacing or
shape, or a reference grid) is identical on any volume, sagittal, coronal or oblique included. The slab
height depends on the machine's budget, and changes nothing else.

## When it does not do what you expected

- **Memory still grows with the case.** A stage loads the whole volume. Check the tables above, or run that
  stage once through `Save` and stream from the saved copy.
- **OME-Zarr is slow.** Look at the chunk shape, the compression, the pyramid level, the workers and the
  overlap.
- **Seams in the output.** Add overlap and choose a `patch_combine`.
- **CUDA out of memory after the forward passes.** The output or the ensemble is the peak: reduce the output
  channels, the TTA or the ensemble size.

A successful run does not prove that it streamed. Measure the peak memory on a representative case.

## Reproducing the numbers

Every performance number in this documentation can be re-run with the scripts in
[`benchmarks/`](https://github.com/fideus-labs/KonfAI/tree/main/benchmarks).

- **Protocol** (`benchmarks/perf/`): a benchmark refuses to run on a busy machine (`--force` records anyway,
  with warnings). Each result records the commit, versions, CPU, GPU, driver and power profile. Time is the
  median of three runs after a warm-up. Host memory is the peak of the whole process tree, workers included.
- **Streaming**: `python benchmarks/bench_streaming.py --gib 16 --budget 1` builds a 16 GiB volume, runs a
  TRANSFORM chain on it under a 1 GiB budget, and prints the peak memory and the time. `--gib 4` (the
  default) is faster.
- **App tables**: `benchmarks/perf/bench_apps.py` measures an app and the original tool on the same cases, from a
  manifest that names them (`apps_manifest.example.json`). It needs the weights, the original tools and the cases,
  which are not in the repository. These are measurements on given cases, not a general promise: measure on
  yours.

## Next steps

- {doc}`../reference/components/storage-backends`: formats, layouts, and reading from object storage.
- {doc}`../config_guide/prediction`: batching, TTA, ensembles and output writing.
- {doc}`../config_guide/transform`: the plan a TRANSFORM run prints.
- {doc}`custom-models`: making a transform of your own stream.
