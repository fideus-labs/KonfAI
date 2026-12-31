# How streaming works

*Streaming* is reading an image and writing its result piece by piece, so that it never has to be whole in memory.
{doc}`../usage/large-images` says what to set. This page says when KonfAI does it.

## One patch, from the file to the result

Each patch reads only the part of the file it needs. The output is written in slabs, each as soon as its patches are done.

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

KonfAI chooses the route by itself: it streams when every transform can work on a region, and when the image is large enough
for it to be worth it. In a training, it streams when the dataset is larger than `memory_budget`. With test-time
augmentation, a prediction loads the image once for all the copies when it fits.

(which-chains-stream)=
## Which transforms stream

A list of transforms streams when each of them reads a limited region for one output pixel:

| It reads | Transforms |
| --- | --- |
| the same pixel | `Argmax`, `Softmax`, `Sum` (over channels), `OneHot`, `MergeLabels`, `UnNormalize`, `Mask`, `Clip` with fixed bounds, `TensorCast` to `float32`/`float64` |
| the same pixel and a statistic of the image, read once | `Normalize`, `Standardize`, `Clip` with `'min'`/`'max'` bounds |
| a neighbourhood | `Dilate`, `Gradient` |
| a flip or permutation | `Flip`, `Permute`, `Canonical` (axis-aligned) |
| a sub-box | `Crop` |
| another grid | `Resample`, `Padding` |

Among the augmentations, flips, permutations, quarter turns, intensity changes, `Noise`, `CutOUT`, `Translate`, rotations and
`Scale` stream. `Elastix` and `PlacedMask` load the image.

The whole image is loaded when:

- a transform needs it: a percentile `Clip` under a mask, `HistogramMatching`, `Canonical` on an oblique image, a reduction
  over an axis;
- the neighbourhood a transform reads is wider than half the region;
- in `TRANSFORM`, a statistic comes after a transform that changes the values, as in `[Clip, Standardize]`. Put a `Save`
  between the two ({doc}`../config_guide/transform`).

In a training, a prediction or an evaluation, that last case is no problem: the statistic is measured once per case, in
memory when the case fits the budget and by region otherwise, and the case then streams.

`patch_transforms` run on each patch, so a statistic there is the one of the patch.

## The output

The log says once how the output of a case is written, and why:

| The log says | Meaning |
| --- | --- |
| `streamed` | Slab by slab. The least memory. |
| `buffered` | A transform needs the whole output, or the format cannot be written by region: it is gathered in memory, and the rest goes on from there. |
| `whole-volume` | The patches are assembled in memory: the case is small, a test-time copy flips the axis of the slabs, or the reduction is not pixel by pixel. |

The transforms that bring the output back to the grid of the input (`Canonical`, `Flip`, `Permute`, `Padding`, `Resample`)
are also applied slab by slab. `KONFAI_STREAMED_WRITES=0` turns streamed writing off, to compare.

## Is the result the same?

Yes for most transforms: a streamed patch has the same values as the patch cut from the whole image. Two cases differ
slightly:

- a mean or a standard deviation, summed in another order: the last digits of a float32;
- a linear `Resample` through a rotation or a displacement field, on the GPU or on an oblique image: about 1e-5 of the range
  of the image, or 1 on images of integers.

The height of the slabs depends on the memory of the machine, and changes nothing else.
