# Large images

An image larger than memory can be trained on, predicted, scored and prepared. KonfAI keeps in memory what fits, because it
is the fastest, and reads the rest piece by piece. This page says what to set. {doc}`../reference/streaming` explains how it
works.

```{raw} html
:file: ../_includes/scale-figure.html
```

Specimen `822175` of the AIND ExaSPIM project (CC BY 4.0): one coarse plane of the whole image, then a region of 512 × 512
pixels at full resolution, 0.50 MiB read out of 1.98 GiB. {ref}`The gallery <gallery-scale>` gives the command.

## 1. Use a format that is read by region

| Format | Reading a region |
| --- | --- |
| OME-Zarr, HDF5 | Reads that region only. The best choice for a very large image |
| DICOM series | Reads the slices it needs |
| MetaImage, NIfTI, NRRD | Reads that region only. A compressed file (`.nii.gz`) is first decompressed on disk, once per run |
| GIPL, TIFF | Reads the whole image each time |

{doc}`../config_guide/transform` converts a dataset to OME-Zarr. Choose chunks close to the size of your patches.
`KONFAI_DECOMPRESSED_DIRECTORY` puts the decompressed copies on another disk.

## 2. Set the patch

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

Prediction, evaluation and `TRANSFORM` then read by region when it is needed. A training does it when the dataset is
larger than `memory_budget`.

## 3. Adjust, in this order

1. **`memory_budget`**: give it what the machine can spare. The same resampling of a 513 × 1331 × 1775 image takes 5 s with
   4 GiB and 49 s with 256 MiB. `auto` takes 80 % of the memory, and a number is in GiB.
2. **`patch_size`**: what your network needs. `0` lets KonfAI choose an axis.
3. **`batch_size`**: a prediction finds it when you leave it out. In a training, start at 1.
4. **`overlap`**: only what the borders need. More overlap means more to read and to compute.
5. **`num_workers`**: raise it until the disk or the processor is busy.

`memory_budget` limits the image data KonfAI holds. Python, PyTorch and the network come on top.

## When it does not work as expected

- **Memory still grows with the image.** A transform needs the whole image. The log names it, and
  {ref}`the list of transforms <which-chains-stream>` says which ones do. If it fits in memory, write its result once with
  `Save` and go on from that copy. If not, replace the transform.
- **OME-Zarr is slow.** Look at the size of the chunks, the compression and `num_workers`.
- **Seams in the result.** Raise `overlap`, or choose another `patch_combine`.
- **The GPU runs out of memory at the end.** The output is what is large: reduce the classes, the test-time copies or the
  number of models.

A run can succeed without reading by region. Check its peak memory on one of your images.

## Try it on a public image

The large-images notebook of {doc}`../examples/index` reads ExaSPIM specimen `822174` (513 × 1331 × 1775 pixels, CC BY 4.0)
from its public bucket, without downloading it whole. {doc}`../reference/components/storage-backends` explains how to name an
image in object storage.

## Cut the image again inside the network

`ModelPatch`, in the `Model` block, cuts what the network receives a second time: for a 2D network inside a 3D one, or for a
part that takes a lot of memory. `patch_combine` blends the pieces. Start without it. The GAN of `examples/Synthesis` uses
it.

## Faster than the original tools

Reading and writing by region also makes the published models lighter. The same weights on the same GPU and the same CT of
512 × 512 × 325 pixels (KonfAI 1.9.2, December 2026):

| Model | Time | Peak memory | Peak GPU memory |
| --- | --- | --- | --- |
| TotalSegmentator, KonfAI | 28 s | 2.6 GiB | 9.4 GiB |
| TotalSegmentator, original | 121 s | 32.0 GiB | 11.7 GiB |
| MRSegmentator, five folds, KonfAI | 57 s | 2.6 GiB | 12.3 GiB |
| MRSegmentator, five folds, original | 428 s | 51.3 GiB | 15.9 GiB |

The pages of [MRSegmentator](https://github.com/fideus-labs/KonfAI/tree/main/apps/mrsegmentator) and
[TotalSegmentator](https://github.com/fideus-labs/KonfAI/tree/main/apps/totalsegmentator) say how this was measured, and
{ref}`reproduce-the-numbers` how to run it again.
