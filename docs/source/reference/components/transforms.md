# Transforms

A transform prepares an image. List them under a group of the dataset: they run in this order, on the whole image
(`transforms`) or on each patch (`patch_transforms`):

```yaml
Dataset:
  groups_src:
    CT:
      groups_dest:
        CT:
          transforms:
            Resample: {spacing: [1.5, 1.5, 1.5]}    # in mm, in the order x, y, z
            Clip: {min_value: -1000, max_value: 1000}
            Standardize: {inverse: false}
          is_input: true
```

The {doc}`../../examples/visual-gallery` shows some of them on a CT.

In the tables below:

- **Shape**: the transform changes the size of the image.
- **Inv**: a prediction can undo it on its output, with `inverse: true`.
- **Stream**: it works region by region, so the image never has to be whole in memory
  ({doc}`../../usage/large-images`).

`†` changes the number of channels, not the spatial shape. `‡` changes the tensor's rank, so the case is
loaded whole.

## Intensity

| Name | Purpose | Key arguments (defaults) | Shape | Inv | Stream |
| --- | --- | --- | --- | --- | --- |
| `Clip` | Clamp to a range. A bound is a number, `"min"`/`"max"`, or `"percentile:<p>"` (numpy's percentile). | `min_value=-1024, max_value=1024, save_clip_min=False, save_clip_max=False, mask=None` | no | no | yes, except with a percentile under a `mask` |
| `Normalize` | Map linearly to `[min, max]`: the volume's extrema, or with `percentiles` two of its percentiles (`[1, 99]`), what lies outside them not clipped. Behind a `Clip` that saves its bounds, or a `Normalize` with `lazy`, it maps those instead. | `min_value=-1, max_value=1, channels=None, lazy=False, inverse=True, percentiles=None` | no | yes | yes |
| `UnNormalize` | Map `[-1, 1]` to `[min, max]`. | `min_value=-1024, max_value=3071` | no | no | yes |
| `Standardize` | Zero mean and unit standard deviation, given, measured on the volume or under a mask, or left by a `Standardize` with `lazy` before it. `nonzero` standardizes each channel over its pixels that are not 0 (population deviation) and keeps the zeros; it needs `inverse: false`. | `mean=None, std=None, mask=None, nonzero=False, lazy=False, inverse=True` | no | yes (not with `nonzero`) | yes |
| `Gaussian` | Blur by a Gaussian, as scipy's `gaussian_filter`. `sigma` counts voxels, or with `mm` the unit of the spacing. `border` is what is read past the volume: `mirror`, `reflect`, `nearest` or `constant` (zeros). `recursive` blurs as ITK's recursive Gaussian (`SmoothingRecursiveGaussian` with `mm` and `border: nearest`). | `sigma=1.0, mm=False, border="mirror", truncate=4.0, recursive=False` | no | no | yes |
| `HistogramMatching` | Match the histogram of a reference group. | `reference_group` | no | no | no |
| `CaseStatistic` | One float32 channel holding a statistic of the whole volume, computed by the class `statistic` names (`model:NoiseSigma`): its `partial` of each region, read with `halo` neighbours, summed, then its `finish`. The stage's other keys go to that class (`coils: 0`). | `statistic` | channels | no | yes |

## Geometry

| Name | Purpose | Key arguments (defaults) | Shape | Inv | Stream |
| --- | --- | --- | --- | --- | --- |
| `Resample` | Change the grid, and optionally apply a map ({doc}`../../config_guide/transform`). | `spacing`, `scale`, `shape`, `reference`, `reference_group`, `reference_dataset`, `transforms`, `field`, `field_group`, `align="extent"`, `interpolation=None`, `fill=0.0`, `inverse=True`, `inverse_interpolation=None`, `grid="konfai"`, `inverse_fill=None`, `antialias=None`, `antialias_border="mirror"`, `antialias_sigma=0.0`, `tolerance=0.0`, `case_axis_first=False` ([what each one does](#resample-options)) | yes | yes (the grid change) | yes |
| `TransformPoints` | Push landmarks (`[N, 3]`, LPS) through stored transforms. This is the map a `Resample` with the same `transforms` pulls an image back through, so fixed landmarks land in the moving image (a registration's TRE). | `transforms` | no | no | no |
| `Displace` | Move landmarks by the case's displacement field: `TransformPoints` of that one group. | `field_group="DVF"` | no | no | no |
| `TransformToField` | A case's transform as a displacement field, so the metrics of a field can read it. A stored field is kept as it is. An affine, a B-spline or their composite is sampled on the grid of `reference_group` (the fixed image). | `group="Volume_0", reference_group="Reference_0"` | grid, channels | no | a stored field |
| `WorldCoordinates` | Replace the case by its voxels' world coordinates, one channel per axis. Resampled through a map and its inverse, it lets `PointDistance` read the round trip's error. | | channels | no | no |
| `Padding` | Pad; `mode` accepts `"constant:<value>"`, `reflect`, `replicate`, `circular`. | `padding=[0,0,0,0,0,0], mode="constant", inverse=True` | yes | yes | yes |
| `Crop` | Crop to the bounding box of a foreground, or to a fixed `shape` ([options](#crop-options)). | `source=None, labels=None, margin_mm=0.0, fill=None, nonzero=False, handed=False, empty="refuse", inverse=True, shape=None, points=None, onto=None` | yes | yes | yes |
| `Canonical` | Reorient to RAS (3-D; a 2-D case passes unchanged), or to `orientation` (`LPS` for a model trained on arrays in DICOM order). An oblique volume is resampled onto the nearest axis-aligned grid. With `resample=False`, it is only permuted and flipped onto the nearest axes (for RAS, nibabel's `as_closest_canonical`). | `inverse=True, fill=0.0, resample=True, orientation="RAS"` | yes | yes | yes, if not oblique (always with `resample=False`) |
| `Permute` | Permute spatial axes (`dims="1\|0\|2"`); the geometry follows. | `dims="1\|0\|2", inverse=True` | yes | yes | yes |
| `Flip` | Flip spatial axes; the geometry follows. | `dims="1\|0\|2", inverse=True` | no | yes | yes |
| `Squeeze` | `tensor.squeeze(dim)`; a case's channel axis stays. | `dim`, `inverse=True` | yes | yes | no ‡ |
| `Flatten` | Flatten the spatial axes into one. | | yes | no | no ‡ |

A transform group holding a stack (an ensemble's members, `InferenceStack`) is applied one member at a time.
`Resample` returns one result per member, stacked with their count, over the whole volume; `TransformPoints`
returns `[M, N, 3]`. `StandardDeviation`, `Variance` and `SegmentationDisagreement` read a stack's member count
from its header, so a stack of fields spreads per component.

### Resample options

- `interpolation`: `linear`, `nearest`, `cubic`, `bspline` (scipy's prefiltered order 3) or `nearest_even`
  (ties go to the even voxel, as in torch's `grid_sample`). It defaults to nearest for `uint8`, `int64` and
  `bool` volumes and to linear otherwise: set `interpolation: nearest` for a label map stored in another type.
- `fill`: a number, or `edge`.
- `inverse`: undoes the grid change, not the map the stage applied. `inverse_interpolation` and `inverse_fill`
  are the inverse's interpolation and fill, when they are not the forward's.
- `grid`: how a `spacing` grid is placed.
  - `konfai`: the default.
  - `faces`: `round(s / s' * n)` voxels, the outer faces kept. An axis over three times the finest spacing is
    resampled apart, by nearest neighbour, judged on the grid read, then on the other. `case_axis_first: true` judges
    the case's first on the way back too.
  - `zoom`: scipy's `zoom` with its corners aligned (its voxel count and sums, to the bit).
  - `centers`: `round((n - 1) s / s' + 1)` voxels, voxel 0's center kept.
  - `ceil`: `ceil(n s / s')` voxels of `s'` exactly, the lower outer faces kept (TorchIO's count).
  - `ceil_nifti`: `ceil`'s, with `s` the length of the axis in the float32 affine of the case's NIfTI (lab2im's
    `resample_volume`, with `fill: edge`): its rounding gives a tilted case of 192 voxels of 1 mm 193 of them.
  - `floor`: `floor(n s / s')` voxels, placed as `ceil`'s (torch's `interpolate(scale_factor=...)`, with
    `fill: edge`).

  `ceil` and `floor` take `n s / s'` for the integer it is within a millionth of itself: a spacing a header stores
  in float32 (0.8 read back as 0.800000012) keeps the count its decimal gives, 256 for 320 pixels.
- `scale`: the density by how many times the case's it is, per axis in array order as a `shape` (0 keeps an axis):
  `scale: [0.5, 0.5]` halves a 2D image. On grid `konfai` it is torch's `interpolate(size=floor(n * scale))`.
- `antialias`: `triangle` (torchvision/PIL, 2D; it reads the whole image) or `gaussian` (scikit-image).
- `antialias_border`: what the `gaussian` filter reads past the volume: `mirror` (scikit-image's default), `reflect`,
  `nearest` or `constant` (zeros).
- `antialias_sigma`: the `gaussian` filter's sigma, in voxels of the grid written, along each axis the resample does
  not refine (lab2im's rule, at 0.25). At 0, the default, the sigma is scikit-image's.
- `tolerance`: a case whose spacing is that close to `spacing` on every axis keeps its grid, neither resampled nor
  filtered.
- `precision`: `exact` (the default) holds a displacement field at the precision it is stored in. `fast` holds it
  in float32.

### Crop options

By default, the foreground is the volume's voxels above its 5th percentile.

- `nonzero`: the foreground is the voxels other than 0.
- `labels`: the foreground is the voxels holding one of these labels.
- `source`: measure the box on another group of the case (its non-zero voxels, or its `labels`) and carry it
  onto this grid through physical space. With `nonzero` too, what the box and its margin hold of the stored volume
  is then cropped to its own non-zero voxels. Without `source`, the box is measured on the stored volume, so `Crop`
  must come before any stage that changes the grid.
- `handed`: measure the box on the volume as the stages before `Crop` leave it, found by running them once more. With
  `nonzero` or `labels` they run from the faces inward, no further than it takes to tell the box: two pixels when it
  is the whole volume. Otherwise they run on the whole volume, or region by region where it does not fit the memory
  budget. A stage before `Crop` that cannot serve a region needs the whole volume.
  `nonzero: true, handed: true, fill: 0` crops the non-zero box of a resampled array.
- `margin_mm`: grow the box by `int(margin_mm / spacing)` voxels per axis, clipped to the volume.
- `empty`: a case with no foreground is refused. With `empty: fill`, the box is the near corner voxel grown by
  the margin, and the inverse writes `fill` over the whole grid. With `empty: keep`, the volume is kept whole.
- `shape`: instead of a foreground, make the volume exactly that many voxels per axis, in array order (an axis
  at 0 is kept whole). The stage keeps the centre where the volume is larger and pads with `fill` (the edge
  without it) where it is smaller. The inverse undoes both.
- `points`, with `shape`: centre the window on the last interaction of the case's prompts in that group
  ([Prompts](#prompts)).
- `fill`: the value the inverse pads back with. Without it, the inverse replicates the edge.
- `onto`: the inverse pastes what it undoes onto the case's group `onto` as stored, which must lie on the
  volume's grid, in place of `fill`. The window's voxels come from the prediction, the others from that group.

## Labels and masks

| Name | Purpose | Key arguments (defaults) | Shape | Inv | Stream |
| --- | --- | --- | --- | --- | --- |
| `Fill` | Set every voxel to `value` and keep the grid and geometry: an image of ones or zeros to resample into a field-of-view mask. | `value=1.0` | no | no | yes |
| `TensorCast` | Change the dtype; with `round`, a float rounded half to even first (numpy's `rint`). | `dtype="float32", inverse=True, round=False` | no | yes | yes |
| `OneHot` | One-hot encode a one-channel label map. | `num_classes, inverse=True` | no † | yes | yes |
| `Argmax` | `argmax(dim)`, keeping the axis. | `dim=0` | no † | no | yes over channels |
| `Softmax` | `softmax(dim)`. | `dim=0` | no | no | yes over channels |
| `FlatLabel` | Set the chosen labels (or all non-zero) to 1. | `labels=None` | no | no | yes |
| `SelectLabel` | Remap labels, given as `"(old,new)"`. | `labels` | no | no | yes |
| `ThresholdLabels` | A one-channel uint8 label map from thresholded channels. Channel `c` is on where `sigmoid(x) >= threshold` (`x >= threshold` without `sigmoid`). A voxel takes `labels[c]` of the first channel that is on in `priority` order (channel indices; the channels' own order when unset), else 0. The BraTS rule on TC, WT, ET logits is `labels: [1, 2, 4], priority: [2, 0, 1]`. | `labels, threshold=0.5, priority=None, sigmoid=True` | no † | no | yes |
| `Mask` | Set voxels outside a mask to `value_outside`. The mask is a group or a file. | `path="./default.mha", value_outside=0` | no | no | yes |
| `KeepLabels` | Keep the labels another group of the case also holds and set the others to 0, so a label is scored only when both maps hold it. | `group` | no | no | yes |
| `FillHoles` | Fill the holes of each channel's foreground with 1: the background components that reach no face of the volume, joined by their faces (`connectivity` 6, 4 in 2-D: scipy's `binary_fill_holes`) or by every touching voxel (26, 8 in 2-D). `max_size` fills every background component of at most that many voxels instead (scikit-image's `remove_small_holes`). `per_label` fills the holes of each label value with that value, in ascending order. | `connectivity=6, per_label=False, max_size=0` | no | no | no |
| `KeepLargestComponent` | Set every voxel outside the largest component of a foreground to 0. The foreground is the non-zero voxels of channel `mask`, which the output drops, else of any channel. `connectivity` 6 joins voxels by their faces (4 in 2-D), 26 every touching voxel (8 in 2-D). `per_label` keeps the largest component of each label value. `min_size` keeps every component of at least that many voxels instead of the largest alone. The component is found by slabs of `rows` planes. | `mask=None, rows=64, per_label=False, connectivity=6, min_size=0` | no | no | no |
| `Otsu` | A body mask: 1 above Otsu's threshold of the whole case (ITK's), as one `uint8` channel. A multichannel image is read as the mean of its channels. | `bins` (128); `midpoint` takes the middle of the chosen bin, not its upper edge: `bins: 256` with `midpoint: true` is scikit-image's `threshold_otsu` to a hundredth of a bin | no | no | no |
| `Dilate` | Binary dilation. | `dilate=1` | no | no | yes |
| `Sum` | Sum over `dim`. Over a case's channels it leaves one channel; over the stack a `Concat` reduction leaves, the axis goes. | `dim=0` | no † | no | yes over channels |
| `Mean` | Mean over `dim`, as `Sum` reads it: over a case's channels, a colour image as its grey. In float32 unless the input is a float already. | `dim=0` | no † | no | yes over channels |
| `MergeLabels` | Merge the label maps of a `combine: Concat` ensemble of disjoint tasks into one (a model per group of structures). | | no | no | yes |
| `Gradient` | Gradient magnitude, or its components. | `per_dim=False` | no † | no | yes |

## Prompts

A prompted model reads its prompts from a group of the case stored as a fiducial file (`.fcsv`). The file holds
points in physical space, in the order they were given, each labelled `positive` or `negative` for a click and
`box` for a corner of the box. The stages below put them on the grid they are handed: a click goes on its voxel,
rounded half to even, and the box spans its corners' voxels, clipped to the image as nnInteractive clips it.

| Name | Purpose | Key arguments (defaults) | Shape | Inv | Stream |
| --- | --- | --- | --- | --- | --- |
| `PointsOnGrid` | Turn the points of the group it runs on into voxel indices `[N, rank]`, in array order, on the grid `reference` is stored on. `rounding` is `rint`, `trunc` or `none`. | `reference="Volume_0", rounding="rint"` | no | no | no |
| `DrawPrompts` | Draw the prompts of the group `points` as channels after the volume's own, on a 3-D volume. The last mask `previous` comes first (1 above 0.5), then one channel per kind of `channels` (`""` stays empty). A click is a ball of `radius` voxels falling from 1 at its centre, the box is filled, and overlaps keep the larger value. The volume may be a window that a `Crop` around the prompts cut from the last mask's grid. With `growth`, each interaction weighs 1/0.98 the one before, normalised to the last, as in nnInteractive's session. | `points="Volume_1", channels=["box", "", "positive", "negative"], previous=None, radius=4, growth=False` | no † | no | no |

## Ensembles and uncertainty

These work on a stack of ensemble members (prediction post-processing).

| Name | Purpose | Key arguments | Shape | Stream |
| --- | --- | --- | --- | --- |
| `InferenceStack` | Write the stack of members under the group `name` (`InferenceStack` when none is given); return their mean or median (`mode`: `mean`, `median`, `Seg`), or with `Labels` vote members whose every channel is a label map (one per checkpoint, as a `Fold` leaves them). | `dataset=None, name=None, mode="mean"` | no | no |
| `Variance`, `StandardDeviation` | Per-voxel variance or standard deviation over the members. | | no † | yes |
| `SegmentationDisagreement` | Per-voxel disagreement between segmentations. | `ignore_background=False` | no † | yes |
| `Magnitude` | Vector magnitude over the channels (a displacement field). | | no † | yes |
| `Norm` | Vector magnitude over the last axis. | | yes | no ‡ |
| `Percentage` | `tensor / baseline * 100`. | `baseline` | no | yes |

## Writing and changing the number of cases

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `Save` | Write the volume to a dataset and pass it on. Once written, later runs read from it. | `dataset=None, group=None, scale_factors=None, downsample_method=None` |
| `Write` | Like `Save`, but `dataset` is required: the output of a TRANSFORM run. | same as `Save` |
| `Reduce` | Combine every case into one volume (TRANSFORM only). | `operator="Median", output, grid="strict", grid_tolerance=1e-6` |
| `Expand` | Turn each case into `nb` copies (TRANSFORM only). | `nb=2, pattern="{name}_{a:02d}", seed=None` |
| `Statistics` | Record the volume's min, max, mean and std for the criteria that read them (`IMPACTS`, `IMPACTSynth`, `IMPACTReg`, `SAM_Perceptual`). | |
| `konfai_apps.transforms:KonfAIInference` | Run a packaged app on the case (needs `konfai-apps`). It loads the model for every case: for a cohort, use `PREDICTION`. | |

`scale_factors` writes an OME-Zarr pyramid; label dtypes are downsampled by majority, others by mean
([OME-Zarr](storage-backends.md#multiscale-levels)). `Reduce` and `Expand` are described in the
{doc}`transform guide <../../config_guide/transform>`.

## Augmentations

Augmentations are random and applied during training (`konfai/data/augmentation/`). Each draw is made once
per case, so all the patches of a case share it within an epoch.

```yaml
Dataset:
  augmentations:
    DataAugmentation_0:
      data_augmentations:
        Flip:
          f_prob: [0, 0.5, 0.5]   # flip probability per axis
          prob: 1                 # goes under the augmentation, not beside it
      nb: 1                       # augmented copies per case
```

`PlacedMask`, `Permute` and a quarter-turn `Rotate` change the shape; the others keep the geometry.

### Spatial

| Name | Purpose | Key arguments (defaults) | Stream |
| --- | --- | --- | --- |
| `Translate` | Random shift, in voxels. | `t_min=-10, t_max=10, is_int=False` | yes |
| `Rotate` | Random rotation about the centre, in world units. | `a_min=0, a_max=360, is_quarter=False` | yes |
| `Scale` | Random isotropic scale. | `s_std=0.2` | yes |
| `Flip` | Random flip per axis; `vector_field` also negates the flipped component. | `f_prob=[0.33,0.33,0.33], vector_field=False` | yes |
| `Elastix` | Random elastic warp. | `grid_spacing=16, max_displacement=16` | yes |
| `Permute` | Random axis permutation (3-D). | `prob_permute=[0.5,0.5]` | yes |
| `PlacedMask` | Place a mask volume at random; outside is `value`. | `mask`, `value` | no |

### Intensity

| Name | Purpose | Key arguments (defaults) |
| --- | --- | --- |
| `Brightness` | Additive brightness. | `b_std` |
| `Contrast` | Multiplicative contrast. | `c_std` |
| `LumaFlip` | Invert the values. | |
| `HUE` | Rotate the hue (RGB). | `hue_max` |
| `Saturation` | Scale the saturation (RGB). | `s_std` |
| `GaussianNoise` | Additive Gaussian noise. | `std_min=0.0, std_max=0.1` |
| `GaussianBlur` | Gaussian blur; `in_plane` for a 2.5-D stack. | `sigma_min=0.5, sigma_max=1.0, in_plane=False` |
| `SimulateLowResolution` | Downsample each plane and back up. | `factor_min=1.0, factor_max=2.0` |
| `Gamma` | Gamma on the case's range. | `gamma_min=0.7, gamma_max=1.5, eps=1e-6` |
| `ContrastAroundMean` | Scale the distance to the mean. | `factor_min=0.75, factor_max=1.25` |
| `Noise` | Diffusion-style noising; its `prob` is the largest noise step. | `n_std, noise_step=1000` |
| `CutOUT` | Fill a random box with `value` (`cutout_size` is a fraction of each axis). | `cutout_size, value` |

All intensity augmentations stream.

## Next steps

- {doc}`../../config_guide/index`: where `transforms:` and `augmentations:` go in a config.
- {doc}`../../usage/custom-models`: writing your own transform or augmentation.
